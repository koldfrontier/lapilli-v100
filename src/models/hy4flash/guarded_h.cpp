#include <climits>
#include "guarded_h.hpp"
#include "guarded_h_host.hpp"
#include "hy4_hgemm_r8_adapter.hpp"
#include "hgemm_guard_r9.h"
#include "model.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <vector>

namespace basalt::models::hy4flash {
namespace {
constexpr size_t MiB=1ull<<20, Persistent=134*MiB, Temporary=307*MiB;
constexpr int MaxLayers=64, Callers=4, Widths=2;
constexpr const char* Suffix[Callers]={"ffn_routed_up.weight","ffn_routed_up.weight","attn_output.weight","attn_gate.weight"};
constexpr const char* Family[Callers]={"routed_up","routed_up","attention_output","attention_gate"};
bool selected_shape(int caller,const std::vector<uint64_t>& shape){
    return shape.size()==2 && shape[0]<=uint64_t(INT_MAX) && shape[1]<=uint64_t(INT_MAX)
        && hhost::selected(caller,int(shape[0]),int(shape[1]));
}
std::atomic<uint64_t> generations{1};
void ck(cudaError_t e,const char* where){if(e!=cudaSuccess)throw GuardedHFailure(std::string(where)+": "+cudaGetErrorString(e));}
void bc(cublasStatus_t e){if(e!=CUBLAS_STATUS_SUCCESS)throw GuardedHFailure("H cuBLAS status "+std::to_string(int(e)));}
size_t free_bytes(){size_t f=0,t=0;ck(cudaMemGetInfo(&f,&t),"H memory reading");return f;}
struct Buffer {void* p=nullptr;bool pinned=false;
    ~Buffer(){if(p){if(pinned)cudaFreeHost(p);else cudaFree(p);}}
    void alloc(size_t n,bool pin=false){pinned=pin;ck(pin?cudaMallocHost(&p,n):cudaMalloc(&p,n),"H allocation");}
};
struct Row {
    uint64_t structural=0,attempts=0,executed=0,declined=0,fatal=0,slices=0;
    uint64_t baseline_products=0,baseline_quantizations=0,cache_hits=0,cache_misses=0;
};
static_assert(sizeof(Row)*MaxLayers*Callers*Widths<MiB);
void row_json(std::ostream&o,const Row&r){
    o<<"\"structural\":"<<r.structural<<",\"attempts\":"<<r.attempts<<",\"executed\":"<<r.executed
     <<",\"declined\":"<<r.declined<<",\"fatal\":"<<r.fatal<<",\"slices\":"<<r.slices
     <<",\"baseline_products\":"<<r.baseline_products<<",\"baseline_quantizations\":"<<r.baseline_quantizations
     <<",\"cache_hits\":"<<r.cache_hits<<",\"cache_misses\":"<<r.cache_misses;
}
struct Cert {
    const DevTensor* tensor=nullptr;void* allocation=nullptr;uint64_t capacity=0,logical=0,generation=0;
    int layer=0,caller=0,type=0,device=-1;bool live=false;
    std::vector<uint64_t> shape;std::string digest;hhost::WeightCounts counts;
    bool matches(const DevTensor*w,uint64_t gen)const{
        return live&&w==tensor&&w->ptr==allocation&&w->bytes==capacity&&w->type==type&&w->device==device&&
            !w->q8_planes&&!w->q8_planes_base&&w->shape==shape&&gen==generation;
    }
};
}

struct GuardedH::Impl {
    bool enabled=false,attached=false,poisoned=false,active=false,valid=true,overflow=false;
    int device=-1,layers=0,records=0;uint64_t model_generation=0,allocation_generation=1,ordinal=0;
    cudaStream_t stream=nullptr;bool bound=false;
    cublasHandle_t handle=nullptr;cudaEvent_t event=nullptr;
    Buffer x,w,workspace,status,host_status;
    std::unique_ptr<hy4_r8::Adapter> adapter;std::unique_ptr<hy4_r9::Guard> guard;
    std::vector<Cert> certs;
    std::array<Row,MaxLayers*Callers*Widths> rows{};
    std::array<uint64_t,5> excluded{}; // not_prefill,window,shape,metadata,untagged_route
    size_t before=0,after=0,pass[3]{},retained=0,opaque=0,peak=0;
    uint64_t binds=0,detaches=0,certificate_bytes=0,persistent_allocations=0;double certificate_ms=0;std::mutex mutex;
    Impl(const Hy4Model&m):enabled(hhost::enabled(std::getenv("BASALT_HY4_GUARDED_H"))),device(m.device()),layers(int(m.geo().n_layers)),model_generation(generations.fetch_add(1)){
        if(layers<1||layers>MaxLayers||!model_generation)throw GuardedHFailure("H bounded model/counter geometry");
        certs.reserve(size_t(layers)*3);
    }
    ~Impl(){const core::OnDevice on(device);if(bound)cudaStreamSynchronize(stream);
        adapter.reset();guard.reset();if(handle)cublasDestroy(handle);if(event)cudaEventDestroy(event);
        // Buffer members destruct after this body, while OnDevice would otherwise
        // already be gone: explicitly free them on their physical owner here.
        for(Buffer*b:{&x,&w,&workspace,&status,&host_status})if(b->p){if(b->pinned)cudaFreeHost(b->p);else cudaFree(b->p);b->p=nullptr;}
    }
    void add(uint64_t&a,uint64_t n=1){if(!hhost::add(a,n)){overflow=true;valid=false;throw GuardedHFailure("H counter overflow");}}
    void emit(std::string s){if(++records>64||s.size()+11>MiB){valid=false;overflow=true;throw GuardedHFailure("H diagnostic cap");}
        basalt::log::raw("HY4_H_R10 %s\n",s.c_str());}
    void bind_stream(cudaStream_t s){if(!enabled)return;if(poisoned)throw GuardedHFailure("H owner poisoned");
        if(bound&&stream==s)return;if(bound)ck(cudaStreamSynchronize(stream),"H prior stream drain");
        adapter.reset();stream=s;bound=true;
        adapter=std::make_unique<hy4_r8::Adapter>(handle,s,x.p,hy4_r8::X_BYTES,w.p,hy4_r8::W_BYTES,workspace.p,hy4_r8::WORK_BYTES);
        add(binds);
    }
    void init(const Hy4Model&m,cudaStream_t s){if(!enabled)return;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"H owner device");
        char bus[32]{};ck(cudaDeviceGetPCIBusId(bus,sizeof(bus),device),"H owner PCI");
        if(m.cards()!=1||prop.major!=7||prop.minor!=0||std::string(bus)!="0000:21:00.0")throw GuardedHFailure("H requires sole main V100 PCI 21:00.0");
        ck(cudaDeviceSynchronize(),"H before startup drain");before=free_bytes();
        x.alloc(hy4_r8::X_BYTES);add(persistent_allocations);
        w.alloc(hy4_r8::W_BYTES);add(persistent_allocations);
        workspace.alloc(hy4_r8::WORK_BYTES);add(persistent_allocations);
        status.alloc(2*MiB);add(persistent_allocations);
        host_status.alloc(sizeof(hy4_r9::Status),true);ck(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"H event");bc(cublasCreate(&handle));
        guard=std::make_unique<hy4_r9::Guard>((hy4_r9::Status*)status.p,(hy4_r9::Status*)host_status.p,event);
        bind_stream(s);
        {
            Buffer input,weights,output;input.alloc(128*MiB);weights.alloc(51*MiB);output.alloc(128*MiB);
            ck(cudaMemsetAsync(input.p,0,128*MiB,s),"H prewarm X");ck(cudaMemsetAsync(weights.p,0,51*MiB,s),"H prewarm W");
            const hy4_r8::Shape shapes[]={{1536,3072,2048},{3072,16384,2048},{8192,3072,2047},{1536,3072,2047},{3072,16384,2047},{8192,3072,2048},
                                          {16384,3072,2047},{16384,3072,2048}};
            for(int i=0;i<3;++i){for(auto shape:shapes){if(!guard->inspect((float*)input.p,uint64_t(shape.k)*shape.t,s).clean())throw GuardedHFailure("H prewarm guard");
                    if(!adapter->product(shape,weights.p,(float*)input.p,(float*)output.p,shape.n))throw GuardedHFailure("H prewarm admission");ck(cudaGetLastError(),"H prewarm kernels");}
                ck(cudaStreamSynchronize(s),"H prewarm pass");pass[i]=free_bytes();peak=std::max(peak,before>=pass[i]?before-pass[i]:size_t(0));}
            if(pass[1]!=pass[2])throw GuardedHFailure("H fixed three-pass resource plateau failed");
        }
        ck(cudaStreamSynchronize(s),"H temporary release");after=free_bytes();
        if(after>before)throw GuardedHFailure("H startup memory attribution invalid");retained=before-after;
        if(retained<Persistent)throw GuardedHFailure("H retained memory under persistent payload");opaque=retained-Persistent;
        if(opaque>256*MiB||retained>384*MiB)throw GuardedHFailure("H startup resource cap");
        // Prewarm counters are never presented as model execution.
        adapter->counts={};guard->calls={};
    }
    void invalidate()noexcept{attached=false;for(auto&c:certs)c.live=false;if(allocation_generation!=UINT64_MAX)++allocation_generation;else{poisoned=true;valid=false;}}
    void certificate(const DevTensor*t,int layer,int caller){
        const auto start=std::chrono::steady_clock::now();uint64_t scanned=0;
        if(!t||!t->ptr||t->shape.size()!=2||t->shape[0]>uint64_t(INT_MAX)||t->shape[1]>uint64_t(INT_MAX))
            throw GuardedHFailure("H selected weight metadata");
        const int k=int(t->shape[0]),n=int(t->shape[1]);uint64_t logical=uint64_t(k/32)*34*n;
        if(!hhost::selected(caller,k,n)||t->type!=8||t->q8_planes||t->q8_planes_base||t->device!=device||
            t->shape[0]!=uint64_t(k)||t->shape[1]!=uint64_t(n)||t->bytes<logical)throw GuardedHFailure("H selected weight metadata");
        for(const auto&c:certs)if(c.tensor==t)return;
        Cert c;c.tensor=t;c.allocation=t->ptr;c.capacity=t->bytes;c.logical=logical;c.layer=layer;c.caller=caller;
        c.type=t->type;c.device=t->device;c.shape=t->shape;c.generation=allocation_generation;
        try {
        constexpr size_t Chunk=(2*MiB/34)*34;Buffer staging;staging.alloc(Chunk,true);hhost::HashChild hash;
        for(uint64_t off=0;off<logical;){size_t nbytes=size_t(std::min<uint64_t>(Chunk,logical-off));
            ck(cudaMemcpyAsync(staging.p,(const uint8_t*)t->ptr+off,nbytes,cudaMemcpyDeviceToHost,stream),"H certificate read");
            ck(cudaEventRecord(event,stream),"H certificate event");ck(cudaEventSynchronize(event),"H certificate wait");
            hhost::scan_q8((uint8_t*)staging.p,nbytes,c.counts);scanned+=nbytes;hash.write((uint8_t*)staging.p,nbytes);off+=nbytes;}
        c.digest=hash.finish(logical);if(!c.counts.clean())throw GuardedHFailure("H unsafe selected Q8 weight");c.live=true;certs.push_back(std::move(c));
        } catch(const std::exception&) {
            std::ostringstream failure;failure<<"{\"schema\":1,\"kind\":\"startup_failure\",\"stage\":\"certificate\",\"pid\":"<<getpid()<<",\"layer\":"<<layer<<",\"caller\":"<<caller
                <<",\"scanned_bytes\":"<<scanned<<",\"logical_bytes\":"<<logical<<",\"elapsed_ms\":"<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()
                <<",\"nan\":"<<c.counts.nan<<",\"posinf\":"<<c.counts.posinf<<",\"neginf\":"<<c.counts.neginf<<",\"overflow\":"<<c.counts.overflow<<",\"error\":\"certificate_scan_hash_or_copy\",\"valid\":false}";
            emit(failure.str());throw;
        }
    }
    void startup(const Hy4Model&m){std::ostringstream o;o<<"{\"schema\":1,\"kind\":\"startup\",\"pid\":"<<getpid()<<",\"h_enabled\":"<<(enabled?"true":"false")
        <<",\"valid\":true,\"overflow\":false,\"model_generation\":"<<model_generation<<",\"allocation_generation\":"<<allocation_generation
        <<",\"certificate_bytes\":"<<certificate_bytes<<",\"certificate_ms\":"<<certificate_ms
        <<",\"owner_device\":"<<device<<",\"dictionary\":[";bool comma=false;
        for(int l=0;l<layers;++l)for(int c=0;c<Callers;++c){const DevTensor*t=m.tensor(l,Suffix[c]);if(!t)continue;
            if(comma)o<<',';comma=true;o<<"{\"layer\":"<<l<<",\"caller\":"<<c<<",\"family\":\""<<Family[c]<<"\",\"tensor\":\"blk."<<l<<'.'<<Suffix[c]
            <<"\",\"K\":"<<(t->shape.empty()?0:t->shape[0])<<",\"N\":"<<(t->shape.size()<2?0:t->shape[1])<<",\"type\":"<<t->type
            <<",\"native\":"<<(!t->q8_planes&&!t->q8_planes_base?"true":"false")<<",\"device\":"<<t->device<<",\"logical_bytes\":"<<(t->type==8&&t->shape.size()==2&&t->shape[0]%32==0?(t->shape[0]/32)*34*t->shape[1]:0)
            <<",\"selected\":"<<(selected_shape(c,t->shape)&&t->type==8&&!t->q8_planes&&!t->q8_planes_base&&t->device==device?"true":"false")
            <<",\"capacity_bytes\":"<<t->bytes<<'}';}
        o<<"],\"certificates\":[";comma=false;for(const auto&c:certs){if(comma)o<<',';comma=true;
            o<<"{\"layer\":"<<c.layer<<",\"caller\":"<<c.caller<<",\"logical_bytes\":"<<c.logical<<",\"sha256\":\""<<c.digest
             <<"\",\"blocks\":"<<c.counts.blocks<<",\"nan\":"<<c.counts.nan<<",\"posinf\":"<<c.counts.posinf<<",\"neginf\":"<<c.counts.neginf<<",\"overflow\":"<<c.counts.overflow<<",\"live\":true}";}
        o<<"],\"resources\":{\"persistent_bytes\":"<<(enabled?Persistent:0)<<",\"temporary_bytes\":"<<(enabled?Temporary:0)
         <<",\"free_before\":"<<before<<",\"pass_free_bytes\":[";
        if(enabled)o<<pass[0]<<','<<pass[1]<<','<<pass[2];
        o<<"],\"free_after\":"<<after<<",\"retained_increment\":"<<retained<<",\"opaque_retained\":"<<opaque<<",\"temporary_peak_increment\":"<<peak
         <<",\"plateau\":true,\"pass\":true},\"counter_storage_bytes\":"<<sizeof(rows)+sizeof(excluded)<<'}';emit(o.str());
    }
};

GuardedH::GuardedH(const Hy4Model&m,cudaStream_t s)try:p_(std::make_unique<Impl>(m)){const core::OnDevice on(m.device());p_->init(m,s);}catch(const std::exception&e){throw GuardedHFailure(e.what());}
GuardedH::~GuardedH()=default;
void GuardedH::invalidate()noexcept{p_->invalidate();}
void GuardedH::attach(const Hy4Model&m){auto&p=*p_;try{const core::OnDevice on(p.device);p.certs.clear();const auto certificate_start=std::chrono::steady_clock::now();
    if(p.enabled){ck(cudaDeviceSynchronize(),"H materialization drain");for(int l=0;l<p.layers;++l)for(int c:{0,2,3}){
        const DevTensor*t=m.tensor(l,Suffix[c]);
        if(t && selected_shape(c,t->shape) &&
           t->type==8 && !t->q8_planes && !t->q8_planes_base && t->device==p.device) p.certificate(t,l,c);}}
    if(p.enabled){for(const auto& c:p.certs)p.add(p.certificate_bytes,c.logical);p.certificate_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-certificate_start).count();}
    p.attached=true;p.startup(m);
    }catch(const std::exception&e){p.poisoned=true;p.invalidate();throw GuardedHFailure(e.what());}}
void GuardedH::bind(cudaStream_t s){try{p_->bind_stream(s);}catch(const std::exception&e){p_->poisoned=true;throw GuardedHFailure(e.what());}}
void GuardedH::detach(cudaStream_t s)noexcept{auto&p=*p_;if(!p.enabled||!p.bound||p.stream!=s)return;const core::OnDevice on(p.device);
    if(cudaStreamSynchronize(s)!=cudaSuccess)p.poisoned=true;p.adapter.reset();
    // Clear the handle's stream/workspace association before this stream dies.
    if(cublasSetStream(p.handle,nullptr)!=CUBLAS_STATUS_SUCCESS)p.poisoned=true;
    p.stream=nullptr;p.bound=false;if(!hhost::add(p.detaches)){p.overflow=true;p.valid=false;}}
bool GuardedH::product(HCaller tag,int layer,const DevTensor*t,const float*x,float*y,int k,int n,int rows,bool prefill,cudaStream_t stream,bool miss){
    if(tag==HCaller::None)return false;auto&p=*p_;std::lock_guard<std::mutex> lock(p.mutex);int c=int(tag);
    if(!prefill){p.add(p.excluded[0]);return false;}
    if(!hhost::shape(c,k,n,rows)){p.add(p.excluded[2]);return false;}
    if(layer<0||layer>=p.layers||!t||!t->ptr||t->type!=8||t->q8_planes||t->q8_planes_base||t->device!=p.device||
       t->shape.size()!=2||t->shape[0]!=uint64_t(k)||t->shape[1]!=uint64_t(n)||t->bytes<uint64_t(k/32)*34*n){p.add(p.excluded[3]);return false;}
    Row&r=p.rows[(size_t(layer)*Callers+c)*Widths+(rows==2048)];p.add(r.structural);
    if(c==3){p.add(miss?r.cache_misses:r.cache_hits);if(miss)p.add(r.baseline_quantizations);}
    auto baseline=[&](){p.add(r.baseline_products);if(c!=3)p.add(r.baseline_quantizations);return false;};
    if(!p.enabled)return baseline();p.add(r.attempts);
    try{
        if(!p.active||!p.attached||p.poisoned||!p.bound||p.stream!=stream||!p.adapter)throw GuardedHFailure("H owner/request/stream admission");
        const Cert*cert=nullptr;for(const auto&v:p.certs)if(v.tensor==t){cert=&v;break;}
        if(!cert||cert->layer!=layer||cert->caller!=(c<=1?0:c)||!cert->matches(t,p.allocation_generation)||!x||!y)throw GuardedHFailure("H final weight certificate binding");
        // inspect completes the status copy and host decision before conversion/GEMM.
        if(!p.guard->inspect(x,uint64_t(k)*rows,stream).clean()){p.add(r.declined);return baseline();}
        const uint64_t old=p.adapter->counts.gemms;
        if(!p.adapter->product({k,n,rows},t->ptr,x,y,n))throw GuardedHFailure("H arithmetic unexpectedly bypassed");
        ck(cudaGetLastError(),"H conversion/decode launch");p.add(r.executed);p.add(r.slices,p.adapter->counts.gemms-old);return true;
    }catch(const std::exception&e){p.poisoned=true;p.valid=false;if(!hhost::add(r.fatal))p.overflow=true;throw GuardedHFailure(e.what());}
}
void GuardedH::excluded(HCaller c,bool prefill,bool window)noexcept{if(c==HCaller::None)return;auto&p=*p_;
    if(!hhost::add(p.excluded[!prefill?0:window?1:4])){p.overflow=true;p.valid=false;}}
void GuardedH::request_begin()noexcept{auto&p=*p_;std::lock_guard<std::mutex>lock(p.mutex);
    if(p.active){p.valid=false;return;}p.active=true;p.rows={};p.excluded={};if(!hhost::add(p.ordinal)){p.valid=false;p.overflow=true;}}
void GuardedH::request_end(int flow,const char*name,bool incomplete,int prompt_rows,bool lent,bool ring_active)noexcept{auto&p=*p_;std::lock_guard<std::mutex>lock(p.mutex);
    try{if(!p.active)p.valid=false;std::ostringstream o;o<<"{\"schema\":1,\"kind\":\"engine_request_return\",\"pid\":"<<getpid()<<",\"h_enabled\":"<<(p.enabled?"true":"false")
        <<",\"ordinal\":"<<p.ordinal<<",\"flow\":"<<flow<<",\"flow_name\":\""<<name<<"\",\"incomplete\":"<<(incomplete?"true":"false")
        <<",\"valid\":"<<(p.valid&&!p.poisoned?"true":"false")<<",\"overflow\":"<<(p.overflow?"true":"false")<<",\"rows\":[";
        bool comma=false;Row sum;for(int l=0;l<p.layers;++l)for(int c=0;c<Callers;++c)for(int t=0;t<Widths;++t){const Row&r=p.rows[(size_t(l)*Callers+c)*Widths+t];if(!r.structural)continue;
            if(comma)o<<',';comma=true;o<<"{\"layer\":"<<l<<",\"caller\":"<<c<<",\"T\":"<<2047+t<<',';row_json(o,r);o<<'}';
#define ADD_ROW(f) p.add(sum.f,r.f)
            ADD_ROW(structural);ADD_ROW(attempts);ADD_ROW(executed);ADD_ROW(declined);ADD_ROW(fatal);ADD_ROW(slices);ADD_ROW(baseline_products);ADD_ROW(baseline_quantizations);ADD_ROW(cache_hits);ADD_ROW(cache_misses);
#undef ADD_ROW
        }o<<"],\"totals\":{";row_json(o,sum);o<<"},\"excluded\":{\"not_prefill\":"<<p.excluded[0]<<",\"window\":"<<p.excluded[1]<<",\"shape\":"<<p.excluded[2]<<",\"metadata\":"<<p.excluded[3]<<",\"untagged_route\":"<<p.excluded[4]
         <<"},\"idle\":{\"prompt_rows\":"<<prompt_rows<<",\"lent\":"<<(lent?"true":"false")<<",\"ring_active\":"<<(ring_active?"true":"false")
         <<",\"persistent_bytes\":"<<(p.enabled?Persistent:0)<<",\"owner_device\":"<<p.device<<",\"stream_bound\":"<<(p.bound?"true":"false")
         <<",\"model_generation\":"<<p.model_generation<<",\"allocation_generation\":"<<p.allocation_generation<<",\"persistent_allocation_count\":"<<p.persistent_allocations
         <<",\"binds\":"<<p.binds<<",\"detaches\":"<<p.detaches<<"}}";
        p.emit(o.str());p.active=false;
    }catch(...){p.valid=false;p.active=false;basalt::log::raw("HY4_H_R10 {\"schema\":1,\"kind\":\"diagnostic_failure\",\"valid\":false}\n");}
}
}
