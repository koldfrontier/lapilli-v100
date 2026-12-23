// R9 admission only. The frozen R8 arithmetic adapter is a separate unchanged file.
#pragma once
#include "hy4_profile_r11.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace hy4_r9 {
struct alignas(8) Status {
    unsigned long long nan=0,positive_infinity=0,negative_infinity=0,finite_out_of_range=0;
    bool clean()const{return !(nan||positive_infinity||negative_infinity||finite_out_of_range);}
};
static_assert(sizeof(Status)==32);
// Scan only. Caller resets and accounts successful operations separately.
cudaError_t scan_async(const float* x,uint64_t n,Status* status,cudaStream_t stream);
inline void cuda_check(cudaError_t e,const char* operation){if(e!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(e));}
struct GuardCalls {uint64_t resets=0,scans=0,copies=0,events=0,host_waits=0,decisions=0,accepted=0,rejected=0;};
class Guard {
    Status*device_; Status*host_; cudaEvent_t done_;
public:
    GuardCalls calls;
    Guard(Status*d,Status*h,cudaEvent_t done):device_(d),host_(h),done_(done){
        if(!d||!h||!done||uintptr_t(d)%alignof(Status))throw std::runtime_error("guard storage/event contract");
    }
    Status inspect(const float*x,uint64_t n,cudaStream_t stream){
        const hy4_r11::Scope r11_guard(hy4_r11::Label::Guard,n);
        if(n&&!x)throw std::runtime_error("guard null input");
        cuda_check(cudaMemsetAsync(device_,0,sizeof(Status),stream),"guard reset");++calls.resets;
        cuda_check(scan_async(x,n,device_,stream),"guard scan");if(n)++calls.scans;
        cuda_check(cudaMemcpyAsync(host_,device_,sizeof(Status),cudaMemcpyDeviceToHost,stream),"guard status copy");++calls.copies;
        cuda_check(cudaEventRecord(done_,stream),"guard decision event");++calls.events;
        { const hy4_r11::Scope r11_wait(hy4_r11::Label::GuardWait,n);
        cuda_check(cudaEventSynchronize(done_),"guard host decision");++calls.host_waits;++calls.decisions;
        }
        Status value=*host_;if(value.clean())++calls.accepted;else ++calls.rejected;return value;
    }
};
struct Binding {
    const void*allocation=nullptr; uint64_t capacity=0,generation=0,model_generation=0,byte_identity=0;
    int device=-1,type=8,k=0,n=0,layout=1; bool native=true,contiguous=true;
    std::string logical_sha256;
};
inline bool multiply(uint64_t a,uint64_t b,uint64_t&out){if(b&&a>std::numeric_limits<uint64_t>::max()/b)return false;out=a*b;return true;}
inline bool logical_size(int64_t k,int64_t n,uint64_t&bytes){uint64_t blocks=0;return k>0&&n>0&&k%32==0&&multiply(uint64_t(k/32),uint64_t(n),blocks)&&multiply(blocks,34,bytes);}
inline double half_value(uint16_t h){
    int e=(h>>10)&31,m=h&1023;double v=e==0?std::ldexp(double(m),-24):std::ldexp(double(1024+m),e-25);
    return h&0x8000?-v:v; // Called only for finite scales.
}
struct CertificateCounts {uint64_t nan_scales=0,positive_infinity_scales=0,negative_infinity_scales=0,finite_overflow_values=0;bool clean()const{return !(nan_scales||positive_infinity_scales||negative_infinity_scales||finite_overflow_values);}};
class Certificate {
    Binding binding_;bool live_=false;
public:
    CertificateCounts counts;
    Certificate(const Binding&b,const uint8_t*bytes,uint64_t length):binding_(b){
        uint64_t need=0;if(!logical_size(b.k,b.n,need)||need!=length||!bytes||b.logical_sha256.size()!=64||
            !std::all_of(b.logical_sha256.begin(),b.logical_sha256.end(),[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');}))
            throw std::runtime_error("certificate bytes/digest contract");
        for(uint64_t off=0;off<length;off+=34){uint16_t h;std::memcpy(&h,bytes+off,2);
            if((h&0x7c00)==0x7c00){if(h&1023)++counts.nan_scales;else if(h&0x8000)++counts.negative_infinity_scales;else ++counts.positive_infinity_scales;continue;}
            const double d=half_value(h);for(int j=0;j<32;++j){int8_t q;std::memcpy(&q,bytes+off+2+j,1);counts.finite_overflow_values+=std::abs(d*int(q))>65504.;}
        }live_=counts.clean();
    }
    void invalidate(){live_=false;}
    bool live()const{return live_;}
    bool matches(const Binding&b)const{
        return live_&&b.allocation==binding_.allocation&&b.capacity==binding_.capacity&&b.generation==binding_.generation&&
          b.model_generation==binding_.model_generation&&b.byte_identity==binding_.byte_identity&&b.device==binding_.device&&b.type==binding_.type&&
          b.k==binding_.k&&b.n==binding_.n&&b.layout==binding_.layout&&b.native==binding_.native&&b.contiguous==binding_.contiguous&&b.logical_sha256==binding_.logical_sha256;
    }
};
inline bool metadata_valid(const Binding&b,int64_t t,uint64_t x_capacity,uint64_t y_capacity,int64_t ld){
    uint64_t wb=0,xb=0,yb=0;
    return b.allocation&&uintptr_t(b.allocation)%2==0&&b.type==8&&b.native&&b.contiguous&&b.layout==1&&b.device>=0&&
      t>=97&&t<=2048&&b.k>0&&b.k<=8192&&b.k%64==0&&b.n>0&&b.n<=16384&&b.n%128==0&&ld>=b.n&&ld<=std::numeric_limits<int>::max()&&
      logical_size(b.k,b.n,wb)&&wb<=b.capacity&&multiply(uint64_t(t),uint64_t(b.k)*4,xb)&&xb<=x_capacity&&
      multiply(uint64_t(t),uint64_t(ld),yb)&&multiply(yb,4,yb)&&yb<=y_capacity;
}
inline bool admit(const Binding&b,const Certificate&c,int64_t t,uint64_t xb,uint64_t yb,int64_t ld){return metadata_valid(b,t,xb,yb,ld)&&c.matches(b);}
}
