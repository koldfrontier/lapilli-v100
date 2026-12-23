// R11 diagnostic only: fixed NVTX names, no CUDA calls or flight-recorder events.
#pragma once
#include "basalt/core/trace.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hy4_r11 {
enum class Label : unsigned {
    Prefill, ChunkTokens, TaggedDirect, TaggedCached, Direct, Cached, Heads,
    CommonQuantize, Admission, Guard, GuardWait, ConvertX, DecodeW, Gemm,
    RoutedDown, SharedGate, SharedUp, SharedDown, Count
};
inline constexpr const char* Names[] = {
    "hy4_r11_prefill", "hy4_r11_chunk_tokens", "hy4_r11_tagged_direct",
    "hy4_r11_tagged_cached", "hy4_r11_unselected_direct", "hy4_r11_cached_mmq",
    "hy4_r11_grouped_heads", "hy4_r11_common_quantize", "hy4_r11_h_decision_route",
    "hy4_r11_h_guard", "hy4_r11_h_guard_wait", "hy4_r11_h_convert_x",
    "hy4_r11_h_decode_w", "hy4_r11_h_gemm", "hy4_r11_routed_down",
    "hy4_r11_shared_gate", "hy4_r11_shared_up", "hy4_r11_shared_down"
};
static_assert(sizeof(Names)/sizeof(Names[0]) == unsigned(Label::Count));
struct Configuration {
    bool enabled = false;
#if BASALT_TRACE_NVTX
    nvtxStringHandle_t strings[unsigned(Label::Count)]{};
#endif
    Configuration() {
#if BASALT_TRACE_NVTX
        const char* e = std::getenv("BASALT_HY4_PROFILE_R11");
        enabled = e && std::strcmp(e, "1") == 0;
        if (enabled) {
            const auto domain = basalt::core::trace::domain();
            for (unsigned i=0; i<unsigned(Label::Count); ++i)
                strings[i] = nvtxDomainRegisterStringA(domain, Names[i]);
        }
#endif
    }
};
inline const Configuration& configuration() { static const Configuration c; return c; }
// Called at GuardedH construction, before prewarm and before any model request.
inline void initialize() { (void) configuration(); }
struct ThreadState { bool active=false; uint64_t request=0; uint32_t chunk=0; };
inline ThreadState& state() { static thread_local ThreadState s; return s; }
inline void request_begin(uint64_t request) { state().request=request; state().chunk=0; }
// Shape payload: T[0:15], caller+1[16:19], layer+1[20:26], K[27:40],
// N[41:55], type[56:61], card[62:63]. Zero caller/layer means untagged.
inline uint64_t shape(int caller,int layer,int k,int n,int t,int type,int card=0) {
    // Invalid diagnostic metadata is explicit, never silently truncated.
    if(caller < -1 || caller > 14 || layer < -1 || layer > 126 || k < 0 || k > 16383 ||
       n < 0 || n > 32767 || t < 0 || t > 65535 || type < 0 || type > 63 || card < 0 || card > 3)
        return UINT64_MAX;
    return (uint64_t(t)&65535) | ((uint64_t(caller+1)&15)<<16) |
           ((uint64_t(layer+1)&127)<<20) | ((uint64_t(k)&16383)<<27) |
           ((uint64_t(n)&32767)<<41) | ((uint64_t(type)&63)<<56) |
           ((uint64_t(card)&3)<<62);
}
inline void push(Label label,uint64_t payload) {
#if BASALT_TRACE_NVTX
    auto a = basalt::core::trace::attrs(basalt::core::trace::Site::kGeneric,0);
    a.message.registered=configuration().strings[unsigned(label)];
    a.payloadType=NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    a.payload.ullValue=payload;
    nvtxDomainRangePushEx(basalt::core::trace::domain(),&a);
#else
    (void) label; (void) payload;
#endif
}
inline void pop() {
#if BASALT_TRACE_NVTX
    nvtxDomainRangePop(basalt::core::trace::domain());
#endif
}
class Scope {
    bool active_;
public:
    explicit Scope(Label label,uint64_t payload=0,bool condition=true)
        :active_(state().active && condition) { if(active_) push(label,payload); }
    ~Scope() { if(active_) pop(); }
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;
};
class Prefill {
    bool prior_,active_;
public:
    Prefill(int n_tokens,int total_tokens):prior_(state().active),active_(configuration().enabled) {
        state().active=active_;
        if(active_) {
            push(Label::Prefill,((state().request&0xffffffffULL)<<32)|++state().chunk);
            push(Label::ChunkTokens,(uint64_t(uint32_t(total_tokens))<<32)|uint32_t(n_tokens));
        }
    }
    ~Prefill() { if(active_) {pop();pop();} state().active=prior_; }
    Prefill(const Prefill&)=delete;
    Prefill& operator=(const Prefill&)=delete;
};
} // namespace hy4_r11
