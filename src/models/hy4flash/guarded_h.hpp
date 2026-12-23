#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
namespace basalt::models::hy4flash {
class Hy4Model;
struct DevTensor;
class GuardedHFailure : public std::runtime_error { public: using std::runtime_error::runtime_error; };
enum class HCaller : int { None=-1, RoutedFused=0, RoutedTail=1, AttentionOutput=2, AttentionGate=3 };
// One model/main-device owner, shared by serialized sessions. No prompt lending.
class GuardedH {
    struct Impl; std::unique_ptr<Impl> p_;
public:
    explicit GuardedH(const Hy4Model&, cudaStream_t);
    ~GuardedH();
    GuardedH(const GuardedH&)=delete; GuardedH& operator=(const GuardedH&)=delete;
    void invalidate() noexcept;
    void attach(const Hy4Model&);
    void bind(cudaStream_t);
    void detach(cudaStream_t) noexcept;
    bool product(HCaller,int,const DevTensor*,const float*,float*,int,int,int,
                 bool,cudaStream_t,bool cache_miss=false);
    void excluded(HCaller,bool prefill,bool window) noexcept;
    void request_begin() noexcept;
    void request_end(int flow,const char* flow_name,bool incomplete,int prompt_rows,
                     bool lent,bool ring_active) noexcept;
};
}
