// include/basalt/core/window_sync.hpp - the blocking CUDA waits of the decode path (Lapilli-m5n port).
// lapilli's base predates window_clock: these are plain synchronizations with the same names the mistral5 sources call.
#pragma once

#include <cuda_runtime.h>

namespace basalt::core::window_sync {

inline cudaError_t host_sync(cudaStream_t s) { return cudaStreamSynchronize(s); }
inline cudaError_t host_sync(cudaEvent_t e) { return cudaEventSynchronize(e); }

}  // namespace basalt::core::window_sync
