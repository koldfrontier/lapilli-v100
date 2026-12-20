// src/models/mistral5/kernels/mxfp8_v70.cu - (Lapilli, V100) the decode path's MXFP8 product: y[t][r] = sum_k W[r][k] * x[t][k]
// with W in the pack's MXFP8 blocks (128 values: 4 UE8M0 scales + 128 E4M3 codes) and x as q8_1 activations.
// A simple warp-per-32-value-block kernel for Volta (no FP8 tensor cores): every product uses E4M3->f32 codes times
// the int8 activation values and fp32 sums, scaled per block by 2^(UE8M0 - 127) * d_q8.  Numerically the same product
// as the Blackwell native_mxfp8_mmvq up to the fp32 summation order; not bit-identical.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMxBlock = 132;   // 4 scales + 128 E4M3 codes

__device__ __forceinline__ float ue8m0_f32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;            // NaN scale: 0, as the product's tables decode it
    if (u == 0u) return __uint_as_float(0x00400000u);   // 2^-127
    return __uint_as_float((uint32_t) u << 23);
}

__device__ __forceinline__ float e4m3_f32(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

// One block per (output row, token column): 4 warps, warp w takes the 32-value sub-block w of every 128-value block.
__global__ void __launch_bounds__(128) mx8_mmvq_v70_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    const int row = blockIdx.x, col = blockIdx.y;
    if (row >= n_out || col >= ncols) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint8_t* wrow = W + (size_t) row * (size_t) (n_in / 128) * kMxBlock;
    const uint8_t* xrow = X + (size_t) col * (size_t) (n_in / 32) * 36;   // block_q8_1 = {d, s, 32 int8}
    const int nb = n_in / 128;
    float acc = 0.0f;
    // warp w takes sub-block w (32 values) of every 128-value superblock; all four warps' sums are added below
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t) b * kMxBlock;
        const float wscale = ue8m0_f32(blk[warp]);
        const float wv = e4m3_f32(blk[4 + 32 * warp + lane]);
        const uint8_t* q8 = xrow + (size_t) (4 * b + warp) * 36;
        const float dq = __half2float(*reinterpret_cast<const __half*>(q8));
        const float xv = (float) (int8_t) q8[4 + lane];
        acc += wv * xv * wscale * dq;
    }
    __shared__ float part[4][32];
    part[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += part[w][lane];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) Y[(size_t) col * n_out + row] = s;
    }
}

}  // namespace

void mx8_mmvq_v70(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || ncols <= 0) throw std::runtime_error("mistral5 mx8_mmvq_v70: bad shape");
    const dim3 grid((unsigned) n_out, (unsigned) ncols);
    mx8_mmvq_v70_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(weights),
                                                                static_cast<const uint8_t*>(x_q8_1), y, n_in, n_out, ncols);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 mx8_mmvq_v70: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5