// src/models/mistral5/kernels/mxfp8_v70.cu - (Lapilli, V100) the MXFP8 products: y[t][r] = sum_k W[r][k] * x[t][k]
// with W in the pack's MXFP8 blocks (128 values: 4 UE8M0 scales + 128 E4M3 codes).
// A simple kernel for Volta (no FP8 tensor cores): every product uses E4M3->f32 codes times the activation values
// and fp32 sums, scaled per block by 2^(UE8M0 - 127) * d.  The decode window's product (mx8_mmvq_v70) reads the
// activations as q8_1 blocks; the prompt chunk's (mx8_quant_f16_v70 + mx8_gemm_v70) keeps the same q8_1 quantization,
// stores each value q * d as fp16 (the q8_1 block's own scale folded in) and reads it as halfs, so a warp's 32 tokens
// cost 3 instructions a block (load, convert, FMA) instead of the decode kernel's per-block rescale.
// The BF16 fallback (bf16w_gemm_v70) is the prompt path's BF16 product where cuBLAS refuses BF16 (Volta).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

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

// E4M3 -> fp32 without the fp8 header's branchy software conversion (a few selects): normal codes by the exponent
// shift, subnormals (exponent 0) as m * 2^-9, the NaN codes 0x7F/0xFF as NaN.  The same bits as e4m3_f32 for every code.
__device__ __forceinline__ float e4m3_fast(uint8_t c) {
    const uint32_t e = (c >> 3) & 0xFu, m = c & 7u;
    const float normal = __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float sub = (float) m * 0.001953125f;   // m * 2^-9
    float v = e == 0u ? sub : normal;
    if (e == 15u && m == 7u) v = __uint_as_float(0x7fc00000u);
    return (c & 0x80u) ? -v : v;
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

// The prompt chunk's activation quantization: one warp per 32-value block, the decode path's q8_1 bits (amax, d =
// amax/127 clamped finite, q = round(x/d)), stored as fp16(q * d) with d the fp16 the q8_1 block would hold.
__global__ void __launch_bounds__(256) mx8_quant_f16_kernel(const float* __restrict__ x, __half* __restrict__ y, int64_t n) {
    const int64_t blk = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    const float xi = x[blk * 32 + lane];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = bk::q8_1_finite(amax / 127.0f);
    const float dh = __half2float(__float2half(d));
    const int8_t q = bk::q8_1_quant(xi, d, amax);
    y[blk * 32 + lane] = __float2half((float) q * dh);
}

// The prompt chunk's product: a block is 8 output rows x 64 tokens (16 warps: warp w takes output row row0 + (w & 7)
// and the token half col0 + 32 * (w >> 3)); lane = k inside the 32-value sub-block, so the 32 tokens' accumulators sit
// in one lane's registers and each x block is read coalesced (32 halfs = 64 bytes).  XR is the bytes of a token's half
// row when the caller knows it (n_in a model width): then each token's load is a constant offset from one base pointer.
template <int XR>
__global__ void __launch_bounds__(512) mx8_gemm_v70_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols, int xrow_rt) {
    const int row0 = blockIdx.x * 8, col0 = blockIdx.y * 64;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = row0 + (warp & 7), tcol0 = col0 + 32 * (warp >> 3);
    if (row >= n_out) return;
    int nt = ncols - tcol0;
    if (nt > 32) nt = 32;
    if (nt <= 0) return;
    const int nblk = n_in / 32;
    const int xrow = XR ? XR : xrow_rt;
    const uint8_t* wrow = W + (size_t) row * (size_t) (n_in / 128) * kMxBlock;
    float acc[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) acc[t] = 0.0f;
    for (int bb = 0; bb < nblk; ++bb) {
        const uint8_t* blk = wrow + (size_t) (bb >> 2) * kMxBlock;
        const int sub = bb & 3;
        const float wsv = e4m3_fast(blk[4 + 32 * sub + lane]) * ue8m0_f32(blk[sub]);
        const __half* xt = reinterpret_cast<const __half*>(X + (size_t) tcol0 * xrow + (size_t) bb * 64) + lane;
        if (nt == 32) {
#pragma unroll
            for (int t = 0; t < 32; ++t) acc[t] = fmaf(wsv, __half2float(xt[(size_t) t * (xrow / 2)]), acc[t]);
        } else {
            for (int t = 0; t < nt; ++t) acc[t] = fmaf(wsv, __half2float(xt[(size_t) t * (xrow / 2)]), acc[t]);
        }
    }
    // the 32 lanes' sums for each token, then lane 0 writes it
    for (int t = 0; t < nt; ++t) {
        float s = acc[t];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) Y[(size_t) (tcol0 + t) * n_out + row] = s;
    }
}

// One output row of the peer's pair for every kind == 2 entry: out[p] = peer[p] (both [pairs][width]).
__global__ void __launch_bounds__(256) peer_merge_rows_kernel(float* __restrict__ out, const float* __restrict__ peer,
                                                              const int32_t* __restrict__ kind, int width) {
    const int p = blockIdx.x;
    if (kind[p] != 2) return;
    for (int c = threadIdx.x; c < width; c += blockDim.x) out[(size_t) p * width + c] = peer[(size_t) p * width + c];
}

// A BF16 matrix [n_out][K] times fp32 rows [ncols][K] to fp32 [ncols][ld_y], on a card without cuBLAS BF16: a 16 x 16
// output tile a block, K in 32-wide shared tiles (x and w both loaded coalesced by the 256 threads).
__global__ void __launch_bounds__(256) bf16w_gemm_v70_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                             float* __restrict__ Y, int K, int n_out, int ncols, int ld_y) {
    __shared__ float xs[16][33], ws[16][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int t0 = blockIdx.x * 16, o0 = blockIdx.y * 16;
    const int t = t0 + tx, o = o0 + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tx + 16 * ty; i < 512; i += 256) {   // each thread loads 2 rows of the 16 x 32 tiles
            const int r = i >> 5, c = i & 31;
            const int tt = t0 + r, oo = o0 + r;
            xs[r][c] = (tt < ncols && k0 + c < K) ? X[(size_t) tt * K + k0 + c] : 0.0f;
            const uint16_t wb = (oo < n_out && k0 + c < K) ? W[(size_t) oo * K + k0 + c] : 0;
            ws[r][c] = __uint_as_float((uint32_t) wb << 16);   // BF16 -> FP32 by the high half
        }
        __syncthreads();
        for (int c = 0; c < 32; ++c) acc = fmaf(xs[tx][c], ws[ty][c], acc);
        __syncthreads();
    }
    if (t < ncols && o < n_out) Y[(size_t) t * ld_y + o] = acc;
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

void mx8_quant_f16_v70(const float* x, void* x_f16, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 != 0 || ncols <= 0) throw std::runtime_error("mistral5 mx8_quant_f16_v70: bad shape");
    const int64_t n = (int64_t) n_in * (int64_t) ncols;
    const int64_t blocks = (n + 31) / 32;
    const unsigned grid = (unsigned) ((blocks + 7) / 8);
    mx8_quant_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, static_cast<__half*>(x_f16), n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 mx8_quant_f16_v70: ") + cudaGetErrorString(e));
}

void mx8_gemm_v70(const void* weights, const void* x_f16, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || ncols <= 0) throw std::runtime_error("mistral5 mx8_gemm_v70: bad shape");
    const dim3 grid((unsigned) ((n_out + 7) / 8), (unsigned) ((ncols + 63) / 64));
    const uint8_t* W = static_cast<const uint8_t*>(weights);
    const uint8_t* X = static_cast<const uint8_t*>(x_f16);
    const cudaStream_t s = (cudaStream_t) stream;
    const int xrow = n_in * 2;
    switch (n_in) {
        case 1536: mx8_gemm_v70_kernel<3072><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
        case 3072: mx8_gemm_v70_kernel<6144><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
        case 4096: mx8_gemm_v70_kernel<8192><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
        case 6144: mx8_gemm_v70_kernel<12288><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
        case 12288: mx8_gemm_v70_kernel<24576><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
        default: mx8_gemm_v70_kernel<0><<<grid, 512, 0, s>>>(W, X, y, n_in, n_out, ncols, xrow); break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 mx8_gemm_v70: ") + cudaGetErrorString(e));
}

void peer_merge_rows_v70(float* out, const float* peer, const int32_t* kind, int64_t pairs, int width, void* stream) {
    if (pairs <= 0 || width <= 0) return;
    peer_merge_rows_kernel<<<(unsigned) pairs, 256, 0, (cudaStream_t) stream>>>(out, peer, kind, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 peer_merge_rows_v70: ") + cudaGetErrorString(e));
}

void bf16w_gemm_v70(const void* w_bf16, const float* x, float* y, int K, int n_out, int ncols, int ld_y, void* stream) {
    if (K <= 0 || n_out <= 0 || ncols <= 0 || ld_y < n_out) throw std::runtime_error("mistral5 bf16w_gemm_v70: bad shape");
    const dim3 grid((unsigned) ((ncols + 15) / 16), (unsigned) ((n_out + 15) / 16));
    bf16w_gemm_v70_kernel<<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(static_cast<const uint16_t*>(w_bf16), x, y, K,
                                                                            n_out, ncols, ld_y);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 bf16w_gemm_v70: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
