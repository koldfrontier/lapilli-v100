// R8 standalone adapter. No engine integration or new CUDA arithmetic.
#pragma once
#include "hy4_profile_r11.hpp"
#include "basalt/kernels/decode_f16.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hy4_r8 {
constexpr size_t MiB = 1024 * 1024;
constexpr size_t X_BYTES = 32 * MiB, W_BYTES = 32 * MiB, WORK_BYTES = 4 * MiB;
constexpr int SLICE = 2048, ALGO = 104, Q8 = 8;
struct Shape { int k, n, t; };
inline bool eligible(Shape s, int type=Q8, bool native=true, bool contiguous=true) {
    return type==Q8 && native && contiguous && s.t>96 && s.t<=2048 &&
        s.k>0 && s.k<=8192 && s.k%64==0 && s.n>0 && s.n%128==0;
}
inline void blas(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status "+std::to_string(int(status)));
}
struct Counters { uint64_t activations=0, decodes=0, gemms=0, products=0; };
struct Slice { int start=0, rows=0; };
// Caller owns one handle, stream and all buffers for this physical device.
// Inputs must already have passed original-source and actual-conversion range
// validation. That validation is NOT included in this screening adapter's time.
// No allocation, ownership transfer, permanent decoded weights or hidden cache.
class Adapter {
    cublasHandle_t h_;
    cudaStream_t stream_;
    uint16_t* x_; uint16_t* w_;
public:
    Counters counts;
    // Recorded only for the first correctness product, before acceptance timing.
    // Fixed storage avoids allocation/logging in every product, including timing.
    std::array<Slice,64> first_product_slices{};
    size_t first_product_slice_count=0;
    Adapter(cublasHandle_t h, cudaStream_t stream, void* x, size_t xb,
            void* w, size_t wb, void* workspace, size_t workb)
        : h_(h),stream_(stream),x_(static_cast<uint16_t*>(x)),w_(static_cast<uint16_t*>(w)) {
        if (!x || !w || !workspace || xb!=X_BYTES || wb!=W_BYTES || workb!=WORK_BYTES ||
            uintptr_t(x)%256 || uintptr_t(w)%256 || uintptr_t(workspace)%256)
            throw std::runtime_error("H external scratch size/alignment contract");
        blas(cublasSetStream(h_,stream_)); // This resets the handle's workspace.
        blas(cublasSetWorkspace(h_,workspace,workb));
        blas(cublasSetPointerMode(h_,CUBLAS_POINTER_MODE_HOST));
        blas(cublasSetMathMode(h_,CUBLAS_DEFAULT_MATH));
        blas(cublasSetAtomicsMode(h_,CUBLAS_ATOMICS_NOT_ALLOWED));
    }
    void convert_x(Shape s, const float* x) {
        const hy4_r11::Scope r11_convert(hy4_r11::Label::ConvertX,hy4_r11::shape(-1,-1,s.k,s.n,s.t,Q8));
        if (!eligible(s)) throw std::runtime_error("H conversion outside eligible shape");
        basalt::kernels::f32_to_f16_sat(x,x_,int64_t(s.k)*s.t,stream_);
        ++counts.activations;
    }
    void decode_slice(Shape s, const void* q, int start, int rows) {
        const hy4_r11::Scope r11_decode(hy4_r11::Label::DecodeW,(uint64_t(uint32_t(start))<<32)|uint32_t(rows));
        if (!eligible(s) || start<0 || rows<=0 || rows>SLICE || start+rows>s.n)
            throw std::runtime_error("H decode outside eligible slice");
        const size_t stride=size_t(s.k/32)*34;
        basalt::kernels::decode_f16(Q8,static_cast<const uint8_t*>(q)+size_t(start)*stride,
                                    int64_t(rows)*s.k,w_,stream_);
        ++counts.decodes;
    }
    // Returns false before any conversion/GEMM for a bypass. Caller executes A.
    bool product(Shape s, const void* q, const float* x, float* y, int ldy) {
        if (!eligible(s)) return false;
        if (!q || !x || !y || ldy<s.n) throw std::runtime_error("H operand contract");
        convert_x(s,x);
        const float one=1.0f, zero=0.0f;
        const bool record=counts.products==0;
        if(record)first_product_slice_count=0;
        for(int start=0;start<s.n;start+=SLICE) {
            int rows=std::min(SLICE,s.n-start);
            decode_slice(s,q,start,rows);
            { const hy4_r11::Scope r11_gemm(hy4_r11::Label::Gemm,(uint64_t(uint32_t(start))<<32)|uint32_t(rows));
            blas(cublasGemmEx(h_,CUBLAS_OP_T,CUBLAS_OP_N,rows,s.t,s.k,
                &one,w_,CUDA_R_16F,s.k,x_,CUDA_R_16F,s.k,&zero,y+start,
                CUDA_R_32F,ldy,CUBLAS_COMPUTE_32F,static_cast<cublasGemmAlgo_t>(ALGO)));
            }
            ++counts.gemms;
            if(record) {
                if(first_product_slice_count==first_product_slices.size())
                    throw std::runtime_error("first product slice evidence capacity exceeded");
                first_product_slices[first_product_slice_count++]={start,rows};
            }
        }
        ++counts.products;
        return true;
    }
};
}
