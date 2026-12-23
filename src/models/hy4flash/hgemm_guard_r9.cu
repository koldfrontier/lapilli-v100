#include "hgemm_guard_r9.h"
namespace hy4_r9 {
namespace {
__global__ void finite_range_scan(const float* x,uint64_t n,Status*status){
    unsigned long long a=0,b=0,c=0,d=0;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x){
        const uint32_t bits=__float_as_uint(x[i]),magnitude=bits&0x7fffffff;
        if(magnitude>0x7f800000)++a;
        else if(magnitude==0x7f800000){if(bits&0x80000000)++c;else ++b;}
        else if(magnitude>0x477fe000)++d;
    }
    if(a)atomicAdd(&status->nan,a);if(b)atomicAdd(&status->positive_infinity,b);
    if(c)atomicAdd(&status->negative_infinity,c);if(d)atomicAdd(&status->finite_out_of_range,d);
}
}
cudaError_t scan_async(const float*x,uint64_t n,Status*status,cudaStream_t stream){
    if(!n)return cudaSuccess;
    unsigned blocks=unsigned(std::min<uint64_t>((n-1)/256+1,1024));
    finite_range_scan<<<blocks,256,0,stream>>>(x,n,status);return cudaGetLastError();
}
}
