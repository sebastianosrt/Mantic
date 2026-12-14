// Shared DS4.1 row conversion extracted from the inherited EXL3 source.
#include "kernels/cuda/row_conversion.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>

namespace mantic::kernels::row_conversion {
namespace {
std::atomic<int> g_launch_errors{0};
void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "row conversion %s: %s\n", what, cudaGetErrorString(e));
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

__global__ void rows_f16_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ idx, int ncols,
                                uint16_t* __restrict__ out) {
    const int r = blockIdx.y;
    const float* src = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    uint16_t* dst = out + (size_t) r * ncols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncols; c += gridDim.x * blockDim.x)
        dst[c] = __half_as_ushort(__float2half_rn(src[c]));
}
}  // namespace

void to_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0) return;
    rows_f16_kernel<<<dim3((unsigned) std::min(8, (ncols + 255) / 256), (unsigned) nrows), 256, 0, s>>>(x, ldx, idx,
                                                                                                         ncols, out);
    launch_check("rows_f16");
}

int launch_errors() { return g_launch_errors.load(std::memory_order_relaxed); }
}  // namespace mantic::kernels::row_conversion
