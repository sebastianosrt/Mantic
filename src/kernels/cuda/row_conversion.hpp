#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace mantic::kernels::row_conversion {
// Gather indexed or contiguous F32 rows and round to FP16, preserving row order.
void to_f16(const float* x, int ldx, const int* idx, int nrows, int ncols,
            uint16_t* out, cudaStream_t stream);
// Sticky launch errors, also included in the fast-kernel aggregate.
int launch_errors();
}  // namespace mantic::kernels::row_conversion
