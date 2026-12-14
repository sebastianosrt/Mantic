#pragma once

#include "prefill/moe_mmq.hpp"
#include <cstddef>
#include <cstdint>

namespace mantic::prefill::projection {

// Match the prompt arena's conservative MMQ identity-map tile over-read padding.
inline constexpr size_t identity_padding = 512;

// Exactly one IQ1_M projection, the other IQ2_XXS/IQ2_XS, at DS4.1's production geometry.
// MMQ uses Q8 activations; the IQ1_M side retains the existing FP16 cuBLAS arithmetic.
// All storage belongs to the caller and remains live until its stream completes.
struct Expert {
    const uint8_t* weights = nullptr;
    size_t weight_bytes = 0, up_offset = 0, down_offset = 0;
    int gu_type = -1, down_type = -1;
    int n_embd = 0, n_ff = 0, rows = 0, first_row = 0;
    const float* x = nullptr;
    int ld_x = 0, input_rows = 0;
    // row_tokens starts at this expert's first activation; bounds contains [first_row, first_row + rows].
    const int32_t* row_tokens = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* identity = nullptr; // identity[i] = i, including the bounds' absolute indices
    size_t identity_elems = 0;         // at least first_row + rows + identity_padding
    float* out = nullptr;             // rows * n_embd; compact GU temporarily occupies its beginning
    uint16_t* w16 = nullptr;
    size_t w16_elems = 0;
    void* xq = nullptr;
    size_t xq_bytes = 0;
    void* hq = nullptr;
    size_t hq_bytes = 0;
    float swiglu_limit = 0;
    int gu_chunk_rows = 512;
    int down_chunk_rows = 0; // zero: use all available FP16 activation scratch
    bool fused_glu = true;
};

enum class Status { unsupported, submitted, failed };

// Host metadata only; no submission/allocation/device synchronization. Check BEFORE reserving output rows.
bool supported(const Expert& a);
// The caller's cuBLAS handle must already target stream and use host scalar pointer mode.
// Unsupported is returned only before submission. A failure after submission must abort the request, not fall back.
// MMQ's own established error handler remains fatal for MMQ launch errors.
Status run(const Expert& a, mmq::Context& context, void* blas_handle, void* stream);

} // namespace mantic::prefill::projection
