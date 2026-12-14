#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mantic::kernels::native_f16 {

// One contiguous group of native experts, with sorted routing rows. All pointers are device pointers. bounds
// has n_experts+1 entries, starts at first_row, ends at first_row+total_rows, and is nondecreasing. row_tokens is
// indexed by those absolute routing-row offsets; its values index x. out and hidden scratch start at row zero.
// max_rows bounds every individual expert's row count. Input, output, weights, and hidden scratch must be disjoint.
// The caller keeps weights, bounds, token IDs, input/output, and scratch alive until this stream finishes.
struct Group {
    const uint8_t* weights = nullptr;
    size_t expert_stride = 0, up_offset = 0, down_offset = 0;
    int gu_type = -1, down_type = -1;
    // Experimental tile64 field planes; never infer a layout from quantization type.
    int layout = 0; // 0: native GGUF blocks, 1: MEP tile64
    int n_embd = 0, n_ff = 0, n_experts = 0, total_rows = 0, max_rows = 0, first_row = 0;
    const int32_t* bounds = nullptr;
    const int32_t* row_tokens = nullptr;
    const float* x = nullptr;
    int ld_x = 0;
    float* out = nullptr;
    int ld_out = 0;
    float swiglu_limit = std::numeric_limits<float>::infinity();
};

enum class Status { failed = -1, unsupported = 0, submitted = 1 };

bool available();
bool supported_type(int type);
// Checks metadata and pointer presence/alignment without reading device memory or submitting work.
// Layout compatibility is separate from the caller's opt-in and row-count performance policy.
bool supported(const Group& group);
// Zero means an invalid/overflowing request. This is the only global intermediate: FP16 hidden activations.
size_t scratch_bytes(int rows, int n_ff);

// CUDA sm80+, IQ1_M/IQ2_XXS/IQ2_XS, dimensions divisible by 256, 2*n_ff <= n_embd. FP16 weight/activation rounding
// and FP32 products. The three kernels run on the supplied stream: gate/up, SwiGLU+H16, then down. H16 is entirely
// materialized before down overwrites the intermediate in out, avoiding cross-row/block alias races.
// unsupported is returned ONLY before any submission. failed preserves the CUDA launch error for the caller;
// asynchronous errors must also be checked at stream completion. No allocation or synchronization occurs here.
Status run(const Group& group, uint16_t* hidden_scratch, size_t hidden_bytes, void* stream);

} // namespace mantic::kernels::native_f16
