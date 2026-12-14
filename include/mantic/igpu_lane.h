// include/mantic/igpu_lane.h - the iGPU LANE: the CPU lane's RAM-tier experts computed by an AMD APU's integrated
// GPU (Ryzen AI Max+ 395: Radeon 8060S, gfx1151) instead of the CPU cores.  The iGPU reads the same DRAM at ~240 GB/s
// (the CPU lane's threads ~75), the RAM tier included: the engine registers its pinned slots with HIP, so nothing is
// copied.  Built with hipcc into libmantic_igpu.so (src/igpu/lane.cpp + the HIP build of fast.cu's expert
// kernels) and loaded at run time by the CUDA engine (src/core/decode.cu, MANTIC_IGPU): a C interface, so
// neither runtime's headers meet the other's.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MANTIC_IGPU_API 2   // mantic_igpu_version() of this interface

typedef int (*mantic_igpu_version_fn)(void);
/// The first HIP device; n_embd / n_ff: the largest of the model (buffers).  0 ok, else err holds why.
typedef int (*mantic_igpu_open_fn)(int n_embd, int n_ff, char* err, int err_n);
/// Make host memory [host, host + bytes) readable by the iGPU (pinned already or not: hipHostRegister, mapped).
typedef int (*mantic_igpu_register_fn)(const void* host, size_t bytes, char* err, int err_n);
/// out[n_embd] = sum_i w[i] * expert_i(x): ne (1..8) experts whose blobs (gate | up | down at down_off) lie in
/// registered memory.  Synchronous.  0 ok; 1 a blob is not in registered memory (nothing done: compute it elsewhere);
/// < 0 an error (the lane should stop).
typedef int (*mantic_igpu_experts_fn)(int gu_type, int d_type, int n_embd, int n_ff, size_t down_off, float limit, int ne,
                                     const void* const* blobs, const float* w, const float* x, float* out);
/// (optional symbol mantic_igpu_experts_q) the same with x given as its q8_1 blocks (n_embd / 32 x 36 bytes, the
/// device's own quantization): no quantize on the lane.
typedef int (*mantic_igpu_experts_q_fn)(int gu_type, int d_type, int n_embd, int n_ff, size_t down_off, float limit,
                                       int ne, const void* const* blobs, const float* w, const void* xq, float* out);
/// (optional symbols) mantic_igpu_experts in two halves: _start queues the call (0) and keeps the lane - xq, when not
/// null, is x's q8_1 as for mantic_igpu_experts_q - or returns 1 (nothing queued); _finish waits for it and writes out
/// (0) or returns 1 (late: compute those experts elsewhere) / < 0 (an error).  Every _start that returned 0 needs its
/// _finish.
typedef int (*mantic_igpu_experts_start_fn)(int gu_type, int d_type, int n_embd, int n_ff, size_t down_off, float limit,
                                           int ne, const void* const* blobs, const float* w, const float* x,
                                           const void* xq);
typedef int (*mantic_igpu_experts_finish_fn)(float* out, int n_embd);
/// (optional symbol mantic_igpu_experts_cols) a verify window's nc (1..8) columns in one call: column c's ne[c] experts
/// (blobs / w at c * 16), its x as q8_1 (xq[c]; else x[c] as floats, quantized on the lane), its weighted sum into
/// out[c].  The same sums as nc mantic_igpu_experts calls, bit for bit, for the cost of one call.  Synchronous.  0 ok;
/// 1 not here (busy, unregistered memory, too many: call it a column at a time); < 0 an error.
typedef int (*mantic_igpu_experts_cols_fn)(int gu_type, int d_type, int n_embd, int n_ff, size_t down_off, float limit,
                                          int nc, const int* ne, const void* const* blobs, const float* w,
                                          const float* const* x, const void* const* xq, float* const* out);
/// Forget a range registered by mantic_igpu_register (before the host frees it).
/// unregister/close terminate the process with exit 3 if draining fails: their void
/// ABI cannot authorize callers to free memory while queued kernels may still use it.
typedef void (*mantic_igpu_unregister_fn)(const void* host);

/// The prompt path's experts on the iGPU (fast's light row kernels): expert i (blob blobs[i], registered) over the
/// rows [r0[i], r0[i] + nr[i]) of [rlo, rhi); row r is token row_tok[r] of x (n_tok rows of n_embd floats).  Gate/up,
/// the clamped swiglu, down: out row r (ld floats apart, ld >= max(n_embd, 2 n_ff)) = expert(x[row_tok[r]]), unweighted.
/// row_tok, x and out are host memory registered with mantic_igpu_register.  Synchronous.  0 ok; 1 not here (a type
/// without the kernels, memory not registered, the lane busy: compute it elsewhere); < 0 an error.
typedef int (*mantic_igpu_rows_fn)(int gu_type, int d_type, int n_embd, int n_ff, size_t down_off, float limit, int ne,
                                  const void* const* blobs, const int* r0, const int* nr, const int* row_tok,
                                  const float* x, int n_tok, int rlo, int rhi, float* out, int ld);
/// Optional prompt ABI; API 2 remains compatible with libraries lacking these symbols.
/// start has the rows arguments. 0 reserves the lane and queues work; 1 queues
/// nothing (busy/unsupported/unregistered). Every successful start needs finish,
/// including cancellation. Keep x, row_tok, out and expert blobs alive and unchanged
/// until finish returns; x and out must be separate for safe CPU fallback.
/// Other compute calls refuse while reserved. Registration/unregister/close wait for
/// finish; do not call those operations on the submitting thread before finish.
/// finish blocks without a timeout; 0 succeeds, -1 means an error with all work
/// drained (fallback is safe), -2 means drain failed: terminate the worker without
/// freeing registered buffers, and restart it; neither fallback nor retry is safe.
/// The same negative return contract applies to start. A second finish returns 1.
typedef mantic_igpu_rows_fn mantic_igpu_rows_start_fn;
/// Optional start with bounded host-mutex acquisition (wait_us clamped 0..2000).
/// Only mutex acquisition waits; an active rows reservation still refuses.
/// No work is submitted before acquiring the mutex, and rows are submitted at
/// most once. The start/finish and negative error contracts above are unchanged.
/// wait_us=0 uses the legacy single try. Keepalive pokes yield to waiting callers.
typedef int (*mantic_igpu_rows_start_wait_fn)(int gu_type, int d_type, int n_embd, int n_ff,
    size_t down_off, float limit, int ne, const void* const* blobs, const int* r0, const int* nr,
    const int* row_tok, const float* x, int n_tok, int rlo, int rhi, float* out, int ld, int wait_us);
typedef struct mantic_igpu_rows_result {
    double elapsed_ms;       // HIP event time, excluding CPU enqueue and join delays
    int kernel;             // 0: row kernels, 1: fused WMMA
    int gu_type, d_type;
} mantic_igpu_rows_result;
typedef int (*mantic_igpu_rows_finish_fn)(mantic_igpu_rows_result* result);
/// Optional, allocation-only prompt scratch reservation before serving. Both
/// compact input and output row counts are bounded by max_rows (1..16384).
/// 0 reserves the exact capacities; device_bytes receives total device scratch.
/// 1 refuses (busy, invalid geometry, or allocation failure), preserving usable
/// prior storage. -1 is a drained runtime error; -2 requires worker termination.
/// Does not register caller buffers, submit kernels, or hold a rows reservation.
typedef int (*mantic_igpu_rows_reserve_fn)(int n_embd, int n_ff, int max_experts, int max_rows,
                                         size_t* device_bytes);
/// A no-op kernel when the lane is idle: called every ~50 us while a decode runs, it keeps the iGPU's clocks up -
/// after 0.3 ms idle a one-expert call took 103 us instead of 57 (Radeon 8060S, power_dpm "auto").
typedef void (*mantic_igpu_poke_fn)(void);
typedef void (*mantic_igpu_close_fn)(void);

#ifdef __cplusplus
}
#endif
