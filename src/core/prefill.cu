#include "kernels/cuda/row_conversion.hpp"
#include "index_replay.hpp"
#include "prefill/host_cost.hpp"
#include "prefill/disk_ring.hpp"
#include "prefill/async_job.hpp"
#include "prefill/executor_policy.hpp"
#include "prefill/executor_calibration.hpp"
#include "prefill/join_cut.hpp"
#include <optional>
// src/core/prefill.cu - the glm5-next batched PROMPT path (Ds41Model members).
//
// The token path (fast_path.cu) reads a prompt one token at a time: every weight of the model crosses the
// memory bus once per token, ~31-55 ms each.  Here a chunk of T tokens goes through one layer at a time:
//
//   * projections are GEMMs - quantized weights dequantized to FP16 into a scratch and multiplied on the tensor
//     cores (cuBLAS), BF16 weights widened to F32 (SGEMM, the router and the hyper-connections stay F32-exact);
//   * the recurrences (KDA's delta rule, the causal convs) walk the chunk inside one kernel, the DSA caches are
//     written for every position before any token of the chunk attends;
//   * the routed experts are grouped by expert: the ones RESIDENT in the VRAM tier are multiplied where they lie
//     (llama.cpp's MMQ over the layer's whole pool partition in one launch - the slot stride is MMQ-addressable,
//     fast::expert_stride), the others are copied from the pinned RAM tier (or read from disk) into a small ring
//     of staging groups on the copy stream while the resident ones compute.
//
// The kernels are the token path's arithmetic (kernels/cuda/batch.hpp); what differs is the projections'
// rounding (FP16 activations instead of q8_1), as between llama.cpp's batched and one-token paths.  The prompt's
// routing also feeds the expert tiers' LFU counts, so the decode that follows starts from this conversation's
// experts.  MANTIC_NO_PREFILL=1 keeps the token-at-a-time prompt (A/B).
#include "engram_pipeline.hpp"
#include "engram_profile.cuh"
#include "fast_state.hpp"
#include "prefill_drain.hpp"
#include "prefill_profile.hpp"
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/attention.hpp"
#include "prefill/layout.hpp"
#include "prefill/unique_rows.hpp"
#include "prefill/route_profile.hpp"
#include "igpu/rows_call.hpp"
#include "igpu/bounded_wait.hpp"

#include "mantic/progress.hpp"
#include "kernels/cpu/kq_avx512.hpp"
#include "kernels/cpu/expert_layout.hpp"
#include "kernels/cpu/iq_avx512.hpp"
#include "kernels/cuda/dequant_bf16.hpp"
#include "kernels/cuda/batch.hpp"
#include "kernels/cuda/elementwise.hpp"
#include "kernels/cuda/native_f16.hpp"
#include "kernels/cuda/ngram.hpp"
#include "kernels/cuda/rope.hpp"
#include "kernels/cuda/iq_kernels.hpp"
#include "prefill/moe_mmq.hpp"
#if defined(MANTIC_PROJECTION_SPLIT)
#include "prefill/expert_projection.hpp"
#endif

#include "ggml.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace mantic::core {

namespace gb = mantic::kernels::batch;
namespace mmq = mantic::prefill::mmq;

namespace {

struct PrefillDrainRuntime {
    using Stream = cudaStream_t;
    static int set_device(int device) { return (int) cudaSetDevice(device); }
    static int synchronize(Stream stream) { return (int) cudaStreamSynchronize(stream); }
    static const char* error_string(int status) { return cudaGetErrorString((cudaError_t) status); }
};

// the RAM free now (MemAvailable; Windows: the smaller of free RAM and free commit), 0 when unknown
int64_t avail_ram_bytes() {
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return (int64_t) kb * 1024;
}

// carves 256-byte-aligned buffers off a base; with base == nullptr it only measures
struct Carve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};

constexpr int kSub = 256;   // the sub-batch the mixers, the dense FFN and the shared expert start from
// prestaging (PrefillState::pbuf): the buffer's slots on one GPU, the chunk from which it is carved, and the fewest
// predicted rows an expert is prestaged for (below that it may not be routed at all)
constexpr int kPreSlots = 160, kPreMinT = 1024, kPreMinRows = 4;
// the MMQ row-id table (iota) carries this many entries past T * n_exp_used: mul_mat_q loads a whole mmq_y tile of
// ids before it checks the row bounds, so a table cut exactly at the last row is read past its end by the last tile
// (a long prompt's / a split's "illegal memory access", cuda-memcheck's out-of-range read; Maya #645's IDS_PAD)
constexpr int kIdsPad = 512;
// resident experts routed by at most kLightRows rows of a chunk take the light kernels (gf::rows_experts) instead of
// MMQ (MANTIC_PREFILL_LIGHT overrides, 0 = MMQ only); their {slot, r0, nr} ride the bounds array from kLightOff
constexpr int kLightRows = 32, kLightOff = 6144, kLightMax = (8192 - kLightOff) / 3;

struct KdaBufs {
    float* proj[3];
    float* conv[3];
    float *fa, *ga, *beta, *g1, *g2;
    uint16_t* out16;
};
KdaBufs carve_kda(Carve& c, size_t T, const Ds41Geometry& g) {
    KdaBufs b{};
    const size_t DI = (size_t) g.d_inner();
    for (int i = 0; i < 3; ++i) b.proj[i] = c.take<float>(T * DI);
    for (int i = 0; i < 3; ++i) b.conv[i] = c.take<float>(T * DI);
    b.fa = c.take<float>(T * (size_t) g.kda_head_dim);
    b.ga = c.take<float>(T * (size_t) g.kda_head_dim);
    b.beta = c.take<float>(T * (size_t) g.n_head);
    b.g1 = c.take<float>(T * DI);
    b.g2 = c.take<float>(T * DI);
    b.out16 = c.take<uint16_t>(T * DI);
    return b;
}

// MMQ reads K in whole tiles of 256 (FP4: 512) values, so with n_ff not a multiple of that (qwen4exp's 640) a down
// matrix's last row reads past the matrix: llama.cpp zeroes that padding at allocation (a garbage FP16 scale there
// times the zero activations is NaN - the prompt's FFN rows had NaN in column n_embd - 1).  The slots' tail bytes
// [off, off + n) of n_exp slots `stride` apart, zeroed before the product (the slot padding is never read otherwise)
__global__ void zero_tails(uint8_t* base, size_t stride, size_t off, int n) {
    uint8_t* p = base + (size_t) blockIdx.x * stride + off;
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = 0;
}
// dst row r = src row tok[r] (n floats each): the host experts' x rows, gathered before they go down
__global__ void gather_rows(const float* __restrict__ src, const int* __restrict__ tok, int rows, int n,
                            float* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float4* a = reinterpret_cast<const float4*>(src + (size_t) tok[r] * n);
    float4* b = reinterpret_cast<float4*>(dst + (size_t) r * n);
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) b[i] = a[i];
}
struct DsaBufs {
    float *qr_raw, *qr, *kv_raw, *ik_raw, *ig_raw, *iw, *q, *iq, *score, *q_abs, *ctx, *attn;
    uint16_t *qr16, *attn16;
    int *cells, *n_sel;
    int score_ld;
};
DsaBufs carve_dsa(Carve& c, size_t T, const Ds41Geometry& g, int max_pools) {
    DsaBufs b{};
    b.qr_raw = c.take<float>(T * g.q_lora);
    b.qr = c.take<float>(T * g.q_lora);
    b.qr16 = c.take<uint16_t>(T * g.q_lora);
    b.kv_raw = c.take<float>(T * g.kv_lora);
    b.ik_raw = c.take<float>(T * g.idx_key);
    b.ig_raw = c.take<float>(T * g.idx_key);
    b.iw = c.take<float>(T * g.idx_heads);
    b.q = c.take<float>(T * (size_t) g.n_head * g.qk_nope);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.cells = c.take<int>(T * (size_t) g.n_sel_max());
    b.n_sel = c.take<int>(T);
    b.score_ld = std::max(1, max_pools);
    b.score = c.take<float>(T * (size_t) b.score_ld);
    b.q_abs = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.ctx = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.attn = c.take<float>(T * (size_t) g.n_head * g.v_head);
    b.attn16 = c.take<uint16_t>(T * (size_t) g.n_head * g.v_head);
    return b;
}

// deepseek4's attention mixer for a sub-batch of T tokens (src/kernels/cuda/attention_common.cu's batched kernels)
struct Ds4Bufs {
    float *qr_raw, *qr, *kv_raw, *ckv, *csc, *ikv, *isc, *iw, *q, *iq, *o, *oa, *score, *refine;
    uint16_t *qr16, *o16, *oa16, *keys;
    int* sel;
    int score_ld, score_rows;
};
Ds4Bufs carve_ds4(Carve& c, size_t T, const Ds41Geometry& g, int max_rows) {
    Ds4Bufs b{};
    const size_t D = (size_t) g.head_dim, HD = (size_t) g.n_head * D, OL = (size_t) g.o_groups * g.o_lora;
    b.qr_raw = c.take<float>(T * g.q_lora);
    b.qr = c.take<float>(T * g.q_lora);
    b.qr16 = c.take<uint16_t>(T * g.q_lora);
    b.kv_raw = c.take<float>(T * D);
    b.ckv = c.take<float>(T * 2 * D);
    b.csc = c.take<float>(T * 2 * D);
    b.ikv = c.take<float>(T * 2 * g.idx_key);
    b.isc = c.take<float>(T * 2 * g.idx_key);
    b.iw = c.take<float>(T * g.idx_heads);
    b.q = c.take<float>(T * HD);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.o = c.take<float>(T * HD);
    b.o16 = c.take<uint16_t>(T * HD);
    b.oa = c.take<float>(T * OL);
    b.oa16 = c.take<uint16_t>(T * OL);
    b.keys = c.take<uint16_t>((T + (size_t) g.n_swa) * D);
    b.score_ld = std::max(1, max_rows);
    // at least 6 rows: deepseek41's ratio-1 rows see up to the whole context (4 rows of max_rows), and the candidate
    // blocks' scratch takes ~1/8 of a row and 2048 ints more - a sub-batch's last few tokens wrote past 4 x their rows
    b.score_rows = (int) std::max<size_t>(T, 6);
    // DS4.1 groups query rows dynamically, so its score scratch need not grow with T * context.
    // Keep other DS4 layouts unchanged: their callers still address one score row per query.
    { b.score_rows = (int)mantic::prefill::dsv41::score_rows(T, (size_t)b.score_ld); }

    b.score = c.take<float>((size_t) b.score_rows * b.score_ld);
    { b.refine = c.take<float>(4 * (size_t)b.score_ld + 2 * T); }
    b.sel = c.take<int>(T * (size_t) g.idx_top_k);
    return b;
}

struct DenseBufs {
    float *dg, *du;
    uint16_t* dh16;
};
DenseBufs carve_dense(Carve& c, size_t T, const Ds41Geometry& g) {
    DenseBufs b{};
    b.dg = c.take<float>(T * g.n_ff_dense);
    b.du = c.take<float>(T * g.n_ff_dense);
    b.dh16 = c.take<uint16_t>(T * g.n_ff_dense);
    return b;
}

// the MoE output rows a layer keeps on the device at once: a WINDOW (each expert set's rows are added into ffn as the
// window fills - moe_combine_add - instead of every routed row living until one combine at the end: 128 KB a token),
// and as many again for the CPU experts' uploaded rows.  At least T rows (one expert never has more than the chunk's
// tokens) and the light kernels' most; never more than the chunk routes.
// (MANTIC_PREFILL_WINDOW=<rows> sets it, at least the floor; 0 = every routed row, the layout before the window)
int moe_window_rows(size_t T, const Ds41Geometry& g) {
    const size_t all = T * (size_t) g.n_exp_used, floor = std::max(T, (size_t) kLightMax * kLightRows);
    static const long long env = [] {
        const char* v = getenv("MANTIC_PREFILL_WINDOW");
        return v ? std::atoll(v) : -1LL;
    }();
    if (env == 0) return (int) all;
    return (int) std::min(all, env > 0 ? std::max(floor, (size_t) env) : floor);
}

// the MoE runs on the WHOLE chunk (every expert's weights are read once per chunk); the shared expert in sub-batches
struct MoeBufs {
    float *logits, *rw, *OUTP, *OUTPc;
    float *sh_g, *sh_u;
    uint16_t* sh16;
    int *ids, *rank, *counts, *base, *row_tok, *pos, *bounds;
    uint8_t *Xq, *Hq;
};
MoeBufs carve_moe(Carve& c, size_t T, size_t sub, const Ds41Geometry& g) {
    MoeBufs b{};
    const size_t rows = T * (size_t) g.n_exp_used;
    const size_t FF = (size_t) g.n_ff_exp * g.n_shared;
    b.logits = c.take<float>(T * g.n_expert);
    b.ids = c.take<int>(rows);
    b.rw = c.take<float>(rows);
    b.rank = c.take<int>(rows);
    b.pos = c.take<int>(rows);
    b.row_tok = c.take<int>(rows);
    b.counts = c.take<int>((size_t) g.n_expert);
    b.base = c.take<int>((size_t) g.n_expert);
    b.bounds = c.take<int>(8192);
    const size_t W = (size_t) moe_window_rows(T, g);
    b.Xq = c.take<uint8_t>(mmq::q8_bytes((int64_t) W, g.n_embd));
    b.Hq = c.take<uint8_t>(mmq::q8_bytes((int64_t) W, g.n_ff_exp));
    // each set's gate/up rows live in its own OUTP rows until the down product, the swiglu over their gate halves
    b.OUTP = c.take<float>(W * g.n_embd);
    b.OUTPc = c.take<float>(W * g.n_embd);
    const size_t ts = std::min(T, sub);   // the shared expert's sub-batch
    b.sh_g = c.take<float>(ts * FF);
    b.sh_u = c.take<float>(ts * FF);
    b.sh16 = c.take<uint16_t>(ts * FF);
    return b;
}

// the mixers' and the dense FFN's sub-batch for chunks of T tokens: kSub, doubled (up to 4096) while their buffers
// stay within what the chunk's MoE buffers take of the union anyway - no extra memory, fewer and larger GEMMs, and
// each projection dequantized to FP16 once a sub-batch instead of once every 256 tokens (a 14.8K chunk: 58 -> 4).
// sub_env (MANTIC_PREFILL_SUB, 16-8192) sets every sub-batch instead; HIP sets it by default (prefill_sub_env).
int shared_sub(int sub_env) {
    if (const char* v = getenv("MANTIC_PREFILL_SHARED_SUB")) return std::clamp(std::atoi(v), 16, 8192);
    return sub_env > 0 ? sub_env : kSub;
}

int mixer_sub(size_t T, const Ds41Geometry& g, bool kda, bool dsa, bool dense, bool moe, int max_pools, int sub_env) {
    if (const char* v = getenv("MANTIC_PREFILL_MIXER_SUB")) return std::clamp(std::atoi(v), 16, 8192);
    if (sub_env > 0) return sub_env;
    size_t room = 0;
    if (moe) { Carve m; carve_moe(m, T, shared_sub(sub_env), g); room = m.off; }
    int ts = kSub;
    for (int t2 = 2 * kSub; t2 <= 4096 && (size_t) t2 <= T; t2 *= 2) {
        size_t need = 0;
        if (kda) { Carve k; carve_kda(k, (size_t) t2, g); need = std::max(need, k.off); }
        if (dsa) { Carve d; g.dsv4() ? (void) carve_ds4(d, (size_t) t2, g, max_pools) : (void) carve_dsa(d, (size_t) t2, g, max_pools); need = std::max(need, d.off); }
        if (dense) { Carve d; carve_dense(d, (size_t) t2, g); need = std::max(need, d.off); }
        if (need > room) break;
        ts = t2;
    }
    return ts;
}

// MANTIC_PREFILL_SUB (16-8192): every sub-batch.  HIP without it: 1024 - mixer_sub keeps 256 there, which left an
// AI PRO R9700's 64 CUs short on the dense prompt projections (DeepSeek V4 8K / 16K prompts 454 / 599 -> 491 / 659
// tok/s, GLM-5.3-Flash Maya-S-v2 448 / 569 -> 505 / 655; 2048 and 4096 no faster); setup wrote 1024 into the configs of
// 20 GB+ Radeons and APUs already
int prefill_sub_env() {
    if (const char* v = getenv("MANTIC_PREFILL_SUB")) return std::clamp(std::atoi(v), 16, 8192);
    return 0;
}

bool v41_mask_packed() {
    // Packing changes the pool's main/tail split and the windowed MoE reduction order.
    // It passed mask parity but failed full-model quality; retain byte masks by default.
    // MANTIC_V41_MASK_PACKED=1 enables the experimental packed layout.
    static const bool packed = [] {
        const char* v = getenv("MANTIC_V41_MASK_PACKED");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return packed;
}

void blas_ck(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "glm prefill: %s: cuBLAS status %d\n", what, (int) st);
}

}  // namespace

struct Ds41Model::PrefillState {
    struct HostExecution {
        mantic_igpu_rows_result result{};
        int status = 1, start_status = 1, input_error = 0;
        bool submitted = false;
        double input_ready_ms = 0, submit_ms = 0, ready_ms = 0, input_wait_ms = 0;
    };
    mantic::prefill::ExecutorMode executor = mantic::prefill::ExecutorMode::legacy;
    mantic::prefill::AsyncJob<HostExecution> host_worker;
    mantic::prefill::ExecutorPolicy executor_policy;
    int executor_reserved_rows = 0;
    bool executor_setup_done = false, executor_copy_failed = false;
    size_t executor_host_bytes = 0, executor_hip_bytes = 0;
    cudaEvent_t executor_input_begin = nullptr, executor_input_end = nullptr;
    mantic::prefill::ExecutorTransferCost executor_transfer;
    struct CopySample {
        cudaEvent_t begin = nullptr, end = nullptr;
        uint64_t bytes = 0, request_id = 0;
        int layer = -1;
        int64_t position = 0;
        bool pending = false, learn = false;
        const char* source = "unknown";
    };
    std::vector<CopySample> executor_copies;
    uint64_t executor_copy_h2d = 0, executor_copy_d2d = 0;
    int copy_begin(cudaStream_t stream, uint64_t bytes, const char* source, bool learn, int layer, int64_t position) {
        if (executor != mantic::prefill::ExecutorMode::balanced_v2 || executor_reserved_rows == 0) return -1;
        for (size_t i = 0; i < executor_copies.size(); ++i) {
            auto& sample = executor_copies[i];
            if (sample.pending) continue;
            if (cudaEventRecord(sample.begin, stream) != cudaSuccess) return -1;
            sample.bytes = bytes; sample.request_id = request; sample.source = source; sample.learn = learn;
            sample.layer = layer; sample.position = position; sample.pending = true;
            return int(i);
        }
        return -1;
    }
    void copy_end(int index, cudaStream_t stream) {
        if (index >= 0 && cudaEventRecord(executor_copies[size_t(index)].end, stream) != cudaSuccess)
            executor_copies[size_t(index)].pending = false;
    }
    cudaEvent_t executor_upload_begin = nullptr, executor_upload_end = nullptr;
    struct ComputeSample {
        cudaEvent_t begin = nullptr, end = nullptr;
        int gu = 0, down = 0, rows = 0, experts = 0;
    };
    std::vector<ComputeSample> executor_compute;
    size_t executor_compute_used = 0;
    struct Observation {
        bool pending = false;
        int gu = 0, down = 0, rows = 0;
        double ready_ms = 0, budget_ms = 0, device_ms = -1, job_ms = -1;
        bool success = false;
        int layer = -1;
        int64_t position = 0;
        uint64_t input_bytes = 0, output_bytes = 0, request_id = 0;
        int tokens = 0;   // the chunk's tokens the job was planned for (the policy's input-delay class)
        int experts = 0;  // the job's experts (the policy's fitted job time)
    } executor_observation;
    void observe_executor() {
        for (auto& sample : executor_copies) {
            if (!sample.pending || cudaEventQuery(sample.end) != cudaSuccess) continue;
            float ms = 0;
            if (cudaEventElapsedTime(&ms, sample.begin, sample.end) != cudaSuccess) continue;
            if (sample.learn) executor_transfer.observe(size_t(sample.bytes), ms);
            if (stats) std::fprintf(stats,
                "{\"kind\":\"executor_copy\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                "\"source\":\"%s\",\"enqueued_bytes\":%llu,\"copy_span_ms\":%.6f,\"bandwidth_sample\":%s}\n",
                (unsigned long long) sample.request_id, profile_device, sample.layer, (long long) sample.position,
                sample.source, (unsigned long long) sample.bytes, ms, sample.learn ? "true" : "false");
            sample.pending = false;
        }
        bool all_ready = true;
        for (size_t i = 0; i < executor_compute_used; ++i) {
            auto& sample = executor_compute[i];
            if (sample.rows == 0) continue;
            if (cudaEventQuery(sample.end) != cudaSuccess) { all_ready = false; continue; }
            float ms = 0;
            if (cudaEventElapsedTime(&ms, sample.begin, sample.end) != cudaSuccess) { all_ready = false; continue; }
            executor_policy.observe_cuda(sample.gu, sample.down, sample.rows, sample.experts, ms);
            sample.rows = 0;
        }
        if (all_ready) executor_compute_used = 0;
        auto& o = executor_observation;
        if (!o.pending || cudaEventQuery(executor_upload_end) != cudaSuccess) return;
        float upload_ms = 0;
        if (cudaEventElapsedTime(&upload_ms, executor_upload_begin, executor_upload_end) != cudaSuccess) return;
        const double now_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        float input_ms = 0;
        const bool input_ok = executor == mantic::prefill::ExecutorMode::balanced_v2 && executor_input_end &&
            cudaEventQuery(executor_input_end) == cudaSuccess &&
            cudaEventElapsedTime(&input_ms, executor_input_begin, executor_input_end) == cudaSuccess;
        executor_policy.observe(o.gu, o.down, o.rows, o.ready_ms, upload_ms, o.budget_ms, o.success,
                                o.device_ms, o.job_ms, now_ms, input_ok ? input_ms : -1.0, o.tokens, o.experts);
        if (executor == mantic::prefill::ExecutorMode::balanced_v2 && stats) {
            std::fprintf(stats,
                "{\"kind\":\"executor_observation\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                "\"gu_type\":%d,\"down_type\":%d,\"rows\":%d,\"input_bytes\":%llu,\"output_bytes\":%llu,"
                "\"input_dma_ms\":%.6f,\"output_dma_ms\":%.6f,\"ready_ms\":%.6f,\"job_ms\":%.6f,"
                "\"device_ms\":%.6f,\"budget_ms\":%.6f,\"budget_miss\":%s,\"success\":%s,\"severe_stall\":%s}\n",
                (unsigned long long) o.request_id, profile_device, o.layer, (long long) o.position, o.gu, o.down, o.rows,
                (unsigned long long) o.input_bytes, (unsigned long long) o.output_bytes,
                input_ok ? input_ms : -1.0f, upload_ms, o.ready_ms, o.job_ms, o.device_ms, o.budget_ms,
                !o.success || o.ready_ms + upload_ms > std::max(o.budget_ms * 1.2, o.budget_ms + 2.0) ? "true" : "false",
                o.success ? "true" : "false",
                mantic::prefill::ExecutorPolicy::severe_stall(o.job_ms, o.budget_ms, o.device_ms) ? "true" : "false");
        }
        o.pending = false;
    }
    int T = 0;                       // tokens per chunk (the load's: what the pinned staging is sized for)
    // ... and the chunk the pool's tail can lend as it is backed NOW (prefill_fit_now: the conversations' rows take
    // the tail's memory from its end), with the prestage slots that go with it; fit_rows: the tail rows it was
    // chosen for (-1: not yet)
    int T_now = 0, NP_cap = 0, fit_rows = -1;
    // --prefill: the chunk and its prestage slots for a lend cap (% of the pool's slots), the cap it was sized with,
    // whether the measured pinned share may still lower it (prefill_settle), and how it reads in the log
    std::function<std::pair<int64_t, int>(int64_t)> choose;
    int64_t lend_pct = 90;
    bool lend_pct_fixed = false;
    int64_t pool_slots = 0;          // updated to the actual pool after DSpark/cache allocation
    bool auto_size = false;
    // the slots a layer the pool keeps while a prompt runs: a route, the spares and 2 - or, on a pool that could lend
    // no chunk at that (an 8 GB card: 9 slots a layer, issue #23), the spares and 1: the prompt stages nearly every
    // expert anyway, and the decode's misses refill the tail after it (keep_small; MANTIC_PREFILL_KEEP sets it)
    int64_t keep = 0, keep_small = 0;
    bool small = false;              // ... the small keep is in use (said once)
    size_t need_min = 0, lend_max = 0;   // a 256-token chunk's bytes, and what the pool can lend at most (the refusal)
    std::string mode;
    int sub_env = 0;                 // MANTIC_PREFILL_SUB: every sub-batch (0: mixer_sub, the shared expert kSub)
    int sh_sub() const { return shared_sub(sub_env); }
    int max_pools = 0;
    cublasHandle_t blas = nullptr;
    void* ws = nullptr;
    std::unique_ptr<mmq::Context> mq;
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    // every device buffer lives in the pool's lendable tail (prefill_bind): valid only while lent
    size_t borrow_bytes = 0, ws_bytes = 0, gbuf_bytes = 0;
    bool lent = false;
    bool has_kda = false, has_dsa = false, has_dense = false, has_moe = false;
    // Current layer only: raw weights are immutable for this model lifetime.
    uint16_t* eng_w16 = nullptr;
    const void* eng_wsrc = nullptr;
    size_t eng_wbytes = 0;
    int eng_wlayer = -1, eng_wtype = -1, eng_wkd = 0, eng_wn = 0;
    bool eng_wallocation_failed = false;
    uint8_t* region = nullptr;       // the pool's lendable tail
    size_t region_bytes = 0;
    int T_bound = 0;                 // the chunk the pointers are carved for (<= T)
    int sub = kSub;                  // ... and its mixer sub-batch (mixer_sub)
    size_t need = 0;                 // ... and the bytes of the region that layout uses
    uint64_t dropped = 0;            // experts the lending evicted from VRAM (cumulative)
    uint64_t moved = 0;              // ... of which a lent slot's expert took a colder one's slot instead
    // per chunk, across layers
    float *R = nullptr, *x = nullptr, *mixer = nullptr, *ffn = nullptr;
    float *pre = nullptr, *post = nullptr, *comb = nullptr, *ss = nullptr, *mix = nullptr;
    float *pre2 = nullptr, *onehot = nullptr;   // deepseek41: the FFN reads' pre (the lag's other half), layer 0's
    std::vector<int32_t> toks_h;                // ... and the chunk's token ids on the host (the Engram / PLE hashes)
    std::vector<int32_t> q4_steps_h;            // qwen4exp: a sub-batch's QSA step records and query positions
    uint16_t* x16 = nullptr;
    int* iota = nullptr;
    uint8_t* v41_rows = nullptr;     // deepseek41: each row's top-k selection and candidate mask (prefill_v41_row)
    uint8_t* uni = nullptr;          // the per-layer region (KDA | DSA | dense | MoE)
    // weight scratch
    uint16_t* w16 = nullptr;
    int64_t w16_elems = 0;
    float* w32 = nullptr;
    int64_t w32_elems = 0;
    // non-resident experts: a ring of NG staging groups of GE slots each (the layer's slot stride apart)
    static constexpr int NG = 3, GE = 4;
    uint8_t* gbuf = nullptr;
    size_t gstride = 0;
    // pinned: the disk reads' landing ring, nland slots of gstride - deep enough that the reader runs a layer's disk
    // experts ahead of the groups that use them (12 slots kept the reader and the GPU waiting on each other: a 16k
    // prompt on Mercury read the NVMe at ~0.7 of its ~2.9 GB/s); MANTIC_PREFILL_LAND=<slots>, at least NG * GE
    uint8_t* gpin = nullptr;
    int nland = NG * GE;
    cudaEvent_t ev_ready[NG] = {}, ev_free[NG] = {};
    std::vector<cudaEvent_t> ev_land;    // a landing slot's copy to the device ran: the reader may refill it
    // pinned host staging
    float* emb_h = nullptr;          // T x n_embd
    int* toks_d = nullptr;           // deepseek4: the chunk's token ids on the device (hash routing)
    unsigned char* img_d = nullptr;  // deepseek41: 1 for the chunk's image rows (they route with exp_probs_b_vl)
    std::vector<unsigned char> img_h;
    bool img_on = false;             // the chunk has an image row (img_d is passed to the router)
    float* hop_h = nullptr;          // 2 x T x hc x n_embd: the split's hand-over (first half), double-buffered
    int* h_counts = nullptr;
    int* h_base = nullptr;
    int* h_bounds = nullptr;
    cudaEvent_t ev_hop = nullptr;
    // stats
    double ms = 0, ms_plan = 0, ms_disk = 0;
    int64_t tokens = 0, chunks = 0;
    // MANTIC_PREFILL_PROF=1: events between the phases of every layer, summed per phase (debug)
    bool prof = false;
    std::vector<cudaEvent_t> pev;
    std::vector<const char*> pname;
    struct PhaseLocation { int layer; int64_t pos; int rows; };
    std::vector<PhaseLocation> ploc;
    prefill_detail::DetailSpans<engram_detail::CudaProfileRuntime> detail_spans;
    FILE* stats = nullptr;
    uint64_t request = 0;
    int profile_device = 0, profile_layer = -1, profile_rows = 0;
    int64_t profile_pos = 0;
    uint64_t dq_experts = 0, dq_rows = 0, mmq_experts = 0, mmq_rows = 0;
    uint64_t native_experts = 0, native_rows = 0;
    uint64_t split_gu_experts = 0, split_gu_rows = 0, split_down_experts = 0, split_down_rows = 0;
    uint64_t host_rows = 0, hip_rows = 0, hip_fallbacks = 0;
    size_t dense_span(const char* name, const char* parent, int layer, int64_t pos, int rows, cudaStream_t stream) {
        static const int selected = [] {
            const char* value = getenv("MANTIC_DS41_DENSE_DETAIL_LAYER");
            if (!value) return -2;
            char* end = nullptr;
            const long layer = std::strtol(value, &end, 10);
            return end == value || *end || layer < -1 || layer > 4096 ? -2 : int(layer);
        }();
        return detail_spans.begin(stats && (selected == -1 || selected == layer), name, parent, layer, pos, rows, stream);
    }
    const uint16_t* dense_weights(const WSlot& weight, int N, int K, int first, int count,
                                  const char* parent, int layer, int64_t pos, int rows, cudaStream_t stream) {
        uint16_t* destination = w16;
        const auto span = dense_span("dense_dequant", parent, layer, pos, rows, stream);
        if (weight.type == gf::kTypeBF16)
            gb::bf16_to_f16(static_cast<const uint16_t*>(weight.q) + size_t(first) * K, destination, int64_t(count) * K, stream);
        else if (weight.type == gf::kTypeF32)
            gb::f32_to_f16(static_cast<const float*>(weight.q) + size_t(first) * K, destination, int64_t(count) * K, stream);
        else mantic::kernels::dequant_f16(weight.type, weight.q, first, count, K, destination, stream);
        detail_spans.end(span, stream);
        return destination;
    }
    ~PrefillState() { if (stats) std::fclose(stats); }
    void host_span(const char* phase, std::chrono::steady_clock::time_point start) {
        if (!stats) return;
        const auto end = std::chrono::steady_clock::now();
        std::fprintf(stats, "{\"kind\":\"host_phase\",\"request\":%llu,\"device\":%d,\"layer\":%d,"
            "\"position\":%lld,\"phase\":\"%s\",\"nested\":true,\"wall_ms\":%.6f,\"end_ms\":%.6f}\n",
            (unsigned long long) request, profile_device, profile_layer, (long long) profile_pos, phase,
            std::chrono::duration<double, std::milli>(end - start).count(),
            std::chrono::duration<double, std::milli>(end.time_since_epoch()).count());
        std::fflush(stats);
    }
    size_t pn = 0;
    std::map<std::string, double> pacc;
    void mark(const char* nm, cudaStream_t st) {
        if (!prof) return;
        if (pn >= pev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            pev.push_back(e);
            pname.push_back(nm);
            ploc.push_back({});
        }
        cudaEventRecord(pev[pn], st);
        pname[pn] = nm;
        ploc[pn] = {profile_layer, profile_pos, profile_rows};
        ++pn;
    }
    void collect() {
        if (!prof || pn == 0) return;
        const bool stream_complete = cudaEventSynchronize(pev[pn - 1]) == cudaSuccess;
        for (size_t i = 1; i < pn; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, pev[i - 1], pev[i]) == cudaSuccess) {
                pacc[pname[i]] += t;
                if (stats) std::fprintf(stats,
                    "{\"kind\":\"phase\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,\"rows\":%d,\"phase\":\"%s\",\"stream_ms\":%.6f}\n",
                    (unsigned long long) request, profile_device, ploc[i].layer, (long long) ploc[i].pos,
                    ploc[i].rows, pname[i], (double) t);
            }
        }
        // Supplemental intervals are nested inside their parent phases. Preserve the
        // aggregate and legacy pacc totals; consumers must not add both levels.
        if (stats) detail_spans.collect(stream_complete, [&](const auto& span, double ms, bool valid) {
            std::fprintf(stats,
                "{\"kind\":\"phase\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,\"rows\":%d,"
                "\"phase\":\"%s\",\"stream_ms\":%.6f,\"parent_phase\":\"%s\",\"nested\":true,\"timing_valid\":%s}\n",
                (unsigned long long) request, profile_device, span.layer, (long long) span.position,
                span.rows, span.name, ms, span.parent, valid ? "true" : "false");
        });
        if (stats) std::fflush(stats);
        pn = 0;
    }
    uint64_t staged_ram = 0, staged_vram = 0, staged_disk = 0, rows_resident = 0, rows_staged = 0, disk_issued = 0;
    // the prompt's CPU experts: x and the rows' tokens down, the outputs up, on their own stream.  ev_xd: xs's copies
    // done - the host waits for it, not for the stream (HIP on an AI PRO R9700 runs every stream in one hardware queue,
    // and a stream's synchronize there waited out the layer's whole PCIe staging queued after: ~120-150 ms a layer)
    cudaStream_t xs = nullptr;
    cudaEvent_t ev_x = nullptr, ev_out = nullptr, ev_xd = nullptr;
    float* x_h = nullptr;
    size_t x_h_n = 0;
    int* rt_h = nullptr;
    int* id_h = nullptr;      // the distinct original token ids, in compact input order
    int x_tokens = 0;        // immutable x_h input rows; rt_h maps expert routes into them
    std::vector<int> token_to_compact;
    float* out_h = nullptr;
    size_t rows_h_n = 0;
    std::vector<uint8_t> c_act, c_hq, c_pack;
    std::vector<float> c_ff;
    uint64_t cpu_experts = 0, cpu_rows = 0;
    double ms_cpu = 0, row_ms = 0.05;   // row_ms: the host's cost of a row, learned (the split's estimate)
    // the host experts on the iGPU (mantic_igpu_rows): its own cost of a row (learned) and of an expert; the host
    // buffers it reads and writes (registered with it)
    double row_ms_ig = 0.009, fix_ms_ig = 0.045;
    std::map<std::pair<int, int>, double> hip_row_ms; // learned only from successful HIP work, by quant types
    mantic::prefill::HostCost host_cost;
    uint64_t ig_experts = 0, ig_rows = 0;
    std::vector<const void*> ig_reg;
    // the split's balance, learned: the host's estimates times kappa, nudged each layer by the host's time over the
    // copy stream's (ev_c0 .. ev_c1: the staged copies) - the two lanes should end together
    double kappa = 1.0;
    cudaEvent_t ev_c0 = nullptr, ev_c1 = nullptr;
    // PRESTAGING (one GPU): the copy stream idles while a layer's mixer runs (~30% of a long prompt on a 3090), so
    // the next MoE layer's likely experts - RAM-tier ones, by predicted rows - are copied then, into a buffer of NP
    // slots that every layer reuses (one slot serves each layer: worth ~a slot per layer of the pool it is borrowed
    // from, for the cost of one).  The plan computes the ones its routing hit from there and splits the rest between
    // the CPU and PCIe as before; copies still in flight at the plan count against the PCIe side.
    int NP = 0;                           // slots (of the largest MoE layer stride)
    size_t pbuf_bytes = 0;
    size_t pbuf_carved = 0;               // ... of which this chunk's carve took (prefill_carve; the prestage's cap)
    uint8_t* pbuf = nullptr;              // carved for chunks of kPreMinT tokens and more
    int pre_layer = -1;                   // the layer whose experts pbuf holds (or is receiving)
    std::vector<int> pre_e;               // ... in slot order
    static constexpr int kPreEv = 8;      // an event every kPreEv copies: how far they are at the plan
    std::vector<cudaEvent_t> ev_pdone;
    cudaEvent_t ev_pready = nullptr, ev_pfree = nullptr, ev_pstart = nullptr;
    // MANTIC_PRESTAGE_ADAPT=1 (experimental): how many a layer prestages, in experts per chunk token by mixer
    // (KDA, DSA), learned from its lanes - the copy stream idle before the plan: more; the CPU done before copies the
    // plan could not move to it: fewer (0: unset).  Off: every layer fills the buffer
    double pre_rate[2] = {0.0, 0.0};
    double copy_ms = 0.0;                 // a prestage copy's time, measured (the split's PCIe estimate)
    std::vector<std::vector<int>> last_cnt;   // per layer: the routing of its last chunk (half the prediction)
    uint64_t pre_issued = 0, pre_hit = 0, pre_rows = 0;
    // MANTIC_PREFILL_TRACE=1 (debug): per MoE layer of a chunk, when its lanes ended - printed after the chunk
    struct Tr {
        cudaEvent_t start = nullptr, plan = nullptr, pre = nullptr, c1 = nullptr, end = nullptr;
        int pre_n = 0, pre_left = 0, grp = 0, ncpu = 0, crows = 0;
        double dl = 0, dcpu = 0;
        bool on = false;
    };
    bool trace = false;
    std::vector<Tr> tr;
};

int Ds41Model::prefill_chunk() const { return pf_ ? (pf_->T_now > 0 ? pf_->T_now : pf_->T) : 0; }

// The chunk the pool's tail can lend as it is backed now.  The load chose the chunk and its prestage buffer for the
// whole tail (prefill_setup, prefill_fit_pool).  The conversations' attention-cache rows take the tail's memory from
// its end as they grow (cache.cu: elastic_sync), so a prompt is read in what is left: the same choice, made for the
// slots a layer has at this moment - never more than the load's, whose pinned staging and events it uses.  It is
// made whenever the tail's backing changes (and not in between: a chunk is part of a checkpoint's geometry).
// load: the load's own choice has just been settled - what follows is measured against it.
void Ds41Model::prefill_fit_now(bool load) {
    PrefillState* S = pf_;
    if (S == nullptr || tail_range_ < 0 || !S->choose) return;
    if (load) {
        S->NP_cap = S->NP;
        S->T_now = S->T;
        S->fit_rows = -1;
    }
    const int rows = tail_rows_now();
    if (rows == S->fit_rows) return;
    const int before = S->T_now > 0 ? S->T_now : S->T;
    S->fit_rows = rows;
    int T = S->T, np = S->NP_cap;
    if (rows < tail_.rows()) {
        // (choose reads the pool's slots a layer and settles the keep and the refusal's sizes: those stay the load's)
        const int64_t slots0 = S->pool_slots, keep0 = S->keep;
        const size_t need0 = S->need_min, lend0 = S->lend_max;
        const bool small0 = S->small;
        S->pool_slots = keep0 + rows;
        S->small = true;   // (said at the load or not at all)
        const auto pick = S->choose(S->lend_pct);
        const bool full_keep = S->keep == keep0;
        S->pool_slots = slots0;
        S->keep = keep0;
        S->need_min = need0;
        S->lend_max = lend0;
        S->small = small0;
        T = full_keep ? (int) std::min<int64_t>(S->T, pick.first) : 0;
        np = std::min(S->NP_cap, pick.second);
    }
    S->T_now = T;
    if (T <= 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the pool's tail (%d of %d slot rows) can lend no prompt chunk\n", dev_,
                     rows, tail_.rows());
        return;
    }
    S->NP = np;
    S->pbuf_bytes = (size_t) np * S->gstride;
    {
        const auto pu = prefill_bytes_for((size_t) T);
        Carve c;
        c.take<uint8_t>(pu.first + pu.second);
        c.take<uint16_t>((size_t) S->w16_elems);
        c.take<float>((size_t) S->w32_elems);
        c.take<uint8_t>(S->ws_bytes);
        c.take<uint8_t>(S->gbuf_bytes);
        c.take<uint8_t>(S->pbuf_bytes);
        S->borrow_bytes = c.off;
    }
    if (T != before)
        std::fprintf(stderr, "glm prefill: CUDA%d the pool's tail has %d of %d slot rows: prompt chunks of %d tokens "
                             "(%d), borrowing %.0f MB, prestage %d experts\n", dev_, rows, tail_.rows(), T, before,
                     (double) S->borrow_bytes / 1048576.0, np);
}

bool Ds41Model::prefill_lent() const { return pf_ != nullptr && pf_->lent; }

// The tail rows the prompt path needs for chunks of `chunk` tokens (the load's chunk when that is smaller): what
// the conversations' rows leave it at least (cache.cu: tail_budget).  0: no prompt path.
int Ds41Model::prefill_floor_rows(int chunk) {
    PrefillState* S = pf_;
    if (S == nullptr || !S->choose) return 0;
    const int want = std::min(chunk, S->T);
    const int64_t slots0 = S->pool_slots, keep0 = S->keep;
    const size_t need0 = S->need_min, lend0 = S->lend_max;
    const bool small0 = S->small;
    int lo = 1, hi = (int) std::max<int64_t>(1, slots0 - keep0), best = hi;
    while (lo <= hi) {   // (a chunk never shrinks when the pool grows)
        const int mid = lo + (hi - lo) / 2;
        S->pool_slots = keep0 + mid;
        S->small = true;   // (said at the load or not at all)
        const auto pick = S->choose(S->lend_pct);
        const bool ok = S->keep == keep0 && pick.first >= want;
        S->keep = keep0;
        S->small = small0;
        if (ok) {
            best = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    S->pool_slots = slots0;
    S->keep = keep0;
    S->need_min = need0;
    S->lend_max = lend0;
    S->small = small0;
    return best;
}

// --prefill as the engine reads it: MANTIC_PREFILL (generate sets it from the config's args), unset = auto;
// MANTIC_PREFILL_CHUNK=N (the older knob) is --prefill N
static std::string prefill_mode() {
    if (const char* c = getenv("MANTIC_PREFILL_CHUNK"); c != nullptr && c[0]) return c;
    if (const char* v = getenv("MANTIC_PREFILL"); v != nullptr && v[0]) return v;
    return "auto";
}

// a split's chunks are its smallest part's (prefill()): a part set up for longer ones keeps its pinned staging to that
// (a 24 GB card sized for 32K tokens beside a 16 GB card's 22K would pin ~1.5 GB of hop and embedding rows no chunk
// uses)
void Ds41Model::prefill_cap(int T, const char* why) {
    PrefillState* S = pf_;
    if (S == nullptr || S->T <= T) return;
    const size_t E = (size_t) g_.n_embd;
    const bool hop = S->hop_h != nullptr;
    cudaSetDevice(dev_);
    cudaFreeHost(S->emb_h);
    S->emb_h = nullptr;
    if (hop) cudaFreeHost(S->hop_h);
    S->hop_h = nullptr;
    if (cudaHostAlloc((void**) &S->emb_h, (size_t) T * E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        (hop && cudaHostAlloc((void**) &S->hop_h, (size_t) 2 * T * 4 * E * sizeof(float), cudaHostAllocDefault) !=
                    cudaSuccess)) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d pinned staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return;
    }
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (%s)\n", dev_, T, why);
    S->T = T;
}

// Strata's lend cap, settled once the RAM tier exists (prefill_setup sized the chunk with its 90): 90% of the pool's
// slots when at least 90% of this card's expert bytes are held pinned - in the VRAM pool or the RAM tier, whose copies
// are DMA - else 85% (the rest comes from the disk through host copies, the limit there: lending more only streams
// more through them)
void Ds41Model::prefill_settle(double pinned_share) {
    PrefillState* S = pf_;
    if (S == nullptr || S->lend_pct_fixed || pinned_share >= 0.9) return;
    S->lend_pct = 85;
    const auto pick = S->choose(S->lend_pct);
    std::fprintf(stderr, "glm prefill: CUDA%d %.0f%% of the experts' bytes are held pinned: the pool lends at most 85%% "
                         "of its slots\n", dev_, 100.0 * pinned_share);
    if (pick.first == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool can lend no prompt chunk at 85%% (a 256-token chunk needs "
                             "%zu MB, it can lend %zu MB) - token by token\n", dev_, S->need_min >> 20, S->lend_max >> 20);
        prefill_destroy();
        return;
    }
    if (pick.first >= S->T) return;
    S->NP = std::min(S->NP, pick.second);
    S->pbuf_bytes = (size_t) S->NP * S->gstride;
    prefill_cap((int) pick.first, "--prefill auto at 85%");
}

// routed experts MMQ does not read (IQ1_M: ISTA-DASLab's GSQ-RCO V4.1 quants) whose rows dequant_f16 decodes: the
// prompt path decodes each such expert to FP16 once and multiplies it by cuBLAS (run_blas_dq) - the idea of Strata
// 0.2.4's gfx12 i-quant tiles and Maya's DS4_FAT_ROWS (a prompt expert's weights decoded once, not once per row tile)
static bool mmq_layer(int gu, int d) { return mmq::supported(gu) && mmq::supported(d); }
// (IQ1_S too: MMQ reads it, but a layer that pairs it with IQ1_M - ten layers of the IQ1_M checkpoint, --small - has a
// half MMQ cannot read, and without the decode both halves would take the whole prompt token by token)
static bool deq_expert_type(int t) {
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 29 ||
           mantic::kernels::dequant_bf16_supported(t);
}
// rows a decoded expert's FP16 activations take beside its 2 n_ff x n_embd gate/up (run_blas_dq's X16)
static constexpr int64_t kDqRows = 512;

// the weight scratch the prompt path keeps beside a chunk's rows: {BF16 elements, F32 elements}.  deq: a layer's
// experts go through run_blas_dq (their decoded gate/up and kDqRows activation rows)
static std::pair<int64_t, int64_t> weight_scratch(const Ds41Geometry& g, bool has_dsa, bool deq = false) {
    const int64_t E = g.n_embd;
    int64_t w32 = 2 << 20;
    if (has_dsa)
        w32 = std::max<int64_t>({w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, (int64_t) g.n_head * g.v_head * g.kv_lora});
    int64_t w16 = std::max<int64_t>((int64_t) g.d_inner() * E, (int64_t) 2048 * E);
    if (deq) w16 = std::max<int64_t>(w16, ((int64_t) 2 * g.n_ff_exp + kDqRows) * E);
    return {w16, w32};
}
static constexpr size_t kPfWorkspace = (size_t) 16 << 20;   // cuBLAS

// ---------------------------------------------------------------- setup
bool Ds41Model::prefill_setup(std::string& err) {
    (void) err;
    if (getenv("MANTIC_NO_PREFILL") != nullptr) return true;
    if (prefill_mode() != "auto" && std::atoll(prefill_mode().c_str()) <= 0) {
        std::fprintf(stderr, "glm prefill: --prefill %s: the prompt runs token by token\n", prefill_mode().c_str());
        return true;
    }
    if (!mmq::built()) {
        std::fprintf(stderr, "glm prefill: this build has no MMQ kernels - the prompt runs token by token\n");
        return true;
    }
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    bool has_kda = false, has_dsa = false, has_moe = false, has_dense = false, has_deq = false, v41_tok = false;
    size_t gstride = 0;
    std::string why;
    const auto deq_ok = [&](const WSlot& w, const char* nm, int il) {
        // (qwen4exp: the i-quant projections too - hgemm_q's dequant_f16 takes them)
        const bool iq = g.q4x && (w.type == 16 || w.type == 17 || w.type == 18 || w.type == 21 || w.type == 22 ||
                                  w.type == 29);
        // (qwen35 / qwen4exp: F32 rows too - unsloth's Qwen3.8 UD files keep ssm_alpha / ssm_beta F32 where ISTA's are
        // BF16, and hgemm_q widens F32 to FP16 as it does the injects; issue #25: they dropped the whole prompt path)
        const bool f32 = g.qwen35() && w.type == gf::kTypeF32;
        if (w.q == nullptr || (w.type != gf::kTypeBF16 && !iq && !f32 &&
                               !mantic::kernels::dequant_bf16_supported(w.type)))
            why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        {
            // deepseek41: the attention's projections batched (prefill_v41_mixer) when every one dequantizes, else
            // the token path's attention a token at a time (fast_dsv41_attn); MANTIC_V41_BATCH=0: always the latter
            const size_t before = why.size();
            deq_ok(Ly.q_a, "attn_q_a", il);
            deq_ok(Ly.q_b, "attn_q_b", il);
            deq_ok(Ly.kv, "attn_kv", il);
            deq_ok(Ly.out_a, "attn_output_a", il);
            deq_ok(Ly.out_b, "attn_output_b", il);
            if (Ly.kv_src) {
                deq_ok(Ly.comp_kv, "attn_compressor_kv", il);
                if (Ly.ratio == 2) deq_ok(Ly.comp_gate, "attn_compressor_gate", il);
            }
            if (Ly.idx_src) deq_ok(Ly.idx_q_b_q, "indexer.attn_q_b", il);
            if (why.size() != before) {
                v41_tok = true;
                why.resize(before);
            }
            // (the prompt's Engram rows have one path, engram_kv as a GEMM a block - prefill_v41_engram_block: an
            //  engram_kv that does not dequantize leaves the model without a prompt path, as an expert type would)
            if (Ly.eng >= 0) deq_ok(Ly.eng_kv, "engram_kv", il);
        }

        if (Ly.moe) {
            has_moe = true;
            deq_ok(Ly.sh_gate, "ffn_gate_shexp", il);
            deq_ok(Ly.sh_up, "ffn_up_shexp", il);
            deq_ok(Ly.sh_down, "ffn_down_shexp", il);
            if (!mmq_layer(Ly.gu_type, Ly.d_type)) {
                if (deq_expert_type(Ly.gu_type) && deq_expert_type(Ly.d_type))
                    has_deq = true;   // (run_blas_dq)
                else
                    why += "blk." + std::to_string(il) + " experts (types " + std::to_string(Ly.gu_type) + "/" +
                           std::to_string(Ly.d_type) + ") ";
            }
            gstride = std::max(gstride, fast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type));
        } else {
            has_dense = true;
            deq_ok(Ly.ffn_gate, "ffn_gate", il);
            deq_ok(Ly.ffn_up, "ffn_up", il);
            deq_ok(Ly.ffn_down, "ffn_down", il);
        }
    }
    if (!why.empty()) {
        std::fprintf(stderr, "glm prefill: CUDA%d has no prompt path (not covered: %s) - token by token\n", dev_,
                     why.substr(0, 400).c_str());
        return true;
    }
    {
        static const bool batch_env = [] { const char* v = getenv("MANTIC_V41_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
        has_dsa = batch_env && !v41_tok;   // (the mixer's buffers: carve_ds4's)
        std::fprintf(stderr, "glm prefill: CUDA%d deepseek41 attention %s\n", dev_,
                     has_dsa ? "projections batched" : v41_tok ? "a token at a time (a weight type without an FP16 decode)"
                                                               : "a token at a time (MANTIC_V41_BATCH=0)");
        // The Engram GEMM works on the batched mixer's buffers: without them a prompt's rows have no path, and the
        // prompt runs token by token as a whole (the token path's Engram: 48 rows and a GEMV a token).
        if (g.v41 && !has_dsa) {
            std::fprintf(stderr, "glm prefill: CUDA%d has no prompt path (the Engram rows need the batched attention "
                                 "projections) - token by token\n", dev_);
            return true;
        }
    }

    auto* S = new PrefillState();
    pf_ = S;
    if (g.v41 && n_parts_ == 1)
        S->executor = mantic::prefill::executor_mode(std::getenv("MANTIC_PREFILL_EXECUTOR"));
    S->has_kda = has_kda;
    S->has_dsa = has_dsa;
    S->has_dense = has_dense;
    S->has_moe = has_moe;
    S->max_pools = (int) std::max<int64_t>(1, max_ctx_ / g.idx_kpool);
    S->sub_env = prefill_sub_env();
    S->prof = getenv("MANTIC_PREFILL_PROF") != nullptr;
    S->profile_device = dev_;
    if (const char* path = getenv("MANTIC_PREFILL_STATS"); path && path[0]) {
        S->stats = std::fopen(path, "a");
        if (S->stats) {
            std::setvbuf(S->stats, nullptr, _IOLBF, 0);
            S->prof = true;
        } else std::fprintf(stderr, "glm prefill: cannot open statistics file %s\n", path);
    }
    S->gstride = gstride;

    // ---- sizes: the chunk T from the budget (per device)
    const int64_t E = g.n_embd;
    const auto wsc = weight_scratch(g, has_dsa, has_deq);
    if (has_deq)
        std::fprintf(stderr, "glm prefill: CUDA%d experts without MMQ (IQ1_M ...) decoded to FP16 once each, then cuBLAS\n", dev_);
    const int64_t w16_elems = wsc.first, w32_elems = wsc.second;
    const size_t ws_bytes = kPfWorkspace;
    // ---- the chunk T, as Strata's --prefill (the config's args; MANTIC_PREFILL, unset = auto).  `auto`: the
    // largest chunk on the 256-token grid, up to 32768 on one GPU and 8192 on a split (each the faster there: one V100,
    // 26K-token prompts 559 tok/s at 32768 against 367 at 8192; two V100s 709 at 8192 against 551 at 32768), whose
    // buffers the expert pool fast_setup carves next can lend.
    // The pool lends at most MANTIC_PREFILL_LEND_PCT of its slots - Strata's 90 when at least 90% of the expert bytes
    // are held pinned (the copies are DMA), 85 when host copies are the limit; that share is known once the RAM tier
    // exists, so the chunk is sized with 90 here and prefill_settle() takes it down to 85's when the share falls short
    // - and keeps every layer a route's experts and the spares (fast_setup's floor).  The prestage buffer is Strata's
    // ring and comes out of the same loan: the chunk is the largest that leaves it whole, else the largest that leaves
    // it 16 slots, else none.  A number N: chunks of N tokens, halved until the pool can lend them (only the floor
    // applies - the operator's number).  A split reads in its smallest part's chunk (load_pack_split).
    // MANTIC_PREFILL_MB=<MB> fixes what may be lent.
    const std::string mode = prefill_mode();
    const bool is_auto = mode == "auto";
    int64_t auto_max = n_parts_ == 1 ? 32768 : 8192;
    // Unlike an explicit --prefill N, raising only the auto ceiling preserves
    // the lending percentage, decode reserve, and preferred prestaging ring.
    if (const char* v = getenv("MANTIC_PREFILL_AUTO_MAX")) {
        const int64_t requested = std::atoll(v);
        if (requested >= 256) auto_max = std::min<int64_t>(requested, max_ctx_);
    }
    const int64_t ceiling = is_auto ? auto_max : (int64_t) std::atoll(mode.c_str());
    // the pool to come: `per` slots a layer over the tier layers, as fast_setup sizes it from the same free VRAM
    size_t dev_free = 0, dev_total = 0;
    cudaMemGetInfo(&dev_free, &dev_total);
    size_t avail = pool_avail(dev_free, dev_total);
    avail = avail > pool_reserve_unseen_ ? avail - pool_reserve_unseen_ : 0;   // (as fast_setup takes it off)
    size_t blob_sum = 0, stride_sum = 0;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.moe) continue;
        blob_sum += Ly.blob;
        stride_sum += fast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type);
    }
    int64_t per = std::min<int64_t>(g.n_expert, (int64_t) (avail / std::max<size_t>(1, blob_sum)));
    while (per > 0 && (size_t) per * stride_sum > avail) --per;
    S->pool_slots = per;
    S->auto_size = is_auto;
    // what every layer keeps from the prompt: a route's experts, the spares and 2 (fast_setup's floor).  A pool that
    // can lend no chunk at that keeps only the spares and 1 instead (issue #23: an 8 GB RTX A2000 ran Ornith-1.5-122B
    // IQ3_XXS with 9 slots a layer - no chunk against a keep of 13, 16 tok/s token by token.  A prompt runs alone and
    // stages nearly every expert of a layer whatever the pool holds, so its residents are worth little to it, and the
    // decode's misses refill the tail after it - 9 slots x 48 layers x 3.4 MB = 1.5 GB, a fraction of a second).
    // MANTIC_PREFILL_KEEP=<slots> sets that small keep (1..); the full keep stays first whenever it lends a chunk
    const int64_t keep_full = g.n_exp_used + gf::kSpares + 2;
    S->keep = keep_full;
    S->keep_small = std::min<int64_t>(keep_full, gf::kSpares + 1);
    if (const char* v = getenv("MANTIC_PREFILL_KEEP")) S->keep_small = std::max<int64_t>(1, std::atoll(v));
    const char* pct_env = getenv("MANTIC_PREFILL_LEND_PCT");
    const char* mb_env = getenv("MANTIC_PREFILL_MB");
    const size_t gbuf = has_moe ? (size_t) PrefillState::NG * PrefillState::GE * gstride : 0;
    // the prestage buffer (the ring), on a split's parts too (v1.3.27: RTX 5090 + RTX 3090 split 33 / 10, 32K-token
    // prompts 2,177-2,186 -> 2,305-2,309 tok/s, 8K about even); MANTIC_PRESTAGE=<slots>, 0 none
    int ring_max = has_moe ? kPreSlots : 0;
    if (const char* v = getenv("MANTIC_PRESTAGE")) ring_max = has_moe ? std::max(0, std::atoi(v)) : 0;
    // the chunk and its prestage slots for a lend cap of `pct`% of the pool's slots ({0, 0}: no chunk fits)
    S->choose = [=, this](int64_t pct) -> std::pair<int64_t, int> {
        PrefillState* S = pf_;
        // the bytes the pool can lend the prompt path when every layer keeps `keep` slots
        const auto lendable_at = [&](int64_t keep) -> size_t {
            if (mb_env != nullptr) return (size_t) (std::atof(mb_env) * 1048576.0);
            if (stride_sum == 0) return avail;
            int64_t k = std::max<int64_t>(0, S->pool_slots - keep);
            if (is_auto) k = std::min<int64_t>(k, pct * S->pool_slots / 100);
            return (size_t) k * stride_sum;
        };
        size_t lendable = lendable_at(keep_full);
        const auto nonring = [&](int64_t T) -> size_t {
            const auto pu = prefill_bytes_for((size_t) T);
            Carve c;
            c.take<uint8_t>(pu.first + pu.second);
            c.take<uint16_t>((size_t) w16_elems);
            c.take<float>((size_t) w32_elems);
            c.take<uint8_t>(ws_bytes);
            c.take<uint8_t>(gbuf);
            return c.off;
        };
        constexpr int kRingMin = 16;   // a prestage buffer below this is none (prefill_trim_prestage)
        // the prestage slots chunk T leaves beside its buffers (at most ring_max), -1 when T does not fit at all
        const auto room = [&](int64_t T) -> int64_t {
            const size_t nr = nonring(T);
            if (nr + 256 > lendable) return -1;
            if (T < kPreMinT || gstride == 0) return ring_max;   // (a chunk this short carves no prestage buffer)
            return std::min<int64_t>(ring_max, (int64_t) ((lendable - nr - 256) / gstride));
        };
        // Strata's biggest_chunk: every test rises with T, so the largest chunk that passes is a bisection on the grid
        const auto biggest = [&](int64_t floor) -> int64_t {
            int64_t lo = 1, hi = ceiling / 256, best = 0;
            while (lo <= hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (room(mid * 256) >= floor) {
                    best = mid * 256;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            return best;
        };
        const auto pick_T = [&]() -> int64_t {
            int64_t T = 0;
            if (is_auto && n_parts_ > 1) {
                // a split: the chunk first (8192 at most - the parts' pipeline wants it whole), the prestage buffer
                // from what it leaves (none below 16 slots) - a small card keeps its chunk
                T = biggest(0);
            } else if (is_auto) {
                T = biggest(ring_max);
                if (T == 0 && ring_max > kRingMin) T = biggest(kRingMin);
                if (T == 0) T = biggest(0);
            } else {
                for (int64_t c = ceiling; c >= 256; c /= 2)
                    if (room(c) >= 0) {
                        T = c;
                        break;
                    }
                if (T == 0 && ceiling > 0 && ceiling < 256 && room(ceiling) >= 0) T = ceiling;
            }
            return T;
        };
        int64_t T = pick_T();
        int64_t keep = keep_full;
        if (T == 0 && S->keep_small < keep_full && mb_env == nullptr && stride_sum > 0) {   // the small keep (above)
            lendable = lendable_at(S->keep_small);
            T = pick_T();
            if (T > 0) {
                keep = S->keep_small;
                if (!S->small)
                    std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer) can lend no prompt "
                                         "chunk while every layer keeps %lld slots - it keeps %lld while a prompt runs "
                                         "(small VRAM; MANTIC_PREFILL_KEEP)\n", dev_, (long long) S->pool_slots,
                                 (long long) keep_full, (long long) keep);
                S->small = true;
            }
        }
        S->keep = keep;
        // (what a 256-token chunk would take against what the pool can lend at most: the refusal's "how much short")
        S->need_min = nonring(256) + 256;
        S->lend_max = lendable;
        const int64_t r = T > 0 ? room(T) : 0;
        return {T, T >= kPreMinT && r >= kRingMin ? (int) r : 0};
    };
    S->lend_pct = pct_env != nullptr ? (int64_t) std::atoi(pct_env) : 90;
    S->lend_pct_fixed = pct_env != nullptr || mb_env != nullptr || !is_auto;
    S->mode = is_auto ? "auto, up to " + std::to_string(auto_max) : mode;
    const auto pick = S->choose(S->lend_pct);
    const int64_t T = pick.first;
    if (T == 0) {
        // (how much VRAM is short for the smallest chunk, and what frees it: Maya's refusal lines say as much)
        const size_t short_b = S->need_min > S->lend_max ? S->need_min - S->lend_max : 0;
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer, %lld kept) can lend no prompt "
                             "chunk (--prefill %s): a 256-token chunk needs %zu MB, the pool can lend %zu MB - %zu MB of "
                             "VRAM short; a smaller --max-context, --kv q4_0 or a lighter dense pack (docs/SMALL-VRAM.md) "
                             "frees it - token by token\n", dev_, (long long) per, (long long) S->keep, mode.c_str(),
                     S->need_min >> 20, S->lend_max >> 20, (short_b + 1048575) >> 20);
        prefill_destroy();
        return true;
    }
    if (!is_auto && T != ceiling)
        std::fprintf(stderr, "glm prefill: CUDA%d prompt chunk %lld -> %lld tokens so its buffers fit in the expert "
                             "pool\n", dev_, (long long) ceiling, (long long) T);
    S->T = (int) T;
    const auto pu = prefill_bytes_for((size_t) T);
    S->arena_bytes = pu.first + pu.second;
    S->w16_elems = w16_elems;
    S->w32_elems = w32_elems;
    S->ws_bytes = ws_bytes;
    S->gbuf_bytes = gbuf;
    S->NP = pick.second;
    S->pbuf_bytes = (size_t) pick.second * gstride;
    {
        Carve c;
        c.take<uint8_t>(S->arena_bytes);
        c.take<uint16_t>((size_t) w16_elems);
        c.take<float>((size_t) w32_elems);
        c.take<uint8_t>(ws_bytes);
        c.take<uint8_t>(S->gbuf_bytes);
        c.take<uint8_t>(S->pbuf_bytes);
        S->borrow_bytes = c.off;
    }
    if (cudaHostAlloc((void**) &S->emb_h, (size_t) T * E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_counts, 4096 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_base, 4096 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_bounds, 8192 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        (l1_ < g.n_layers && cudaHostAlloc((void**) &S->hop_h, (size_t) 2 * T * 4 * E * sizeof(float),
                                           cudaHostAllocDefault) != cudaSuccess)) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d pinned staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if (has_moe) {
        // the landing ring: ~3% of the free RAM per device (it is pinned before the RAM tier measures what is left,
        // so it comes out of that tier), 12 to 96 slots; halved while the pinning fails.  96 slots let the second
        // GPU of a split read ahead through a whole layer (2x V100, 30 GB RAM: its disk waits 31 s -> 3-6 s, +1%)
        constexpr int kMinLand = PrefillState::NG * PrefillState::GE;
        int want = (int) std::min<int64_t>(96, std::max<int64_t>(kMinLand, (int64_t) (0.03 * (double) avail_ram_bytes() /
                                                                                      (double) gstride)));
        // On an APU these pinned pages compete with the expert pool. A small
        // landing ring suffices for disk reads while the prompt borrows its tail.
        if (F->unified_memory) want = kMinLand;
        if (const char* v = getenv("MANTIC_PREFILL_LAND")) want = std::max(kMinLand, std::atoi(v));
        int n = want;
        while (cudaHostAlloc((void**) &S->gpin, (size_t) n * gstride, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            S->gpin = nullptr;
            if (n == kMinLand) break;
            n = std::max(kMinLand, n / 2);
        }
        if (S->gpin == nullptr) {
            std::fprintf(stderr, "glm prefill: CUDA%d the disk landing ring did not allocate - token by token\n", dev_);
            prefill_destroy();
            return true;
        }
        S->nland = n;
        S->ev_land.assign((size_t) n, nullptr);
    }

    if (g.dsv4() && cudaMalloc(&S->toks_d, (size_t) T * sizeof(int)) != cudaSuccess) {   // the hash routing's tokens
        cudaGetLastError();
        S->toks_d = nullptr;
        std::fprintf(stderr, "glm prefill: CUDA%d the token buffer did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if (g.v41 && cudaMalloc(&S->img_d, (size_t) T) != cudaSuccess) {   // the image rows' flags (the router's bias)
        cudaGetLastError();
        S->img_d = nullptr;
        std::fprintf(stderr, "glm prefill: CUDA%d the image flags did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if (cublasCreate(&S->blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm prefill: CUDA%d cublasCreate failed - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    cublasSetStream(S->blas, F->cs);
    cublasSetMathMode(S->blas, CUBLAS_DEFAULT_MATH);
    S->mq = std::make_unique<mmq::Context>();
    // an event that did not create (a GPU the expert pool filled) stays null and the prompt runs token by token:
    // the staging below records and waits on every one of them, and a null event there is no event at all
    bool events_ok = true;
    const auto create_event = [&](cudaEvent_t& e, unsigned flags) {
        if (events_ok && cudaEventCreateWithFlags(&e, flags) != cudaSuccess) {
            e = nullptr;
            events_ok = false;
        }
    };
    for (int b = 0; b < PrefillState::NG; ++b) {
        create_event(S->ev_ready[b], cudaEventDisableTiming);
        create_event(S->ev_free[b], cudaEventDisableTiming);
    }
    for (auto& e : S->ev_land) create_event(e, cudaEventDisableTiming);
    create_event(S->ev_hop, cudaEventDisableTiming);
    if (S->NP > 0) {
        S->ev_pdone.assign((size_t) (S->NP + PrefillState::kPreEv - 1) / PrefillState::kPreEv, nullptr);
        for (auto& e : S->ev_pdone) create_event(e, cudaEventDisableTiming);
        create_event(S->ev_pready, 0);   // (timed, flags 0: the controller reads when the copies landed)
        create_event(S->ev_pstart, 0);
        create_event(S->ev_pfree, cudaEventDisableTiming);
    }
    if (!events_ok) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d staging events did not create - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    S->last_cnt.assign((size_t) g.n_layers, {});
    S->trace = getenv("MANTIC_PREFILL_TRACE") != nullptr;
    if (S->trace) {
        S->tr.resize((size_t) g.n_layers);
        for (auto& t : S->tr)
            for (cudaEvent_t* e : {&t.start, &t.plan, &t.pre, &t.c1, &t.end}) cudaEventCreate(e);
    }
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (--prefill %s; mixer sub-batches of %d), borrowing "
                         "%.0f MB of the expert pool while a prompt runs (activations %.0f, weight scratch %.0f, expert "
                         "staging %.0f, prestage %.0f: %d experts); disk landing ring %d experts (%.0f MB pinned)\n",
                 dev_, S->T, S->mode.c_str(),
                 mixer_sub((size_t) S->T, g, has_kda, has_dsa, has_dense, has_moe, S->max_pools, S->sub_env),
                 (double) S->borrow_bytes / 1048576.0, (double) S->arena_bytes / 1048576.0,
                 (double) (w16_elems * 2 + w32_elems * 4) / 1048576.0, (double) S->gbuf_bytes / 1048576.0,
                 (double) S->pbuf_bytes / 1048576.0, S->NP, S->nland, (double) S->nland * (double) gstride / 1048576.0);
    return true;
}

// Reserve the optional host lane only after the RAM tier and HIP library exist.
// This runs before READY; request execution never grows these pinned/HIP buffers.
void Ds41Model::prefill_executor_setup() {
    auto* S = pf_;
    auto* F = fast_;
    if (!S || !F || S->executor != mantic::prefill::ExecutorMode::balanced_v2 || S->executor_setup_done) return;
    S->executor_setup_done = true;
    const auto start = std::chrono::steady_clock::now();
    int accepted = 0;
    std::string calibration_status = "unavailable";
    const char* unique = std::getenv("MANTIC_PREFILL_UNIQUE_X");
    bool ok = g_.v41 && n_parts_ == 1 && F->igpu_rows_reserve && F->igpu_rows_start &&
              F->igpu_rows_finish && F->igpu_reg && F->igpu_unreg && (!unique || std::atoi(unique) != 0);
    const auto free_host = [&] {
        for (const void* p : S->ig_reg) F->igpu_unreg(p);
        S->ig_reg.clear();
        for (void* p : {static_cast<void*>(S->x_h), static_cast<void*>(S->out_h),
                        static_cast<void*>(S->rt_h), static_cast<void*>(S->id_h)}) if (p) cudaFreeHost(p);
        S->x_h = S->out_h = nullptr; S->rt_h = S->id_h = nullptr;
        S->rows_h_n = S->x_h_n = 0;
    };
    if (ok) {
        for (int cap = 16384; cap >= 256; cap /= 2) {
            const size_t activation = size_t(cap) * size_t(g_.n_embd) * sizeof(float);
            bool allocated = cudaHostAlloc(reinterpret_cast<void**>(&S->x_h), activation, cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&S->out_h), activation, cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&S->rt_h), size_t(cap) * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&S->id_h), size_t(cap) * sizeof(int), cudaHostAllocDefault) == cudaSuccess;
            cudaGetLastError();
            if (allocated) {
                std::memset(S->x_h, 0, activation); std::memset(S->out_h, 0, activation);
                std::memset(S->rt_h, 0, size_t(cap) * sizeof(int)); std::memset(S->id_h, 0, size_t(cap) * sizeof(int));
                for (const auto& item : {std::make_pair(static_cast<void*>(S->x_h), activation),
                                         std::make_pair(static_cast<void*>(S->out_h), activation),
                                         std::make_pair(static_cast<void*>(S->rt_h), size_t(cap) * sizeof(int)),
                                         std::make_pair(static_cast<void*>(S->id_h), size_t(cap) * sizeof(int))}) {
                    char message[256]{};
                    if (F->igpu_reg(item.first, item.second, message, sizeof(message)) != 0) { allocated = false; break; }
                    S->ig_reg.push_back(item.first);
                }
            }
            int reserve = 1;
            if (allocated) reserve = F->igpu_rows_reserve(g_.n_embd, g_.n_ff_exp, g_.n_expert, cap, &S->executor_hip_bytes);
            if (reserve == -2) mantic::igpu::rows_drain_fatal();
            if (allocated && reserve == 0) {
                S->executor_reserved_rows = cap;
                S->rows_h_n = size_t(cap); S->x_h_n = size_t(cap) * g_.n_embd;
                S->executor_host_bytes = 2 * activation + 2 * size_t(cap) * sizeof(int);
                break;
            }
            free_host();
            if (reserve < 0) break; // a runtime failure is not an allocation-capacity probe
        }
        ok = S->executor_reserved_rows > 0;
    }
    const auto event = [&](cudaEvent_t& e, unsigned flags = 0) {
        if (ok && cudaEventCreateWithFlags(&e, flags) != cudaSuccess) ok = false;
    };
    if (ok && cudaStreamCreateWithFlags(&S->xs, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    event(S->ev_x, cudaEventDisableTiming); event(S->ev_out, cudaEventDisableTiming); event(S->ev_xd, cudaEventDisableTiming);
    event(S->executor_input_begin); event(S->executor_input_end);
    event(S->executor_upload_begin); event(S->executor_upload_end);
    event(S->ev_c0); event(S->ev_c1);
    if (ok) {
        S->executor_copies.resize(size_t(g_.n_expert) * 2 + 16);
        for (auto& sample : S->executor_copies) { event(sample.begin); event(sample.end); }
        S->executor_compute.resize(size_t(g_.n_expert) + 16);
        for (auto& sample : S->executor_compute) { event(sample.begin); event(sample.end); }
    }
    if (!ok) {
        S->executor_reserved_rows = 0; S->executor_host_bytes = 0;
        free_host();
        // No command has been submitted to these resources. Partial setup must
        // not leave a non-null start event paired with a null completion event.
        for (auto* e : {&S->ev_x, &S->ev_out, &S->ev_xd, &S->executor_input_begin, &S->executor_input_end,
                       &S->executor_upload_begin, &S->executor_upload_end, &S->ev_c0, &S->ev_c1}) {
            if (*e) cudaEventDestroy(*e);
            *e = nullptr;
        }
        for (auto& sample : S->executor_copies) {
            if (sample.begin) cudaEventDestroy(sample.begin);
            if (sample.end) cudaEventDestroy(sample.end);
        }
        S->executor_copies.clear();
        for (auto& sample : S->executor_compute) {
            if (sample.begin) cudaEventDestroy(sample.begin);
            if (sample.end) cudaEventDestroy(sample.end);
        }
        S->executor_compute.clear();
        if (S->xs) cudaStreamDestroy(S->xs);
        S->xs = nullptr;
        cudaGetLastError();
    } else {
        S->token_to_compact.reserve(size_t(S->T));
        // Create the persistent worker now; its first prompt has no thread setup.
        S->host_worker.submit([] { return PrefillState::HostExecution{}; });
        (void) S->host_worker.collect();
    }
    S->executor_policy.enable_v2(S->executor_reserved_rows);
    {
        // MANTIC_PREFILL_DELAY_CLASSES=1: the policy remembers how late a job's inputs arrived by the size of
        // the request's chunk (a 27K-token chunk's inputs come 20-70 ms after the plan, a 500-token turn's under
        // 1 ms; one memory for both had the first short turns after a long prompt plan a third of the iGPU rows)
        const char* v = std::getenv("MANTIC_PREFILL_DELAY_CLASSES");
        S->executor_policy.delay_classes(v && std::atoi(v) == 1);
        // MANTIC_PREFILL_HOST_FIT=1: the policy prices a lane job by its experts and its rows, fitted to the
        // pair's recent jobs, instead of by its rows alone (a 500-token turn's jobs took 150 us an expert plus 2-3 us
        // a row and ended at 25-40% of the copies they were planned against: the lane idle, the turn PCIe-bound)
        const char* f = std::getenv("MANTIC_PREFILL_HOST_FIT");
        S->executor_policy.host_fit(f && std::atoi(f) == 1);
    }
    if (ok) {
        std::vector<mantic::prefill::ExecutorCalibrationRow> rows;
        if (mantic::prefill::read_executor_calibration(std::getenv("MANTIC_PREFILL_EXECUTOR_CALIBRATION"),
                std::getenv("MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID"), rows, calibration_status)) {
            for (const auto& r : rows) accepted += S->executor_policy.seed(r.gu, r.down,
                std::min(r.rows, S->executor_reserved_rows), r.row_ms, r.expert_ms, r.input_bytes_ms, r.output_bytes_ms);
        }
    }
    const double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "glm executor setup: balanced-v2 rows=%d host=%.1f MiB hip=%.1f MiB %.1f ms calibration=%s pairs=%d\n",
        S->executor_reserved_rows, double(S->executor_host_bytes) / 1048576.0, double(S->executor_hip_bytes) / 1048576.0,
        setup_ms, calibration_status.c_str(), accepted);
    if (S->stats) std::fprintf(S->stats,
        "{\"kind\":\"executor_setup\",\"request\":0,\"layer\":-1,\"position\":0,\"device\":%d,\"reserved_rows\":%d,\"host_bytes\":%zu,\"hip_device_bytes\":%zu,"
        "\"setup_ms\":%.6f,\"calibration_pairs\":%d,\"calibration_status\":\"%s\"}\n",
        dev_, S->executor_reserved_rows, S->executor_host_bytes, S->executor_hip_bytes, setup_ms, accepted, calibration_status.c_str());
}

size_t Ds41Model::prefill_borrow_bytes() const { return pf_ ? pf_->borrow_bytes : 0; }

// DSpark's weights/cache are allocated after prefill_setup's estimate. Fit the
// chunk to the resulting pool before its tail is laid out. Shrinking only the
// prestage ring can still leave oversized activations and disable batch prefill.
void Ds41Model::prefill_fit_pool(int64_t slots) {
    PrefillState* S = pf_;
    if (S == nullptr || !S->auto_size || slots >= S->pool_slots) return;
    S->pool_slots = slots;
    const auto pick = S->choose(S->lend_pct);
    if (pick.first == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the actual pool (%lld slots/layer) can lend no auto chunk "
                             "(%zu MB needed, %zu MB available) - token by token\n",
                     dev_, (long long) slots, S->need_min >> 20, S->lend_max >> 20);
        prefill_destroy();
        return;
    }
    prefill_cap((int) pick.first, "--prefill auto fitted to actual pool");
    if (pf_ == nullptr) return;   // pinned staging allocation failed
    S->NP = std::min(S->NP, pick.second);   // events were allocated for the initial ring
    S->pbuf_bytes = (size_t) S->NP * S->gstride;
    const auto pu = prefill_bytes_for((size_t) S->T);
    S->arena_bytes = pu.first + pu.second;
    Carve c;
    c.take<uint8_t>(S->arena_bytes);
    c.take<uint16_t>((size_t) S->w16_elems);
    c.take<float>((size_t) S->w32_elems);
    c.take<uint8_t>(S->ws_bytes);
    c.take<uint8_t>(S->gbuf_bytes);
    c.take<uint8_t>(S->pbuf_bytes);
    S->borrow_bytes = c.off;
    std::fprintf(stderr, "glm prefill: CUDA%d actual pool %lld slots/layer: chunks of %d tokens, borrowing %.0f MB, "
                         "prestage %d experts\n", dev_, (long long) slots, S->T,
                 (double) S->borrow_bytes / 1048576.0, S->NP);
}

// the slots a layer the pool keeps while a prompt runs (prefill_setup: the full keep, or the small one on a pool that
// could lend no chunk at that); without a prompt path, the full keep
int Ds41Model::prefill_keep() const {
    return pf_ != nullptr && pf_->keep > 0 ? (int) pf_->keep : g_.n_exp_used + gf::kSpares + 2;
}

// a pool that cannot lend the whole borrow: the prestage buffer shrinks to what it can (none below 16 slots)
size_t Ds41Model::prefill_trim_prestage(size_t max_borrow) {
    PrefillState* S = pf_;
    if (S == nullptr) return 0;
    if (S->borrow_bytes <= max_borrow || S->pbuf_bytes == 0) return S->borrow_bytes;
    const size_t base = S->borrow_bytes - ((S->pbuf_bytes + 255u) & ~(size_t) 255u);
    int np = base < max_borrow ? (int) ((max_borrow - base) / std::max<size_t>(1, S->gstride)) : 0;
    if (np < 16) np = 0;
    std::fprintf(stderr, "glm prefill: CUDA%d prestage buffer %d -> %d experts (what the pool can lend)\n", dev_, S->NP, np);
    S->NP = np;
    S->pbuf_bytes = (size_t) np * S->gstride;
    S->borrow_bytes = base + ((S->pbuf_bytes + 255u) & ~(size_t) 255u);
    return S->borrow_bytes;
}

bool Ds41Model::prefill_bind(uint8_t* region, size_t bytes, std::string& err) {
    PrefillState* S = pf_;
    if (S == nullptr) return true;
    if (bytes < S->borrow_bytes) {
        err = "glm prefill: the lendable tail (" + std::to_string(bytes >> 20) + " MB) is smaller than the prompt path (" +
              std::to_string(S->borrow_bytes >> 20) + " MB)";
        return false;
    }
    S->region = region;
    S->region_bytes = bytes;
    prefill_carve(S->T);
    return true;
}

// a chunk of T tokens' device buffers: {the rows kept across a layer, the largest of the mixers' / FFN's / NextN cache
// fill's scratch} - the layout prefill_carve lays out
static std::pair<size_t, size_t> chunk_bytes(const Ds41Geometry& g, size_t T, bool has_kda, bool has_dsa,
                                             bool has_dense, bool has_moe, int max_pools, int sub_env, bool mtp,
                                             size_t v41_row = 0) {
    const size_t E = (size_t) g.n_embd;
    Carve a;
    a.take<float>(T * 4 * E);                    // R
    a.take<float>(T * E);                        // x
    a.take<uint16_t>(T * E);                     // x16
    a.take<float>(T * E);                        // mixer
    a.take<float>(T * E);                        // ffn
    a.take<float>(T * 4);
    a.take<float>(T * 4);
    a.take<float>(T * 4);                        // pre2
    a.take<float>(T * 4);                        // onehot
    a.take<float>(T * 16);
    a.take<float>(T);
    a.take<float>(T * 24);
    a.take<int>(T * (size_t) g.n_exp_used + kIdsPad);   // iota (+ the tile over-read's pad)
    if (v41_row) a.take<uint8_t>(T * v41_row);   // v41_rows
    size_t uni = 0;
    const size_t ts = std::min<size_t>(T, mixer_sub(T, g, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env));
    if (has_kda) { Carve k; carve_kda(k, ts, g); uni = std::max(uni, k.off); }
    if (has_dsa) { Carve d; g.dsv4() ? (void) carve_ds4(d, ts, g, max_pools) : (void) carve_dsa(d, ts, g, max_pools); uni = std::max(uni, d.off); }
    if (has_dense) { Carve d; carve_dense(d, ts, g); uni = std::max(uni, d.off); }
    if (has_moe) { Carve m; carve_moe(m, T, (size_t) shared_sub(sub_env), g); uni = std::max(uni, m.off); }
    // the NextN block's cache fill (the last half) carves 4 n_embd + 1.5 n_embd rows of its own
    if (mtp) uni = std::max(uni, T * (size_t) (6 * g.n_embd + g.kv_lora + 2 * g.idx_key) * 4 + 8 * 256);
    return {a.off, uni};
}

Ds41Model::PinnedPrompt Ds41Model::prefill_pinned() const {
    const PrefillState* S = pf_;
    if (S == nullptr) return {};
    const size_t T = (size_t) S->T, E = (size_t) g_.n_embd;
    PinnedPrompt p;
    p.staging = T * E * sizeof(float) + (S->gpin != nullptr ? (size_t) S->nland * S->gstride : 0);
    p.hop = (size_t) 2 * T * 4 * E * sizeof(float);
    return p;
}

std::pair<size_t, size_t> Ds41Model::prefill_bytes_for(size_t T) const {
    const PrefillState* S = pf_;
    return chunk_bytes(g_, T, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env, false,
                       prefill_v41_row());
}

bool Ds41Model::prefill_v41_mask_packed() const { return g_.v41 && v41_mask_packed(); }

size_t Ds41Model::prefill_v41_row() const {
    return mantic::prefill::dsv41::row_bytes((size_t) max_ctx_, (size_t) g_.cand_bs,
                                           (size_t) g_.idx_top_k, prefill_v41_mask_packed());
}


// what a part with these layers lends the prompt path for a chunk of T tokens, its prestage buffer aside (the split
// search's startability gate: prefill_setup's layout without a PrefillState)
size_t prefill_lend_bytes(const Ds41Geometry& g, size_t T, bool has_kda, bool has_dsa, bool has_dense,
                              bool has_moe, bool mtp, int64_t max_ctx, size_t gstride) {
    const int max_pools = (int) std::max<int64_t>(1, max_ctx / g.idx_kpool);
    const int sub_env = prefill_sub_env();
    const size_t v41_row = g.v41 ? mantic::prefill::dsv41::row_bytes((size_t) max_ctx, (size_t) g.cand_bs,
                                                                   (size_t) g.idx_top_k, v41_mask_packed()) : 0;
    const auto pu = chunk_bytes(g, T, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env, mtp, v41_row);
    const auto ws = weight_scratch(g, has_dsa, g.v41);   // (v41: an IQ1_M part's run_blas_dq scratch, at most)
    Carve c;
    c.take<uint8_t>(pu.first + pu.second);
    c.take<uint16_t>((size_t) ws.first);
    c.take<float>((size_t) ws.second);
    c.take<uint8_t>(kPfWorkspace);
    c.take<uint8_t>(has_moe ? (size_t) Ds41Model::PrefillState::NG * Ds41Model::PrefillState::GE * gstride : 0);
    return c.off;
}

// the prompt path's device buffers for chunks of T tokens, carved from the start of the lendable region; returns the
// bytes that layout uses (a short prompt borrows - and evicts - only that much of the pool's tail)
size_t Ds41Model::prefill_carve(int Tn) {
    PrefillState* S = pf_;
    const Ds41Geometry& g = g_;
    const size_t T = (size_t) Tn, E = (size_t) g.n_embd;
    S->sub = mixer_sub(T, g, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env);
    const auto [pers, uni] = prefill_bytes_for(T);
    Carve c{S->region};
    S->arena = c.take<uint8_t>(pers + uni);
    S->w16 = c.take<uint16_t>((size_t) S->w16_elems);
    S->w32 = c.take<float>((size_t) S->w32_elems);
    S->ws = c.take<uint8_t>(S->ws_bytes);
    S->gbuf = S->gbuf_bytes ? c.take<uint8_t>(S->gbuf_bytes) : nullptr;
    // the prestage slots this chunk gets: T / 128 (16 .. the buffer's), unless MANTIC_PRESTAGE_CARVE says
    // otherwise (0: the whole buffer, as before) - the rest of the buffer stays with the pool's experts
    static const long long carve_env = [] { const char* v = getenv("MANTIC_PRESTAGE_CARVE"); return v ? std::atoll(v) : -1LL; }();
    S->pbuf_carved = 0;
    if (S->pbuf_bytes && Tn >= kPreMinT && S->gstride > 0) {
        const size_t all = S->pbuf_bytes / S->gstride;
        size_t slots = carve_env == 0 ? all : carve_env > 0 ? (size_t) carve_env : std::max<size_t>(16, T / 128);
        slots = std::min(slots, all);
        S->pbuf_carved = slots * S->gstride;
    }
    S->pbuf = S->pbuf_carved ? c.take<uint8_t>(S->pbuf_carved) : nullptr;   // (a short prompt: none)
    Carve a{S->arena};
    S->R = a.take<float>(T * 4 * E);
    S->x = a.take<float>(T * E);
    S->x16 = a.take<uint16_t>(T * E);
    S->mixer = a.take<float>(T * E);
    S->ffn = a.take<float>(T * E);
    S->pre = a.take<float>(T * 4);
    S->post = a.take<float>(T * 4);
    S->pre2 = a.take<float>(T * 4);
    S->onehot = a.take<float>(T * 4);
    S->comb = a.take<float>(T * 16);
    S->ss = a.take<float>(T);
    S->mix = a.take<float>(T * 24);
    S->iota = a.take<int>(T * (size_t) g.n_exp_used + kIdsPad);
    S->v41_rows = prefill_v41_row() ? a.take<uint8_t>(T * prefill_v41_row()) : nullptr;
    S->uni = S->arena + a.off;
    cublasSetWorkspace(S->blas, S->ws, S->ws_bytes);
    S->T_bound = Tn;
    S->need = c.off;
    return c.off;
}

// The pool's tail -> the prompt path: every lendable slot's expert leaves VRAM (it is only on disk until the decode
// fetches it again), a spare there leaves the spare table, and the device tables learn it before any prompt work.
bool Ds41Model::prefill_lend(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr || S->lent) return true;
    cudaSetDevice(dev_);
    const uint64_t moved0 = S->moved, dropped0 = S->dropped;
    if (!lend_tail(S->need, S->moved, S->dropped, err)) return false;
    static const bool verbose = getenv("MANTIC_PREFILL_VERBOSE") != nullptr;
    if (verbose)
        std::fprintf(stderr, "glm prefill: CUDA%d lends %.0f MB of the expert pool for %d tokens: %llu experts leave "
                             "VRAM (%llu of them moved over colder ones)\n", dev_, S->need / 1048576.0, S->T_bound,
                     (unsigned long long) (S->dropped - dropped0), (unsigned long long) (S->moved - moved0));
    // the borrowed memory holds expert bytes: what the prompt path reads before writing is set up again
    mmq::iota(S->iota, (int64_t) S->T_bound * g_.n_exp_used + kIdsPad, F->cs);
    for (int b = 0; b < PrefillState::NG; ++b) cudaEventRecord(S->ev_free[b], F->cs);
    if (S->ev_pfree) cudaEventRecord(S->ev_pfree, F->cs);
    S->pre_layer = -1;
    if (!fast::cuda_ok(cudaStreamSynchronize(F->cs), "glm prefill lend", err)) return false;
    S->lent = true;
    return true;
}

// The tail's slots below xpool + limit leave the decode for a prompt's buffers: they are kLent after this.
bool Ds41Model::lend_tail(size_t limit, uint64_t& moved, uint64_t& dropped, std::string& err) {
    return vacate_tail(0, limit, FastState::kLent, moved, dropped, err);
}

// The tail's slots that reach into bytes [lo, hi) of it leave the decode: a resident expert takes the slot of a
// colder resident that stays (a device copy) or goes; a spare there leaves the spare table; the slots are `state`
// after this - kLent (a prompt's buffers, from the tail's start) or kHeld (the conversations' rows, from its end).
bool Ds41Model::vacate_tail(size_t lo, size_t hi, char state, uint64_t& moved, uint64_t& dropped, std::string& err) {
    FastState* F = fast_;
    // background moves in flight land first and no new ones start (fast_boundary step 5): a slot with a copy on its
    // way would otherwise be lent under it
    F->bg_hold = true;
    F->bg_drain(nullptr, SIZE_MAX);   // the paced promotions' remaining pieces go now
    // Retire metadata as well as DMA. With the hold set, the boundary cannot start replacement moves.
    if (!fast::cuda_ok(cudaStreamSynchronize(F->copy), "glm lending copies", err) || !fast_boundary(err))
        return false;
    if (!F->bg.empty() || !F->draining.empty()) {
        err = "glm lending: tier moves were not retired";
        return false;
    }
    const int NE = g_.n_expert;
    {
        std::lock_guard<std::mutex> lk(F->mu);
        int nu = 0;
        bool ok = true;
        // the boundary's current pinned set (its last flush's DMA may still be in flight: wait for its event)
        const int ub = F->upd_buf;
        int* kh = F->upd_key_h[ub];
        unsigned long long* vh = F->upd_val_h[ub];
        ok = fast::cuda_ok(cudaEventSynchronize(F->upd_ev[ub]), "glm lending set reuse", err);
        const auto flush = [&]() {
            if (nu == 0 || !ok) return;
            ok = fast::cuda_ok(cudaMemcpyAsync(F->upd_key_d[ub], kh, (size_t) nu * sizeof(int),
                                                  cudaMemcpyHostToDevice, F->cs), "glm lending keys", err) &&
                 fast::cuda_ok(cudaMemcpyAsync(F->upd_val_d[ub], vh,
                                                  (size_t) nu * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                                  F->cs), "glm lending values", err);
            if (ok) {
                gf::tab_update(F->tab, F->upd_key_d[ub], F->upd_val_d[ub], nu, F->cs);
                ok = fast::cuda_ok(cudaGetLastError(), "glm lending table update", err);
            }
            const cudaError_t e = cudaStreamSynchronize(F->cs);   // pinned sources may now be reused
            if (ok) ok = fast::cuda_ok(e, "glm lending table sync", err);
            nu = 0;
        };
        // (every key is edited at most once here, so a batch never carries two values for one key)
        const auto upd = [&](size_t k, unsigned long long v) {
            if (!ok) return;
            if (nu == FastState::kMaxUpd) flush();
            if (!ok) return;
            kh[nu] = (int) k;
            vh[nu] = v;
            ++nu;
        };
        // MANTIC_LEND_DROP=1: drop the lent slots' experts as before (instead of moving them, below)
        static const bool lend_drop = getenv("MANTIC_LEND_DROP") != nullptr;
        // an expert that leaves VRAM here goes to the RAM tier when it has room (a free slot, else a colder entry):
        // the decode after the prompt then finds it in RAM, not on disk (with the experts all in VRAM - a split
        // across many GPUs - the RAM tier holds little else, and every lent expert was a ~20 ms disk read back)
        std::vector<char> parked;   // (keys parked by this lending: never its victims - one table edit per key)
        const auto park = [&](int il, int s, int key) -> bool {
            if (lend_drop || F->layer_rc[(size_t) il] < 0) return false;
            if (parked.empty()) parked.assign(F->cnt.size(), 0);
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            int rs = -1;
            for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) rs = s2;
            if (rs < 0) {
                uint32_t bc = F->cnt[(size_t) key];
                for (int s2 = 0; s2 < R.n; ++s2)
                    if (R.st[(size_t) s2] == FastState::kRHold && !parked[(size_t) R.key[(size_t) s2]] &&
                        F->cnt[(size_t) R.key[(size_t) s2]] < bc) {
                        bc = F->cnt[(size_t) R.key[(size_t) s2]];
                        rs = s2;
                    }
                if (rs < 0) return false;
                const int old = R.key[(size_t) rs];
                upd(F->rtab_key((size_t) old), 0ull);
                F->ram_of[(size_t) old] = -1;
                F->left[(size_t) old] = 2;
            }
            // on the compute stream: the prompt's work behind it cannot overwrite the slot before the copy read it
            if (!fast::cuda_ok(cudaMemcpyAsync(R.base + (size_t) rs * R.stride,
                                                   F->lp[(size_t) il].slot_ptr(s), F->L[(size_t) il].blob,
                                                   cudaMemcpyDeviceToHost, F->cs), "glm lending park", err)) {
                ok = false;
                return false;
            }
            R.key[(size_t) rs] = key;
            R.tick[(size_t) rs] = F->clock;
            R.st[(size_t) rs] = FastState::kRHold;
            F->ram_of[(size_t) key] = rs;
            parked[(size_t) key] = 1;
            upd(F->rtab_key((size_t) key), (unsigned long long) (R.base + (size_t) rs * R.stride));
            ++F->diag_lend_park;
            return true;
        };
        const uint8_t* const x0 = F->xpool;
        // (a slot that is away already - lent, or held by the conversations' rows - is not this call's)
        const auto leaves = [&](const FastState::LayerPool& P, int s) {
            if (s < P.n_main || P.st[(size_t) s] == FastState::kLent || P.st[(size_t) s] == FastState::kHeld) return false;
            const uint8_t* const p = P.slot_ptr(s);
            return p < x0 + hi && p + P.stride > x0 + lo;
        };
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            // the layer's residents that stay, coldest first: a leaving slot's expert moves over the coldest one that
            // is colder than it (a device copy) - the prompt costs the decode its coldest experts, not whichever sat
            // in the borrowed tail (a chat turn used to drop up to ~145 warm experts to disk)
            std::vector<std::pair<uint64_t, int>> cold;   // (count << 32 | recency rank, slot)
            if (!lend_drop)
                for (int s = 0; s < P.n; ++s)
                    if (!leaves(P, s) && P.st[(size_t) s] == FastState::kResident && P.key[(size_t) s] >= 0)
                        cold.push_back({(uint64_t) F->cnt[(size_t) il * NE + P.key[(size_t) s]], s});
            std::sort(cold.begin(), cold.end(), [&](const auto& a, const auto& b) {
                return a.first != b.first ? a.first < b.first : P.tick[(size_t) a.second] < P.tick[(size_t) b.second];
            });
            size_t ci = 0;
            for (int s = P.n_main; s < P.n; ++s) {
                // a slot outside the bytes this call takes (a prompt's layout; the rows' granules) stays with the decode
                if (!leaves(P, s)) continue;
                char& st = P.st[(size_t) s];
                if (st == FastState::kResident && P.key[(size_t) s] >= 0) {
                    const int key = il * NE + P.key[(size_t) s];
                    if (ci < cold.size() && cold[ci].first < (uint64_t) F->cnt[(size_t) key]) {
                        const int v = cold[ci++].second;   // the coldest: it goes, this expert takes its slot
                        const int vkey = il * NE + P.key[(size_t) v];
                        const bool parked = park(il, v, vkey);   // (read before the copy below overwrites the slot)
                        if (!ok || !fast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(v), P.slot_ptr(s),
                                                                     F->L[(size_t) il].blob, cudaMemcpyDeviceToDevice,
                                                                     F->cs), "glm lending relocation", err))
                            return false;
                        upd(F->tab_key((size_t) vkey), 0ull);
                        F->slot_of[(size_t) vkey] = -1;
                        if (!parked) F->left[(size_t) vkey] = 3;
                        upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(v));
                        F->slot_of[(size_t) key] = v;
                        P.key[(size_t) v] = P.key[(size_t) s];
                        P.tick[(size_t) v] = P.tick[(size_t) s];
                        ++moved;
                    } else {
                        upd(F->tab_key((size_t) key), 0ull);
                        F->slot_of[(size_t) key] = -1;
                        if (!park(il, s, key)) F->left[(size_t) key] = 3;
                        if (!ok) return false;
                    }
                    ++dropped;
                    ++F->diag_lend;
                } else if (st == FastState::kSpare) {
                    for (int j = 0; j < gf::kSpares; ++j)
                        if (P.spare[j] == s) {
                            P.spare[j] = -1;
                            upd(F->spare_key(il, j), 0ull);
                        }
                }
                P.key[(size_t) s] = -1;
                st = state;
            }
        }
        flush();
        if (!ok) return false;
    }
    F->bg_hold = false;
    return true;
}

// ... and back: the slots are free again; the decode's boundaries hand them out as spares (misses refill them)
bool Ds41Model::prefill_return(std::string& err) {
    dsv41_engram_prompt_stop();
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr || !S->lent) return true;
    (void) err; // ordinary cancellation remains recoverable only after every drain succeeds
    const prefill_detail::DrainGuard<PrefillDrainRuntime> drain(dev_, "return");
    drain.stream(F->cs, "compute stream drain");
    drain.stream(F->copy, "copy stream drain");
    if (S->xs) drain.stream(S->xs, "transfer stream drain");
    S->observe_executor();
    std::lock_guard<std::mutex> lk(F->mu);
    for (int il = l0_; il < lt_; ++il) {
        auto& P = F->lp[(size_t) il];
        for (int s = P.n_main; s < P.n; ++s)
            if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
    }
    S->lent = false;
    return true;
}

void Ds41Model::prefill_destroy() {
    dsv41_engram_prompt_stop();
    PrefillState* S = pf_;
    if (S == nullptr) return;
    const prefill_detail::DrainGuard<PrefillDrainRuntime> drain(dev_, "destroy");
    if (fast_ && fast_->cs) drain.stream(fast_->cs, "compute stream drain");
    if (fast_ && fast_->copy) drain.stream(fast_->copy, "copy stream drain");
    if (S->xs) drain.stream(S->xs, "transfer stream drain");
    if (S->prof && !S->pacc.empty()) {
        double tot = 0;
        for (auto& kv : S->pacc) tot += kv.second;
        std::fprintf(stderr, "glm prefill prof CUDA%d (%lld tokens, %.0f ms of stream time; waits on disk %.0f ms, plan %.0f "
                             "ms host; disk experts used %llu, read %llu):\n", dev_, (long long) S->tokens, tot, S->ms_disk,
                     S->ms_plan, (unsigned long long) S->staged_disk, (unsigned long long) S->disk_issued);
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : S->pacc) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (auto& e : v)
            std::fprintf(stderr, "  %-14s %9.1f ms  %5.1f%%  (%.3f ms/token)\n", e.second.c_str(), e.first,
                         100.0 * e.first / std::max(1e-9, tot), e.first / (double) std::max<int64_t>(1, S->tokens));
    }
    for (auto e : S->pev) cudaEventDestroy(e);
    for (auto& t : S->tr)
        for (cudaEvent_t e : {t.start, t.plan, t.pre, t.c1, t.end})
            if (e) cudaEventDestroy(e);
    if (fast_ && fast_->igpu_unreg)
        for (const void* p : S->ig_reg) fast_->igpu_unreg(p);
    S->ig_reg.clear();
    if (S->x_h) cudaFreeHost(S->x_h);
    if (S->rt_h) cudaFreeHost(S->rt_h);
    if (S->id_h) cudaFreeHost(S->id_h);
    if (S->out_h) cudaFreeHost(S->out_h);
    if (S->ev_x) cudaEventDestroy(S->ev_x);
    if (S->ev_out) cudaEventDestroy(S->ev_out);
    if (S->ev_xd) cudaEventDestroy(S->ev_xd);
    if (S->ev_c0) cudaEventDestroy(S->ev_c0);
    if (S->ev_c1) cudaEventDestroy(S->ev_c1);
    if (S->executor_upload_begin) cudaEventDestroy(S->executor_upload_begin);
    if (S->executor_upload_end) cudaEventDestroy(S->executor_upload_end);
    if (S->executor_input_begin) cudaEventDestroy(S->executor_input_begin);
    if (S->executor_input_end) cudaEventDestroy(S->executor_input_end);
    for (auto& sample : S->executor_copies) {
        if (sample.begin) cudaEventDestroy(sample.begin);
        if (sample.end) cudaEventDestroy(sample.end);
    }
    for (const auto& sample : S->executor_compute) {
        if (sample.begin) cudaEventDestroy(sample.begin);
        if (sample.end) cudaEventDestroy(sample.end);
    }
    for (auto e : S->ev_pdone)
        if (e) cudaEventDestroy(e);
    if (S->ev_pready) cudaEventDestroy(S->ev_pready);
    if (S->ev_pstart) cudaEventDestroy(S->ev_pstart);
    if (S->ev_pfree) cudaEventDestroy(S->ev_pfree);
    if (S->xs) cudaStreamDestroy(S->xs);
    S->mq.reset();
    if (S->blas) cublasDestroy(S->blas);
    for (int b = 0; b < PrefillState::NG; ++b) {
        if (S->ev_ready[b]) cudaEventDestroy(S->ev_ready[b]);
        if (S->ev_free[b]) cudaEventDestroy(S->ev_free[b]);
    }
    for (auto e : S->ev_land)
        if (e) cudaEventDestroy(e);
    if (S->ev_hop) cudaEventDestroy(S->ev_hop);
    if (S->gpin) cudaFreeHost(S->gpin);
    if (S->emb_h) cudaFreeHost(S->emb_h);
    if (S->toks_d) cudaFree(S->toks_d);
    if (S->img_d) cudaFree(S->img_d);
    if (S->eng_w16) cudaFree(S->eng_w16);
    if (S->hop_h) cudaFreeHost(S->hop_h);
    if (S->h_counts) cudaFreeHost(S->h_counts);
    if (S->h_base) cudaFreeHost(S->h_base);
    if (S->h_bounds) cudaFreeHost(S->h_bounds);
    delete S;
    pf_ = nullptr;
}


// ---------------------------------------------------------------- deepseek4: the attention mixer of a sub-batch
// The token path's fast_dsv4_attn for tn tokens at once (docs/deepseek4/SPEC.md): the projections as FP16 GEMMs on
// dequantized weights, then the batched kernels of dsv4_fast.cu - the window keys in a linear buffer (the ring's
// last positions first), every block that ends in the sub-batch compressed before any query reads it, the indexer
// per token, attention with sinks over each token's window and compressed rows, the grouped output LoRA.

// ---------------------------------------------------------------- deepseek41: the attention mixer of a sub-batch
// fast_dsv41_attn for tn tokens: its projections as FP16 GEMMs on dequantized weights (a token at a time each read
// the layer's ~136 MB of attention weights again: ~0.24 of its 0.31 ms on an AI PRO R9700), q_a's norm and q_b over
// the sub-batch; what has an order stays a token at a time with the token path's kernels - the window ring, the
// KV source's compressed row, q's RoPE, the indexer (the row's own selection and candidate mask: rows row0..), the
// attention - then the grouped output LoRA and wo_b batched again.  skip_output (the layer a prompt skip cuts at, the
// tail): its ring and compressed rows only, which is all a later row reads of it
bool Ds41Model::prefill_v41_mixer(int il, int64_t p0_64, int tn, int row0, const uint16_t* x16, const float* xs,
                                  float* mixer, bool skip_output, void* uni, std::string& err) {
    if (prefill_cancelled(err)) return false;
    namespace ds = mantic::kernels::dsv4;
    namespace d41 = mantic::kernels::dsv41;
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Ds41Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, D = g.head_dim, r = Ly.ratio, p0 = (int) p0_64;
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora, IQ = g.idx_heads * g.idx_key;
    const float one = 1.0f, zero = 0.0f;
    const char* dense_parent = "v41_proj";
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            const uint16_t* weights = S->dense_weights(w, N, Kd, r0, n, dense_parent, il, p0_64, tn, s);
            const auto span = S->dense_span("dense_gemm", dense_parent, il, p0_64, tn, s);
            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, Kd, &one, weights, CUDA_R_16F, Kd, X16,
                                 CUDA_R_16F, ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "v41 gemm f16");
            S->detail_spans.end(span, s);
        }
    };
    const ds::Rope rope = r != 0 ? ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx,
                                                 g.yarn_beta_fast, g.yarn_beta_slow)
                                 : ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    const ds::Rope crope = ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx,
                                         g.yarn_beta_fast, g.yarn_beta_slow);
    Carve c{(uint8_t*) uni};
    Ds4Bufs B = carve_ds4(c, (size_t) tn, g, S->max_pools);
    const bool attn = !skip_output;   // (a skipped output: no reader of this layer's queries either)
    // 1. the projections of x
    hgemm(Ly.q_a, g.q_lora, E, x16, E, B.qr_raw, g.q_lora);   // (prep reads it whether or not a query follows)
    hgemm(Ly.kv, D, E, x16, E, B.kv_raw, D);
    if (Ly.kv_src) {
        hgemm(Ly.comp_kv, D, E, x16, E, B.ckv, D);
        if (r == 2) hgemm(Ly.comp_gate, D, E, x16, E, B.csc, D);
    }
    if (attn && Ly.idx_src) {
        const float alpha = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
        blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.idx_heads, tn, E, &alpha, Ly.idx_proj_f, E, xs, E,
                            &zero, B.iw, g.idx_heads),
                "v41 indexer weights");
    }
    // MANTIC_V41_ATTN_TOK=1: steps 2-3 a token at a time on the token path's kernels (A/B, v1.3.59's path)
    static const bool attn_tok = [] { const char* v = getenv("MANTIC_V41_ATTN_TOK"); return v && std::atoi(v) != 0; }();
    const size_t vr = prefill_v41_row();
    const bool keep_packed = prefill_v41_mask_packed();
    if (!attn_tok) {
        S->mark("v41_proj", s);
        // 2. the window keys (the ring's last positions, then this sub-batch's: prep over the batch), q_a's norm, the
        // KV source's compressed rows
        const int n_hist = std::min(p0, g.n_swa - 1);
        ds::win_load(Ly.raw, ds_ring_, B.keys, n_hist, p0, D, s);
        ds::BatchPrepArgs a;
        a.qr_raw = B.qr_raw;
        a.q_a_norm = Ly.q_a_norm;
        a.qr = B.qr;
        a.qr16 = B.qr16;
        a.q_lora = g.q_lora;
        a.kv_raw = B.kv_raw;
        a.kv_norm = Ly.kv_a_norm;
        a.keys = B.keys;
        a.n_hist = n_hist;
        a.head_dim = D;
        a.n_rot = g.n_rot;
        a.rope = rope;
        a.p0 = p0;
        a.T = tn;
        a.eps = g.norm_eps;
        ds::prep_batch(a, s);
        ds::win_store(Ly.raw, ds_ring_, B.keys, n_hist, p0, tn, D, s);
        if (Ly.kv_src) {
            d41::PublishArgs pa;
            pa.v = B.ckv;
            pa.g = r == 2 ? B.csc : nullptr;
            pa.pend = F->v41_pend[Ly.slot];
            pa.norm = Ly.comp_norm;
            pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
            pa.idx_k_norm = Ly.idx_k_norm;
            pa.comp_cache = Ly.comp_cache;
            pa.idx_cache = Ly.idx_cache;
            pa.ratio = r;
            pa.D = D;
            pa.idx_dim = g.idx_key;
            pa.n_rot = g.n_rot;
            pa.rope = crope;
            pa.eps = g.norm_eps;
            d41::publish_batch(pa, p0, tn, FastState::kV41PendRing, s);
        }
        if (!attn) {
            S->mark("v41_attn", s);
            return true;
        }
        // 3. q, the indexer's q, their RoPE
        dense_parent = "v41_q";
        hgemm(Ly.q_b, HD, g.q_lora, B.qr16, g.q_lora, B.q, HD);
        if (Ly.idx_src) hgemm(Ly.idx_q_b_q, IQ, g.q_lora, B.qr16, g.q_lora, B.iq, IQ);
        d41::q_rope_batch(B.q, g.n_head, D, g.n_rot, rope, Ly.idx_src ? B.iq : nullptr, g.idx_heads, g.idx_key, crope,
                          p0, tn, s);
        S->mark("v41_q", s);
        // 4. the indexer (rows whose visible compressed rows outgrow top_k), in row groups the score buffer holds;
        // the candidate blocks / mask a row at a time on the rows past them; the selection into each row's own
        // slot, which the layers reading this source's selection take
        int* const sel0 = (int*) (S->v41_rows + (size_t) row0 * vr);
        const int sel_ld = (int) (vr / sizeof(int));
        if (r != 0 && Ly.idx_src && (p0 + tn) / r > g.idx_top_k) {
            const size_t cap = (size_t) B.score_rows * (size_t) B.score_ld;
            const int cand_min = g.cand_blocks * g.cand_bs;
            // the candidate blocks over a group (v1.3.63: a launch a group, not three or four a row - a 60K prompt
            // took ~44K rows a layer past cand_min) take their scratch from the score buffer's end: a row costs its
            // scores, its block maxima and its block selection.  MANTIC_V41_CAND_ROW=1: a row at a time
            static const bool cand_row = [] { const char* v = getenv("MANTIC_V41_CAND_ROW"); return v && std::atoi(v) == 1; }();
            const int maxv = std::max(1, (p0 + tn) / r);
            const bool cand = il >= g.cand_layer && maxv > cand_min, cand_grp = cand && !cand_row;
            for (int g0 = 0; g0 < tn;) {
                if (prefill_cancelled(err)) return false;
                const int gn = (int) mantic::prefill::dsv41::group_rows(cap, (size_t) maxv, (size_t) g.cand_bs,
                                                                      (size_t) g.cand_blocks, (size_t) (tn - g0), cand_grp);
                if (gn == 0) {
                    err = "deepseek41: prefill index scratch cannot hold one visible score row and its candidates";
                    return false;
                }
                const int ld = std::max(1, (p0 + g0 + gn) / r);
                const auto score_span = S->detail_spans.begin(S->stats != nullptr, "v41_index_score", "v41_index",
                                                              il, p0 + g0, gn, s);
                static const bool compact_env = [] {
                    const char* v=getenv("MANTIC_DS41_PREFILL_COMPACT");return v && std::atoi(v)==1;
                }();
                // Capture requests use the full scores, before masking, as the
                // replay format specifies. o16 is idle until attention ends;
                // its T*64*512 halves easily hold T*2048 block IDs.
                const bool compact = compact_env && !getenv("MANTIC_DS41_INDEX_CAPTURE") && il>g.cand_layer &&
                    g.idx_heads==32 && g.cand_bs==8 && g.cand_blocks==2048 && (p0+g0+1)/r>cand_min;
                // The ratio-1 sources on tensor cores (the index mode mma-refine, as the ratio-2 sources): the
                // candidate layer scans every visible row and the layers behind it their 16,384 candidate rows, for
                // every row of the prompt, with the exact FP32 kernel - 0.29 ms a prompt row at 131K context for the
                // candidate layer and 0.04 for each of the four behind it, a fifth of a 1K - 2K-token turn there.
                // Scored approximately first and exactly only where a value can decide (the top-k; a block's
                // possible maxima, for the blocks that could be candidates), the selections and the masks are the
                // exact kernel's. o16 holds the block ids, then the shortlists.
                static const bool index_capture = getenv("MANTIC_DS41_INDEX_CAPTURE") != nullptr;
                const bool refine1 = r == 1 && !index_capture && g.cand_bs == 8 && g.cand_blocks == 2048 &&
                                     ds::indexer_batch_refine_ratio1_enabled(g.idx_heads);
                const bool refined_cand = refine1 && cand_grp && il == g.cand_layer;
                int* const block_ids = (int*) B.o16;
                int* const shortlist = (int*) B.o16 + (size_t) tn * 2048;
                constexpr int kShortlist = 8192;
                if(compact && refine1)
                    ds::indexer_masked_batch_approx(B.iq+(size_t)g0*IQ,Ly.idx_cache,B.iw+(size_t)g0*g.idx_heads,
                        r,p0+g0,gn,B.score,ld,(const unsigned char*)(sel0+(size_t)g0*sel_ld+g.idx_top_k),
                        (size_t)sel_ld*sizeof(int),keep_packed,block_ids,s);
                else if(compact)
                    ds::indexer_masked_batch_scores(B.iq+(size_t)g0*IQ,Ly.idx_cache,B.iw+(size_t)g0*g.idx_heads,
                        r,p0+g0,gn,B.score,ld,(const unsigned char*)(sel0+(size_t)g0*sel_ld+g.idx_top_k),
                        (size_t)sel_ld*sizeof(int),keep_packed,block_ids,s);
                else if(refined_cand)
                    ds::indexer_batch_refined_candidates(B.iq + (size_t) g0 * IQ, Ly.idx_cache,
                        B.iw + (size_t) g0 * g.idx_heads, r, p0 + g0, gn, B.score, ld, g.idx_top_k, cand_min, g.cand_bs,
                        g.cand_blocks, B.score + (size_t) gn * ld, (ld + g.cand_bs - 1) / g.cand_bs,
                        sel0 + (size_t) g0 * sel_ld, sel_ld, B.refine, shortlist, s, kShortlist);
                else
                    ds::indexer_batch_scores(B.iq + (size_t) g0 * IQ, Ly.idx_cache, B.iw + (size_t) g0 * g.idx_heads,
                                             g.idx_heads, r, p0 + g0, gn, B.score, ld, s);
                S->detail_spans.end(score_span, s);
                if (!index_replay::capture("prefill", il, B.iq + (size_t) g0 * IQ, Ly.idx_cache,
                                           B.iw + (size_t) g0 * g.idx_heads, B.score, g.idx_heads, r,
                                           p0 + g0, gn, ld, s, err)) return false;
                const auto candidate_span = S->detail_spans.begin(S->stats != nullptr && cand, "v41_index_candidate",
                                                                  "v41_index", il, p0 + g0, gn, s);
                if (cand_grp) {
                    const int bld = (ld + g.cand_bs - 1) / g.cand_bs;
                    float* const bscore = B.score + (size_t) gn * ld;
                    int* const bsel = (int*) (bscore + (size_t) gn * bld);
                    int* const sel_g = sel0 + (size_t) g0 * sel_ld;
                    if (il == g.cand_layer)
                        d41::candidates_batch(B.score, ld, r, p0 + g0, gn, cand_min, g.cand_bs, g.cand_blocks, bscore,
                                              bld, bsel, sel_g, sel_ld, g.idx_top_k, s, keep_packed);
                    else
                        d41::candidate_mask_batch(B.score, ld, r, p0 + g0, gn, cand_min, g.cand_bs, sel_g, sel_ld,
                                                  g.idx_top_k, s, keep_packed);
                } else if (cand)
                    for (int t = g0; t < g0 + gn; ++t) {
                        const int n_vis = (p0 + t + 1) / r;
                        if (n_vis <= cand_min) continue;
                        float* const sc = B.score + (size_t) (t - g0) * ld;
                        unsigned char* const keep = (unsigned char*) (sel0 + (size_t) t * sel_ld + g.idx_top_k);
                        if (il == g.cand_layer)
                            d41::candidates(sc, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore, F->v41_bsel, keep, s,
                                            keep_packed);
                        else
                            d41::candidate_mask(sc, n_vis, g.cand_bs, keep, s, keep_packed);
                    }
                S->detail_spans.end(candidate_span, s);
                const auto select_span = S->detail_spans.begin(S->stats != nullptr, "v41_index_select", "v41_index",
                                                               il, p0 + g0, gn, s);
                bool selected = false;
                if (refined_cand) {
                    // (its scores are the exact ones wherever a value decides: the select below reads them)
                } else if (compact && refine1)
                    selected = ds::indexer_batch_refine(B.iq + (size_t)g0*IQ, Ly.idx_cache, B.iw + (size_t)g0*g.idx_heads,
                        r, p0+g0, gn, B.score, ld, g.idx_top_k, sel0 + (size_t)g0*sel_ld, sel_ld, B.refine, shortlist, s,
                        kShortlist, block_ids);
                else if (ds::indexer_batch_refinement_enabled(g.idx_heads, r))
                    selected = ds::indexer_batch_refine(B.iq + (size_t)g0*IQ, Ly.idx_cache, B.iw + (size_t)g0*g.idx_heads,
                        r, p0+g0, gn, B.score, ld, g.idx_top_k, sel0 + (size_t)g0*sel_ld, sel_ld, B.refine, (int*)B.o16, s);
                if (!selected) ds::indexer_batch_select(B.score, ld, r, p0 + g0, gn, g.idx_top_k,
                                                       sel0 + (size_t) g0 * sel_ld, sel_ld, s);
                S->detail_spans.end(select_span, s);
                g0 += gn;
            }
        }
        S->mark("v41_index", s);
        // 5. attention over each row's window and compressed rows (all visible ones while they fit top_k)
        ds::attend_batch(B.q, B.keys, n_hist, g.n_swa, Ly.comp_cache, sel0, g.idx_top_k, r == 0 ? 0 : -r, Ly.sinks,
                         g.n_head, D, g.n_rot, rope, p0, tn, B.o, s, sel_ld);
    } else {
        // 2. q_a's norm (its q8_1 rows into o16, free until step 5), q_b and the indexer's q
        if (attn) {
            d41::rms_rows(B.qr_raw, tn, Ly.q_a_norm, g.norm_eps, g.q_lora, B.qr, (void*) B.o16, s);
            ds::to_f16(B.qr, B.qr16, (int64_t) tn * g.q_lora, s);
            hgemm(Ly.q_b, HD, g.q_lora, B.qr16, g.q_lora, B.q, HD);
            if (Ly.idx_src) hgemm(Ly.idx_q_b_q, IQ, g.q_lora, B.qr16, g.q_lora, B.iq, IQ);
        }
        S->mark("v41_proj", s);
        // 3. a token at a time: the window ring, the KV source's row, q's RoPE, the indexer, the attention
        for (int t = 0; t < tn; ++t) {
            if ((t & 255) == 255) progress_beat();   // (the watchdog: a slow layer is not a stuck one)
            const int p = p0 + t;
            ds::PrepArgs a;   // (its qr half on row t too: F->qr / qr_q, which nothing reads after)
            a.qr_raw = B.qr_raw + (size_t) t * g.q_lora;
            a.q_a_norm = Ly.q_a_norm;
            a.qr = F->qr;
            a.qr_q = F->qr_q;
            a.q_lora = g.q_lora;
            a.kv_raw = B.kv_raw + (size_t) t * D;
            a.kv_norm = Ly.kv_a_norm;
            a.raw = Ly.raw;
            a.ring = ds_ring_;
            a.head_dim = D;
            a.n_rot = g.n_rot;
            a.rope = rope;
            a.comp_rope = crope;
            a.p = p;
            a.eps = g.norm_eps;
            ds::prep(a, s);
            if (Ly.kv_src) {
                d41::PublishArgs pa;
                pa.v = B.ckv + (size_t) t * D;
                pa.g = r == 2 ? B.csc + (size_t) t * D : nullptr;
                pa.pend = F->v41_pend[Ly.slot] + (size_t) ((p / 2) % FastState::kV41PendRing) * 2 * D;
                pa.norm = Ly.comp_norm;
                pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
                pa.idx_k_norm = Ly.idx_k_norm;
                pa.comp_cache = Ly.comp_cache;
                pa.idx_cache = Ly.idx_cache;
                pa.ratio = r;
                pa.p = p;
                pa.D = D;
                pa.idx_dim = g.idx_key;
                pa.n_rot = g.n_rot;
                pa.rope = crope;
                pa.eps = g.norm_eps;
                d41::publish(pa, s);
            }
            if (!attn) continue;
            float* const q = B.q + (size_t) t * HD;
            float* const iq = Ly.idx_src ? B.iq + (size_t) t * IQ : nullptr;
            d41::q_rope(q, g.n_head, D, g.n_rot, rope, iq, g.idx_heads, g.idx_key, crope, p, s);
            int* const sel_buf = (int*) (S->v41_rows + (size_t) (row0 + t) * vr);
            unsigned char* const keep_buf = (unsigned char*) (sel_buf + g.idx_top_k);
            int n_comp = 0;
            const int* sel = nullptr;
            if (r != 0) {
                const int n_vis = (p + 1) / r;
                if (n_vis > g.idx_top_k) {
                    if (Ly.idx_src) {
                        ds::indexer_scores(iq, Ly.idx_cache, B.iw + (size_t) t * g.idx_heads, g.idx_heads, n_vis,
                                           F->v41_score, s);
                        if (il == g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                            d41::candidates(F->v41_score, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore, F->v41_bsel,
                                            keep_buf, s, keep_packed);
                        if (il > g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                            d41::candidate_mask(F->v41_score, n_vis, g.cand_bs, keep_buf, s, keep_packed);
                        ds::indexer_select(F->v41_score, n_vis, g.idx_top_k, sel_buf, s);
                    }
                    n_comp = g.idx_top_k;
                    sel = sel_buf;
                } else {
                    n_comp = n_vis;
                }
            }
            ds::attend(q, Ly.raw, ds_ring_, std::min(p + 1, g.n_swa), Ly.comp_cache, sel, n_comp, Ly.sinks, g.n_head, D,
                       g.n_rot, rope, p, B.o + (size_t) t * HD, s);
        }
    }
    S->mark("v41_attn", s);
    if (skip_output) return true;
    // 4. the grouped output LoRA, then wo_b
    dense_parent = "v41_out";
    ds::to_f16(B.o, B.o16, (int64_t) tn * HD, s);
    const int gin = HD / g.o_groups;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0) {
        err = "deepseek41 prefill: wo_a type " + std::to_string(Ly.out_a.type);
        return false;
    }
    for (int gi = 0; gi < g.o_groups; ++gi) {
        WSlot sl = Ly.out_a;
        sl.q = (const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow;
        hgemm(sl, g.o_lora, gin, B.o16 + (size_t) gi * gin, HD, B.oa + (size_t) gi * g.o_lora, OL);
    }
    ds::to_f16(B.oa, B.oa16, (int64_t) tn * OL, s);
    hgemm(Ly.out_b, E, OL, B.oa16, OL, mixer, E);
    abl_apply(il, 0, mixer, tn, E, s);
    S->mark("v41_out", s);
    return true;
}

// deepseek41: one Engram block's adds (bn tokens, their FP16 rows kd values apart - dsv41_engram_prompt expands them
// on the GPU -, R's rows 4 x n_embd apart): engram_kv as an FP16 GEMM on its dequantized weight - the token path's
// GEMV read its ~160 MB again for every token, ~0.3 ms a token and layer on an AI PRO R9700 - then the gate and add a
// token a block.  The mixer's sub-batch buffers are free here (the Engram add comes before the layer's attention)
bool Ds41Model::prefill_v41_engram_block(int il, int bn, int kd, const uint16_t* rows, float* R, std::string& err,
                                       engram_detail::CudaProfile* profile) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Ds41Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int N = 5 * g.n_embd;
    const float one = 1.0f, zero = 0.0f;
    Carve c{(uint8_t*) S->uni};
    const uint16_t* const x16 = rows;
    float* const kv = c.take<float>((size_t) bn * N);
    const WSlot& w = Ly.eng_kv;
    const size_t full_bytes = (size_t) N * kd * sizeof(uint16_t);
    const size_t cap = engram_gpu_cap_bytes();
    const bool fits = cap >= kEngramPipelineReserve && full_bytes <= cap - kEngramPipelineReserve;
    if (fits && !S->eng_wallocation_failed && S->eng_wbytes < full_bytes) {
        if (S->eng_w16) { cudaFree(S->eng_w16); S->eng_w16 = nullptr; S->eng_wsrc = nullptr; S->eng_wbytes = 0; }
        if (cudaMalloc((void**) &S->eng_w16, full_bytes) == cudaSuccess) S->eng_wbytes = full_bytes;
        else { (void) cudaGetLastError(); S->eng_wallocation_failed = true; }
    }
    const bool cached = fits && S->eng_w16 != nullptr;
    const bool cache_miss = cached && (S->eng_wsrc != w.q || S->eng_wlayer != il || S->eng_wtype != w.type ||
                                      S->eng_wkd != kd || S->eng_wn != N);
    if (profile) {
        profile->projection_cache_bytes = S->eng_wbytes;
        if (!cached) ++profile->projection_uncached_blocks;
        else if (cache_miss) ++profile->projection_cache_misses;
        else ++profile->projection_cache_hits;
    }
    if (cache_miss) {
        if (profile) profile->projection_decoded_bytes += full_bytes;
        engram_detail::CudaTimer decode(profile, engram_detail::Phase::projection_decode, s);
        if (w.type == gf::kTypeBF16) gb::bf16_to_f16((const uint16_t*) w.q, S->eng_w16, (int64_t) N * kd, s);
        else mantic::kernels::dequant_f16(w.type, w.q, 0, N, kd, S->eng_w16, s);
        if (!fast::cuda_ok(cudaGetLastError(), "v41 Engram projection decode", err)) return false;
        S->eng_wsrc = w.q; S->eng_wlayer = il; S->eng_wtype = w.type; S->eng_wkd = kd; S->eng_wn = N;
    }
    // Reuse the decoded matrix without changing the GEMM tile shapes. Keeping
    // the original output slices avoids a second source of numerical drift
    // from cuBLAS selecting a different reduction for one full-width product.
    const int step = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / kd));
    for (int r0 = 0; r0 < N; r0 += step) {
        const int n = std::min(step, N - r0);
        const uint16_t* weights = cached ? S->eng_w16 + (size_t) r0 * kd : S->w16;
        if (!cached) {
            if (profile) profile->projection_decoded_bytes += (size_t) n * kd * sizeof(uint16_t);
            engram_detail::CudaTimer decode(profile, engram_detail::Phase::projection_decode, s);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * kd, S->w16, (int64_t) n * kd, s);
            else mantic::kernels::dequant_f16(w.type, w.q, r0, n, kd, S->w16, s);
        }
        engram_detail::CudaTimer projection(profile, engram_detail::Phase::projection, s);
        const auto status = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, bn, kd, &one, weights, CUDA_R_16F, kd, x16,
                                        CUDA_R_16F, kd, &zero, kv + r0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS) {
            err = "v41 Engram GEMM failed: " + std::to_string((int) status);
            return false;
        }
    }
    engram_detail::CudaTimer add(profile, engram_detail::Phase::add, s);
    mantic::kernels::dsv41::engram_add_rows(R, kv, Ly.eng_qn, Ly.eng_kn, g.n_embd, g.norm_eps, bn, s);
    return true;
}

// ---------------------------------------------------------------- one half's layers over a chunk
bool Ds41Model::prefill_half(int64_t p0, int T, std::string &err, int join_cut_rows, int join_layer, bool trim_tail) {
    if (prefill_cancelled(err)) return false;
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Ds41Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const int E = g.n_embd, DI = g.d_inner(), K = g.n_exp_used;
    mantic::prefill::ScopedRowPointers<16> joined_row_pointers;
    bool joined_trimmed = false;
    if (join_cut_rows && (!g.v41 || !S->has_dsa || join_cut_rows < 0 || join_cut_rows >= T ||
                         join_layer <= l0_ || join_layer >= l1_ || pf_kv_cut_ >= 0)) {
        err = "deepseek41: invalid joined prompt-cut interval"; return false;
    }
    if (trim_tail && (!g.v41 || g.n_layers != 40 || g.n_swa != 128 || !S->has_dsa || pf_kv_cut_ >= 0)) {
        err = "deepseek41: invalid progressive-tail interval"; return false;
    }
    const auto rebase_rows = [&](int discard) {
        if (discard <= 0 || discard >= T) return false;
        const size_t trim = size_t(discard), width = size_t(E);
        const bool ok =
            joined_row_pointers.shift(S->R, trim, 4 * width) && joined_row_pointers.shift(S->x, trim, width) &&
            joined_row_pointers.shift(S->x16, trim, width) && joined_row_pointers.shift(S->mixer, trim, width) &&
            joined_row_pointers.shift(S->ffn, trim, width) && joined_row_pointers.shift(S->pre, trim, 4) &&
            joined_row_pointers.shift(S->post, trim, 4) && joined_row_pointers.shift(S->pre2, trim, 4) &&
            joined_row_pointers.shift(S->onehot, trim, 4) && joined_row_pointers.shift(S->comb, trim, 16) &&
            joined_row_pointers.shift(S->ss, trim, 1) && joined_row_pointers.shift(S->mix, trim, 24) &&
            joined_row_pointers.shift(S->v41_rows, trim, prefill_v41_row()) &&
            joined_row_pointers.shift(S->toks_d, trim, 1) && joined_row_pointers.shift(S->img_d, trim, 1);
        if (!ok) return false;
        p0 += discard; T -= discard;
        S->profile_pos = p0; S->profile_rows = T;
        return true;
    };
    const auto planned_ffn_rows = [&](int layer) {
        int rows = join_cut_rows && !joined_trimmed && layer >= join_layer ? T - join_cut_rows : T;
        if (trim_tail && layer >= 20) rows = mantic::prefill::tail_keep_rows(rows, layer, g.n_layers, g.n_swa);
        return rows;
    };
    const auto active_join_prefix = [&] {
        return mantic::prefill::join_cut_active_prefix(T, join_cut_rows, joined_trimmed);
    };
    const auto profile_dense_segments = [&](const char* stage, int batch) {
        const int prefix = active_join_prefix();
        if (prefix && S->stats) std::fprintf(S->stats,
            "{\"kind\":\"join_dense_segments\",\"request\":%llu,\"device\":%d,\"layer\":%d,"
            "\"position\":%lld,\"rows\":%d,\"prefix_rows\":%d,\"stage\":\"%s\",\"batch_rows\":%d}\n",
            (unsigned long long) S->request, dev_, S->profile_layer, (long long) p0, T, prefix, stage, batch);
    };
    const float one = 1.0f, zero = 0.0f;
    // Qualification mode: expert arithmetic must not change with residency or learned host placement.
    static const bool repro_env = [] {
        const char* v = getenv("MANTIC_DS41_PREFILL_REPRO");
        return v && std::strcmp(v, "1") == 0;
    }();
    const bool reproducible = g.v41 && repro_env;

    // Y[t][N] (row stride ldy) = alpha * X[t][K] (F32, row stride ldx) . W[N][K]^T, W BF16 (widened in slices)
    const auto sgemm_bf16 = [&](const uint16_t* W, int N, int Kd, const float* X, int ldx, float* Y, int ldy, int Tn,
                                float alpha, int prefix = 0) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w32_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            gb::bf16_to_f32(W + (size_t) r0 * Kd, S->w32, (int64_t) n * Kd, s);
            // W is widened once; independent column views retain each original
            // prefix/tail GEMM shape without another weight or activation arena.
            for (int t0 = 0, tn = 0; t0 < Tn; t0 += tn) {
                tn = mantic::prefill::join_cut_mixer_rows(Tn, t0, Tn, prefix);
                blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, Kd, &alpha, S->w32, Kd,
                                    X + (size_t) t0 * ldx, ldx, &zero, Y + (size_t) t0 * ldy + r0, ldy),
                        "sgemm");
            }
        }
    };
    // Y[t][N] = X16[t][K] . deq(W)[N][K]^T (tensor cores, F32 accumulate); beta = 1 adds to Y.  A BF16 weight (a
    // projection the GGUF keeps unquantized) is narrowed to FP16 the same way
    const auto hgemm_q = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn,
                             float beta) {
        int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));

        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            const uint16_t* weights = S->dense_weights(w, N, Kd, r0, n, "shexp", S->profile_layer, p0, Tn, s);
            const auto span = S->dense_span("dense_gemm", "shexp", S->profile_layer, p0, Tn, s);
            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, weights, CUDA_R_16F, Kd, X16,
                                 CUDA_R_16F, ldx, &beta, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "gemm f16");
            S->detail_spans.end(span, s);
        }
    };
    // The mHC read half: row-local updates remain batched; joined chunks retain
    // the original prefix/tail SGEMM shapes for both attention and FFN reads.
    const auto hc_read = [&](const float* block_out, const uint16_t* fn, const float* scale, const float* base,
                             const float* norm, const float* pre_use = nullptr, float* pre_out = nullptr) {
        gb::hc_update(block_out, S->R, S->post, S->comb, S->ss, T, E, s);
        sgemm_bf16(fn, 24, 4 * E, S->R, 4 * E, S->mix, 24, T, 1.0f, active_join_prefix());
        gb::HcFinishArgs h;
        h.mix = S->mix;
        h.ss = S->ss;
        h.R = S->R;
        h.w_scale = scale;
        h.w_base = base;
        h.norm_w = norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = E;
        h.T = T;
        h.pre = pre_out != nullptr ? pre_out : S->pre;
        h.pre_use = pre_use;
        h.post = S->post;
        h.comb = S->comb;
        h.x = S->x;
        h.x16 = S->x16;
        gb::hc_finish(h, s);
    };

    // MANTIC_CB_DIR seam dumps of the chunk's LAST row, under the token path's names (debug only, synchronous)
    static const char* cb_dir = getenv("MANTIC_PF_CB_DIR") != nullptr ? getenv("MANTIC_PF_CB_DIR") : getenv("MANTIC_CB_DIR");   // (MANTIC_PF_CB_DIR: apart from the token path's)
    // A single-device prompt chunk only conditions later tokens; decode computes the last prompt token and its
    // logits separately. The terminal layer's outputs have no reader unless NextN is loaded. Keep its mixer/cache
    // updates, but omit the output projection and FFN (including both mHC write halves). Split boundaries and seam
    // dumps consume these rows, so keep their full path. MANTIC_PREFILL_TAIL_SKIP=0 is the A/B baseline.
    const char* tail_env = getenv("MANTIC_PREFILL_TAIL_SKIP");
    const bool tail_skip = !prefill_logits && l0_ == 0 && l1_ == g.n_layers && split_next_ == nullptr &&
                           dsp_ == nullptr && (cb_dir == nullptr || !cb_dir[0]) &&
                           (tail_env == nullptr || std::atoi(tail_env) != 0);
    const auto dump_row = [&](const std::string& name, const float* rows, int width, int row = -1) {
        static const char* trace = getenv("MANTIC_DS41_TRACE_ROWS");
        if (trace && trace[0]) {
            std::vector<float> sample((size_t) width);
            if (cudaMemcpyAsync(sample.data(), rows + (size_t) (row < 0 ? T - 1 : row) * width,
                                sample.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess) std::abort();
            const std::string path = std::string(trace) + "/" + std::to_string(S->request) + "-" +
                std::to_string(p0) + "-" + std::to_string(T) + "-" + name + ".f32";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(sample.data(), sizeof(float), sample.size(), f); std::fclose(f);
            } else std::abort();
        }
        if (cb_dir == nullptr || !cb_dir[0]) return;
        cudaStreamSynchronize(s);
        std::vector<float> buf((size_t) width);
        cudaMemcpy(buf.data(), rows + (size_t) (row < 0 ? T - 1 : row) * width, (size_t) width * sizeof(float),
                   cudaMemcpyDeviceToHost);
        if (FILE* f = std::fopen((std::string(cb_dir) + "/" + name + ".f32").c_str(), "wb")) {
            std::fwrite(buf.data(), 4, buf.size(), f);
            std::fclose(f);
        }
    };

    // ---- the disk reader: one thread for the chunk, reading the experts the MoE layers append - (layer, expert) in
    //      order - into the pinned landing ring, while the resident product and the RAM-tier groups run (Mercury,
    //      2.6k-token prompt: 5.1 -> 4.5 ms/token).  A layer appends its disk-only experts once its plan is known.
    //      From kPredT tokens on (MANTIC_PREFILL_PRED_T=<tokens>, 0 = never), a layer also appends the NEXT MoE
    //      layer's whole disk-only set (a superset of what it will route), so those reads overlap its attention too.
    //      With the 12-slot ring it was slower (the reader could not get ahead); with the deep ring it pays from 2k
    //      chunks (Mercury 16k prompt at 2048-token chunks: 394 -> 417 tok/s).  A slot is refilled once the copy that
    //      read it ran (ev_land) and the layers moved past it.
    const int KL = S->nland;
    constexpr int kPredT = 1024;
    struct DiskQ {
        std::mutex mu;
        std::vector<std::pair<int, int>> q;
        std::atomic<int> n{0}, landed{0}, copied{0};
        std::atomic<bool> stop{false};
        int push(int il, int e) {
            std::lock_guard<std::mutex> lk(mu);
            q.emplace_back(il, e);
            n.store((int) q.size(), std::memory_order_release);
            return (int) q.size() - 1;
        }
    } dq;
    // MANTIC_DISK_QD=<n>: experts read at once (one batch across the workers) when they are queued and their
    // slots free - an NVMe gives more with a few in flight (Uranus 1.87 -> 2.2 GB/s at 2, Mercury 2.65 -> 2.96).
    // Up to 32: on Windows each read has a fixed cost, so more in flight matter more (RX 7900 XTX, PCIe 4 NVMe,
    // with MANTIC_READ_CHUNKS=1: 1.66 GB/s at 2 -> 4.27 GB/s at 16)
    static constexpr int kMaxDiskQd = 32;
    static const int disk_qd = [] {
        const char* v = getenv("MANTIC_DISK_QD");
        return std::max(1, std::min(kMaxDiskQd, v ? std::atoi(v) : 2));
    }();
    // MANTIC_DISK_READERS=<n>: n reader threads, each with one expert in flight (its three parts read whole), every
    // expert handed on the moment it and those before it landed - instead of one reader reading disk_qd experts at a
    // time across the workers and handing the batch on when all of it landed.  A DRAM-less NVMe (Kingston NV3) reads
    // 1.6 GB/s in the 256 KB pieces the workers read and 3.0 GB/s in 2 MB ones; a deeper batch bought short prompts the
    // throughput (514 tokens: 6.8 -> 5.9 s) but cost long ones the first expert's wait (8k tokens: 9.7 -> 10.7 s)
    static const int n_readers = [] {
        const char* v = getenv("MANTIC_DISK_READERS");
        return v ? std::max(0, std::min(16, std::atoi(v))) : 0;
    }();
    std::atomic<int> rnext{0};
    std::mutex land_mu;
    std::vector<int> land_seq((size_t) std::max(1, KL), -1);
    const auto reader_one = [&] {
        cudaSetDevice(dev_);
        for (;;) {
            const int k = rnext.fetch_add(1);
            for (int spin = 0; dq.n.load(std::memory_order_acquire) <= k ||
                               !mantic::prefill::disk_slot_ready(k, KL, dq.landed.load(std::memory_order_acquire),
                                                                dq.copied.load(std::memory_order_acquire));
                 ++spin) {
                if (dq.stop.load()) return;
                if (spin < 1024) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            cudaEventSynchronize(S->ev_land[(size_t) (k % KL)]);   // the slot's last copy (this chunk's or earlier)
            std::pair<int, int> it;
            {
                std::lock_guard<std::mutex> lk(dq.mu);
                it = dq.q[(size_t) k];
            }
            uint8_t* land = S->gpin + (size_t) (k % KL) * S->gstride;
            fast_read_expert(it.first, it.second, land);
            std::lock_guard<std::mutex> lk(land_mu);
            land_seq[(size_t) (k % KL)] = k;
            int l = dq.landed.load(std::memory_order_relaxed);
            while (land_seq[(size_t) (l % KL)] == l) ++l;
            dq.landed.store(l, std::memory_order_release);
        }
    };
    std::thread reader([&] {
        cudaSetDevice(dev_);
        if (n_readers > 0) {
            std::vector<std::thread> more;
            for (int i = 1; i < n_readers; ++i) more.emplace_back(reader_one);
            reader_one();
            for (auto& t : more) t.join();
            return;
        }
        // each part in pieces across the workers, as the decode's disk path (MANTIC_READ_CHUNKS)
        static const int kChunks = [] {
            const char* v = getenv("MANTIC_READ_CHUNKS");
            return std::max(1, std::min(16, v ? std::atoi(v) : 8));
        }();
        for (int k = 0;;) {
            while (dq.n.load(std::memory_order_acquire) <= k ||
                   !mantic::prefill::disk_slot_ready(k, KL, dq.landed.load(std::memory_order_acquire),
                                                    dq.copied.load(std::memory_order_acquire))) {
                if (dq.stop.load()) return;
                std::this_thread::yield();
            }
            // this one, and the ones after it that are queued and whose slots are free already
            int nb = 1;
            while (nb < disk_qd && dq.n.load(std::memory_order_acquire) > k + nb &&
                   mantic::prefill::disk_slot_ready(k + nb, KL, dq.landed.load(std::memory_order_acquire),
                                                    dq.copied.load(std::memory_order_acquire)))
                ++nb;
            std::pair<int, int> it[kMaxDiskQd];
            uint8_t* land[kMaxDiskQd];
            for (int b = 0; b < nb; ++b) {
                cudaEventSynchronize(S->ev_land[(k + b) % KL]);   // the slot's last copy (this chunk's or earlier)
                std::lock_guard<std::mutex> lk(dq.mu);
                it[b] = dq.q[(size_t) (k + b)];
                land[b] = S->gpin + (size_t) ((k + b) % KL) * S->gstride;
            }
            F->workers->run(nb * 3 * kChunks, [&](int job) {
                const int b = job / (3 * kChunks), part = job % (3 * kChunks);
                fast_read_part(it[b].first, it[b].second, part / kChunks, land[b], part % kChunks, kChunks);
            });
            k += nb;
            dq.landed.store(k, std::memory_order_release);
        }
    });
    struct Joiner {
        std::thread& t;
        DiskQ& q;
        uint64_t& issued;
        ~Joiner() {
            q.stop.store(true);
            if (t.joinable()) t.join();
            issued += (uint64_t) q.n.load();
        }
    } joiner{reader, dq, S->disk_issued};
    // MANTIC_PREFILL_PRED_T=<tokens>: the chunk size from which the next layer's disk set is read ahead (0 = never)
    static const int pred_t = [] {
        const char* v = getenv("MANTIC_PREFILL_PRED_T");
        return v ? std::atoi(v) : kPredT;
    }();
    int pred_layer = -1, pred0 = 0;   // the predicted segment: its layer, first index and experts (ascending)
    std::vector<int> pred_e;
    // the experts of layer il that are neither resident in its main slots nor held by the RAM tier (ascending)
    const auto disk_only = [&](int il) {
        std::vector<int> v;
        const auto& P = F->lp[(size_t) il];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        std::vector<char> res((size_t) g.n_expert, 0);
        std::lock_guard<std::mutex> lk(F->mu);
        for (int sl = 0; sl < P.n_main; ++sl)
            if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) res[(size_t) P.key[(size_t) sl]] = 1;
        for (int e = 0; e < g.n_expert; ++e) {
            if (res[(size_t) e]) continue;
            const int rs = F->ram_of[(size_t) il * g.n_expert + e];
            if (rs >= 0 && RC.st[(size_t) rs] == FastState::kRHold) continue;
            const int vs = F->slot_of[(size_t) il * g.n_expert + e];   // a tail slot this prompt did not borrow
            if (vs >= 0 && P.st[(size_t) vs] == FastState::kResident) continue;
            v.push_back(e);
        }
        return v;
    };

    // ---- PRESTAGING: layer il's predicted experts -> pbuf on the copy stream, behind what it carries (the layer
    //      before's staged groups) and once the layer before has read pbuf (ev_pfree)
    // a long deepseek41 prompt's chunk before its cut (prefill_run): layers up to kv_cut only, kv_cut's FFN skipped
    const int kv_cut = pf_kv_cut_;
    const int moe_end = kv_cut >= 0 ? kv_cut : l1_;   // (MoE layers that read experts: before it)
    const auto next_moe = [&](int il) {
        while (il < moe_end && !F->L[(size_t) il].moe) ++il;
        return il < moe_end ? il : l1_;
    };
    // whether layer il's host experts go to the iGPU (mantic_igpu_rows: fast's light row kernels on the APU's
    // integrated GPU, reading the RAM tier in place - an expert of ~20 rows 0.22 ms against ~1.2 on the 16 CPU
    // threads, Radeon 8060S).  MANTIC_PREFILL_IGPU=0: the CPU threads.  A call it cannot take: the CPU threads.
    static const bool pf_igpu = [] {
        const char* v = getenv("MANTIC_PREFILL_IGPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool unique_x = [] {
        const char* v = getenv("MANTIC_PREFILL_UNIQUE_X");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool igpu_iq1m = [] {
        const char* v = getenv("MANTIC_PREFILL_IGPU_IQ1M");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const auto igpu_lane = [&](int il) {
        const auto& Ly = F->L[(size_t) il];
        if (!igpu_iq1m && (Ly.gu_type == 29 || Ly.d_type == 29)) return false;
        const auto ok = [](int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 29; };
        return pf_igpu && F->igpu_rows != nullptr && ok(Ly.gu_type) && ok(Ly.d_type) && 2 * g.n_ff_exp <= E &&
               E % 256 == 0;
    };
    // Older libraries keep their synchronous path. A device failure can clear
    // these pointers between layers, so re-evaluate eligibility for each plan.
    const auto executor_available = [&]() {
        return S->executor != mantic::prefill::ExecutorMode::legacy &&
               (S->executor != mantic::prefill::ExecutorMode::balanced_v2 || S->executor_reserved_rows > 0) &&
               F->igpu_rows_start && F->igpu_rows_finish;
    };
    const auto prestage = [&](int il) {
        S->pre_layer = -1;
        S->pre_e.clear();
        // The cut layer's FFN consumes only the tail even when its preceding
        // layer still runs the joined physical chunk. Price its prestage for
        // that target interval, not for discarded prefix rows.
        const int target_rows = planned_ffn_rows(il);
        const int64_t target_position = p0 + T - target_rows;
        if (S->pbuf == nullptr || target_rows < kPreMinT || il >= l1_ || !F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0 ||
            (tail_skip && il == g.n_layers - 1))   // the skipped terminal FFN reads no experts
            return;
        const auto& Ly = F->L[(size_t) il];
        const auto& P = F->lp[(size_t) il];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        const int NE = g.n_expert;
        // an expert's predicted rows: its share of this machine's routing (the usage profile, which the prompts
        // feed) and of the layer's last chunk, half each
        double us = 0.0, ls = 0.0;
        for (int e = 0; e < NE; ++e) us += F->usage[(size_t) il * NE + e];
        const auto& lc = S->last_cnt[(size_t) il];
        for (int c : lc) ls += c;
        struct Cand {
            double pred;
            int e, rs;
        };
        std::vector<Cand> cand;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            for (int e = 0; e < NE; ++e) {
                const size_t key = (size_t) il * NE + e;
                const int vs = F->slot_of[key];
                if (vs >= 0 && vs < P.n && P.st[(size_t) vs] == FastState::kResident && P.key[(size_t) vs] == e)
                    continue;   // in VRAM (a main slot, or a tail slot this prompt did not borrow)
                const int rs = F->ram_of[key];
                if (rs < 0 || RC.st[(size_t) rs] != FastState::kRHold) continue;   // (disk: the reader's)
                double sh = 0.0, w = 0.0;
                if (us > 0.0) sh += F->usage[key] / us, w += 1.0;
                if (ls > 0.0 && !lc.empty()) sh += lc[(size_t) e] / ls, w += 1.0;
                const double pred = (w > 0.0 ? sh / w : 1.0 / NE) * (double) target_rows * K;
                if (pred >= kPreMinRows) cand.push_back(Cand{pred, e, rs});
            }
        }
        // the layer's count: the buffer's, or (MANTIC_PRESTAGE_ADAPT=1) what its mixer's window took before.
        // deepseek4 adapts by default (=0: the whole buffer): with the CPU lane's AVX-512 i-quant rows the host takes
        // the lightly routed experts the full buffer would have copied - Ryzen AI Max+ 395 + RTX 5090 on PCIe Gen4 x4,
        // UD-Q2_K_XL: a 5.6K prompt 693 -> 1065 tok/s, an 18K one 1752 -> 1720
        static const bool adapt = [&] {
            const char* v = getenv("MANTIC_PRESTAGE_ADAPT");
            return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : g.arch == 1;
        }();
        // ... and no more than the LAYER's mixer covers: a copy takes about as long as the mixer spends on 128 rows
        // (prefill_carve's rule for the chunk), and the buffer is carved for the chunk - a long prompt's trimmed
        // tail layers have 128 .. 2,668 rows under 54 .. 160 slots. Their copies were still queued at the plan,
        // ahead of the host lane's input: 35 - 79 ms late in nine layers of an 8K or 32K chunk, and the planner
        // then remembered those delays for layers of that size - the next turn of 1K - 4K new tokens left three
        // times the experts on the link with the lane half idle (2.4 s at 1,000 new tokens, 3.6 s at 1,100).
        const int cap = std::min(std::max(8, target_rows / 128),
                                 std::min(S->NP, (int) std::min<size_t>(S->pbuf_carved / P.stride,
                                                                        S->ev_pdone.size() * PrefillState::kPreEv)));
        // (deepseek4 before its first lesson: 64 experts for a 5.6K-token chunk, the cap from ~14K tokens on - the best
        // fixed counts measured there, so a server's first prompt does not pay the whole buffer)
        // (with the iGPU taking the host's experts, ~5x the CPU threads' rate: 32 for 8K tokens - 24 to 40 measured best)
        const double first = igpu_lane(il) ? 32.0 / 8000.0 : 64.0 / 5600.0;
        const double rate = S->pre_rate[Ly.recr ? 0 : 1] > 0.0 ? S->pre_rate[Ly.recr ? 0 : 1]
                                                                 : (adapt && g.arch == 1 ? first : 0.0);
        const int want = !adapt || rate <= 0.0 ? cap : std::max(std::min(cap, 16), std::min(cap, (int) std::lround(rate * target_rows)));
        const int n = (int) std::min<size_t>((size_t) want, cand.size());
        if (n == 0) return;
        std::partial_sort(cand.begin(), cand.begin() + n, cand.end(),
                          [](const Cand& a, const Cand& b) { return a.pred > b.pred; });
        cudaStreamWaitEvent(F->copy, S->ev_pfree, 0);
        cudaEventRecord(S->ev_pstart, F->copy);
        for (int j = 0; j < n; ++j) {
            const int sample = S->copy_begin(F->copy, Ly.blob, "prestage_h2d", true, il, target_position);
            const auto copied = cudaMemcpyAsync(S->pbuf + (size_t) j * P.stride,
                RC.base + (size_t) cand[(size_t) j].rs * RC.stride, Ly.blob, cudaMemcpyHostToDevice, F->copy);
            S->copy_end(sample, F->copy);
            if (S->executor == mantic::prefill::ExecutorMode::balanced_v2) {
                if (copied != cudaSuccess) {
                    if (sample >= 0) S->executor_copies[size_t(sample)].pending = false;
                    S->executor_copy_failed = true; return;
                }
                S->executor_copy_h2d += Ly.blob;
            }
            if ((j + 1) % PrefillState::kPreEv == 0 || j + 1 == n)
                cudaEventRecord(S->ev_pdone[(size_t) j / PrefillState::kPreEv], F->copy);
            S->pre_e.push_back(cand[(size_t) j].e);
        }
        cudaEventRecord(S->ev_pready, F->copy);
        if (S->trace) {
            cudaEventRecord(S->tr[(size_t) il].pre, F->copy);
            S->tr[(size_t) il].pre_n = n;
        }
        S->pre_layer = il;
        S->pre_issued += (uint64_t) n;
    };

    // whether layer il's plan may give experts to the CPU (MANTIC_PREFILL_CPU=0: never)
    static const bool pf_cpu = [] {
        const char* v = getenv("MANTIC_PREFILL_CPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const auto cpu_lane = [&](int il) {
        // Upstream 3f05905: the measured host-cost planner bounds the share;
        // a startup calibration threshold must not disable the lane for the entire process.
        return (S->executor != mantic::prefill::ExecutorMode::balanced_v2 ||
                (S->executor_reserved_rows > 0 && igpu_lane(il) && executor_available())) &&
               !reproducible && pf_cpu && F->cpu_pool && F->cpu_c_ms > 0.0 &&
               (size_t) il < F->cpu_fmt.size() && F->cpu_fmt[(size_t) il].n_ff > 0;
    };
    // the CPU lane's stream (x down, the rows' tokens down) and its pinned buffers
    const auto cpu_bufs = [&](int cpu_nrows) {
        if (S->executor == mantic::prefill::ExecutorMode::balanced_v2)
            return S->executor_reserved_rows >= cpu_nrows && cpu_nrows > 0 && S->id_h && S->xs;
        const bool grows = S->x_h_n < (size_t) T * E || S->rows_h_n < (size_t) cpu_nrows;
        const auto buffers_start = std::chrono::steady_clock::now();
        if (grows && prefill_phase) prefill_phase("host_buffers");
        bool ok = true;
        if (S->xs == nullptr)
            ok = cudaStreamCreateWithFlags(&S->xs, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_x, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_out, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_xd, cudaEventDisableTiming) == cudaSuccess;
        // (the iGPU reads x and the rows' tokens and writes the outputs in place: registered with it)
        const auto unreg = [&](const void* p) {
            if (p == nullptr) return;
            const auto it = std::find(S->ig_reg.begin(), S->ig_reg.end(), p);
            if (it == S->ig_reg.end()) return;
            const auto begin = std::chrono::steady_clock::now();
            if (F->igpu_unreg) F->igpu_unreg(p);
            S->host_span("hip_unregister", begin);
            S->ig_reg.erase(it);
        };
        const auto reg = [&](const void* p, size_t bytes) {
            if (F->igpu_rows == nullptr || F->igpu_reg == nullptr || p == nullptr) return;
            char e[256] = {0};
            const auto begin = std::chrono::steady_clock::now();
            if (F->igpu_reg(p, bytes, e, (int) sizeof e) == 0) S->ig_reg.push_back(p);
            else std::fprintf(stderr, "glm prefill: the iGPU cannot read a host buffer (%s) - the CPU threads compute\n", e);
            S->host_span("hip_register", begin);
        };
        if (ok && S->x_h_n < (size_t) T * E) {
            unreg(S->x_h);
            if (S->x_h) cudaFreeHost(S->x_h);
            S->x_h = nullptr;
            S->x_h_n = 0;
            const size_t need = (size_t) T * E;
            ok = cudaHostAlloc((void**) &S->x_h, need * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
            if (ok) { S->x_h_n = need; reg(S->x_h, need * sizeof(float)); }
        }
        if (ok && S->rows_h_n < (size_t) cpu_nrows) {
            unreg(S->rt_h);
            unreg(S->id_h);
            unreg(S->out_h);
            if (S->rt_h) cudaFreeHost(S->rt_h);
            if (S->id_h) cudaFreeHost(S->id_h);
            if (S->out_h) cudaFreeHost(S->out_h);
            S->rt_h = S->id_h = nullptr;
            S->out_h = nullptr;
            // (what this layer needs and a quarter more, at most a chunk's routes: T x K rows of n_embd floats
            // would be 2 GB of pinned memory at 16K tokens)
            S->rows_h_n = std::min((size_t) T * K, (size_t) cpu_nrows + (size_t) cpu_nrows / 4 + 64);
            ok = cudaHostAlloc((void**) &S->rt_h, S->rows_h_n * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &S->out_h, S->rows_h_n * E * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
            if (ok && F->igpu_rows != nullptr &&
                cudaHostAlloc((void**) &S->id_h, S->rows_h_n * sizeof(int), cudaHostAllocDefault) == cudaSuccess) {
                reg(S->id_h, S->rows_h_n * sizeof(int));
            }
            if (ok) {
                reg(S->rt_h, S->rows_h_n * sizeof(int));
                reg(S->out_h, S->rows_h_n * E * sizeof(float));
            } else {
                S->rows_h_n = 0; // a later request must retry incomplete allocations
            }
        }
        if (grows) {
            S->host_span("host_buffers", buffers_start);
            if (prefill_phase) prefill_phase("compute");
        }
        return ok;
    };

    S->profile_pos = p0;
    S->profile_rows = T;
    S->profile_layer = -1;
    if (S->stats) S->detail_spans.reset();
    S->mark("start", s);
    { // the chunk's Engram row numbers (the n-gram history advances) and layer 0's one-hot pre
        if (S->toks_h.size() != (size_t) T) { err = "glm prefill: deepseek41 has no host token ids"; return false; }
        if (!dsv41_engram_hash(S->toks_h.data(), p0, T, err)) return false;
        std::vector<float> oh((size_t) T * 4, 0.0f);
        for (int t = 0; t < T; ++t) oh[(size_t) t * 4] = 1.0f;
        cudaMemcpyAsync(S->onehot, oh.data(), oh.size() * sizeof(float), cudaMemcpyHostToDevice, s);
    }

    prestage(next_moe(l0_));   // (the dense layers before the first MoE one run meanwhile)
    for (auto& t : S->tr) t.on = false;
    for (int il = l0_; il < l1_; ++il) {
        progress_at("the prompt: layer", il);   // a layer is the serve watchdog's heartbeat (issue #40)
        if (prefill_cancelled(err)) return false;
        if (S->executor_copy_failed) { err = "glm prefill: executor prestage copy failed"; return false; }
        progress_beat();
        if (kv_cut >= 0 && il > kv_cut) break;
        const auto& Ly = F->L[(size_t) il];
        const bool skip_output = (tail_skip && il == g.n_layers - 1) || il == kv_cut;
        const int mixer_prefix = mantic::prefill::join_cut_mixer_prefix(join_cut_rows, il, join_layer);
        S->profile_layer = il;
        if ((join_cut_rows || trim_tail) && S->stats) {
            const int prefix = il == join_layer ? join_cut_rows : 0;
            const int kept = planned_ffn_rows(il);
            std::fprintf(S->stats,
                "{\"kind\":\"%s\",\"request\":%llu,\"device\":%d,\"layer\":%d,"
                "\"position\":%lld,\"cache_rows\":%d,\"query_position\":%lld,\"query_rows\":%d,"
                "\"ffn_position\":%lld,\"ffn_rows\":%d,\"trim_tail\":%s,"
                "\"mixer_prefix_rows\":%d,\"mixer_batch_rows\":%d,\"planned\":true}\n",
                join_cut_rows ? "join_cut_layer" : "tail_trim_layer", (unsigned long long) S->request, dev_, il,
                (long long) p0, T, (long long) (p0 + prefix), skip_output ? 0 : T - prefix,
                (long long) (p0 + T - kept), skip_output ? 0 : kept, trim_tail ? "true" : "false",
                mixer_prefix, S->sub);
        }
        const double disk_wait_start = S->stats ? S->ms_disk : 0.0;
        S->dq_experts = S->dq_rows = S->mmq_experts = S->mmq_rows = 0;
        S->native_experts = S->native_rows = 0;
        S->split_gu_experts = S->split_gu_rows = S->split_down_experts = S->split_down_rows = 0;
        S->host_rows = S->hip_rows = S->hip_fallbacks = 0;
        S->mark("layer_start", s);
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].start, s);
        {
            // deepseek41: an Engram layer writes the previous FFN alone, adds its rows, then reads without a write;
            // the read collapses with the previous sublayer's pre (layer 0: the one-hot)
            const float* blk = il == l0_ ? nullptr : S->ffn;
            if (Ly.eng >= 0) {
                if (blk != nullptr) gb::hc_update(blk, S->R, S->post, S->comb, nullptr, T, E, s);
                std::unique_ptr<engram_detail::CudaProfile> profile;
                if (S->stats) profile = std::make_unique<engram_detail::CudaProfile>();
                const bool eng_ok = dsv41_engram_prompt(il, T, S->R, err, profile.get(), active_join_prefix());
                if (profile) {
                    const bool timed = profile->collect();
                    profile->write(S->stats, S->request, S->profile_device, il, Ly.eng, p0, T, eng_ok);
                    if (!timed && eng_ok) { err = "deepseek41: Engram profiling CUDA timing failed"; return false; }
                }
                if (!eng_ok) return false;
                abl_res(S->R, T * 4, E, s);   // (Engram's rows are a residual write too)
                blk = nullptr;
                S->mark("engram", s);
            }
            hc_read(blk, Ly.hc_attn_fn, Ly.hc_attn_scale, Ly.hc_attn_base, Ly.attn_norm,
                    il == l0_ ? S->onehot : S->pre2, S->pre);
            if (dsp_ != nullptr && il > l0_) dspark_capture_rows(il - 1, S->R, T, s);   // DSpark's features
        }

        S->mark("hc", s);
        profile_dense_segments("hc_attn", T);
        dump_row("attn_norm-" + std::to_string(il), S->x, E);

        // ---- the mixer, in sub-batches of S->sub tokens (the recurrences carry their state across)
        for (int t0 = 0, tn = 0; t0 < T; t0 += tn) {
            if (prefill_cancelled(err)) return false;
            // Preserve the old prefix/tail mixer sub-batches in lower layers
            // too. The merged HC/router/FFN shapes remain an independent change.
            tn = mantic::prefill::join_cut_mixer_rows(T, t0, S->sub, mixer_prefix);
            const float* xs = S->x + (size_t) t0 * E;
            const uint16_t* x16 = S->x16 + (size_t) t0 * E;
            float* mixer = S->mixer + (size_t) t0 * E;
            if (g.v41 && S->has_dsa) {
                if (!prefill_v41_mixer(il, p0 + t0, tn, t0, x16, xs, mixer,
                        skip_output || (il == join_layer && t0 < join_cut_rows), (void*) S->uni, err))
                    return false;
            } else {
                // a token at a time through the token path's attention (its caches and rings advance in order); the
                // row's own top-k selection and candidate mask, kept across the layers (a reader layer reads what the
                // last index source chose for that row, not for the sub-batch's last row)
                const size_t vr = prefill_v41_row();
                for (int t = 0; t < tn; ++t) {
                    // the watchdog's heartbeat every 256 rows too: under memory pressure (a big copy to a network
                    // share) a layer of this loop took 210 s against 5, its launches held up, and the per-layer beat
                    // alone read that as stuck
                    if ((t & 255) == 255) progress_beat();
                    cudaMemcpyAsync(F->x, xs + (size_t) t * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
                    gf::quantize_q8_1(F->x, F->xq, E, s);
                    pf_sel_ = (int*) (S->v41_rows + (size_t) (t0 + t) * vr);
                    pf_keep_ = (unsigned char*) (pf_sel_ + g.idx_top_k);
                    pf_keep_packed_ = prefill_v41_mask_packed();
                    const bool ok = fast_dsv41_attn(il, p0 + t0 + t, err);
                    pf_sel_ = nullptr;
                    pf_keep_ = nullptr;
                    pf_keep_packed_ = false;
                    if (!ok) return false;
                    cudaMemcpyAsync(mixer + (size_t) t * E, F->mixer, (size_t) E * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s);
                }
            }
        }

        S->mark(Ly.recr ? "kda" : "dsa", s);
        if (join_cut_rows && il == join_layer) {
            // Prefix rows have published the source KV/index cache. Their mixer
            // outputs were intentionally omitted; no FFN may consume those rows.
            // Rebase every persistent row view, leaving scratch, staging and the
            // borrowed arena unchanged. The scope restores ownership on all exits.
            if (!rebase_rows(join_cut_rows)) { err = "deepseek41: joined prompt row rebase failed"; return false; }
            joined_trimmed = true;
            if (S->stats) std::fprintf(S->stats,
                "{\"kind\":\"join_cut_applied\",\"request\":%llu,\"device\":%d,\"layer\":%d,"
                "\"position\":%lld,\"rows\":%d,\"discarded_prefix_rows\":%d,\"borrow_bytes\":%zu}\n",
                (unsigned long long) S->request, dev_, il, (long long) p0, T, join_cut_rows, S->borrow_bytes);
        }
        if (trim_tail && il >= 20) {
            const int keep = mantic::prefill::tail_keep_rows(T, il, g.n_layers, g.n_swa);
            const int discard = T - keep;
            if (discard > 0) {
                // The next layer's first window may read history omitted by this
                // crop. Those query outputs are discarded at its own FFN seam.
                // All retained inputs, final window KV and DSpark's last128
                // features remain valid; absolute physical end never changes.
                if (!rebase_rows(discard)) { err = "deepseek41: progressive-tail rebase failed"; return false; }
                if (S->stats) std::fprintf(S->stats,
                    "{\"kind\":\"tail_trim_applied\",\"request\":%llu,\"device\":%d,\"layer\":%d,"
                    "\"position\":%lld,\"rows\":%d,\"discarded_rows\":%d,\"physical_end\":%lld,\"borrow_bytes\":%zu}\n",
                    (unsigned long long) S->request, dev_, il, (long long) p0, T, discard,
                    (long long) (p0 + T), S->borrow_bytes);
            }
        }
        if (skip_output) continue;   // every KDA/DSA cache update above still ran; these output rows feed nothing
        abl_out(il, 0, S->mixer, T, E, s);
        dump_row("mixer-" + std::to_string(il), S->mixer, E);
        { hc_read(S->mixer, Ly.hc_ffn_fn, Ly.hc_ffn_scale, Ly.hc_ffn_base, Ly.ffn_norm, S->pre, S->pre2); }
        S->mark("hc", s);
        profile_dense_segments("hc_ffn", T);
        dump_row("ffn_norm-" + std::to_string(il), S->x, E);
        // the CPU lane's x (this layer's FFN input) goes down now, under the shared expert and the routing - not
        // after the plan, where the host's experts waited for it (~40 ms of a 16K chunk's 260 MB)
        // (not when the iGPU takes them: after the plan only their rows go down, gathered - a 32K chunk's whole x is
        // 537 MB, ~80 ms over PCIe Gen4 x4, against ~70 MB for a layer's ~4K host rows)
        bool x_down = false;
        if (Ly.moe && cpu_lane(il) && !(igpu_lane(il) && unique_x)) {
            if (!cpu_bufs(0)) {
                err = "glm prefill: the CPU experts' host buffers did not allocate";
                return false;
            }
            cudaEventRecord(S->ev_x, s);
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            x_down = true;
        }

        if (!Ly.moe) {
            for (int t0 = 0; t0 < T; t0 += S->sub) {
                const int tn = std::min(S->sub, T - t0);
                Carve c{S->uni};
                DenseBufs B = carve_dense(c, (size_t) tn, g);
                const uint16_t* x16 = S->x16 + (size_t) t0 * E;
                hgemm_q(Ly.ffn_gate, g.n_ff_dense, E, x16, E, B.dg, g.n_ff_dense, tn, 0.0f);
                hgemm_q(Ly.ffn_up, g.n_ff_dense, E, x16, E, B.du, g.n_ff_dense, tn, 0.0f);
                gb::swiglu_f16(B.dg, B.du, B.dh16, (int64_t) tn * g.n_ff_dense, g.swiglu_shexp, s);
                hgemm_q(Ly.ffn_down, E, g.n_ff_dense, B.dh16, g.n_ff_dense, S->ffn + (size_t) t0 * E, E, tn, 0.0f);
            }
            S->mark("dense_ffn", s);
            abl_out(il, 1, S->ffn, T, E, s);
            dump_row("ffn_out-" + std::to_string(il), S->ffn, E);
            continue;
        }

        // ---- MoE: the shared expert (sub-batches, straight into ffn), the routes, the expert groups
        Carve c{S->uni};
        MoeBufs M = carve_moe(c, (size_t) T, (size_t) S->sh_sub(), g);
        const int FF = g.n_ff_exp * g.n_shared, NE = g.n_expert, nff = g.n_ff_exp;
        // the shared expert: before the route (as before), or after the route's sync so its GEMMs run while the
        // host plans the expert sets (the stream was idle through the plan).  MANTIC_PREFILL_SH_LATE=0: before
        static const bool sh_late = [] { const char* v = getenv("MANTIC_PREFILL_SH_LATE"); return v == nullptr || std::atoi(v) != 0; }();
        const auto shared_expert = [&] {
            for (int t0 = 0, tn = 0, shs = S->sh_sub(); t0 < T; t0 += tn) {
                tn = mantic::prefill::join_cut_mixer_rows(T, t0, shs, active_join_prefix());
                const uint16_t* x16 = S->x16 + (size_t) t0 * E;
                hgemm_q(Ly.sh_gate, FF, E, x16, E, M.sh_g, FF, tn, 0.0f);
                hgemm_q(Ly.sh_up, FF, E, x16, E, M.sh_u, FF, tn, 0.0f);
                gb::swiglu_f16(M.sh_g, M.sh_u, M.sh16, (int64_t) tn * FF, g.swiglu_shexp, s);
                hgemm_q(Ly.sh_down, E, FF, M.sh16, FF, S->ffn + (size_t) t0 * E, E, tn, 0.0f);
            }
            abl_apply(il, 1, S->ffn, T, E, s);   // (S->ffn holds the shared expert alone here: the routed add later)
            S->mark("shexp", s);
            profile_dense_segments("shared", S->sh_sub());
        };
        if (!sh_late) shared_expert();
        if (Ly.router_type == gf::kTypeF32) {   // (deepseek41, qwen35moe: an F32 router)
            for (int t0 = 0, tn = 0; t0 < T; t0 += tn) {
                tn = mantic::prefill::join_cut_mixer_rows(T, t0, T, active_join_prefix());
                blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, NE, tn, E, &one,
                                    (const float*) Ly.router, E, S->x + (size_t) t0 * E, E,
                                    &zero, M.logits + (size_t) t0 * NE, NE),
                        "router sgemm");
            }
        } else {
            sgemm_bf16(Ly.router, NE, E, S->x, E, M.logits, NE, T, 1.0f, active_join_prefix());
        }
        S->mark("router", s);
        profile_dense_segments("router", T);
        // (a chunk with image rows: those rows select with the image bias - prefill() checked every MoE layer has one)
        gb::route(M.logits, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, T, M.ids, M.rw, s, g.gating, Ly.tid2eid,
                  S->toks_d, S->img_on ? Ly.router_bias_vl : nullptr, S->img_on ? S->img_d : nullptr);
        gb::expert_count(M.ids, T * K, NE, M.counts, M.rank, s);
        gb::copy_i32(M.counts, S->h_counts, NE, s);   // (not a copy: the engine may be busy with x, x_down)
        const int expert_join_cut = !mmq_layer(Ly.gu_type, Ly.d_type) ? active_join_prefix() : 0;
        std::vector<int> expert_prefix_counts;
        std::vector<mantic::prefill::JoinExpertSpan> expert_join_spans;
        if (expert_join_cut > 0) {
            // M.base is unused until the completed host plan is uploaded. The
            // deterministic count scan writes the same ranks for prefix routes;
            // untouched tail ranks already include those prefix occurrences.
            gb::expert_count(M.ids, expert_join_cut * K, NE, M.base, M.rank, s);
            // h_base is pinned, not cudaHostAllocMapped like h_counts.
            if (!fast::cuda_ok(cudaMemcpyAsync(S->h_base, M.base, (size_t) NE * sizeof(int),
                                                  cudaMemcpyDeviceToHost, s), "glm joined prefix counts", err)) return false;
        }
        std::array<int, 128 * gf::kMaxK> tail_ids;
        const int tail_rows = std::min(T, 128);
        if (F->phase_aware && !fast::cuda_ok(cudaMemcpyAsync(tail_ids.data(),
                M.ids + (T - tail_rows) * K, size_t(tail_rows) * K * sizeof(int),
                cudaMemcpyDeviceToHost, s), "phase-aware tail routes", err)) return false;
        S->mark("route", s);
        if (!fast::cuda_ok(cudaStreamSynchronize(s), "glm prompt route/count sync", err)) return false;
        if (F->phase_aware) F->phase_policy.append(il, tail_ids.data(), tail_rows, K);
        if (expert_join_cut > 0) {
            expert_prefix_counts.assign(S->h_base, S->h_base + NE);
            int prefix_routes = 0;
            for (int e = 0; e < NE; ++e) {
                if (expert_prefix_counts[e] < 0 || expert_prefix_counts[e] > S->h_counts[e]) {
                    err = "glm prefill: invalid joined expert prefix count";
                    return false;
                }
                prefix_routes += expert_prefix_counts[e];
            }
            if (prefix_routes != expert_join_cut * K) {
                err = "glm prefill: incomplete joined expert prefix counts";
                return false;
            }
        }
        S->observe_executor();
        if (sh_late) shared_expert();   // (into ffn, ahead of the expert sets' combines on the same stream)
        int counted = 0;
        for (int e = 0; e < NE; ++e) counted += S->h_counts[e];
        if (counted != T * K) {
            err = "glm router: prompt layer " + std::to_string(il) + " invalid expert ID or non-finite score (" +
                  std::to_string(counted) + " of " + std::to_string(T * K) + " routes)";
            return false;
        }
        const auto tp = std::chrono::steady_clock::now();
        const bool executor_on = executor_available() && igpu_lane(il);
        const bool executor_v2 = S->executor == mantic::prefill::ExecutorMode::balanced_v2;
        const bool balanced = executor_on && (S->executor == mantic::prefill::ExecutorMode::balanced || executor_v2) && igpu_lane(il);
        mantic::prefill::ExecutorPolicy::Decision executor_decision;
        // (the split's balance measures both lanes from here: the compute stream is idle, the event is the plan's start)
        if (S->ev_c0 == nullptr) {
            cudaEventCreate(&S->ev_c0);
            cudaEventCreate(&S->ev_c1);
        }
        cudaEventRecord(S->ev_c0, s);
        if (S->trace) {
            auto& t = S->tr[(size_t) il];
            cudaEventRecord(t.plan, s);
            t.on = true;
            t.pre_left = 0;
            if (S->pre_layer == il) {
                const int np = (int) S->pre_e.size();
                t.pre_left = np;
                for (size_t k = 0; k * PrefillState::kPreEv < (size_t) np; ++k) {
                    if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                    t.pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                }
            } else {
                t.pre_n = 0;
            }
        }

        // ---- the plan (host): resident experts in slot order, then the staged ones in groups
        auto& P = F->lp[(size_t) il];
        auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        struct Staged {
            int e;
            const uint8_t* ram;   // the RAM tier slot (or, dev, its VRAM slot), or null: disk
            bool dev;
        };
        std::vector<Staged> staged;
        int nb = 0;   // h_bounds fill
        int rows_res = 0, max_res = 0;
        const int b_res = nb;
        // resident experts with at most light_rows rows go to the light kernels (gf::rows_experts): their rows come
        // after the MMQ product's, which sees them as empty
        static const int light_env = [] {
            const char* v = getenv("MANTIC_PREFILL_LIGHT");
            return v ? std::atoi(v) : kLightRows;
        }();
        const auto lt_ok = [](int t) { return t == 16 || t == 18 || t == 19; };
        static const int light_layer = getenv("MANTIC_PREFILL_LIGHT_LAYER") ? std::atoi(getenv("MANTIC_PREFILL_LIGHT_LAYER")) : -1;
        const int light_rows = !reproducible && lt_ok(Ly.gu_type) && lt_ok(Ly.d_type) && (light_layer < 0 || il == light_layer) ? light_env : 0;
        int n_light = 0, rows_mmq = 0;
        int b_pre = -1, rows_pre = 0, max_pre = 0;   // the prestaged set: its bounds, rows and largest expert
        const int pre_n = S->pre_layer == il ? (int) S->pre_e.size() : 0;
        int* h_light = S->h_bounds + kLightOff;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            S->h_bounds[nb++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int cnt = 0;
                if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) {
                    const int e = P.key[(size_t) sl];
                    cnt = S->h_counts[e];
                    if (cnt > 0 && cnt <= light_rows && n_light < kLightMax) {
                        S->h_counts[e] = -cnt;   // claimed (rows assigned below)
                        h_light[3 * n_light] = sl;
                        h_light[3 * n_light + 1] = e;   // (the expert until its rows are known)
                        h_light[3 * n_light + 2] = cnt;
                        ++n_light;
                        cnt = 0;
                    } else if (cnt > 0) {
                        S->h_base[e] = rows_res;
                        S->h_counts[e] = -cnt;   // claimed
                    }
                }
                rows_res += std::max(0, cnt);
                max_res = std::max(max_res, cnt);
                S->h_bounds[nb++] = rows_res;
            }
            rows_mmq = rows_res;
            for (int i = 0; i < n_light; ++i) {
                const int e = h_light[3 * i + 1];
                S->h_base[e] = rows_res;
                h_light[3 * i + 1] = rows_res;
                rows_res += h_light[3 * i + 2];
            }
            // the prestaged experts this routing hit: their rows after the resident ones, computed from pbuf
            if (S->pre_layer == il) {
                b_pre = nb;
                S->h_bounds[nb++] = 0;
                for (int e : S->pre_e) {
                    const int cnt = std::max(0, S->h_counts[e]);
                    if (cnt > 0) {
                        S->h_base[e] = rows_res + rows_pre;
                        S->h_counts[e] = -cnt;   // claimed
                        rows_pre += cnt;
                        max_pre = std::max(max_pre, cnt);
                        ++S->pre_hit;
                    }
                    S->h_bounds[nb++] = rows_pre;
                }
            }
            for (int e = 0; e < NE; ++e) {
                if (S->h_counts[e] <= 0) continue;
                const int key = il * NE + e;
                const int rs = F->ram_of[(size_t) key];
                const int vs = F->slot_of[(size_t) key];
                const uint8_t* src = nullptr;
                // still in VRAM: a tail slot past what this prompt borrows (a short prompt borrows a little of
                // the tail) - a device copy, not the disk read it used to be
                const bool dev = vs >= P.n_main && vs < P.n && P.st[(size_t) vs] == FastState::kResident &&
                                 P.key[(size_t) vs] == e;
                if (dev) src = P.slot_ptr(vs);
                else if (rs >= 0 && RC.st[(size_t) rs] == FastState::kRHold) src = RC.base + (size_t) rs * RC.stride;
                staged.push_back(Staged{e, src, dev});
            }
            // the prompt's routing feeds the LFU counts the decode's tiers evict by
            uint64_t ev = 0;
            for (int e = 0; e < NE; ++e) {
                const int cnt = std::abs(S->h_counts[e]);
                if (cnt == 0) continue;
                uint32_t& cc = F->cnt[(size_t) il * NE + e];
                if (!F->phase_aware) cc = (uint32_t) std::min<uint64_t>((uint64_t) cc + (uint64_t) cnt, 1u << 24);
                ev += (uint64_t) cnt;
                uint32_t& uu = F->usage[(size_t) il * NE + e];
                uu = (uint32_t) std::min<uint64_t>((uint64_t) uu + (uint64_t) cnt, 1u << 30);
                if (uu >= (1u << 30))
                    for (auto& u : F->usage) u >>= 1;
            }
            if (!F->phase_aware) F->cnt_events += ev;
            while (F->cnt_events >= 32768) {
                F->cnt_events -= 32768;
                for (auto& cc : F->cnt) cc >>= 1;
            }
            auto& lc = S->last_cnt[(size_t) il];
            lc.resize((size_t) NE);
            for (int e = 0; e < NE; ++e) lc[(size_t) e] = std::abs(S->h_counts[e]);
        }
        // RAM-tier experts first (DMA), disk ones last (their reads overlap the earlier groups)
        std::stable_partition(staged.begin(), staged.end(), [](const Staged& x) { return x.ram != nullptr; });
        // THE CPU'S SHARE (a host whose CPU lane computes an expert faster than PCIe moves it - one GPU beside two
        // sockets: 0.15 vs 2.1 ms): the least routed RAM-tier experts are computed on the host, from the RAM tier, while
        // the copy stream stages the rest - taken in ascending row count while the host's estimated time (an expert's
        // weights + MANTIC_PREFILL_CPU_ROW_MS a row, times the learned balance kappa) stays under the PCIe time of
        // what is left.  Their rows go last in the sorted order; their outputs are uploaded into OUTP before the
        // combine.  MANTIC_PREFILL_CPU=0: off.
        std::vector<Staged> cpu_set;
        static const bool wall_cost = [] {
            const char* v = getenv("MANTIC_PREFILL_HOST_COST");
            return v && std::atoi(v) == 1;
        }();
        double host_budget_ms = 0;
        {
            static const char* row_env = getenv("MANTIC_PREFILL_CPU_ROW_MS");
            // the planning cost of a row: the env's, else learned from the layers before (their host time less an
            // expert's weights each, over their rows; one 3090 beside 2x Xeon 6152: ~0.056 ms)
            const bool ig = igpu_lane(il);
            const auto hip_rate = S->hip_row_ms.find({Ly.gu_type, Ly.d_type});
            const double hip_row = hip_rate != S->hip_row_ms.end() ? hip_rate->second : S->row_ms_ig;
            const double row_ms = row_env != nullptr ? std::atof(row_env) : ig ? hip_row : S->row_ms;
            const double fix_ms = ig ? S->fix_ms_ig : 2.0 * F->cpu_c_ms;
            if (S->stats) std::fprintf(S->stats,
                "{\"kind\":\"plan_cost\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                "\"gu_type\":%d,\"down_type\":%d,\"host_enabled\":%s,\"hip_eligible\":%s,"
                "\"host_row_ms\":%.6f,\"host_expert_ms\":%.6f,\"balance\":%.6f,\"copy_expert_ms\":%.6f}\n",
                (unsigned long long) S->request, dev_, il, (long long) p0, Ly.gu_type, Ly.d_type,
                cpu_lane(il) ? "true" : "false", ig ? "true" : "false", row_ms, fix_ms, S->kappa,
                S->copy_ms > 0.0 ? S->copy_ms : F->cpu_ps_ms > 0.0 ? F->cpu_ps_ms : F->cpu_p_ms);
            if (cpu_lane(il)) {
                std::vector<size_t> ram_i;
                int n_pcie = 0;
                for (size_t i = 0; i < staged.size(); ++i) {
                    if (staged[i].dev) continue;
                    ++n_pcie;
                    if (staged[i].ram != nullptr) ram_i.push_back(i);
                }
                std::sort(ram_i.begin(), ram_i.end(), [&](size_t a, size_t b) {
                    return S->h_counts[staged[a].e] < S->h_counts[staged[b].e];
                });
                // (the streaming rate: the prestage copies', else the calibration's)
                const double p_ms = S->copy_ms > 0.0 ? S->copy_ms : F->cpu_ps_ms > 0.0 ? F->cpu_ps_ms : F->cpu_p_ms;
                // the prestage copies the copy stream still owes (a mixer shorter than the buffer's copies): the
                // staged groups queue behind them
                int pre_left = 0;
                if (S->pre_layer == il) {
                    const int np = (int) S->pre_e.size();
                    pre_left = np;
                    for (size_t k = 0; k * PrefillState::kPreEv < (size_t) np; ++k) {
                        if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                        pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                    }
                }
                const double transfer_rate = executor_v2 ? S->executor_transfer.rate(double(Ly.blob) / std::max(.001, p_ms))
                                                        : double(Ly.blob) / std::max(.001, p_ms);
                const double pending_bytes = double(n_pcie + pre_left) * double(Ly.blob);
                double t_cpu = 0.0, t_pcie = executor_v2 ? pending_bytes / transfer_rate : (double) (n_pcie + pre_left) * p_ms;
                std::vector<char> take(staged.size(), 0);
                const int usual_cap = moe_window_rows((size_t) T, g);
                const int cpu_cap = wall_cost ? S->host_cost.row_limit(usual_cap, Ly.gu_type, Ly.d_type) : usual_cap;
                int cpu_rows_taken = 0;
                if (balanced) {
                    std::vector<mantic::prefill::ExecutorPolicy::Job> jobs;
                    double compute_ms = 0;
                    for (int e = 0; e < NE; ++e)
                        compute_ms += S->executor_policy.cuda_cost(Ly.gu_type, Ly.d_type, std::abs(S->h_counts[e]));
                    for (size_t i : ram_i) jobs.push_back({staged[i].e, S->h_counts[staged[i].e], Ly.blob,
                        S->executor_policy.cuda_cost(Ly.gu_type, Ly.d_type, S->h_counts[staged[i].e])});
                    executor_decision = S->executor_policy.choose(Ly.gu_type, Ly.d_type, std::move(jobs),
                        executor_v2 ? std::min(usual_cap, S->executor_reserved_rows) : usual_cap,
                        T, E, transfer_rate, t_pcie, compute_ms,
                        row_ms, fix_ms);
                    for (size_t i : ram_i)
                        take[i] = std::find(executor_decision.experts.begin(), executor_decision.experts.end(),
                                            staged[i].e) != executor_decision.experts.end();
                    cpu_rows_taken = executor_decision.rows;
                    host_budget_ms = executor_decision.budget_ms;
                    if (executor_v2 && S->stats) std::fprintf(S->stats,
                        "{\"kind\":\"executor_plan_v2\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                        "\"gu_type\":%d,\"down_type\":%d,\"reserved_rows\":%d,\"row_limit\":%d,\"selected_rows\":%d,"
                        "\"pending_weight_bytes\":%.0f,\"copy_bytes_per_ms\":%.6f,\"saved_weight_bytes\":%zu,"
                        "\"candidates\":%d,\"cuda_ms\":%.3f,\"pending_copy_ms\":%.3f,\"input_delay_ms\":%.3f,\"fitted\":%d,"
                        "\"chosen\":[%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f],\"all\":[%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f]}\n",
                        (unsigned long long) S->request, dev_, il, (long long) p0, Ly.gu_type, Ly.d_type,
                        S->executor_reserved_rows, executor_decision.row_limit, executor_decision.rows,
                        pending_bytes, transfer_rate, executor_decision.saved_weight_bytes,
                        executor_decision.candidates, executor_decision.cuda_ms, executor_decision.pending_copy_ms,
                        executor_decision.input_delay_ms, executor_decision.fitted,
                        // (experts, rows, then ms: the CUDA compute left, the copies left, the host job, its upload, the finish)
                        executor_decision.chosen.experts, executor_decision.chosen.rows, executor_decision.chosen.compute,
                        executor_decision.chosen.copies, executor_decision.chosen.host, executor_decision.chosen.upload,
                        executor_decision.chosen.finish, executor_decision.all.experts, executor_decision.all.rows,
                        executor_decision.all.compute, executor_decision.all.copies, executor_decision.all.host,
                        executor_decision.all.upload, executor_decision.all.finish);
                } else {
                    for (size_t i : ram_i) {
                        // (an expert's fixed cost is about twice the lane's one-token expert: its weights, and the
                        // multi-row kernel's unpacking of every row)
                        const double c = S->kappa * (fix_ms + row_ms * S->h_counts[staged[i].e]);
                        if (t_cpu + c > t_pcie - p_ms) break;
                        if (cpu_rows_taken + S->h_counts[staged[i].e] > cpu_cap) break;
                        cpu_rows_taken += S->h_counts[staged[i].e];
                        take[i] = 1;
                        t_cpu += c;
                        t_pcie -= p_ms;
                    }
                    host_budget_ms = t_pcie;
                    if (wall_cost && !S->host_cost.allow(Ly.gu_type, Ly.d_type, cpu_rows_taken, t_cpu, t_pcie))
                        std::fill(take.begin(), take.end(), 0);
                }
                std::vector<Staged> rest;
                for (size_t i = 0; i < staged.size(); ++i) (take[i] ? cpu_set : rest).push_back(staged[i]);
                staged.swap(rest);
            }
        }
        int rows = rows_res + rows_pre;
        struct Group {
            int first, n, r0, nrows, max_rows, b_off;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < staged.size(); i += PrefillState::GE) {
            Group gr{(int) i, (int) std::min<size_t>(PrefillState::GE, staged.size() - i), rows, 0, 0, nb};
            S->h_bounds[nb++] = 0;
            for (int j = 0; j < gr.n; ++j) {
                const int e = staged[(size_t) gr.first + j].e;
                const int cnt = S->h_counts[e];
                S->h_base[e] = rows;
                rows += cnt;
                gr.nrows += cnt;
                gr.max_rows = std::max(gr.max_rows, cnt);
                S->h_bounds[nb++] = gr.nrows;
            }
            groups.push_back(gr);
        }
        const int cpu_r0 = rows;
        {
            // MANTIC_IGPU_ROWS_LIGHT=<n> (the lane's switch, read here too): the host's experts least routed first,
            // so the ones with at most n rows are the job's leading experts - the lane gives those to its row
            // kernels (51 us an expert + 12 a row on a Radeon 8060S against the fused pass's 155 us an expert)
            static const bool light_first = [] {
                const char* v = getenv("MANTIC_IGPU_ROWS_LIGHT");
                return v != nullptr && std::atoi(v) > 0;
            }();
            if (light_first)
                std::stable_sort(cpu_set.begin(), cpu_set.end(), [&](const Staged& a, const Staged& b) {
                    return S->h_counts[a.e] < S->h_counts[b.e];
                });
        }
        for (const auto& cx : cpu_set) {
            S->h_base[cx.e] = rows;
            rows += S->h_counts[cx.e];
        }
        const int cpu_nrows = rows - cpu_r0;
        double route_map_wait_ms = 0.0, async_input_wait_ms = 0.0, late_input_wait_ms = 0.0;
        const auto wait_for_host_input = [&](cudaEvent_t event, const char* where, double& elapsed_ms) {
            if (!S->stats) return fast::cuda_ok(cudaEventSynchronize(event), where, err);
            const auto begin = std::chrono::steady_clock::now();
            const bool ok = fast::cuda_ok(cudaEventSynchronize(event), where, err);
            elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            return ok;
        };
        if (rows != T * K) {
            err = "glm prefill: layer " + std::to_string(il) + " planned " + std::to_string(rows) + " of " +
                  std::to_string(T * K) + " routed rows";
            return false;
        }
        if (expert_join_cut > 0 &&
            !mantic::prefill::join_expert_spans(S->h_counts, expert_prefix_counts.data(), S->h_base, NE,
                                               rows, expert_join_spans)) {
            err = "glm prefill: invalid joined expert sorted spans";
            return false;
        }
        if (S->stats) {
            // Snapshot the completed plan before prestage() overwrites its expert list.
            // A RAM-host row is assigned to the host lane here; host_lane later records
            // whether HIP or the CPU actually completed it. Transfer bytes are planned
            // expert-weight copies, not physical disk-read or PCIe traffic measurements.
            mantic::prefill::RouteProfile location[6];
            const char* names[] = {"vram_main", "ram_prestaged", "vram_tail", "ram_staged", "disk_staged", "ram_host"};
            for (int i = 0; i < P.n_main; ++i)
                location[0].add(S->h_bounds[b_res + i + 1] - S->h_bounds[b_res + i]);
            for (int i = 0; i < n_light; ++i) location[0].add(h_light[3 * i + 2]);
            if (b_pre >= 0) for (int i = 0; i < pre_n; ++i)
                location[1].add(S->h_bounds[b_pre + i + 1] - S->h_bounds[b_pre + i]);
            for (const auto& st : staged)
                location[st.dev ? 2 : st.ram ? 3 : 4].add(S->h_counts[st.e]);
            for (const auto& st : cpu_set) location[5].add(S->h_counts[st.e]);
            std::fprintf(S->stats,
                "{\"kind\":\"placement\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                "\"gu_type\":%d,\"down_type\":%d,\"route_rows\":%d,\"resident_light_experts\":%d,"
                "\"resident_light_rows\":%d,\"prestage_issued_experts\":%d,\"locations\":[",
                (unsigned long long) S->request, dev_, il, (long long) p0, Ly.gu_type, Ly.d_type,
                rows, n_light, rows_res - rows_mmq, pre_n);
            for (int i = 0; i < 6; ++i) {
                const auto& q = location[i];
                std::fprintf(S->stats, "%s{\"location\":\"%s\",\"experts\":%llu,\"rows\":%llu,"
                    "\"planned_weight_copy_bytes\":%llu,\"row_bins\":[", i ? "," : "", names[i],
                    (unsigned long long) q.experts, (unsigned long long) q.rows,
                    (unsigned long long) ((i >= 1 && i <= 4) ? q.experts * Ly.blob : 0));
                for (size_t j = 0; j < q.row_bins.size(); ++j)
                    std::fprintf(S->stats, "%s%llu", j ? "," : "", (unsigned long long) q.row_bins[j]);
                std::fprintf(S->stats, "]}");
            }
            std::fprintf(S->stats, "]}\n");
        }
        if (nb > kLightOff) {
            err = "glm prefill: the expert bounds overflowed";
            return false;
        }
        cudaMemcpyAsync(M.base, S->h_base, (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(M.bounds, S->h_bounds, (size_t) nb * sizeof(int), cudaMemcpyHostToDevice, s);
        if (n_light > 0)
            cudaMemcpyAsync(M.bounds + kLightOff, h_light, (size_t) 3 * n_light * sizeof(int), cudaMemcpyHostToDevice, s);
        gb::expert_scatter(M.ids, M.rank, M.base, T * K, K, M.row_tok, M.pos, s);
        if (cpu_nrows > 0) {
            if (!cpu_bufs(cpu_nrows)) {
                err = "glm prefill: the CPU experts' host buffers did not allocate";
                return false;
            }
            cudaEventRecord(S->ev_x, s);   // the scatter (and x) are done up to here
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            S->x_tokens = T;
            cudaMemcpyAsync(S->rt_h, M.row_tok + cpu_r0, (size_t) cpu_nrows * sizeof(int), cudaMemcpyDeviceToHost, S->xs);
            if (!x_down && unique_x && igpu_lane(il) && S->id_h != nullptr) {
                // Only the small route map crosses first. Each distinct activation
                // crosses PCIe once, and remains intact if the HIP call falls back.
                cudaEventRecord(S->ev_xd, S->xs);
                if (!wait_for_host_input(S->ev_xd, "glm prompt route map", route_map_wait_ms)) return false;
                S->x_tokens = mantic::prefill::compact_rows(S->rt_h, cpu_nrows, T, S->id_h, S->token_to_compact);
                if (S->x_tokens <= 0) { err = "glm prefill: invalid host route token"; return false; }
                // The host segment is not used by any CUDA expert; combine uses pos/rw.
                cudaMemcpyAsync(M.row_tok + cpu_r0, S->id_h, (size_t) S->x_tokens * sizeof(int), cudaMemcpyHostToDevice, s);
                gather_rows<<<(unsigned) S->x_tokens, 256, 0, s>>>(S->x, M.row_tok + cpu_r0, S->x_tokens, E, M.OUTPc);
                cudaEventRecord(S->ev_x, s);
                cudaStreamWaitEvent(S->xs, S->ev_x, 0);
                if (executor_v2) cudaEventRecord(S->executor_input_begin, S->xs);
                cudaMemcpyAsync(S->x_h, M.OUTPc, (size_t) S->x_tokens * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
                if (executor_v2) cudaEventRecord(S->executor_input_end, S->xs);
            } else if (!x_down) {
                cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            }
            cudaEventRecord(S->ev_xd, S->xs);   // all input buffers are immutable after this event
        }
        S->mark("plan", s);
        S->ms_plan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();

        // ---- the OUTPUT WINDOW: OUTP row 0 is sorted row wb; rows [w_lo, w_hi) are computed and not yet added into ffn.
        //      A set's rows go in contiguous with what it holds, else the window is added into ffn first (moe_combine_add)
        //      and starts at the set; a set larger than the window runs in parts at expert boundaries
        const int W = moe_window_rows((size_t) T, g);
        // Detailed expert events are diagnostic and confined to one selected
        // layer by default. -1 explicitly selects all layers; absent/malformed
        // values do no work. Existing end-of-chunk collection owns completion.
        static const int expert_detail_layer = [] {
            const char* value = getenv("MANTIC_DS41_EXPERT_DETAIL_LAYER");
            if (!value) return -2;
            char* end = nullptr;
            const long layer = std::strtol(value, &end, 10);
            return end == value || *end || layer < -1 || layer > 4096 ? -2 : int(layer);
        }();
        const bool expert_detail = S->stats && (expert_detail_layer == -1 || expert_detail_layer == il);
        const char* expert_parent = "moe_light";
        const auto expert_span = [&](const char* name, int rows) {
            return S->detail_spans.begin(expert_detail, name, expert_parent, il, p0, rows, s);
        };
        const auto expert_end = [&](size_t id) { S->detail_spans.end(id, s); };
        // The attention output has already been consumed by hc_read. Reuse its storage for the low sum part.
        float* combine_residual = reproducible ? S->mixer : nullptr;
        if (combine_residual) cudaMemsetAsync(combine_residual, 0, (size_t) T * E * sizeof(float), s);
        int wb = 0, w_lo = 0, w_hi = 0;
        const auto flush = [&]() {
            if (w_hi > w_lo) gb::moe_combine_add(M.OUTP, wb, w_lo, w_hi, M.pos, M.rw, T, K, E, S->ffn, s, combine_residual);
            w_lo = w_hi = 0;
        };
        const auto place = [&](int a, int n) {   // -> the OUTP row of sorted row a
            if (!(w_hi > w_lo && a == w_hi && a + n <= wb + W)) {
                flush();
                wb = a;
                w_lo = a;
            }
            w_hi = a + n;
            return a - wb;
        };
        const size_t qblk = mmq::q8_block_bytes();
        // the SwiGLU in the gate/up product's write-back where MMQ has it: the product
        // writes T x n_ff values instead of T x 2 n_ff that a separate kernel reads back, bit-identical to it.
        // MANTIC_MMQ_GLU=0: the separate kernel.
        static const bool glu_on = [] {
            const char* v = getenv("MANTIC_MMQ_GLU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool glu = glu_on && mmq::glu_supported(Ly.gu_type, nff);
        // one expert set through gate/up, swiglu and down: its rows [r0 + hb[0], r0 + hb[n_exp]) of the sorted order
        // (hb: the set's bounds on the host, d_bounds the same on the device), in parts of at most W rows
        // (the down matrices' over-read past their last row, see zero_tails; 0: n_ff fills MMQ's tiles)
        const int64_t dn_qk = ggml_blck_size((ggml_type) Ly.d_type);
        const size_t dn_end = Ly.down_off + (size_t) E * (size_t) (nff / dn_qk) * ggml_type_size((ggml_type) Ly.d_type);
        // Native i-quants use MMQ_ITER_K=256, including DS4.1 K=2304. Only the
        // FP4 path needs 512-value tiles; rounding every format to 512 falsely
        // reports an over-read and may write padding in otherwise tight slots.
        const int dn_tile = Ly.d_type == GGML_TYPE_MXFP4 ? 512 : 256;
        const int dn_over = nff % dn_tile == 0 ? 0
                            : (int) ((dn_tile - nff % dn_tile) / dn_qk * (int64_t) ggml_type_size((ggml_type) Ly.d_type));
        const auto run_set = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) {
            for (int i0 = 0; i0 < n_exp;) {
                int i1 = i0 + 1;   // (one expert never has more rows than T <= W)
                while (i1 < n_exp && hb[i1 + 1] - hb[i0] <= W) ++i1;
                const int a = hb[i0], nrows = hb[i1] - a;
                int max_rows = 0;
                for (int i = i0; i < i1; ++i) max_rows = std::max(max_rows, hb[i + 1] - hb[i]);
                if (nrows > 0) {
                    const int o = place(r0 + a, nrows);
                    const auto timing = expert_span("expert_mmq_quantized", nrows);
                    mmq::quantize(S->x, M.row_tok + r0 + a, M.Xq, Ly.gu_type, E, E, nrows, s);
                    // the part's bounds are the set's (from a): the activations and the destination are addressed a
                    // rows back so that bound a is the part's first row
                    float* GU = M.OUTP + (size_t) o * E;   // 2 * n_ff <= n_embd: the set's own OUTP rows hold its gate/up
                    mmq::Product gu;
                    gu.w = wbase + (size_t) i0 * stride;
                    gu.type = Ly.gu_type;
                    gu.w_rows = 2 * nff;
                    gu.w_cols = E;
                    gu.expert_bytes = stride;
                    gu.n = i1 - i0;
                    gu.xq = (const uint8_t*) M.Xq - (size_t) a * qblk;
                    gu.bounds = d_bounds + i0;
                    gu.ids = S->iota;
                    gu.total_rows = nrows;
                    gu.max_rows = max_rows;
                    gu.dst = GU - (size_t) a * (2 * nff);
                    gu.ld_dst = 2 * nff;
                    if (glu) {
                        S->mq->run_glu(gu, g.swiglu_exp, s);   // (h in each row's first n_ff floats, as below)
                    } else {
                        S->mq->run(gu, s);
                        gb::swiglu_rows(GU, GU, nrows, nff, g.swiglu_exp, s, 2 * nff);   // (in place: no T x K x n_ff buffer)
                    }
                    mmq::quantize(GU, nullptr, M.Hq, Ly.d_type, nff, 2 * nff, nrows, s);
                    if (dn_over > 0 && dn_end + (size_t) dn_over > stride) {
                        static bool said = false;
                        if (!said) std::fprintf(stderr, "glm prefill: a down matrix's MMQ over-read passes its slot (stride %zu)\n", stride);
                        said = true;
                    } else if (dn_over > 0)
                        zero_tails<<<i1 - i0, 128, 0, s>>>(const_cast<uint8_t*>(wbase) + (size_t) i0 * stride, stride,
                                                           dn_end, dn_over);
                    mmq::Product dn;
                    dn.w = wbase + (size_t) i0 * stride + Ly.down_off;
                    dn.type = Ly.d_type;
                    dn.w_rows = E;
                    dn.w_cols = nff;
                    dn.expert_bytes = stride;
                    dn.n = i1 - i0;
                    dn.xq = (const uint8_t*) M.Hq - (size_t) a * qblk;
                    dn.bounds = d_bounds + i0;
                    dn.ids = S->iota;
                    dn.total_rows = nrows;
                    dn.max_rows = max_rows;
                    dn.dst = M.OUTP + (size_t) (o - a) * E;
                    dn.ld_dst = E;
                    S->mq->run(dn, s);
                    expert_end(timing);
                }
                i0 = i1;
            }
        };
        // experts MMQ does not read (deq_expert_type): one at a time, gate and up decoded to FP16 into w16 [2 n_ff][E]
        // (the blob's gate rows, then its up rows), the expert's rows gathered to FP16 and multiplied by cuBLAS, the
        // SwiGLU, then the down [E][n_ff] the same way - the outputs land in the expert's own OUTP rows as run_blas's
        const bool deq = !mmq_layer(Ly.gu_type, Ly.d_type);
        const auto run_blas_dq = [&](const uint8_t* blob, int a, int nrows, int r0) -> bool {
            const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
            const int gu_rows = (int) std::min<int64_t>(kDqRows, std::max<int64_t>(1, (S->w16_elems - wgu) / E));
            const int dn_rows = (int) std::max<int64_t>(1, (S->w16_elems - wdn) / nff);
            const size_t up_off = mmq::matrix_bytes(Ly.gu_type, nff, E);
            const auto* span = expert_join_cut > 0 ? mantic::prefill::join_expert_span(expert_join_spans, r0 + a, nrows) : nullptr;
            if (expert_join_cut > 0 && !span) {
                err = "glm prefill: joined FP16 expert span missing before output reservation";
                return false;
            }
            const int prefix = span ? span->prefix : 0;
            const bool profile_join = span && S->stats;
            std::vector<std::array<int, 3>> gu_pieces, down_pieces;
            int gu_dequant_passes = 0, down_dequant_passes = 0;
            const int o = place(r0 + a, nrows);
            // GU rows of 2 n_ff (gate | up) as MMQ's (2 * n_ff <= n_embd: inside the expert's own OUTP rows); the
            // down's E-wide outputs then overwrite them from the expert's first row on, so its parts run last first
            // (part c0's outputs reach only the inputs of rows past it, already multiplied)
            float* GU = M.OUTP + (size_t) o * E;
            const auto gu_dequant = expert_span("expert_dequant_gu", nrows);
            mantic::kernels::dequant_f16(Ly.gu_type, blob, 0, nff, E, S->w16, s);
            mantic::kernels::dequant_f16(Ly.gu_type, blob + up_off, 0, nff, E, S->w16 + (size_t) nff * E, s);
            expert_end(gu_dequant);
            ++gu_dequant_passes;
            uint16_t* X16 = S->w16 + wgu;
            mantic::prefill::join_expert_pieces(nrows, prefix, gu_rows, false, [&](int segment, int c0, int n) {
                const auto conversion = expert_span("expert_convert_input", n);
                mantic::kernels::row_conversion::to_f16(S->x, E, M.row_tok + r0 + a + c0, n, E, X16, s);
                expert_end(conversion);
                const auto product = expert_span("expert_gemm_gu", n);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, S->w16, CUDA_R_16F, E,
                                     X16, CUDA_R_16F, E, &zero, GU + (size_t) c0 * 2 * nff, CUDA_R_32F, 2 * nff,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dq gate/up");
                expert_end(product);
                if (profile_join) gu_pieces.push_back({segment, c0, n});
            });
            const auto activation = expert_span("expert_swiglu", nrows);
            gb::swiglu_rows(GU, GU, nrows, nff, g.swiglu_exp, s, 2 * nff);
            expert_end(activation);
            const auto down_dequant = expert_span("expert_dequant_down", nrows);
            mantic::kernels::dequant_f16(Ly.d_type, blob + Ly.down_off, 0, E, nff, S->w16, s);
            expert_end(down_dequant);
            ++down_dequant_passes;
            uint16_t* H16 = S->w16 + wdn;
            // The two logical GEMM grids share packed GU storage. Down must
            // consume the tail first, then the prefix, because E-wide outputs
            // can overwrite later 2*FF-wide inputs in this same window.
            mantic::prefill::join_expert_pieces(nrows, prefix, dn_rows, true, [&](int segment, int c0, int n) {
                const auto conversion = expert_span("expert_convert_hidden", n);
                mantic::kernels::row_conversion::to_f16(GU + (size_t) c0 * 2 * nff, 2 * nff, nullptr, n, nff, H16, s);
                expert_end(conversion);
                const auto product = expert_span("expert_gemm_down", n);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff, H16,
                                     CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dq down");
                expert_end(product);
                if (profile_join) down_pieces.push_back({segment, c0, n});
            });
            if (profile_join) {
                std::fprintf(S->stats,
                    "{\"kind\":\"join_expert_segments\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                    "\"tokens\":%d,\"token_cut\":%d,\"expert\":%d,\"sorted_row\":%d,\"rows\":%d,"
                    "\"prefix_rows\":%d,\"tail_rows\":%d,\"n_embd\":%d,\"n_ff\":%d,\"w16_elems\":%lld,"
                    "\"gu_chunk_rows\":%d,\"down_chunk_rows\":%d,\"gu_dequant_passes\":%d,\"down_dequant_passes\":%d,"
                    "\"gu_pieces\":[",
                    (unsigned long long) S->request, dev_, il, (long long) p0, T, expert_join_cut, span->expert,
                    r0 + a, nrows, prefix, nrows - prefix, E, nff, (long long) S->w16_elems,
                    gu_rows, dn_rows, gu_dequant_passes, down_dequant_passes);
                for (size_t i = 0; i < gu_pieces.size(); ++i)
                    std::fprintf(S->stats, "%s[%d,%d,%d]", i ? "," : "", gu_pieces[i][0], gu_pieces[i][1], gu_pieces[i][2]);
                std::fprintf(S->stats, "],\"down_pieces\":[");
                for (size_t i = 0; i < down_pieces.size(); ++i)
                    std::fprintf(S->stats, "%s[%d,%d,%d]", i ? "," : "", down_pieces[i][0], down_pieces[i][1], down_pieces[i][2]);
                std::fprintf(S->stats, "]}\n");
            }
            return true;
        };
        // Opt-in, qualified only against this FP16 cuBLAS path. Keep MMQ's activation arithmetic unchanged.
        // The small-row native kernel loses its measured advantage above 32 rows/expert on the RTX 3090.
        static const int native_f16_rows = [] {
            const char* v = getenv("MANTIC_NATIVE_F16_ROWS");
            if (!v) return 0;
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            return end == v || *end ? 0 : (int) std::clamp(n, 0L, 32L);
        }();
        namespace nf16 = mantic::kernels::native_f16;
        const int native_cap = (int) std::max<int64_t>(0, std::min<int64_t>(W, S->w16_elems / nff));
        const bool native_on = deq && native_f16_rows > 0 && native_cap > 0 &&
                               nf16::supported_type(Ly.gu_type) && nf16::supported_type(Ly.d_type) && nf16::available();
#if defined(MANTIC_PROJECTION_SPLIT)
        // MMQ rounds the supported projection's activations to Q8. Keep this separately opt-in from
        // native FP16 experts; the per-expert place()/flush() boundaries and scratch allocation stay unchanged.
        static const bool split_projection = [] {
            const char* v = getenv("MANTIC_SPLIT_PROJECTION");
            return v && std::strcmp(v, "1") == 0;
        }();
#endif
        const auto run_any_impl = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) -> bool {
            if (deq) {
                for (int i = 0; i < n_exp;) {
                    const int count = hb[i + 1] - hb[i];
                    if (count == 0) { ++i; continue; }
                    if (native_on && count <= native_f16_rows && count <= native_cap) {
                        int j = i + 1, max_rows = count;
                        // Never split an expert: bounds, token IDs and staged weights retain their original frame.
                        while (j < n_exp && hb[j + 1] - hb[j] <= native_f16_rows &&
                               hb[j + 1] - hb[i] <= native_cap) {
                            max_rows = std::max(max_rows, hb[j + 1] - hb[j]);
                            ++j;
                        }
                        nf16::Group a;
                        a.weights = wbase + (size_t) i * stride;
                        a.expert_stride = stride;
                        a.up_offset = mmq::matrix_bytes(Ly.gu_type, nff, E);
                        a.down_offset = Ly.down_off;
                        a.gu_type = Ly.gu_type;
                        a.down_type = Ly.d_type;
                        a.n_embd = E;
                        a.n_ff = nff;
                        a.n_experts = j - i;
                        a.total_rows = hb[j] - hb[i];
                        a.max_rows = max_rows;
                        a.first_row = hb[i];
                        a.bounds = d_bounds + i;
                        a.row_tokens = M.row_tok + r0;
                        a.x = S->x;
                        a.ld_x = E;
                        a.out = M.OUTP; // validate before reserving or flushing the output window
                        a.ld_out = E;
                        a.swiglu_limit = g.swiglu_exp;
                        const size_t hidden_bytes = nf16::scratch_bytes(a.total_rows, nff);
                        if (nf16::supported(a) && hidden_bytes && hidden_bytes <= (size_t) S->w16_elems * 2) {
                            const int o = place(r0 + a.first_row, a.total_rows);
                            a.out = M.OUTP + (size_t) o * E;
                            const auto timing = expert_span("expert_native_wmma32", a.total_rows);
                            const auto status = nf16::run(a, S->w16, hidden_bytes, s);
                            expert_end(timing);
                            if (status != nf16::Status::submitted) {
                                // place() now describes these rows as pending output. Never fall back or flush
                                // an unwritten/partially submitted window, even for a late unsupported result.
                                err = "glm prefill: native FP16 expert " +
                                      std::string(status == nf16::Status::failed ? "launch failed" : "reserved window rejected") +
                                      " at layer " + std::to_string(il);
                                const cudaError_t ce = cudaPeekAtLastError();
                                if (ce != cudaSuccess) err += ": " + std::string(cudaGetErrorString(ce));
                                return false;
                            }
                            if (S->stats) {
                                for (int k = i; k < j; ++k) S->native_experts += hb[k + 1] > hb[k];
                                S->native_rows += a.total_rows;
                            }
                            i = j;
                            continue;
                        }
                    }
#if defined(MANTIC_PROJECTION_SPLIT)
                    // Measured crossover: larger experts can lose to whole-expert cuBLAS.
                    if (split_projection && g.v41 && count <= 128) {
                        namespace projection = mantic::prefill::projection;
                        projection::Expert a;
                        a.weights = wbase + (size_t) i * stride;
                        a.weight_bytes = stride;
                        a.up_offset = mmq::matrix_bytes(Ly.gu_type, nff, E);
                        a.down_offset = Ly.down_off;
                        a.gu_type = Ly.gu_type; a.down_type = Ly.d_type;
                        a.n_embd = E; a.n_ff = nff; a.rows = count; a.first_row = hb[i];
                        a.x = S->x; a.ld_x = E; a.input_rows = T;
                        a.row_tokens = M.row_tok + r0 + hb[i];
                        a.bounds = d_bounds + i; a.identity = S->iota;
                        a.identity_elems = (size_t) S->T_bound * g.n_exp_used + kIdsPad;
                        a.out = M.OUTP; // validate metadata before place() marks rows as written
                        a.w16 = S->w16; a.w16_elems = (size_t) S->w16_elems;
                        a.xq = M.Xq; a.xq_bytes = mmq::q8_bytes(W, E);
                        a.hq = M.Hq; a.hq_bytes = mmq::q8_bytes(W, nff);
                        a.swiglu_limit = g.swiglu_exp; a.gu_chunk_rows = (int) kDqRows; a.fused_glu = glu;
                        if (projection::supported(a)) {
                            a.out = M.OUTP + (size_t) place(r0 + hb[i], count) * E;
                            if (projection::run(a, *S->mq, S->blas, s) != projection::Status::submitted) {
                                err = "glm prefill: split projection failed at layer " + std::to_string(il);
                                const cudaError_t ce = cudaPeekAtLastError();
                                if (ce != cudaSuccess) err += ": " + std::string(cudaGetErrorString(ce));
                                return false; // reserved output may be unwritten; never fall back after place()
                            }
                            if (S->stats) {
                                if (mmq::supported(Ly.gu_type)) { ++S->split_gu_experts; S->split_gu_rows += count; }
                                else { ++S->split_down_experts; S->split_down_rows += count; }
                            }
                            ++i;
                            continue;
                        }
                    }
#endif
                    if (!run_blas_dq(wbase + (size_t) i * stride, hb[i], count, r0)) return false;
                    if (S->stats) { ++S->dq_experts; S->dq_rows += count; }
                    ++i;
                }
            } else {
                run_set(wbase, n_exp, stride, d_bounds, hb, r0);
                if (S->stats) for (int i = 0; i < n_exp; ++i) if (hb[i + 1] > hb[i]) {
                    ++S->mmq_experts;
                    S->mmq_rows += hb[i + 1] - hb[i];
                }
            }
            return true;
        };
        const auto run_any = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) -> bool {
            if (!balanced || n_exp <= 0 || hb[n_exp] <= hb[0])
                return run_any_impl(wbase, n_exp, stride, d_bounds, hb, r0);
            if (S->executor_compute_used == S->executor_compute.size()) {
                if (executor_v2) return run_any_impl(wbase, n_exp, stride, d_bounds, hb, r0);
                S->executor_compute.emplace_back();
            }
            auto& sample = S->executor_compute[S->executor_compute_used++];
            sample.gu = Ly.gu_type; sample.down = Ly.d_type; sample.rows = 0; sample.experts = 0;
            for (int i = 0; i < n_exp; ++i) sample.experts += hb[i + 1] > hb[i];
            if ((!sample.begin && !fast::cuda_ok(cudaEventCreate(&sample.begin), "executor compute start", err)) ||
                (!sample.end && !fast::cuda_ok(cudaEventCreate(&sample.end), "executor compute end", err))) return false;
            if (!fast::cuda_ok(cudaEventRecord(sample.begin, s), "executor compute start record", err)) return false;
            const bool ok = run_any_impl(wbase, n_exp, stride, d_bounds, hb, r0);
            if (!fast::cuda_ok(cudaEventRecord(sample.end, s), "executor compute end record", err)) return false;
            if (ok) sample.rows = hb[n_exp] - hb[0];
            return ok;
        };
        if (2 * nff > E) {   // (deepseek41: 2 x 2304 < 5120 - the packed rows still fit)
            err = "glm prefill: 2 * n_ff_exp > n_embd (the gate/up rows would not fit the set's output rows)";
            return false;
        }
        // the disk-only experts (staged last, ascending): their indices in the reader's order - inside the segment
        // predicted one layer ago, or appended now
        std::vector<int> dlist, gidx;   // staged indices of the disk experts; their reader indices
        for (size_t i = 0; i < staged.size(); ++i)
            if (staged[i].ram == nullptr) dlist.push_back((int) i);
        int seg_end = dq.n.load();
        if (pred_layer == il) {
            size_t p = 0;
            for (int k : dlist) {
                const int e = staged[(size_t) k].e;
                while (p < pred_e.size() && pred_e[p] != e) ++p;
                if (p == pred_e.size()) break;
                gidx.push_back(pred0 + (int) p);
            }
            seg_end = pred0 + (int) pred_e.size();
            if (gidx.size() != dlist.size()) {   // (cannot happen: the plan's disk set is within the prediction)
                dq.copied.store(seg_end, std::memory_order_release);   // the predicted slots are free again
                gidx.clear();
            }
        }
        if (gidx.size() != dlist.size()) {
            for (int k : dlist) gidx.push_back(dq.push(il, staged[(size_t) k].e));
            seg_end = dq.n.load();
        }
        pred_layer = -1;
        if (pred_t > 0 && planned_ffn_rows(il + 1) >= pred_t && il + 1 < l1_ && F->L[(size_t) il + 1].moe) {
            pred_e = disk_only(il + 1);
            pred0 = dq.n.load();
            for (int e : pred_e) dq.push(il + 1, e);
            pred_layer = il + 1;
        }
        // Submit the host share before enqueuing CUDA expert groups. Inputs have
        // separate immutable storage; the guard drains on every early return.
        const int ncx = (int) cpu_set.size();
        std::vector<int> r_of((size_t) ncx), hip_nr((size_t) ncx);
        std::vector<const void*> hip_blobs((size_t) ncx);
        for (int j = 0; j < ncx; ++j) {
            r_of[(size_t) j] = S->h_base[cpu_set[(size_t) j].e] - cpu_r0;
            hip_nr[(size_t) j] = S->h_counts[cpu_set[(size_t) j].e];
            hip_blobs[(size_t) j] = cpu_set[(size_t) j].ram;
        }
        mantic::igpu::RowsCall hip_call(F->igpu_rows_finish);
        hip_call.result.kernel = -1; // older synchronous libraries do not report kernel identity
        int hip_rc = 1;
        bool hip_attempted = false;
        using HostWorker = mantic::prefill::AsyncJob<PrefillState::HostExecution>;
        std::optional<HostWorker::Lease> host_lease;
        PrefillState::HostExecution host_execution;
        bool host_collected = false, host_uploaded = false;
        double host_upload_queued_ms = 0, staging_backpressure_ms = 0;
        const auto since_plan = [&]() {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        };
        static const int configured_wait_us = mantic::igpu::rows_wait_env(getenv("MANTIC_PREFILL_IGPU_WAIT_US"));
        const int igpu_wait_us = executor_v2 && F->igpu_rows_start_wait ? configured_wait_us : 0;
        if (cpu_nrows > 0 && igpu_lane(il) && executor_on) {
            if (!S->executor_upload_begin &&
                !fast::cuda_ok(cudaEventCreate(&S->executor_upload_begin), "executor upload begin", err)) return false;
            if (!S->executor_upload_end &&
                !fast::cuda_ok(cudaEventCreate(&S->executor_upload_end), "executor upload end", err)) return false;
            // Capture entry points before submitting. Only the main thread may
            // disable a failed lane, after the worker has returned its result.
            const auto start_rows = F->igpu_rows_start;
            const auto start_rows_wait = F->igpu_rows_start_wait;
            const auto finish_rows = F->igpu_rows_finish;
            hip_attempted = true;
            S->host_worker.submit([&, start_rows, start_rows_wait, finish_rows, since_plan, igpu_wait_us] {
                PrefillState::HostExecution result;
                result.result.kernel = -1;
                const auto wait_start = std::chrono::steady_clock::now();
                cudaError_t input = cudaSetDevice(dev_);
                if (input == cudaSuccess) input = cudaEventSynchronize(S->ev_xd);
                result.input_wait_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - wait_start).count();
                result.input_ready_ms = since_plan();
                if (input != cudaSuccess) {
                    result.input_error = int(input);
                    result.status = -1;
                } else {
                    mantic::igpu::RowsCall call(finish_rows);
                    const auto submit_start = std::chrono::steady_clock::now();
                    if (igpu_wait_us > 0) {
                        result.status = start_rows_wait(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.swiglu_exp, ncx,
                            hip_blobs.data(), r_of.data(), hip_nr.data(), S->rt_h, S->x_h, S->x_tokens,
                            0, cpu_nrows, S->out_h, E, igpu_wait_us);
                    } else {
                        result.status = start_rows(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.swiglu_exp, ncx,
                            hip_blobs.data(), r_of.data(), hip_nr.data(), S->rt_h, S->x_h, S->x_tokens,
                            0, cpu_nrows, S->out_h, E);
                    }
                    result.start_status = result.status;
                    result.submitted = result.status == 0;
                    result.submit_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - submit_start).count();
                    call.submitted(result.status);
                    if (call.pending()) { result.status = call.drain(); result.result = call.result; }
                }
                result.ready_ms = since_plan();
                return result;
            });
            host_lease.emplace(S->host_worker);
        } else if (cpu_nrows > 0 && igpu_lane(il) && F->igpu_rows_start && F->igpu_rows_finish) {
            if (!wait_for_host_input(S->ev_xd, "glm prompt HIP input", async_input_wait_ms)) return false;
            if (prefill_cancelled(err)) return false;
            hip_attempted = true;
            hip_rc = F->igpu_rows_start(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.swiglu_exp, ncx,
                                         hip_blobs.data(), r_of.data(), hip_nr.data(), S->rt_h, S->x_h, S->x_tokens,
                                         0, cpu_nrows, S->out_h, E);
            hip_call.submitted(hip_rc);
        }
        const auto collect_host = [&](bool wait) -> bool {
            if (!host_lease || (!wait && !S->host_worker.ready())) return true;
            host_execution = host_lease->collect();
            host_lease.reset();
            host_collected = true;
            hip_rc = host_execution.status;
            hip_call.result = host_execution.result;
            async_input_wait_ms = host_execution.input_wait_ms;
            if (host_execution.input_error) {
                err = std::string("prefill worker input: ") + cudaGetErrorString(cudaError_t(host_execution.input_error));
                return false;
            }
            return true;
        };
        const auto upload_host = [&]() -> bool {
            if (!collect_host(false)) return false;
            if (!host_collected || hip_rc != 0 || host_uploaded) return true;
            // Only the main thread submits to F->copy. The input DMA has
            // completed before HIP starts, so OUTPc is free for output upload.
            if (!fast::cuda_ok(cudaEventRecord(S->executor_upload_begin, F->copy), "executor upload start", err) ||
                !fast::cuda_ok(cudaMemcpyAsync(M.OUTPc, S->out_h, size_t(cpu_nrows) * E * sizeof(float),
                                                cudaMemcpyHostToDevice, F->copy), "executor output upload", err) ||
                !fast::cuda_ok(cudaEventRecord(S->executor_upload_end, F->copy), "executor upload end", err)) return false;
            host_upload_queued_ms = since_plan();
            host_uploaded = true;
            return true;
        };
        // the resident experts: the lightly routed ones through the light kernels, the rest in one MMQ product over
        // the layer's whole pool partition (the light ones empty there), while the copy stream stages
        if (n_light > 0) {
            const int o = place(rows_mmq, rows_res - rows_mmq);   // (light rows: at most kLightMax * kLightRows <= W)
            const auto timing = expert_span("expert_light_quantized", rows_res - rows_mmq);
            const bool light_ok = gf::rows_experts(Ly.gu_type, Ly.d_type, P.base, P.stride, Ly.down_off, M.bounds + kLightOff, n_light,
                                  M.row_tok, S->x, T, E, nff, g.swiglu_exp, rows_mmq, rows_res, M.Xq, M.Hq,
                                  M.OUTP + (size_t) (o - rows_mmq) * E, E, s);
            expert_end(timing);
            if (!light_ok) {
                err = "glm prefill: the light expert kernels refused the layer's types";
                return false;
            }
        }
        S->mark("moe_light", s);
        expert_parent = "moe_resident";
        // MANTIC_PREFILL_LIGHT_CHECK=1 (debug): the light rows again through MMQ, compared row by row
        // (it reads the light rows where they were before the output window: only before any other set ran)
        static const bool light_check = getenv("MANTIC_PREFILL_LIGHT_CHECK") != nullptr;
        if (light_check && n_light > 0 && wb == rows_mmq) {
            const int nl_rows = rows_res - rows_mmq;
            std::vector<float> A((size_t) nl_rows * E), B((size_t) nl_rows * E);
            cudaStreamSynchronize(s);
            cudaMemcpy(A.data(), M.OUTP, A.size() * sizeof(float), cudaMemcpyDeviceToHost);
            int* hb = S->h_bounds + 4096;
            int nbc = 0, max_l = 0, li = 0;
            hb[nbc++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int add = 0;
                if (li < n_light && h_light[3 * li] == sl) {
                    add = h_light[3 * li + 2];
                    max_l = std::max(max_l, add);
                    ++li;
                }
                hb[nbc] = hb[nbc - 1] + add;
                ++nbc;
            }
            cudaMemcpy(M.bounds + 4096, hb, (size_t) nbc * sizeof(int), cudaMemcpyHostToDevice);
            w_lo = w_hi = 0;   // (the light rows are re-run over the same window rows: not added twice)
            run_set(P.base, P.n_main, P.stride, M.bounds + 4096, hb, rows_mmq);
            cudaStreamSynchronize(s);
            cudaMemcpy(B.data(), M.OUTP, B.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double num = 0, den = 0, worst = 0;
            for (int r = 0; r < nl_rows; ++r) {
                double rn = 0, rd = 0;
                for (int j = 0; j < E; ++j) {
                    const double dlt = (double) A[(size_t) r * E + j] - B[(size_t) r * E + j];
                    rn += dlt * dlt;
                    rd += (double) B[(size_t) r * E + j] * B[(size_t) r * E + j];
                }
                num += rn;
                den += rd;
                worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
            }
            std::fprintf(stderr, "glm prefill light check layer %d: %d experts, %d rows, rel L2 %.3e, worst row %.3e\n", il,
                         n_light, nl_rows, std::sqrt(num / std::max(1e-30, den)), worst);
        }
        if (!run_any(P.base, P.n_main, P.stride, M.bounds + b_res, S->h_bounds + b_res, 0)) return false;
        (void) max_res;
        S->rows_resident += (uint64_t) rows_res;
        S->mark("moe_resident", s);
        expert_parent = "moe_prestaged";
        if (S->pre_layer == il) {
            if (rows_pre > 0) {
                // in pieces of kPreEv experts as their copies land (MANTIC_PRESTAGE_PIECES=0: after the last)
                static const bool pieces = [] { const char* v = getenv("MANTIC_PRESTAGE_PIECES"); return v == nullptr || std::atoi(v) != 0; }();
                const int npre = (int) S->pre_e.size();
                if (pieces) {
                    for (int k0 = 0, k = 0; k0 < npre; k0 += PrefillState::kPreEv, ++k) {
                        const int cnt = std::min(PrefillState::kPreEv, npre - k0);
                        cudaStreamWaitEvent(s, S->ev_pdone[(size_t) k], 0);
                        if (!run_any(S->pbuf + (size_t) k0 * P.stride, cnt, P.stride, M.bounds + b_pre + k0,
                                     S->h_bounds + b_pre + k0, rows_res)) return false;
                    }
                } else {
                    cudaStreamWaitEvent(s, S->ev_pready, 0);
                    if (!run_any(S->pbuf, npre, P.stride, M.bounds + b_pre, S->h_bounds + b_pre, rows_res)) return false;
                }
                S->pre_rows += (uint64_t) rows_pre;
            }
            cudaEventRecord(S->ev_pfree, s);   // (the next layer's prestage overwrites pbuf after this)
            S->pre_layer = -1;
            S->mark("moe_prestaged", s);
        }
        expert_parent = "moe_staged";
        int dk = 0;   // the next disk expert (index into dlist / gidx)
        int n_staged_pcie = 0;   // (the split's balance: the copy stream's time when the host computes experts too)
        for (const auto& st : staged) n_staged_pcie += st.dev ? 0 : 1;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            if (prefill_cancelled(err)) return false;
            const Group& gr = groups[gi];
            const int b = (int) (gi % PrefillState::NG);
            uint8_t* gdst = S->gbuf + (size_t) b * PrefillState::GE * P.stride;
            if (executor_on && host_lease) {
                const auto backpressure_start = std::chrono::steady_clock::now();
                for (;;) {
                    if (!upload_host() || prefill_cancelled(err)) return false;
                    // Once the HIP reservation is collected, its successful
                    // result is already ahead of future weights on this stream.
                    // No result remains to prioritize, so restore device-side
                    // slot waits instead of throttling CUDA submission on CPU.
                    if (!host_lease) {
                        cudaStreamWaitEvent(F->copy, S->ev_free[b], 0);
                        break;
                    }
                    const auto ready = cudaEventQuery(S->ev_free[b]);
                    if (ready == cudaSuccess) break;
                    if (ready != cudaErrorNotReady) {
                        fast::cuda_ok(ready, "prefill staging slot", err); return false;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                staging_backpressure_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - backpressure_start).count();
            } else cudaStreamWaitEvent(F->copy, S->ev_free[b], 0);
            const int dk0 = dk;
            for (int j = 0; j < gr.n; ++j) {
                const Staged& st = staged[(size_t) gr.first + j];
                const uint8_t* src = st.ram;
                if (src == nullptr) {
                    const int gi2 = gidx[(size_t) dk];
                    // every index below this one was copied (its event recorded) or predicted and never routed:
                    // released, so the reader can get to this one however far the prediction's gaps put it
                    if (dq.copied.load() < gi2) dq.copied.store(gi2, std::memory_order_release);
                    if (dq.landed.load(std::memory_order_acquire) <= gi2) {
                        const auto td = std::chrono::steady_clock::now();
                        while (dq.landed.load(std::memory_order_acquire) <= gi2) {
                            if (prefill_cancelled(err)) return false;
                            if (executor_on && !upload_host()) return false;
                            fast::cpu_relax();
                        }
                        S->ms_disk += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
                    }
                    src = S->gpin + (size_t) (gi2 % KL) * S->gstride;
                    ++dk;
                }
                const int copy_sample = S->copy_begin(F->copy, Ly.blob,
                    st.dev ? "staged_d2d" : st.ram ? "ram_h2d" : "disk_h2d", !st.dev && st.ram, il, p0);
                const auto copied = cudaMemcpyAsync(gdst + (size_t) j * P.stride, src, Ly.blob,
                                st.dev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, F->copy);
                S->copy_end(copy_sample, F->copy);
                if (executor_v2) {
                    if (!fast::cuda_ok(copied, "executor expert weight copy", err)) {
                        if (copy_sample >= 0) S->executor_copies[size_t(copy_sample)].pending = false;
                        return false;
                    }
                    (st.dev ? S->executor_copy_d2d : S->executor_copy_h2d) += Ly.blob;
                }
                if (st.ram == nullptr) {   // its landing slot is free once this copy ran
                    cudaEventRecord(S->ev_land[gidx[(size_t) dk - 1] % KL], F->copy);
                    dq.copied.store(gidx[(size_t) dk - 1] + 1, std::memory_order_release);
                }
                S->staged_ram += st.ram != nullptr && !st.dev;
                S->staged_vram += st.dev;
            }
            (void) dk0;
            cudaEventRecord(S->ev_ready[b], F->copy);
            cudaStreamWaitEvent(s, S->ev_ready[b], 0);
            if (!run_any(gdst, gr.n, P.stride, M.bounds + gr.b_off, S->h_bounds + gr.b_off, gr.r0)) return false;
            cudaEventRecord(S->ev_free[b], s);
            S->rows_staged += (uint64_t) gr.nrows;
        }
        dq.copied.store(std::max(dq.copied.load(), seg_end), std::memory_order_release);   // predicted, never routed
        S->staged_disk += dlist.size();
        if (cpu_nrows > 0) cudaEventRecord(S->ev_c1, F->copy);
        if (S->trace) {
            auto& t = S->tr[(size_t) il];
            cudaEventRecord(t.c1, F->copy);
            t.grp = n_staged_pcie;
            t.ncpu = (int) cpu_set.size();
            t.crows = cpu_nrows;
            t.dl = t.dcpu = 0.0;
        }
        // the next MoE layer's prestage: its copies run once this layer's are done - during the next mixer.  With
        // CPU experts it is queued after their outputs' upload, on the same stream: an upload on a stream of its own
        // waited out the whole prestage (one copy engine a direction), and the combine with it
        if (cpu_nrows == 0) prestage(next_moe(il + 1));
        if (cpu_nrows > 0) {
            namespace kc = mantic::kernels::cpu;
            if (prefill_cancelled(err)) return false;
            const auto tc = std::chrono::steady_clock::now();
            const auto& nf = F->cpu_fmt[(size_t) il];
            constexpr size_t kA = kc::kNativeActBytes, kH = kc::kNativeHBytes;
            constexpr int kGu = 32, kDn = 64;
            if (!wait_for_host_input(S->ev_xd, "glm prompt CPU rows", late_input_wait_ms)) return false;
            double cpu_branch_ms = 0.0;
            const auto up = [&](int ra, int rb) {
                if (rb > ra)
                    cudaMemcpyAsync(M.OUTPc + (size_t) ra * E, S->out_h + (size_t) ra * E,
                                    (size_t) (rb - ra) * E * sizeof(float), cudaMemcpyHostToDevice, F->copy);
            };
            // Join the reservation before uploading outputs, or call an older
            // library synchronously. A refused start is never submitted again.
            bool on_igpu = false;
            double hip_ms = 0.0;
            if (hip_attempted || igpu_lane(il)) {
                if (host_lease || host_collected) {
                    if (!collect_host(true) || !upload_host()) return false;
                    hip_ms = host_execution.result.elapsed_ms;
                } else if (hip_call.pending()) {
                    hip_rc = hip_call.drain();
                    hip_ms = hip_call.result.elapsed_ms;
                } else if (!hip_attempted) {
                    hip_attempted = true;
                    const auto hi0 = std::chrono::steady_clock::now();
                    hip_rc = F->igpu_rows(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.swiglu_exp, ncx,
                                           hip_blobs.data(), r_of.data(), hip_nr.data(), S->rt_h, S->x_h, S->x_tokens,
                                           0, cpu_nrows, S->out_h, E);
                    hip_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hi0).count();
                    if (hip_rc < 0 && !F->igpu_rows_finish) mantic::igpu::rows_drain_fatal();
                }
                if (hip_rc == -2) mantic::igpu::rows_drain_fatal();
                if (hip_rc == 0) {
                    on_igpu = true;
                    S->hip_rows += cpu_nrows;
                    S->ig_experts += (uint64_t) ncx;
                    S->ig_rows += (uint64_t) cpu_nrows;
                    if (!host_uploaded) up(0, cpu_nrows);
                } else {
                    ++S->hip_fallbacks;
                    if (hip_rc < 0) {
                        std::fprintf(stderr, "glm prefill: HIP prompt work drained after an error; using CPU fallback\n");
                        F->igpu_rows = nullptr;
                        F->igpu_rows_start = nullptr;
                        F->igpu_rows_start_wait = nullptr;
                    }
                }
            }
            if (!on_igpu) {
                if (prefill_cancelled(err)) return false;
                const auto cpu_begin = S->stats ? std::chrono::steady_clock::now() : tc;
                if (S->c_act.size() < (size_t) cpu_nrows * kA) S->c_act.resize((size_t) cpu_nrows * kA);
                if (S->c_hq.size() < (size_t) cpu_nrows * kH) S->c_hq.resize((size_t) cpu_nrows * kH);
                if (S->c_ff.size() < (size_t) cpu_nrows * nff) S->c_ff.resize((size_t) cpu_nrows * nff);
                S->host_rows += cpu_nrows;
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    if (prefill_stopping()) return;
                    const float* xr = S->x_h + (size_t) S->rt_h[r] * E;
                    kc::native_quant_act(nf, xr, S->c_act.data() + (size_t) r * kA);
                });
                // experts with enough rows take the multi-row AVX-512 kernel (a weight row unpacked once for all of them,
                // ~2x ggml's per-pair dots from 8 rows on - kq_avx512.hpp); their activations packed once each
                static const bool kq_on = [] {
                    const char* v = getenv("MANTIC_KQ");
                    return kc::kq_avx512_ok() && (v == nullptr || std::atoi(v) != 0);
                }();
                const auto kq_use = [&](int type, int act_type, int cnt) {
                    return kq_on && kc::kq_type_ok(type) && act_type == 15 /* Q8_K */ && cnt >= (type == 11 ? 8 : 12);
                };
                // the i-quant rows (IQ2_XXS/XS/S, IQ3_XXS/S) of an expert with 2+ rows: the AVX-512 multi-token kernel
                // (iq_avx512.cpp, a weight block decoded once for 4 tokens) - DeepSeek V4's IQ2_XS gate/up and IQ3_XXS
                // down on a Ryzen AI Max+ 395, one thread: 1.2 ms a token through an expert by ggml's dots, 0.52 from 4
                // tokens on.  MANTIC_PREFILL_IQ512=0: ggml's (A/B)
                static const bool iq_on = [] {
                    const char* v = getenv("MANTIC_PREFILL_IQ512");
                    return kc::cpu_avx512_ok() && (v == nullptr || std::atoi(v) != 0);
                }();
                const auto iq_use = [&](int type, int act_type, int cnt) {
                    return iq_on && kc::iq512_supported(type) && act_type == 15 /* Q8_K */ && cnt >= 2;
                };
                std::vector<size_t> off_a((size_t) ncx, SIZE_MAX), off_h((size_t) ncx, SIZE_MAX);
                size_t pack_a = 0, pack_h = 0;
                for (int j = 0; j < ncx; ++j) {
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    if (kq_use(nf.gu_type, nf.gu_act, cnt)) {
                        off_a[(size_t) j] = pack_a;
                        pack_a += (kc::kq_act_bytes(cnt, E) + 63) & ~(size_t) 63;
                    }
                    if (kq_use(nf.d_type, nf.d_act, cnt)) {
                        off_h[(size_t) j] = pack_h;
                        pack_h += (kc::kq_act_bytes(cnt, nff) + 63) & ~(size_t) 63;
                    }
                }
                if (S->c_pack.size() < pack_a + pack_h + 64) S->c_pack.resize(pack_a + pack_h + 64);
                uint8_t* pk = (uint8_t*) (((uintptr_t) S->c_pack.data() + 63) & ~(uintptr_t) 63);
                uint8_t* pk_h = pk + pack_a;
                const auto pack = [&](bool gu) {
                    F->cpu_pool->run(ncx, [&](int j) {
                    if (prefill_stopping()) return;
                        const size_t off = gu ? off_a[(size_t) j] : off_h[(size_t) j];
                        if (off == SIZE_MAX) return;
                        const int cnt = S->h_counts[cpu_set[(size_t) j].e], b = r_of[(size_t) j];
                        thread_local std::vector<const void*> a;
                        a.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t)
                            a[(size_t) t] = gu ? (const void*) (S->c_act.data() + (size_t) (b + t) * kA)
                                               : (const void*) (S->c_hq.data() + (size_t) (b + t) * kH);
                        kc::kq_pack_act(a.data(), cnt, gu ? E : nff, (gu ? pk : pk_h) + off);
                    });
                };
                if (pack_a > 0) pack(true);
                F->cpu_pool->run(ncx * (nff / kGu), [&](int job) {
                    if (prefill_stopping()) return;
                    const int j = job % ncx, r0 = (job / ncx) * kGu, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    const uint8_t* blob = cpu_set[(size_t) j].ram;
                    if (off_a[(size_t) j] != SIZE_MAX) {
                        // gate and up rows [r0, r0 + kGu) for every row of the expert, then the clamped swiglu
                        thread_local std::vector<float> gu_t;
                        thread_local std::vector<float*> go, uo;
                        gu_t.resize((size_t) 2 * cnt * kGu);
                        go.resize((size_t) cnt);
                        uo.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t) {
                            go[(size_t) t] = gu_t.data() + (size_t) t * kGu;
                            uo[(size_t) t] = gu_t.data() + (size_t) (cnt + t) * kGu;
                        }
                        const void* pa = pk + off_a[(size_t) j];
                        kc::kq_rows_packed(nf.gu_type, blob + (size_t) r0 * nf.gu_row, nf.gu_row, E, pa, cnt, go.data(), 0,
                                           kGu);
                        kc::kq_rows_packed(nf.gu_type, blob + Ly.gu_bytes + (size_t) r0 * nf.gu_row, nf.gu_row, E, pa,
                                           cnt, uo.data(), 0, kGu);
                        const float lim = g.swiglu_exp;
                        for (int t = 0; t < cnt; ++t) {
                            float* ff = S->c_ff.data() + (size_t) (b + t) * nff + r0;
                            for (int r = 0; r < kGu; ++r) {
                                const float gg = std::fmin(go[(size_t) t][r], lim);
                                const float uu = std::fmin(std::fmax(uo[(size_t) t][r], -lim), lim);
                                ff[r] = (gg / (1.f + std::exp(-gg))) * uu;
                            }
                        }
                        return;
                    }
                    thread_local std::vector<const void*> a;
                    thread_local std::vector<float*> o;
                    a.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    for (int t = 0; t < cnt; ++t) {
                        a[(size_t) t] = S->c_act.data() + (size_t) (b + t) * kA;
                        o[(size_t) t] = S->c_ff.data() + (size_t) (b + t) * nff;
                    }
                    if (iq_use(nf.gu_type, nf.gu_act, cnt)) {
                        // gate and up rows [r0, r0 + kGu) for every token of the expert, then the clamped swiglu
                        thread_local std::vector<float> gu_t;
                        thread_local std::vector<float*> go, uo;
                        gu_t.resize((size_t) 2 * cnt * kGu);
                        go.resize((size_t) cnt);
                        uo.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t) {
                            go[(size_t) t] = gu_t.data() + (size_t) t * kGu;
                            uo[(size_t) t] = gu_t.data() + (size_t) (cnt + t) * kGu;
                        }
                        kc::iq512_rows(nf.gu_type, blob + (size_t) r0 * nf.gu_row, nf.gu_row, E, a.data(), cnt, go.data(),
                                       0, kGu);
                        kc::iq512_rows(nf.gu_type, blob + Ly.gu_bytes + (size_t) r0 * nf.gu_row, nf.gu_row, E, a.data(),
                                       cnt, uo.data(), 0, kGu);
                        const float lim = g.swiglu_exp;
                        const bool clamp = lim != std::numeric_limits<float>::infinity();
                        for (int t = 0; t < cnt; ++t)
                            for (int r = 0; r < kGu; ++r) {
                                float gg = go[(size_t) t][r], uu = uo[(size_t) t][r];
                                if (clamp) {
                                    gg = std::fmin(gg, lim);
                                    uu = std::fmin(std::fmax(uu, -lim), lim);
                                }
                                o[(size_t) t][r0 + r] = (gg / (1.f + std::exp(-gg))) * uu;
                            }
                        return;
                    }
                    kc::native_gu_rows_split(nf, blob, blob + Ly.gu_bytes, a.data(), cnt, o.data(), r0, r0 + kGu,
                                             g.swiglu_exp);
                });
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    if (prefill_stopping()) return;
                    kc::native_quant_h(nf, S->c_ff.data() + (size_t) r * nff, S->c_hq.data() + (size_t) r * kH);
                });
                if (pack_h > 0) pack(false);
                // the down rows in two parts: the first part's outputs (about two thirds of the rows) go up on the copy
                // stream while the second part computes
                int j_split = ncx;
                for (int j = 0; j < ncx; ++j)
                    if (r_of[(size_t) j] >= cpu_nrows * 2 / 3) {
                        j_split = j;
                        break;
                    }
                const auto down = [&](int j0, int j1) {
                  const int nj = j1 - j0;
                  if (nj <= 0) return;
                  F->cpu_pool->run(nj * (E / kDn), [&](int job) {
                    if (prefill_stopping()) return;
                    const int j = j0 + job % nj, r0 = (job / nj) * kDn, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    thread_local std::vector<const void*> h;
                    thread_local std::vector<float*> o;
                    h.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    const uint8_t* down = cpu_set[(size_t) j].ram + Ly.down_off;
                    if (off_h[(size_t) j] != SIZE_MAX) {
                        for (int t = 0; t < cnt; ++t) o[(size_t) t] = S->out_h + (size_t) (b + t) * E + r0;
                        kc::kq_rows_packed(nf.d_type, down + (size_t) r0 * nf.d_row, nf.d_row, nff, pk_h + off_h[(size_t) j],
                                           cnt, o.data(), 0, kDn);
                        return;
                    }
                    for (int t = 0; t < cnt; ++t) {
                        h[(size_t) t] = S->c_hq.data() + (size_t) (b + t) * kH;
                        o[(size_t) t] = S->out_h + (size_t) (b + t) * E;
                    }
                    if (iq_use(nf.d_type, nf.d_act, cnt)) {   // (out[t][r] for r in [r0, r0 + kDn), as the split's)
                        kc::iq512_rows(nf.d_type, down, nf.d_row, nff, h.data(), cnt, o.data(), r0, r0 + kDn);
                        return;
                    }
                    kc::native_down_rows_split(nf, down, h.data(), cnt, o.data(), r0, r0 + kDn);
                  });
                };
                const int r_split = j_split < ncx ? r_of[(size_t) j_split] : cpu_nrows;
                down(0, j_split);
                up(0, r_split);
                down(j_split, ncx);
                up(r_split, cpu_nrows);
                if (S->stats) cpu_branch_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - cpu_begin).count();
            }
            cudaEventRecord(S->ev_out, F->copy);
            cudaStreamWaitEvent(s, S->ev_out, 0);   // (the combine reads them; the next layer's x overwrites x after)
            // (the host's time, from the plan and from its experts' start, before any wait on the copies below)
            const auto th = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double, std::milli>(th - tc).count();
            const double dl_host = std::chrono::duration<double, std::milli>(th - tp).count();
            if (balanced) {
                if (on_igpu && host_uploaded) {
                    S->executor_observation = {true, Ly.gu_type, Ly.d_type, cpu_nrows,
                                              host_execution.ready_ms, host_budget_ms, hip_ms,
                                              host_execution.ready_ms - host_execution.input_ready_ms, true,
                                              il, p0, uint64_t(S->x_tokens) * E * sizeof(float),
                                              uint64_t(cpu_nrows) * E * sizeof(float), S->request, int(T),
                                              int(executor_decision.experts.size())};
                } else {
                    // A refused start is a failed admission, not seconds of HIP
                    // execution. Keep its failure policy, but exclude the later
                    // CPU fallback from v2's measured HIP job duration.
                    S->executor_policy.observe(Ly.gu_type, Ly.d_type, cpu_nrows, dl_host, 0, host_budget_ms, false,
                        -1, executor_v2 && host_collected ? host_execution.ready_ms - host_execution.input_ready_ms : -1);
                }
            } else if (wall_cost) S->host_cost.observe(Ly.gu_type, Ly.d_type, cpu_nrows, dl_host, host_budget_ms);
            // the prestage count: the copy stream idle before the plan (the copies landed early) -> as many more as
            // that time moves; every other expert on the CPU and it still done before the copies -> fewer by the
            // difference; else (the plan balanced the two) the same
            // (not the chunk's first MoE layer: its copies had the dense layers before it too).  Measured before the next
            // layer's prestage is queued: it records the same events (ev_pstart, ev_pready) again, and read after it
            // they were not ready - the count stayed at the buffer's cap whatever the lanes did
            if (pre_n > 0 && il != next_moe(l0_)) {
                const double dl = dl_host;
                cudaEventSynchronize(S->ev_c1);
                float landed = 0.0f, pc = 0.0f, pt = 0.0f;
                if (cudaEventElapsedTime(&landed, S->ev_c0, S->ev_pready) == cudaSuccess &&
                    cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess &&
                    cudaEventElapsedTime(&pt, S->ev_pstart, S->ev_pready) == cudaSuccess) {
                    const double cm = pt / pre_n;   // (the copies ran back to back from ev_pstart)
                    if (cm > 0.2 && cm < 20.0) S->copy_ms = S->copy_ms > 0.0 ? 0.8 * S->copy_ms + 0.2 * cm : cm;
                    const double pm = S->copy_ms > 0.0 ? S->copy_ms : 1.6;
                    double nn = pre_n;
                    if (landed < -3.0f) nn = pre_n + 0.8 * (-landed) / pm;
                    else if (dl + 5.0 < pc) nn = pre_n - 0.8 * (pc - dl) / pm;
                    double& r = S->pre_rate[Ly.recr ? 0 : 1];
                    r = r > 0.0 ? 0.5 * r + 0.5 * nn / T : nn / T;
                }
            }
            prestage(next_moe(il + 1));
            S->cpu_experts += (uint64_t) ncx;
            S->cpu_rows += (uint64_t) cpu_nrows;
            S->ms_cpu += dt;
            if (S->trace) {
                S->tr[(size_t) il].dcpu = dt;
                S->tr[(size_t) il].dl = dl_host;
            }
            const bool queue_stalled = balanced && mantic::prefill::ExecutorPolicy::severe_stall(
                host_execution.ready_ms - host_execution.input_ready_ms, host_budget_ms, hip_ms);
            if (cpu_nrows >= 64 && on_igpu && hip_ms > 0.0 && !queue_stalled) {
                auto [rate, inserted] = S->hip_row_ms.try_emplace(std::make_pair(Ly.gu_type, Ly.d_type), S->row_ms_ig);
                rate->second = 0.5 * rate->second +
                               0.5 * std::max(0.002, (hip_ms - (double) ncx * S->fix_ms_ig) / (double) cpu_nrows);
            } else if (cpu_nrows >= 64 && !on_igpu)
                S->row_ms = 0.5 * S->row_ms +
                            0.5 * std::max(0.005, (dt - 2.0 * (double) ncx * F->cpu_c_ms) / (double) cpu_nrows);
            if (S->stats) {
                if (executor_on) std::fprintf(S->stats,
                    "{\"kind\":\"executor\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                    "\"mode\":\"%s\",\"gu_type\":%d,\"down_type\":%d,\"rows\":%d,\"status\":%d,"
                    "\"start_status\":%d,\"hip_submitted\":%s,\"igpu_wait_us\":%d,\"hip_job_host_ms\":%.6f,"
                    "\"cpu_fallback_rows\":%d,\"cpu_fallback_host_ms\":%.6f,"
                    "\"input_ready_ms\":%.6f,\"submit_ms\":%.6f,\"output_ready_ms\":%.6f,"
                    "\"upload_queued_ms\":%.6f,\"observed_join_ms\":%.6f,\"staging_backpressure_ms\":%.6f,"
                    "\"predicted_layer_ms\":%.6f,\"baseline_layer_ms\":%.6f,\"saved_weight_bytes\":%zu}\n",
                    (unsigned long long) S->request, dev_, il, (long long) p0,
                    mantic::prefill::executor_name(S->executor), Ly.gu_type, Ly.d_type, cpu_nrows, hip_rc,
                    host_execution.start_status, host_execution.submitted ? "true" : "false", igpu_wait_us,
                    host_execution.ready_ms - host_execution.input_ready_ms,
                    on_igpu ? 0 : cpu_nrows, on_igpu ? 0.0 : cpu_branch_ms,
                    host_execution.input_ready_ms, host_execution.submit_ms, host_execution.ready_ms,
                    host_upload_queued_ms, dl_host, staging_backpressure_ms,
                    executor_decision.predicted_ms, executor_decision.baseline_ms, executor_decision.saved_weight_bytes);
                std::fprintf(S->stats,
                    "{\"kind\":\"host_lane\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                    "\"gu_type\":%d,\"down_type\":%d,\"route_rows\":%d,\"input_rows\":%d,\"hip_rows\":%d,"
                    "\"hip_attempted\":%s,\"hip_status\":%d,\"hip_kernel\":%d,\"hip_ms\":%.6f,"
                    "\"cpu_fallback_rows\":%d,\"cpu_fallback_host_ms\":%.6f,"
                    "\"cpu_branch_host_ms\":%.6f,\"input_wait_host_ms\":%.6f,"
                    "\"route_map_wait_host_ms\":%.6f,\"async_input_wait_host_ms\":%.6f,\"late_input_wait_host_ms\":%.6f,"
                    "\"join_host_ms\":%.6f,\"completion_host_ms\":%.6f,\"host_budget_ms\":%.6f,"
                    "\"input_bytes\":%llu,\"output_bytes\":%llu}\n",
                    (unsigned long long) S->request, dev_, il, (long long) p0,
                    Ly.gu_type, Ly.d_type, cpu_nrows, S->x_tokens, on_igpu ? cpu_nrows : 0,
                    hip_attempted ? "true" : "false", hip_rc, hip_call.result.kernel, on_igpu ? hip_ms : 0.0,
                    hip_attempted && !on_igpu ? cpu_nrows : 0, hip_attempted && !on_igpu ? cpu_branch_ms : 0.0,
                    cpu_branch_ms, route_map_wait_ms + async_input_wait_ms + late_input_wait_ms,
                    route_map_wait_ms, async_input_wait_ms, late_input_wait_ms, dt, dl_host, host_budget_ms,
                    (unsigned long long) S->x_tokens * E * sizeof(float),
                    (unsigned long long) cpu_nrows * E * sizeof(float));
            }
            // the balance: when the copy stream's staged copies ended against when the host's experts did, both from
            // the plan's start (prestage copies it still owed and x's way down included)
            if (n_staged_pcie > 0) {
                const double dl = dl_host;
                cudaEventSynchronize(S->ev_c1);
                float pc = 0.0f;
                if (cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess && pc > 1.0f && dl > 1.0)
                    S->kappa = std::min(4.0, std::max(0.25, S->kappa * std::min(1.25, std::max(0.8, std::sqrt(dl / pc)))));
            }
        }
        if (prefill_cancelled(err)) return false;
        S->mark("moe_staged", s);
        dump_row("pf_shexp-" + std::to_string(il), S->ffn, E);
        flush();
        if (cpu_nrows > 0) gb::moe_combine_add(M.OUTPc, cpu_r0, cpu_r0, rows, M.pos, M.rw, T, K, E, S->ffn, s, combine_residual);
        abl_out(il, 1, S->ffn, T, E, s);   // (the whole FFN: shared + routed + the CPU lane's rows)
        S->mark("combine", s);
        if (S->stats) {
            std::fprintf(S->stats,
                "{\"kind\":\"experts\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,\"tokens\":%d,\"gu_type\":%d,\"down_type\":%d,\"fp16_experts\":%llu,\"fp16_rows\":%llu,\"native_experts\":%llu,\"native_rows\":%llu,\"mmq_dispatch_experts\":%llu,\"mmq_dispatch_rows\":%llu,\"cpu_rows\":%llu,\"hip_rows\":%llu,\"hip_fallbacks\":%llu,\"expert_row_counts\":[",
                (unsigned long long) S->request, dev_, il, (long long) p0, T, Ly.gu_type, Ly.d_type,
                (unsigned long long) S->dq_experts, (unsigned long long) S->dq_rows,
                (unsigned long long) S->native_experts, (unsigned long long) S->native_rows,
                (unsigned long long) S->mmq_experts, (unsigned long long) S->mmq_rows,
                (unsigned long long) S->host_rows, (unsigned long long) S->hip_rows,
                (unsigned long long) S->hip_fallbacks);
            for (int e = 0; e < NE; ++e) std::fprintf(S->stats, "%s%d", e ? "," : "", std::abs(S->h_counts[e]));
            std::fprintf(S->stats, "],\"disk_wait_host_ms\":%.6f}\n", S->ms_disk - disk_wait_start);
            if (S->split_gu_experts || S->split_down_experts)
                std::fprintf(S->stats,
                    "{\"kind\":\"split_projection\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"position\":%lld,"
                    "\"gu_mmq_experts\":%llu,\"gu_mmq_rows\":%llu,\"down_mmq_experts\":%llu,\"down_mmq_rows\":%llu}\n",
                    (unsigned long long) S->request, dev_, il, (long long) p0,
                    (unsigned long long) S->split_gu_experts, (unsigned long long) S->split_gu_rows,
                    (unsigned long long) S->split_down_experts, (unsigned long long) S->split_down_rows);
        }
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].end, s);
        dump_row("ffn_out-" + std::to_string(il), S->ffn, E);
    }
    // the last layer's write half: R = post x ffn + comb . R (qwen35moe's plain residual has none: the NextN rows below
    // add the last FFN themselves - this update, run with the hyper-connections' unset post / comb, broke R and with it
    // every prompt position's draft cache, so the drafter's confidences stayed under its threshold after a prompt)
    if (!tail_skip && !g.qwen35() && kv_cut < 0) {
        gb::hc_update(S->ffn, S->R, S->post, S->comb, nullptr, T, E, s);
        S->mark("hc", s);
        if (dsp_ != nullptr) {   // DSpark: the chunk's last rows into its context
            dspark_capture_rows(l1_ - 1, S->R, T, s);
            const int n = std::min(T, 128);
            if (!dspark_commit(p0 + T - n, n, true, s)) {
                err = "dspark: the prompt's context commit";
                return false;
            }
            if (S->stats) S->mark("dspark_prompt_commit", s);
        }
    }
    S->collect();
    if (S->trace) {
        cudaStreamSynchronize(s);
        cudaStreamSynchronize(F->copy);
        const auto el = [](cudaEvent_t a, cudaEvent_t b) {
            float v = 0.0f;
            return cudaEventElapsedTime(&v, a, b) == cudaSuccess ? (double) v : -1.0;
        };
        std::fprintf(stderr, "glm prefill trace CUDA%d, a chunk of %d tokens (ms; plan = the routing known, the lanes "
                             "from there):\n", dev_, T);
        for (int il = l0_; il < l1_; ++il) {
            const auto& t = S->tr[(size_t) il];
            if (!t.on) continue;
            std::fprintf(stderr, "  layer %2d: start->plan %6.1f | prestage %3d, %3d left at plan, landed plan%+7.1f | copies "
                                 "%3d end plan+%6.1f | cpu %3d experts %5d rows end plan+%6.1f (compute %6.1f) | layer "
                                 "end plan+%6.1f\n",
                         il, el(t.start, t.plan), t.pre_n, t.pre_left, t.pre_n > 0 ? el(t.plan, t.pre) : 0.0, t.grp,
                         el(t.plan, t.c1), t.ncpu, t.crows, t.dl, t.dcpu, el(t.plan, t.end));
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm prefill: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Ds41Model::dump_state(const std::string& path) {
    int half = 0;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get(), ++half) {
        cudaSetDevice(m->dev_);
        cudaDeviceSynchronize();
        std::vector<float> buf(m->state_bytes_ / sizeof(float));
        if (cudaMemcpy(buf.data(), m->state_, buf.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        const std::string base = path + "." + std::to_string(half);
        FILE* f = std::fopen((base + ".bin").c_str(), "wb");
        if (f == nullptr) return false;
        std::fwrite(buf.data(), sizeof(float), buf.size(), f);
        std::fclose(f);
        FILE* t = std::fopen((base + ".txt").c_str(), "w");
        if (t == nullptr) return false;
        std::fprintf(t, "max_ctx %lld pos %lld\n", (long long) m->max_ctx_, (long long) m->pos_);
        for (int il = m->l0_; il < m->l1_; ++il)
            std::fprintf(t, "%d %lld %lld %lld %lld %lld %lld\n", il, (long long) m->kda_S_[(size_t) il],
                         (long long) m->kda_conv_[(size_t) il], (long long) m->dsa_lat_[(size_t) il],
                         (long long) m->dsa_ik_[(size_t) il], (long long) m->dsa_ig_[(size_t) il],
                         (long long) m->dsa_pool_[(size_t) il]);
        std::fclose(t);
    }
    cudaSetDevice(dev_);
    return true;
}

// ---------------------------------------------------------------- the prompt
bool Ds41Model::prefill(const std::vector<int32_t>& tokens, std::string& err, int32_t next_token) {
    err.clear();
    // Every pipeline part observes the same request predicate. Clear pointers
    // after all part threads and stream drains finish, including early returns.
    struct StopScope {
        Ds41Model* root;
        ~StopScope() {
            for (auto* m = root; m; m = m->split_next_.get()) {
                m->pf_stop_ = nullptr;
            }
            root->dsv41_prefix_resume_ = PrefixCheckpoint{};
        }
    } stop_scope{this};
    for (auto* m = this; m; m = m->split_next_.get()) m->pf_stop_ = &prefill_should_stop;
    if (prefill_cancelled(err)) return false;
    prefill_next_ = next_token;
    if (fast_ == nullptr || tokens.empty()) return false;
    dspark_settle();
    for (Ds41Model *m = this; m != nullptr; m = m->split_next_.get())
        if (m->pf_ == nullptr || m->fast_ == nullptr)
            return false;
    // image rows (prefill_image_row): this path is the only one that reads them, so a part with one is taken
    // whatever its length - and only where every MoE layer has the image router bias
    const bool images = std::any_of(tokens.begin(), tokens.end(), [](int32_t t) { return t < 0; });
    if (images && (!image_bias() || !prefill_image_row)) {
        err = image_bias() ? "deepseek41: the prompt has image rows but none were given"
                           : "deepseek41: the prompt has image rows, and this pack has no image router bias "
                             "(exp_probs_b_vl.f32)";
        return false;
    }
    if (images && prefill_logits) { err = "deepseek41: prefill logits take no image rows"; return false; }
    pf_->img_on = false;
    // a handful of tokens costs less through the token path (the batched path streams every expert they touch)
    int64_t min_n = 32;
    if (const char* mn = getenv("MANTIC_PREFILL_MIN")) min_n = std::max<int64_t>(1, std::atoll(mn));
    if (!prefill_logits && !images && (int64_t) tokens.size() < min_n) return false;
    // (the sequence's extent holds the prompt's rows: before the pool is lent, nothing is queued yet)
    if (!seq_ensure(pos_ + (int64_t) tokens.size() + 1, err)) return false;
    if (prefill_logits && (!g_.v41 || split_next_ || l0_ != 0 || l1_ != g_.n_layers)) {
        err = "prefill logits requires single-device DeepSeek V4.1"; return false;
    }
    const auto request_start = std::chrono::steady_clock::now();
    static const uint64_t executor_max_tokens = [] {
        const char* value = std::getenv("MANTIC_PREFILL_EXECUTOR_MAX_TOKENS");
        return value ? uint64_t(std::max<int64_t>(0, std::atoll(value))) : uint64_t(0);
    }();
    static const uint64_t executor_cooldown_max_ms = [] {
        const char* value = std::getenv("MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS");
        return value ? uint64_t(std::clamp<int64_t>(std::atoll(value), 0, 3600000)) : uint64_t(0);
    }();
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_->phase_aware) m->fast_->phase_policy.begin_prefill();
        ++m->pf_->request;
        m->pf_->executor_copy_h2d = m->pf_->executor_copy_d2d = 0;
        m->pf_->executor_copy_failed = false;
        m->pf_->host_cost.begin_request();
        m->pf_->executor_policy.begin_request(
            m->pf_->executor == mantic::prefill::ExecutorMode::balanced_v2 ? m->pf_->executor_reserved_rows > 0 :
                mantic::prefill::executor_prompt_allowed(tokens.size(), executor_max_tokens),
            std::chrono::duration<double, std::milli>(request_start.time_since_epoch()).count(),
            double(executor_cooldown_max_ms), executor_max_tokens != 0 &&
                !mantic::prefill::executor_prompt_allowed(tokens.size(), executor_max_tokens));
    }
    // the chunk for this prompt: no bigger than it needs (rounded up to 64), so it borrows only that much; a prompt
    // longer than the largest chunk is cut into EQUAL chunks (the parts of a split pipeline chunks)
    // (... and no bigger than the pool's tail can lend as it is backed now: prefill_fit_now)
    int Tmax = prefill_chunk();
    for (Ds41Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) Tmax = std::min(Tmax, m->pf_->T);
    if (Tmax <= 0) {
        err = "glm prefill: the expert pool's tail can lend no prompt chunk";
        return false;
    }
    const int64_t nn = (int64_t) tokens.size(), nchunks = (nn + Tmax - 1) / Tmax;
    // one GPU has no pipeline to balance: full chunks and the remainder last - every chunk stages nearly every expert,
    // so 8449 tokens as 8192 + 257 cost about one chunk's experts, as two equal 4225s about two (240 -> ~300 tok/s)
    const bool prefix_resume = dsv41_prefix_resume_.position >= 0;
    // (a checkpoint goes on in its own chunk - the cold prompt's geometry - which the tail must still be able to lend)
    if (prefix_resume && (dsv41_prefix_resume_.position != pos_ || dsv41_prefix_resume_.chunk > Tmax ||
                          nn < dsv41_prefix_resume_.rebuild_tail || split_next_)) {
        err = "deepseek41: incompatible prefix prefill geometry"; return false;
    }
    // A restored prefix must use the cold prompt's arena/sub-batch geometry even when its remaining
    // suffix is small. Shrinking Trun here can change GEMM/reduction shapes and the resulting logits.
    const int Trun = prefix_resume ? dsv41_prefix_resume_.chunk : split_next_ == nullptr ? (int) std::min<int64_t>(Tmax, (nn + 63) / 64 * 64)
                                            : (int) std::min<int64_t>(Tmax, ((nn + nchunks - 1) / nchunks + 63) / 64 * 64);
    bool ok = true;
    double pool_lend_ms = 0, run_ms = 0, pool_return_ms = 0;
    engram_detail::HostTimer<> lend_timer(pf_->stats ? &pool_lend_ms : nullptr);
    progress_at("the prompt: lending the expert pool's tail");   // (the serve watchdog's stages, issue #40)
    if (prefill_phase) prefill_phase("pool_lend");
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        m->prefill_carve(Trun);
        if (prefill_cancelled(err)) { ok = false; break; }
        if (!m->prefill_lend(err)) { ok = false; break; }
    }
    lend_timer.finish();
    if (prefill_phase) prefill_phase("compute");
    // MANTIC_STALL_TEST=<s> (a test of the serve watchdog): every batched prompt stops here for s seconds
    static const int stall_test = [] {
        const char* v = getenv("MANTIC_STALL_TEST");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    if (ok && stall_test > 0) {
        progress_at("the prompt: MANTIC_STALL_TEST's pause");
        for (int i = 0; i < stall_test * 100; ++i) {
            if (prefill_cancelled(err)) { ok = false; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    if (ok) {
        engram_detail::HostTimer<> run_timer(pf_->stats ? &run_ms : nullptr);
        ok = prefill_run(tokens, err);
    }
    engram_detail::HostTimer<> return_timer(pf_->stats ? &pool_return_ms : nullptr);
    if (prefill_phase) prefill_phase("pool_return");
    progress_at("the prompt: returning the expert pool's tail");
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        std::string return_err;
        if (!m->prefill_return(return_err)) {
            if (ok) err = return_err;
            ok = false;
        }
    }
    cudaSetDevice(dev_);
    return_timer.finish();
    if (pf_->executor == mantic::prefill::ExecutorMode::balanced || pf_->executor == mantic::prefill::ExecutorMode::balanced_v2) {
        // Existing policy observations only: no extra GPU events or barriers.
        if (pf_->executor == mantic::prefill::ExecutorMode::balanced_v2 && pf_->stats)
            std::fprintf(pf_->stats,
                "{\"kind\":\"executor_transfers\",\"request\":%llu,\"device\":%d,\"layer\":-1,\"position\":0,"
                "\"enqueued_h2d_weight_bytes\":%llu,\"enqueued_d2d_weight_bytes\":%llu,\"copy_bytes_per_ms\":%.6f,\"ok\":%s}\n",
                (unsigned long long) pf_->request, dev_, (unsigned long long) pf_->executor_copy_h2d,
                (unsigned long long) pf_->executor_copy_d2d, pf_->executor_transfer.bytes_ms, ok ? "true" : "false");
        const auto& policy = pf_->executor_policy;
        const auto& counters = policy.request_stats();
        std::fprintf(stderr, "glm executor: request=%llu jobs=%llu rows=%llu stalls=%llu max_job_ms=%.3f "
                     "elapsed_recovery=%d cooldown_requests=%u ok=%d\n",
                     (unsigned long long) pf_->request, (unsigned long long) counters.observed_jobs,
                     (unsigned long long) counters.rows, (unsigned long long) counters.stalls,
                     counters.max_job_ms, int(counters.elapsed_recovery), policy.cooldown_requests(), int(ok));
    }
    if (pf_->stats) {
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - request_start).count();
        std::fprintf(pf_->stats,
            "{\"kind\":\"prefill\",\"request\":%llu,\"device\":%d,\"tokens\":%zu,\"capacity\":%lld,\"chunk\":%d,\"mixer_sub\":%d,\"shared_sub\":%d,\"borrow_bytes\":%zu,\"reserved_borrow_bytes\":%zu,\"wall_ms\":%.6f,\"pool_lend_host_ms\":%.6f,\"run_host_ms\":%.6f,\"pool_return_host_ms\":%.6f,"
            "\"disk_queued_total\":%llu,\"disk_staged_total\":%llu,\"disk_wait_total_ms\":%.3f,\"ok\":%s}\n",
            (unsigned long long) pf_->request, dev_, tokens.size(), (long long) max_ctx_, pf_->T_bound,
            pf_->sub, pf_->sh_sub(), pf_->need, pf_->borrow_bytes, wall_ms, pool_lend_ms, run_ms, pool_return_ms,
            (unsigned long long) pf_->disk_issued, (unsigned long long) pf_->staged_disk, pf_->ms_disk,
            ok ? "true" : "false");
        std::fflush(pf_->stats);
    }
    if (ok) for (Ds41Model* m = this; m; m = m->split_next_.get()) {
        if (m->fast_->phase_aware) {
            std::lock_guard<std::mutex> lock(m->fast_->mu);
            m->fast_->phase_policy.commit(m->fast_->cnt);
        }
    }
    return ok;
}

bool Ds41Model::prefill_run(const std::vector<int32_t>& tokens, std::string& err) {
    const Ds41Geometry& g = g_;
    const int64_t n = (int64_t) tokens.size();
    if (pos_ + n > max_ctx_) {
        err = "glm prefill: the prompt (" + std::to_string(pos_ + n) + " positions) exceeds the context (" +
              std::to_string(max_ctx_) + ")";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm prefill: no embedding dequantizer";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int E = g.n_embd;
    const size_t row_b = ggml_row_size((ggml_type) pack_emb_type_, E);
    int Tc = pf_->T_bound;
    for (Ds41Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) Tc = std::min(Tc, m->pf_->T_bound);
    const int64_t pos_start = pos_;
    const bool prefix_resume = dsv41_prefix_resume_.position >= 0;
    const int64_t planned_n = prefix_resume ? pos_start + n : n;
    // a long deepseek41 prompt's skip: the layers from the first compress-ratio-1 layer on (V4.1: 20-39) read the
    // earlier positions only through that layer's compressed KV and index keys (they own none), and each looks back
    // one window (n_swa - 1 positions) more than the layer before - so only the last keep = (n_layers - yl) (n_swa - 1)
    // + n_swa rows need them for the prompt's last row and the window rings the decode reads (exact up to the
    // experts' summing order).  The rows before the cut stop at layer yl's attention (pf_kv_cut_).  One device, the
    // whole trunk; MANTIC_PROMPT_SKIP=0: off
    int yl = -1;
    int64_t cut = 0;
    static const bool skip_on = [] { const char* v = getenv("MANTIC_PROMPT_SKIP"); return v == nullptr || std::atoi(v) != 0; }();
    // Short prompts can lose more to an extra chunk than they save by pruning.
    // Keep the existing default until the deployment's crossover is measured.
    static const int64_t skip_min = [] {
        const char* v = getenv("MANTIC_PROMPT_SKIP_MIN");
        return v ? std::max<int64_t>(0, std::atoll(v)) : 0;
    }();
    int64_t rebuild_tail = 0;
    if (skip_on && planned_n >= skip_min && !prefill_logits && g.v41 && split_next_ == nullptr && l0_ == 0 &&
        l1_ == g.n_layers) {
        for (int il = 0; il < g.n_layers && yl < 0; ++il)
            if (g.ratio(il) == 1) yl = il;
        bool ok = yl > 0 && g.kv_src[(size_t) yl];
        for (int il = yl + 1; ok && il < g.n_layers; ++il) ok = g.ratio(il) == 1 && !g.kv_src[(size_t) il];
        const int64_t keep = (int64_t) (g.n_layers - yl) * (g.n_swa - 1) + g.n_swa;
        if (ok && planned_n - keep >= 1024) { cut = planned_n - keep; rebuild_tail = keep; }
    }
    if (prefix_resume) {
        if (cut < pos_start || yl != dsv41_prefix_resume_.skip_layer ||
            rebuild_tail != dsv41_prefix_resume_.rebuild_tail || Tc != dsv41_prefix_resume_.chunk ||
            pos_start % Tc) {
            err = "deepseek41: partial checkpoint cannot rebuild this prompt"; return false;
        }
        cut -= pos_start; // Execute the suffix of the absolute cold-prompt plan, not a newly split prompt.
    }
    // the chunks' starts (every Tc rows; with a cut, the chunks before it end at it)
    std::vector<int64_t> cs;
    for (int64_t x = 0; x < cut; x += Tc) cs.push_back(x);
    for (int64_t x = cut; x < n; x += Tc) cs.push_back(x);
    cs.push_back(n);
    static const bool join_cut_enabled = [] {
        const char* value = std::getenv("MANTIC_DS41_PREFILL_JOIN_CUT");
        return value && std::strcmp(value, "1") == 0;
    }();
    bool join_eligible = join_cut_enabled && cut > 0 && !prefix_resume && pf_->has_dsa && g.v41 &&
                         split_next_ == nullptr && !prefill_logits && g.hash_layers < yl;
    // Engram's host map is built for the physical chunk. Current DS4.1's two
    // Engram layers precede the trim; a future layout with a later one falls back.
    for (int il = std::max(0, yl); join_eligible && il < l1_; ++il)
        if (fast_->L[size_t(il)].eng >= 0) join_eligible = false;
    static const bool trim_tail_enabled = [] {
        const char* value = std::getenv("MANTIC_DS41_PREFILL_TRIM_TAIL");
        return value && std::strcmp(value, "1") == 0;
    }();
    const char* seam = getenv("MANTIC_PF_CB_DIR") ? getenv("MANTIC_PF_CB_DIR") : getenv("MANTIC_CB_DIR");
    bool trim_eligible = trim_tail_enabled && !prefix_resume && g.v41 && g.n_layers == 40 && g.n_swa == 128 &&
                         l0_ == 0 && l1_ == g.n_layers && split_next_ == nullptr && pf_->has_dsa && !prefill_logits &&
                         (!seam || !seam[0]) && g.hash_layers < 20;
    // Recheck the exact KV-sharing suffix even when PROMPT_SKIP=0 or a cached
    // suffix is too short to produce a physical cut. TRIM_TAIL is independent.
    for (int il = 0; trim_eligible && il < g.n_layers; ++il) {
        if (il < 20 && g.ratio(il) == 1) trim_eligible = false;
        if (il == 20 && (g.ratio(il) != 1 || !g.kv_src[size_t(il)])) trim_eligible = false;
        if (il > 20 && (g.ratio(il) != 1 || g.kv_src[size_t(il)])) trim_eligible = false;
        if (il >= 20 && fast_->L[size_t(il)].eng >= 0) trim_eligible = false;
    }
    const auto joined = mantic::prefill::join_cut_plan(n, cut, Tc, join_eligible);
    if (!mantic::prefill::trim_tail_for_join(trim_eligible, join_cut_enabled, cut, bool(joined))) {
        if (trim_eligible && pf_->stats) std::fprintf(pf_->stats,
            "{\"kind\":\"tail_trim_fallback\",\"request\":%llu,\"device\":%d,"
            "\"position\":%lld,\"rows\":%lld,\"cut\":%lld,\"capacity\":%d,"
            "\"reason\":\"unjoined_prefix\"}\n",
            (unsigned long long) pf_->request, dev_, (long long) pos_start, (long long) n,
            (long long) cut, Tc);
        trim_eligible = false;
    }
    if (joined) cs.erase(std::find(cs.begin(), cs.end(), cut));
    const int nc = (int) cs.size() - 1;
    const auto chunk_len = [&](int c) { return (int) (cs[(size_t) c + 1] - cs[(size_t) c]); };
    // Planned geometry, not proof that a cancelled/failed request ran every
    // chunk. The final prefill.ok record determines successful coverage.
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        PrefillState* S = m->pf_;
        if (!S->stats) continue;
        for (int c = 0; c < nc; ++c)
            std::fprintf(S->stats,
                "{\"kind\":\"chunk\",\"request\":%llu,\"device\":%d,\"layer\":-1,\"position\":%lld,\"rows\":%d,"
                "\"chunk_index\":%d,\"chunk_count\":%d,\"request_position\":%lld,\"request_rows\":%lld,"
                "\"skip_cut\":%lld,\"skip_cut_position\":%lld,\"skip_layer\":%d,\"kv_only\":%s,"
                "\"join_cut\":%s,\"join_prefix_rows\":%d,\"trim_tail\":%s,\"mixer_sub\":%d,\"shared_sub\":%d,\"borrow_bytes\":%zu,\"planned\":true}\n",
                (unsigned long long) S->request, m->dev_, (long long) (pos_start + cs[(size_t) c]), chunk_len(c),
                c, nc, (long long) pos_start, (long long) n, (long long) cut, (long long) (pos_start + cut),
                cut > 0 ? yl : -1, cs[(size_t) c + 1] <= cut ? "true" : "false",
                joined && cs[size_t(c)] == joined.start ? "true" : "false",
                joined && cs[size_t(c)] == joined.start ? joined.prefix_rows : 0,
                trim_eligible && cs[size_t(c) + 1] > cut ? "true" : "false", S->sub, S->sh_sub(),
                S->borrow_bytes);
    }
    if (cut > 0 && getenv("MANTIC_PREFILL_VERBOSE") != nullptr)
        std::fprintf(stderr, "glm prefill: prompt skip - %lld of %lld rows stop at layer %d's attention\n",
                     (long long) cut, (long long) n, yl);
    // chunk c's embedding rows into this half's R (host-dequantized from the shard mapping)
    const auto embed = [&](int c) -> bool {
        PrefillState* S = pf_;
        const int T = chunk_len(c);
        const int64_t i = cs[(size_t) c];
        if (!fast::cuda_ok(cudaStreamSynchronize(fast_->cs), "glm prompt embedding", err)) return false;
        // the rows by the disk workers' threads (a 32K chunk's rows took ~100 ms on one thread, the GPU idle);
        // MANTIC_PREFILL_EMB_PAR=0: one thread
        static const bool emb_par = [] { const char* v = getenv("MANTIC_PREFILL_EMB_PAR"); return v == nullptr || std::atoi(v) != 0; }();
        // (an image row - a negative id - takes the picture's row instead: prefill_image_row)
        std::atomic<int64_t> no_image_row{-1};
        const auto row = [&](int t) {
            const int32_t id = tokens[(size_t) (i + t)];
            float* dst = S->emb_h + (size_t) t * E;
            if (id < 0) {
                const float* src = prefill_image_row ? prefill_image_row(pos_start + i + t) : nullptr;
                if (src != nullptr) std::memcpy(dst, src, (size_t) E * sizeof(float));
                else no_image_row.store(pos_start + i + t);
                return;
            }
            tt->to_float(pack_emb_src_ + (size_t) id * row_b, dst, E);
        };
        if (emb_par && fast_->workers != nullptr && T >= 256) {
            const int nj = 8;
            fast_->workers->run(nj, [&](int job) { for (int t = job; t < T; t += nj) row(t); });
        } else {
            for (int t = 0; t < T; ++t) row(t);
        }
        if (no_image_row.load() >= 0) {
            err = "deepseek41: no image row for position " + std::to_string((long long) no_image_row.load());
            return false;
        }
        // the chunk's image flags: the router reads them only when the chunk has one (a text chunk routes as before)
        S->img_on = false;
        if (S->img_d != nullptr) {
            S->img_h.assign((size_t) T, 0);
            for (int t = 0; t < T; ++t)
                if (tokens[(size_t) (i + t)] < 0) { S->img_h[(size_t) t] = 1; S->img_on = true; }
            if (S->img_on)   // (pageable source: the copy is staged before the call returns)
                cudaMemcpyAsync(S->img_d, S->img_h.data(), (size_t) T, cudaMemcpyHostToDevice, fast_->cs);
        }
        // the embedding lands in x (free until the first layer's gates write it) and fans out to the 4 streams
        cudaMemcpyAsync(S->x, S->emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, fast_->cs);
        if (S->toks_d != nullptr)   // (pageable source: the copy completes before the call returns)
            cudaMemcpyAsync(S->toks_d, tokens.data() + i, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, fast_->cs);
        abl_res(S->x, T, E, fast_->cs);
        gb::embed_rows(S->x, S->R, T, E, fast_->cs);
        { S->toks_h.assign(tokens.begin() + i, tokens.begin() + i + T); }
        return true;
    };
    // a later part's copy of the chunk's token ids (deepseek4's hash-routed layers read them; embed() fills only the
    // first part's): on its own stream, before its layers.  (A split whose later part starts below hash_layers routed
    // those layers by whatever its buffer held.)
    const auto toks_to = [&](Ds41Model* m, int c) {
        if (m->pf_ == nullptr || m->pf_->toks_d == nullptr) return;
        cudaMemcpyAsync(m->pf_->toks_d, tokens.data() + cs[(size_t) c], (size_t) chunk_len(c) * sizeof(int),
                        cudaMemcpyHostToDevice, m->fast_->cs);
    };
    std::vector<Ds41Model*> parts;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) parts.push_back(m);
    const int np = (int) parts.size();
    const bool pipelined = np > 1 && nc > 1 && getenv("MANTIC_PREFILL_SERIAL") == nullptr;
    bool cancelled = false;
    if (!pipelined) {
        // one half after the other, chunk by chunk
        for (int c = 0; c < nc; ++c) {
            const int T = chunk_len(c);
            if (prefill_cancelled(err)) return false;
            const int64_t p0 = pos_start + cs[(size_t) c];
            if (prefill_logits)
                std::fprintf(stderr, "LOGPOS prefill chunk: position %lld length %d\n", (long long) p0, T);
            cudaSetDevice(dev_);
            if (!embed(c)) return false;

            pf_kv_cut_ = cs[(size_t) c + 1] <= cut ? yl : -1;
            const bool join_this = joined && cs[size_t(c)] == joined.start;
            const bool half_ok = prefill_half(p0, T, err, join_this ? joined.prefix_rows : 0, join_this ? yl : -1,
                                              trim_eligible && pf_kv_cut_ < 0);
            pf_kv_cut_ = -1;
            if (!half_ok) return false;
            Ds41Model* prev = this;
            for (Ds41Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) {
                PrefillState* SP = prev->pf_;
                const size_t hop = (size_t) T * 4 * E * sizeof(float);
                cudaSetDevice(prev->dev_);
                cudaMemcpyAsync(SP->hop_h, SP->R, hop, cudaMemcpyDeviceToHost, prev->fast_->cs);
                cudaEventRecord(SP->ev_hop, prev->fast_->cs);
                cudaSetDevice(m->dev_);
                cudaStreamWaitEvent(m->fast_->cs, SP->ev_hop, 0);
                cudaMemcpyAsync(m->pf_->R, SP->hop_h, hop, cudaMemcpyHostToDevice, m->fast_->cs);
                m->pos_ = p0;
                toks_to(m, c);

                if (!m->prefill_half(p0, T, err))
                    return false;
                prev = m;
            }
            if (prefill_logits) {
                namespace d41 = mantic::kernels::dsv41;
                namespace gf = mantic::kernels::fast;
                const WSlot& ow = ws_map_.at("output.weight");
                std::vector<float> logits((size_t) g.n_vocab);
                for (int t = 0; t < T; ++t) {
                    d41::head_prep(pf_->R + (size_t) t * 4 * E, pf_->pre2 + (size_t) t * 4,
                                   w_.at("output_norm.weight"), g.norm_eps, E,
                                   fast_->head_x, fast_->head_xq, fast_->cs);
                    gf::MvJob job = {ow.q, fast_->head_xq, fast_->head_x, sc_ + sc_logits, nullptr,
                                     1.0f, ow.type, E, g.n_vocab};
                    if (ow.type == 0) job.w = ow.f32;
                    if (!gf::mv(&job, 1, fast_->cs) ||
                        !fast::cuda_ok(cudaMemcpyAsync(logits.data(), sc_ + sc_logits,
                            logits.size() * sizeof(float), cudaMemcpyDeviceToHost, fast_->cs),
                            "prefill logits copy", err) ||
                        !fast::cuda_ok(cudaStreamSynchronize(fast_->cs), "prefill logits", err)) {
                        if (err.empty()) err = "prefill output head failed";
                        return false;
                    }
                    if (!prefill_logits(p0 + t, logits, err)) return false;
                }
            }
            pos_ = p0 + T;
            for (Ds41Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) m->pos_ = pos_;
            ++pf_->chunks;
            // Only complete canonical chunks have the same preceding GEMM shapes in another cold
            // prompt. The prompt-dependent partial chunk at cut is deliberately not checkpointed.
            if ((pos_start == 0 || prefix_resume) && cut > 0 && cs[(size_t) c + 1] <= cut &&
                T == Tc && Tc == prefill_chunk() && pos_ % Tc == 0 && prefill_prefix_checkpoint && !prefill_stopping())
                prefill_prefix_checkpoint(PrefixCheckpoint{pos_, rebuild_tail, Tc, yl});
            if (prefill_cancelled(err) ||
                (prefill_progress && c + 1 < nc && !prefill_progress(pos_ - pos_start, n))) {
                cancelled = true;
                break;
            }
        }
    } else {
        // THE PIPELINE: part k reads chunk c while part k - 1 reads chunk c + 1 - the residual rows cross each
        // boundary through the earlier part's two pinned host slots (slot c & 1 is free again once the next part has
        // copied chunk c - 2 in).  This thread runs the first part, one thread each the later ones.
        std::mutex mu;
        std::condition_variable cv;
        // produced[k]: chunks part k has put in its slots; consumed[k]: chunks part k + 1 has copied out of them
        std::vector<int> produced((size_t) np, 0), consumed((size_t) np, 0);
        bool stop = false;
        std::string stage_err;
        const size_t slot = (size_t) Tc * 4 * E;
        const auto fail = [&](std::string e) {
            std::lock_guard<std::mutex> lk(mu);
            if (stage_err.empty()) stage_err = std::move(e);
            stop = true;
            cv.notify_all();
        };
        // part k has read chunk c: its rows into its slot for part k + 1
        const auto hand_on = [&](int k, int c, int T) -> bool {
            Ds41Model* m = parts[(size_t) k];
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return consumed[(size_t) k] >= c - 1 || stop; });
                if (stop) return false;
            }
            cudaMemcpyAsync(m->pf_->hop_h + (size_t) (c & 1) * slot, m->pf_->R, (size_t) T * 4 * E * sizeof(float),
                            cudaMemcpyDeviceToHost, m->fast_->cs);
            std::string e;
            if (!fast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop out", e)) {
                fail(e);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                produced[(size_t) k] = c + 1;
            }
            cv.notify_all();
            return true;
        };
        std::vector<std::thread> later;
        for (int k = 1; k < np; ++k)
            later.emplace_back([&, k] {
                Ds41Model* m = parts[(size_t) k];
                const Ds41Model* up = parts[(size_t) k - 1];
                cudaSetDevice(m->dev_);
                for (int c = 0; c < nc; ++c) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return produced[(size_t) k - 1] > c || stop; });
                        if (stop) return;
                    }
                    const int T = chunk_len(c);
                    const int64_t p0 = pos_start + cs[(size_t) c];
                    cudaMemcpyAsync(m->pf_->R, up->pf_->hop_h + (size_t) (c & 1) * slot,
                                    (size_t) T * 4 * E * sizeof(float), cudaMemcpyHostToDevice, m->fast_->cs);
                    std::string e2;
                    if (!fast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop in", e2)) {
                        fail(e2);
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        consumed[(size_t) k - 1] = c + 1;
                    }
                    cv.notify_all();
                    m->pos_ = p0;
                    toks_to(m, c);

                    if (!m->prefill_half(p0, T, e2)) {
                        fail(e2.empty() ? "glm prefill: part " + std::to_string(k) + " failed" : e2);
                        return;
                    }
                    if (k + 1 < np) {
                        if (!hand_on(k, c, T)) return;
                        continue;
                    }
                    if (!fast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt pipeline", e2)) {
                        fail(e2);
                        return;
                    }
                    if (prefill_progress && c + 1 < nc &&
                        !prefill_progress(cs[(size_t) c + 1], n)) {
                        fail("cancelled");
                        return;
                    }
                }
            });
        cudaSetDevice(dev_);
        for (int c = 0; c < nc; ++c) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) break;
            }
            const int T = chunk_len(c);
            const int64_t p0 = pos_start + cs[(size_t) c];
            if (!embed(c)) { fail(err); break; }
            std::string e1;
            if (!prefill_half(p0, T, e1)) {
                fail(e1.empty() ? "glm prefill: the head half failed" : e1);
                break;
            }
            if (!hand_on(0, c, T)) break;
            ++pf_->chunks;
        }
        for (auto& t : later) t.join();
        if (stop) {
            if (stage_err == "cancelled") {
                cancelled = true;
            } else {
                err = stage_err;
                return false;
            }
        }
        pos_ = pos_start + n;
        for (Ds41Model* m : parts) m->pos_ = pos_;
    }
    if (cancelled) {
        err = "cancelled";
        return false;
    }
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!fast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prefill compute", err) ||
            !fast::cuda_ok(cudaStreamSynchronize(m->fast_->copy), "glm prefill copies", err)) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    if (gb::launch_errors() > 0 || mantic::kernels::fast::launch_errors() > 0) {
        err = "glm prefill: " + std::to_string(gb::launch_errors() + mantic::kernels::fast::launch_errors()) +
              " kernel launch(es) failed (see stderr)";
        return false;
    }
    cudaSetDevice(dev_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pf_->ms += ms;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) m->pf_->tokens += n;
    static const bool verbose = getenv("MANTIC_PREFILL_VERBOSE") != nullptr;
    if (verbose) {
        uint64_t sr = 0, sv = 0, sd = 0, rr = 0, rs = 0, ce = 0, cr = 0, pi = 0, ph = 0, pr = 0, ige = 0, igr = 0;
        double plan = 0, mc = 0;
        for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
            sr += m->pf_->staged_ram;
            sv += m->pf_->staged_vram;
            ce += m->pf_->cpu_experts;
            cr += m->pf_->cpu_rows;
            mc += m->pf_->ms_cpu;
            sd += m->pf_->staged_disk;
            rr += m->pf_->rows_resident;
            rs += m->pf_->rows_staged;
            plan += m->pf_->ms_plan;
            pi += m->pf_->pre_issued;
            ph += m->pf_->pre_hit;
            pr += m->pf_->pre_rows;
            ige += m->pf_->ig_experts;
            igr += m->pf_->ig_rows;
        }
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s) | staged experts: %llu vram, %llu "
                             "ram, %llu disk, %llu on the host (%llu rows, %.0f ms; %llu experts / %llu rows of them on the iGPU, %.4f ms a "
                             "row; split kappa %.2f, %.3f ms a CPU row), %llu prestaged "
                             "(%llu routed, %llu rows) | rows resident %.1f%% | plan %.1f ms (cumulative)\n",
                     (long long) n, ms, ms / (double) n, 1000.0 * (double) n / ms, (unsigned long long) sv,
                     (unsigned long long) sr, (unsigned long long) sd, (unsigned long long) ce, (unsigned long long) cr, mc,
                     (unsigned long long) ige, (unsigned long long) igr, pf_->row_ms_ig, pf_->kappa,
                     pf_->row_ms, (unsigned long long) pi, (unsigned long long) ph, (unsigned long long) pr,
                     100.0 * (double) rr / (double) std::max<uint64_t>(1, rr + rs), plan);
    }
    return true;
}

}  // namespace mantic::core
