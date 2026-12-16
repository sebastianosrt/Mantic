#include "execution_pack.hpp"
// Expert residency service, NVMe reads, lookahead and asynchronous request ownership.
#include "fast_state.hpp"
#include "shard_io.hpp"
#include "mantic/knobs.hpp"
#include "mantic/model.hpp"
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/iq_kernels.hpp"
#include "kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <numeric>
#include <cctype>
#include <cerrno>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <mutex>
#include <thread>
#include <vector>
#include <bit>
#include <dirent.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>


namespace gf = mantic::kernels::fast;
namespace mantic::core {
using fast::cpu_relax;
using fast::Workers;
using fast::read_slice;

void Ds41Model::fast_service() {
    FastState* F = fast_;
    cudaSetDevice(dev_);
    const Ds41Geometry& g = g_;
    const int K = g.n_exp_used;
    unsigned int next = 1;
    // Idle (through a prompt, between requests) the thread polls the ring with sleeps instead of spinning: it held one
    // core per GPU at 100% while the server waited (2x V100: 200% CPU idle), a core a 6-core PC's prompt lane and the
    // system then lacked, and the server's stall watchdog could never see a stuck engine as idle.  A decode's routes
    // come ~1 ms apart (two GPUs: half a token between a card's routes), so it spins all through one.  After
    // MANTIC_SERVICE_IDLE_MS (200; 0 = spin always) without a route it polls every 0.1 ms (Windows' timer: 1 ms),
    // after 10x that every 2 ms - the first route after a quiet spell is answered up to one sleep later
    static const int kIdleMs = [] {
        const char* v = getenv("MANTIC_SERVICE_IDLE_MS");
        return v ? std::max(0, std::atoi(v)) : 200;
    }();
    auto last_route = std::chrono::steady_clock::now();
    auto igpu_route = last_route, igpu_poked = last_route;   // the iGPU lane's keep-alive (below)
    // ... for how long after a route: MANTIC_IGPU_POKE_MS (500; it was 20).  DeepSeek V4.1 waits on the SSD
    // between routes for longer than 20 ms, and the idle iGPU then took 21-27 ms to answer its next call (the CPU lane
    // took over): V4.1 Q2 on an AI PRO R9700 + 8060S, the slowest held-out sequence, 433 such calls and 136 ms a token;
    // 500 ms: 3 calls, 65.6 ms (the same sequence with 2 hardware queues and 20 ms: 123 calls, 80.4 ms)
    static const auto poke_win = std::chrono::milliseconds([] {
        const char* v = getenv("MANTIC_IGPU_POKE_MS");
        return v != nullptr ? std::max(0, std::atoi(v)) : 500;
    }());
    int idle = 0;                        // 0 spinning, 1 short sleeps, 2 long sleeps
    unsigned int polls = 0;
    // MANTIC_SVC_STAT=1 (investigation): where this thread's time goes per route - from seeing the request to
    // the lane call (the bookkeeping), the lane call, from its return to the answer's publication - and how often a
    // spin iteration took > 20 us (the thread was inside something else, e.g. the keep-alive's driver call, when a
    // request could have landed).  Printed every 4,096 routes
    static const bool svc_stat = getenv("MANTIC_SVC_STAT") != nullptr;
    struct SvcStat {
        uint64_t n = 0, pre_us = 0, pre_max = 0, lane_us = 0, lane_max = 0, post_us = 0, post_max = 0;
        uint64_t gaps = 0, gap_us = 0, gap_max = 0, iters = 0;
        uint64_t ne_n[9] = {}, ne_us[9] = {};   // the lane's calls by their expert count
    } ss;
    auto last_iter = std::chrono::steady_clock::now();
    auto t_seen = last_iter;
    const auto us_since = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    // a batched verify window's columns of a layer (MoeRequest::win_more), queued until its last column's route and
    // answered by one fast_cpu_experts_multi call (the CPU lane, not the iGPU lane); MANTIC_CPU_MULTI=0: one call
    // a column, as before
    static const bool cpu_multi = [] {
        const char* v = getenv("MANTIC_CPU_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    struct WinCol {
        unsigned int seq;
        int ne;
        const uint8_t* blob[gf::kMaxK];
        float w[gf::kMaxK];
        int id[gf::kMaxK];   // (the expert of each entry: the expert helper's ownership)
        const float* x;
        const void* xq;   // (the iGPU lane's columns call: x's q8_1 from the request, when it has it)
    };
    WinCol wq[kVerifyMax];
    int wq_n = 0, wq_layer = -1;
    const auto lane_flush = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        int ne[kVerifyMax];
        const uint8_t* blob[gf::kMaxK * kVerifyMax];
        float w[gf::kMaxK * kVerifyMax];
        const float* x[kVerifyMax];
        const void* xqv[kVerifyMax];
        float* out[kVerifyMax];
        uint64_t n_exp = 0;
        bool xq_all = true;
        for (int t = 0; t < wq_n; ++t) {
            xqv[t] = wq[t].xq;
            xq_all = xq_all && wq[t].xq != nullptr;
            ne[t] = wq[t].ne;
            n_exp += (uint64_t) wq[t].ne;
            for (int i = 0; i < gf::kMaxK; ++i) {
                blob[gf::kMaxK * t + i] = i < wq[t].ne ? wq[t].blob[i] : nullptr;
                w[gf::kMaxK * t + i] = i < wq[t].ne ? wq[t].w[i] : 0.0f;
            }
            x[t] = wq[t].x;
            out[t] = (F->cpu_ans_h + (wq[t].seq % gf::kCpuAnswers))->part;
        }
        // the expert helper (#24): a window's helper-owned experts on the helper GPU, the rest on the CPU at the same
        // time; any helper failure recomputes the whole window on the CPU (a partial answer is never published)
        auto* H = F->expert_helper.get();
        bool done = false;
        if (H && H->active && !H->failed && wq_n <= ExpertHelper::kCols) {
            int hne[kVerifyMax], hid[gf::kMaxK * kVerifyMax], cne[kVerifyMax], cmap[kVerifyMax], nc = 0, hn_all = 0;
            float hw[gf::kMaxK * kVerifyMax], cw[gf::kMaxK * kVerifyMax];
            const uint8_t* cb[gf::kMaxK * kVerifyMax];
            const float* cx[kVerifyMax];
            const void* cxq[kVerifyMax];
            float* cout[kVerifyMax];
            for (int t = 0; t < wq_n; ++t) {
                int h = 0, c = 0;
                for (int i = 0; i < wq[t].ne; ++i) {
                    if (h < ExpertHelper::kPer && H->owns(wq_layer * g.n_expert + wq[t].id[i])) {
                        hid[gf::kMaxK * t + h] = wq[t].id[i];
                        hw[gf::kMaxK * t + h++] = wq[t].w[i];
                    } else {
                        cb[gf::kMaxK * nc + c] = wq[t].blob[i];
                        cw[gf::kMaxK * nc + c++] = wq[t].w[i];
                    }
                }
                hne[t] = h;
                hn_all += h;
                if (c > 0) {
                    cne[nc] = c;
                    cx[nc] = wq[t].x;
                    cxq[nc] = wq[t].xq;
                    cout[nc] = out[t];
                    cmap[nc++] = t;
                } else {
                    std::fill(out[t], out[t] + g.n_embd, 0.0f);
                }
            }
            (void) cmap;
            if (hn_all > 0) {
                std::string helper_err;
                const auto& L = F->L[(size_t) wq_layer];
                bool ok = H->begin_cols(wq_layer, wq_n, hne, hid, hw, x, L.gu_type, L.d_type, L.down_off,
                                        g.swiglu_exp, helper_err);
                if (ok) {
                    if (nc > 0) fast_cpu_experts_multi(wq_layer, nc, cne, cb, cw, cx, cout, xq_all ? cxq : nullptr);
                    ok = H->finish_cols(wq_n, hne, out, helper_err);
                }
                if (ok) {
                    done = true;
                    // MANTIC_EXPERT_HELPER_CHECK=1 (debug, slow): the whole window on the CPU too, compared
                    static const bool hcheck = getenv("MANTIC_EXPERT_HELPER_CHECK") != nullptr;
                    if (hcheck) {
                        static std::vector<float> ref;
                        static uint64_t hc_cols = 0;
                        static double hc_max = 0.0;
                        ref.resize((size_t) wq_n * g.n_embd);
                        float* ro[kVerifyMax];
                        for (int t = 0; t < wq_n; ++t) ro[t] = ref.data() + (size_t) t * g.n_embd;
                        fast_cpu_experts_multi(wq_layer, wq_n, ne, blob, w, x, ro, xq_all ? xqv : nullptr);
                        // also: the RMS relative difference over all checked columns, and on every 256th column an
                        // exact float reference (dequantized weights, float activations) with the helper's and the CPU
                        // lane's distance to it (RMS and worst column). Both quantize the activations (in different
                        // ways), so the helper is fine when its distance sits at the CPU lane's level
                        static double hc_d2 = 0.0, hc_r2 = 0.0, ex_h2 = 0.0, ex_c2 = 0.0, ex_r2 = 0.0;
                        static double ex_hmax = 0.0, ex_cmax = 0.0;
                        static uint64_t ex_cols = 0;
                        static std::vector<float> exf, exh, exo;
                        for (int t = 0; t < wq_n; ++t) {
                            double d = 0.0, r = 0.0;
                            for (int i = 0; i < g.n_embd; ++i) {
                                const double di = (double) out[t][i] - ro[t][i];
                                d = std::max(d, std::fabs(di));
                                r = std::max(r, (double) std::fabs(ro[t][i]));
                                hc_d2 += di * di;
                                hc_r2 += (double) ro[t][i] * ro[t][i];
                            }
                            hc_max = std::max(hc_max, d / std::max(r, 1e-6));
                            if ((hc_cols + (uint64_t) t) % 256 != 0) continue;
                            const auto& Lc = F->L[(size_t) wq_layer];
                            const auto& nfc = F->cpu_fmt[(size_t) wq_layer];
                            if (nfc.n_ff <= 0) continue;
                            const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) Lc.gu_type);
                            const ggml_type_traits* td = ggml_get_type_traits((ggml_type) Lc.d_type);
                            if (!tg || !tg->to_float || !td || !td->to_float) continue;
                            const int E = g.n_embd, FF = g.n_ff_exp;
                            const float lim = g.swiglu_exp;
                            exf.resize((size_t) std::max(E, FF));
                            exh.resize((size_t) FF);
                            exo.assign((size_t) E, 0.0f);
                            for (int i = 0; i < ne[t]; ++i) {
                                const uint8_t* b = blob[gf::kMaxK * t + i];
                                for (int rr = 0; rr < FF; ++rr) {
                                    double sg = 0.0, su = 0.0;
                                    tg->to_float(b + (size_t) rr * nfc.gu_row, exf.data(), E);
                                    for (int k = 0; k < E; ++k) sg += (double) exf[(size_t) k] * x[t][k];
                                    tg->to_float(b + Lc.gu_bytes + (size_t) rr * nfc.gu_row, exf.data(), E);
                                    for (int k = 0; k < E; ++k) su += (double) exf[(size_t) k] * x[t][k];
                                    float gg = (float) sg, uu = (float) su;
                                    if (lim != std::numeric_limits<float>::infinity()) {
                                        gg = std::fmin(gg, lim);
                                        uu = std::fmin(std::fmax(uu, -lim), lim);
                                    }
                                    exh[(size_t) rr] = (gg / (1.f + std::exp(-gg))) * uu;
                                }
                                for (int rr = 0; rr < E; ++rr) {
                                    double s = 0.0;
                                    td->to_float(b + Lc.down_off + (size_t) rr * nfc.d_row, exf.data(), FF);
                                    for (int k = 0; k < FF; ++k) s += (double) exf[(size_t) k] * exh[(size_t) k];
                                    exo[(size_t) rr] += w[gf::kMaxK * t + i] * (float) s;
                                }
                            }
                            double hm = 0.0, cm = 0.0, em = 0.0;
                            for (int k = 0; k < E; ++k) {
                                const double e = exo[(size_t) k], dh = out[t][k] - e, dc = ro[t][k] - e;
                                ex_h2 += dh * dh;
                                ex_c2 += dc * dc;
                                ex_r2 += e * e;
                                hm = std::max(hm, std::fabs(dh));
                                cm = std::max(cm, std::fabs(dc));
                                em = std::max(em, std::fabs(e));
                            }
                            ex_hmax = std::max(ex_hmax, hm / std::max(em, 1e-6));
                            ex_cmax = std::max(ex_cmax, cm / std::max(em, 1e-6));
                            ++ex_cols;
                        }
                        hc_cols += (uint64_t) wq_n;
                        if (hc_cols % 2048 < (uint64_t) wq_n) {
                            std::fprintf(stderr, "expert helper check: %llu window columns, max |diff| / max |ref| %.3g, "
                                         "rms helper vs cpu %.3g\n", (unsigned long long) hc_cols, hc_max,
                                         std::sqrt(hc_d2 / std::max(hc_r2, 1e-30)));
                            if (ex_cols)
                                std::fprintf(stderr, "expert helper check: exact float reference, %llu columns: helper rms "
                                             "%.3g max %.3g | cpu lane rms %.3g max %.3g\n",
                                             (unsigned long long) ex_cols, std::sqrt(ex_h2 / std::max(ex_r2, 1e-30)),
                                             ex_hmax, std::sqrt(ex_c2 / std::max(ex_r2, 1e-30)), ex_cmax);
                        }
                    }
                } else {
                    ++H->fallbacks;
                    H->disable();
                    std::fprintf(stderr, "%s; CPU fallback for this and subsequent requests\n", helper_err.c_str());
                }
            }
        }
        if (!done) fast_cpu_experts_multi(wq_layer, wq_n, ne, blob, w, x, out, xq_all ? xqv : nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        std::atomic_thread_fence(std::memory_order_release);
        for (int t = 0; t < wq_n; ++t) (F->cpu_ans_h + (wq[t].seq % gf::kCpuAnswers))->seq = wq[t].seq;
        F->cpu_experts.fetch_add(n_exp, std::memory_order_relaxed);
        F->cpu_routes.fetch_add((uint64_t) wq_n, std::memory_order_relaxed);
        F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count(),
                            std::memory_order_relaxed);
        wq_n = 0;
        wq_layer = -1;
    };
    while (!F->quit.load(std::memory_order_relaxed)) {
        gf::MoeRequest* rq = F->ring_h + (next % gf::kRingSize);
        bool lane_started = false;   // (EARLY LANE, below: this route's lane experts already on the iGPU)
        const unsigned int sq = rq->seq;
        if (sq != next) {
            // an entry AHEAD of us means the device lapped the ring (only non-waiting routes can be lapped: a
            // disk miss parks the device until it is answered) - resync instead of waiting forever
            if ((int) (sq - next) > 0 && sq % gf::kRingSize == next % gf::kRingSize) {
                F->processed.fetch_add((uint64_t) (sq - next), std::memory_order_release);
                next = sq;
            } else {
                if (idle == 2) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                } else if (idle == 1) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    if ((++polls & 255u) == 0 &&
                        std::chrono::steady_clock::now() - last_route > std::chrono::milliseconds(10 * kIdleMs))
                        idle = 2;
                } else {
                    cpu_relax();
                    if (svc_stat) {
                        const auto now = std::chrono::steady_clock::now();
                        const uint64_t g = us_since(last_iter, now);
                        last_iter = now;
                        ++ss.iters;
                        if (g > 20) {
                            ++ss.gaps;
                            ss.gap_us += g;
                            ss.gap_max = std::max(ss.gap_max, g);
                        }
                    }
                    // the iGPU lane: a no-op kernel every 50 us within poke_win of a route keeps its clocks up
                    if (F->igpu_poke != nullptr && (polls & 63u) == 0) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now - igpu_poked > std::chrono::microseconds(50) && now - igpu_route < poke_win) {
                            F->igpu_poke();
                            igpu_poked = now;
                        }
                    }
                    if (kIdleMs > 0 && (++polls & 4095u) == 0 &&
                        std::chrono::steady_clock::now() - last_route > std::chrono::milliseconds(kIdleMs))
                        idle = 1;
                }
                continue;
            }
        }
        if (svc_stat) t_seen = std::chrono::steady_clock::now();
        if (kIdleMs > 0) {
            idle = 0;
            last_route = std::chrono::steady_clock::now();
        }
        if (F->igpu_poke != nullptr) igpu_route = std::chrono::steady_clock::now();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (rq->error != 0) {
            if (wq_n > 0) lane_flush();
            F->processed.fetch_add(1, std::memory_order_release);
            ++next;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(F->mu);
            const int il = rq->layer;
            const unsigned int miss = rq->miss_mask, fetch = rq->fetch_mask, promo = rq->promo_mask;
            const unsigned int cpu = rq->cpu_mask;   // the CPU lane's experts: not in VRAM, computed below
            auto& P = F->lp[(size_t) il];
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            ++F->clock;
            int ids[gf::kMaxK];
            for (int i = 0; i < K; ++i) ids[i] = rq->ids[i];
            // MANTIC_ROUTE_LOG=<prefix>: "layer e0 .. e7 tier-mask" per route into <prefix>.<device> (cache studies)
            static const char* rlog = getenv("MANTIC_ROUTE_LOG");
            if (rlog != nullptr) {
                static thread_local FILE* rf = std::fopen((std::string(rlog) + "." + std::to_string(dev_)).c_str(), "w");
                if (rf != nullptr) {
                    std::fprintf(rf, "%d", il);
                    for (int i = 0; i < K; ++i) std::fprintf(rf, " %d", ids[i]);
                    std::fprintf(rf, " %u %u %u\n", fetch, miss, cpu);
                }
            }
            uint64_t nh = 0;
            for (int i = 0; i < K; ++i) {
                const int key = il * g.n_expert + ids[i];
                if (F->cnt[(size_t) key] < (1u << 24)) ++F->cnt[(size_t) key];
                if (++F->usage[(size_t) key] >= (1u << 30))
                    for (auto& u : F->usage) u >>= 1;
                const bool resident = (((miss | fetch | cpu) >> i) & 1u) == 0;
                if (resident) {
                    const int s = F->slot_of[(size_t) key];
                    if (s >= 0) P.tick[(size_t) s] = F->clock;
                    ++nh;
                } else {
                    const int rs0 = F->ram_of[(size_t) key];   // used from the RAM tier: recent there
                    if (rs0 >= 0) R.tick[(size_t) rs0] = F->clock;
                }
                if ((promo >> i) & 1u) {
                    // the device filled one of this layer's spares with it: resident from now on
                    const int s = P.slot_index(rq->promo_ptr[i]);
                    if (s >= 0 && s < P.n) {
                        P.st[(size_t) s] = FastState::kResident;
                        P.key[(size_t) s] = ids[i];
                        P.tick[(size_t) s] = F->clock;
                        F->slot_of[(size_t) key] = s;
                        for (int j = 0; j < gf::kSpares; ++j)
                            if (P.spare[j] == s) P.spare[j] = -1;
                        F->promotions.fetch_add(1, std::memory_order_relaxed);
                    }
                    // exclusive tiers: its RAM copy is released at the next boundary (the fetch reads it now)
                    const int rs = F->ram_of[(size_t) key];
                    if (rs >= 0 && R.st[(size_t) rs] == FastState::kRHold) R.st[(size_t) rs] = FastState::kRRelease;
                } else if (((fetch | miss) >> i) & 1u) {
                    F->scratch_uses.fetch_add(1, std::memory_order_relaxed);
                }
            }
            F->cnt_events += (uint64_t) K;
            if (F->cnt_events >= 32768) {
                F->cnt_events = 0;
                for (auto& c : F->cnt) c >>= 1;
            }
            F->hits.fetch_add(nh, std::memory_order_relaxed);
            {
                // prediction quality: how many of this route's experts (and of its non-resident ones) the previous
                // layer's prediction named
                const auto& pv = F->pred_of[(size_t) il];
                if (pv[0] >= 0) {
                    uint64_t ov = 0, mh = 0;
                    for (int i = 0; i < K; ++i) {
                        bool in = false;
                        for (int q2 = 0; q2 < K; ++q2) in |= pv[(size_t) q2] == ids[i];
                        ov += in;
                        if ((((fetch | miss) >> i) & 1u) && in) ++mh;
                    }
                    F->pred_n.fetch_add(1, std::memory_order_relaxed);
                    F->pred_overlap.fetch_add(ov, std::memory_order_relaxed);
                    F->pred_miss.fetch_add((uint64_t) std::popcount((unsigned) (fetch | miss)), std::memory_order_relaxed);
                    F->pred_miss_hit.fetch_add(mh, std::memory_order_relaxed);
                }
                if (il + 1 < (int) F->pred_of.size())
                    for (int i = 0; i < K; ++i) F->pred_of[(size_t) il + 1][(size_t) i] = rq->pred[i];
            }
            // the next layer's experts this route prefetched into that layer's spares: resident from now on
            const int npf = rq->pf_n;
            if (npf > 0 && il + 1 < (int) F->lp.size()) {
                auto& P1 = F->lp[(size_t) il + 1];
                auto& R1 = F->rc[(size_t) F->layer_rc[(size_t) il + 1]];
                for (int q2 = 0; q2 < npf && q2 < gf::kMaxK; ++q2) {
                    const int e = rq->pf_ids[q2];
                    const int key = (il + 1) * g.n_expert + e;
                    const int s = P1.slot_index(rq->pf_ptr[q2]);
                    if (s < 0 || s >= P1.n) continue;
                    P1.st[(size_t) s] = FastState::kResident;
                    P1.key[(size_t) s] = e;
                    P1.tick[(size_t) s] = F->clock;
                    F->slot_of[(size_t) key] = s;
                    for (int j = 0; j < gf::kSpares; ++j)
                        if (P1.spare[j] == s) P1.spare[j] = -1;
                    const int rs = F->ram_of[(size_t) key];
                    if (rs >= 0 && R1.st[(size_t) rs] == FastState::kRHold) R1.st[(size_t) rs] = FastState::kRRelease;
                    F->prefetches.fetch_add(1, std::memory_order_relaxed);
                }
            }
            F->ram_hits.fetch_add((uint64_t) std::popcount((unsigned) (fetch)), std::memory_order_relaxed);
            F->misses.fetch_add((uint64_t) std::popcount((unsigned) (fetch | miss | cpu)), std::memory_order_relaxed);
            if (F->n_ahead > 0) fast_ahead_route(il, ids, miss, rq->ahead);
            // EARLY LANE: a route with disk reads and lane experts starts the iGPU on those before its reads (they used
            // to wait for the reads, ~3 ms, and the device then for the lane after the last chunk); collected below
            const auto lane_start = [&] {
                if (lane_started || rq->cpu_mask == 0u || F->cpu_ans_h == nullptr || F->igpu_start == nullptr ||
                    F->igpu_experts == nullptr)
                    return;
                const auto& Ly = F->L[(size_t) il];
                const void* bl[gf::kMaxK];
                float wl[gf::kMaxK];
                int ne = 0;
                for (int i = 0; i < g.n_exp_used; ++i)
                    if ((rq->cpu_mask >> i) & 1u) {
                        bl[ne] = (const void*) rq->cpu_src[i];
                        wl[ne++] = rq->w[i];
                    }
                lane_started = F->igpu_start(Ly.gu_type, Ly.d_type, g.n_embd, g.n_ff_exp, Ly.down_off, g.swiglu_exp, ne,
                                             bl, wl, rq->x,
                                             rq->xq_ok && F->igpu_experts_q != nullptr ? (const void*) rq->xq : nullptr) == 0;
            };
            if (miss != 0) {
                // ---- disk only: read each into a free RAM slot (it stays there unless it was promoted) or staging;
                //      one the LOOKAHEAD already read (or is reading) is answered from its RAM slot
                const auto t0 = std::chrono::steady_clock::now();
                const int cls = F->layer_rc[(size_t) il];
                int nm = 0, mi[gf::kMaxK], nr = 0, rd[gf::kMaxK], nw = 0, wt[gf::kMaxK], wm[gf::kMaxK], ns = 0, sl[gf::kMaxK], nev = 0, evk[gf::kMaxK];
                uint64_t stv[gf::kMaxK];
                uint8_t* dst[gf::kMaxK];
                for (int i = 0; i < K; ++i)
                    if ((miss >> i) & 1u) mi[nm++] = i;
                for (int m = 0; m < nm; ++m) {
                    const int key = il * g.n_expert + ids[mi[m]];
                    int rs = F->ram_of[(size_t) key];
                    if (rs >= 0 && (R.st[(size_t) rs] == FastState::kRLoad || R.st[(size_t) rs] == FastState::kRNew)) {
                        dst[m] = R.base + (size_t) rs * R.stride;
                        if (R.st[(size_t) rs] == FastState::kRLoad) {
                            auto& ld = F->rload[(size_t) cls][(size_t) rs];
                            uint64_t v = ld.load(std::memory_order_acquire);
                            if ((v & 3u) == 0u && ld.compare_exchange_strong(v, v | 1u, std::memory_order_acq_rel)) {
                                rd[nr++] = m;   // still queued: read it here (the reader skips it)
                                sl[ns] = rs;
                                stv[ns++] = (v & ~(uint64_t) 3u) | 2u;
                                ++F->ah_stolen;
                            } else if ((v & 3u) != 2u) {
                                wm[nw] = m;
                                wt[nw++] = rs;   // a reader has it in hand
                            }
                            ++F->ah_used;
                        }
                        if ((promo >> mi[m]) & 1u) {   // promoted: a pure staging use, freed at the boundary
                            R.st[(size_t) rs] = FastState::kRRelease;
                            R.key[(size_t) rs] = -1;
                            F->ram_of[(size_t) key] = -1;
                        } else {
                            R.st[(size_t) rs] = FastState::kRNew;
                        }
                        continue;
                    }
                    // Demoted at the last boundary: its RAM copy is still landing (kRDemote until the next boundary makes
                    // it live), so the table has no entry for it - but its bytes are one PCIe copy away, not a disk read
                    // away.  Wait for that drain's event and serve it from the slot.  (The boundary runs only once this
                    // thread has caught up, so F->draining is not being edited here.)  A route that promotes it leaves
                    // a duplicate that the tier clean-up frees.
                    if (rs >= 0 && R.st[(size_t) rs] == FastState::kRDemote && R.key[(size_t) rs] == key) {
                        bool draining = false;
                        for (const auto& d : F->draining)
                            if (d.rclass == cls && d.rslot == rs) {
                                cudaEventSynchronize(d.ev);
                                draining = true;
                                break;
                            }
                        if (draining) {
                            dst[m] = R.base + (size_t) rs * R.stride;
                            continue;
                        }
                    }
                    rd[nr++] = m;
                    rs = -1;
                    for (int s2 = 0; s2 < R.n; ++s2)
                        if (R.st[(size_t) s2] == FastState::kRFree) {
                            rs = s2;
                            break;
                        }
                    if (rs < 0 && F->disk_lane && F->disk_adapt) {
                        // ARENA-ADAPT (Xolotl; MANTIC_DISK_ADAPT=1 - measured worse here, 2026-10-18: 11.6K -> 17.4K
                        // disk reads on seq0's 512 tokens): no free slot - evict the class's least used RAM expert not routed for
                        // MANTIC_RAM_PROTECT tokens (the boundary's victim rule) and land the miss in its slot,
                        // instead of staging it (read again next time).  The device's rtab entry is cleared by this
                        // response, before any later route reads it; none of this route's experts is a candidate.
                        static const uint64_t protect = [] {
                            const char* v = getenv("MANTIC_RAM_PROTECT");
                            return (uint64_t) (v ? std::max(0, std::atoi(v)) : 64) * 42u;
                        }();
                        uint32_t bc = UINT32_MAX;
                        for (int s2 = 0; s2 < R.n; ++s2) {
                            if (R.st[(size_t) s2] != FastState::kRHold || R.tick[(size_t) s2] + protect > F->clock)
                                continue;
                            const int k2 = R.key[(size_t) s2];
                            bool mine = false;
                            for (int i = 0; i < K; ++i) mine |= k2 == il * g.n_expert + ids[i];
                            const uint32_t c = F->cnt[(size_t) k2];
                            if (!mine && (c < bc || (c == bc && rs >= 0 && R.tick[(size_t) s2] < R.tick[(size_t) rs]))) {
                                bc = c;
                                rs = s2;
                            }
                        }
                        if (rs >= 0) {
                            const int k2 = R.key[(size_t) rs];
                            evk[nev++] = k2;
                            F->ram_of[(size_t) k2] = -1;
                            F->left[(size_t) k2] = 2;
                            ++F->diag_ram_evict;
                            ++F->dlane_evict;
                            R.st[(size_t) rs] = FastState::kRFree;
                            R.key[(size_t) rs] = -1;
                        }
                    }
                    if (rs >= 0) {
                        R.key[(size_t) rs] = key;
                        R.tick[(size_t) rs] = F->clock;
                        R.st[(size_t) rs] = ((promo >> mi[m]) & 1u) ? FastState::kRRelease : FastState::kRNew;
                        F->ram_of[(size_t) key] = ((promo >> mi[m]) & 1u) ? -1 : rs;
                        dst[m] = R.base + (size_t) rs * R.stride;
                        if ((promo >> mi[m]) & 1u) R.key[(size_t) rs] = -1;   // a pure staging use: freed at the boundary
                    } else {
                        dst[m] = F->stage[(size_t) (next % gf::kCpuAnswers) * std::max(8, g.n_exp_used) + m];
                    }
                }
                // each part in chunks across the workers: the O_DIRECT bounce copy of a whole part was ~0.4 ms of the
                // wait (Mercury: 3.6 -> 3.1 ms a disk wait at 8 chunks; MANTIC_READ_CHUNKS overrides)
                const int rch = F->read_chunks;
                const bool dlane_now = F->disk_lane && promo == 0u && F->cpu_plan != 0ull &&
                                       F->cpu_fmt[(size_t) il].n_ff > 0;
                gf::MoeResponse* Rp = F->resp_h + (next % gf::kCpuAnswers);
                // STREAMED fetch: the response goes out now, before the reads; the reads below set ready[] bit by bit
                // and the device's fetch kernel copies each chunk as it lands.  The lookahead's in-flight slots go out
                // as streamed entries too and get all their bits once their reader is done - after this call's own
                // reads, which so run alongside them (they used to wait for them first: a lookahead read that was
                // late by most of a read then cost a read and a half).  MANTIC_AHEAD_MERGE=0: the old order
                static const bool ah_merge = [] {
                    const char* v = getenv("MANTIC_AHEAD_MERGE");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                const bool stream = F->stream_fetch && !dlane_now && (nr > 0 || (ah_merge && nw > 0));
                if (stream) {
                    if (nw > 0 && !ah_merge) {
                        const auto tw = std::chrono::steady_clock::now();
                        for (int i = 0; i < nw; ++i)
                            while ((F->rload[(size_t) cls][(size_t) wt[i]].load(std::memory_order_acquire) & 3u) != 2u)
                                cpu_relax();
                        F->ah_waited += (uint64_t) nw;
                        F->ah_wait_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now() - tw).count(),
                                                std::memory_order_relaxed);
                    }
                    Rp->ptr_mask = 0;
                    Rp->host_mask = 0;
                    Rp->stream_mask = 0;
                    Rp->n_upd = 0;
                    Rp->cpu = 0;
                    for (int v = 0; v < nev; ++v) {
                        Rp->upd_key[Rp->n_upd] = (int) F->rtab_key(evk[v]);
                        Rp->upd_val[Rp->n_upd++] = 0ull;
                    }
                    for (int m = 0; m < nm; ++m) {
                        Rp->ptr[mi[m]] = (unsigned long long) dst[m];
                        Rp->ptr_mask |= 1u << mi[m];
                        Rp->ready[mi[m]] = 0xffffffffu;   // (landed already: every chunk there)
                    }
                    for (int r2 = 0; r2 < nr; ++r2) {
                        Rp->ready[mi[rd[r2]]] = 0u;
                        Rp->stream_mask |= 1u << mi[rd[r2]];
                    }
                    if (ah_merge)
                        for (int i = 0; i < nw; ++i) {
                            Rp->ready[mi[wm[i]]] = 0u;
                            Rp->stream_mask |= 1u << mi[wm[i]];
                        }
                    std::atomic_thread_fence(std::memory_order_release);
                    Rp->seq = next;
                }
                if (nr > 0 && !dlane_now) lane_start();
                F->disk_busy.store(1, std::memory_order_release);   // (the RAM fill's reads wait)
                F->workers->run(nr * 3 * rch, [&](int job) {
                    const int m = rd[job / (3 * rch)], part = job % (3 * rch);
                    fast_read_part(il, ids[mi[m]], part / rch, dst[m], part % rch, rch);
                    if (stream) {   // the chunk is in the slot: tell the fetch kernel
                        std::atomic_thread_fence(std::memory_order_release);
                        std::atomic_ref<unsigned int>(Rp->ready[mi[m]]).fetch_or(1u << part, std::memory_order_release);
                    }
                });
                F->disk_busy.store(0, std::memory_order_release);
                for (int i = 0; i < ns; ++i) F->rload[(size_t) cls][(size_t) sl[i]].store(stv[i], std::memory_order_release);
                if (nw > 0 && stream && ah_merge) {   // the lookahead's in-flight slots: all their chunks once landed
                    const auto tw = std::chrono::steady_clock::now();
                    for (int i = 0; i < nw; ++i) {
                        while ((F->rload[(size_t) cls][(size_t) wt[i]].load(std::memory_order_acquire) & 3u) != 2u)
                            cpu_relax();
                        std::atomic_thread_fence(std::memory_order_release);
                        std::atomic_ref<unsigned int>(Rp->ready[mi[wm[i]]]).store(0xffffffffu, std::memory_order_release);
                    }
                    F->ah_waited += (uint64_t) nw;
                    F->ah_wait_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - tw).count(),
                                            std::memory_order_relaxed);
                }
                if (nw > 0 && !stream) {
                    const auto tw = std::chrono::steady_clock::now();
                    for (int i = 0; i < nw; ++i)
                        while ((F->rload[(size_t) cls][(size_t) wt[i]].load(std::memory_order_acquire) & 3u) != 2u)
                            cpu_relax();
                    F->ah_waited += (uint64_t) nw;
                    F->ah_wait_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - tw).count(),
                                            std::memory_order_relaxed);
                }
                if (!stream) {
                Rp->ptr_mask = 0;
                Rp->host_mask = 0;
                Rp->stream_mask = 0;
                Rp->n_upd = 0;
                Rp->cpu = 0;
                for (int v = 0; v < nev; ++v) {   // the arena-adapt evictions: their RAM-tier entries leave the table
                    Rp->upd_key[Rp->n_upd] = (int) F->rtab_key(evk[v]);
                    Rp->upd_val[Rp->n_upd++] = 0ull;
                }
                if (dlane_now) {
                    // the disk lane (the route claimed no spare): their weighted sum from the RAM landing, by the lane
                    const uint8_t* blob[gf::kMaxK];
                    float wl[gf::kMaxK];
                    for (int m = 0; m < nm; ++m) {
                        blob[m] = dst[m];
                        wl[m] = rq->w[mi[m]];
                        Rp->host_mask |= 1u << mi[m];
                    }
                    const auto tl = std::chrono::steady_clock::now();
                    fast_cpu_experts(il, nm, blob, wl, rq->x, Rp->cpu_part);
                    Rp->cpu = 1;
                    F->dlane_experts.fetch_add((uint64_t) nm, std::memory_order_relaxed);
                    F->dlane_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - tl).count(),
                                          std::memory_order_relaxed);
                } else {
                    for (int m = 0; m < nm; ++m) {
                        Rp->ptr[mi[m]] = (unsigned long long) dst[m];
                        Rp->ptr_mask |= 1u << mi[m];
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
                Rp->seq = next;
                }   // (!stream)
                const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t0).count();
                F->disk_reads.fetch_add((uint64_t) nr, std::memory_order_relaxed);   // read here (not ahead)
                for (int r2 = 0; r2 < nr; ++r2) ++F->diag_disk[F->left[(size_t) il * g.n_expert + ids[mi[rd[r2]]]] & 3];
                F->disk_us.fetch_add(us, std::memory_order_relaxed);
                F->miss_us.fetch_add(us, std::memory_order_relaxed);
                F->miss_layers.fetch_add(1, std::memory_order_relaxed);
                static const bool trace = getenv("MANTIC_SVC_TRACE") != nullptr;
                if (trace)
                    std::fprintf(stderr, "svc CUDA%d seq %u layer %d disk %d %.2f ms\n", dev_, next, il, nm,
                                 (double) us / 1000.0);
            }
        }
        // ---- the CPU LANE: this route's host experts from their RAM-tier blobs (they stay in RAM until the next
        //      boundary: the device waits for this answer before its down combine, so the token cannot end first).
        //      A batched verify window's column (win_more: that many more routes of the layer follow, the device
        //      waiting for none of them yet) is queued, and the window's last column answers them all
        if (wq_n > 0 && wq_layer != rq->layer) lane_flush();   // (a window cut short)
        if (rq->cpu_mask != 0u && F->cpu_ans_h != nullptr && cpu_multi && !lane_started &&
            (F->igpu_experts == nullptr || (F->igpu_cols != nullptr)) &&
            (rq->win_more > 0 || wq_n > 0) && wq_n < kVerifyMax) {
            WinCol& c = wq[wq_n++];
            wq_layer = rq->layer;
            c.seq = next;
            c.ne = 0;
            for (int i = 0; i < g.n_exp_used; ++i)
                if ((rq->cpu_mask >> i) & 1u) {
                    c.blob[c.ne] = (const uint8_t*) rq->cpu_src[i];
                    c.id[c.ne] = rq->ids[i];
                    c.w[c.ne++] = rq->w[i];
                }
            c.x = rq->x;
            c.xq = rq->xq_ok ? (const void*) rq->xq : nullptr;
        } else if (rq->cpu_mask != 0u && F->cpu_ans_h != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            const unsigned int cm = rq->cpu_mask;
            int ne = 0;
            const uint8_t* blob[gf::kMaxK];
            float w[gf::kMaxK];
            for (int i = 0; i < g.n_exp_used; ++i)
                if ((cm >> i) & 1u) {
                    blob[ne] = (const uint8_t*) rq->cpu_src[i];
                    w[ne++] = rq->w[i];
                }
            gf::CpuAnswer* ans = F->cpu_ans_h + (next % gf::kCpuAnswers);
            int rc = 1;
            if (lane_started) {
                rc = F->igpu_finish(ans->part, g.n_embd);
                if (rc == 0) {
                    F->igpu_calls.fetch_add(1, std::memory_order_relaxed);
                    F->igpu_early.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (rc < 0) {
                        std::fprintf(stderr, "glm fast: CUDA%d iGPU lane failed - the CPU lane takes over\n", dev_);
                        F->igpu_experts = nullptr;
                    }
                    F->igpu_falls.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (rc != 0) {
                auto* H = F->expert_helper.get();
                if (!H || !H->active || H->failed) {
                    fast_cpu_experts(rq->layer, ne, blob, w, rq->x, ans->part, rq->xq_ok ? (const void*) rq->xq : nullptr);
                } else {
                    int hn = 0, cn = 0, hi[8];
                    float hw[8], cw[8];
                    const uint8_t* cb[8];
                    for (int i = 0; i < g.n_exp_used; ++i) if ((cm >> i) & 1u) {
                        if (H->owns(rq->layer * g.n_expert + rq->ids[i])) {
                            hi[hn] = rq->ids[i]; hw[hn++] = rq->w[i];
                        } else {
                            cb[cn] = (const uint8_t*) rq->cpu_src[i]; cw[cn++] = rq->w[i];
                        }
                    }
                    bool ok = false;
                    std::string helper_err;
                    if (hn) {
                        const auto& L = F->L[(size_t) rq->layer];
                        ok = H->begin(rq->layer, hn, hi, hw, rq->x, L.gu_type, L.d_type, L.down_off,
                                      g.swiglu_exp, helper_err);
                    }
                    if (ok) {
                        if (cn) fast_cpu_experts(rq->layer, cn, cb, cw, rq->x, ans->part,
                                                rq->xq_ok ? (const void*) rq->xq : nullptr);
                        else std::fill(ans->part, ans->part + g.n_embd, 0.0f);
                        ok = H->finish(ans->part, helper_err);
                    }
                    if (!ok) {
                        if (hn) {
                            ++H->fallbacks;
                            H->disable();
                            std::fprintf(stderr, "%s; CPU fallback for this and subsequent requests\n", helper_err.c_str());
                        }
                        // Recompute the entire original route; a partial helper result is never published.
                        fast_cpu_experts(rq->layer, ne, blob, w, rq->x, ans->part,
                                         rq->xq_ok ? (const void*) rq->xq : nullptr);
                    }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            std::atomic_thread_fence(std::memory_order_release);
            ans->seq = next;
            F->cpu_experts.fetch_add((uint64_t) ne, std::memory_order_relaxed);
            F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
            F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count(),
                                std::memory_order_relaxed);
            if (svc_stat) {
                const auto t2 = std::chrono::steady_clock::now();
                const uint64_t pre = us_since(t_seen, t0), lane = us_since(t0, t1), post = us_since(t1, t2);
                ++ss.n;
                ss.pre_us += pre; ss.pre_max = std::max(ss.pre_max, pre);
                ss.lane_us += lane; ss.lane_max = std::max(ss.lane_max, lane);
                ss.post_us += post; ss.post_max = std::max(ss.post_max, post);
                ss.ne_n[std::min(ne, 8)] += 1;
                ss.ne_us[std::min(ne, 8)] += lane;
                if (ss.n % 4096 == 0) {
                    std::fprintf(stderr, "svc stat CUDA%d: %llu routes | seen->lane %.1f us (max %llu) | lane %.1f us (max %llu) | "
                                         "lane->answer %.1f us (max %llu) | spin iterations %llu, > 20 us: %llu (%.1f%%), "
                                         "%.2f ms in all, max %llu us\n",
                                 dev_, (unsigned long long) ss.n, (double) ss.pre_us / (double) ss.n,
                                 (unsigned long long) ss.pre_max, (double) ss.lane_us / (double) ss.n,
                                 (unsigned long long) ss.lane_max, (double) ss.post_us / (double) ss.n,
                                 (unsigned long long) ss.post_max, (unsigned long long) ss.iters,
                                 (unsigned long long) ss.gaps, 100.0 * (double) ss.gaps / (double) std::max<uint64_t>(1, ss.iters),
                                 (double) ss.gap_us / 1000.0, (unsigned long long) ss.gap_max);
                    std::string by;
                    for (int k = 1; k <= 8; ++k)
                        if (ss.ne_n[k] > 0)
                            by += " " + std::to_string(k) + ": " + std::to_string(ss.ne_n[k]) + " x " +
                                  std::to_string((int) (ss.ne_us[k] / ss.ne_n[k])) + " us";
                    std::fprintf(stderr, "svc stat CUDA%d: the lane's calls by their experts:%s\n", dev_, by.c_str());
                    ss = SvcStat{};
                }
                last_iter = t2;
            }
        }
        if (wq_n > 0 && rq->win_more == 0) lane_flush();   // the window's last column: answer them all
        F->processed.fetch_add(1, std::memory_order_release);
        ++next;
    }
}



// one part (0 gate, 1 up, 2 down) of expert e of layer il - or its chunk-th of n_chunks equal pieces - from the shards
// into its place in the blob at `blob`
void Ds41Model::fast_read_expert(int il, int e, uint8_t* blob) {
    if (execution_pack_ && execution_pack_->read_expert(il, e, blob)) return;
    for (int role = 0; role < 3; ++role) fast_read_part(il, e, role, blob);
}

void Ds41Model::fast_read_part(int il, int e, int role, uint8_t* blob, int chunk, int n_chunks) {
    const auto& Ly = fast_->L[(size_t) il];
    const auto& nl = pack_layers_[(size_t) il];

    const Shard& sh = pack_shards_[(size_t) (role == 0 ? nl.gate_shard : role == 1 ? nl.up_shard : nl.down_shard)];
    const uint64_t off = role == 0   ? nl.gate_off + (uint64_t) e * Ly.gu_bytes
                         : role == 1 ? nl.up_off + (uint64_t) e * Ly.gu_bytes
                                     : nl.down_off + (uint64_t) e * Ly.dn_bytes;
    const size_t len = role == 2 ? Ly.dn_bytes : Ly.gu_bytes;
    const size_t piece = ((len + (size_t) n_chunks - 1) / (size_t) n_chunks + 4095) & ~(size_t) 4095;
    const size_t c0 = std::min(len, (size_t) chunk * piece), c1 = std::min(len, c0 + piece);
    if (c1 > c0 && execution_pack_ && execution_pack_->read_part(il, e, role,
            blob + (role == 0 ? 0 : role == 1 ? Ly.gu_bytes : 2 * Ly.gu_bytes) + c0, c0, c1-c0)) return;
    if (c1 > c0 && !read_slice(sh, off + c0, c1 - c0,
                                 blob + (role == 0 ? 0 : role == 1 ? Ly.gu_bytes : 2 * Ly.gu_bytes) + c0))
        fast_->read_failed.store(true, std::memory_order_release);
}

// ---- LOOKAHEAD, for the route of layer il (service thread, F->mu held): score the predictions made for this layer
//      d+1 layers earlier, keep this route's predictions for the layers after it, and queue a read of every
//      predicted expert that is on disk only (VRAM and RAM tiers both lack it) into a free RAM slot.  The slot is
//      kRLoad until it lands; the layer's own route then finds it through ram_of (the device still calls it a disk
//      miss: rtab learns of it at the next boundary).
void Ds41Model::fast_ahead_route(int il, const int* ids, unsigned int miss, const short (*ahead)[gf::kMaxK]) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const int K = g.n_exp_used;
    ++F->ah_routes;
    auto& pr = F->ah_pred[(size_t) il];
    bool cov[gf::kMaxK] = {};
    for (int d = 0; d < F->n_ahead; ++d) {
        if (pr[(size_t) d][0] < 0) continue;
        ++F->ah_npred[d];
        for (int i = 0; i < K; ++i) {
            bool in = false;
            for (int q = 0; q < (int) pr[(size_t) d].size(); ++q) in |= pr[(size_t) d][(size_t) q] == ids[i];
            F->ah_ov[d] += in;
            if (in && ((miss >> i) & 1u)) {
                ++F->ah_disk_cov[d];
                cov[i] = true;
            }
        }
        pr[(size_t) d].fill(-1);
    }
    for (int i = 0; i < K; ++i)
        if ((miss >> i) & 1u) {
            ++F->ah_disk;
            F->ah_disk_any += cov[i];
        }
    for (int d = 0; d < F->n_ahead; ++d) {
        const int la = il + 1 + d;
        if (ahead[d][0] < 0 || la >= (int) F->ah_pred.size()) continue;
        for (int i = 0; i < (int) F->ah_pred[(size_t) la][(size_t) d].size(); ++i) F->ah_pred[(size_t) la][(size_t) d][(size_t) i] = ahead[d][i];
    }
    if (!F->ahead_read) return;
    constexpr int kMaxInflight = 4;
    bool queued = false;
    for (int d = 0; d < F->n_ahead; ++d) {   // the nearest layer first: its reads are the most urgent
        const int la = il + 1 + d;
        if (ahead[d][0] < 0 || la >= (int) F->layer_rc.size() || F->layer_rc[(size_t) la] < 0) continue;
        const int cls = F->layer_rc[(size_t) la];
        auto& R = F->rc[(size_t) cls];
        // MANTIC_AHEAD_TOP=<n>: read only the prediction's first n ranks (Xolotl: top-4 of a two-layers-ahead
        // prediction used 65% of its reads; all six used 22% here and the wasted reads held the SSD up)
        static const int ah_top = [] {
            const char* v = getenv("MANTIC_AHEAD_TOP");
            return v != nullptr ? std::max(1, std::atoi(v)) : 8;
        }();
        for (int i = 0; i < std::min(K, ah_top); ++i) {
            const int e = ahead[d][i];
            if (e < 0) continue;
            const int key = la * g.n_expert + e;
            if (F->slot_of[(size_t) key] >= 0 || F->ram_of[(size_t) key] >= 0) continue;
            if (F->ah_inflight.load(std::memory_order_relaxed) >= kMaxInflight) {
                ++F->ah_full;
                continue;
            }
            int rs = -1;
            for (int s = 0; s < R.n; ++s)
                if (R.st[(size_t) s] == FastState::kRFree) {
                    rs = s;
                    break;
                }
            if (rs < 0) {
                ++F->ah_nofree;
                continue;
            }
            R.key[(size_t) rs] = key;
            R.st[(size_t) rs] = FastState::kRLoad;
            F->ram_of[(size_t) key] = rs;
            const uint64_t tag = ++F->ah_tag;
            F->rload[(size_t) cls][(size_t) rs].store(tag << 2, std::memory_order_release);
            F->ah_inflight.fetch_add(1, std::memory_order_relaxed);
            ++F->ah_issued;
            {
                std::lock_guard<std::mutex> lk(F->ah_mu);
                F->ah_q.push_back(FastState::AheadJob{cls, rs, la, e, tag});
            }
            queued = true;
        }
    }
    if (queued) F->ah_cv.notify_all();
}

// the LOOKAHEAD reader threads: one queued expert at a time into the RAM slot the service thread claimed for it - unless
// the route got there first and read it itself (the tag's phase moved on), or the slot was reused under a newer tag
void Ds41Model::fast_ahead_reader() {
    FastState* F = fast_;
    for (;;) {
        FastState::AheadJob j;
        {
            std::unique_lock<std::mutex> lk(F->ah_mu);
            F->ah_cv.wait(lk, [&] { return F->ah_quit || !F->ah_q.empty(); });
            if (F->ah_quit) return;
            j = F->ah_q.front();
            F->ah_q.erase(F->ah_q.begin());
        }
        auto& ld = F->rload[(size_t) j.rclass][(size_t) j.rslot];
        uint64_t want = j.tag << 2;
        if (ld.compare_exchange_strong(want, (j.tag << 2) | 1u, std::memory_order_acq_rel)) {
            uint8_t* blob = F->rc[(size_t) j.rclass].base + (size_t) j.rslot * F->rc[(size_t) j.rclass].stride;
            if (j.fill) {
                // a RAM fill reads behind the routes: a chunk at a time, each waiting until no route read is in flight
                // (the SSD serves one stream at a time at full speed; the route's reads are on the token's path)
                const int rch = F->read_chunks;
                for (int role = 0; role < 3; ++role)
                    for (int c = 0; c < rch; ++c) {
                        while (F->disk_busy.load(std::memory_order_acquire) != 0)
                            std::this_thread::sleep_for(std::chrono::microseconds(100));
                        fast_read_part(j.il, j.e, role, blob, c, rch);
                    }
            } else {
                fast_read_expert(j.il, j.e, blob);
            }
            ld.store((j.tag << 2) | 2u, std::memory_order_release);
        }
        F->ah_inflight.fetch_sub(1, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------- between tokens
//
// Every device idle, the service thread caught up: (1) RAM slots of promoted experts free up, disk reads of the
// last token become RAM residents; (2) demotions that landed make their RAM copy live and their VRAM slot free;
// (3) every layer's spares are refilled - from free slots, else by evicting the layer's least-used resident
// (demoted into the RAM tier when it beats the RAM tier's least-used, dropped otherwise); (4) the RAM tier keeps
// a few free slots for disk reads.  The table edits ride one small update kernel at the head of the next token.
}  // namespace mantic::core
