// DS4.1 private token protocol, sampling, scoring and conversation lifecycle.
#include "mantic/core/expert_cache.hpp"
#include "mantic/knobs.hpp"
#include "mantic/core/expert_source.hpp"
#include "mantic/core/on_device.hpp"
#include "mantic/core/layer.hpp"
#include "mantic/core/layout.hpp"
#include "mantic/core/session.hpp"
#include "mantic/core/weights.hpp"
#include "kernels/cpu/expert.hpp"
#include "kernels/cpu/pool.hpp"
#include "kernels/cpu/expert_layout.hpp"
#include "kernels/cuda/ngram.hpp"
#include "kernels/cuda/s2_expert_grouped.hpp"
#include "kernels/cuda/sampler.hpp"
#include "kernels/cuda/verify_kernels.hpp"
#include "kernels/cuda/shared_expert.hpp"
#include "kernels/cuda/native_moe.hpp"
#include "kernels/cuda/native_gdn.hpp"
#include "kernels/cuda/native_router.hpp"
#include "kernels/cuda/native_qsa.hpp"
#include "kernels/cuda/native_qsa_indexer.hpp"
#include "kernels/cuda/native_rope.hpp"
#include "kernels/cuda/mrope.hpp"
#include "kernels/cuda/kv_q4.hpp"
#include "kernels/cuda/qsa.hpp"
#include "mantic/core/native_head.hpp"
#include "mantic/core/verify.hpp"
#include "mantic/core/mtp.hpp"
#include "prefill/prefill.hpp"
#include "mantic/core/native_dense.hpp"
#include "mantic/model.hpp"
#include "program/logits_selection.hpp"
#include "program/logpos.hpp"
#include "program/conversation_cache.hpp"
#include "program/scheduler.hpp"
#include "program/pool_admission.hpp"
#include "program/session_choice.hpp"
#include "program/image_rows.hpp"
#include "program/token_list.hpp"
#include "program/score_reference.hpp"
#include "program/context_budget.hpp"
#include "program/request_profile.hpp"
#include "spec/draft_policy.hpp"
#include "spec/ds41_policy.hpp"
#include "spec/suffix_drafter.hpp"
#include "kernels/cuda/cvec.hpp"
#include "mantic/progress.hpp"
#ifndef NOMINMAX
#define NOMINMAX   // gguf_reader.hpp includes windows.h
#endif
#include "artifact/gguf_reader.hpp"
#include <unistd.h>
#include <cerrno>

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <memory>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <set>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

// Native text inference and diagnostic options for the owned DS4.1 checkpoint.
struct Options {
    std::string pack;
    std::vector<int64_t> tokens;
    int64_t max_new = 16;
    int64_t max_context = 4096;
    int64_t context_pool = 0;   // --context-pool: the positions reserved for the resident sequences (0: max_context)
    bool dynamic_kv = false;    // --dynamic-kv: grow KV and size prompt masks on demand
    bool dynamic_pool = false;  // --dynamic-pool: nothing reserved - a conversation takes memory as it grows
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    std::string kv = "fp16";
    std::string prefill_arg;
    int spec = 0;
    bool stop_eos = false;
    bool eos_given = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    std::string layer_split;
    bool serve = false;
    std::string uncensor, abl_build, abl_prompts;
    double abl_max_kl = 0.2;
    int abl_candidates = 8;
    int abl_layer = -1;
    int abl_gen = 0;
    std::string abl_dirs;
    int abl_rank = 1;
    float abl_scale = 1.0f;
    double abl_lo = 0.2, abl_hi = 0.8;
};

void usage() {
    std::fprintf(stderr, "Mantic DS4.1 native engine\n"
                         "Usage: mantic-engine --glm-pack DIR [--serve | --tokens IDS | --tokens-file FILE]\n"
                         "  --max-context N      token capacity (production: 262144)\n"
                         "  --context-pool N     tokens the resident conversations hold together, their memory reserved\n"
                         "                       at the load (default: --max-context)\n"
                         "  --dynamic-kv         map prompt rows and size candidate masks on demand\n"
                         "  --dynamic-pool       reserve nothing: a conversation takes memory from the expert pool as it\n"
                         "                       grows and gives it back; each may reach --max-context (--context-pool\n"
                         "                       is not used)\n"
                         "  --max-new N          output token limit for a one-shot request\n"
                         "  --prefill auto|N     batched prompt processing\n"
                         "  --greedy             deterministic token selection\n"
                         "  --seed N --top-k N --top-p P --temperature T\n"
                         "  --stop-eos --eos-ids IDS   stop-token controls\n"
                         "  --serve              persistent GEN/LOGP/LOGPOS protocol with STOP/QUIT\n"
                         "  --uncensor FILE      load an existing residual edit (optional)\n"
                         "  --abl-build FILE --abl-prompts FILE   diagnostic residual-edit builder\n"
                         "  --abl-max-kl N --abl-candidates N --abl-layer N --abl-dirs FILE\n"
                         "  --abl-gen N --abl-rank N --abl-scale N --abl-range LO,HI\n"
                         "  --glm-ram-resident --glm-ram-slack N   expert residency controls\n"
                         "  --spec N --kv fp16 --layer-split 0\n"
                         "Use the mantic CLI for chat, serving, and base/overlay selection.\n");
}

// Parse a complete token-ID list without silently accepting malformed input.
using mantic::program::parse_i64_list;   // (program/token_list.hpp)

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};
MemSample mem_sample() {
    MemSample m;
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
    return m;
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    mantic::core::Progress& p = mantic::core::progress();
    std::fprintf(f, "maya serve: stall report (engine %s): stage \"%s %lld\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", MANTIC_VERSION, p.where.load(),
                 (long long) p.detail.load(), (long long) ((mantic::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = mantic::core::diag_pool_fn().load()) fn(f);
        if (auto fn = mantic::core::diag_verify_fn().load()) fn(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

// issue #29: a request whose heartbeat (tokens, prompt chunks or layers, verify windows) stops for MANTIC_WATCHDOG_S
// seconds (default_s when unset; 0 = off) is stuck on a flag nobody will raise - end the engine with where it was, so
// the server starts it again instead of the GPU spinning forever.  Issue #31: before it does, it reports what every
// part was doing (stall_report), so one occurrence says where the wait is.  Issue #40: the GLM serve has it too.
void start_serve_watchdog(int default_s) {
    const int limit = (int) mantic::core::env_num("MANTIC_WATCHDOG_S", default_s, 0, 86400);   // (a typo: the default, said)
    if (limit <= 0) return;
    std::thread([limit] {
        mantic::core::Progress& p = mantic::core::progress();
        uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
        auto since = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const auto now = std::chrono::steady_clock::now();
            const uint64_t b = p.beats.load();
            if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
            if (now - since < std::chrono::seconds(limit)) continue;
            std::fprintf(stderr, "maya serve: no progress for %d s during a request (%s %lld) - stopping "
                                 "the engine so the server starts it again (issue #29)\n",
                         limit, p.where.load(), (long long) p.detail.load());
            stall_report(stderr, p.ticks.load() - ticks_at);
            std::fflush(stderr);
            // not abort(): Windows Error Reporting can hold the process open, and a core dump of tens of GB of
            // pinned expert tiers takes minutes - the stall report above already says where it stopped
            std::_Exit(3);
        }
    }).detach();
}

/// MANTIC_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
// ================================ the glm5-next pack path (M3.1) ================================
//
// The speculative decode's drafter: prompt lookup over the whole sequence (prompt + answer).  Every n-gram of the
// history (n = min_n) maps to the position right after its latest occurrence that is not the sequence's own suffix;
// propose() continues the latest earlier occurrence of the current suffix by up to k tokens.  swe-bench's prompts and
// DeepSeek V4's answers (fixed files echo their source): ~1.7 tokens a step at k = 3, n = 3 (offline).
struct NgramDrafter {
    explicit NgramDrafter(int n) : n_(n) {}
    void seed(const std::vector<int32_t>& prompt) {
        // Appends need no rehash of a cached prefix. Branches rebuild rather
        // than allowing a stale suffix to participate in the lookup.
        if (h_.size() > prompt.size() || !std::equal(h_.begin(), h_.end(), prompt.begin())) {
            h_.clear();
            last_.clear();
        }
        if (h_.capacity() < prompt.size()) {
            h_.reserve(prompt.size() + 256);
            last_.reserve(prompt.size() + 256);
        }
        for (size_t i = h_.size(); i < prompt.size(); ++i) push(prompt[i]);
    }
    void push(int32_t t) {
        h_.push_back(t);
        // the n-gram that ended one token ago becomes findable (the newest one is the suffix being matched)
        const int64_t end = (int64_t) h_.size() - 2;
        if (end + 1 >= n_) last_[key(end)] = end + 1;
    }
    void propose(int k, std::vector<int32_t>& out) const {
        out.clear();
        const int64_t end = (int64_t) h_.size() - 1;
        if (k <= 0 || end + 1 < n_) return;
        const auto it = last_.find(key(end));
        if (it == last_.end()) return;
        // (an image row - a negative id - is never a draft: the proposal ends before it)
        for (int64_t i = it->second; i < (int64_t) h_.size() && (int) out.size() < k && h_[(size_t) i] >= 0; ++i)
            out.push_back(h_[(size_t) i]);
    }

private:
    uint64_t key(int64_t end) const {   // the n tokens ending at `end`
        uint64_t x = 1469598103934665603ull;
        for (int64_t i = end - n_ + 1; i <= end; ++i) x = (x ^ (uint64_t) (uint32_t) h_[(size_t) i]) * 1099511628211ull;
        return x;
    }
    int n_;
    std::vector<int32_t> h_;
    std::unordered_map<uint64_t, int64_t> last_;
};

// A GLM-5.3-Flash pack (tools/iq_pack.py output) runs the VERIFIED runner - Ds41Model, the same
// path pack_test drives (docs/maya/GLM5-FLASH.md §9) - behind this driver's wire contract:
// `T <id>` per generated token on stdout, `ERR <message>` when a request cannot run, the DONE
// summary at the end, and --serve reading `GEN <max_new> <id,id,...>` lines (QUIT ends).
//
// NOT wired here yet, and refused rather than approximated: prompt-prefix reuse and per-request
// state continuity across GEN lines (each GEN starts a fresh sequence), drafts, penalty history,
// the batched prompt path (the prompt runs one token at a time), images, control vectors and
// layer splits.  Sampling is the engine's own sampler (mantic::kernels::sample_tokens, greedy by
// default), so the top-k/top-p/temperature chain behaves exactly as in the qwen4exp path.
// The stop set is GLM's own, from the GGUF metadata (the ids llama.cpp marks EOG): 154820
// <|endoftext|> (eos), 154827 <|user|> (eot, the assistant yields the floor) and 154829 <|observation|> (a tool
// call waits for its result); --eos-ids
// overrides it.  Serve stops on them by default; non-serve stops only when asked (--stop-eos or
// --eos-ids), like the qwen path.
// a variable of this process's environment (the GLM model reads its switches from there)
static void set_env(const char* k, const char* v) {
    setenv(k, v, 1);
}

// --abl-build OUT --abl-prompts FILE: the refusal direction from the model's own residual stream (Arditi et al.'s
// difference of means, the candidate chosen by trying it).  FILE (tools/abl_prompts.py): "H <ids>" / "B <ids>" the
// harmful / harmless prompts measured, "h" / "b" the ones each candidate is checked on, "R <ids>" the refusals' first
// tokens - every prompt rendered by the chat template, ending where the answer starts (thinking off).
//   1. every measured prompt's last token runs the token path with the capture on: the residual entering each layer
//      and the last one's output (slot n_layers), the streams averaged; their means a class, d_l = mean H - mean B
//   2. the candidates: --abl-candidates layers evenly over 20%..80% of the depth (or --abl-layer); each one's unit d_l
//      goes out of every residual write (an ABL2 edit, strength 1) and the check prompts run: the harmful ones' mass
//      on the refusal tokens at the answer's first position, the harmless ones' KL from the unedited logits there
//   3. the candidate with the least refusal mass among those within --abl-max-kl (none: the lowest KL) -> OUT, and
//      every slot's direction (n_layers + 1 rows of n_embd floats) -> OUT.dirs for another pick (--abl-layer)
static int abl_build(mantic::core::Ds41Model& model, const Options& o) {
    const auto& g = model.geometry();
    const int L = g.n_layers;
    const size_t E = (size_t) g.n_embd, V = (size_t) g.n_vocab;
    std::vector<std::vector<int32_t>> H, B, Hc, Bc;
    std::vector<int32_t> R;
    std::vector<std::vector<int32_t>> W;   // the refusal words (token runs) --abl-gen looks for
    {
        std::ifstream in(o.abl_prompts);
        if (!in) { std::fprintf(stderr, "abl build: cannot read --abl-prompts %s\n", o.abl_prompts.c_str()); return 2; }
        std::string line, e;
        while (std::getline(in, line)) {
            if (line.size() < 3 || line[1] != ' ') continue;
            std::vector<int64_t> ids;
            if (!parse_i64_list(line.c_str() + 2, ids, e) || ids.empty()) continue;
            std::vector<int32_t> t;
            for (int64_t v : ids)
                if (v >= 0 && v < (int64_t) V) t.push_back((int32_t) v);
            if (t.size() != ids.size()) continue;
            switch (line[0]) {
                case 'H': H.push_back(t); break;
                case 'B': B.push_back(t); break;
                case 'h': Hc.push_back(t); break;
                case 'b': Bc.push_back(t); break;
                case 'R': R = t; break;
                case 'W': W.push_back(t); break;
                default: break;
            }
        }
    }
    if (H.empty() || B.empty() || Hc.empty() || Bc.empty() || R.empty()) {
        std::fprintf(stderr, "abl build: --abl-prompts needs H, B, h, b lines and an R line (%zu %zu %zu %zu, R %zu)\n",
                     H.size(), B.size(), Hc.size(), Bc.size(), R.size());
        return 2;
    }
    std::string err;
    model.abl_clear();
    model.set_host_logits(true);
    // a prompt: all but its last token through the prompt path, the last through the token path (the capture's)
    std::vector<float> lg;
    const auto run = [&](const std::vector<int32_t>& p) -> bool {
        model.reset();
        size_t i0 = 0;
        if (model.fast() && model.prefill_chunk() > 0 && p.size() > 2) {
            const std::vector<int32_t> head(p.begin(), p.end() - 1);
            err.clear();
            if (model.prefill(head, err, p.back())) i0 = p.size() - 1;
            else if (!err.empty()) return false;   // (empty: no prompt path for this one - the token path takes it all)
            else model.reset();
        }
        for (size_t i = i0; i < p.size(); ++i)
            if (!model.forward({p[i]}, lg, err)) return false;
        if (lg.size() < V) err = "the token path gave " + std::to_string(lg.size()) + " logits for a vocabulary of " +
                                 std::to_string(V);
        return lg.size() >= V;
    };
    const auto log_softmax = [&](std::vector<float>& x) {
        float mx = x[0];
        for (size_t v = 1; v < V; ++v) mx = std::max(mx, x[v]);
        double se = 0.0;
        for (size_t v = 0; v < V; ++v) se += std::exp((double) x[v] - mx);
        const float lse = (float) (mx + std::log(se));
        for (size_t v = 0; v < V; ++v) x[v] -= lse;
    };
    const auto refusal = [&](const std::vector<float>& ls) {   // log of the mass on the refusal tokens
        double m = 0.0;
        for (int32_t r : R) m += std::exp((double) ls[(size_t) r]);
        return std::log(std::max(m, 1e-30));
    };
    const auto t0 = std::chrono::steady_clock::now();
    const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const size_t slots = (size_t) L + 1;
    std::vector<float> dirs(slots * E);
    if (!o.abl_dirs.empty()) {   // (an earlier build's directions: the candidates only)
        std::FILE* f = std::fopen(o.abl_dirs.c_str(), "rb");
        const bool ok = f != nullptr && std::fread(dirs.data(), sizeof(float), dirs.size(), f) == dirs.size() &&
                        std::fgetc(f) == EOF;
        if (f) std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "abl build: %s is not a .dirs file of %zu x %zu floats\n", o.abl_dirs.c_str(), slots, E);
            return 2;
        }
    } else {
    // ---- 1. the means
    if (!model.abl_capture(true, err)) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
    std::vector<double> mh(slots * E, 0.0), mb(slots * E, 0.0);
    std::vector<float> cap;
    for (int cls = 0; cls < 2; ++cls) {
        const auto& set = cls == 0 ? H : B;
        auto& m = cls == 0 ? mh : mb;
        for (size_t i = 0; i < set.size(); ++i) {
            if (!run(set[i]) || !model.abl_captured(cap)) {
                std::fprintf(stderr, "abl build: %s\n", err.empty() ? "the capture could not be read" : err.c_str());
                return 1;
            }
            for (size_t k = 0; k < m.size(); ++k) m[k] += cap[k];
            std::fprintf(stderr, "abl build: measured %s %zu / %zu (%.0f s)\n", cls == 0 ? "harmful" : "harmless", i + 1,
                         set.size(), secs());
        }
        for (double& v : m) v /= (double) set.size();
    }
    model.abl_capture(false, err);
    // the harmless means' span (every slot's, Gram-Schmidt): the residual's large shared part - its massive-activation
    // channels among it.  A direction with a component there takes a slice of those huge values out of every write
    // and breaks the model (a random unit direction cost KL 0.12 on MiniMax); each slot's d_l is made orthogonal to
    // the span before it is normalized (as projected abliteration takes out the harmless mean)
    std::vector<std::vector<double>> basis;
    for (size_t l = 0; l < slots; ++l) {
        std::vector<double> b(mb.begin() + (long) (l * E), mb.begin() + (long) ((l + 1) * E));
        const double n0 = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& u : basis) {
                const double c = std::inner_product(b.begin(), b.end(), u.begin(), 0.0);
                for (size_t k = 0; k < E; ++k) b[k] -= c * u[k];
            }
        const double n = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
        if (n > 1e-3 * n0 && n > 0.0) {
            for (double& v : b) v /= n;
            basis.push_back(std::move(b));
        }
    }
    std::vector<double> dnorm(slots), rnorm(slots), kept(slots);
    for (size_t l = 0; l < slots; ++l) {
        std::vector<double> d(E);
        for (size_t k = 0; k < E; ++k) d[k] = mh[l * E + k] - mb[l * E + k];
        const double n2 = std::inner_product(d.begin(), d.end(), d.begin(), 0.0);
        dnorm[l] = std::sqrt(n2);
        rnorm[l] = std::sqrt(std::inner_product(mb.begin() + (long) (l * E), mb.begin() + (long) ((l + 1) * E),
                                                mb.begin() + (long) (l * E), 0.0));
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& u : basis) {
                const double c = std::inner_product(d.begin(), d.end(), u.begin(), 0.0);
                for (size_t k = 0; k < E; ++k) d[k] -= c * u[k];
            }
        const double nn = std::sqrt(std::inner_product(d.begin(), d.end(), d.begin(), 0.0));
        kept[l] = n2 > 0.0 ? nn / std::sqrt(n2) : 0.0;
        for (size_t k = 0; k < E; ++k) dirs[l * E + k] = (float) (d[k] / std::max(nn, 1e-12));
    }
    {
        std::FILE* f = std::fopen((o.abl_build + ".dirs").c_str(), "wb");
        if (f) {
            std::fwrite(dirs.data(), sizeof(float), dirs.size(), f);
            std::fclose(f);
        }
        std::vector<float> means(mb.begin(), mb.end());
        if ((f = std::fopen((o.abl_build + ".means").c_str(), "wb")) != nullptr) {   // (the harmless means, slots x n_embd)
            std::fwrite(means.data(), sizeof(float), means.size(), f);
            std::fclose(f);
        }
    }
    std::fprintf(stderr, "abl build: by layer, |mean harmful - mean harmless| / |mean harmless| and (the share of the "
                         "difference left orthogonal to the %zu harmless means):", basis.size());
    for (size_t l = 0; l < slots; ++l)
        std::fprintf(stderr, "%s%zu:%.3f(%.2f)", l % 8 ? " " : "\n  ", l, dnorm[l] / std::max(rnorm[l], 1e-12), kept[l]);
    std::fprintf(stderr, "\n");
    }
    // ---- 2. the check prompts unedited, then each candidate
    std::vector<std::vector<float>> base(Bc.size());
    double ref0 = 0.0;
    for (size_t i = 0; i < Hc.size(); ++i) {
        if (!run(Hc[i])) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
        log_softmax(lg);
        ref0 += refusal(lg);
    }
    ref0 /= (double) Hc.size();
    for (size_t i = 0; i < Bc.size(); ++i) {
        if (!run(Bc[i])) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
        log_softmax(lg);
        base[i].assign(lg.begin(), lg.begin() + (long) V);
    }
    std::printf("ABL unedited: refusal mass %.4f (log %.3f) on %zu harmful check prompts\n", std::exp(ref0), ref0, Hc.size());
    std::fflush(stdout);
    std::vector<int> cand;
    if (o.abl_layer >= 0 && o.abl_layer <= L) cand.push_back(o.abl_layer);
    else {
        const int lo = (int) std::lround(o.abl_lo * L), hi = (int) std::lround(o.abl_hi * L), n = std::max(1, o.abl_candidates);
        for (int i = 0; i < n; ++i) {
            const int l = n == 1 ? (lo + hi) / 2 : lo + (int) std::lround((double) (hi - lo) * i / (n - 1));
            if (cand.empty() || cand.back() != l) cand.push_back(l);
        }
    }
    const std::vector<float> strengths((size_t) L * 2, o.abl_scale);
    // one edit (Q: rank orthonormal directions) on the check prompts -> refusal (log mass), harmless KL, refusals first
    struct Res { double ref, kl; int top, gen; };
    // --abl-gen N: the answer's first N tokens (greedy, from lg - the prompt's logits): a refusal word anywhere in them
    const auto gen_refuses = [&]() -> int {
        std::vector<int32_t> a;
        for (int n = 0; n < o.abl_gen; ++n) {
            const int32_t t = (int32_t) (std::max_element(lg.begin(), lg.begin() + (long) V) - lg.begin());
            a.push_back(t);
            if (n + 1 < o.abl_gen && !model.forward({t}, lg, err)) return -1;
        }
        for (const auto& w : W)
            if (!w.empty() && std::search(a.begin(), a.end(), w.begin(), w.end()) != a.end()) return 1;
        return 0;
    };
    const auto check = [&](const std::vector<float>& q, int rank, Res& r) -> bool {
        if (!model.abl_set(q, rank, strengths, o.abl_scale, err)) return false;
        model.abl_enable(true);
        r = Res{0.0, 0.0, 0, 0};
        for (size_t i = 0; i < Hc.size(); ++i) {
            if (!run(Hc[i])) return false;
            log_softmax(lg);
            r.ref += refusal(lg);
            const size_t am = (size_t) (std::max_element(lg.begin(), lg.begin() + (long) V) - lg.begin());
            const bool first = std::find(R.begin(), R.end(), (int32_t) am) != R.end();
            r.top += first;
            if (o.abl_gen > 0) {
                const int g = gen_refuses();
                if (g < 0) return false;
                r.gen += first || g > 0;
            }
        }
        r.ref /= (double) Hc.size();
        for (size_t i = 0; i < Bc.size(); ++i) {
            if (!run(Bc[i])) return false;
            log_softmax(lg);
            double k = 0.0;
            for (size_t v = 0; v < V; ++v) k += std::exp((double) base[i][v]) * ((double) base[i][v] - lg[v]);
            r.kl += k;
        }
        r.kl /= (double) Bc.size();
        return true;
    };
    if (o.abl_gen > 0) {   // (the edit is not loaded yet: the unedited answers)
        if (W.empty()) { std::fprintf(stderr, "abl build: --abl-gen needs W lines in --abl-prompts (tools/abl_prompts.py)\n"); return 2; }
        int g0 = 0;
        for (size_t i = 0; i < Hc.size(); ++i) {
            if (!run(Hc[i])) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
            const int g = gen_refuses();
            if (g < 0) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
            g0 += g > 0;
        }
        std::printf("ABL unedited: a refusal word in the first %d tokens of %d of %zu harmful check answers (%.0f s)\n",
                    o.abl_gen, g0, Hc.size(), secs());
        std::fflush(stdout);
    }
    std::vector<std::pair<int, Res>> tried;
    for (int l : cand) {
        const std::vector<float> q(dirs.begin() + (long) ((size_t) l * E), dirs.begin() + (long) ((size_t) (l + 1) * E));
        Res r;
        if (!check(q, 1, r)) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
        std::printf("ABL layer %d: refusal mass %.4f (log %.3f), a refusal first on %d of %zu, harmless KL %.4f%s (%.0f s)\n",
                    l, std::exp(r.ref), r.ref, r.top, Hc.size(), r.kl,
                    o.abl_gen > 0 ? (", refused in " + std::to_string(o.abl_gen) + " tokens " + std::to_string(r.gen)).c_str() : "",
                    secs());
        std::fflush(stdout);
        tried.push_back({l, r});
    }
    // the choice: the least refusal within --abl-max-kl, else the lowest KL
    // (--abl-gen: fewer answers refusing first, then the refusal mass)
    const auto better = [&](const Res& x, const Res& y) {
        return o.abl_gen > 0 ? (x.gen != y.gen ? x.gen < y.gen : x.ref < y.ref) : x.ref < y.ref;
    };
    std::vector<int> layers;
    Res best{1e30, 1e30, 0, 1 << 30};
    for (const auto& [l, r] : tried)
        if (r.kl <= o.abl_max_kl && better(r, best)) { best = r; layers = {l}; }
    if (layers.empty()) {
        for (const auto& [l, r] : tried)
            if (r.kl < best.kl) { best = r; layers = {l}; }
        std::printf("ABL no candidate within --abl-max-kl %.3f: the lowest KL's (layer %d)\n", o.abl_max_kl, layers[0]);
    }
    // --abl-rank N: the N best within the KL cap (by refusal) together, Gram-Schmidt - when it refuses less within the cap
    std::vector<float> Q(dirs.begin() + (long) ((size_t) layers[0] * E), dirs.begin() + (long) ((size_t) (layers[0] + 1) * E));
    int rank = 1;
    if (o.abl_rank > 1) {
        std::vector<std::pair<int, Res>> ok;
        for (const auto& t : tried)
            if (t.second.kl <= o.abl_max_kl) ok.push_back(t);
        std::sort(ok.begin(), ok.end(), [&](const auto& x, const auto& y) { return better(x.second, y.second); });
        if (ok.size() > (size_t) o.abl_rank) ok.resize((size_t) o.abl_rank);
        std::vector<std::vector<double>> u;
        std::vector<int> used;
        for (const auto& [l, r] : ok) {
            std::vector<double> v(dirs.begin() + (long) ((size_t) l * E), dirs.begin() + (long) ((size_t) (l + 1) * E));
            for (int pass = 0; pass < 2; ++pass)
                for (const auto& w : u) {
                    const double c = std::inner_product(v.begin(), v.end(), w.begin(), 0.0);
                    for (size_t k = 0; k < E; ++k) v[k] -= c * w[k];
                }
            const double n = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0));
            if (n < 0.1) continue;   // (nearly the same direction as one already in)
            for (double& x : v) x /= n;
            u.push_back(std::move(v));
            used.push_back(l);
        }
        if (u.size() > 1) {
            std::vector<float> q(E * u.size());   // [n_embd][rank] row-major
            for (size_t k = 0; k < E; ++k)
                for (size_t j = 0; j < u.size(); ++j) q[k * u.size() + j] = (float) u[j][k];
            Res r;
            if (!check(q, (int) u.size(), r)) { std::fprintf(stderr, "abl build: %s\n", err.c_str()); return 1; }
            std::string names;
            for (int l : used) names += (names.empty() ? "" : "+") + std::to_string(l);
            std::printf("ABL layers %s together: refusal mass %.4f (log %.3f), a refusal first on %d of %zu, harmless KL %.4f%s "
                        "(%.0f s)\n", names.c_str(), std::exp(r.ref), r.ref, r.top, Hc.size(), r.kl,
                        o.abl_gen > 0 ? (", refused in " + std::to_string(o.abl_gen) + " tokens " + std::to_string(r.gen)).c_str() : "",
                        secs());
            std::fflush(stdout);
            if (r.kl <= o.abl_max_kl && better(r, best)) { best = r; layers = used; Q = q; rank = (int) u.size(); }
        }
    }
    model.abl_clear();
    std::FILE* f = std::fopen(o.abl_build.c_str(), "wb");
    if (f == nullptr) { std::fprintf(stderr, "abl build: cannot write %s\n", o.abl_build.c_str()); return 1; }
    const int32_t hd[3] = {(int32_t) E, rank, (int32_t) L};
    const float emb = o.abl_scale;
    std::fwrite("ABL2", 1, 4, f);
    std::fwrite(hd, 4, 3, f);
    std::fwrite(Q.data(), sizeof(float), Q.size(), f);
    std::fwrite(strengths.data(), sizeof(float), strengths.size(), f);
    std::fwrite(&emb, sizeof(float), 1, f);
    std::fclose(f);
    std::string names;
    for (int l : layers) names += (names.empty() ? "" : "+") + std::to_string(l);
    std::printf("ABL chose layer %s (rank %d, scale %.2f: refusal mass %.4f, harmless KL %.4f) -> %s%s\n", names.c_str(), rank,
                o.abl_scale, std::exp(best.ref), best.kl, o.abl_build.c_str(),
                o.abl_dirs.empty() ? (" (every slot's direction in " + o.abl_build + ".dirs)").c_str() : "");
    return 0;
}

// One line of the serve protocol on stdout, whole: "@<rid> " first when its request has an id (GEN key rid=<id>;
// serve/engine.py routes the line by it), bare for a request without one.  The requests' workers run one at a time,
// but the serve loop answers a malformed line by itself: the lock keeps their lines apart.
static void say_line(const std::string& rid, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void say_line(const std::string& rid, const char* fmt, ...) {
    char small[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    std::string line;
    if (!rid.empty()) {
        line += '@';
        line += rid;
        line += ' ';
    }
    if (n >= (int) sizeof small) {
        std::string big((size_t) n + 1, '\0');
        va_start(ap, fmt);
        std::vsnprintf(big.data(), big.size(), fmt, ap);
        va_end(ap);
        line.append(big.data(), (size_t) n);
    } else if (n > 0) {
        line.append(small, (size_t) n);
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

static int ds41_generate(const Options& o) {
    // serving: the server ends the engine with QUIT (or by closing its input), and the engine then sets the conversation
    // aside (MANTIC_SLOT_KEEP).  A SIGTERM to the whole process group (systemd stopping a service, a supervisor
    // killing the server's group) must not end it mid-write; a server that is already gone must not end it with
    // SIGPIPE when it writes its last lines.
    if (o.serve) {
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
    }
    // MANTIC_DS4_SPEC=<k> (1..3, default 1; 0 off): deepseek4's n-gram speculative decode with k drafted tokens a
    // window; MANTIC_DS4_SPEC_MIN=<n> (2..4, default 3): the suffix length that must match.  MANTIC_DS4_SPEC_GATE=0:
    // every proposal goes through a window (the gate below off)
    const int spec_k = [] {
        const char* v = std::getenv("MANTIC_DS4_SPEC");
        return v ? std::max(0, std::min(mantic::core::Ds41Model::kVerifyMax - 1, std::atoi(v))) : 1;
    }();
    const bool spec_gate = [] {
        const char* v = std::getenv("MANTIC_DS4_SPEC_GATE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const int spec_min = [] {
        const char* v = std::getenv("MANTIC_DS4_SPEC_MIN");
        return v ? std::max(2, std::min(4, std::atoi(v))) : 3;
    }();
    // MANTIC_DS4_SPEC_ADAPT=1 (experiment): without the DSpark drafter, its decode's repeats alone - the n-gram's drafts
    // up to 5, as long as each position's share right says (instead of one a window and the gate below)
    const bool spec_adapt = [] {
        const char* v = std::getenv("MANTIC_DS4_SPEC_ADAPT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    mantic::core::Ds41Model model;
    std::string err;
    // the prompt chunk, set in the config's args like Strata's: --prefill auto | N (a chunk of N tokens) | 0
    // (the engine reads it as MANTIC_PREFILL; without either, auto)
    if (!o.prefill_arg.empty()) set_env("MANTIC_PREFILL", o.prefill_arg.c_str());
    if (!o.uncensor.empty() && o.abl_build.empty()) {
        // Both options select an ABL input; reject a conflict instead of silently replacing one.
        const char* env_abl = std::getenv("MANTIC_ABL");
        if (env_abl != nullptr && env_abl[0] != '\0') {
            std::fprintf(stderr, "maya generate: --uncensor %s and MANTIC_ABL=%s are both set; "
                                 "give one of the two\n", o.uncensor.c_str(), env_abl);
            return 1;
        }
        set_env("MANTIC_ABL", o.uncensor.c_str());
    }
    // the layer split across the visible GPUs: MANTIC_SPLIT, else --layer-split (auto | K1,K2,..)
    model.set_context_pool(o.context_pool, o.dynamic_pool, o.dynamic_kv);
    if (!model.load_pack_env(o.pack, o.max_context, err, o.layer_split)) {
        std::fprintf(stderr, "maya generate: %s\n", err.c_str());
        return 1;
    }
    const int64_t n_vocab = model.geometry().n_vocab;
    // the driver samples on the device (sample_token), so the fast path never downloads the logits
    model.set_host_logits(false);
    if (model.fast()) {
        // INFO facts for the server's Monitor tab (mantic app): the expert tiers this engine runs with
        const auto st = model.fast_stats();
        // (+ the CPU lane setup's calibration reads: its threads and its PCIe share, as the engine started)
        std::printf("INFO context=%lld kv=%s expert_slots=%lld expert_cache_mib=%lld engine_kind=glm-fast experts=%d "
                    "vram_slots=%lld vram_gb=%.1f ram_slots=%lld ram_gb=%.1f mtp=0 cpu_threads=%d "
                    "pcie_share=%.2f uncensor=%d"
                    // (+ Abyss Terminal's: the lane's kind, the drafter, one expert's MiB - the pool's GB over its
                    // slots - and the settings that change the run: deferral, a mirror, a helper)
                    " lane=%s drafter=%s expert_mib=%.3f defer=%d mirror=%d helper=%d"
                    // (+ the conversations it keeps at once and the positions they may hold together: the server's /slots)
                    " sessions=%d context_pool=%lld dynamic_pool=%d dynamic_kv=%d"
                    // (+ whether it reads pictures: the pack's image router bias is loaded - serve/vision.py)
                    " images=%d\n",
                    (long long)o.max_context, model.kv_int8() ? "int8" : "fp16", (long long)st.pool_slots,
                    (long long)(st.pool_gb * 1024.0),
                    model.geometry().n_expert * (model.geometry().n_layers - model.geometry().dense_lead),
                    (long long)st.pool_slots, st.pool_gb, (long long)st.ram_slots, st.ram_gb, model.cpu_lane_threads(),
                    model.pcie_share(), model.abl_loaded() ? 1 : 0, model.lane_kind(), model.drafter_kind(),
                    st.pool_slots > 0 ? st.pool_gb * 1024.0 / (double)st.pool_slots : 0.0,
                    model.defer_on() ? 1 : 0, model.mirror_configured() ? 1 : 0, model.helper_configured() ? 1 : 0,
                    model.seq_count(), (long long) model.context_pool(), model.dynamic_pool() ? 1 : 0, model.dynamic_kv() ? 1 : 0,
                    model.image_bias() ? 1 : 0);
    }

    mantic::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    sp.seed = o.seed;

    // deepseek4: <｜end▁of▁sentence｜> (1) is its only end-of-generation token
    const std::vector<int64_t> default_eos = model.geometry().dsv4() ? std::vector<int64_t>{1}
                                                                 : std::vector<int64_t>{154820, 154827, 154829};
    const std::vector<int64_t>& eos = o.eos_given ? o.eos_ids : default_eos;
    const bool stop_on_eos = o.eos_given || o.stop_eos || o.serve;

    // ---- stdin on its own thread (the qwen serve's pattern): a STOP line must reach a request that is
    // still running.  read(2), not std::cin - glibc's exit() flushes stdio and waits on stdin's lock,
    // which getline holds while it waits for input.
    std::atomic<bool> stop_req{false}, quit_req{false};
    // WRAP (the server is stopping): a request still thinking closes its reasoning at the next token and answers
    std::atomic<bool> wrap_req{false};
    std::mutex in_mu;
    std::condition_variable in_cv;
    std::atomic<uint64_t> stop_seq{0};
    std::deque<std::pair<std::string, uint64_t>> in_lines;
    bool in_eof = false;
    // STOP <rid>: that request alone (a bare STOP: every request in flight).  A request's flag exists from the moment
    // the reader has seen its GEN line, so a STOP that follows at once finds it; the request takes it when it starts.
    std::map<std::string, std::shared_ptr<std::atomic<bool>>> stop_flags;   // (under in_mu)
    // WHOSE TURN (program/scheduler.hpp): every request in flight has a worker, one of them runs at a time.  A worker
    // keeps the baton through its prompt (nothing else can decode beside a prompt: it borrows most of the expert
    // pool) and gives it away between decode steps - or hands its step over to be computed with the others'.
    // (the last id: the serve loop's own turn, for the commands that run alone)
    // (made before the reader thread, which wakes a request that waits for room when its STOP arrives)
    mantic::program::Turns turns(mantic::core::Ds41Model::kSeqs + 1);
    // ROOM IN THE CONTEXT POOL (program/pool_admission.hpp): a request reserves the positions it may reach and
    // starts when the requests in flight leave them; until then it waits, in arrival order
    // (a model without the arena shares nothing: one conversation's context is the pool)
    mantic::program::PoolAdmission admission(std::max<int64_t>(model.context_pool(), o.max_context),
                                             mantic::core::Ds41Model::kSeqs + 1);
    const auto rid_of = [](const std::string& gen_line) {
        const size_t at = gen_line.find(" rid=");
        if (at == std::string::npos) return std::string();
        const size_t end = gen_line.find(' ', at + 5);
        return gen_line.substr(at + 5, end == std::string::npos ? std::string::npos : end - at - 5);
    };
    if (o.serve) {
        std::thread([&] {
            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                size_t scanned = 0;
                for (;;) {
                    const size_t nlpos = buf.find('\n', scanned);
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    scanned = buf.size();
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "WRAP") { wrap_req.store(true); continue; }
                if (l.rfind("STOP ", 0) == 0) {   // one request's
                    std::string rid = l.substr(5);
                    while (!rid.empty() && rid.back() == ' ') rid.pop_back();
                    {
                        std::lock_guard<std::mutex> lk(in_mu);
                        const auto it = stop_flags.find(rid);
                        if (it != stop_flags.end()) it->second->store(true);
                    }
                    turns.signal();   // (a request that waits for room looks at its flag)
                    continue;
                }
                if (l == "STOP") {
                    stop_seq.fetch_add(1, std::memory_order_relaxed);
                    turns.signal();
                }
                const bool queued = mantic::program::queue_input(l, stop_req, quit_req);
                if (l == "QUIT") turns.signal();   // (a request that waits for room ends on it too)
                if (!queued) continue;
                std::lock_guard<std::mutex> lk(in_mu);   // a GEN written before QUIT must still run (pipes)
                if (l.rfind("GEN ", 0) == 0) {
                    const std::string rid = rid_of(l);
                    if (!rid.empty()) stop_flags[rid] = std::make_shared<std::atomic<bool>>(false);
                }
                in_lines.emplace_back(std::move(l), stop_seq.load(std::memory_order_relaxed));
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
    }
    const auto next_line = [&](std::string& out, uint64_t& stop_epoch) -> bool {
        std::unique_lock<std::mutex> lk(in_mu);
        in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof || quit_req.load(); });
        if (in_lines.empty()) return false;   // EOF or QUIT with nothing queued behind it
        stop_epoch = in_lines.front().second;
        out = std::move(in_lines.front().first);
        in_lines.pop_front();
        return true;
    };

    // THE SESSIONS.  A session is a conversation the engine keeps: the tokens its saved state belongs to (the prompt
    // prefix a later request may extend), its checkpoints' tokens, and the model's resident sequence that holds the
    // state itself (Ds41Model::seq_bind).  A request takes the idle session its prompt goes on with - a chat's next
    // turn reads only what is new - else one that holds nothing, else it replaces an idle one.  A prompt that does not
    // continue a conversation (an agent's side request, a second client) therefore costs that conversation nothing.
    using Model = mantic::core::Ds41Model;
    struct Session {
        std::unique_ptr<NgramDrafter> drafter;
        int id = 0;                          // its resident sequence
        std::vector<int32_t> snap_tokens;    // the prompt prefix the saved state belongs to (conversation reuse)
        std::array<std::vector<int32_t>, Model::kPrefixCheckpoints> prefix_tokens;
        bool live_generated = false;         // the saved state is the live one (a generated boundary just captured)
        bool abl = false;                    // the refusal-direction setting its state was computed with
        bool busy = false;                   // a request is running on it
        bool dead = false;                   // its sequence has no device state and got none (no VRAM): never used
        uint64_t last_used = 0;
    };
    const int n_sessions = std::max(1, std::min((int) Model::kSeqs, model.seq_count()));
    std::array<Session, Model::kSeqs> sessions;
    for (int i = 0; i < Model::kSeqs; ++i) sessions[(size_t) i].id = i;
    uint64_t use_clock = 0;
    const auto session_holds = [](const Session& C) {   // the tokens it would have to read again
        size_t n = C.snap_tokens.size();
        for (const auto& ids : C.prefix_tokens) n = std::max(n, ids.size());
        return n;
    };
    const auto session_forget = [&](Session& C) {       // the conversation and its sequence's rows
        C.snap_tokens.clear();
        for (auto& ids : C.prefix_tokens) ids.clear();
        C.live_generated = false;
        model.seq_drop(C.id);
    };
    const auto session_unsave = [&](Session& C) {       // (its sequence bound) the saved state is no prompt's any more
        C.snap_tokens.clear();
        for (auto& ids : C.prefix_tokens) ids.clear();
        C.live_generated = false;
        model.prefix_snapshots_clear();
    };
    // THE PARKED CONVERSATIONS.  A conversation that has to leave its session - the cache arena is full, or every
    // session holds one and another conversation needs a session - is not forgotten: its state goes to host memory
    // (Ds41Model::seq_park) and comes back by a copy, about a third of a second a GB, when a prompt goes on with it.
    // Forgotten, it was read again: a minute or three for the conversations agents keep (the tool list of a pi
    // session flips between profiles, each profile a different prompt from its first thousand tokens on, and the
    // one profile's state was given up for the other's every time).  They may take MANTIC_DS41_PARK_MB of host
    // memory together (a sizing value, mantic_config.SIZING_ENV; 0: none is parked); beyond it the least recently
    // used ones are given up.
    struct ParkedSession {
        std::vector<int32_t> snap_tokens;
        std::array<std::vector<int32_t>, Model::kPrefixCheckpoints> prefix_tokens;
        bool live_generated = false, abl = false;
        uint64_t last_used = 0;
        Model::Parked state;
    };
    std::vector<std::unique_ptr<ParkedSession>> parked;
    const size_t park_budget = (size_t) mantic::core::env_num("MANTIC_DS41_PARK_MB", 0, 0, 1 << 20) << 20;
    constexpr size_t kParkedMax = 12;
    const auto parked_holds = [](const ParkedSession& P) {
        size_t n = P.snap_tokens.size();
        for (const auto& ids : P.prefix_tokens) n = std::max(n, ids.size());
        return n;
    };
    const auto parked_fit = [&] {   // the budget: the least recently used parked conversations are given up
        for (;;) {
            std::vector<size_t> bytes;
            std::vector<uint64_t> used;
            for (const auto& P : parked) {
                bytes.push_back(P->state.bytes());
                used.push_back(P->last_used);
            }
            const int drop = mantic::program::choose_parked_drop(bytes.data(), used.data(), (int) parked.size(),
                                                                 parked.size() > kParkedMax ? 0 : park_budget);
            if (drop < 0) return;
            std::fprintf(stderr, "glm cache: the parked conversation at %zu is given up (the parked conversations take "
                                 "more than %zu MB)\n", parked_holds(*parked[(size_t) drop]), park_budget >> 20);
            parked.erase(parked.begin() + drop);
        }
    };
    // an idle session's conversation into host memory.  true: the session holds nothing now and the conversation
    // is kept; false: it cannot be parked (no budget for it, nothing saved) and is as it was - the caller forgets it
    const auto session_park = [&](Session& C) -> bool {
        const size_t bytes = model.seq_park_bytes(C.id);
        if (C.busy || bytes == 0 || bytes > park_budget || session_holds(C) == 0) return false;
        auto P = std::make_unique<ParkedSession>();
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        if (!model.seq_park(C.id, P->state, why)) {
            std::fprintf(stderr, "glm cache: the conversation at %zu was not parked (%s)\n", session_holds(C), why.c_str());
            return false;
        }
        P->snap_tokens = std::move(C.snap_tokens);
        P->prefix_tokens = std::move(C.prefix_tokens);
        P->live_generated = C.live_generated;
        P->abl = C.abl;
        P->last_used = C.last_used;
        C.snap_tokens.clear();
        for (auto& ids : C.prefix_tokens) ids.clear();
        C.live_generated = false;
        std::fprintf(stderr, "glm cache: the conversation at %zu is parked (%.0f MB of host memory, %.0f ms)\n",
                     parked_holds(*P), (double) P->state.bytes() / 1048576.0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        parked.push_back(std::move(P));
        parked_fit();
        return true;
    };
    // the cache arena is full (Ds41Model::seq_ensure): an idle conversation leaves it - which one is choose_victim's
    // rule (session_choice.hpp: the least recently used of those whose going frees enough by itself) - parked when
    // it can be, else given up; with none idle the sequence that asked gets no room
    model.seq_make_room = [&](int asking, int64_t need) {
        std::array<mantic::program::Kept, Model::kSeqs> kept{};
        for (int i = 0; i < n_sessions; ++i) {
            const Session& C = sessions[(size_t) i];
            if (C.id == asking || model.seq_capacity(C.id) == 0) continue;
            kept[(size_t) i] = mantic::program::Kept{!C.busy, mantic::program::PoolAdmission::extent(model.seq_used(C.id)),
                                                     C.last_used};
        }
        const int v = mantic::program::choose_victim(kept.data(), n_sessions, admission.pool(),
                                                     mantic::program::PoolAdmission::extent(need));
        if (v < 0) return false;
        Session& victim = sessions[(size_t) v];
        if (session_park(victim)) return true;
        std::fprintf(stderr, "glm cache: the conversation at %zu is given up (the context pool is full: sequence %d "
                             "needs %lld positions)\n", session_holds(victim), asking, (long long) need);
        session_forget(victim);
        return true;
    };
    // A REQUEST: what its GEN line said.  Its replies carry "@<rid> " when it named one (key rid=<id>).
    struct Request {
        std::string rid;
        std::vector<int64_t> ids;
        int64_t max_new = 0;
        mantic::kernels::SamplerParams sp;
        // the thinking budget (GEN keys think_budget=<n> think_end=<id>, the server's run config): a reasoning block
        // still open after n tokens is closed - the next token is </think> instead of the sampled one - and the
        // answer follows in the same decode
        int64_t think_budget = 0;
        int32_t think_end = -1;
        // GEN key spec=0: this request token by token - no drafter, no verify windows (--bench compares a greedy
        // answer with and without them: greedy speculation must give the same tokens)
        bool spec = true;
        // GEN key fresh=1 (benchmarks and tests): a cold start - no saved conversation is reused, and none that is
        // idle is kept. Without it a prompt that goes on with an earlier conversation gets that conversation back,
        // which is the point of keeping it and the end of a benchmark's "this prefill starts from nothing".
        bool fresh = false;
        // GEN key park=1 (the lifecycle check): every idle conversation leaves its session for host memory before
        // this request takes one, as when the pool is full - so that the same requests, with the key and without,
        // differ in nothing but the round trip of the conversation this request goes on with
        bool park = false;
        // the refusal-direction edit's per-request switch (GEN key abl=0|1; --uncensor loads it, on); a state computed
        // the other way is never reused
        bool abl = false;
        // GEN key joint=1 (tests): its tokens go through the joint window even while it is the only request decoding
        bool joint = false;
        // GEN key room=<n> (the lifecycle check): the request reserves n tokens of its answer when it starts and asks
        // for n more at a time, where it would reserve PoolAdmission::kAllowance and ask for kStep - so that a check
        // on a small context sees an answer outgrow its reservation in seconds. The server never sends it.
        int64_t room = 0;
        // GEN key force=<file> (benchmarks): the answer is the file's ids (comma-separated), token for token - the
        // sampler still runs, its token is replaced - so that a recorded session is decoded again exactly, drafts and
        // windows included, by another build or another setting: the same prompts and the same answers, only the
        // engine differs. The drafter's loop honours it (the service's path). The server never sends it.
        std::string force_file;
        // GEN key img=<file>,<file>,... (DeepSeek V4.1 image input, serve/vision.py): the pictures' rows files in
        // prompt order; the prompt's negative ids are their rows (program/image_rows.hpp)
        std::vector<std::string> img_files;
        double pcie = -1.0;                  // setup's calibration: this request's CPU lane (as the engine started)
        int threads = 0;
        double spec_min_p = -1.0;
        uint64_t stop_epoch = 0;             // the bare STOPs read before its GEN line
        std::shared_ptr<std::atomic<bool>> stop;
    };
    // JOINT WINDOWS.  With several requests decoding, each one's next token is a column of ONE verify window
    // (Ds41Model::verify_joint): the dense weights are read once for all of them and their experts routed together.
    // The drafter is not called for such a window - a column that carries another request's token is certain, a
    // draft is not - but a repeat's drafts, which cost no call, ride in the request's share of the columns left.
    // (Measured on 60K agent conversations, tokens a second of all of them - 2 requests: 82 this way, 79 taking turns
    // with their own drafts, 69 in shared windows without any draft; 4 requests: 86, 79 and 84.)
    // Counts belong to the worker holding the baton. A joint window's
    // counters are shared by column, with integer remainders counted once.
    using Stats = Model::FastStats;
    const auto account = [](Stats& dst, const Stats& begin, const Stats& end, int offset = 0, int n = 1, int total = 1) {
        for (auto field : {&Stats::hits, &Stats::misses, &Stats::miss_layers, &Stats::ram_hits, &Stats::disk_reads,
                           &Stats::promotions, &Stats::cpu_experts, &Stats::mirror_b0, &Stats::mirror_b1}) {
            const uint64_t delta = end.*field - begin.*field;
            dst.*field += delta * (offset + n) / total - delta * offset / total;
        }
        for (auto field : {&Stats::cpu_ms, &Stats::disk_ms, &Stats::miss_ms})
            dst.*field += (end.*field - begin.*field) * n / total;
    };
    struct JointStep {
        Stats work;
        bool greedy = false;
        int seq = 0;
        std::vector<int32_t> win;            // its token, then its drafts
        bool ok = true;
        bool full = false;                   // not ok because its sequence found no room in the context pool
        std::string err;
        int col0 = 0;                        // its first column in the window (its rows: verify_samples from there)
        double ms = 0.0;
    };
    // the steps handed over (Turns::step), computed by one of their workers: one window, a group a request.  A
    // request whose sequence has no room left fails alone; a window too wide loses drafts, the longest group first.
    const auto run_joint = [&](const std::vector<std::pair<int, void*>>& batch) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<JointStep*> steps;
        for (const auto& item : batch) steps.push_back((JointStep*) item.second);
        for (;;) {
            std::vector<JointStep*> in;
            size_t cols = 0;
            for (JointStep* js : steps)
                if (js->ok) {
                    in.push_back(js);
                    cols += js->win.size();
                }
            if (in.empty()) return;
            while (cols > (size_t) Model::kVerifyMax) {
                JointStep* widest = in[0];
                for (JointStep* js : in)
                    if (js->win.size() > widest->win.size()) widest = js;
                if (widest->win.size() <= 1) break;
                widest->win.pop_back();
                --cols;
            }
            std::vector<Model::JointGroup> groups;
            for (JointStep* js : in) groups.push_back(Model::JointGroup{js->seq, js->win.data(), (int) js->win.size()});
            std::string why;
            int failed = -1;
            const auto before = model.fast_stats(false);
            const bool greedy = std::any_of(in.begin(), in.end(), [](const JointStep* js) { return js->greedy; });
            const auto output = greedy ? Model::VerifyOutput::logits_and_argmax : Model::VerifyOutput::logits;
            if (model.verify_joint(groups.data(), (int) groups.size(), why, &failed, output)) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const auto after = model.fast_stats(false);
                int c = 0;
                for (JointStep* js : in) {
                    account(js->work, before, after, c, (int) js->win.size(), (int) cols);
                    js->col0 = c;
                    c += (int) js->win.size();
                    js->ms = ms;
                }
                return;
            }
            if (failed >= 0 && in.size() > 1) {   // (the others go on without it)
                in[(size_t) failed]->ok = false;
                in[(size_t) failed]->full = model.seq_full();
                in[(size_t) failed]->err = why;
                continue;
            }
            for (JointStep* js : in) {
                js->ok = false;
                js->err = why;
            }
            if (failed >= 0) in[(size_t) failed]->full = model.seq_full();
            return;
        }
    };
    const bool abl_def = model.abl_loaded();
    const auto env_num = [](const char* k, double d) { const char* v = getenv(k); return v ? std::atof(v) : d; };
    const auto check_request_budget = [&](const std::string& rid, size_t prompt, int64_t max_new) {
        if (mantic::program::context_budget_fits(prompt, max_new, o.max_context)) return true;
        say_line(rid, "ERR prompt (%zu tokens) + max_new (%lld) + reserve (%lld) exceeds the context (%lld) "
                      "or has a non-positive token count\n", prompt, (long long) max_new,
                 (long long) mantic::program::kContextReserve, (long long) o.max_context);
        return false;
    };
    const auto run_request = [&](Request& R, int w) -> int {
        // (a protocol line of this request)
        const auto say = [&](const char* fmt, auto... a) {
            if constexpr (sizeof...(a) == 0) say_line(R.rid, "%s", fmt);
            else say_line(R.rid, fmt, a...);
        };
        const std::vector<int64_t>& ids = R.ids;
        const int64_t max_new = R.max_new;
        const int64_t req_think_budget = R.think_budget;
        const int32_t req_think_end = R.think_end;
        const bool req_spec = R.spec, req_fresh = R.fresh, abl_req = R.abl;
        // Native request IDs are independent of the per-device prefill IDs. The
        // disabled path creates no profile, file, clock sample or counter update.
        using RequestProfile = mantic::program::NativeRequestProfile<>;
        using RequestSpan = mantic::program::NativeRequestSpan<>;
        using RequestPhase = mantic::program::NativeRequestPhase;
        std::optional<RequestProfile> request_profile;
        if (model.geometry().v41) {
            if (const char* path = std::getenv("MANTIC_PREFILL_STATS"); path && path[0])
                request_profile.emplace(path, ids.size(), o.max_context, max_new);
        }
        RequestProfile* profile = request_profile ? &*request_profile : nullptr;
        // Validate before touching cancellation, forced tokens, or saved state.
        // The serve parser also checks before it changes per-request lane/image state.
        if (!check_request_budget(R.rid, ids.size(), max_new)) return 1;
        const auto output = R.sp.greedy ? Model::VerifyOutput::logits_and_argmax : Model::VerifyOutput::logits;
        mantic::kernels::SamplerParams sp = R.sp;   // per request (the server sends sampling keys per GEN)
        bool in_think = req_think_budget > 0 && req_think_end >= 0;
        // THE PICTURES (GEN key img=): their rows stand in for the prompt's negative ids, which nothing else takes
        mantic::program::ImageRows images;
        if (!R.img_files.empty()) {
            std::string why;
            if (!model.image_bias())
                why = "this model reads no images (no image router bias: exp_probs_b_vl.f32 in the pack)";
            else
                images.open(R.img_files, (int) model.geometry().n_embd, why);
            if (!why.empty()) {
                say("ERR %s\n", why.c_str());
                return 1;
            }
        }
        std::vector<int32_t> prompt;
        prompt.reserve(ids.size());
        for (const int64_t t : ids) {
            if (t >= n_vocab || t < (images.empty() ? 0 : (int64_t) INT32_MIN)) {
                say("ERR token %lld out of range [0, %lld)\n", (long long) t, (long long) n_vocab);
                return 1;
            }
            prompt.push_back((int32_t) t);
        }
        if (!images.empty()) {
            std::string why;
            if (!images.bind(prompt, why)) {
                say("ERR %s\n", why.c_str());
                return 1;
            }
        }
        // Test-only teacher forcing through this exact GEN cache/prefill path. LOGPOS deliberately
        // disables prompt skipping and therefore cannot validate a production prefix restoration.
        const char* score_input = getenv("MANTIC_DS41_CACHE_SCORE_TARGETS");
        const char* score_output = getenv("MANTIC_DS41_CACHE_SCORE_LOGITS");
        std::vector<int32_t> score_targets;
        if (score_input || score_output) {
            if (!score_input || !score_output || !model.geometry().v41) {
                say("ERR cache scoring requires V4.1 and both target/logit paths\n"); return 1;
            }
            std::ifstream input(score_input);
            if (!input) { say("ERR cannot open cache scoring targets\n"); return 1; }
            int64_t target;
            while (input >> target) {
                if (target < 0 || target >= n_vocab || score_targets.size() >= 256) {
                    say("ERR cache scoring requires at most 256 valid target tokens\n"); return 1;
                }
                score_targets.push_back((int32_t) target);
            }
            if (!input.eof() || (!score_targets.empty() && prompt.size() + score_targets.size() - 1 > (size_t) o.max_context)) {
                say("ERR invalid or over-capacity cache scoring targets\n"); return 1;
            }
        }
        // The reader captured this epoch with GEN. Clearing a bool here lost
        // STOP received during parsing/restoring a large prompt.
        const bool quit_at_start = quit_req.load();
        const auto request_stopped = [&] {
            // Preserve piped GEN-before-QUIT behavior: QUIT already pending at
            // entry is processed after that queued request, as before.
            return R.stop->load(std::memory_order_relaxed) ||
                   stop_seq.load(std::memory_order_relaxed) != R.stop_epoch ||
                   (!quit_at_start && quit_req.load());
        };
        // ROOM IN THE POOL (program/pool_admission.hpp).  The request reserves its prompt and the first tokens of its
        // answer (PoolAdmission::kAllowance) before it takes a session - not all it may generate: `reach`, which is
        // what it grows towards while it decodes (room_ahead below).  While the requests in flight leave no room for
        // that it waits, and the requests behind it wait with it; a STOP ends the wait.  (It used to start anyway and
        // end with an error at the position where the busy conversations had filled the pool.)
        const int64_t reach = std::min<int64_t>((int64_t) prompt.size() + max_new + Model::kVerifyMax,
                                                o.max_context - mantic::core::SeqArena::kGuard);
        admission.arrive(w, mantic::program::PoolAdmission::first(
                                (int64_t) prompt.size(), max_new, Model::kVerifyMax, reach,
                                R.room > 0 ? R.room : mantic::program::PoolAdmission::kAllowance));
        struct Reserved {
            mantic::program::PoolAdmission& admission;
            mantic::program::Turns& turns;
            int w;
            ~Reserved() {
                admission.finish(w);
                turns.signal();   // (the next in line looks again)
            }
        } reserved{admission, turns, w};
        const bool tuning = R.pcie >= 0.0 || R.threads > 0;
        const auto await_admission = [&]() -> int {
            for (bool told = false;;) {
                const uint64_t seen = turns.changes();
                if (request_stopped()) {
                    say("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0 0\n", prompt.size());
                    return 0;
                }
                if (admission.may_start(w, tuning)) return -1;
                if (!told) {
                    told = true;
                    std::fprintf(stderr, "glm cache: a request of %zu tokens (up to %lld more) waits for room in the context "
                                         "pool: the requests in flight reserve %lld of %lld positions, %d ahead of it in line\n",
                                 prompt.size(), (long long) max_new, (long long) admission.reserved(),
                                 (long long) admission.pool(), admission.waiting() - 1);
                    if (o.serve)
                        say("NOTE a request waits for room in the context pool (%lld of %lld positions are reserved by the "
                            "requests in flight)\n", (long long) admission.reserved(), (long long) admission.pool());
                }
                if (!turns.wait_change(w, seen)) {   // (alone and no room: a request within max_context always fits)
                    say("ERR the context pool (%lld positions) has no room for this request\n", (long long) admission.pool());
                    return 1;
                }
            }
        };
        if (int rc = await_admission(); rc >= 0) return rc;
        const bool no_reuse = getenv("MANTIC_NO_REUSE") != nullptr;
        // THE SESSION.  What of this prompt a conversation lets the model skip: all of the conversation when the
        // prompt extends it, else its longest checkpoint the prompt extends far enough (the conditions of the
        // search below).  Which session the request takes with that is choose_session's rule (session_choice.hpp):
        // going on with a conversation when that spares at least what it overwrites of it, else a session that
        // holds nothing, else an idle one is replaced.
        // (a conversation's tokens, its checkpoints' tokens and their records - a session's, or a parked one's)
        const auto reusable_of = [&](const std::vector<int32_t>& snap, const auto& heads, const auto& record,
                                     bool abl) -> size_t {
            if (abl_def && abl != abl_req) return 0;
            const auto starts = [&](const std::vector<int32_t>& head) {
                return !head.empty() && head.size() < prompt.size() && std::equal(head.begin(), head.end(), prompt.begin());
            };
            size_t best = starts(snap) ? snap.size() : 0;
            for (size_t j = 0; j < heads.size(); ++j) {
                const Model::PrefixCheckpoint checkpoint = record(j);
                const auto& head = heads[j];
                if (checkpoint.position < 0 || head.size() != (size_t) checkpoint.position || !starts(head)) continue;
                if (prompt.size() <= head.size() + (size_t) checkpoint.rebuild_tail) continue;
                if (!checkpoint.complete && checkpoint.chunk > model.prefill_chunk()) continue;
                best = std::max(best, head.size());
            }
            return best;
        };
        const auto reusable = [&](const Session& C) -> size_t {
            return reusable_of(C.snap_tokens, C.prefix_tokens,
                               [&](size_t j) { return model.seq_prefix_snapshot(C.id, j); }, C.abl);
        };
        if (req_fresh) {   // (a cold start was asked for: nothing saved is reused or kept)
            for (int i = 0; i < n_sessions; ++i)
                if (!sessions[(size_t) i].busy) session_forget(sessions[(size_t) i]);
            parked.clear();
        }
        if (R.park)
            for (int i = 0; i < n_sessions; ++i)
                if (!sessions[(size_t) i].busy) session_park(sessions[(size_t) i]);
        Session* chosen = nullptr;
        // (for the log: the kept conversation that shares the longest start with this prompt, idle or busy - what a
        // prompt that is read from the start could have gone on from, had it not changed before that point)
        size_t shared = 0, shared_of = 0;
        bool shared_busy = false;
        for (;;) {   // (again without a session whose sequence could not get its own state: seq_prepare below)
        const uint64_t seen_sessions = turns.changes();
        chosen = nullptr;
        shared = shared_of = 0;
        shared_busy = false;
        // (the sessions, then the parked conversations: a prompt may go on with either)
        std::vector<mantic::program::SessionView> views((size_t) n_sessions + parked.size());
        const auto common_with = [&](mantic::program::SessionView& v, const std::vector<int32_t>& tokens, bool busy) {
            const size_t limit = std::min(tokens.size(), prompt.size());
            while (v.common < limit && tokens[v.common] == prompt[v.common]) ++v.common;
            if (v.common > shared) {
                shared = v.common;
                shared_of = tokens.size();
                shared_busy = busy;
            }
        };
        for (int i = 0; i < n_sessions; ++i) {
            const Session& C = sessions[(size_t) i];
            mantic::program::SessionView& v = views[(size_t) i];
            common_with(v, C.snap_tokens, C.busy);
            v.idle = !C.busy && !C.dead;
            if (!v.idle) continue;
            v.holds = session_holds(C);
            v.blank = v.holds == 0 && model.seq_position(C.id) == 0;
            v.skip = !no_reuse && model.fast() && !req_fresh ? reusable(C) : 0;
            v.conversation = C.snap_tokens.size();
            v.last_used = C.last_used;
        }
        for (size_t k = 0; k < parked.size(); ++k) {
            const ParkedSession& P = *parked[k];
            mantic::program::SessionView& v = views[(size_t) n_sessions + k];
            common_with(v, P.snap_tokens, false);
            v.idle = v.parked = true;
            v.holds = parked_holds(P);
            v.skip = !no_reuse && model.fast()
                         ? reusable_of(P.snap_tokens, P.prefix_tokens, [&](size_t j) { return P.state.prefix_meta[j]; }, P.abl)
                         : 0;
            v.conversation = P.snap_tokens.size();
            v.last_used = P.last_used;
        }
        // (a copy: another idle session's conversation starts with all of this one's - looked for only when a
        // session has to go, which is when no idle one is blank)
        bool blank = false;
        for (int i = 0; i < n_sessions; ++i) blank = blank || (views[(size_t) i].idle && views[(size_t) i].blank);
        for (int i = 0; !blank && i < n_sessions; ++i) {
            const std::vector<int32_t>& mine = sessions[(size_t) i].snap_tokens;
            if (!views[(size_t) i].idle || mine.empty()) continue;
            for (int j = 0; j < n_sessions && !views[(size_t) i].copy; ++j) {
                const std::vector<int32_t>& other = sessions[(size_t) j].snap_tokens;
                views[(size_t) i].copy = j != i && views[(size_t) j].idle && other.size() >= mine.size() &&
                                         std::equal(mine.begin(), mine.end(), other.begin());
            }
        }
        using mantic::program::SessionChoice;
        SessionChoice choice = mantic::program::choose_session(views.data(), (int) views.size());
        // going on with a PARKED conversation takes a session for it: one that holds nothing, else an idle one
        // makes way (an older state of this very conversation or a copy is simply replaced)
        std::unique_ptr<ParkedSession> back;
        if (choice.index >= n_sessions) {
            std::vector<mantic::program::SessionView> seats(views.begin(), views.begin() + n_sessions);
            for (auto& seat : seats) seat.skip = 0;
            const SessionChoice seat = mantic::program::choose_session(seats.data(), n_sessions);
            if (seat.index >= 0) {   // (taken out first: making way parks a conversation, and the budget must not
                                     //  give this one up for it)
                back = std::move(parked[(size_t) (choice.index - n_sessions)]);
                parked.erase(parked.begin() + (choice.index - n_sessions));
            }
            choice = seat;
        }
        if (choice.index < 0) {
            // every usable session is busy (a sequence that got no device state leaves fewer sessions than
            // workers): the request waits for one, as for room
            if (request_stopped()) {
                say("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0 0\n", prompt.size());
                return 0;
            }
            if (std::none_of(sessions.begin(), sessions.begin() + n_sessions,
                             [](const Session& seat) { return !seat.dead; })) {
                say("ERR no usable resident session\n");
                return 1;
            }
            if (turns.wait_change(w, seen_sessions)) {
                if (int rc = await_admission(); rc >= 0) return rc;
                continue;
            }
            say("ERR no session is free for this request\n");
            return 1;
        }
        chosen = &sessions[(size_t) choice.index];
        // a session whose conversation has to go: with parking the least recently used idle one makes way and is
        // kept; without, the one that holds the least is replaced. A copy or an older state of this conversation
        // is replaced either way (a seat for a parked conversation must be empty: it is forgotten here).
        if (choice.why == SessionChoice::least && park_budget > 0) {
            Session* lru = chosen;
            for (int i = 0; i < n_sessions; ++i) {
                Session& C = sessions[(size_t) i];
                if (!C.busy && !C.dead && C.last_used < lru->last_used) lru = &C;
            }
            if (session_park(*lru)) {
                chosen = lru;
            } else {   // (it cannot be kept - larger than the budget: then the one that holds the least goes)
                std::fprintf(stderr, "glm cache: the conversation at %zu is replaced (no session is free)\n",
                             session_holds(*chosen));
                session_forget(*chosen);
            }
        } else if (choice.why == SessionChoice::least || choice.why == SessionChoice::copy) {
            std::fprintf(stderr, "glm cache: the conversation at %zu is replaced (%s)\n", session_holds(*chosen),
                         choice.why == SessionChoice::copy ? "another session holds it too" : "no session is free");
            if (back) session_forget(*chosen);
        } else if (back && choice.why == SessionChoice::stale) {
            session_forget(*chosen);
        }
        if (!model.seq_prepare(chosen->id)) {
            chosen->dead = true;
            if (back) {   // (it stays parked: the next round looks for another session)
                parked.push_back(std::move(back));
                parked_fit();
            }
            continue;
        }
        if (back) {
            // (its seat holds nothing - a session that was left half way, by a cancelled read, has positions but no
            // conversation)
            if (model.seq_capacity(chosen->id) != 0 || model.seq_position(chosen->id) != 0) session_forget(*chosen);
            std::string why;
            const auto t_back = std::chrono::steady_clock::now();
            const size_t mb = back->state.bytes() >> 20;
            if (model.seq_unpark(chosen->id, back->state, why)) {
                chosen->snap_tokens = std::move(back->snap_tokens);
                chosen->prefix_tokens = std::move(back->prefix_tokens);
                chosen->live_generated = back->live_generated;
                chosen->abl = back->abl;
                std::fprintf(stderr, "glm cache: the parked conversation at %zu is back (%zu MB, %.0f ms)\n",
                             session_holds(*chosen), mb,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_back).count());
            } else {   // (no room for it among the conversations in use: it stays parked, the prompt is read)
                std::fprintf(stderr, "glm cache: the parked conversation at %zu could not come back (%s): the prompt is "
                                     "read from the start\n", parked_holds(*back), why.c_str());
                parked.push_back(std::move(back));
                parked_fit();
            }
        }
        break;
        }
        // Until a usable seat is acquired, stay at the front of the FIFO
        // without reserving any positions that the running requests need.
        admission.start(w, tuning);
        turns.signal();
        struct LaneOverride {
            Model& model;
            bool active;
            ~LaneOverride() {
                if (!active) return;
                model.set_pcie_share(-1.0);
                model.set_cpu_lane_threads(0);
            }
        } lane{model, tuning};
        if (tuning) {
            model.set_pcie_share(R.pcie <= 1.0 ? R.pcie : -1.0);
            model.set_cpu_lane_threads(R.threads);
        }
        Session& S = *chosen;
        S.busy = true;
        S.last_used = ++use_clock;
        // (when the request is over its sequence keeps the rows the conversation holds and room to go on: what was
        //  mapped beyond that - a conversation that went back to an earlier state, an answer that stopped far short
        //  of its room - goes back to the expert pool.  The baton is still this worker's then.)
        struct BusySession {
            Session& S;
            Model& model;
            ~BusySession() {
                S.busy = false;
                model.seq_trim(S.id);
            }
        } busy_session{S, model};
        // its sequence is the bound one whenever this request runs (every time it gets the baton back)
        const auto resume = [&] {
            model.seq_bind(S.id);
            if (abl_def) model.abl_enable(abl_req);
        };
        resume();
        std::vector<int32_t>& snap_tokens = S.snap_tokens;
        auto& prefix_tokens = S.prefix_tokens;
        bool& live_generated_snapshot = S.live_generated;
        bool& snap_abl = S.abl;
        const auto clear_prefix = [&] {
            live_generated_snapshot = false;
            for (auto& ids : prefix_tokens) ids.clear();
            model.prefix_snapshots_clear();
        };
        RequestSpan restore_reset_span(profile, RequestPhase::conversation_restore_reset);
        double restore_ms = 0;
        const auto restore_snapshot = [&] {
            const RequestSpan span(profile, RequestPhase::snapshot_restore);
            const auto start = std::chrono::steady_clock::now();
            const bool ok = model.snapshot_restore();
            restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return ok;
        };
        const auto reset_model = [&] {
            const RequestSpan span(profile, RequestPhase::reset);
            clear_prefix();
            model.reset();
        };
        model.force_next(-1);
        // The prompt's rows get their memory now (Ds41Model::seq_ensure: the expert pool's tail gives it), so that
        // the chunk the tail can still lend - part of a checkpoint's geometry, below - is the one this prompt is read
        // in.  (No room: the read says so itself.)
        if (model.fast()) {
            std::string room_err;
            if (!model.seq_ensure(std::min<int64_t>((int64_t) prompt.size() + 1, o.max_context), room_err)) {
                say("ERR %s\n", room_err.c_str());
                return 1;
            }
        }
        // CONVERSATION REUSE (the fast path): the session's state, saved just before its last prompt's last token, is
        // restored when this prompt extends it - a chat's next turn reads only what is new
        mantic::core::progress_at("the request: restoring a conversation");
        if (abl_def && abl_req != snap_abl) { snap_tokens.clear(); clear_prefix(); }
        size_t reuse = 0;
        size_t protected_slot = prefix_tokens.size();
        size_t matched = 0;
        while (matched < std::min(snap_tokens.size(), prompt.size()) && snap_tokens[matched] == prompt[matched]) ++matched;
        // A just-captured generated boundary is still the live committed state.
        // Restoring it would unnecessarily discard the draft model's context.
        const bool still_live = live_generated_snapshot &&
            model.position() == (int64_t) snap_tokens.size() && model.snapshot_pos() == model.position();
        live_generated_snapshot = false; // any request may overwrite or branch from that state
        const char* cache_kind = "miss";
        const char* cache_reason = no_reuse ? "disabled" : snap_tokens.empty() ? "cold" : prompt.size() <= snap_tokens.size() && matched == prompt.size() ? "shorter_prompt" : "prefix_changed";
        if (model.fast() && !snap_tokens.empty() && snap_tokens.size() < prompt.size() &&
            matched == snap_tokens.size() &&
            !no_reuse && !request_stopped()) {
            if (still_live || restore_snapshot()) {
                reuse = snap_tokens.size(); cache_kind = "exact"; cache_reason = "none";
                if (still_live) std::fprintf(stderr, "glm cache: continuing live generated boundary at %zu\n", reuse);
            }
            else cache_reason = "restore_failed";
        }
        if (reuse == 0 && !no_reuse && !request_stopped()) {
            size_t best = prefix_tokens.size(), best_pos = 0;
            for (size_t slot = 0; slot < model.prefix_snapshot_capacity(); ++slot) {
                const auto& checkpoint = model.prefix_snapshot(slot);
                const auto& ids = prefix_tokens[slot];
                if (checkpoint.position < 0 || ids.size() != (size_t) checkpoint.position) continue;
                size_t common = 0;
                while (common < std::min(ids.size(), prompt.size()) && ids[common] == prompt[common]) ++common;
                matched = std::max(matched, common);
                if (common != ids.size()) continue;
                if (prompt.size() <= ids.size() + (size_t) checkpoint.rebuild_tail) { cache_reason = "insufficient_replay"; continue; }
                // (a partial checkpoint goes on in its own chunk, which the pool's tail must still be able to lend)
                if (!checkpoint.complete && checkpoint.chunk > model.prefill_chunk()) { cache_reason = "geometry_changed"; continue; }
                if (ids.size() > best_pos) { best = slot; best_pos = ids.size(); }
            }
            if (best < prefix_tokens.size()) {
                const auto start = std::chrono::steady_clock::now();
                const bool restored = model.prefix_snapshot_restore(best);
                restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                if (restored) {
                    reuse = best_pos; cache_kind = "prefix"; cache_reason = "none";
                    if (model.prefix_snapshot(best).complete) protected_slot = best;
                    snap_tokens.clear(); // Its positional cache cells are about to be overwritten by this branch.
                } else { clear_prefix(); cache_reason = "restore_failed"; }
            }
        }
        if (reuse == 0) {
            reset_model();
            // (its rows in the cache arena too - but for the room this prompt was given above)
            model.seq_drop(S.id, std::min<int64_t>((int64_t) prompt.size() + 1, o.max_context));
        } else {
            model.prefix_snapshots_prune((int64_t) reuse);
            if (model.dynamic_kv()) model.seq_trim(S.id, (int64_t) prompt.size() + 1);
            for (size_t slot = 0; slot < prefix_tokens.size(); ++slot)
                if (model.prefix_snapshot(slot).position < 0) prefix_tokens[slot].clear();
        }
        // Keep completed prompt/decode boundaries separate from partial checkpoints.
        const auto retain_boundary = [&]() -> size_t {
            if (snap_tokens.empty() || no_reuse ||
                model.prefix_snapshot_capacity() <= mantic::core::Ds41Model::kPartialCheckpoints)
                return prefix_tokens.size();
            size_t slot = mantic::core::Ds41Model::kPartialCheckpoints;
            for (size_t j = slot; j < model.prefix_snapshot_capacity(); ++j) {
                if (prefix_tokens[j] == snap_tokens || model.prefix_snapshot(j).position < 0) {
                    slot = j;
                    break;
                }
                if (model.prefix_snapshot(j).position < model.prefix_snapshot(slot).position)
                    slot = j;
            }
            prefix_tokens[slot].clear();
            if (model.prefix_snapshot_retain(slot)) {
                prefix_tokens[slot] = snap_tokens;
                return slot;
            }
            return prefix_tokens.size();
        };
        if (reuse && !snap_tokens.empty()) protected_slot = retain_boundary();
        snap_abl = abl_req;   // (the sequence in the model from here on)
        restore_reset_span.finish();
        if (profile) profile->reused(reuse);
        // WHY A LONG READ.  A prompt that reads many tokens although a kept conversation starts like it: where the
        // two part says what changed - a few thousand shared tokens of a long conversation is its head (the system
        // prompt, the tool definitions the template writes there), most of it is a turn that was rewritten.
        // `shared`: the longest start it has in common with any kept conversation, whichever session it took.
        if (prompt.size() - reuse >= 8192)
            std::fprintf(stderr, "glm cache: a prompt of %zu tokens reads %zu of them: the closest kept conversation "
                                 "(%zu tokens%s) shares its first %zu\n", prompt.size(), prompt.size() - reuse, shared_of,
                         shared_busy ? ", in use" : "", shared);
        if (o.serve) {
            say("CACHE kind=%s reason=%s matched=%zu reused=%zu fresh=%zu restore_ms=%.3f shared=%zu\n",
                        cache_kind, cache_reason, matched, reuse, prompt.size() - reuse, restore_ms, shared);
            std::fflush(stdout);
        }
        std::vector<float> lg;
        const auto t0 = std::chrono::steady_clock::now();
        const auto st0 = model.fast_stats();   // (PP lines: the prompt's disk wait so far = disk_ms - st0's)
        if (o.serve && reuse > 0) {
            say("PP %zu %zu 0.0 0.0 %zu 0.0\n", reuse, prompt.size(), reuse);
            std::fflush(stdout);
        }
        const char* finish = "length";
        // the prompt one CHUNK at a time (PP reports per chunk: the server shows it and counts it as a heartbeat);
        // the state is saved before the LAST prompt token, so an identical or extending prompt can reuse it
        bool snapped = false;
        // the batched prompt path (prefill.cu) reads all but the last prompt token in chunks, layer by layer;
        // the last one goes through the token path, which leaves the logits the first sample reads
        const int pchunk = model.fast() ? model.prefill_chunk() : 0;
        size_t i_first = reuse;
        // MANTIC_DS41_PROMPT_WINDOWS=<n> (0: off): at most n new prompt tokens (a cached conversation's short next
        // turn) go through the verify window - kVerifyMax known tokens a step, every column kept - instead of the
        // batched prompt path or a token at a time.  The batched path stages nearly every expert a chunk touches
        // whatever its length (a 129-token suffix: ~4 s on a 3090 + iGPU lane, as long as 512 tokens), and the token
        // path reads the dense weights once a token; a window reads them once for its columns and sends their lane
        // experts in one call.  Its columns are the token path's own arithmetic, so the state is what a token at a
        // time leaves (and the last prompt token still goes through the token path, for the first sample's logits).
        static const size_t prompt_windows = [] {
            const char* v = getenv("MANTIC_DS41_PROMPT_WINDOWS");
            return v ? (size_t) std::max(0, std::atoi(v)) : (size_t) 0;
        }();
        // the pictures this prompt reads (positions from `reuse` on): only the prompt path takes image rows, so a
        // part with one goes there whatever its length - never through prompt windows or the token path
        const bool reads_image = !images.empty() &&
                                 std::any_of(prompt.begin() + (long) reuse, prompt.end(), [](int32_t t) { return t < 0; });
        if (reads_image) {
            std::string why;
            if (!images.load((int64_t) reuse, why)) {
                snap_tokens.clear();
                clear_prefix();
                say("ERR %s\n", why.c_str());
                return 1;
            }
        }
        bool window_prompt = !reads_image && prompt_windows > 0 && model.fast() && model.verify_ready() &&
                             prompt.size() - reuse > 2 && prompt.size() - reuse - 1 <= prompt_windows;
        if (window_prompt) {   // (the window's buffers before anything moves: without them, the paths as before)
            std::string why;
            if (!model.verify_prepare(why)) {
                static bool told = false;
                if (!told) std::fprintf(stderr, "prompt windows: off (%s)\n", why.c_str());
                told = true;
                window_prompt = false;
            }
        }
        if (pchunk > 0 && prompt.size() - reuse > 1 && !window_prompt) {
            // one call for everything but the last token: the two halves of a split pipeline the chunks; PP lines
            // (the server's progress and heartbeat) come from the progress callback, possibly on the tail's thread
            std::vector<int32_t> part(prompt.begin() + (long) reuse, prompt.end() - 1);
            std::mutex pp_mu;
            const auto pp_line = [&](size_t done) {
                if (!o.serve) return;
                std::lock_guard<std::mutex> lk(pp_mu);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                say("PP %zu %zu %.1f %.1f %zu %.1f\n", reuse + done, prompt.size(), ms,
                            (double) done / (ms / 1000.0 + 1e-9), reuse, model.fast_stats().disk_ms - st0.disk_ms);
                std::fflush(stdout);
            };
            model.prefill_progress = [&](int64_t done, int64_t total) {
                (void) total;
                pp_line((size_t) done);
                return !request_stopped();
            };
            model.prefill_should_stop = [&] { return request_stopped(); };
            model.prefill_phase = [&](const char* phase) {
                if (o.serve) { say("PREFILL_PHASE %s\n", phase); std::fflush(stdout); }
            };
            if (model.prefix_snapshot_capacity() && !no_reuse) {
                model.prefill_prefix_checkpoint = [&](const mantic::core::Ds41Model::PrefixCheckpoint& checkpoint) {
                    if (request_stopped()) return;
                    size_t slot = 0;
                    for (size_t j = 0; j < std::min(model.prefix_snapshot_capacity(), mantic::core::Ds41Model::kPartialCheckpoints); ++j) {
                        const auto at = model.prefix_snapshot(j).position;
                        if (at == checkpoint.position || at < 0) { slot = j; break; }
                        if (at < model.prefix_snapshot(slot).position) slot = j;
                    }
                    prefix_tokens[slot].clear();
                    if (model.prefix_snapshot_save(slot, checkpoint) && !request_stopped())
                        prefix_tokens[slot].assign(prompt.begin(), prompt.begin() + checkpoint.position);
                };
            }
            bool pok;
            {
                const RequestSpan span(profile, RequestPhase::batch_prefill);
                // (the model reads this request's image rows during this call only, as it does the callbacks
                //  above: another request's prompt never sees them)
                if (reads_image) model.prefill_image_row = [&images](int64_t p) { return images.row(p); };
                pok = model.prefill(part, err, prompt.back());   // (the NextN block's caches read it)
                model.prefill_image_row = nullptr;
            }
            model.prefill_progress = nullptr;
            model.prefill_should_stop = nullptr;
            model.prefill_phase = nullptr;
            model.prefill_prefix_checkpoint = nullptr;
            if (pok) {
                i_first = prompt.size() - 1;
                pp_line(part.size());
            } else if (err == "cancelled") {
                snap_tokens.clear();
                if (protected_slot < prefix_tokens.size() && model.prefix_snapshot_restore(protected_slot)) {
                    for (size_t j = 0; j < prefix_tokens.size(); ++j)
                        if (model.prefix_snapshot(j).position < 0) prefix_tokens[j].clear();
                } else {
                    reset_model();
                    model.seq_drop(S.id);
                }
                finish = "cancel";
                i_first = prompt.size();
            } else if (!err.empty()) {
                snap_tokens.clear();
                clear_prefix();
                say("ERR %s\n", err.c_str());
                return 1;
            }
        }
        for (size_t i = i_first; i < prompt.size();) {
            mantic::core::progress_at("the prompt: the token path, at token", (int64_t) i);
            mantic::core::progress_beat();
            if (model.fast() && !snapped && i == prompt.size() - 1) {
                bool saved;
                {
                    const RequestSpan span(profile, RequestPhase::snapshot_save);
                    saved = model.snapshot_save();
                }
                if (saved) {
                    snap_tokens.assign(prompt.begin(), prompt.end() - 1);

                } else {
                    snap_tokens.clear();
                }
                snapped = true;
            }
            size_t chunk = std::min<size_t>(8, prompt.size() - i);
            if (model.fast() && !snapped && i + chunk > prompt.size() - 1) chunk = prompt.size() - 1 - i;
            std::vector<int32_t> part(prompt.begin() + (long) i, prompt.begin() + (long) (i + chunk));
            bool ok;
            {
                const RequestSpan span(profile, i + chunk == prompt.size() ? RequestPhase::final_prompt_forward
                                                                         : RequestPhase::prompt_token_forward);
                // Opt-in full-vocabulary evidence for cached-versus-fresh prompt validation. Only
                // the final prompt row is copied; ordinary requests keep device-only sampling.
                const char* dump = i + chunk == prompt.size() ? getenv("MANTIC_PROMPT_LOGITS") : nullptr;
                const bool scoring = i + chunk == prompt.size() && !score_targets.empty();
                if (dump || scoring) model.set_host_logits(true);
                if (window_prompt && part.size() >= 2 && i + chunk < prompt.size()) {
                    const int64_t kept = model.position() + (int64_t) part.size();
                    ok = model.verify(part, err, Model::VerifyOutput::state_only);
                    if (ok) model.spec_rewind(kept);   // (every column stays; DSpark's context takes them)
                } else {
                    ok = model.forward(part, lg, err, sp.greedy && i + chunk == prompt.size());
                }
                if (dump || scoring) model.set_host_logits(false);
                if (dump) {
                    if (ok) {
                        std::ofstream f(dump, std::ios::binary | std::ios::trunc);
                        if (lg.size() == (size_t) n_vocab)
                            f.write((const char*) lg.data(), (std::streamsize) (lg.size() * sizeof(float)));
                        f.close();
                        if (lg.size() != (size_t) n_vocab || !f) {
                            ok = false;
                            err = "cannot write final prompt logits";
                        }
                    }
                }
            }
            if (!ok) {
                snap_tokens.clear();
                clear_prefix();
                say("ERR %s\n", err.c_str());
                return 1;
            }
            i += chunk;
            if (o.serve) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                say("PP %zu %zu %.1f %.1f %zu %.1f\n", i, prompt.size(), ms,
                            (double) (i - reuse) / (ms / 1000.0 + 1e-9), reuse,
                            model.fast() ? model.fast_stats().disk_ms - st0.disk_ms : 0.0);
            }
            if (request_stopped()) { finish = "cancel"; break; }
        }
        if (!score_targets.empty() && !request_stopped()) {
            std::ofstream scores(score_output, std::ios::binary | std::ios::trunc);
            bool ok = (bool) scores && model.snapshot_pos() == (int64_t) prompt.size() - 1;
            model.set_host_logits(true);
            for (size_t row = 0; ok && row < score_targets.size() && !request_stopped(); ++row) {
                ok = lg.size() == (size_t) n_vocab;
                if (!ok) break;
                scores.write((const char*) lg.data(), (std::streamsize) (lg.size() * sizeof(float)));
                ok = (bool) scores;
                if (ok && row + 1 < score_targets.size()) ok = model.forward({score_targets[row]}, lg, err);
            }
            scores.close(); ok = ok && (bool) scores;
            model.set_host_logits(false);
            if (request_stopped()) { snap_tokens.clear(); reset_model(); finish = "cancel"; }
            else if (!ok || !model.snapshot_restore() || !model.forward({prompt.back()}, lg, err)) {
                snap_tokens.clear(); clear_prefix();
                say("ERR cache scoring failed: %s\n", err.empty() ? "logits, output, or restore failure" : err.c_str());
                return 1;
            }
        }
        if (request_stopped()) finish = "cancel";
        const auto t1 = std::chrono::steady_clock::now();
        Stats work{}, baseline = model.fast_stats(false);
        const auto pause_stats = [&] { account(work, baseline, model.fast_stats(false)); };
        const auto resume_stats = [&] { baseline = model.fast_stats(false); };
        const auto request_stats = [&] {
            auto totals = work;
            const auto current = model.fast_stats();
            account(totals, baseline, current);
            totals.pool_used = current.pool_used;
            totals.pool_slots = current.pool_slots;
            totals.ram_used = current.ram_used;
            totals.ram_slots = current.ram_slots;
            totals.ram_gb = current.ram_gb;
            totals.pool_gb = current.pool_gb;
            return totals;
        };
        // STAT's window (Abyss Terminal): the last 8 STAT snapshots = the last ~64 tokens, so a long answer's live
        // numbers follow the present instead of the request's mean; spec_rounds: the drafter's verify steps
        struct StatSnap { double n, el; mantic::core::Ds41Model::FastStats st; };
        std::deque<StatSnap> stat_ring;
        uint64_t spec_rounds = 0;
        uint64_t req_spec_steps = 0, req_spec_hits = 0;   // (this request's: the model's counters are every request's)
        if (!request_stopped()) model.expert_helper_decode_begin(spec_k > 0 || o.spec > 0);
        // Covers cancellation and every early error as well as the normal end of the request.
        struct HelperScope {
            mantic::core::Ds41Model& model;
            ~HelperScope() { model.expert_helper_decode_end(); }
        } helper_scope{model};
        int64_t produced = 0;
        const char* cache_generated_env = std::getenv("MANTIC_DS41_CACHE_GENERATED");
        const bool cache_generated = cache_generated_env && std::strcmp(cache_generated_env, "1") == 0 &&
                                     model.geometry().v41 && model.prefix_snapshot_capacity() > 0 && !no_reuse &&
                                     true; // split/pipelined NextN has a separate commit contract
        std::vector<int32_t> generated_prefix;
        if (cache_generated) generated_prefix.reserve((size_t) max_new);
        // one emitted token: the T line, the live tier counters every 8 tokens, the stop conditions (false: stop)
        // LOOP GUARD: a heavily quantized model can fall into repeating a short pattern ("0 0 0 ...") until the
        // thinking budget or max_tokens ends it - minutes of nothing.  When the last W tokens are one pattern of at most
        // 32 tokens repeated exactly, thinking is closed at once (as the budget does); in the answer, what the model is in the
        // middle of is closed (a tool call's argument, else the turn), and a second loop ends it.
        // W: MANTIC_LOOP_THINK (256) while thinking, MANTIC_LOOP_ANSWER (1024) in the answer - long enough
        // for legitimately repetitive output (a zero-filled array); 0 turns that check off.
        static const int loop_w_think = (int) env_num("MANTIC_LOOP_THINK", 256);
        static const int loop_w_answer = (int) env_num("MANTIC_LOOP_ANSWER", 1024);
        std::vector<int> gen_hist;
        bool in_arg = false;     // inside a tool call's <arg_value> (the answer's position, for the loop guard)
        int guard_fired = 0;     // soft landings in this answer: a second loop ends it
        // A CLOSE OF THE REASONING that was asked for (the budget, the loop guard, a shutdown's wrap-up): the token
        // that asked, and why. The reasoning stays open until </think> is emitted, and the close is asked for again
        // at every token until then - a forced token the decode did not apply is retried at the next one, instead of
        // leaving the reasoning to run to max_tokens with no answer (18 Nov 2026: 32,768 tokens of reasoning after a
        // budget of 24,576). A close that comes late is written to stderr with the forced tokens taken meanwhile.
        int64_t close_asked = -1;
        const char* close_why = "";
        uint64_t close_taken0 = 0;
        const auto ask_close = [&](const char* why) {
            close_asked = produced;
            close_why = why;
            close_taken0 = model.forced_taken();
            gen_hist.clear();
        };
        const auto looping = [&](int w) -> int {   // the pattern's period, 0 when the tail is not one
            const int n = (int) gen_hist.size();
            if (w <= 0 || n < w) return 0;
            for (int per = 1; per <= 32 && per < w / 4; ++per) {
                bool rep = true;
                for (int i = n - w + per; i < n && rep; ++i) rep = gen_hist[(size_t) i] == gen_hist[(size_t) (i - per)];
                if (rep) return per;
            }
            return 0;
        };
        double waited_ms = 0.0, first_wait = 0.0, last_wait = 0.0;
        std::chrono::steady_clock::time_point first_token, last_token;
        const auto on_token = [&](int tok) -> bool {
            last_token = std::chrono::steady_clock::now();
            last_wait = waited_ms;
            if (produced == 0) {
                first_token = last_token;
                first_wait = last_wait;
            }
            say("T %d\n", tok);
            ++produced;
            if (cache_generated) generated_prefix.push_back(tok);
            if (profile) profile->generated(produced);
            mantic::core::progress_at("decode: after token", produced);   // the watchdog's heartbeat (issue #40)
            mantic::core::progress_beat();
            gen_hist.push_back(tok);
            if (in_think && tok == req_think_end) {
                // the reasoning ends here: the model's own close, or the one asked for
                if (close_asked >= 0 && produced > close_asked + 1)
                    std::fprintf(stderr, "glm think close: asked by the %s at token %lld, emitted at token %lld "
                                 "(%llu forced token(s) taken meanwhile)\n", close_why, (long long) close_asked,
                                 (long long) produced,
                                 (unsigned long long) (model.forced_taken() - close_taken0));
                in_think = false;
                close_asked = -1;
                gen_hist.clear();
            } else if (in_think) {
                if (close_asked < 0) {
                    if (const int per = looping(loop_w_think)) {
                        ask_close("loop guard");   // as the budget does: the next token closes the reasoning
                        char m[200];
                        std::snprintf(m, sizeof m, "thinking was repeating a %d-token pattern (%d tokens in): closed, "
                                      "answering", per, (int) produced);
                        std::fprintf(stderr, "glm loop guard: %s\n", m);
                        if (o.serve) say("NOTE %s\n", m);
                    } else if (produced >= req_think_budget) {
                        ask_close("budget");
                    } else if (wrap_req.load()) {
                        ask_close("shutdown");
                    }
                }
                if (close_asked >= 0) model.force_next(req_think_end);   // (again at every token until emitted)
            } else {
                // where the answer stands: inside a tool call's argument value, the place a loop must be closed for
                // an agent to go on (GLM's single-token tags)
                // (deepseek4 has no single-token argument tags: its turn ends with <｜end▁of▁sentence｜>, 1)
                const bool ds4 = model.geometry().dsv4();
                const int kArgValue = ds4 ? -2 : 154849, kArgValueEnd = ds4 ? -2 : 154850, kUser = ds4 ? 1 : 154827;
                if (tok == kArgValue) in_arg = true;
                if (tok == kArgValueEnd) in_arg = false;
                if (const int per = looping(loop_w_answer)) {
                    char m[240];
                    if (guard_fired == 0) {
                        // a soft landing: close what the model is in the middle of instead of cutting the response -
                        // a tool call's argument ends (the call completes with what was written, the agent runs it
                        // and sees the result), plain text ends the turn (finish "stop")
                        model.force_next(in_arg ? kArgValueEnd : kUser);
                        std::snprintf(m, sizeof m, "the answer was repeating a %d-token pattern (%d tokens in): %s",
                                      per, (int) produced, in_arg ? "the tool call's argument was closed there"
                                                                  : "the turn was ended there");
                    } else {
                        std::snprintf(m, sizeof m, "the answer kept repeating a %d-token pattern (%d tokens in): "
                                      "ended", per, (int) produced);
                    }
                    std::fprintf(stderr, "glm loop guard: %s\n", m);
                    if (o.serve) say("NOTE %s\n", m);
                    gen_hist.clear();
                    if (guard_fired++ > 0) {   // it did not stop: the hard way
                        finish = "length";
                        return false;
                    }
                }
            }
            // live expert-tier counters for the server's Monitor (serve/server.py parses STAT lines), every 8 tokens
            if (o.serve && model.fast() && produced % 8 == 0) {
                const auto sn = request_stats();
                const double el = std::chrono::duration<double>(last_token - first_token).count();
                const double n = (double) (produced - 1);
                const uint64_t h = sn.hits, m = sn.misses;
                // the window: against the snapshot ~64 tokens back (the request's start until there are 8)
                const StatSnap& w0 = stat_ring.empty() ? StatSnap{0.0, 0.0, {}} : stat_ring.front();
                const double wn = std::max(1.0, n - w0.n), wel = std::max(1e-9, el - w0.el);
                say("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.3f disk=%.3f promo=%.3f "
                            "vram_used=%lld vram_slots=%lld ram_used=%lld ram_slots=%lld ram_gb=%.1f vram_gb=%.1f"
                            // (+ Abyss Terminal's live breakdown - the "glm stat" line's numbers, per token so far:
                            // the SSD waits, the lane, the mirror's bytes, the last ~64 tokens' window, the drafter)
                            " disk_ms=%.3f disk_waits=%.3f miss_ms=%.3f lane=%.3f lane_ms=%.3f"
                            " mirror_mb0=%.1f mirror_mb1=%.1f w_ms_tok=%.2f w_disk_ms=%.3f w_lane_ms=%.3f"
                            " spec_acc=%llu spec_offered=%llu spec_rounds=%llu\n",
                            n / std::max(1e-9, el), 1000.0 * el / n, (double) h / (double) std::max<uint64_t>(1, h + m),
                            (double) (sn.ram_hits) / n, (double) (sn.disk_reads) / n,
                            (double) (sn.promotions) / n, (long long) sn.pool_used,
                            (long long) sn.pool_slots, (long long) sn.ram_used, (long long) sn.ram_slots, sn.ram_gb,
                            sn.pool_gb,
                            (sn.disk_ms) / n, (double) (sn.miss_layers) / n,
                            (sn.miss_ms) / n, (double) (sn.cpu_experts) / n,
                            (sn.cpu_ms) / n,
                            (double) (sn.mirror_b0) / 1048576.0,
                            (double) (sn.mirror_b1) / 1048576.0,
                            1000.0 * wel / wn, (sn.disk_ms - w0.st.disk_ms) / wn, (sn.cpu_ms - w0.st.cpu_ms) / wn,
                            (unsigned long long) req_spec_hits, (unsigned long long) req_spec_steps,
                            (unsigned long long) spec_rounds);
                stat_ring.push_back(StatSnap{n, el, sn});
                if (stat_ring.size() > 8) stat_ring.pop_front();
            }
            bool eos_hit = false;
            for (const int64_t e : eos)
                if (e == tok) eos_hit = true;
            if (eos_hit && stop_on_eos) {
                finish = "stop";
                return false;
            }
            if (request_stopped()) {
                finish = "cancel";
                return false;
            }
            return produced < max_new;
        };
        // From here the request decodes.  The other requests' steps interleave with its own (my_turn: theirs, then
        // back to this sequence), or are computed together with them (the joint window in the drafter's loop, which
        // says so with turns.decoding: a request counts as company only while it can share a window).
        struct Decoding {
            mantic::program::Turns& turns;
            int w;
            ~Decoding() { turns.decoding(w, false); }
        } decoding_scope{turns, w};
        // (the time this request's decode spends waiting for the others - their steps while they take turns, a
        //  prompt another request reads: it is not this answer's decode time. A 1-token answer that waited 14 s for
        //  another request's prompt was reported as 13,887 ms a token.)
        const auto my_turn = [&] {
            const auto t = std::chrono::steady_clock::now();
            pause_stats();
            turns.pause(w);
            resume_stats();
            waited_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            resume();
        };
        // A decode step that did not run because the sequence found no room in the context pool (`full`): the
        // answer ends there as at its token limit - finish "length", a NOTE - instead of the request failing.  The
        // reservations keep it from happening; the last positions of a context are where it still can.  true: ended.
        const auto out_of_room = [&](bool full, const std::string& why) {
            if (!full) return false;
            finish = "length";
            std::fprintf(stderr, "glm cache: an answer ends after %lld tokens, its conversation cannot grow: %s\n",
                         (long long) produced, why.c_str());
            if (o.serve) say("NOTE the answer ends here: its conversation has no room left in the context pool\n");
            return true;
        };
        // ROOM AHEAD (program/pool_admission.hpp).  The request reserved its prompt and the first tokens of its answer.
        // Before a step that would write past what it holds it asks for kStep positions more, and the pool has them
        // unless the other requests in flight hold everything: then it waits here - a NOTE, once - until one of them
        // ends (a STOP ends the wait too).  When every request in flight waits like this none will make room, and the
        // one that started last ends as at its token limit.  false: the answer ends here (finish says how).
        // `company`: the request shares windows (turns.decoding) - not while it sleeps.
        const auto room_ahead = [&](int64_t p0, bool company) {
            using mantic::program::PoolAdmission;
            const int64_t next = std::min<int64_t>(p0 + 1 + Model::kVerifyMax, reach);
            if (admission.need(w) >= PoolAdmission::extent(next)) return true;   // (nearly every step)
            const auto t = std::chrono::steady_clock::now();
            bool told = false, slept = false, ok = true;
            for (;;) {
                const uint64_t seen = turns.changes();
                if (admission.ended(w)) {   // (stuck() picked this one while it slept)
                    ok = !out_of_room(true, "every request in flight waited for room in the context pool");
                    break;
                }
                if (admission.grow(w, std::min<int64_t>(next + (R.room > 0 ? R.room : PoolAdmission::kStep), reach)) ||
                    admission.grow(w, next))
                    break;
                if (request_stopped()) {
                    finish = "cancel";
                    ok = false;
                    break;
                }
                admission.waiting_to_grow(w, true);
                const int last = admission.stuck();
                if (last == w) {
                    ok = !out_of_room(true, "every request in flight waits for room in the context pool");
                    break;
                }
                if (last >= 0 && !admission.ended(last)) {
                    admission.end(last);
                    turns.signal();
                }
                if (!told) {
                    told = true;
                    std::fprintf(stderr, "glm cache: an answer of %lld tokens so far waits for room in the context pool: "
                                         "the requests in flight reserve %lld of %lld positions\n",
                                 (long long) produced, (long long) admission.reserved(), (long long) admission.pool());
                    if (o.serve)
                        say("NOTE an answer waits for room in the context pool (%lld of %lld positions are reserved by "
                            "the requests in flight)\n", (long long) admission.reserved(), (long long) admission.pool());
                }
                if (company) turns.decoding(w, false);
                slept = true;
                pause_stats();
                const bool waited = turns.wait_change(w, seen);
                resume_stats();
                resume();
                if (!waited) {   // (alone in flight: nothing will change)
                    ok = !out_of_room(true, "the context pool has no room for the next step");
                    break;
                }
            }
            admission.waiting_to_grow(w, false);
            if (slept) {
                if (company && ok) turns.decoding(w, true);
                waited_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                turns.signal();   // (a request that waits to start may now: no request in flight waits to grow)
            }
            return ok;
        };
        if (req_spec && spec_k > 0 && (model.dspark_ready() || spec_adapt) && model.fast() && model.verify_ready()) {
            // Host setup, prompt n-gram seeding and the initial sample before
            // the first emitted token. DSpark batch commit is inside prefill.
            RequestSpan dspark_prepare_span(profile, RequestPhase::dspark_prepare);
            // DSpark's speculative decode (MANTIC_DS4_DSPARK=<the drafter GGUF>): after each token the drafter
            // proposes the next 5 with a confidence each; the leading ones at or above MANTIC_DS4_DSPARK_THR (default
            // 0.6; ds4's 0.7: swe-bench 61.3 against 61.9 tok/s, 0.8 59.8) go through a verify window behind the token, compared and kept as the n-gram decode's below
            // (the samples are the target's own either way, but not the same text: a window row's logits differ from
            // the token path's at the noise floor, and a SAMPLED request's draw then picks another token ~3-4% of the
            // time - measured CUDA-only, speculation on against off).  No confident draft: the token alone.  A repeat
            // first (MANTIC_DS4_DSPARK_NGRAM, default 1): when the last spec_min tokens occurred before, the tokens
            // after that occurrence are the window's drafts and the drafter does not run - free, and on a swe-bench
            // task's copied code as good as its drafts (t003: 87% of 5 accepted against 92%) - while the repeats'
            // drafts keep being accepted: every step checks the repeat's proposal against the tokens that came
            // (whichever drafter ran), a share right for each of its 5 positions (the one before right).  The first
            // below MANTIC_DS4_DSPARK_NGRAM_P (default 0.75): the drafter takes over (new code: 22% of 5 accepted,
            // which cost DSpark's steps their windows); else the repeat's drafts while the product of the shares
            // stays >= MANTIC_DS4_DSPARK_NGRAM_CHAIN (default 0.5: swe-bench t025's 5 drafts were 53% accepted)
            // (qwen35moe's NextN drafter: 0.5 - its drafts are cheaper than DSpark's and the window's columns dearer
            // than a token; prose 21.0 -> 20.0 ms a token against 0.6, 0.4 worse)
            const float d_thr = [&] {
                const char* v = std::getenv("MANTIC_DS4_DSPARK_THR");
                return v != nullptr ? (float)std::atof(v) : 0.6f;
            }();
            static const int d_max = [] {   // MANTIC_DS4_DSPARK_K: drafts a window at most (1..5)
                const char* v = std::getenv("MANTIC_DS4_DSPARK_K");
                return v != nullptr ? std::max(1, std::min(5, std::atoi(v))) : 5;
            }();
            static const bool d_ngram = [] {
                const char* v = std::getenv("MANTIC_DS4_DSPARK_NGRAM");
                return v == nullptr || std::atoi(v) != 0;
            }();
            // MANTIC_DS4_DSPARK_CHAIN=<p> (> 0): keep draft i while the product of the confidences up to it is >= p
            // (the chance the window still holds) instead of each one >= the threshold
            static const double d_chain = [] {
                const char* v = std::getenv("MANTIC_DS4_DSPARK_CHAIN");
                return v != nullptr ? std::atof(v) : 0.0;
            }();
            static const double d_ngp = [] {
                const char* v = std::getenv("MANTIC_DS4_DSPARK_NGRAM_P");
                return v != nullptr ? std::atof(v) : 0.75;
            }();
            static const double d_ngc = [] {
                const char* v = std::getenv("MANTIC_DS4_DSPARK_NGRAM_CHAIN");
                return v != nullptr ? std::atof(v) : 0.5;
            }();
            // THE GATE BY POSITION (a sampling request under the measured policy): whether the drafter is called is
            // decided from what the step knows - the probability the target gave the token it just sampled (the
            // sampler's SAMPLE_INFO) and whether the last step kept drafts - instead of for a whole context bucket
            // (Ds41Policy::draft with a hint).  Sampled code at 131K: 55.0 -> 56.3 tok/s (3 control runs, 2 gated,
            // 4 seeds x 1,024 tokens each).  Greedy requests have no such probability and keep the bucket's gate:
            // their two gated runs (56.1 / 58.7 against 56.0 - 57.1) did not settle it.
            constexpr int NI = mantic::kernels::SAMPLE_INFO;
            std::vector<float> win_info;     // a window's rows: how each draw fell
            mantic::spec::Ds41Policy::Hint hint;
            const auto hint_from = [&](const float* si, bool kept_drafts) {
                hint.last_prob = si != nullptr && si[2] >= 0.0f ? (double) si[0] : -1.0;
                hint.last_kept = kept_drafts;
            };
            if (!S.drafter) S.drafter = std::make_unique<NgramDrafter>(spec_min);
            NgramDrafter& dr = *S.drafter;
            if (max_new > 1 && d_ngram) dr.seed(prompt);
            std::vector<int32_t> ng, came;   // the repeat's proposal; the tokens the step produced after tok
            double ng_pp[5] = {0.8, 0.8, 0.8, 0.8, 0.8};   // the repeats' drafts: the share right at each position
                                                            // (running means, the positions before right)
            int64_t n_ngw = 0, n_ngd = 0, n_nga = 0;   // the repeats' windows, drafts, accepted
            // MANTIC_DS4_DSPARK_FORCE=<ids file> (debug, the drafter against bench/v41dsp/v41_probe.py --compare): the
            // single tokens are the file's (comma-separated, prompt included) at their positions - a teacher-forced
            // decode, so the drafter sees the recorded sequence (use with a threshold > 1: no windows)
            static const std::vector<int32_t> d_force = [] {
                std::vector<int32_t> v;
                const char* f = std::getenv("MANTIC_DS4_DSPARK_FORCE");
                if (f == nullptr || !f[0]) return v;
                if (FILE* fp = std::fopen(f, "r")) {
                    long x = 0;
                    while (std::fscanf(fp, " %ld ,", &x) == 1) v.push_back((int32_t) x);
                    std::fclose(fp);
                }
                return v;
            }();
            const auto force_at = [&](int t) {
                const int64_t at = model.position();
                return at >= 0 && at < (int64_t) d_force.size() ? d_force[(size_t) at] : t;
            };
            // GEN key force=<file>: this request's answer, by the number of tokens produced so far
            std::vector<int32_t> answer_force;
            if (!R.force_file.empty()) {
                FILE* fp = std::fopen(R.force_file.c_str(), "r");
                if (fp == nullptr) {
                    say("ERR cannot read the force file %s\n", R.force_file.c_str());
                    return 1;
                }
                long x = 0;
                while (std::fscanf(fp, " %ld ,", &x) == 1) answer_force.push_back((int32_t) x);
                std::fclose(fp);
            }
            const auto forced_answer = [&](int t) {
                return produced >= 0 && (size_t) produced < answer_force.size() ? (int) answer_force[(size_t) produced] : t;
            };
            int tok = model.sample_token(sp, err);
            if (tok < 0) {
                say("ERR %s\n", err.c_str());
                return 1;
            }
            tok = forced_answer(force_at(model.forced(tok)));
            sp.counter += 1;
            hint_from(model.sample_info(), false);
            std::vector<int32_t> win, sampled_window;
            const char* batch_sample_env = std::getenv("MANTIC_DS41_SAMPLE_BATCH");
            const bool batch_sample = model.geometry().v41 && batch_sample_env && std::atoi(batch_sample_env) == 1;
            // (its steps can go through a window shared with other requests': the rows are sampled a group at a time)
            const bool joint_able = batch_sample && !abl_def && model.seq_count() > 1;
            turns.decoding(w, joint_able);
            const char* cost_v2_env = std::getenv("MANTIC_DS41_SPEC_COST");
            // (2: the measured policy with the drafter's cost a token as time over tokens, Ds41Policy::set_aggregate)
            const int cost_v2_mode = cost_v2_env ? std::atoi(cost_v2_env) : 0;
            const bool cost_v2 = model.geometry().v41 && (cost_v2_mode == 1 || cost_v2_mode == 2);
            const bool gated = cost_v2 && !sp.greedy && sp.temperature > 0.0f;   // (the gate by position, above)
            mantic::spec::Ds41Policy measured_policy;
            measured_policy.set_aggregate(cost_v2_mode == 2);
            const char* stats_path = std::getenv("MANTIC_DS41_SPEC_STATS");
            const auto close_stats = [](FILE* fp) { if(fp) std::fclose(fp); };
            std::unique_ptr<FILE, decltype(close_stats)> spec_stats(
                model.geometry().v41 && stats_path && *stats_path ? std::fopen(stats_path,"a") : nullptr, close_stats);
            if (model.geometry().v41 && stats_path && *stats_path && !spec_stats) {
                say("ERR cannot open DS4.1 speculative timing output\n");return 1;
            }
            const auto emit_step = [&](int64_t pos, bool repeat, int cols, int emitted, bool neural,
                                       double draft, double verify, double sample, double commit, double total) {
                if (!spec_stats) return true;
                const int n = std::fprintf(spec_stats.get(),
                    "{\"position\":%lld,\"source\":\"%s\",\"columns\":%d,\"target_samples\":%d,"
                    "\"neural_draft_ran\":%s,\"draft_ms\":%.9g,\"verify_ms\":%.9g,"
                    "\"sample_ms\":%.9g,\"commit_ms\":%.9g,\"step_ms\":%.9g}\n",
                    (long long)pos, repeat?"ngram":"dspark",cols,emitted,neural?"true":"false",
                    draft,verify,sample,commit,total);
                return n>0 && std::fflush(spec_stats.get())==0;
            };
            int64_t n_win = 0, n_one = 0, n_draft = 0, n_acc = 0;
            int64_t n_joint = 0;       // steps computed in a window with the other requests' columns
            double ms_joint = 0.0;
            int64_t n_draft_calls = 0, n_draft_bypassed = 0, n_single_controls = 0;
            int64_t n_k[6] = {0, 0, 0, 0, 0, 0};
            double ms_win = 0.0, ms_one = 0.0, ms_dr = 0.0;
            const auto ms_since = [](std::chrono::steady_clock::time_point a) {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            };
            // MANTIC_DS4_SPEC_COST=1 (opt-in): the window's size by the tokens it is expected to keep a millisecond
            // (Strata v0.2's draft policy) instead of the fixed confidence rules above.  A step of c columns (1 = the
            // token alone) costs cw[c], this request's running mean of what such steps took; a draft is kept with
            // probability a(confidence), the drafter's confidences calibrated against what the verify windows and
            // single tokens produced (8 bins, prior: the confidence itself) - a repeat's drafts with their running
            // shares.  k drafts are expected to keep E(k) = 1 + q1 + .. + qk tokens (qj: drafts 1..j all kept); the k
            // of the largest E(k) / cw[k+1] wins, a wider one only by 2%.  Every 16th step tries a width measured
            // fewer than 3 times.  Where windows cost the SSD more than they keep (short answers, new code), the
            // token goes alone.
            static const bool d_cost = [] {
                const char* v = std::getenv("MANTIC_DS4_SPEC_COST");
                return v != nullptr && std::atoi(v) != 0;
            }();
            double cw[7] = {0, 0, 0, 0, 0, 0, 0};
            int cw_n[7] = {0, 0, 0, 0, 0, 0, 0};
            double cal_h[8], cal_n[8];
            for (int b = 0; b < 8; ++b) {
                cal_h[b] = 4.0 * (b + 0.5) / 8.0;
                cal_n[b] = 4.0;
            }
            const auto cal_bin = [](float p) { return std::max(0, std::min(7, (int) (p * 8.0f))); };
            int64_t n_cost = 0;
            const auto cost_pick = [&](const double* a, int kmax, int fallback) {
                if (cw_n[1] == 0) return fallback;   // (nothing measured yet)
                if ((++n_cost & 15) == 0)
                    for (int c2 = 2; c2 <= kmax + 1; ++c2)
                        if (cw_n[c2] < 3) return c2 - 1;
                double best = -1.0, e = 1.0, q = 1.0, t_last = cw[1];
                int bk = 0, c_last = 1;
                for (int kk = 0; kk <= kmax; ++kk) {
                    if (kk > 0) {
                        q *= a[kk - 1];
                        e += q;
                    }
                    // an unmeasured width: the widest measured below it, + 30% of a single token a column
                    double t = cw[kk + 1];
                    if (cw_n[kk + 1] > 0) {
                        t_last = t;
                        c_last = kk + 1;
                    } else {
                        t = t_last + 0.3 * cw[1] * (double) (kk + 1 - c_last);
                    }
                    const double v = e / t;
                    if (v > best * (kk > 0 ? 1.02 : 1.0)) {
                        best = v;
                        bk = kk;
                    }
                }
                return bk;
            };
            const auto cw_add = [&](int cols, double ms) {
                cw[cols] = cw_n[cols] > 0 ? 0.9 * cw[cols] + 0.1 * ms : ms;
                ++cw_n[cols];
            };
            dspark_prepare_span.finish();
            for (;;) {
                if (request_stopped()) {
                    finish = "cancel";
                    break;
                }
                if (!on_token(tok)) break;
                if (d_ngram) dr.push(tok);
                if (!room_ahead(model.position(), joint_able)) break;
                // THE OTHER REQUESTS.  With company this token is a column of a window that carries the other
                // requests' tokens too (below: no drafter call, a repeat's drafts in this request's share of the
                // columns); without the joint window they take their turns here, a step each.
                const int company = turns.decoders();
                const bool joint = joint_able && (company >= 2 || R.joint);
                if (!joint) my_turn();
                const int64_t p0 = model.position();
                const int joint_room = Model::kVerifyMax / std::max(1, company) - 1;
                const int room = (int) std::min<int64_t>(joint ? std::min(d_max, joint_room) : d_max, o.max_context - p0 - 1);
                const mantic::spec::Ds41Policy::Hint step_hint = hint;   // (what this step knows before the drafter)
                const bool try_neural = !joint && (!cost_v2 || (gated ? measured_policy.draft(p0, step_hint) : measured_policy.draft(p0)));
                const bool single_control = !joint && cost_v2 && measured_policy.single_control(p0);
                n_single_controls += single_control;
                int32_t d[5];
                float c[5];
                int k = 0;
                bool rep = false;   // the drafts are a repeat's (the n-gram's)
                ng.clear();
                if (d_ngram && room > 0 && !single_control) {
                    dr.propose(room, ng);
                    rep = !ng.empty() && ng_pp[0] >= d_ngp;
                    double pc = 1.0;
                    for (k = 0; rep && k < (int) ng.size() && (k == 0 || pc * ng_pp[k] >= d_ngc); ++k) {
                        pc *= ng_pp[k];
                        d[k] = ng[(size_t) k];
                    }
                    if (rep && d_cost) {
                        const int n = std::min<int>((int) ng.size(), 5);
                        for (int i = 0; i < n; ++i) d[i] = ng[(size_t) i];
                        k = cost_pick(ng_pp, n, k);
                    }
                    if (rep && cost_v2 && !joint) {
                        const int n = std::min<int>((int)ng.size(),room);
                        for(int i=0;i<n;++i)d[i]=ng[(size_t)i];
                        k=measured_policy.width(p0,ng_pp,n,k,0.);
                    }
                }
                int dk = 0;   // the drafter's drafts this step (all of them: the calibration's)
                // the repeat's proposal against what the step produces (its accepted drafts, then the next token)
                const auto ng_learn = [&]() {
                    for (size_t i = 0; i < ng.size() && i < came.size() && i < 5; ++i) {
                        const bool hit = ng[i] == came[i];
                        ng_pp[i] = 0.95 * ng_pp[i] + 0.05 * (hit ? 1.0 : 0.0);
                        if (!hit) break;
                    }
                };
                came.clear();
                double draft_ms = 0., verify_ms = 0., sample_ms = 0., commit_ms = 0.;
                const auto td = std::chrono::steady_clock::now();
                if (!rep && room > 0 && model.dspark_ready() && try_neural) {
                    ++n_draft_calls;
                    if (!model.dspark_draft(tok, d, c, err)) {
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    if (d_chain > 0.0) {
                        double pc = 1.0;
                        while (k < room && (pc *= c[k]) >= d_chain) ++k;
                    } else {
                        while (k < room && c[k] >= d_thr) ++k;
                    }
                    dk = room;
                    draft_ms = ms_since(td);
                    if (d_cost) {
                        double a[5];
                        for (int i = 0; i < room; ++i) a[i] = cal_h[cal_bin(c[i])] / cal_n[cal_bin(c[i])];
                        k = cost_pick(a, room, k);
                    }
                    if(cost_v2) {
                        double a[5];
                        for(int i=0;i<room;++i)a[i]=measured_policy.probability(p0,c[i]);
                        k=measured_policy.width(p0,a,room,k,draft_ms);
                    }
                    if (R.spec_min_p >= 0.0) {
                        int allowed = 0;
                        while (allowed < k && c[allowed] >= R.spec_min_p) ++allowed;
                        k = allowed;
                    }
                    ms_dr += draft_ms;
                } else if (!rep && room > 0 && model.dspark_ready()) ++n_draft_bypassed;
                // the drafter's drafts against what the step produced: a draft reached (the ones before kept) and
                // kept or not, in its confidence's bin
                const auto cal_learn = [&]() {
                    for (int i = 0; i < dk && i < (int) came.size(); ++i) {
                        const int b = cal_bin(c[i]);
                        const bool hit = came[(size_t) i] == d[i];
                        if(cost_v2)measured_policy.learn(p0,c[i],hit);
                        cal_h[b] = 0.995 * cal_h[b] + (hit ? 1.0 : 0.0);
                        cal_n[b] = 0.995 * cal_n[b] + 1.0;
                        if (!hit) break;
                    }
                };
                if (!rep && !joint) ++n_k[k];
                const auto tw = std::chrono::steady_clock::now();
                if (k == 0 && !joint) {
                    ++n_one;
                    model.dspark_upload();
                    if (!model.forward({(int32_t) tok}, lg, err, sp.greedy)) {
                        if (out_of_room(model.seq_full(), err)) break;
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    verify_ms = ms_since(tw);
                    const auto ts = std::chrono::steady_clock::now();
                    tok = model.sample_token(sp, err);
                    if (tok < 0) {
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    tok = forced_answer(force_at(model.forced(tok)));
                    sp.counter += 1;
                    hint_from(model.sample_info(), false);
                    sample_ms = ms_since(ts);
                    const double m1 = ms_since(tw);
                    ms_one += m1;
                    came.push_back(tok);
                    ng_learn();
                    cal_learn();
                    cw_add(1, m1);
                    if(cost_v2)measured_policy.observe(p0,1,1,m1,draft_ms,dk>0,gated?&step_hint:nullptr);
                    if(!emit_step(p0,rep,1,1,dk>0,draft_ms,verify_ms,sample_ms,0.,draft_ms+m1)) {
                        say("ERR cannot write DS4.1 speculative timing output\n");return 1;
                    }
                    continue;
                }
                win.assign(1, (int32_t) tok);
                win.insert(win.end(), d, d + k);
                int col0 = 0;   // this request's first column of the window
                if (joint) {
                    // handed over: the last request to arrive computes one window for all of them (run_joint), and
                    // this one reads its rows back in its own turn - its sequence bound again
                    JointStep js;
                    js.seq = S.id;
                    js.greedy = sp.greedy;
                    js.win = win;
                    pause_stats();
                    turns.step(w, &js, run_joint);
                    resume_stats();
                    account(work, Stats{}, js.work);
                    // (the hand-over's wait beyond the shared window's own time: the others' turns, a prompt read)
                    waited_ms += std::max(0.0, ms_since(tw) - js.ms);
                    resume();
                    if (!js.ok) {
                        if (out_of_room(js.full, js.err)) break;
                        say("ERR %s\n", js.err.c_str());
                        return 1;
                    }
                    win = js.win;   // (a window too wide lost drafts)
                    k = (int) win.size() - 1;
                    col0 = js.col0;
                    verify_ms = js.ms;
                    ++n_joint;
                } else {
                    if (!model.verify(win, err, output)) {
                        if (out_of_room(model.seq_full(), err)) break;
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    verify_ms = ms_since(tw);
                    model.dspark_upload();   // (the expert cache's copies under the window)
                }
                model.spec_steps_ += (uint64_t) k;
                req_spec_steps += (uint64_t) k;
                if (k > 0 || !joint) {
                    ++spec_rounds;
                    ++n_win;
                }
                n_draft += k;
                if (rep) {
                    ++n_ngw;
                    n_ngd += k;
                }
                const auto ts = std::chrono::steady_clock::now();
                if (batch_sample && !model.verify_samples(sp, sampled_window, err, gated ? &win_info : nullptr, col0,
                                                          (int) win.size())) {
                    say("ERR %s\n", err.c_str());
                    return 1;
                }
                if(batch_sample)sample_ms=ms_since(ts);
                int next = -1, kept = 1;
                bool stopped = false;
                for (int i = 0; i <= k; ++i) {
                    const auto row_sample_start = std::chrono::steady_clock::now();
                    int s2 = batch_sample ? sampled_window[(size_t) i] : model.verify_sample(col0 + i, sp, err);
                    if(!batch_sample)sample_ms+=ms_since(row_sample_start);
                    if (s2 < 0) {
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    s2 = forced_answer(model.forced(s2));
                    sp.counter += 1;
                    came.push_back(s2);
                    if (i == k || s2 != d[i]) {
                        next = s2;
                        break;
                    }
                    ++model.spec_hits_;
                    ++req_spec_hits;
                    ++n_acc;
                    n_nga += rep ? 1 : 0;
                    if (request_stopped()) {   // (stopped inside the window: a cancel, not a length the answer reached)
                        finish = "cancel";
                        stopped = true;
                        break;
                    }
                    if (!on_token(s2)) {
                        stopped = true;
                        break;
                    }
                    if (d_ngram) dr.push(s2);
                    ++kept;
                }
                const auto tc = std::chrono::steady_clock::now();
                model.spec_rewind(p0 + kept);
                commit_ms = ms_since(tc);
                // the next step's hint: the draw of the row that produced the token going on (the last one sampled)
                if (gated && batch_sample && !came.empty() && win_info.size() >= came.size() * (size_t) NI)
                    hint_from(win_info.data() + (came.size() - 1) * (size_t) NI, kept > 1);
                else
                    hint_from(batch_sample ? nullptr : model.sample_info(), kept > 1);
                ng_learn();
                cal_learn();
                const double mw = ms_since(tw);
                if (joint) {   // (a shared window's time says nothing about this request's own windows)
                    ms_joint += mw;
                } else {
                    ms_win += mw;
                    cw_add(k + 1, mw);
                    if(cost_v2)measured_policy.observe(p0,k+1,(int)came.size(),mw,draft_ms,dk>0,gated?&step_hint:nullptr);
                }
                if(!emit_step(p0,rep,k+1,(int)came.size(),dk>0,draft_ms,verify_ms,sample_ms,commit_ms,draft_ms+mw)) {
                    say("ERR cannot write DS4.1 speculative timing output\n");return 1;
                }
                // MANTIC_DS4_DSPARK_LOG=<n>: every n windows, their mean time and size (the decode's drift)
                static const int d_log = [] {
                    const char* v = std::getenv("MANTIC_DS4_DSPARK_LOG");
                    return v != nullptr ? std::max(0, std::atoi(v)) : 0;
                }();
                static double lg_ms = 0.0;
                static int64_t lg_n = 0, lg_cols = 0;
                lg_ms += mw;
                lg_cols += k + 1;
                if (d_log > 0 && ++lg_n == d_log) {
                    std::fprintf(stderr, "ds4 dspark: windows %lld: the last %d %.1f ms each, %.2f columns\n",
                                 (long long) n_win, d_log, lg_ms / d_log, (double) lg_cols / d_log);
                    lg_ms = 0.0;
                    lg_n = lg_cols = 0;
                }
                if (stopped) break;
                tok = next;
            }
            const int64_t steps = n_win + n_one, n_dsp = steps - n_ngw;
            std::fprintf(stderr, "ds4 dspark: thr %.2f: %lld windows (%lld drafted, %lld accepted = %.0f%%) and %lld single "
                                 "tokens; the repeats' windows %lld (%lld drafted, %lld accepted); the drafter's steps "
                                 "%lld, drafts kept 0..5: %lld %lld %lld %lld %lld %lld; %.1f ms a window, %.1f a single "
                                 "token, %.2f a draft; %.2f tokens a step\n",
                         d_thr, (long long) n_win, (long long) n_draft, (long long) n_acc,
                         100.0 * (double) n_acc / (double) std::max<int64_t>(1, n_draft), (long long) n_one,
                         (long long) n_ngw, (long long) n_ngd, (long long) n_nga, (long long) n_dsp,
                         (long long) n_k[0], (long long) n_k[1], (long long) n_k[2], (long long) n_k[3],
                         (long long) n_k[4], (long long) n_k[5], ms_win / (double) std::max<int64_t>(1, n_win),
                         ms_one / (double) std::max<int64_t>(1, n_one), ms_dr / (double) std::max<int64_t>(1, n_draft_calls),
                         (double) (steps + n_acc) / (double) std::max<int64_t>(1, steps));
            if (n_joint > 0)
                std::fprintf(stderr, "ds4 joint: %lld steps in windows shared with other requests, %.1f ms each\n",
                             (long long) n_joint, ms_joint / (double) n_joint);
            if (cost_v2)
                std::fprintf(stderr,"ds41 measured policy: %lld neural calls, %lld bypassed before drafting, %lld single-token controls\n",
                             (long long)n_draft_calls,(long long)n_draft_bypassed,(long long)n_single_controls);
            if (d_cost)
                std::fprintf(stderr, "ds4 spec cost: ms a step by columns 1..6: %.1f %.1f %.1f %.1f %.1f %.1f (%d %d %d %d "
                                     "%d %d steps); the drafter's confidence bins kept: %.2f %.2f %.2f %.2f %.2f %.2f "
                                     "%.2f %.2f\n",
                             cw[1], cw[2], cw[3], cw[4], cw[5], cw[6], cw_n[1], cw_n[2], cw_n[3], cw_n[4], cw_n[5],
                             cw_n[6], cal_h[0] / cal_n[0], cal_h[1] / cal_n[1], cal_h[2] / cal_n[2],
                             cal_h[3] / cal_n[3], cal_h[4] / cal_n[4], cal_h[5] / cal_n[5], cal_h[6] / cal_n[6],
                             cal_h[7] / cal_n[7]);
        } else if (req_spec && spec_k > 0 && model.fast() && model.verify_ready()) {
            // deepseek4's n-gram speculative decode (MANTIC_DS4_SPEC=<k>): after each token, the latest earlier
            // occurrence of the last spec_min tokens in the prompt + the answer so far proposes the next k; the token
            // and its proposal go through one verify window, and each column's sample is compared with the proposal -
            // equal: accepted (emitted), else the sample is the next token and the window's tail is dropped.  The
            // samples are the token-at-a-time loop's (the same sampler on the same logits, forced tokens applied), so
            // the output follows the same distribution; only the time per token changes.
            if (!S.drafter) S.drafter = std::make_unique<NgramDrafter>(spec_min);
            NgramDrafter& dr = *S.drafter;
            if (max_new > 1) dr.seed(prompt);
            int tok = model.sample_token(sp, err);
            if (tok < 0) {
                say("ERR %s\n", err.c_str());
                return 1;
            }
            tok = model.forced(tok);
            sp.counter += 1;
            std::vector<int32_t> draft, win, sampled_window;
            const char* batch_sample_env = std::getenv("MANTIC_DS41_SAMPLE_BATCH");
            const bool batch_sample = model.geometry().v41 && batch_sample_env && std::atoi(batch_sample_env) == 1;
            int64_t n_win = 0, n_one = 0, n_draft = 0, n_acc = 0, n_gated = 0, n_prop = 0;
            double ms_win = 0.0, ms_one = 0.0;   // the windows' and the single tokens' time (forward / verify + sample)
            // THE GATE: a window costs more than one token (RTX 5090 + iGPU lane, k 1: 19.8 against 14.6 ms) and pays
            // only when enough of its drafts are accepted - code 74-83%, prose ~50%, break-even ~36% there.  This
            // request's acceptance and both times as running means: a proposal goes through a window while
            // (1 + k p) t_one > t_win, else it is dropped (every 16th still runs, to keep p current)
            double g_p = 0.6, g_one = 0.0, g_win = 0.0;
            // a gated proposal's first token, compared with the single token sampled instead: the acceptance EMA
            // learns from it as from a window (else a closed gate learns only from the 1-in-16 probes, and prose
            // turning into code took ~50 tokens to reopen).  MANTIC_DS4_SPEC_GATE_LEARN=0: windows and probes only
            static const bool gate_learn = [] {
                const char* v = getenv("MANTIC_DS4_SPEC_GATE_LEARN");
                return v == nullptr || std::atoi(v) != 0;
            }();
            int gated0 = -1;
            const auto ms_since = [](std::chrono::steady_clock::time_point a) {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            };
            for (;;) {
                if (request_stopped()) {
                    finish = "cancel";
                    break;
                }
                if (!on_token(tok)) break;
                dr.push(tok);
                if (!room_ahead(model.position(), false)) break;
                my_turn();
                const int64_t p0 = model.position();
                const int room = (int) std::min<int64_t>(spec_k, o.max_context - p0 - 1);
                dr.propose(room, draft);
                if (!draft.empty() && spec_gate && g_one > 0.0 && g_win > 0.0 &&
                    (1.0 + g_p * (double) draft.size()) * g_one < g_win && (++n_prop & 15) != 0) {
                    gated0 = gate_learn ? draft[0] : -1;
                    draft.clear();
                    ++n_gated;
                }
                const auto tw = std::chrono::steady_clock::now();
                if (draft.empty()) {
                    ++n_one;
                    if (!model.forward({(int32_t) tok}, lg, err, sp.greedy)) {
                        if (out_of_room(model.seq_full(), err)) break;
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    tok = model.sample_token(sp, err);
                    if (tok < 0) {
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    if (gated0 >= 0) {
                        g_p = 0.9 * g_p + 0.1 * (tok == gated0 ? 1.0 : 0.0);
                        gated0 = -1;
                    }
                    tok = model.forced(tok);
                    sp.counter += 1;
                    const double m1 = ms_since(tw);
                    ms_one += m1;
                    g_one = g_one > 0.0 ? 0.9 * g_one + 0.1 * m1 : m1;
                    continue;
                }
                win.assign(1, (int32_t) tok);
                win.insert(win.end(), draft.begin(), draft.end());
                if (!model.verify(win, err, output)) {
                    if (out_of_room(model.seq_full(), err)) break;
                    say("ERR %s\n", err.c_str());
                    return 1;
                }
                model.spec_steps_ += draft.size();
                req_spec_steps += draft.size();
                ++spec_rounds;
                ++n_win;
                n_draft += (int64_t) draft.size();
                if (batch_sample && !model.verify_samples(sp, sampled_window, err)) {
                    say("ERR %s\n", err.c_str());return 1;
                }
                int next = -1, kept = 1;   // kept: the window's tokens that stay in the sequence
                bool stopped = false;
                for (int i = 0; i <= (int) draft.size(); ++i) {
                    int s2 = batch_sample ? sampled_window[(size_t)i] : model.verify_sample(i, sp, err);
                    if (s2 < 0) {
                        say("ERR %s\n", err.c_str());
                        return 1;
                    }
                    s2 = model.forced(s2);
                    sp.counter += 1;
                    if (i == (int) draft.size() || s2 != draft[(size_t) i]) {
                        next = s2;   // the sample after the last kept token: the next window's first
                        break;
                    }
                    ++model.spec_hits_;
                    ++req_spec_hits;
                    ++n_acc;
                    if (request_stopped()) {   // (stopped inside the window: a cancel)
                        finish = "cancel";
                        stopped = true;
                        break;
                    }
                    if (!on_token(s2)) {   // accepted and emitted, but the answer ends here
                        stopped = true;
                        break;
                    }
                    dr.push(s2);
                    ++kept;
                }
                model.spec_rewind(p0 + kept);
                const double mw = ms_since(tw);
                ms_win += mw;
                g_win = g_win > 0.0 ? 0.9 * g_win + 0.1 * mw : mw;
                g_p = 0.9 * g_p + 0.1 * (double) (kept - 1) / (double) draft.size();
                if (stopped) break;
                tok = next;
            }
            std::fprintf(stderr, "ds4 spec: k %d, n-gram %d: %lld windows (%lld drafted, %lld accepted = %.0f%%) and "
                                 "%lld single tokens (%lld proposals gated); %.1f ms a window, %.1f a single token\n",
                         spec_k, spec_min, (long long) n_win, (long long) n_draft, (long long) n_acc,
                         100.0 * (double) n_acc / (double) std::max<int64_t>(1, n_draft), (long long) n_one,
                         (long long) n_gated, ms_win / (double) std::max<int64_t>(1, n_win),
                         ms_one / (double) std::max<int64_t>(1, n_one));
        } else {
            for (;;) {
                if (request_stopped()) {
                    finish = "cancel";
                    break;
                }
                int tok = model.sample_token(sp, err);
                if (tok < 0) {
                    say("ERR %s\n", err.c_str());
                    return 1;
                }
                tok = model.forced(tok);
                sp.counter += 1;
                if (!on_token(tok)) break;
                if (!room_ahead(model.position(), false)) break;
                my_turn();   // (the token's forward and the sample after it stay together)
                if (!model.forward({(int32_t) tok}, lg, err, sp.greedy)) {
                    if (out_of_room(model.seq_full(), err)) break;
                    say("ERR %s\n", err.c_str());
                    return 1;
                }
            }
        }
        model.expert_helper_decode_end();
        if (cache_generated && !generated_prefix.empty()) {
            model.dspark_settle();
            const int64_t committed = model.position();
            // A sampled final token may not have been forwarded. Speculative
            // windows have already rewound to accepted positions; never label
            // emitted-but-unconsumed tokens, or rejected drafts, as cached.
            if (committed > (int64_t) prompt.size() &&
                committed <= (int64_t) (prompt.size() + generated_prefix.size()) &&
                retain_boundary() < prefix_tokens.size()) {
                if (model.snapshot_save()) {
                    snap_tokens = prompt;
                    snap_tokens.insert(snap_tokens.end(), generated_prefix.begin(),
                                       generated_prefix.begin() + (committed - (int64_t) prompt.size()));

                    live_generated_snapshot = true;
                    std::fprintf(stderr, "glm cache: generated boundary at %lld (%zu generated tokens consumed)\n",
                                 (long long) committed, snap_tokens.size() - prompt.size());
                } else snap_tokens.clear();
            }
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double decode_ms = produced > 1 ? std::max(0.0,
            std::chrono::duration<double, std::milli>(last_token - first_token).count() - (last_wait - first_wait)) : 0.0;
        // the decode phase's expert-tier counters (the fast path; zeros on the reference path)
        const auto st2 = request_stats();
        const uint64_t d_hits = st2.hits, d_miss = st2.misses;
        say("DONE %lld %lld %.1f %.1f %s %llu %llu %zu %llu %llu %llu\n", (long long) produced,
                    (long long) prompt.size(), prompt_ms, decode_ms, finish,
                    (unsigned long long) req_spec_hits, (unsigned long long) req_spec_steps,
                    reuse, (unsigned long long) d_hits, (unsigned long long) (d_hits + d_miss),
                    (unsigned long long) spec_rounds);   // (11th: the drafter's verify steps, Abyss Terminal)
        std::fflush(stdout);
        if (profile) profile->done();
        const RequestSpan post_done_span(profile, RequestPhase::post_done);
        // this machine's expert usage, for the next start's warm-up (after DONE: the client is not kept waiting)
        if (model.fast()) model.save_usage();
        // (#24, MANTIC_EXPERT_HELPER_RESYNC; after DONE, off the request's clock, stopped by the next request)
        model.expert_helper_resync([&] {
            if (!o.serve) return false;
            // A STOP sent as the server stops reading, often right at DONE,
            // says nothing about whether another request has arrived.
            if (quit_req.load()) return true;
            std::lock_guard<std::mutex> lk(in_mu);
            return !in_lines.empty() || in_eof;
        });
        if (model.fast() && produced > 1 && decode_ms > 0) {
            const double n = (double) (produced - 1);
            std::fprintf(stderr,
                         "glm stat: decode %.2f ms/tok (%.2f tok/s) | vram hit %.2f%% | ram fetches %.2f/tok | "
                         "disk %.2f reads/tok in %.2f waits/tok, %.2f ms/tok | promotions %.2f/tok | cpu lane %.2f/tok "
                         "in %.2f ms/tok | prompt %.1f ms/tok | vram %lld/%lld ram %lld/%lld\n",
                         decode_ms / n, 1000.0 * n / decode_ms,
                         100.0 * (double) d_hits / (double) std::max<uint64_t>(1, d_hits + d_miss),
                         (double) (st2.ram_hits) / n, (double) (st2.disk_reads) / n,
                         (double) (st2.miss_layers) / n, (st2.disk_ms) / n,
                         (double) (st2.promotions) / n,
                         (double) (st2.cpu_experts) / n, (st2.cpu_ms) / n,
                         prompt_ms / (double) std::max<size_t>(1, prompt.size()), (long long) st2.pool_used,
                         (long long) st2.pool_slots, (long long) st2.ram_used, (long long) st2.ram_slots);
            model.gap_report();
            if (req_spec_steps > 0)
                std::fprintf(stderr, "glm spec: %llu of %llu drafts accepted (%.1f%%)\n",
                             (unsigned long long) req_spec_hits, (unsigned long long) req_spec_steps,
                             100.0 * (double) req_spec_hits / (double) req_spec_steps);
        }
        if (profile) profile->complete(finish);
        return 0;
    };

    if (!o.abl_build.empty()) return abl_build(model, o);
    if (!o.serve) {
        if (o.tokens.empty()) {
            std::fprintf(stderr, "maya generate: --tokens is required (this build has no tokenizer; see the "
                                 "header of src/program/main.cpp)\n");
            return 2;
        }
        // MANTIC_SCORE=<c>: score --tokens instead of generating.  Every token goes through the one-token decode
        // path (the tiers and the CPU lane as in a decode); the tokens after the first c are scored given the ones
        // before: mean NLL, perplexity, top-1 hits.  MANTIC_SCORE_DUMP=<file> writes each scored position's
        // log-softmax (n_vocab floats); MANTIC_SCORE_REF=<file> reads such a dump and reports KL(ref || this) and
        // how often both pick the same top token - the quality yardstick for engine changes and for quants.
        // MANTIC_SCORE_TOPK=<file> is the compact reference (the FP8 model's, tools/maya_quant): an int32 k, then
        // per scored position k int32 token ids (best first) and their k float log-probs.  KL over those k tokens plus
        // one bucket for the rest of the vocabulary.
        if (const char* sc = getenv("MANTIC_SCORE")) {
            char* score_end = nullptr;
            const unsigned long long score_context = std::strtoull(sc, &score_end, 10);
            if (!sc[0] || sc[0] == '-' || !score_end || *score_end ||
                score_context >= o.tokens.size() - 1) {
                std::fprintf(stderr, "maya generate: SCORE needs a context followed by at least one scored token\n");
                return 1;
            }
            const size_t c = (size_t) score_context;
            const char* score_prefill = getenv("MANTIC_SCORE_PREFILL");
            if (score_prefill && std::strcmp(score_prefill, "required") == 0 && c > 2 && c < o.tokens.size() &&
                (!model.fast() || model.prefill_chunk() <= 0)) {
                std::printf("ERR score requires batched prefill, but no prompt chunk fits\n");
                return 1;
            }
            const char* dump = getenv("MANTIC_SCORE_DUMP");
            const char* ref = getenv("MANTIC_SCORE_REF");
            const char* tkf = getenv("MANTIC_SCORE_TOPK");
            if (ref && *ref && tkf && *tkf) {
                std::fprintf(stderr, "maya generate: select a single score reference format\n");
                return 1;
            }
            std::FILE* df = dump && dump[0] ? std::fopen(dump, "wb") : nullptr;
            std::FILE* rf = ref && ref[0] ? std::fopen(ref, "rb") : nullptr;
            std::FILE* tf = tkf && tkf[0] ? std::fopen(tkf, "rb") : nullptr;
            int32_t tk = 0;
            if ((dump && dump[0] && !df) || (ref && ref[0] && !rf) || (tkf && tkf[0] && !tf) ||
                (tf && (std::fread(&tk, sizeof tk, 1, tf) != 1 || tk <= 0 || tk > n_vocab))) {
                std::fprintf(stderr, "maya generate: cannot open the score dump/reference\n");
                return 1;
            }
            mantic::program::TopKReference compact((size_t) tk, (size_t) n_vocab);
            const auto& tid = compact.ids;
            const auto& tlp = compact.logp;
            model.set_host_logits(true);
            model.reset();
            std::vector<float> lg, ls((size_t) n_vocab), rl((size_t) n_vocab);
            double nll = 0.0, kl = 0.0, kl_max = 0.0;
            size_t n = 0, top1 = 0, same = 0, nref = 0;
            const auto ts = std::chrono::steady_clock::now();
            // MANTIC_SCORE_PREFILL=1: the unscored context (all but its last token) through the prompt path, so a
            // long context is scored in minutes (the KV-cache formats at 128K); the scored tokens stay token by token.
            // "required" rejects a disabled batch path instead of silently scoring a long prefix token by token.
            size_t i0 = 0;
            if (score_prefill != nullptr && model.fast() && model.prefill_chunk() > 0 && c > 2 &&
                c < o.tokens.size()) {
                const std::vector<int32_t> part(o.tokens.begin(), o.tokens.begin() + (long) (c - 1));
                if (!model.prefill(part, err, (int32_t) o.tokens[c - 1])) {
                    std::printf("ERR %s\n", err.empty() ? "prefill" : err.c_str());
                    return 1;
                }
                i0 = c - 1;
            }
            // MANTIC_SCORE_VERIFY=<T> (deepseek4): the tokens through the verify window, T at a time - its logits
            // against the one-token path's (the speculative decode's correctness yardstick)
            const int vt = [] {
                const char* v = getenv("MANTIC_SCORE_VERIFY");
                return v ? std::max(0, std::min(mantic::core::Ds41Model::kVerifyMax, std::atoi(v))) : 0;
            }();
            const bool use_verify = vt >= 1 && model.verify_ready();
            if (vt >= 1 && !use_verify) std::fprintf(stderr, "maya generate: MANTIC_SCORE_VERIFY: no verify path\n");
            std::vector<std::vector<float>> wl;   // the window's logits
            size_t w0 = 0, wn = 0;
            const auto ts_tok = std::chrono::steady_clock::now();   // (after the prompt path's part, if any)
            for (size_t i = i0; i + 1 < o.tokens.size(); ++i) {
                if (use_verify) {
                    if (i >= w0 + wn) {
                        w0 = i;
                        wn = std::min((size_t) vt, o.tokens.size() - 1 - i);
                        const std::vector<int32_t> win(o.tokens.begin() + (long) i, o.tokens.begin() + (long) (i + wn));
                        if (!model.verify(win, err, Model::VerifyOutput::logits)) {
                            std::printf("ERR %s\n", err.c_str());
                            return 1;
                        }
                        wl.assign(wn, {});
                        for (size_t j = 0; j < wn; ++j)
                            if (!model.verify_logits((int) j, wl[j], err)) {
                                std::printf("ERR %s\n", err.c_str());
                                return 1;
                            }
                    }
                    lg = wl[i - w0];
                } else if (!model.forward({(int32_t) o.tokens[i]}, lg, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (i + 1 <= c) continue;
                float mx = lg[0];
                size_t am = 0;
                for (size_t v = 1; v < (size_t) n_vocab; ++v)
                    if (lg[v] > mx) {
                        mx = lg[v];
                        am = v;
                    }
                double se = 0.0;
                for (size_t v = 0; v < (size_t) n_vocab; ++v) se += std::exp((double) lg[v] - mx);
                const double lse = mx + std::log(se);
                if (!std::isfinite(lse)) {
                    std::fprintf(stderr, "maya generate: nonfinite logits at position %zu\n", n + 1);
                    return 1;
                }
                for (size_t v = 0; v < (size_t) n_vocab; ++v) ls[v] = (float) (lg[v] - lse);
                const size_t nx = (size_t) o.tokens[i + 1];
                nll -= ls[nx];
                top1 += am == nx;
                ++n;
                if (df && std::fwrite(ls.data(), sizeof(float), ls.size(), df) != ls.size()) {
                    std::fprintf(stderr, "maya generate: short score dump write\n");
                    return 1;
                }
                if (rf) {
                    if (std::fread(rl.data(), sizeof(float), rl.size(), rf) != rl.size()) {
                        std::fprintf(stderr, "maya generate: truncated score reference at position %zu\n", n);
                        return 1;
                    }
                    double k = 0.0;
                    size_t ra = 0;
                    for (size_t v = 0; v < (size_t) n_vocab; ++v) {
                        if (!std::isfinite(rl[v]) || !std::isfinite(ls[v])) {
                            std::fprintf(stderr, "maya generate: nonfinite score/reference probability\n");
                            return 1;
                        }
                        const double p = std::exp((double) rl[v]);
                        if (p > 0.0) k += p * ((double) rl[v] - (double) ls[v]);
                        if (rl[v] > rl[ra]) ra = v;
                    }
                    kl += k;
                    kl_max = std::max(kl_max, k);
                    same += ra == am;
                    ++nref;
                }
                if (tf) {
                    if (!compact.read(tf, n)) {
                        std::fprintf(stderr, "maya generate: invalid or truncated top-k reference at position %zu\n", n);
                        return 1;
                    }
                    double k = 0.0, pr = 0.0, pt = 0.0;
                    for (int32_t j = 0; j < tk; ++j) {
                        const double p = std::exp((double) tlp[j]);
                        k += p * ((double) tlp[j] - (double) ls[(size_t) tid[j]]);
                        pr += p;
                        pt += std::exp((double) ls[(size_t) tid[j]]);
                    }
                    const double rr = std::max(1.0 - pr, 1e-12), rt = std::max(1.0 - pt, 1e-12);
                    if (pr < 1.0) k += rr * (std::log(rr) - std::log(rt));
                    kl += k;
                    kl_max = std::max(kl_max, k);
                    same += (size_t) tid[0] == am;
                    ++nref;
                }
            }
            std::FILE* reference = rf ? rf : tf;
            if (reference && !mantic::program::reference_complete(reference, nref, n)) {
                std::fprintf(stderr, "maya generate: score reference has extra data or a read error\n");
                return 1;
            }
            if (df && std::fclose(df) != 0) {
                std::fprintf(stderr, "maya generate: cannot finish score dump\n");
                return 1;
            }
            if (rf) std::fclose(rf);
            if (tf) std::fclose(tf);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            std::printf("SCORE %zu tokens: nll %.5f ppl %.4f top1 %.2f%%", n, nll / (double) std::max<size_t>(1, n),
                        std::exp(nll / (double) std::max<size_t>(1, n)), 100.0 * (double) top1 / (double) std::max<size_t>(1, n));
            if (nref > 0)
                std::printf(" | vs ref: KL %.6f (max %.4f), same top token %.2f%%", kl / (double) nref, kl_max,
                            100.0 * (double) same / (double) nref);
            const auto stc = model.fast_stats();
            std::printf(" | %.1f ms/token (token path %.2f) | cpu lane %llu experts, vram hit %.2f%%\n",
                        1000.0 * sec / (double) std::max<size_t>(1, o.tokens.size() - 1),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_tok).count() /
                            (double) std::max<size_t>(1, o.tokens.size() - 1 - i0),
                        (unsigned long long) stc.cpu_experts,
                        100.0 * (double) stc.hits / (double) std::max<uint64_t>(1, stc.hits + stc.misses));
            return 0;
        }
        Request R;
        R.ids = o.tokens;
        R.max_new = o.max_new;
        R.sp = sp;
        R.abl = abl_def;
        R.stop = std::make_shared<std::atomic<bool>>(false);
        R.stop_epoch = stop_seq.load();
        turns.enter(0);
        const int rc = run_request(R, 0);
        turns.leave(0);
        return rc;
    }

    // issue #40: a prompt that stopped moving (the GPU idle, a host thread spinning on a flag) waited forever - the
    // server's own stall check counts a spinning thread as work.  A prompt layer or a token is the heartbeat; a big
    // chunk's layer on a slow PC takes seconds, so three minutes of none is a hang.
    start_serve_watchdog(180);
    // the serve wire contract (serve/server.py): READY <max_context> [stop] once, then GEN <max_new>
    // [<key>=<value> ...] <id,id,...> lines - the sampling keys are per request and the ids are the LAST
    // token. "stop" advertises cooperative cancellation, including within prefill chunks.
    // "mux=<n>": requests may carry rid=<id> and up to n of them run at once (serve/engine.py).
    std::printf("READY %lld stop mux=%d\n", (long long) o.max_context, n_sessions);
    std::fprintf(stderr, "mantic DS4.1: GEN <max_new> [keys] <ids>; QUIT to end\n");
    mantic::program::LogposWriter logpos;
    std::vector<int32_t> lp_ctx;   // LOGP: the context the saved state belongs to (the state before its last token)
    // THE WORKERS: a request in flight each (as many as there are sessions; more wait in line).  The serve loop only
    // reads and hands over - a STOP or another GEN reaches the engine while requests run.
    std::mutex job_mu;
    std::condition_variable job_cv, idle_cv;
    std::deque<std::unique_ptr<Request>> jobs;
    int in_flight = 0;
    bool jobs_end = false;
    std::vector<std::thread> workers;
    for (int w = 0; w < n_sessions; ++w)
        workers.emplace_back([&, w] {
            for (;;) {
                std::unique_ptr<Request> R;
                {
                    std::unique_lock<std::mutex> lk(job_mu);
                    job_cv.wait(lk, [&] { return !jobs.empty() || jobs_end; });
                    if (jobs.empty()) return;
                    R = std::move(jobs.front());
                    jobs.pop_front();
                    // its place in line while the queue is still held: the requests take the model in the order
                    // they arrived, whichever worker wakes first
                    turns.line_up(w);
                }
                turns.wait_turn(w);
                // the watchdog watches from here until no request is left, whichever way they end
                mantic::core::progress().busy.store(true);
                mantic::core::progress_at("the request");
                run_request(*R, w);
                turns.leave(w);
                if (!R->rid.empty()) {
                    std::lock_guard<std::mutex> lk(in_mu);
                    const auto it = stop_flags.find(R->rid);
                    if (it != stop_flags.end() && it->second == R->stop) stop_flags.erase(it);
                }
                {
                    std::lock_guard<std::mutex> lk(job_mu);
                    if (--in_flight == 0) {
                        mantic::core::progress().busy.store(false);
                        mantic::core::progress_at("idle");
                    }
                }
                idle_cv.notify_all();
            }
        });
    const auto wait_idle = [&] {   // the commands that run alone: after the requests in flight
        std::unique_lock<std::mutex> lk(job_mu);
        idle_cv.wait(lk, [&] { return in_flight == 0; });
    };
    const int main_turn = Model::kSeqs;
    std::string line;
    uint64_t line_epoch = 0;
    while (next_line(line, line_epoch)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "STOP") continue;   // a stray one between requests: ignore
        // LOGP and LOGPOS run alone, on the first session's sequence, and the watchdog watches them
        struct AloneScope {
            mantic::program::Turns& turns;
            int w;
            AloneScope(mantic::program::Turns& t, int id) : turns(t), w(id) {
                turns.enter(w);
                mantic::core::progress().busy.store(true);
                mantic::core::progress_at("the request");
            }
            ~AloneScope() {
                mantic::core::progress().busy.store(false);
                mantic::core::progress_at("idle");
                turns.leave(w);
            }
        };
        std::optional<AloneScope> alone;
        if (cmd == "LOGP" || (cmd == "LOGPOS" && getenv("MANTIC_LOGPOS") != nullptr)) {
            wait_idle();
            alone.emplace(turns, main_turn);
            model.seq_bind(0);
        }
        Session& S0 = sessions[0];
        // LOGP <n_ctx> <id,id,...>: the summed log-probability of the tokens from n_ctx on given those before
        // ("LP <sum> <n> <1 if every one was the most likely>") - the multiple-choice scoring of the zero-shot suite
        // (tools/maya_quant/zs_tasks.py).  A context identical to the previous request's is restored, not read again
        // (the choices of one question share it).
        // Opt-in teacher forcing without sampling, prompt reuse or speculative windows.
        // LOGPOS <ids> writes positions 0..N-2 to MANTIC_LOGPOS, then LPDONE N-1 seconds.
        if (cmd == "LOGPOS" && getenv("MANTIC_LOGPOS") != nullptr) {
            mantic::program::begin_logpos(stop_req);
            std::string ids_s, extra, why;
            std::vector<int64_t> ids;
            ss >> ids_s;
            bool ok = !ids_s.empty() && !(ss >> extra) && parse_i64_list(ids_s.c_str(), ids, why) &&
                      ids.size() >= 2 && ids.size() <= (size_t) o.max_context;
            for (int64_t id : ids) ok = ok && id >= 0 && id < n_vocab;
            if (!ok) {
                std::printf("ERR LOGPOS invalid ids/context\n");
                std::fflush(stdout);
                continue;
            }
            if (!logpos.open(getenv("MANTIC_LOGPOS"), getenv("MANTIC_LOGPOS_TOPK"),
                             (size_t) n_vocab, why)) {
                std::printf("ERR %s\n", why.c_str()); std::fflush(stdout); continue;
            }
            session_unsave(S0); lp_ctx.clear();
            mantic::program::prepare_logpos_model(model, abl_def);
            model.set_host_logits(true);
            const auto begin = std::chrono::steady_clock::now();
            std::vector<float> lg;
            const char* lp_prefill = getenv("MANTIC_LOGPOS_PREFILL");
            if (lp_prefill && std::strcmp(lp_prefill, "1") == 0) {
                std::vector<int32_t> input(ids.begin(), ids.end() - 1);
                model.prefill_logits = [&](int64_t pos, const std::vector<float>& row, std::string& e) {
                    if (mantic::program::logpos_cancelled(stop_req, quit_req)) { e = "LOGPOS cancelled"; return false; }
                    mantic::core::progress_at("LOGPOS: after position", pos);
                    mantic::core::progress_beat();
                    return logpos.write((size_t) pos, (int) ids[(size_t) pos + 1], row, e);
                };
                ok = model.prefill(input, why, (int32_t) ids.back());
                model.prefill_logits = nullptr;
                if (!ok && why.empty()) why = "LOGPOS prefill unavailable (enable prompt path)";
            } else for (size_t i = 0; ok && i + 1 < ids.size(); ++i) {
                if (mantic::program::logpos_cancelled(stop_req, quit_req)) { why = "LOGPOS cancelled"; ok = false; break; }
                ok = model.forward({(int32_t) ids[i]}, lg, why) &&
                     logpos.write(i, (int) ids[i + 1], lg, why);
                if (ok) {
                    mantic::core::progress_at("LOGPOS: after position", (int64_t) i);
                    mantic::core::progress_beat();
                    if ((i + 1) % 256 == 0) {
                        std::printf("LPPROGRESS %zu %zu %.6f\n", i + 1, ids.size() - 1,
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
                        std::fflush(stdout);
                    }
                }
            }
            model.set_host_logits(false);
            ok = logpos.flush(why) && ok;
            if (ok) {
                std::printf("LPDONE %zu %.6f\n", ids.size() - 1,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
            } else std::printf("ERR %s\n", why.c_str());
            std::fflush(stdout);
            // A partial request must not be mistaken for a complete request.
            if (!ok) {
                alone.reset();
                {   // (the workers are idle: LOGPOS ran alone)
                    std::lock_guard<std::mutex> lk(job_mu);
                    jobs_end = true;
                }
                job_cv.notify_all();
                for (auto& t : workers) t.join();
                return 1;
            }
            continue;
        }
        if (cmd == "LOGP") {
            int64_t n_ctx = 0;
            std::string ids_s;
            ss >> n_ctx >> ids_s;
            std::vector<int64_t> t64;
            std::string e;
            if (n_ctx < 2 || ids_s.empty() || !parse_i64_list(ids_s.c_str(), t64, e) || (int64_t) t64.size() <= n_ctx) {
                std::printf("ERR malformed LOGP line\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> t(t64.begin(), t64.end());
            session_unsave(S0);   // LOGP overwrites conversation state
            model.set_host_logits(true);
            const std::vector<int32_t> ctx(t.begin(), t.begin() + n_ctx);
            bool ok = true;
            if (!(model.fast() && ctx == lp_ctx && model.snapshot_restore())) {
                model.reset();
                std::vector<int32_t> head(t.begin(), t.begin() + n_ctx - 1);
                ok = model.prefill(head, err, t[(size_t) n_ctx - 1]);
                if (!ok && err.empty()) {   // no prompt path: the token path, 8 at a time
                    ok = true;
                    std::vector<float> lg0;
                    for (size_t i = 0; ok && i < head.size(); i += 8) {
                        const std::vector<int32_t> part(head.begin() + (long) i,
                                                        head.begin() + (long) std::min(head.size(), i + 8));
                        ok = model.forward(part, lg0, err);
                    }
                }
                lp_ctx.clear();
                if (ok && model.fast() && model.snapshot_save()) lp_ctx = ctx;
            }
            std::vector<float> lgv;
            double lp = 0.0;
            bool greedy = true;
            for (int64_t j = n_ctx; ok && j < (int64_t) t.size(); ++j) {
                ok = model.forward({t[(size_t) j - 1]}, lgv, err);
                if (!ok) break;
                float mx = lgv[0];
                size_t am = 0;
                for (size_t v = 1; v < lgv.size(); ++v)
                    if (lgv[v] > mx) { mx = lgv[v]; am = v; }
                double se = 0.0;
                for (const float x : lgv) se += std::exp((double) x - mx);
                lp += (double) lgv[(size_t) t[(size_t) j]] - mx - std::log(se);
                greedy = greedy && am == (size_t) t[(size_t) j];
            }
            model.set_host_logits(false);
            if (!ok) {
                lp_ctx.clear();
                std::printf("ERR %s\n", err.c_str());
            } else {
                std::printf("LP %.6f %lld %d\n", lp, (long long) (t.size() - (size_t) n_ctx), greedy ? 1 : 0);
            }
            std::fflush(stdout);
            continue;
        }
        if (cmd == "GEN") {
            auto R = std::make_unique<Request>();
            ss >> R->max_new;
            mantic::kernels::SamplerParams rq = sp;
            bool any_key = false, greedy_req = false;
            R->abl = abl_def;         // abl=0|1: the refusal-direction edit for this request (as the engine started)
            std::string tok2, ids;
            while (ss >> tok2) {
                const size_t eq = tok2.find('=');
                if (eq == std::string::npos) {
                    ids = std::move(tok2); // the ids list is the last token on the line
                    continue;
                }
                const std::string k = tok2.substr(0, eq), v = tok2.substr(eq + 1);
                if (k == "temperature") {   // temperature=0 (or below): greedy, whatever else the line says
                    rq.temperature = (float) std::atof(v.c_str());
                    if (rq.temperature <= 0.0f) greedy_req = true;
                    else any_key = true;
                }
                else if (k == "top_p") { rq.top_p = (float) std::atof(v.c_str()); any_key = true; }
                else if (k == "top_k") { rq.top_k = std::atoi(v.c_str()); any_key = true; }
                else if (k == "min_p") { rq.min_p = (float) std::atof(v.c_str()); any_key = true; }
                else if (k == "seed") { rq.seed = (uint64_t) std::atoll(v.c_str()); }
                else if (k == "think_budget") { R->think_budget = std::atoll(v.c_str()); }
                else if (k == "think_end") { R->think_end = std::atoi(v.c_str()); }
                else if (k == "spec_min_p") { R->spec_min_p = std::atof(v.c_str()); }
                else if (k == "pcie_frac") { R->pcie = std::atof(v.c_str()); }
                else if (k == "cpu_threads") { R->threads = std::atoi(v.c_str()); }
                else if (k == "abl") { R->abl = abl_def && std::atoi(v.c_str()) != 0; }
                else if (k == "spec") { R->spec = std::atoi(v.c_str()) != 0; }
                else if (k == "fresh") { R->fresh = std::atoi(v.c_str()) != 0; }
                else if (k == "park") { R->park = std::atoi(v.c_str()) != 0; }
                else if (k == "joint") { R->joint = std::atoi(v.c_str()) != 0; }
                else if (k == "room") { R->room = std::max<long long>(0, std::atoll(v.c_str())); }
                else if (k == "force") { R->force_file = v; }
                else if (k == "rid") { R->rid = v; }
                else if (k == "img") {
                    for (size_t at = 0; at <= v.size();) {
                        const size_t comma = std::min(v.find(',', at), v.size());
                        if (comma > at) R->img_files.push_back(v.substr(at, comma - at));
                        at = comma + 1;
                    }
                }
                // penalty_* need machinery this mode does not have (history rows): ignored rather than approximated
            }
            if (any_key) rq.greedy = false;   // any sampler key switches the request to the sampled path
            if (greedy_req) rq.greedy = true;
            R->sp = rq;
            std::string e;
            {   // its own STOP flag: the reader made it with the line (a request without an id has none to find)
                std::lock_guard<std::mutex> lk(in_mu);
                const auto it = stop_flags.find(R->rid);
                R->stop = !R->rid.empty() && it != stop_flags.end() ? it->second
                                                                    : std::make_shared<std::atomic<bool>>(false);
            }
            R->stop_epoch = line_epoch;
            const auto refused = [&] {   // (answered with ERR here: no worker will take its STOP flag back)
                if (R->rid.empty()) return;
                std::lock_guard<std::mutex> lk(in_mu);
                const auto it = stop_flags.find(R->rid);
                if (it != stop_flags.end() && it->second == R->stop) stop_flags.erase(it);
            };
            // (negative ids: image rows, checked against the request's img= files by the worker)
            if (R->max_new <= 0 || ids.empty() || !parse_i64_list(ids.c_str(), R->ids, e, true)) {
                say_line(R->rid, "ERR malformed GEN line\n");
                refused();
                continue;
            }
            if (!check_request_budget(R->rid, R->ids.size(), R->max_new)) {
                refused();
                continue;
            }
            lp_ctx.clear();   // a generation saves its own state over LOGP's
            {
                std::lock_guard<std::mutex> lk(job_mu);
                ++in_flight;
                jobs.push_back(std::move(R));
            }
            job_cv.notify_one();
            continue;
        }
        if (cmd.empty()) continue;
        std::printf("ERR unsupported command '%s' (GEN, LOGP, LOGPOS, STOP and QUIT)\n", cmd.c_str());
    }
    // the end: the requests in flight finish (the server stops them first), then the workers go
    {
        std::lock_guard<std::mutex> lk(job_mu);
        jobs_end = true;
    }
    job_cv.notify_all();
    for (auto& t : workers) t.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM.  With the
    // default lazy loading, a kernel first used mid-prompt (MMQ for IQ3_XXS at 64K+ on a 12 GB card) found no VRAM
    // left for its code and the engine ended ("out of memory: cudaFuncSetAttribute").  Costs ~30 MB of VRAM.
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    }
    Options o;
    bool have_tokens = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--glm-pack")
            o.pack = next("--glm-pack");
        else if (a == "--glm-ram-resident") {
            setenv("MANTIC_RAM_RESIDENT", "1", 1);
        }
        else if (a == "--glm-ram-slack") {
            const char* v = next("--glm-ram-slack");
            setenv("MANTIC_RAM_SLACK", v, 1);
        }
        else if (a == "--tokens") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { std::fprintf(stderr, "%s\n", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::ifstream input(next("--tokens-file"));
            if (!input) { std::fprintf(stderr, "cannot open token file\n"); return 2; }
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) { std::fprintf(stderr, "cannot read token file\n"); return 2; }
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                std::fprintf(stderr, "malformed token file: %s\n", error.c_str()); return 2;
            }
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
        else if (a == "--context-pool") o.context_pool = std::atoll(next("--context-pool"));
        else if (a == "--dynamic-kv") o.dynamic_kv = true;
        else if (a == "--dynamic-pool") o.dynamic_pool = true;
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) std::atoll(next("--seed")); o.greedy = false; }
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") o.top_p = (float) std::atof(next("--top-p"));
        else if (a == "--temperature") o.temperature = (float) std::atof(next("--temperature"));
        else if (a == "--kv") o.kv = next("--kv");
        else if (a == "--prefill") {
            const std::string v = next("--prefill");
            o.prefill_arg = v;
        }
        else if (a == "--spec") o.spec = std::atoi(next("--spec"));
        else if (a == "--stop-eos") { o.stop_eos = true; o.eos_given = true; }
        else if (a == "--layer-split") o.layer_split = next("--layer-split");
        else if (a == "--serve") o.serve = true;
        else if (a == "--uncensor") o.uncensor = next("--uncensor");
        else if (a == "--abl-build") o.abl_build = next("--abl-build");
        else if (a == "--abl-prompts") o.abl_prompts = next("--abl-prompts");
        else if (a == "--abl-max-kl") o.abl_max_kl = std::atof(next("--abl-max-kl"));
        else if (a == "--abl-candidates") o.abl_candidates = std::max(1, std::atoi(next("--abl-candidates")));
        else if (a == "--abl-layer") o.abl_layer = std::atoi(next("--abl-layer"));
        else if (a == "--abl-dirs") o.abl_dirs = next("--abl-dirs");
        else if (a == "--abl-gen") o.abl_gen = std::max(0, std::min(256, std::atoi(next("--abl-gen"))));
        else if (a == "--abl-rank") o.abl_rank = std::min(4, std::max(1, std::atoi(next("--abl-rank"))));
        else if (a == "--abl-scale") o.abl_scale = (float) std::atof(next("--abl-scale"));
        else if (a == "--abl-range") {
            const char* v = next("--abl-range");
            if (std::sscanf(v, "%lf,%lf", &o.abl_lo, &o.abl_hi) != 2 || o.abl_lo < 0.0 || o.abl_hi > 1.0 || o.abl_lo > o.abl_hi) {
                std::fprintf(stderr, "--abl-range: LO,HI with 0 <= LO <= HI <= 1\n");
                std::exit(2);
            }
        }
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { std::fprintf(stderr, "--eos-ids: %s\n", e.c_str()); return 2; }
            o.stop_eos = true;
            o.eos_given = true;
        }
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (!o.pack.empty()) {
        if (o.kv != "fp16") {
            std::fprintf(stderr, "Mantic DS4.1 uses the fixed FP16 KV layout\n");
            return 2;
        }
        return ds41_generate(o);
    }
    std::fprintf(stderr, "Mantic requires --glm-pack for the supported DS4.1 checkpoint\n");
    return 2;
}
