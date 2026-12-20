// Engram table loading, coordinated reads, staging and token history.
#include "fast_state.hpp"
#include "engram_pipeline.hpp"
#include "engram_rows.cuh"
#include "engram_staging.cuh"
#include "engram_profile.cuh"
#include "engram_coordinator.hpp"
#include "mantic/model.hpp"
#include "mantic/knobs.hpp"
#include "kernels/cuda/attention.hpp"
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/fast.hpp"
#include "prefill/join_cut.hpp"

#include "ggml.h"
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <thread>
#include <mutex>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engram_constants.hpp"

namespace mantic::core {
using namespace engram_detail;
namespace gf = mantic::kernels::fast;
namespace d41 = mantic::kernels::dsv41;
namespace {
// the Engram reads' own threads (the fast path's workers are the MoE service's: the token's rows are read before
// layer 0, a prompt chunk's while the service is idle - either way not on the workers' callers): run(n, fn) calls
// fn(0..n-1) across them and the caller
struct EngPool {
    std::mutex m;
    std::condition_variable cv, done_cv;
    std::function<void(int)> fn;
    int n = 0, left = 0;
    std::atomic<int> next{0};
    uint64_t gen = 0;
    std::vector<std::thread> th;
    explicit EngPool(int threads) {
        for (int i = 0; i < threads; ++i)
            th.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> l(m);
                    cv.wait(l, [&] { return gen != seen; });
                    seen = gen;
                    l.unlock();
                    drain();
                }
            });
        for (auto& t : th) t.detach();   // (lives as long as the process; idle threads sleep on cv)
    }
    void drain() {
        int done = 0;
        for (int j; (j = next.fetch_add(1)) < n;) {
            fn(j);
            ++done;
        }
        if (done > 0) {
            std::lock_guard<std::mutex> l(m);
            left -= done;
            if (left == 0) done_cv.notify_all();
        }
    }
    void run(int jobs, std::function<void(int)> f) {
        if (jobs <= 0) return;
        {
            std::lock_guard<std::mutex> l(m);
            fn = std::move(f);
            n = jobs;
            left = jobs;
            next = 0;
            ++gen;
        }
        cv.notify_all();
        drain();
        std::unique_lock<std::mutex> l(m);
        done_cv.wait(l, [&] { return left == 0; });
    }
};

// the Engram tables (pack/engram.txt, engram_token_map.u32 - tools/iq_pack.py write_engram) and the n-gram history
struct V41Engram {
    int gtype = -1;            // the rows' ggml type: IQ4_NL, Q5_K or Q6_K (engram_rows.cuh - the formats the prompt path
    int row_bytes = 0;         // expands on the GPU), and one row's bytes (144 / 176 / 210)
    int fd[2] = {-1, -1};
    uint64_t off[2] = {0, 0}, rows[2] = {0, 0};
    int layer[2] = {-1, -1};
    uint32_t primes[2][kEngCols] = {};
    uint64_t mult[2][4] = {};
    uint32_t pad = 2;
    std::vector<uint32_t> tmap;
    std::vector<int32_t> hist;   // the compressed id of the token at each position (the n-grams read the three before -
                                 // a rewind to any position stays exact); kEngDead past a sequence start
    std::vector<uint64_t> chunk; // the prompt path's chunk: 2 x 24 row numbers a token
    // the RAW ROW CACHE (Xolotl's: the n-grams repeat - a few common ones hold most rows): direct-mapped, a row's raw
    // bytes by (table, row); MANTIC_DS41_ENGRAM_CACHE_MB (default 256, ~1M rows; 0: none).  The page cache keeps a
    // 4 KB page for each row of 144, 176 or 210 bytes, some 20x the room
    std::vector<uint64_t> tag;   // (table << 63 | row) + 1, 0: empty
    std::vector<uint8_t> cache;
    uint64_t cmask = 0;
    std::mutex stripe[256];
    std::atomic<uint64_t> hits{0}, misses{0};
    std::unique_ptr<EngPool> pool;
    // the token's rows in the BACKGROUND (MANTIC_DS41_ENGRAM_ASYNC, default on): a decode token's 48 row reads used to
    // hold the host before layer 0's launch while the GPU idled (the token is known only once the last one ended);
    // now one thread reads table 0's 24 rows, flags them, then table 1's, and the device waits at layers 1 / 14
    std::mutex am;
    std::condition_variable acv;
    bool a_have = false, a_busy = false, a_bad = false;
    std::string a_err;
    uint64_t a_rows[2 * kEngCols] = {};
    float* a_dst = nullptr;
    unsigned int* a_flag = nullptr;
    unsigned int a_seq = 0;
    bool a_started = false;   // the worker, started once (detached like the pools: it lives as long as the process)
    // a prompt chunk's rows are READ AHEAD of the layers that use them (table 0's while layer 0 runs, then table 1's
    // for layer 14): one plan a window (engram_coordinator.hpp), its producer thread p_th over the pool's readers,
    // stopped and joined before the next chunk, token or verify window takes the pool
    std::thread p_th;
    uint64_t raw_rows = 0, raw_unique = 0, raw_bytes = 0;
    bool io_enabled = false;   // this chunk has a plan (dsv41_engram_hash to the end of its second table)
    std::unique_ptr<engram_detail::CoordinatedRows> io_plan;
    // the two slots a prompt read stages its rows through, opened at the first read and kept (engram_staging.hpp)
    std::unique_ptr<engram_detail::CudaStaging> pipe;
    engram_detail::CoordinatedRows::Snapshot io_retired;
    uint64_t io_windows = 0;
    double io_demand_wait_ms = 0;
};

bool engram_open(const std::string& pack, V41Engram& E, std::string& err) {
    std::ifstream f(pack + "/engram.txt");
    if (!f) { err = "deepseek41: " + pack + "/engram.txt is missing (re-pack with tools/iq_pack.py)"; return false; }
    std::string line;
    int tables = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        std::string key;
        is >> key;
        if (key == "format") {   // format ggml <type> <row bytes>
            std::string name;
            int type = -1, bytes = 0;
            is >> name >> type >> bytes;
            // The rows the prompt path expands on the GPU (engram_rows.cuh); ggml decodes the same formats for a token.
            const bool known = name == "ggml" && type >= 0 && type < GGML_TYPE_COUNT;
            if (!known || engram_row_bytes(type) == 0 || bytes != engram_row_bytes(type) || bytes > kEngRowMax ||
                ggml_row_size((ggml_type) type, kEngDim) != (size_t) bytes) {
                err = "deepseek41: engram.txt: the Engram tables' rows are " +
                      (known ? std::string(ggml_type_name((ggml_type) type)) : name) +
                      " - this engine reads IQ4_NL, Q5_K and Q6_K tables";
                return false;
            }
            E.gtype = type;
            E.row_bytes = bytes;
        } else if (key == "table") {
            int k = -1, il = -1;
            uint64_t off = 0, rows = 0;
            is >> k >> il >> off >> rows;
            std::string path;
            std::getline(is, path);
            path.erase(0, path.find_first_not_of(' '));
            if (k < 0 || k > 1 || path.empty()) { err = "deepseek41: engram.txt: bad table line"; return false; }
            E.fd[k] = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (E.fd[k] < 0) { err = "deepseek41: cannot open the Engram table in " + path; return false; }
            posix_fadvise(E.fd[k], 0, 0, POSIX_FADV_RANDOM);   // (single rows at random: no readahead)
            E.off[k] = off;
            E.rows[k] = rows;
            E.layer[k] = il;
            ++tables;
        } else if (key == "primes") {
            for (int k = 0; k < 2; ++k)
                for (int c = 0; c < kEngCols; ++c) is >> E.primes[k][c];
        } else if (key == "multipliers") {
            for (int k = 0; k < 2; ++k)
                for (int j = 0; j < 4; ++j) is >> E.mult[k][j];
        } else if (key == "pad") {
            is >> E.pad;
        }
    }
    if (tables != 2) { err = "deepseek41: engram.txt names " + std::to_string(tables) + " tables, not 2"; return false; }
    if (E.gtype < 0) { err = "deepseek41: engram.txt names no row format"; return false; }
    for (int k = 0; k < 2; ++k) {
        uint64_t sum = 0;
        for (int c = 0; c < kEngCols; ++c) sum += E.primes[k][c];
        if (sum > E.rows[k]) { err = "deepseek41: the Engram buckets run past the table's rows"; return false; }
    }
    std::ifstream t(pack + "/engram_token_map.u32", std::ios::binary | std::ios::ate);
    if (!t) { err = "deepseek41: " + pack + "/engram_token_map.u32 is missing"; return false; }
    const std::streamsize n = t.tellg();
    t.seekg(0);
    E.tmap.resize((size_t) n / 4);
    t.read((char*) E.tmap.data(), (std::streamsize) E.tmap.size() * 4);
    return true;
}
}

bool Ds41Model::dsv41_engram_setup(std::string& err) {
    const Ds41Geometry& g = g_;
    // (the prompt path's staging and its FP16 block are inside this allowance: prefill_v41_engram_block lends the
    //  projection cache what is above the reserve)
    if (engram_gpu_cap_bytes() < kEngramPipelineReserve) {
        err = "MANTIC_DS41_ENGRAM_GPU_MB must be at least " + std::to_string(kEngramPipelineReserve >> 20) +
              ": the Engram rows of a prompt are staged on the GPU";
        return false;
    }
    auto* E = new V41Engram();
    if (!engram_open(pack_dir_, *E, err)) {
        delete E;
        return false;
    }
    if (E->tmap.size() < (size_t) g.n_vocab) {
        delete E;
        err = "deepseek41: the Engram token map is shorter than the vocabulary";
        return false;
    }
    for (int k = 0; k < 2; ++k)
        if (E->layer[k] < 0 || E->layer[k] >= g.n_layers || g.eng_slot[(size_t) E->layer[k]] != k) {
            delete E;
            err = "deepseek41: engram.txt's layers disagree with deepseek41.engram.layer_ids";
            return false;
        }
    E->hist.assign((size_t) max_ctx_ + 1, kEngDead);
    {   // the raw row cache (a power of two of rows) and the read threads
        const uint64_t mb = (uint64_t) mantic::core::env_num("MANTIC_DS41_ENGRAM_CACHE_MB", 256, 0, 65536);
        uint64_t n = 1;
        while (n * 2 * (uint64_t) E->row_bytes <= mb << 20) n *= 2;
        if (mb > 0 && n >= 1024) {
            E->tag.assign(n, 0ull);
            E->cache.resize(n * (uint64_t) E->row_bytes);
            E->cmask = n - 1;
        }
        // (the reader threads live as long as the process: a bound, so a typo does not start hundreds)
        E->pool = std::make_unique<EngPool>((int) mantic::core::env_num("MANTIC_DS41_ENGRAM_THREADS", 15, 0, 64));
        std::fprintf(stderr, "deepseek41: Engram row cache %.0f MB (%llu rows), %zu read threads\n",
                     (double) E->cache.size() / 1048576.0, (unsigned long long) (E->cmask ? E->cmask + 1 : 0),
                     E->pool->th.size() + 1);
    }
    v41_eng_ = E;
    return true;
}
void Ds41Model::dsv41_engram_report() const {
    if (const auto* E = (const V41Engram*) v41_eng_) {
        const uint64_t h = E->hits.load(), m = E->misses.load();
        std::fprintf(stderr, "deepseek41 Engram CUDA%d: %llu rows, %.1f%% from the row cache, %llu read\n",
                     dev_, (unsigned long long) (h + m), 100.0 * (double) h / (double) std::max<uint64_t>(1, h + m),
                     (unsigned long long) m);
        if (E->raw_rows) std::fprintf(stderr, "deepseek41 Engram compact: %llu logical rows, %llu unique rows, %.2f MiB uploaded\n",
                                      (unsigned long long) E->raw_rows, (unsigned long long) E->raw_unique,
                                      (double) E->raw_bytes / 1048576.0);
    }
}

void Ds41Model::dsv41_reset() {
    dsv41_engram_prompt_stop();
    if (auto* E = (V41Engram*) v41_eng_) std::fill(E->hist.begin(), E->hist.end(), kEngDead);
}

// Another resident sequence is bound (seq_bind): the outgoing one's history goes into its own keep (`out`, empty
// while it was bound), the incoming one's (`in`; a sequence never bound before has none yet) becomes the live one.
void Ds41Model::dsv41_engram_bind(std::vector<int32_t>& out, std::vector<int32_t>& in) {
    auto* E = (V41Engram*) v41_eng_;
    if (E == nullptr) return;
    if (in.empty()) in.assign((size_t) max_ctx_ + 1, kEngDead);
    out.swap(E->hist);
    E->hist.swap(in);
}

namespace {
// the 48 row numbers (2 tables x 24 heads) of the token at position p; records its compressed id at p
// img (or a negative id: Ds41Model::prefill_image_row): position p is an image row - its id is recorded DEAD (the
// n-grams of the text after it stop at the image, as llama.cpp's cid() of an embedding token) and its rows are the
// zero row (no Engram contribution)
bool engram_rows(V41Engram& E, int32_t tok, int64_t p, uint64_t* rows, std::string& err, bool img = false) {
    img = img || tok < 0;
    if (!img && (size_t) tok >= E.tmap.size()) { err = "deepseek41: Engram: token out of range"; return false; }
    if (p < 0 || (size_t) p >= E.hist.size()) { err = "deepseek41: Engram: position past the context"; return false; }
    const int32_t cur = img ? kEngDead : (int32_t) E.tmap[(size_t) tok];
    E.hist[(size_t) p] = cur;
    if (img) {
        for (int j = 0; j < 2 * kEngCols; ++j) rows[j] = kEngRowZero;
        return true;
    }
    uint32_t ids[4];
    bool blocked = false;
    for (int j = 0; j < 4; ++j) {
        const int32_t id = j == 0 ? cur : p - j >= 0 ? E.hist[(size_t) (p - j)] : kEngDead;
        blocked |= id == kEngDead;
        ids[j] = blocked ? E.pad : (uint32_t) id;
    }
    for (int k = 0; k < 2; ++k) {
        uint64_t h = (uint64_t) ids[0] * E.mult[k][0];
        uint64_t off = 0;
        for (int j = 1; j < 4; ++j) {
            h ^= (uint64_t) ids[j] * E.mult[k][j];
            for (int hd = 0; hd < 8; ++hd) {
                const int col = (j - 1) * 8 + hd;
                const uint32_t prime = E.primes[k][col];
                rows[k * kEngCols + col] = h % prime + off;
                off += prime;
            }
        }
    }
    return true;
}

// n bytes of table k's file at byte at (64-bit: the tables sit past 100 GB) -> dst
static bool engram_read(V41Engram& E, int k, uint64_t at, uint8_t* dst, size_t n,
                        engram_detail::HostCounters* profile = nullptr) {
    engram_detail::HostTimer<> timer(nullptr, profile ? &profile->read_ns : nullptr);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pread(E.fd[k], dst + done, n - done, (off_t) (at + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (size_t) r;
        if (profile) profile->read_bytes.fetch_add((uint64_t) r, std::memory_order_relaxed);
    }
    return true;
}

// table k's 24 rows (row numbers rows[0..23]) -> dst, 24 x 256 floats
// one row of table k -> dst (256 floats), through the raw row cache
bool engram_raw_row(V41Engram& E, int k, uint64_t row, uint8_t* raw, std::string& err,
                    engram_detail::HostCounters* profile = nullptr) {
    if (k < 0 || k >= 2 || row >= E.rows[k]) { err = "deepseek41: Engram row out of range"; return false; }
    const int RB = E.row_bytes;
    bool hit = false;
    const uint64_t key = (((uint64_t) k << 63) | row) + 1;
    uint64_t slot = 0;
    if (E.cmask != 0) {
        slot = (row * 0x9E3779B97F4A7C15ull ^ (uint64_t) k) & E.cmask;
        std::lock_guard<std::mutex> l(E.stripe[slot & 255]);
        if (E.tag[slot] == key) {
            std::memcpy(raw, E.cache.data() + slot * (uint64_t) RB, (size_t) RB);
            hit = true;
        }
    }
    if (hit) {
        E.hits.fetch_add(1, std::memory_order_relaxed);
        if (profile) profile->cache_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (profile) profile->cache_misses.fetch_add(1, std::memory_order_relaxed);
        if (!engram_read(E, k, E.off[k] + row * (uint64_t) RB, raw, (size_t) RB, profile)) {
            err = "deepseek41: Engram row read failed";
            return false;
        }
        E.misses.fetch_add(1, std::memory_order_relaxed);
        if (E.cmask != 0) {
            std::lock_guard<std::mutex> l(E.stripe[slot & 255]);
            E.tag[slot] = key;
            std::memcpy(E.cache.data() + slot * (uint64_t) RB, raw, (size_t) RB);
        }
    }
    return true;
}

bool engram_row(V41Engram& E, int k, uint64_t row, float* dst, std::string& err,
                engram_detail::HostCounters* profile = nullptr) {
    if (row == kEngRowZero) {
        if (profile) profile->zero_rows.fetch_add(1, std::memory_order_relaxed);
        std::memset(dst, 0, kEngDim * sizeof(float));
        return true;
    }
    uint8_t raw[kEngRowMax];
    if (!engram_raw_row(E, k, row, raw, err, profile)) return false;
    engram_detail::HostTimer<> timer(nullptr, profile ? &profile->dequant_ns : nullptr);
    // llama.cpp's get_rows: ggml's dequantizer, F32 (a token's 48 rows and a verify window's; a prompt's are
    // expanded on the GPU - dsv41_engram_prompt - to the same values, rounded to FP16)
    ggml_get_type_traits((ggml_type) E.gtype)->to_float(raw, dst, kEngDim);
    return true;
}

bool engram_rows_par(V41Engram& E, int n, const uint64_t* rows, int kk, const int* ks, float* dst, std::string& err,
                     engram_detail::HostCounters* profile = nullptr);

// the background reader's loop (started on the first async token; lives as long as the process, as the pool does)
void engram_async_loop(V41Engram* E) {
    for (;;) {
        std::unique_lock<std::mutex> l(E->am);
        E->acv.wait(l, [&] { return E->a_have; });
        E->a_have = false;
        uint64_t rows[2 * kEngCols];
        std::memcpy(rows, E->a_rows, sizeof rows);
        float* dst = E->a_dst;
        unsigned int* flag = E->a_flag;
        const unsigned int seq = E->a_seq;
        l.unlock();
        std::string e;
        bool ok = true;
        for (int k = 0; k < 2; ++k) {
            if (ok && !engram_rows_par(*E, kEngCols, rows + (size_t) k * kEngCols, k, nullptr,
                                       dst + (size_t) k * kEngCols * kEngDim, e))
                ok = false;
            std::atomic_thread_fence(std::memory_order_release);
            // even on a failure: the layer's kernel spins on this flag (engram_wait) and must not hang the GPU; the
            // failure reaches the host at the token's end (dsv41_engram_ok) and the token's answer is an error
            std::atomic_ref<unsigned int>(flag[k]).store(seq, std::memory_order_release);
        }
        l.lock();
        if (!ok && !E->a_bad) { E->a_bad = true; E->a_err = e; }
        E->a_busy = false;
        E->acv.notify_all();
    }
}

void engram_pf_stop(V41Engram& E) {
    if (E.io_plan) E.io_plan->stop();
    if (E.p_th.joinable()) E.p_th.join();
    if (E.io_plan) {
        const auto s = E.io_plan->snapshot();
        E.io_retired.unique += s.unique;
        E.io_retired.submitted += s.submitted;
        E.io_retired.completed += s.completed;
        E.io_retired.workspace = std::max(E.io_retired.workspace, s.workspace);
        E.io_retired.hits += s.hits;
        E.io_retired.misses += s.misses;
        E.io_retired.read_bytes += s.read_bytes;
        E.io_plan.reset(); // every callback and source/payload access is joined
    }
}

// There is exactly one caller of E.pool->run while a plan exists. Foreground
// consumers wait/copy only; decode/verify first stop and join this producer.
bool engram_coordinated_open(V41Engram& E, int first) {
    if (!E.pool) return false;
    auto plan = engram_detail::CoordinatedRows::create(E.chunk.data(), (int) (E.chunk.size() / (2 * kEngCols)), first,
                                                       engram_detail::CoordinatedRows::budget_for(E.row_bytes),
                                                       E.row_bytes);
    if (!plan) return false;
    auto* p = plan.get();
    E.io_plan = std::move(plan);
    try {
        E.p_th = std::thread([&E, p] {
            try {
                // One long-lived job per reader, rather than one pool callback
                // per row: stop/failure drains at most 16 jobs, not a chunk's
                // remaining row count. Each successful claim completes before
                // that reader claims again, so the in-flight limit cannot deadlock.
                E.pool->run((int) std::min<size_t>(16, p->unique_rows()), [&E, p](int) {
                    engram_detail::CoordinatedRows::Job job;
                    while (p->claim(job)) {
                        std::string why;
                        bool ok = false;
                        try { ok = engram_raw_row(E, job.table, job.row, job.destination, why, &p->host); }
                        catch (...) { why = "deepseek41: coordinated Engram reader exception"; }
                        p->complete(job.id, ok, why);
                    }
                });
            } catch (...) { p->fail("deepseek41: coordinated Engram producer exception"); }
        });
    } catch (...) {
        E.io_plan.reset(); // thread creation failed before any read submission
        return false;
    }
    ++E.io_windows;
    return true;
}

void engram_coordinated_profile(V41Engram& E, engram_detail::CudaProfile* profile) {
    if (!profile || !E.io_enabled) return;
    auto s = E.io_retired;
    if (E.io_plan) {
        const auto live = E.io_plan->snapshot();
        s.unique += live.unique; s.submitted += live.submitted; s.completed += live.completed;
        s.workspace = std::max(s.workspace, live.workspace);
        s.hits += live.hits; s.misses += live.misses; s.read_bytes += live.read_bytes;
    }
    profile->coordinated_io = true;
    profile->io_windows = E.io_windows;
    profile->io_unique_rows = s.unique;
    profile->io_submitted_rows = s.submitted;
    profile->io_completed_rows = s.completed;
    profile->io_peak_workspace_bytes = s.workspace;
    profile->io_cache_hits = s.hits;
    profile->io_cache_misses = s.misses;
    profile->io_read_bytes = s.read_bytes;
    profile->io_demand_wait_ms = E.io_demand_wait_ms;
}

// waits for the background reader to be idle; its failure, if any, is this call's - and this call's only: the flag
// is cleared here, so one transient read error (an EIO, a drive's hiccup) fails the token it belonged to and not
// every V4.1 request after it (before, a_bad stayed set for the life of the process)
bool engram_sync(V41Engram& E, std::string& err) {
    std::unique_lock<std::mutex> l(E.am);
    E.acv.wait(l, [&] { return !E.a_busy; });
    if (E.a_bad) {
        err = E.a_err.empty() ? "deepseek41: Engram row read failed" : E.a_err;
        E.a_bad = false;
        E.a_err.clear();
        return false;
    }
    return true;
}

// n rows (table of each: k[j] or kk for all) -> dst rows, across the Engram pool
bool engram_rows_par(V41Engram& E, int n, const uint64_t* rows, int kk, const int* ks, float* dst, std::string& err,
                     engram_detail::HostCounters* profile) {
    std::atomic<bool> bad{false};
    std::mutex mu;
    E.pool->run(n, [&](int j) {
        std::string e;
        if (!engram_row(E, ks != nullptr ? ks[j] : kk, rows[j], dst + (size_t) j * kEngDim, e, profile)) {
            std::lock_guard<std::mutex> l(mu);
            err = e;
            bad = true;
        }
    });
    return !bad;
}
}  // namespace

bool Ds41Model::dsv41_engram_token(int32_t tok, std::string& err) {
    FastState* F = fast_;
    auto* E = (V41Engram*) v41_eng_;
    if (E == nullptr) { err = "deepseek41: Engram is not open"; return false; }
    static const bool async = [] {
        const char* v = getenv("MANTIC_DS41_ENGRAM_ASYNC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!engram_sync(*E, err)) return false;
    engram_pf_stop(*E);
    uint64_t rows[2 * kEngCols];
    if (!engram_rows(*E, tok, pos_ - 1, rows, err, false))
        return false; // (pos_ has moved past this token already)
    F->v41_eng_async = async && F->v41_eng_flag != nullptr;
    if (F->v41_eng_async) {
        if (++F->v41_eng_seq == 0u) F->v41_eng_seq = 1u;
        std::lock_guard<std::mutex> l(E->am);
        std::memcpy(E->a_rows, rows, sizeof rows);
        E->a_dst = F->v41_eng_h;
        E->a_flag = F->v41_eng_flag;
        E->a_seq = F->v41_eng_seq;
        E->a_have = true;
        E->a_busy = true;
        if (!E->a_started) {   // (a detached std::thread is never joinable: testing that started one a token, #20)
            E->a_started = true;
            std::thread(engram_async_loop, E).detach();
        }
        E->acv.notify_all();
        return true;
    }
    int ks[2 * kEngCols];
    for (int j = 0; j < 2 * kEngCols; ++j) ks[j] = j / kEngCols;
    if (!engram_rows_par(*E, 2 * kEngCols, rows, 0, ks, F->v41_eng_h, err)) return false;
    return fast::cuda_ok(cudaMemcpyAsync(F->v41_eng, F->v41_eng_h, (size_t) 2 * kEngCols * kEngDim * 4,
                                         cudaMemcpyHostToDevice, F->cs), "Engram token upload", err);
}

bool Ds41Model::dsv41_engram_hash(const int32_t* toks, int64_t p0, int T, std::string& err) {
    auto* E = (V41Engram*) v41_eng_;
    if (E == nullptr) { err = "deepseek41: Engram is not open"; return false; }
    if (!engram_sync(*E, err)) return false;   // (the pool is the background reader's too)
    engram_pf_stop(*E);
    E->io_enabled = false;
    E->io_retired = {};
    E->io_windows = 0;
    E->io_demand_wait_ms = 0;
    E->chunk.resize((size_t) T * 2 * kEngCols);
    for (int t = 0; t < T; ++t)
        if (!engram_rows(*E, toks[t], p0 + t, E->chunk.data() + (size_t)t * 2 * kEngCols, err, false))
            return false;
    if (T <= 0) return true;
    // The chunk's rows are read ahead from here on, in bounded windows that overlap the GPU's work: table 0's first
    // (layer 1 reads them right after layer 0), then table 1's (layer 14's). When the plan cannot be made nothing was
    // submitted, and the chunk fails here, before any layer ran.
    E->io_enabled = engram_coordinated_open(*E, 0);
    if (!E->io_enabled) { err = "deepseek41: the Engram read plan could not be allocated"; return false; }
    return true;
}

bool Ds41Model::dsv41_engram_prompt(int il, int T, float* R, std::string& err, engram_detail::CudaProfile* profile,
                                  int segment_cut) {
    engram_detail::HostTimer<> total(profile ? &profile->host_total_ms : nullptr);
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    auto* E = (V41Engram*) v41_eng_;
    const int k = F->L[(size_t) il].eng;
    if (E == nullptr || k < 0 || E->chunk.size() < (size_t) T * 2 * kEngCols) { err = "deepseek41: no Engram rows"; return false; }
    if (!E->io_enabled) { err = "deepseek41: the chunk has no Engram read plan"; return false; }
    bool prompt_ok = false;
    struct IoScope {
        V41Engram& e;
        engram_detail::CudaProfile* profile;
        bool& ok;
        int table;
        ~IoScope() {
            if (e.io_enabled && (!ok || table == 1)) engram_pf_stop(e);
            engram_coordinated_profile(e, profile);
        }
    } io_scope{*E, profile, prompt_ok, k};
    // The table's own bytes stay untouched: deduplicate the block's row IDs on the host, upload each row once, then
    // expand to FP16 on the GPU (engram_rows.cuh: IQ4_NL, Q5_K or Q6_K rows, the value ggml decodes). Each slot is reused
    // after its last GEMM/add finishes, so reads for block b+1 overlap block b's GPU work. The staging is the
    // model's: opened at its first prompt read for the table's row size, and kept.
    static_assert((size_t) kV41Blk * kEngCols == engram_detail::kStageRows);
    static_assert(engram_detail::kRowBytesMax <= engram_detail::kStageRowBytes);
    const size_t RB = (size_t) E->row_bytes;
    if (!E->pipe) {
        auto opened = std::make_unique<engram_detail::CudaStaging>(F->cs);
        if (!opened->open(E->row_bytes)) {
            (void) cudaGetLastError();
            err = "deepseek41: the Engram GPU staging buffers could not be allocated";
            return false;   // (its release frees what a partial open took; the next read tries again)
        }
        E->pipe = std::move(opened);
    }
    engram_detail::CudaStaging& pipe = *E->pipe;
    // However this read ends, nothing it queued may still use a slot when the next read takes it: on a failure the
    // producer stops first, then both streams drain (before io_scope joins the readers, as the staging's release
    // did when a read owned it).
    struct ReadEnd {
        V41Engram& e;
        engram_detail::CudaStaging& pipe;
        bool& ok;
        ~ReadEnd() {
            if (!ok && e.io_plan) e.io_plan->stop();
            pipe.drain();
        }
    } read_end{*E, pipe, prompt_ok};
    for (int b0 = 0, block = 0; b0 < T; ++block) {
        if (prefill_cancelled(err)) return false;
        auto& b = pipe.slot[block & 1];
        if (b.busy) {
            if (profile) ++profile->block_waits;
            engram_detail::HostTimer<> wait(profile ? &profile->block_wait_wall_ms : nullptr);
            if (!fast::cuda_ok(cudaEventSynchronize(b.done), "Engram staging slot", err)) return false;
        }
        // The joined chunk keeps one hash/read lifetime, but projections
        // retain the prefix and tail's original 256-token GEMM grids.
        const int bn = mantic::prefill::join_cut_mixer_rows(T, b0, kV41Blk, segment_cut), nr = bn * kEngCols;
        if (profile) { ++profile->blocks; ++profile->raw_blocks; profile->input_rows += nr; }
        engram_detail::HostTimer<> rows_time(profile ? &profile->host_rows_wall_ms : nullptr);
        const auto unique = compact_engram_rows(nr, [&](int r) {
            return E->chunk[(size_t) (b0 + r / kEngCols) * 2 * kEngCols + k * kEngCols + r % kEngCols];
        }, b.map_h);
        if (profile) {
            profile->raw_unique_rows += unique.size();
            uint64_t zero = 0;
            for (int r = 0; r < nr; ++r) zero += b.map_h[r] < 0;
            profile->zero_rows.fetch_add(zero, std::memory_order_relaxed);
        }
        {
            // An odd cut may make a GPU block straddle two aligned,
            // bounded host windows. Consume each covered range before
            // draining/replacing its plan; keep the GPU block intact.
            size_t copied = 0;
            for (int first = b0; first < b0 + bn;) {
                if (!E->io_plan || !E->io_plan->covers(first, 1)) {
                    engram_pf_stop(*E);
                    const int window_first = first / kV41Blk * kV41Blk;
                    if (!engram_coordinated_open(*E, window_first)) {
                        err = "deepseek41: coordinated Engram window allocation failed";
                        return false; // a submitted chunk cannot switch consumers
                    }
                }
                const int count = std::min(b0 + bn - first, E->io_plan->first() + E->io_plan->tokens() - first);
                engram_detail::HostTimer<> wait(&E->io_demand_wait_ms);
                if (!E->io_plan->wait_block(k, first, count, [&] { return prefill_stopping(); }, err)) return false;
                wait.finish();
                // Compact IDs follow first occurrence, even when that
                // occurrence belongs to a different host window.
                const int begin = (first - b0) * kEngCols, end = begin + count * kEngCols;
                for (int r = begin; r < end; ++r) if (b.map_h[r] == (int) copied) {
                    if (!E->io_plan->copy_logical(k, b0 + r / kEngCols, r % kEngCols, b.raw_h + copied * RB)) {
                        err = "deepseek41: coordinated Engram row missing after completion";
                        return false;
                    }
                    ++copied;
                }
                first += count;
            }
            if (copied != unique.size()) { err = "deepseek41: coordinated Engram compact map mismatch"; return false; }
        }
        rows_time.finish();
        E->raw_rows += nr; E->raw_unique += unique.size(); E->raw_bytes += unique.size() * RB + (size_t) nr * sizeof(int);
        if (profile) profile->upload_bytes += unique.size() * RB + (size_t) nr * sizeof(int);
        engram_detail::CudaTimer upload(profile, engram_detail::Phase::upload, pipe.copy);
        if ((!unique.empty() && !fast::cuda_ok(cudaMemcpyAsync(b.raw_d, b.raw_h, unique.size() * RB,
                                                                 cudaMemcpyHostToDevice, pipe.copy), "Engram raw upload", err)) ||
            !fast::cuda_ok(cudaMemcpyAsync(b.map_d, b.map_h, (size_t) nr * sizeof(int), cudaMemcpyHostToDevice,
                                            pipe.copy), "Engram map upload", err))
            return false;
        upload.finish();
        if (!fast::cuda_ok(cudaEventRecord(b.ready, pipe.copy), "Engram rows ready", err) ||
            !fast::cuda_ok(cudaStreamWaitEvent(F->cs, b.ready, 0), "Engram rows wait", err)) return false;
        {
            engram_detail::CudaTimer decode(profile, engram_detail::Phase::row_decode, F->cs);
            if (!fast::cuda_ok(engram_detail::engram_rows_f16(E->gtype, b.raw_d, b.map_d, nr, b.half_d, F->cs),
                               "Engram row decode", err))
                return false;
        }
        if (!prefill_v41_engram_block(il, bn, kEngCols * kEngDim, b.half_d,
                                      R + (size_t) b0 * 4 * g.n_embd, err, profile)) return false;
        if (!fast::cuda_ok(cudaEventRecord(b.done, F->cs), "Engram slot done", err)) return false;
        b.busy = true;
        b0 += bn;
    }
    prompt_ok = true;
    return true;
}

void Ds41Model::dsv41_engram_prompt_stop() {
    if (auto* E = (V41Engram*) v41_eng_) {
        engram_pf_stop(*E);
        E->io_enabled = false;
    }
}

// (pos / seq: column t's own position and resident sequence - a joint window's columns belong to several; null: the
//  bound sequence's positions p0 + t.  A column's n-grams read ITS sequence's history, which is swapped in for it.)
bool Ds41Model::dsv41_engram_window(const int32_t* toks, int64_t p0, int T, std::string& err, const int64_t* pos,
                                    const int* seq) {
    FastState* F = fast_;
    auto* E = (V41Engram*) v41_eng_;
    if (E == nullptr) { err = "deepseek41: Engram is not open"; return false; }
    if (T < 1 || T * 2 > kV41Blk) { err = "deepseek41: a verify window of " + std::to_string(T) + " columns"; return false; }
    if (!engram_sync(*E, err)) return false;   // (the pool is the background reader's too)
    engram_pf_stop(*E);
    // column t's table k: rows (t * 2 + k) * 24 .. of the prompt path's block buffers (pinned, then the device's)
    std::vector<uint64_t> rows((size_t) T * 2 * kEngCols);
    std::vector<int> ks(rows.size());
    for (int t = 0; t < T; ++t) {
        const int q = seq != nullptr ? seq[t] : seq_cur_;
        std::vector<int32_t>* other = q == seq_cur_ ? nullptr : &seqs_[(size_t) q].hist;
        if (other != nullptr) {
            if (other->empty()) other->assign((size_t) max_ctx_ + 1, kEngDead);
            other->swap(E->hist);
        }
        const bool ok = engram_rows(*E, toks[t], pos != nullptr ? pos[t] : p0 + t,
                                    rows.data() + (size_t) t * 2 * kEngCols, err, false);
        if (other != nullptr) other->swap(E->hist);
        if (!ok) return false;
        for (int j = 0; j < 2 * kEngCols; ++j) ks[(size_t) t * 2 * kEngCols + j] = j / kEngCols;
    }
    if (!engram_rows_par(*E, (int) rows.size(), rows.data(), 0, ks.data(), F->v41_pblk_h, err)) return false;
    return fast::cuda_ok(cudaMemcpyAsync(F->v41_pblk, F->v41_pblk_h, rows.size() * kEngDim * sizeof(float),
                                         cudaMemcpyHostToDevice, F->cs), "Engram window upload", err);
}

bool Ds41Model::dsv41_engram_window_add(int il, int t, float* R, std::string& err) {
    FastState* F = fast_;
    const int k = F->L[(size_t) il].eng;
    if (k < 0) { err = "deepseek41: layer " + std::to_string(il) + " has no Engram table"; return false; }
    return dsv41_engram_add(il, R, err, F->v41_pblk + (size_t) (t * 2 + k) * kEngCols * kEngDim);
}

// after a token's layers: the background reader's failure for this token, if any (its rows were never written, the
// layer computed on stale ones) - the token's step fails with it, the reader's flag is clear again for the next one
bool Ds41Model::dsv41_engram_ok(std::string& err) {
    auto* E = (V41Engram*) v41_eng_;
    if (E == nullptr || fast_ == nullptr || !fast_->v41_eng_async) return true;
    return engram_sync(*E, err);
}

bool Ds41Model::dsv41_engram_add(int il, float* R, std::string& err, const float* rows) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    if (rows == nullptr) {   // a decode token's rows
        rows = F->v41_eng + (size_t) Ly.eng * kEngCols * kEngDim;
        if (F->v41_eng_async)
            d41::engram_wait(F->v41_eng_flag + Ly.eng, F->v41_eng_seq, F->v41_eng_h + (size_t) Ly.eng * kEngCols * kEngDim,
                             (float*) rows, kEngCols * kEngDim, F->cs);
    }
    const void* rq = nullptr;   // (a quantized engram_kv - mrfakename's Q2_K - takes the rows as Q8_1)
    if (Ly.eng_kv.type != gf::kTypeBF16 && Ly.eng_kv.type != gf::kTypeF32) {
        rq = (const uint8_t*) F->v41_eng_q + (size_t) Ly.eng * kEngCols * kEngDim / 32 * 36;
        gf::quantize_q8_1(rows, (void*) rq, kEngCols * kEngDim, F->cs);
    }
    gf::MvJob j = {Ly.eng_kv.q, rq, rows, F->v41_eng_kv, nullptr, 1.0f, Ly.eng_kv.type, kEngCols * kEngDim, 5 * g.n_embd};
    if (!gf::mv(&j, 1, F->cs)) { err = "deepseek41: engram_kv"; return false; }
    d41::engram_add(R, F->v41_eng_kv, Ly.eng_qn, Ly.eng_kn, g.n_embd, g.norm_eps, F->cs);
    if (F->prof_on) F->mark("v41_engram");
    return true;
}

}  // namespace mantic::core
