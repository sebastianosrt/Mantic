#include "../src/core/engram_coordinator.hpp"
#include "../src/prefill/join_cut.hpp"
#include <array>
#include <atomic>
#include <cstdio>
#include <future>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>

using Plan = mantic::core::engram_detail::CoordinatedRows;
using Key = std::pair<int, uint64_t>;
static void demand(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static std::array<uint8_t, 144> bytes(int table, uint64_t row) {
    std::array<uint8_t, 144> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = (uint8_t) ((row >> ((i % 8) * 8)) ^ (i * 13) ^ (table * 103));
    return out;
}
static std::vector<uint64_t> rows(int tokens, bool repeats = true) {
    std::vector<uint64_t> out((size_t) tokens * 48);
    for (int t = 0; t < tokens; ++t) for (int k = 0; k < 2; ++k) for (int c = 0; c < 24; ++c) {
        const uint64_t r = repeats ? ((uint64_t) (t % 43) * 24 + c) : (uint64_t) t * 24 + c;
        out[(size_t) t * 48 + k * 24 + c] = t % 101 == 0 ? UINT64_MAX : (1ull << 40) + r;
    }
    return out;
}

static void exact_concurrent() {
    constexpr int tokens = 769;
    const auto source = rows(tokens);
    auto plan = Plan::create(source.data(), tokens, 0);
    demand(plan && plan->tokens() == tokens, "full plan missing");
    std::mutex mutex;
    std::map<Key, int> counts;
    std::atomic<int> active{0}, peak{0};
    std::vector<std::thread> workers;
    // More callers than the production default verifies the explicit 16-read cap.
    for (int w = 0; w < 32; ++w) workers.emplace_back([&] {
        Plan::Job job;
        while (plan->claim(job)) {
            const int n = ++active;
            int p = peak.load(); while (p < n && !peak.compare_exchange_weak(p, n)) {}
            { std::lock_guard<std::mutex> lock(mutex); ++counts[{job.table, job.row}]; }
            const auto expected = bytes(job.table, job.row);
            std::copy(expected.begin(), expected.end(), job.destination);
            std::this_thread::yield();
            --active;
            plan->complete(job.id, true, {});
        }
    });
    std::string err;
    // Demand table 1 first, then table 0, unlike background first-use order.
    for (int k : {1, 0}) for (int first = 0; first < tokens; first += 256) {
        const int n = std::min(256, tokens - first);
        demand(plan->wait_block(k, first, n, [] { return false; }, err), "block did not complete");
        for (int t = first; t < first + n; ++t) for (int c = 0; c < 24; ++c) {
            const uint64_t row = source[(size_t) t * 48 + k * 24 + c];
            if (row == UINT64_MAX) continue;
            std::array<uint8_t, 144> raw{};
            demand(plan->copy_row(k, row, raw.data()), "ready row missing");
            demand(raw == bytes(k, row), "raw bytes or table identity changed");
            raw.fill(0);
            demand(plan->copy_logical(k, t, c, raw.data()) && raw == bytes(k, row), "logical map changed raw bytes");
        }
    }
    for (auto& t : workers) t.join();
    const auto s = plan->snapshot();
    demand(s.submitted == s.unique && s.completed == s.unique && counts.size() == s.unique, "unique-read accounting failed");
    for (const auto& entry : counts) demand(entry.second == 1, "row read more than once");
    demand(peak > 1 && peak <= 16 && active == 0, "read concurrency bound failed");
    demand(s.workspace <= Plan::budget, "workspace exceeds cap");
}

static void priority_and_failure() {
    const auto source = rows(512, false);
    auto plan = Plan::create(source.data(), 512, 0);
    std::atomic<bool> consulted{false}, cancel{false};
    auto waiting = std::async(std::launch::async, [&] {
        std::string err;
        const bool ok = plan->wait_block(1, 256, 256, [&] { consulted = true; return cancel.load(); }, err);
        return std::pair<bool, std::string>{ok, err};
    });
    while (!consulted.load()) std::this_thread::yield();
    Plan::Job job;
    demand(plan->claim(job) && job.table == 1 && job.row >= (1ull << 40) + 256 * 24, "demand was not promoted");
    plan->complete(job.id, false, "injected short row read");
    const auto result = waiting.get();
    demand(!result.first && result.second == "injected short row read", "read failure did not wake consumer");
    demand(!plan->claim(job), "read issued after failure");
    plan.reset();
    // Failure state belongs to this generation only.
    auto next = Plan::create(source.data(), 512, 0);
    demand(next && next->claim(job), "failed request poisoned new plan");
    next->complete(job.id, true, {});
    next->stop();
}

static void cancellation_and_drain() {
    const auto source = rows(256, false);
    auto plan = Plan::create(source.data(), 256, 0);
    std::promise<void> entered, release;
    auto released = release.get_future();
    std::atomic<bool> worker_finished{false};
    std::thread worker([&] {
        Plan::Job job;
        if (!plan->claim(job)) std::terminate();
        entered.set_value();
        released.wait(); // mock blocking pread that cancellation cannot free
        const auto expected = bytes(job.table, job.row);
        std::copy(expected.begin(), expected.end(), job.destination);
        plan->complete(job.id, true, {});
        if (plan->claim(job)) std::terminate();
        worker_finished = true;
    });
    entered.get_future().wait();
    std::string err;
    demand(!plan->wait_block(0, 0, 256, [] { return true; }, err) && err == "cancelled", "cancellation not observed");
    demand(!worker_finished, "test did not retain in-flight read");
    release.set_value();
    worker.join(); // production owner has the same stop -> join -> free order
    demand(worker_finished && plan->snapshot().submitted == 1, "cancelled work kept issuing");
    plan.reset();
}

static void budget_windows_and_zeros() {
    demand(Plan::window_tokens(32768) == 32768, "worst-case 32K does not fit");
    const int fit = Plan::window_tokens(262144);
    demand(fit > 0 && fit % 256 == 0, "window not on block boundary");
    demand(Plan::overhead + (size_t) fit * 48 * 161 <= Plan::budget, "planning peak exceeds budget");
    demand(Plan::overhead + (size_t) (fit + 256) * 48 * 161 > Plan::budget, "window not largest conservative fit");
    demand(Plan::window_tokens(256, Plan::overhead) == 0, "undersized budget accepted");
    const auto source = rows(769, false);
    const size_t cap = Plan::overhead + 256u * 48u * 161u;
    for (int first : {0, 256, 512, 768}) {
        auto plan = Plan::create(source.data(), 769, first, cap);
        demand(plan && plan->tokens() == std::min(256, 769 - first), "bounded window selection failed");
        demand(plan->snapshot().workspace <= cap, "actual allocation budget exceeded");
        Plan::Job job;
        while (plan->claim(job)) {
            const auto expected = bytes(job.table, job.row);
            std::copy(expected.begin(), expected.end(), job.destination);
            plan->complete(job.id, true, {});
        }
        std::string err;
        demand(plan->wait_block(0, first, plan->tokens(), [] { return false; }, err), "window reconstruction failed");
    }
    demand(!Plan::create(source.data(), 769, 1), "unaligned window accepted");
    std::vector<uint64_t> zero(48 * 256, UINT64_MAX);
    auto plan = Plan::create(zero.data(), 256, 0);
    demand(plan && plan->unique_rows() == 0, "sentinels scheduled I/O");
    Plan::Job job;
    demand(!plan->claim(job), "all-zero plan issued read");
    std::string err;
    demand(plan->wait_block(1, 0, 256, [] { return false; }, err), "all-zero block did not complete");
}

static void segmented_window_ranges() {
    constexpr int tokens = 769;
    const auto source = rows(tokens);
    const size_t small_cap = Plan::overhead + 256u * 48u * 161u;
    // Odd cuts force a 256-token GPU block across an aligned host-window end.
    // Exact/multiple-256 cuts also cover the unchanged block boundaries.
    for (size_t cap : {small_cap, Plan::budget}) for (int cut : {0, 1, 255, 256, 257, 512}) {
        std::unique_ptr<Plan> plan;
        int opens = 0, split_blocks = 0;
        const auto open = [&](int first) {
            if (plan) plan->stop();
            plan.reset(); // no worker retains a mock read in this serial range test
            plan = Plan::create(source.data(), tokens, first / 256 * 256, cap);
            demand(bool(plan), "segmented host window did not open");
            ++opens;
            std::set<Key> issued;
            Plan::Job job;
            while (plan->claim(job)) {
                demand(issued.emplace(job.table, job.row).second, "segmented window duplicated a row owner");
                const auto raw = bytes(job.table, job.row);
                std::copy(raw.begin(), raw.end(), job.destination);
                plan->complete(job.id, true, {});
            }
            const auto s = plan->snapshot();
            demand(s.unique == issued.size() && s.submitted == s.unique && s.completed == s.unique,
                   "segmented window read accounting differs");
            demand(s.workspace <= cap, "segmented host window exceeds budget");
        };
        for (int k : {0, 1}) {
            std::array<int, tokens> visited{};
            for (int b0 = 0; b0 < tokens;) {
                const int bn = mantic::prefill::join_cut_mixer_rows(tokens, b0, 256, cut);
                demand(bn > 0 && bn <= 256 && !(b0 < cut && b0 + bn > cut), "projection block crosses cut");
                const int nr = bn * 24;
                // Independent first-occurrence map; the compact-map unit test
                // separately exercises the production map builder.
                std::map<uint64_t, int> ids;
                std::vector<uint64_t> unique;
                std::vector<int> map((size_t) nr, -1);
                for (int r = 0; r < nr; ++r) {
                    const uint64_t row = source[(size_t) (b0 + r / 24) * 48 + k * 24 + r % 24];
                    if (row == UINT64_MAX) continue;
                    const auto [it, added] = ids.emplace(row, (int) unique.size());
                    if (added) unique.push_back(row);
                    map[(size_t) r] = it->second;
                }
                std::vector<std::array<uint8_t, 144>> compact(unique.size());
                size_t copied = 0;
                int ranges = 0;
                for (int first = b0; first < b0 + bn;) {
                    if (!plan || !plan->covers(first, 1)) open(first);
                    const int count = std::min(b0 + bn - first, plan->first() + plan->tokens() - first);
                    demand(count > 0, "empty segmented range");
                    std::string err;
                    demand(plan->wait_block(k, first, count, [] { return false; }, err), "segmented range unavailable");
                    for (int t = first; t < first + count; ++t) {
                        ++visited[(size_t) t];
                        for (int c = 0; c < 24; ++c) {
                            const int r = (t - b0) * 24 + c;
                            if (map[(size_t) r] != (int) copied) continue;
                            demand(copied < compact.size() && plan->copy_logical(k, t, c, compact[copied].data()),
                                   "segmented compact row unavailable");
                            ++copied;
                        }
                    }
                    ++ranges;
                    first += count;
                }
                split_blocks += ranges > 1;
                demand(copied == unique.size(), "segmented block lost compact rows");
                for (size_t r = 0; r < unique.size(); ++r)
                    demand(compact[r] == bytes(k, unique[r]), "segmented block changed raw bytes/table identity");
                for (int r = 0; r < nr; ++r) {
                    const uint64_t row = source[(size_t) (b0 + r / 24) * 48 + k * 24 + r % 24];
                    if (row == UINT64_MAX) demand(map[(size_t) r] == -1, "segmented sentinel mapped to payload");
                    else demand(compact[(size_t) map[(size_t) r]] == bytes(k, row), "expanded segmented row differs");
                }
                b0 += bn;
            }
            for (int n : visited) demand(n == 1, "segmented ranges omitted or duplicated a logical row");
        }
        if (cap == Plan::budget) demand(opens == 1, "segment boundary restarted a complete coordinator");
        else if (cut % 256 != 0) demand(split_blocks > 0, "odd cut did not exercise crossing a host window");
    }
}

// The plan carries the table's own rows: 144 bytes (IQ4_NL, the default above) or 210 (Q6_K). A wider row gets the
// budget that keeps the same tokens in one window, and every byte of it travels.
static void wide_rows() {
    constexpr int wide = 210, tokens = 769;
    static_assert(Plan::budget_for(Plan::narrow_row) == Plan::budget);
    demand(Plan::window_tokens(32768, Plan::budget_for(wide), wide) == 32768, "worst-case 32K of wide rows does not fit");
    demand(Plan::window_tokens(32768, Plan::budget, wide) < 32768, "a wide row was planned at the narrow row's size");
    const int fit = Plan::window_tokens(262144, Plan::budget_for(wide), wide);
    demand(fit % 256 == 0 && Plan::overhead + (size_t) fit * 48 * Plan::planned(wide) <= Plan::budget_for(wide) &&
           Plan::overhead + (size_t) (fit + 256) * 48 * Plan::planned(wide) > Plan::budget_for(wide),
           "wide window is not the largest conservative fit");
    demand(!Plan::create(rows(256).data(), 256, 0, Plan::budget, 0), "a row of no bytes accepted");
    const auto wide_bytes = [](int table, uint64_t row) {
        std::array<uint8_t, wide> out{};
        for (size_t i = 0; i < out.size(); ++i) out[i] = (uint8_t) ((row >> ((i % 8) * 8)) ^ (i * 29) ^ (table * 103));
        return out;
    };
    const auto source = rows(tokens);
    auto plan = Plan::create(source.data(), tokens, 0, Plan::budget_for(wide), wide);
    demand(plan && plan->tokens() == tokens && plan->row_bytes() == wide, "wide plan missing");
    demand(Plan::create(source.data(), tokens, 0)->row_bytes() == Plan::narrow_row, "default row size changed");
    std::vector<std::thread> workers;
    for (int w = 0; w < 8; ++w) workers.emplace_back([&] {
        Plan::Job job;
        while (plan->claim(job)) {
            const auto expected = wide_bytes(job.table, job.row);
            std::copy(expected.begin(), expected.end(), job.destination);
            plan->complete(job.id, true, {});
        }
    });
    std::string err;
    for (int k : {0, 1}) for (int first = 0; first < tokens; first += 256) {
        const int n = std::min(256, tokens - first);
        demand(plan->wait_block(k, first, n, [] { return false; }, err), "wide block did not complete");
        for (int t = first; t < first + n; ++t) for (int c = 0; c < 24; ++c) {
            const uint64_t row = source[(size_t) t * 48 + k * 24 + c];
            std::array<uint8_t, wide + 8> raw;
            raw.fill(0xa5);
            demand(plan->copy_logical(k, t, c, raw.data()), "wide logical row missing");
            for (size_t i = wide; i < raw.size(); ++i) demand(raw[i] == 0xa5, "a wide row wrote past its bytes");
            if (row == UINT64_MAX) {
                for (size_t i = 0; i < wide; ++i) demand(raw[i] == 0, "an image row is not zero over the whole row");
            } else {
                const auto expected = wide_bytes(k, row);
                demand(std::equal(expected.begin(), expected.end(), raw.begin()), "wide raw bytes or table identity changed");
            }
        }
    }
    for (auto& t : workers) t.join();
    const auto s = plan->snapshot();
    demand(s.completed == s.unique && s.workspace <= Plan::budget_for(wide), "wide plan accounting or budget failed");
}

int main() {
    try {
        exact_concurrent(); priority_and_failure(); cancellation_and_drain(); budget_windows_and_zeros(); segmented_window_ranges();
        wide_rows();
        std::puts("Engram coordinator: exact bytes, table identity, once-only reads, 16-read cap, demand priority, cancellation/drain, failure recovery, bounded windows, segmented ranges, sentinels and 210-byte rows passed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
