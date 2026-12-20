#pragma once
#include "engram_profile.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace mantic::core::engram_detail {
// The source is the existing immutable token-major [token][table][24] chunk.
// Its owner must stop and join every reader before replacing it or this plan.
// No cache pointer escapes its stripe lock: each unique row owns raw bytes.
class CoordinatedRows {
public:
    static constexpr size_t budget = 256u * 1024u * 1024u;
    static constexpr size_t overhead = 65536;
    static constexpr int columns = 24, block = 256;
    // A row's raw bytes are the table's: 144 for IQ4_NL, 176 for Q5_K, 210 for Q6_K (engram_rows.cuh). The budget above is
    // the 144-byte one; budget_for() scales it so a chunk of the same tokens fits one window at any row size.
    static constexpr int narrow_row = 144;
    static constexpr size_t planned(int row_bytes) { return 17u + (size_t) row_bytes; }
    static constexpr size_t budget_for(int row_bytes) { return budget * planned(row_bytes) / planned(narrow_row); }
    int row_bytes() const { return row_bytes_; }
    struct Job { uint32_t id; int table; uint64_t row; uint8_t* destination; };
    struct Snapshot {
        uint64_t unique = 0, submitted = 0, completed = 0, workspace = 0;
        uint64_t hits = 0, misses = 0, read_bytes = 0;
    };
    HostCounters host;

    // Conservative planning peak: logical map + sorting scratch (8 bytes),
    // unique source/order/state/raw (9 bytes + the row's: 153 at 144), all containers and locks above.
    // At 32K tokens both tables fit even when every row is distinct (with the row size's own budget).
    static int window_tokens(int remaining, size_t cap = budget, int row_bytes = narrow_row) {
        if (remaining <= 0 || cap <= overhead || row_bytes <= 0) return 0;
        const size_t fit = (cap - overhead) / (2u * columns * planned(row_bytes));
        if ((size_t) remaining <= fit) return remaining;
        return (int) std::min<size_t>(fit / block * block, (size_t) std::numeric_limits<int>::max());
    }

    static std::unique_ptr<CoordinatedRows> create(const uint64_t* rows, int chunk_tokens,
                                                   int first, size_t cap = budget, int row_bytes = narrow_row) {
        if (!rows || first < 0 || first >= chunk_tokens || first % block != 0 || row_bytes <= 0) return nullptr;
        const int count = window_tokens(chunk_tokens - first, cap, row_bytes);
        if (count <= 0) return nullptr;
        try {
            auto p = std::unique_ptr<CoordinatedRows>(new CoordinatedRows(rows, first, count, row_bytes));
            const size_t n = (size_t) count * 2 * columns;
            if (n > (size_t) std::numeric_limits<int32_t>::max()) return nullptr;
            p->map_.assign(n, -1);
            std::vector<uint32_t> sorted(n);
            std::iota(sorted.begin(), sorted.end(), 0u);
            std::sort(sorted.begin(), sorted.end(), [&](uint32_t a, uint32_t b) {
                const int ka = p->table(a), kb = p->table(b);
                const uint64_t ra = p->row(a), rb = p->row(b);
                return ka != kb ? ka < kb : ra != rb ? ra < rb : a < b;
            });
            size_t uniques = 0;
            uint32_t previous = 0;
            for (uint32_t logical : sorted) {
                if (p->row(logical) == UINT64_MAX) continue;
                if (!uniques || p->table(logical) != p->table(previous) || p->row(logical) != p->row(previous)) {
                    ++uniques; previous = logical;
                }
            }
            p->source_.resize(uniques);
            size_t next = 0;
            for (uint32_t logical : sorted) {
                if (p->row(logical) == UINT64_MAX) continue;
                if (!next || p->table(logical) != p->table(previous) || p->row(logical) != p->row(previous)) {
                    p->source_[next++] = logical; previous = logical;
                }
                p->map_[logical] = (int32_t) next - 1;
            }
            p->order_.resize(uniques);
            std::iota(p->order_.begin(), p->order_.end(), 0u);
            // Initial demand is table 0. Within each table read first-use order;
            // foreground demand below can promote any current block/table.
            std::sort(p->order_.begin(), p->order_.end(), [&](uint32_t a, uint32_t b) {
                return p->source_[a] < p->source_[b];
            });
            p->state_.assign(uniques, 0);
            p->raw_.resize(uniques * (size_t) row_bytes);
            p->workspace_ = overhead + p->map_.capacity() * sizeof(int32_t) +
                sorted.capacity() * sizeof(uint32_t) + p->source_.capacity() * sizeof(uint32_t) +
                p->order_.capacity() * sizeof(uint32_t) + p->state_.capacity() + p->raw_.capacity();
            if (p->workspace_ > cap) return nullptr;
            return p;
        } catch (const std::bad_alloc&) { return nullptr; }
    }

    int first() const { return first_; }
    int tokens() const { return tokens_; }
    size_t unique_rows() const { return source_.size(); }
    bool covers(int first, int count) const { return first >= first_ && count >= 0 && first + count <= first_ + tokens_; }

    bool claim(Job& job) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return stopped_ || inflight_ < 16; });
        if (stopped_) return false;
        int32_t id = -1;
        while (demand_ < demand_end_) {
            const int32_t candidate = map_[demand_++];
            if (candidate >= 0 && state_[(size_t) candidate] == 0) { id = candidate; break; }
        }
        while (id < 0 && next_ < order_.size()) {
            const uint32_t candidate = order_[next_++];
            if (state_[candidate] == 0) id = (int32_t) candidate;
        }
        if (id < 0) return false;
        state_[(size_t) id] = 1;
        ++submitted_;
        ++inflight_;
        const uint32_t logical = source_[(size_t) id];
        job = {(uint32_t) id, table(logical), row(logical), raw_.data() + (size_t) id * (size_t) row_bytes_};
        return true;
    }

    void complete(uint32_t id, bool ok, const std::string& why) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id >= state_.size() || state_[id] != 1) {
            fail_locked("deepseek41: invalid coordinated Engram completion");
        } else if (!ok) {
            --inflight_;
            state_[id] = 3;
            fail_locked(why.empty() ? "deepseek41: coordinated Engram row read failed" : why);
        } else {
            --inflight_;
            state_[id] = 2;
            ++completed_;
        }
        ready_.notify_all();
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        ready_.notify_all();
    }

    void fail(const std::string& why) {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_locked(why);
        ready_.notify_all();
    }

    // Wait only for the demanded block; cancellation is consulted by its caller
    // thread, never by workers that could outlive the model's callback scope.
    template<class Cancel>
    bool wait_block(int k, int first, int count, Cancel cancelled, std::string& err) {
        if (k < 0 || k > 1 || !covers(first, count)) { err = "deepseek41: coordinated Engram block out of range"; return false; }
        const size_t begin = (size_t) k * tokens_ * columns + (size_t) (first - first_) * columns;
        const size_t end = begin + (size_t) count * columns;
        std::unique_lock<std::mutex> lock(mutex_);
        demand_ = begin; demand_end_ = end;
        for (;;) {
            if (stopped_) { err = error_.empty() ? "cancelled" : error_; return false; }
            bool done = true;
            for (size_t i = begin; i < end; ++i) if (map_[i] >= 0 && state_[(size_t) map_[i]] != 2) { done = false; break; }
            if (done) return true;
            lock.unlock();
            const bool cancel = cancelled();
            lock.lock();
            if (cancel) { stopped_ = true; ready_.notify_all(); err = "cancelled"; return false; }
            ready_.wait_for(lock, std::chrono::milliseconds(5));
        }
    }

    // Called after wait_block by the only foreground consumer. Completed raw
    // rows are immutable until all reader work is joined and the plan released.
    bool copy_logical(int k, int token, int column, uint8_t* destination) const {
        if (k < 0 || k > 1 || column < 0 || column >= columns || !covers(token, 1)) return false;
        const size_t logical = (size_t) k * tokens_ * columns + (size_t) (token - first_) * columns + column;
        const int32_t id = map_[logical];
        if (id < 0) { std::memset(destination, 0, (size_t) row_bytes_); return true; }
        std::memcpy(destination, raw_.data() + (size_t) id * (size_t) row_bytes_, (size_t) row_bytes_);
        return true;
    }

    // Diagnostic lookup with the same completed wait_block precondition.
    bool copy_row(int k, uint64_t value, uint8_t* destination) const {
        auto it = std::lower_bound(source_.begin(), source_.end(), std::pair<int, uint64_t>{k, value},
            [&](uint32_t logical, const auto& key) {
                return table(logical) != key.first ? table(logical) < key.first : row(logical) < key.second;
            });
        if (it == source_.end() || table(*it) != k || row(*it) != value) return false;
        const size_t id = (size_t) (it - source_.begin());
        std::memcpy(destination, raw_.data() + id * (size_t) row_bytes_, (size_t) row_bytes_);
        return true;
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return {source_.size(), submitted_, completed_, workspace_, host.cache_hits.load(std::memory_order_relaxed),
                host.cache_misses.load(std::memory_order_relaxed), host.read_bytes.load(std::memory_order_relaxed)};
    }
private:
    const uint64_t* rows_;
    int first_, tokens_, row_bytes_;
    std::vector<int32_t> map_;
    std::vector<uint32_t> source_, order_;
    std::vector<uint8_t> state_, raw_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    size_t next_ = 0, demand_ = 0, demand_end_ = 0, workspace_ = 0;
    uint64_t submitted_ = 0, completed_ = 0;
    unsigned inflight_ = 0;
    bool stopped_ = false;
    std::string error_;
    CoordinatedRows(const uint64_t* rows, int first, int tokens, int row_bytes)
        : rows_(rows), first_(first), tokens_(tokens), row_bytes_(row_bytes) {}
    int table(uint32_t logical) const { return (int) (logical / ((size_t) tokens_ * columns)); }
    uint64_t row(uint32_t logical) const {
        const size_t r = logical % ((size_t) tokens_ * columns);
        return rows_[((size_t) first_ + r / columns) * 2 * columns + (size_t) table(logical) * columns + r % columns];
    }
    void fail_locked(const std::string& why) { if (error_.empty()) error_ = why; stopped_ = true; }
};
} // namespace mantic::core::engram_detail
