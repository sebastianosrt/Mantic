// The resident sequences' extents (src/core/seq_arena.hpp): every sequence keeps its home, the extents together
// stay inside the pool, nothing a sequence holds is ever outside its extent, and `ensure` refuses exactly when the
// positions in use leave no room.
#include "../src/core/seq_arena.hpp"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using mantic::core::SeqArena;

namespace {

int64_t up(int64_t p) { return (std::max<int64_t>(p, 1) + SeqArena::kAlign - 1) / SeqArena::kAlign * SeqArena::kAlign; }

struct Model {
    SeqArena arena;
    std::vector<int64_t> used;   // the positions a sequence has written
    Model(int64_t pool, int n, int64_t home = 0, bool dynamic_kv = false)
        : arena(pool, n, home, dynamic_kv), used((size_t) n, 0) {}

    void write(int seq, int64_t upto) {   // the sequence now holds positions [0, upto)
        assert(upto <= arena.usable(seq));
        used[(size_t) seq] = std::max(used[(size_t) seq], upto);
    }
    void check() const {
        const int n = arena.size();
        int64_t sum = 0;
        for (int i = 0; i < n; ++i) {
            const auto& e = arena.extent(i);
            assert(e.base == (int64_t) i * arena.home());              // a home is for good
            assert(e.cap % SeqArena::kAlign == 0 && e.cap >= 0 && e.cap <= arena.home());
            assert(used[(size_t) i] == 0 || used[(size_t) i] <= arena.usable(i));   // what it wrote is inside
            sum += e.cap;
        }
        assert(sum == arena.held() && sum <= arena.pool());
    }
    // whether the positions in use leave room for [0, need) of sequence i
    bool room(int i, int64_t need) const {
        const int64_t want = up(need + SeqArena::kGuard);
        if (want > arena.pool() || want > arena.home()) return false;
        int64_t sum = want;
        for (int j = 0; j < arena.size(); ++j)
            if (j != i && used[(size_t) j] > 0 && arena.extent(j).cap > 0) sum += up(used[(size_t) j] + SeqArena::kGuard);
        return sum <= arena.pool();
    }
    bool ensure(int i, int64_t need, bool decode = false) {
        std::vector<SeqArena::Extent> before;
        for (int k = 0; k < arena.size(); ++k) before.push_back(arena.extent(k));
        const bool expect = room(i, need);
        if (!arena.ensure(i, need, used.data(), decode)) {
            assert(!expect);
            for (int k = 0; k < arena.size(); ++k)
                assert(before[(size_t) k].base == arena.extent(k).base && before[(size_t) k].cap == arena.extent(k).cap);
            return false;
        }
        assert(expect);
        assert(arena.usable(i) >= need);
        assert(arena.extent(i).cap >= before[(size_t) i].cap);          // the one that asked never shrinks
        check();
        return true;
    }
    void drop(int i) {
        arena.release(i);
        used[(size_t) i] = 0;
    }
};

}  // namespace

int main() {
    const int64_t A = SeqArena::kAlign;
    {   // one conversation's reach shared by four (no context_pool): one sequence alone takes all of it
        Model m(64 * A, 4);
        assert(m.arena.home() == 64 * A);
        assert(m.ensure(0, 100));
        m.write(0, 100);
        assert(m.arena.extent(0).base == 0 && m.arena.extent(3).base == 3 * 64 * A);
        assert(m.ensure(0, 64 * A - SeqArena::kGuard));
        m.write(0, 64 * A - SeqArena::kGuard);
        assert(!m.ensure(0, 64 * A));          // (the guard does not fit)
        assert(!m.ensure(1, 1));               // full: the caller has to drop one
        m.drop(0);
        assert(m.ensure(1, 1));
        assert(m.arena.extent(1).base == 64 * A);
    }
    {   // a pool of four homes: every sequence reaches its home's end, none of them in another's way
        Model m(4 * 64 * A, 4, 64 * A);
        for (int i = 0; i < 4; ++i) {
            assert(m.ensure(i, 64 * A - SeqArena::kGuard));
            m.write(i, 64 * A - SeqArena::kGuard);
        }
        assert(m.arena.held() == m.arena.pool());
        assert(!m.ensure(0, 64 * A));          // (past its home)
    }
    {   // room to grow is given where there is any, and taken back when another sequence needs it
        Model m(32 * A, 4, 32 * A);
        assert(m.ensure(0, 2 * A));
        m.write(0, 2 * A);
        assert(m.arena.extent(0).cap == up(2 * A + SeqArena::kGuard + SeqArena::kGrow));   // 2 + 16 + 1 = 19 A
        assert(m.ensure(1, 12 * A));           // 13 A wanted, 13 A left: given with no room to grow
        assert(m.arena.extent(0).cap == 19 * A && m.arena.extent(1).cap == 13 * A);
        m.write(1, 12 * A);
        assert(m.ensure(2, 10 * A));           // sequence 0 is cut back to what it holds: 3 A
        assert(m.arena.extent(0).cap == 3 * A && m.arena.extent(2).cap == 16 * A);
        m.write(2, 10 * A);
        assert(!m.ensure(3, 6 * A));           // 3 + 13 + 11 in use: 5 left
        assert(m.ensure(3, 4 * A));
        m.write(3, 4 * A);
        assert(m.arena.held() == 32 * A);
    }
    {   // trim: an extent cut back to what its sequence holds and room to grow; nothing held, nothing kept
        Model m(64 * A, 2, 64 * A);
        assert(m.ensure(0, 40 * A));
        m.write(0, 40 * A);
        m.used[0] = 3 * A;                     // (the conversation went back to an earlier state)
        assert(m.arena.trim(0, m.used[0]));
        assert(m.arena.extent(0).cap == up(3 * A + SeqArena::kGuard + SeqArena::kGrow));
        assert(!m.arena.trim(0, m.used[0]));
        m.used[0] = 0;
        assert(m.arena.trim(0, 0) && m.arena.extent(0).cap == 0);
        m.check();
    }
    {   // The reserved pool and the elastic pool use the same dynamic extents.
        for (const int64_t pool : {1024 * A, 4 * 1024 * A}) {
            Model m(pool, 4, 1024 * A, true);
            assert(m.ensure(0, 262145));
            m.write(0, 262144);
            assert(m.arena.held() == 257 * A);
            assert(m.ensure(0, 262400, true));
            assert(m.arena.held() == 257 * A);     // a 256-token answer needed no extra mapping
            const auto first = m.arena.usable(0);
            assert(m.ensure(0, first + 1, true));
            assert(m.arena.held() == 257 * A + SeqArena::kDecodeStep);
            assert(m.arena.trim(0, m.used[0]));
            assert(m.arena.held() == 257 * A);
            assert(m.ensure(0, 1048576 - SeqArena::kGuard, true));
            assert(!m.ensure(0, 1048576 - SeqArena::kGuard + 1, true));
            m.used[0] = 1021;
            assert(m.arena.trim(0, 1021) && m.arena.held() == 2 * A);
            m.used[0] = 1020;
            assert(m.arena.trim(0, 1020) && m.arena.held() == A);
            m.drop(0);
            assert(m.arena.held() == 0);
        }
    }
    {   // A pending speculative group crosses an alignment boundary. A second group can
        // reclaim lookahead but must keep the first group's pending positions mapped.
        SeqArena a(6 * A, 2, 6 * A, true);
        int64_t used[2] = {0, 0};
        assert(a.ensure(0, 1020, used));
        used[0] = 1020;
        assert(a.ensure(0, 1029, used, true));
        used[0] = 1029;
        assert(!a.ensure(1, 4 * A, used, true));
        assert(a.ensure(1, 4 * A - SeqArena::kGuard, used, true));
        assert(a.usable(0) >= 1029 && a.held() == a.pool());
    }
    {   // random use: sequences grow, are dropped and come back; refused exactly when the positions in use say so
        std::mt19937_64 rng(1017);
        for (bool dynamic : {false, true}) for (const int64_t home : {(int64_t) 0, 96 * A}) {
            Model m(256 * A, 4, home, dynamic);
            int full = 0, grown = 0;
            for (int step = 0; step < 20000; ++step) {
                const int i = (int) (rng() % 4);
                const int kind = (int) (rng() % 16);
                if (kind == 0) {
                    m.drop(i);
                    continue;
                }
                if (kind == 1) {
                    m.arena.trim(i, m.used[(size_t) i]);
                    m.check();
                    continue;
                }
                const int64_t add = kind < 12 ? (int64_t) (rng() % 600) : (int64_t) (rng() % (40 * A));
                const int64_t need = m.used[(size_t) i] + add + 1;
                if (m.ensure(i, need, kind < 12)) {
                    m.write(i, need);
                    ++grown;
                } else {
                    ++full;
                    // the caller's part: the sequence holding the least goes, then the request fits or is refused
                    int victim = -1;
                    for (int j = 0; j < 4; ++j)
                        if (j != i && m.used[(size_t) j] > 0 && (victim < 0 || m.used[(size_t) j] < m.used[(size_t) victim])) victim = j;
                    if (victim >= 0) m.drop(victim);
                }
                m.check();
            }
            assert(full > 10 && grown > 1000);
            std::printf("seq_arena_test: home %lld: %d grown, %d refused\n", (long long) m.arena.home(), grown, full);
        }
    }
    std::printf("seq_arena_test: ok\n");
    return 0;
}
