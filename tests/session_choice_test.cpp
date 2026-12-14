// Which session a request takes (src/program/session_choice.hpp): going on with a conversation only when that spares
// at least what it destroys, else a session that holds nothing, else an idle one goes.
#include "../src/program/session_choice.hpp"

#include <cassert>
#include <cstdio>

using mantic::program::choose_session;
using mantic::program::SessionChoice;
using mantic::program::SessionView;

namespace {

SessionView blank() {
    SessionView s;
    s.idle = s.blank = true;
    return s;
}
// an idle conversation of `tokens`, of which the prompt shares the first `common`, and whose saved state spares the
// prompt `skip`
SessionView held(size_t tokens, size_t common, size_t skip, uint64_t last_used = 0) {
    SessionView s;
    s.idle = true;
    s.holds = s.conversation = tokens;
    s.common = common;
    s.skip = skip;
    s.last_used = last_used;
    return s;
}
SessionView running(SessionView s) {
    s.idle = false;
    return s;
}
SessionView copy(SessionView s) {
    s.copy = true;
    return s;
}

void expect(const SessionView* v, int n, int index, SessionChoice::Why why, const char* what) {
    const SessionChoice c = choose_session(v, n);
    if (c.index != index || c.why != why) {
        std::fprintf(stderr, "session_choice_test: %s: session %d (reason %d), expected %d (reason %d)\n", what, c.index,
                     (int) c.why, index, (int) why);
        assert(false);
    }
}

}  // namespace

int main() {
    {   // a chat's next turn: the whole conversation is spared, nothing is lost
        const SessionView v[] = {blank(), held(60000, 60000, 60000), blank(), blank()};
        expect(v, 4, 1, SessionChoice::onward, "next turn");
    }
    {   // an edited last turn: the checkpoint spares most of it
        const SessionView v[] = {held(100000, 98000, 90000), blank()};
        expect(v, 2, 0, SessionChoice::onward, "edited turn");
    }
    {   // another conversation that shares a checkpoint at the very start of a long one (the same system prompt):
        // 63 tokens spared, 60,000 lost - it gets a session of its own
        const SessionView v[] = {held(60000, 849, 63), blank(), blank(), blank()};
        expect(v, 4, 1, SessionChoice::empty, "shared start, a session is free");
    }
    {   // the balance at zero still goes on (half spared, half lost); one token less does not
        const SessionView even[] = {blank(), held(1000, 500, 500)};
        expect(even, 2, 1, SessionChoice::onward, "balance zero");
        const SessionView less[] = {blank(), held(1001, 500, 500)};
        expect(less, 2, 0, SessionChoice::empty, "balance below zero");
    }
    {   // two sessions could go on: the better balance, and of equal balances the one that spares more
        const SessionView v[] = {held(50000, 40000, 40000), held(50000, 50000, 50000), blank()};
        expect(v, 3, 1, SessionChoice::onward, "better balance");
        const SessionView tie[] = {held(100, 100, 100), held(300, 200, 200)};
        expect(tie, 2, 1, SessionChoice::onward, "equal balance");
    }
    {   // nothing to go on with: the first session that holds nothing; a running one is never taken
        const SessionView v[] = {running(blank()), held(5000, 0, 0), blank(), blank()};
        expect(v, 4, 2, SessionChoice::empty, "first blank idle session");
    }
    {   // none is free: an older state of this conversation goes before a smaller stranger
        const SessionView v[] = {held(80000, 60000, 0), held(2000, 0, 0), held(30000, 0, 0), running(held(9, 0, 0))};
        expect(v, 4, 0, SessionChoice::stale, "older state of this conversation");
    }
    {   // a short prompt that shares a long conversation's system prompt is no older state of it: the least goes
        const SessionView v[] = {held(100000, 20000, 0), held(5000, 0, 0, 7), held(30000, 0, 0), held(5000, 0, 0, 3)};
        expect(v, 4, 3, SessionChoice::least, "the least, least recently used");
    }
    {   // none is free and a checkpoint is shared: going on from it when that loses no more than the least holds
        const SessionView cheap[] = {held(10000, 4000, 4000), held(5000, 0, 0)};        // loses 2,000 net; 5,000 held
        expect(cheap, 2, 0, SessionChoice::onward, "checkpoint cheaper than the least");
        const SessionView dear[] = {held(100000, 20000, 20000), held(5000, 0, 0)};      // loses 60,000 net
        expect(dear, 2, 1, SessionChoice::least, "the least cheaper than the checkpoint");
    }
    {   // none is free and two sessions hold one conversation (two requests went on with it at the same moment):
        // one of the copies goes - the least recently used - before a small conversation nobody else holds
        const SessionView v[] = {copy(held(60000, 0, 0, 9)), held(2000, 0, 0, 1), copy(held(60000, 0, 0, 4)),
                                 held(30000, 0, 0, 2)};
        expect(v, 4, 2, SessionChoice::copy, "a copy before the least");
        // ... and of copies of different lengths (an earlier state of the other one) the shorter
        const SessionView w[] = {held(60000, 0, 0, 9), held(2000, 0, 0, 1), copy(held(40000, 0, 0, 12)),
                                 copy(held(100, 0, 0, 20))};
        expect(w, 4, 3, SessionChoice::copy, "the shorter copy");
        // an older state of this very conversation still goes first
        const SessionView x[] = {copy(held(60000, 0, 0)), copy(held(60000, 0, 0)), held(5000, 4000, 0), held(9, 0, 0)};
        expect(x, 4, 2, SessionChoice::stale, "stale before a copy");
        // a copy loses nothing: it goes rather than a checkpoint's conversation being cut short
        const SessionView y[] = {held(10000, 4000, 4000), copy(held(50000, 0, 0)), copy(held(50000, 0, 0))};
        expect(y, 3, 1, SessionChoice::copy, "a copy before a cheap checkpoint");
    }
    {   // every session runs a request
        const SessionView v[] = {running(blank()), running(held(10, 10, 10))};
        expect(v, 2, -1, SessionChoice::none, "none idle");
    }
    {   // PARKED conversations (host memory): a prompt goes on with one as with a session's, and it is never the
        // one that is replaced - it holds no session
        SessionView parked_one = held(300000, 300000, 300000);
        parked_one.parked = true;
        const SessionView v[] = {held(5000, 0, 0), held(80000, 0, 0), parked_one};
        expect(v, 3, 2, SessionChoice::onward, "next turn of a parked conversation");
        SessionView other = held(300000, 0, 0);
        other.parked = true;
        const SessionView w[] = {held(5000, 0, 0, 2), held(80000, 0, 0, 1), other};
        expect(w, 3, 0, SessionChoice::least, "a parked conversation is not a session to replace");
        SessionView stale_parked = held(100000, 90000, 0);
        stale_parked.parked = true;
        const SessionView x[] = {blank(), stale_parked};
        expect(x, 2, 0, SessionChoice::empty, "a parked older state is left parked");
        const SessionView y[] = {running(held(10, 10, 10)), other};
        expect(y, 2, -1, SessionChoice::none, "only parked ones idle: no session");
        // their budget: the least recently used goes while they take more than it
        using mantic::program::choose_parked_drop;
        const size_t bytes[] = {900u << 20, 600u << 20, 700u << 20};
        const uint64_t used[] = {30, 10, 20};
        assert(choose_parked_drop(bytes, used, 3, (size_t) 3072 << 20) == -1);
        assert(choose_parked_drop(bytes, used, 3, (size_t) 2048 << 20) == 1);
        assert(choose_parked_drop(bytes, used, 0, 0) == -1);
        assert(choose_parked_drop(bytes, used, 1, 0) == 0);
    }
    // WHICH CONVERSATION IS GIVEN UP FOR ROOM (choose_victim): the others but the sequence that asks
    using mantic::program::choose_victim;
    using mantic::program::Kept;
    const int64_t pool = 524288;
    {   // the day it went wrong (16 Nov 2026): a 329K prompt read again beside its old state. The 10K conversation
        // and the other agent's 180K one do not free enough; the 329K one does by itself - it alone goes
        const Kept k[] = {{true, 11264, 30}, {true, 180224, 20}, {true, 330752, 10}};
        assert(choose_victim(k, 3, pool, 330752) == 2);
        // ... whichever was used last
        const Kept later[] = {{true, 11264, 10}, {true, 180224, 20}, {true, 330752, 30}};
        assert(choose_victim(later, 3, pool, 330752) == 2);
    }
    {   // room for a few thousand positions: several would do - the one not used for longest goes, however small
        const Kept k[] = {{true, 11264, 30}, {true, 180224, 10}, {true, 330752, 20}};
        assert(choose_victim(k, 3, pool, 20480) == 1);
        const Kept small_old[] = {{true, 21504, 5}, {true, 180224, 10}, {true, 320512, 20}};
        assert(choose_victim(small_old, 3, pool, 20480) == 0);
    }
    {   // no single one frees enough: the least recently used first (the arena asks again), a busy one never
        const Kept k[] = {{true, 180224, 20}, {true, 170000, 10}, {false, 170000, 1}};
        assert(choose_victim(k, 3, pool, 400000) == 1);
        const Kept busy[] = {{false, 300000, 1}, {false, 200000, 2}};
        assert(choose_victim(busy, 2, pool, 100000) == -1);
        const Kept empty[] = {{true, 0, 1}, {true, 0, 2}};   // (nothing to give up)
        assert(choose_victim(empty, 2, pool, 100000) == -1);
    }
    std::printf("session_choice_test: ok\n");
    return 0;
}
