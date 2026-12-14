// src/program/session_choice.hpp - which of the engine's sessions a request takes.
//
// A session is a conversation the engine keeps (src/program/main.cpp).  A request's prompt may go on with one of
// them - with all of it (a chat's next turn), or from one of its checkpoints (an edited or regenerated turn) - and
// taking a session for that OVERWRITES what the session holds past the point the prompt goes on from: should that
// conversation come back, those tokens are read again.  So a session counts by what it spares this prompt LESS
// what it would lose:
//
//   onward   the idle session with the best balance, when the balance is not negative.  A next turn loses nothing.
//            A prompt that shares only a checkpoint near the start of a long conversation - another client with the
//            same system prompt, an agent's side request - would lose nearly all of it: it gets another session.
//   empty    else a session that holds nothing.
//   stale    else (none is free, one goes) an older state of this very conversation: at least half of what it
//            holds is the prompt's own start.
//   copy     else a session whose conversation another idle session holds too, whole (two requests that went on
//            with one conversation at the same moment each end with it: the one in use could not be shared).
//   least    else the idle session that holds the least, the least recently used of equals - unless going on from
//            the checkpoint loses no more than that one holds (then: onward).
//
// Host-only; tests/session_choice_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mantic::program {

struct SessionView {
    bool idle = false;        // no request runs on it and its sequence is usable
    bool blank = false;       // it holds nothing at all
    size_t skip = 0;          // the prompt tokens its saved state spares (0: the prompt does not go on with it)
    size_t holds = 0;         // the tokens it would have to read again
    size_t conversation = 0;  // the tokens of the conversation its saved state belongs to
    size_t common = 0;        // how many of those are the prompt's own start
    bool copy = false;        // another idle session's conversation starts with all of this one's
    uint64_t last_used = 0;
    // a conversation set aside in host memory (main.cpp, the parked conversations): a prompt can go ON with it - it
    // is brought back - but it holds no session, so it is never the one that is replaced
    bool parked = false;
};

struct SessionChoice {
    enum Why { none, onward, empty, stale, copy, least };
    int index = -1;           // -1: no session is idle
    Why why = none;
};

inline SessionChoice choose_session(const SessionView* v, int n) {
    int onward = -1;
    int64_t gain = 0;
    for (int i = 0; i < n; ++i) {
        if (!v[i].idle || v[i].skip == 0) continue;
        const int64_t g = 2 * (int64_t) v[i].skip - (int64_t) v[i].holds;
        if (onward < 0 || g > gain || (g == gain && v[i].skip > v[onward].skip)) {
            onward = i;
            gain = g;
        }
    }
    if (onward >= 0 && gain >= 0) return {onward, SessionChoice::onward};
    for (int i = 0; i < n; ++i)
        if (v[i].idle && v[i].blank && !v[i].parked) return {i, SessionChoice::empty};
    int victim = -1;
    SessionChoice::Why why = SessionChoice::none;
    for (int i = 0; i < n; ++i) {
        if (!v[i].idle || v[i].parked || v[i].conversation == 0 || 2 * v[i].common < v[i].conversation) continue;
        if (victim < 0 || v[i].common > v[victim].common) victim = i;
        why = SessionChoice::stale;
    }
    const auto least = [&](bool copies) {   // the one that holds the least, the least recently used of equals
        for (int i = 0; i < n; ++i) {
            if (!v[i].idle || v[i].parked || (copies && !v[i].copy)) continue;
            if (victim < 0 || v[i].holds < v[victim].holds ||
                (v[i].holds == v[victim].holds && v[i].last_used < v[victim].last_used))
                victim = i;
        }
        return victim >= 0;
    };
    if (victim < 0 && least(true)) why = SessionChoice::copy;
    if (victim < 0 && least(false)) why = SessionChoice::least;
    // (a stale state or a copy loses nothing by going; the least loses what it holds)
    if (onward >= 0 && (victim < 0 || (why == SessionChoice::least && -gain <= (int64_t) v[victim].holds)))
        return {onward, SessionChoice::onward};
    if (victim < 0) return {};
    return {victim, why};
}

// WHICH CONVERSATION IS GIVEN UP when the cache arena has no room for the sequence that asks.  The arena asks once
// a conversation until there is room, so the rule decides how many go and which:
//
//   * the least recently used of the idle conversations whose going frees enough BY ITSELF - one conversation is
//     read again some day, not three;
//   * when no single one frees enough, the least recently used idle one (and the arena asks again).
//
// It used to be "the one that holds the least": re-reading a 329K prompt beside its old state gave up a 10K
// conversation, then an unrelated 180K one, and only then the 329K one whose going alone made the room.
struct Kept {
    bool idle = false;        // no request runs on it: it can be given up
    int64_t extent = 0;       // the arena positions it keeps (0: it holds nothing)
    uint64_t last_used = 0;
};

/// k: every sequence but the one that asks.  pool: the arena's positions.  want: the extent the asking one needs.
/// -> the index to give up, -1 when none is idle.
inline int choose_victim(const Kept* k, int n, int64_t pool, int64_t want) {
    int64_t others = 0;
    for (int i = 0; i < n; ++i) others += k[i].extent;
    int alone = -1, any = -1;
    for (int i = 0; i < n; ++i) {
        if (!k[i].idle || k[i].extent <= 0) continue;
        if (any < 0 || k[i].last_used < k[any].last_used) any = i;
        if (others - k[i].extent + want <= pool && (alone < 0 || k[i].last_used < k[alone].last_used)) alone = i;
    }
    return alone >= 0 ? alone : any;
}

// THE PARKED CONVERSATIONS' BUDGET.  Conversations set aside in host memory take `bytes` each; together they may
// take `budget`.  -> the one to give up while they take more: the least recently used; -1 when they fit.
inline int choose_parked_drop(const size_t* bytes, const uint64_t* last_used, int n, size_t budget) {
    size_t total = 0;
    for (int i = 0; i < n; ++i) total += bytes[i];
    if (total <= budget) return -1;
    int oldest = -1;
    for (int i = 0; i < n; ++i)
        if (oldest < 0 || last_used[i] < last_used[oldest]) oldest = i;
    return oldest;
}

}  // namespace mantic::program
