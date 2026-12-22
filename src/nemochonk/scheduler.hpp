#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
#include <vector>
#include "program/session_choice.hpp"

namespace mantic::nemo {
constexpr int max_sessions = 4;

// Projection and expert reductions depend on the other rows in a prefill.
// Only reuse a block for extension when its end is implied by its own IDs.
// Tekken [/INST] and [/TOOL_RESULTS] are natural assistant turn boundaries.
struct PromptBlock {
    int rows;
    bool sealed;
};
inline PromptBlock prompt_block(std::span<const int> ids, int limit) {
    int rows=std::min<int>(ids.size(),limit);
    // Keep short turns together. Splitting a short prompt just before
    // its two thinking markers changes the shard reference GEMM shapes.
    for (int i=31;i<rows;++i)
        if (ids[i]==4 || ids[i]==8) return {i+1,true};
    return {rows,rows==limit};
}

inline int reusable_prefix(std::span<const int> checkpoint, int sealed,
                           std::span<const int> next) {
    if (std::ranges::equal(checkpoint,next)) return checkpoint.size();
    // At an exact match of just the anchor, no logits for it were saved.
    return sealed>0 && next.size()>size_t(sealed) &&
           std::ranges::equal(checkpoint.first(sealed),next.first(sealed)) ? sealed : 0;
}
using SlotViews = std::array<program::SessionView, max_sessions>;
using SlotPlan = std::array<int, max_sessions>;
using SlotCopies = std::array<unsigned, max_sessions>;

// At most 24 ways to reserve the idle slots for one admission batch.
// Prefer displacing fewer useful tokens on ties. The reservation
// order never changes actual FIFO submission or waits for another client.
inline SlotPlan reserve_slots(std::span<const SlotViews> requests, SlotCopies copies={}) {
    if (requests.size()>max_sessions) return {-1,-1,-1,-1};
    SlotPlan order{0,1,2,3}, best{};
    int most=-1, least=0;
    do {
        SlotPlan plan{};
        unsigned used=0;
        int reused=0, lost=0;
        for (size_t i=0;i<requests.size();++i) {
            int request=order[i];
            auto views=requests[request];
            for (int j=0;j<max_sessions;++j) {
                if (used & (1u<<j)) views[j].idle=false;
                // A copy reserved for another job can be overwritten too.
                views[j].copy=(copies[j] & ~used)!=0;
            }
            int slot=program::choose_session(views.data(),max_sessions).index;
            if (slot<0) return {-1,-1,-1,-1};
            used|=1<<slot;
            plan[request]=slot;
            reused+=views[slot].skip;
            if (!views[slot].copy) lost+=views[slot].holds-views[slot].skip;
        }
        if (reused>most || (reused==most && lost<least)) {
            best=plan;
            most=reused;
            least=lost;
        }
    } while (std::next_permutation(order.begin(),order.begin()+requests.size()));
    return best;
}

// Keep one extra page for short repeated answers, except under pressure.
// A cancelled prefill without a checkpoint has no recoverable KV.
inline int idle_pages(int mapped, int checkpoint, bool pressure) {
    int pages=(checkpoint+4095)/4096;
    if (!pages || pressure || mapped>pages+1) return pages;
    return mapped;
}

inline bool keep_draft_chunk(unsigned remaining, unsigned ring) {
    return remaining < ring;
}

// A bounded request-local index. A candidate is read only after an exact
// four-token match. Neither hash collisions nor a slot's previous owner can
// supply tokens. Keep proposed control tokens out of copied text.
struct Suffix {
    static constexpr int length=4, buckets=8192;
    std::array<int,buckets> ends{};
    std::vector<int> history;
    int bucket(int end) const {
        unsigned key=0;
        for (int j=end-length;j<end;++j) key=key*16777619u ^ unsigned(history[j]);
        return key%buckets;
    }
    void append(int token) {
        int n=history.size();
        if (n>=length) ends[bucket(n)]=n;
        history.push_back(token);
    }
    void reset(std::span<const int> ids) {
        history.clear();
        ends.fill(0);
        for (int token:ids.last(std::min<size_t>(ids.size(),buckets))) append(token);
    }
    std::span<const int> match(int limit) const {
        int n=history.size();
        if (n<=length) return {};
        int j=ends[bucket(n)];
        if (!j || !std::equal(history.end()-length,history.end(),history.begin()+j-length)) return {};
        int count=0;
        while (count<limit && j+count<n && history[j+count]>=1000) ++count;
        return std::span(history).subspan(j,count);
    }
};

struct Choice {
    int depth;
    bool tree;
    double ms;
};

// One pending target draw and at least one proposal per decoder. Never
// compare an unverified leaf's bonus token against a nonexistent child.
struct Controller {
    Choice choices[4]={{1,false,22},{2,false,24},{5,true,31},{7,true,35}};
    double accepted=2.5, trials=4;
    int suffix_cooldown=0, plain_rounds=0, empty_rounds=0;
    double plain_ms=15, draft_cost=0;
    void solo_cost(bool drafted,int committed,double ms) {
        if (!drafted) {
            plain_ms+=.25*(ms-plain_ms);
            return;
        }
        draft_cost+=.25*(ms/committed-draft_cost);
        // A round with just the root can be a rejection or an abstention.
        // Count both for latency without inventing offers in the hit rate.
        empty_rounds=committed==1 ? empty_rounds+1 : 0;
    }
    // Probe a short plain stretch only after sustained expensive misses.
    // With only misses the decayed trial count approaches 1/(1-.85),
    // below seven. Track a full run of empty rounds independently.
    bool plain() {
        if (plain_rounds) { --plain_rounds; return true; }
        if ((empty_rounds>=8 || (trials>7 && accepted/trials<.23)) && draft_cost>plain_ms) {
            plain_rounds=3;
            empty_rounds=0;
            trials=4;
            accepted=2.5;
            return true;
        }
        return false;
    }

    double expected(int depth) const {
        double n=1, p=1;
        for (int j=0;j<depth;++j) {
            p*=accepted/trials;
            n+=p;
        }
        return n;
    }
    Choice& choose() {
        Choice* best=choices;
        for (auto& c:choices)
            if (c.ms/expected(c.depth)<best->ms/expected(best->depth)) best=&c;
        return *best;
    }
    void observe(int hits, bool missed) {
        accepted=0.85*accepted+hits;
        trials=0.85*trials+hits+int(missed);
    }
};

// Input order rotates to share spare rows on ties. The first eight rows
// share one dense weight read. Adding a ninth starts a second GEMV.
inline std::array<int,4> depths(Controller* const* models, const int* limits, int n, int budget) {
    std::array<int,4> result{1,1,1,1};
    for (int available=budget-2*n; available>0; --available) {
        int best=-1;
        double gain=0.10;
        for (int i=0;i<n;++i) {
            if (result[i]>=limits[i]) continue;
            auto& m=*models[i];
            double d=m.expected(result[i]+1)-m.expected(result[i]);
            if (d>gain) { gain=d; best=i; }
        }
        if (best<0) break;
        ++result[best];
    }
    return result;
}

struct Cadence {
    // Keep distinct estimates for power-of-two row ranges. Otherwise a
    // series of cached 64-token turns makes a subsequent 512-token
    // prefill look cheap enough to schedule two routed blocks in a gap.
    double block_ms[11][40]{};
    double decode_ms[5]={0,32,55,72,90};
    int cursor=0;
    bool expedited=false;
    // Preserve joint decode for peers with short extensions. Jump ahead
    // of bulk prompts only, once before the next round-robin turn.
    int next(std::span<const int> remaining, std::span<const double> finish_ms,
             double allowance) {
        int first=-1, quick=-1, n=remaining.size();
        for (int i=0;i<n;++i) {
            int j=(cursor+i)%n;
            if (!remaining[j]) continue;
            if (first<0) first=j;
            if (finish_ms[j]>=0 && finish_ms[j]<=allowance &&
                (quick<0 || finish_ms[j]<finish_ms[quick])) quick=j;
        }
        expedited=!expedited && quick>=0 && quick!=first && remaining[first]>=256;
        if (expedited) return quick;
        if (first>=0) cursor=(first+1)%n;
        return first;
    }

    int budget(int n,int mean_context,bool reading) const {
        // Keep short contexts and most pairs in a single eight-row GEMV.
        // When another slot is reading, leave room for a ~60 ms MoE layer.
        if (reading) return n>=2 && n<=3 && decode_ms[n]>80 ? 6 : 8;
        if (mean_context<(n==2 ? 192 : 96)*1024) return 8;
        return decode_ms[n]>130 ? 8 : 12;
    }
    static int bucket(int rows) { return std::bit_width(unsigned(rows-1)); }
    bool time_layers(int decoders,int first,int rows) const {
        return decoders || (!first && !block_ms[bucket(rows)][39]);
    }
    double estimate(int layer,int rows) const {
        int group=bucket(rows);
        double cost=block_ms[group][layer];
        return cost ? cost*rows/(1<<group) : 4+.1*rows;
    }
    double allowance(int decoders,double slice) const {
        return decoders ? std::min(slice,135-decode_ms[decoders]) : slice;
    }
    bool yield(int decoders,int next,int rows,double elapsed,double slice) const {
        if (!decoders) return false;
        // Preserve the measured cadence of a single bulk MoE block
        // while allowing adjacent cheap layers to share its slice.
        double budget=allowance(decoders,slice);
        if (rows>=256) budget=std::min(budget,45.);
        return elapsed+estimate(next,rows)>budget;
    }
    void observe(int layer,int rows,double ms) {
        int group=bucket(rows);
        auto& estimate=block_ms[group][layer];
        double cost=ms*(1<<group)/rows;
        estimate=std::max(cost,.8*estimate+.2*cost);
    }
};
}
