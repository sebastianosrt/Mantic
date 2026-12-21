#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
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
    bool yield(int decoders,int next,int rows,double elapsed,double slice) const {
        if (!decoders) return false;
        // Preserve the measured cadence of a single bulk MoE block
        // while allowing adjacent cheap layers to share its slice.
        double budget=std::min(slice,135-decode_ms[decoders]);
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
