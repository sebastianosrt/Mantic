#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace mantic::spec {
// Request-local measurements, separated at context boundaries. Neural draft
// cost is fixed for DSpark's five-row block: accepting fewer rows does not make
// that block cheaper. N-gram proposals have no neural draft cost.
class Ds41Policy {
    struct Estimate {
        double ms = 0;
        unsigned count = 0;
        uint64_t step = 0;   // the context step of its last sample (add_at)
        void add(double x) { if(std::isfinite(x) && x>0){ms=count?.9*ms+.1*x:x;++count;} }
        // A sample for an estimate nothing has refreshed for kStale steps replaces it: what it holds was measured in
        // another state of the tiers, and a width priced out by it is never opened to correct it.
        void add_at(double x, uint64_t now) {
            if(!(std::isfinite(x) && x>0))return;
            if(count && now-step>kStale){ms=x;count=1;}else add(x);
            step=now;
        }
        bool stale(uint64_t now) const { return count && now-step>kStale; }
    };
    static constexpr uint64_t kStale = 128;
    struct Context {
        std::array<Estimate,7> verify;
        Estimate draft, neural_per_token;
        Estimate neural_ms, neural_tokens;   // a neural step's time and its tokens (aggregate cost: their ratio)
        std::array<double, 3> single_costs{};
        unsigned single_count = 0;
        std::array<double,8> hits{}, trials{};
        // the gate by position: a neural step's time and its tokens by what the step knew before the drafter ran
        struct Cell { Estimate ms, tokens; uint64_t steps = 0; };
        std::array<Cell,8> cells;
        uint64_t steps = 0;
        // the single-token control beside which the windows and the drafter were measured (the largest since those
        // estimates were started; 0: nothing measured yet)
        double measured_at = 0;
        void forget_drafter() {
            neural_per_token=neural_ms=neural_tokens=Estimate{};
            for(auto& x:cells){x.ms=Estimate{};x.tokens=Estimate{};}
        }
        void forget_windows() {
            for(size_t k=2;k<verify.size();++k)verify[k]=Estimate{};
            forget_drafter();
            measured_at=0;
        }
        Context(){for(int i=0;i<8;++i){hits[i]=4.*(i+.5)/8.;trials[i]=4.;}}
        double single_ms() const {
            if (!single_count) return verify[1].ms;
            auto recent = single_costs;
            const auto n = std::min(single_count, unsigned(recent.size()));
            std::sort(recent.begin(), recent.begin() + n);
            return n == 2 ? .5 * (recent[0] + recent[1]) : recent[n / 2];
        }
    };
    std::array<Context,4> contexts_;
    bool aggregate_ = false;
    static int bucket(int64_t p) { return p<32768?0:p<65536?1:p<131072?2:3; }
    static int bin(double p) { return std::clamp(int(std::clamp(p,0.,1.)*8.),0,7); }
public:
    // Query after draft(): initial controls, one in 16 early steps, then one
    // in 32 later steps
    // must bypass both neural and n-gram proposals. Otherwise an early cold
    // single-token estimate can keep slower speculative windows enabled for
    // an entire request. Offset eight preserves the one-in-16 draft probes.
    bool single_control(int64_t p) const {
        const auto& c = contexts_[bucket(p)];
        return c.single_count < 3 || c.steps % (c.steps < 64 ? 16 : 32) == 8;
    }
    // The drafter's cost a token as its steps' time over their tokens (the same weights on both) instead of the mean
    // of each step's own ratio. That mean counts a step that kept one token as much as one that kept six, so it
    // prices a drafter whose steps vary above what a token really costs with it (a 3090 + iGPU lane, DSpark forced:
    // 21.97 ms by the mean of ratios, 20.72 ms a token in fact, against 21.3 single) and bypasses a drafter that
    // pays.  MANTIC_DS41_SPEC_COST=2; 1 keeps the mean of ratios.
    void set_aggregate(bool on) { aggregate_ = on; }
    bool draft(int64_t p) {
        auto& c=contexts_[bucket(p)];++c.steps;
        if(single_control(p))return false;
        if(c.steps%16==0)return true;        // bounded exploration after bypass
        if(aggregate_)return c.neural_ms.count<8 || c.neural_ms.ms < .98*c.single_ms()*c.neural_tokens.ms;
        return c.neural_per_token.count<8 || c.neural_per_token.ms < .98*c.single_ms();
    }
    // What a step knows before the drafter runs: the target's probability of the token it just sampled (< 0: not
    // known - a greedy pick) and whether the step before it emitted more than one token.
    struct Hint { double last_prob = -1.; bool last_kept = false; };
    static int cell(const Hint& h) {
        const int b = !(h.last_prob >= 0.) ? 1 : h.last_prob < .5 ? 0 : h.last_prob < .8 ? 1 : h.last_prob < .95 ? 2 : 3;
        return 2 * b + (h.last_kept ? 1 : 0);
    }
    // The gate by position. draft(p) decides for a whole context bucket, so a request that alternates between text
    // the drafter predicts and text it does not pays for the drafter everywhere or nowhere. With a hint the same
    // rule (a neural step's time over its tokens against the single-token control) is kept per cell of the hint: a
    // cell with fewer than 8 measured neural steps takes the bucket's answer, every 16th step of a cell probes.
    bool draft(int64_t p, const Hint& h) {
        const bool whole = draft(p);   // (counts the step; the controls and the bucket's own probes stay as they are)
        if(single_control(p))return false;
        auto& c=contexts_[bucket(p)];auto& x=c.cells[cell(h)];
        if(++x.steps%16==0)return true;
        if(x.ms.count<8)return whole;
        return x.ms.ms < .98*c.single_ms()*x.tokens.ms;
    }
    double probability(int64_t p, double confidence) const {
        const auto& c=contexts_[bucket(p)];const int b=bin(confidence);
        return c.hits[b]/c.trials[b];
    }
    void learn(int64_t p, double confidence, bool hit) {
        auto& c=contexts_[bucket(p)];const int b=bin(confidence);
        c.hits[b]=.995*c.hits[b]+(hit?1.:0.);c.trials[b]=.995*c.trials[b]+1.;
    }
    int width(int64_t p, const double* acceptance, int max_drafts, int fallback, double draft_ms) const {
        const auto& c=contexts_[bucket(p)];
        if(!c.verify[1].count)return std::clamp(fallback,0,max_drafts);
        // Neural probes still run periodically, but their width must pay for
        // itself. Forcing an unmeasured width can launch six columns even when
        // none of its draft tokens is expected to match. Unmeasured widths
        // remain eligible below through their estimated verification cost.
        const double single = c.single_ms();
        double expected=1.,survival=1.,best=1./(single+draft_ms),last=single;
        int chosen=0,previous=1;
        for(int k=1;k<=max_drafts;++k) {
            survival*=std::clamp(acceptance[k-1],0.,1.);expected+=survival;
            double cost=c.verify[k+1].ms;
            // (a stale width is priced like an unmeasured one: the window it then gets measures it again)
            if(c.verify[k+1].count && !c.verify[k+1].stale(c.steps)){last=cost;previous=k+1;}
            else cost=last+.3*single*(k+1-previous);
            const double rate=expected/(cost+draft_ms);
            if(rate>1.02*best){best=rate;chosen=k;}
        }
        return chosen;
    }
    // (`hint`: the one the step's draft(p, hint) was asked with - its cell learns what a neural step cost there)
    void observe(int64_t p, int columns, int produced, double verify_sample_commit_ms, double draft_ms, bool neural,
                 const Hint* hint = nullptr) {
        auto& c=contexts_[bucket(p)];
        if(columns<1 || columns>6 || produced<1)return;
        if(neural && hint){
            auto& x=c.cells[cell(*hint)];
            x.ms.add(draft_ms+verify_sample_commit_ms);x.tokens.add(produced);
        }
        if(columns>1){
            // a stale width measured again and found a fifth cheaper: what a drafter's step costs was learnt from the
            // same old windows - the bucket's and the cells' gates measure it again too
            auto& e=c.verify[columns];
            const bool cheaper=e.stale(c.steps) && verify_sample_commit_ms<.8*e.ms;
            e.add_at(verify_sample_commit_ms,c.steps);
            if(cheaper)c.forget_drafter();
        } else c.verify[columns].add(verify_sample_commit_ms);
        if(columns>1 || neural)c.measured_at=std::max(c.measured_at,c.single_ms());
        if (columns == 1 && !neural && std::isfinite(verify_sample_commit_ms) && verify_sample_commit_ms > 0) {
            c.single_costs[c.single_count++ % c.single_costs.size()] = verify_sample_commit_ms;
            // After a prefill the tiers settle over the first few hundred tokens: a window's columns each bring
            // their own misses then (three columns 198 ms beside a 60 ms token on a 3090 + iGPU lane after a 131K
            // prompt), a width priced like that is never opened again, and the answer runs a token a step to its end
            // (906 of 1,021 steps bypassed).  So when the control has become a fifth faster than it was beside the
            // windows' measurements, those are forgotten and taken again.
            if(c.single_count>=3 && c.measured_at>0 && c.single_ms()<.8*c.measured_at)c.forget_windows();
        }
        if(neural){
            c.draft.add(draft_ms);c.neural_per_token.add((draft_ms+verify_sample_commit_ms)/produced);
            c.neural_ms.add(draft_ms+verify_sample_commit_ms);c.neural_tokens.add(produced);
        }
    }
};
} // namespace mantic::spec
