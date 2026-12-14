#include "spec/ds41_policy.hpp"
#include <cstdio>
#include <cstdlib>
void require(bool v,const char* s){if(!v){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
int main(){
    mantic::spec::Ds41Policy p;
    const int context=196096;
    double a[5]={.95,.9,.85,.8,.75},zero[5]={0,0,0,0,0};
    for(int i=0;i<3;++i){require(!p.draft(context),"must establish no-draft baseline");p.observe(context,1,1,20.,0.,false);}
    require(p.draft(context),"initial neural exploration");
    for(int k=2;k<=6;++k)p.observe(context,k,k,20.+4.*(k-1),0.,false);
    require(p.width(context,zero,5,5,0.)==0,"zero acceptance must choose single");
    require(p.width(context,a,5,0,0.)>=2,"cheap likely acceptance uses a window");
    // Same full-width block costs 30 ms even if only one draft is used.
    for(int i=0;i<10;++i)p.observe(context,2,1,24.,30.,true);
    int probes=0;for(int i=0;i<32;++i)probes+=p.draft(context);
    require(probes==2,"bad drafter is bypassed, with one probe per 16 steps");
    require(!p.draft(4096),"context bucket starts uncalibrated");
    const double before=p.probability(context,.8),fresh=p.probability(4096,.8);
    for(int i=0;i<50;++i)p.learn(context,.8,false);
    require(p.probability(context,.8)<before*.2,"confidence is calibrated from reached mismatches");
    require(p.probability(4096,.8)==fresh,"context calibrations are independent");
    for(int i=0;i<60;++i)p.observe(context,6,6,36.,4.,true);
    require(p.draft(context),"improved neural cost can resume drafting");
    require(p.width(context,a,0,5,4.)==0,"no room admits no drafts");
    // Cold cache controls must not permanently price a warmed request. A
    // 27.5 ms/token drafter beats the initial 46.5 ms control, then loses to
    // the warmed 22 ms path. Keep bounded neural probes after bypassing it.
    mantic::spec::Ds41Policy warm;
    for (int i = 0; i < 3; ++i) {
        require(!warm.draft(context) && warm.single_control(context), "initial single control");
        warm.observe(context, 1, 1, 46.5, 0., false);
    }
    int controls = 0, bypassed = 0;
    for (int i = 0; i < 80; ++i) {
        const bool draft = warm.draft(context);
        if (warm.single_control(context)) {
            require(!draft, "a control cannot run the neural drafter");
            ++controls;
        }
        if (draft) warm.observe(context, 2, 2, 50., 5., true);
        else { ++bypassed; warm.observe(context, 1, 1, 22., 0., false); }
    }
    require(controls >= 2 && bypassed > 30, "refresh detects a newly faster single-token path");
    require(!warm.draft(32768) && warm.single_control(32768), "control freshness is context-local");
    // One slow read must not make a slow drafter look profitable again.
    warm.observe(context, 1, 1, 1000., 0., false);
    require(!warm.draft(context), "one outlier must not replace the recent control median");
    mantic::spec::Ds41Policy invalid;
    invalid.observe(context, 1, 1, 0., 0., false);
    invalid.observe(context, 1, 1, 20., 5., true);
    require(!invalid.draft(context) && invalid.single_control(context), "controls need valid no-draft measurements");
    mantic::spec::Ds41Policy probe;
    for (int step = 1; step <= 16; ++step) {
        probe.draft(context);
        if (step <= 3) probe.observe(context, 1, 1, 20., 0., false);
    }
    require(probe.width(context, zero, 5, 5, 4.) == 0,
            "periodic probes must reject widths with no expected accepted drafts");
    require(probe.width(context, a, 5, 0, 4.) > 0,
            "profitable unmeasured widths remain eligible on a probe");
    // A drafter whose steps vary: one token in 28 ms, then four in 56 ms, against 20 ms single. A token costs
    // (28 + 56) / 5 = 16.8 ms with it; the mean of the steps' ratios says (28 + 14) / 2 = 21 and bypasses it.
    for (const bool aggregate : {false, true}) {
        mantic::spec::Ds41Policy mixed;
        mixed.set_aggregate(aggregate);
        for (int i = 0; i < 3; ++i) { mixed.draft(context); mixed.observe(context, 1, 1, 20., 0., false); }
        for (int i = 0; i < 40; ++i) {
            mixed.observe(context, 1, 1, 24., 4., true);
            mixed.observe(context, 4, 4, 52., 4., true);
        }
        int drafted = 0, asked = 0;
        for (int i = 0; i < 64; ++i) {
            const bool draft = mixed.draft(context);
            if (mixed.single_control(context)) { mixed.observe(context, 1, 1, 20., 0., false); continue; }
            ++asked;
            drafted += draft;
        }
        if (aggregate) require(drafted == asked, "time over tokens keeps a drafter that pays");
        else require(drafted < asked / 4, "the mean of ratios bypasses it (the default, unchanged)");
    }
    using P = mantic::spec::Ds41Policy;
    // ---- the gate by position: one bucket, text the drafter predicts (the target was sure of its last token) and
    // text it does not; 20 ms single. A neural step costs 44 ms for 4 tokens in the first and 25 ms for 1 in the other
    {
        P g;
        g.set_aggregate(true);
        const P::Hint sure{.99, true}, unsure{.3, false}, unknown{};
        require(P::cell(sure) != P::cell(unsure) && P::cell(unknown) == P::cell(P::Hint{.6, false}),
                "the hint's cells: by the last token's probability and whether the last step kept drafts");
        for (int i = 0; i < 3; ++i) { g.draft(context, sure); g.observe(context, 1, 1, 20., 0., false, &sure); }
        for (int i = 0; i < 40; ++i) {
            g.observe(context, 4, 4, 40., 4., true, &sure);
            g.observe(context, 1, 1, 21., 4., true, &unsure);
        }
        // the bucket as a whole: (44 + 25) ms for 5 tokens = 13.8 a token - the old gate drafts everywhere
        int whole = 0, in_sure = 0, in_unsure = 0, asked = 0;
        P w = g;
        for (int i = 0; i < 64; ++i) { const bool d = w.draft(context); if (!w.single_control(context)) { ++asked; whole += d; } }
        require(whole == asked, "the bucket's gate keeps the drafter on for both kinds of text");
        asked = 0;
        for (int i = 0; i < 128; ++i) {
            const P::Hint& h = i % 2 ? sure : unsure;
            const bool d = g.draft(context, h);
            if (g.single_control(context)) { require(!d, "a control cannot run the drafter"); continue; }
            ++asked;
            (i % 2 ? in_sure : in_unsure) += d;
        }
        require(in_sure >= asked / 2 - 2, "the drafter stays on where it pays");
        require(in_unsure >= 2 && in_unsure <= 6, "and is bypassed where it does not, with a probe every 16 steps of the cell");
        // a cell that was never measured takes the bucket's answer
        P fresh = g;
        int unknown_calls = 0, unknown_asked = 0;
        for (int i = 0; i < 12; ++i) {
            const bool d = fresh.draft(context, P::Hint{.9, false});
            if (!fresh.single_control(context)) { ++unknown_asked; unknown_calls += d; }
        }
        require(unknown_calls == unknown_asked, "an unmeasured cell follows the bucket");
    }
    {   // Windows measured while the tiers settle after a prefill must not price windows out for the whole answer.
        using P = mantic::spec::Ds41Policy;
        // (what a request then does: a token a step, a control now and then, the drafter probed every 16 steps)
        const auto run = [&](P& q, int steps, double single_ms, double window3_ms, int& windows) {
            for (int i = 0; i < steps; ++i) {
                const bool d = q.draft(context);
                const int k = d ? q.width(context, a, 5, 0, 4.) : 0;
                if (k > 0) { ++windows; q.observe(context, k + 1, k + 1, single_ms + (window3_ms - single_ms) * k / 2., 4., true); }
                else q.observe(context, 1, 1, single_ms, d ? 4. : 0., d);
            }
        };
        P slump;
        int cold = 0, warm_windows = 0;
        for (int i = 0; i < 3; ++i) { slump.draft(context); slump.observe(context, 1, 1, 60., 0., false); }
        run(slump, 40, 60., 198., cold);       // the slump: a token 60 ms, three columns 198 ms
        require(cold >= 1 && cold <= 12, "the slump's windows are measured and then left alone");
        run(slump, 400, 19., 36., warm_windows);   // settled: a token 19 ms, three columns 36 ms
        require(warm_windows > 150, "a request whose first windows were slow goes back to windows once the tiers settle");
        // One slow window in a settled request: its width comes back after the estimate has gone stale.
        P outlier;
        int w0 = 0, w1 = 0;
        for (int i = 0; i < 3; ++i) { outlier.draft(context); outlier.observe(context, 1, 1, 19., 0., false); }
        run(outlier, 64, 19., 36., w0);
        require(w0 > 20, "windows pay in a settled request");
        for (int k = 2; k <= 6; ++k) for (int i = 0; i < 40; ++i) outlier.observe(context, k, 1, 400., 4., true);
        run(outlier, 600, 19., 36., w1);
        require(w1 > 200, "widths priced out by old measurements are measured again");
    }
    std::puts("PASS: full draft cost, bypass/exploration, context calibration, room limits, the position gate and stale costs");
}
