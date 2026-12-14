#include "prefill/executor_policy.hpp"
#include "prefill/executor_calibration.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unistd.h>

using mantic::prefill::ExecutorPolicy;
int main() {
    using namespace mantic::prefill;
    assert(executor_mode("balanced-v2") == ExecutorMode::balanced_v2);
    assert(executor_mode("balanced") == ExecutorMode::balanced);
    ExecutorPolicy p;
    p.enable_v2(8192);
    assert(p.row_limit(29, 16, 32768) == 256);
    assert(p.seed(29,16,4096,.005,0,8u<<20,8u<<20));
    assert(!p.seed(17,17,16384,.005,0,8u<<20,8u<<20));
    assert(p.row_limit(29,16,32768) == 4096);
    p.observe(29,16,4096,30,2,80,true,20,25);
    assert(p.row_limit(29,16,32768) == 8192);
    p.observe(29,16,8192,200,2,80,true,60,190);
    assert(p.row_limit(29,16,32768) == 4096);
    assert(p.row_limit(17,17,32768) == 256);
    p.observe(29,16,4096,30,2,80,true,20,25);
    assert(p.row_limit(29,16,32768) == 4096); // no oscillation back to the failed size this request
    // Ordinary misses retain smaller healthy work in this request.
    std::vector<ExecutorPolicy::Job> jobs;
    for (int i=0;i<64;++i) jobs.push_back({i,64,8u<<20,0});
    auto pick=[&]{return p.choose(29,16,jobs,32768,262144,5120,8u<<20,200,0,.005,0);};
    auto d=pick();
    assert(d.rows>256 && d.rows<=4096 && d.saved_weight_bytes==d.experts.size()*(8u<<20));
    p.begin_request(true, 0, 0, true);
    assert(pick().rows>256); // context length alone does not disable healthy jobs
    p.observe(29,16,4096,12000,2,80,true,25,11990,100);
    assert(pick().rows==0);
    p.begin_request(true,101,0,true);
    assert(pick().rows==0);
    p.begin_request(true,102,0,true);
    assert(pick().rows<=256);
    // Capacity reservation failure disables v2 admission without affecting callers.
    ExecutorPolicy none; none.enable_v2(0);
    assert(none.choose(29,16,jobs,32768,32768,5120,8u<<20,200,0,.005,0).rows==0);
    ExecutorPolicy bounded; bounded.enable_v2(16384);
    assert(bounded.seed(16,16,16384,1,0,8u<<20,8u<<20));
    bounded.begin_request(true,0,0,true);
    auto slow=bounded.choose(16,16,jobs,32768,262144,5120,8u<<20,2000,0,1,0);
    assert(slow.rows<=250); // per-job deadline, even if CUDA has a large backlog
    // Input delays by request size class: a long prompt's late inputs (60 ms here) must not
    // shrink the host's share of the next short prompt, and stay in force for its own class.
    auto delayed = [&](bool classes, int tokens) {
        ExecutorPolicy q; q.enable_v2(16384); q.delay_classes(classes);
        assert(q.seed(29,29,8192,.005,0,8u<<20,8u<<20));
        q.begin_request(true,0,0,true);
        for (int i=0;i<8;++i) q.observe(29,29,8192,100,2,200,true,40,40,-1,0,26880);
        q.begin_request(true,1,0,false);
        std::vector<ExecutorPolicy::Job> few;
        for (int i=0;i<64;++i) few.push_back({i,8,8u<<20,0});
        return q.choose(29,29,few,3066,tokens,4096,8u<<20,64,0,.005,.045).rows;
    };
    assert(delayed(false,511) == 32 && delayed(true,511) == 472);
    assert(delayed(true,20000) == delayed(false,20000) && delayed(true,20000) == 32);
    // The fitted job time: a lane that costs 150 us an expert and 2.5 us a row, 180 experts of 1..46 rows (a
    // 500-token turn's layer), 1.14 ms of copies an expert.  Priced by the row, the plan leaves the lane idle;
    // fitted, it takes about as many experts as balance the copies left.  A job on its prediction is no miss; a
    // lane that turns 1.6x slower (from the 12th layer on) is.
    auto shaped = [&](bool fit, double slow, int* misses_out, double* budget_out) {
        ExecutorPolicy q; q.enable_v2(16384); q.host_fit(fit);
        assert(q.seed(29,29,8192,.008,0,5u<<20,6u<<20));
        std::vector<ExecutorPolicy::Job> work;
        for (int i=0;i<180;++i) work.push_back({i,1+i*i/700,size_t(7.6*1048576),0});
        const double rate=7.6*1048576/1.14;   // bytes a ms
        int rows=0, experts=0, misses=0; double budget=0;
        q.begin_request(true,0,0,false);
        for (int layer=0;layer<24;++layer) {
            const int limit_before=q.row_limit(29,29,3066);
            auto d=q.choose(29,29,work,3066,511,4096,rate,180*1.14,0,.03,.045);
            if (d.rows==0) continue;
            const double job=(.150*d.experts.size()+.0025*d.rows)*(layer>=12?slow:1.0);
            q.observe(29,29,d.rows,job+1.0,d.rows*16384/double(6u<<20),d.budget_ms,true,job,job,-1,.3,511,int(d.experts.size()));
            misses+=q.row_limit(29,29,3066)<limit_before;
            rows=d.rows; experts=int(d.experts.size()); budget=d.budget_ms;
        }
        if (misses_out) *misses_out=misses;
        if (budget_out) *budget_out=budget;
        return std::pair<int,int>(experts,rows);
    };
    int misses=0; double budget=0;
    const auto by_row=shaped(false,1.0,nullptr,nullptr), by_fit=shaped(true,1.0,&misses,&budget);
    assert(by_fit.first>=by_row.first+10 && by_fit.second>by_row.second+300);
    assert(misses==0);
    {   // balanced within a few ms: the lane's fitted time against the copies it leaves
        const double host=.150*by_fit.first+.0025*by_fit.second, copies=(180-by_fit.first)*1.14;
        assert(std::fabs(host-copies)<8.0 && budget>=std::max(host,copies));
    }
    shaped(true,1.6,&misses,nullptr);
    assert(misses>0);   // a lane that falls behind its fit is a miss, and the ceiling comes down
    {   // A plan without a fit is judged against its own finish too.  An 842-token turn's layer: 300 RAM experts of
        // 1..25 rows, 1.16 ms of copies an expert, a lane seeded at its true cost.  The plan balances the lane
        // against the copies left and adds the upload of the lane's rows, here about a third of those copies; a job
        // exactly on that plan is no miss (judged against the copies alone it was one, and halved the ceiling).
        // A lane 1.5x slower than its plan still is.
        for (const double slow : {1.0, 1.5}) {
            ExecutorPolicy q; q.enable_v2(16384); q.host_fit(true);
            assert(q.seed(29,29,8192,.0058,.045,6u<<20,6u<<20));
            std::vector<ExecutorPolicy::Job> work;
            for (int i=0;i<300;++i) work.push_back({i,1+i/12,size_t(7.4*1048576),0});
            q.begin_request(true,0,0,false);
            const int before=q.row_limit(29,29,5052);
            const auto d=q.choose(29,29,work,5052,842,5120,7.4*1048576/1.16,300*1.16,0,.0058,.045);
            assert(d.fitted==0 && d.rows>2000 && d.chosen.upload>.2*d.chosen.copies);
            assert(std::fabs(d.chosen.host-d.chosen.copies)<3.0 && d.budget_ms==d.chosen.finish);
            const double job=d.chosen.host*slow;
            q.observe(29,29,d.rows,job,d.chosen.upload,d.budget_ms,true,job,job,-1,.3,842,int(d.experts.size()));
            assert((q.row_limit(29,29,5052)<before)==(slow>1.0));
        }
    }
    ExecutorTransferCost transfer;
    transfer.observe(8u<<20,2); assert(transfer.rate(1)==4u<<20);
    transfer.observe(0,1); transfer.observe(10,std::numeric_limits<double>::quiet_NaN());
    assert(transfer.samples==1);
    const std::string id(64,'a');
    char path[]="/tmp/abyss-calibration-XXXXXX";
    int fd=mkstemp(path); assert(fd>=0); close(fd);
    auto write=[&](const std::string& body){std::ofstream f(path);f<<body;};
    std::vector<ExecutorCalibrationRow> rows; std::string reason;
    const std::string hdr="MANTIC_PREFILL_CALIBRATION_V1 "+id+"\n";
    write(hdr+"29 16 4096 .005 0 8388608 8388608\n");
    assert(read_executor_calibration(path,id.c_str(),rows,reason) && rows.size()==1);
    assert(!read_executor_calibration(path,std::string(64,'b').c_str(),rows,reason) && rows.empty());
    write(hdr+"29 16 4096 .005 0 8388608 8388608\n29 16 256 .005 0 1 1\n");
    assert(!read_executor_calibration(path,id.c_str(),rows,reason) && rows.empty());
    write(hdr+"29 16 16385 .005 0 1 1\n");
    assert(!read_executor_calibration(path,id.c_str(),rows,reason));
    write(hdr+"29 16 4096 nan 0 1 1\n");
    assert(!read_executor_calibration(path,id.c_str(),rows,reason));
    unlink(path);
    std::puts("PASS executor v2: bounded calibration, downshift, severe recovery, long-job deadlines, own-plan judge, transfer bytes");
}
