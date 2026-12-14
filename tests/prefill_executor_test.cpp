#include "prefill/async_job.hpp"
#include "prefill/executor_policy.hpp"
#include "igpu/rows_call.hpp"

#include <atomic>
#include <cassert>
#include <future>
#include <limits>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using mantic::prefill::AsyncJob;
using mantic::prefill::ExecutorPolicy;

static void worker_checks() {
    AsyncJob<int> worker;
    std::thread::id thread;
    for (int n = 0; n < 100; ++n) {
        worker.submit([&, n] {
            if (n == 0) thread = std::this_thread::get_id();
            else assert(thread == std::this_thread::get_id());
            return n;
        });
        AsyncJob<int>::Lease lease(worker);
        assert(lease.collect() == n);
    }
    // The caller can submit CUDA work while HIP inputs are not yet available.
    std::promise<void> input, started;
    auto ready = input.get_future().share();
    worker.submit([&] { started.set_value(); ready.wait(); return 17; });
    started.get_future().wait();
    assert(!worker.ready());
    bool rejected = false;
    try { worker.submit([] { return 0; }); } catch (const std::logic_error&) { rejected = true; }
    assert(rejected);
    input.set_value();
    { AsyncJob<int>::Lease lease(worker); assert(lease.collect() == 17); }

    // Cancellation must wait before destroying a borrowed input. No test sleep:
    // the future explicitly controls the lifetime race.
    std::atomic<bool> freed{false}, finished{false};
    std::promise<void> release, cancelled;
    auto go = release.get_future().share();
    worker.submit([&] { go.wait(); assert(!freed); finished = true; return 1; });
    std::thread cancel([&] {
        { AsyncJob<int>::Lease lease(worker); cancelled.set_value(); }
        assert(finished); freed = true;
    });
    cancelled.get_future().wait();
    assert(!freed);
    release.set_value();
    cancel.join();
    assert(freed);

    worker.submit([]() -> int { throw std::runtime_error("drained error"); });
    bool caught = false;
    try { AsyncJob<int>::Lease lease(worker); lease.collect(); }
    catch (const std::runtime_error& e) { caught = std::string(e.what()) == "drained error"; }
    assert(caught);
    worker.submit([] { return 9; });
    { AsyncJob<int>::Lease lease(worker); assert(lease.collect() == 9); }
}

static void policy_checks() {
    using mantic::prefill::ExecutorMode;
    using mantic::prefill::executor_mode;
    assert(executor_mode(nullptr) == ExecutorMode::legacy);
    assert(executor_mode("unexpected") == ExecutorMode::legacy);
    assert(executor_mode("overlap") == ExecutorMode::overlap);
    assert(executor_mode("balanced") == ExecutorMode::balanced);
    assert(mantic::prefill::executor_prompt_allowed(262144, 0));
    assert(mantic::prefill::executor_prompt_allowed(32768, 32768));
    assert(!mantic::prefill::executor_prompt_allowed(32769, 32768));
    ExecutorPolicy p;
    assert(p.cuda_cost(29, 29, 32) == 0);
    p.observe_cuda(29, 29, 128, 4, 4.0);
    assert(p.cuda_cost(29, 29, 32) == 1.0);
    assert(p.cuda_cost(16, 29, 32) == 0);
    assert(p.cuda_cost(29, 29, 128) == 0);
    std::vector<ExecutorPolicy::Job> jobs;
    for (int i = 0; i < 40; ++i) jobs.push_back({i, 8, 8u << 20, 0.0});
    auto choose = [&](int gu = 29, int down = 29, double bw = 8u << 20) {
        return p.choose(gu, down, jobs, 4096, 4096, 5120, bw, 40, 0, .009, .045);
    };
    auto d = choose();
    assert(!d.experts.empty() && d.rows <= 256 && d.predicted_ms <= .95 * d.baseline_ms);
    assert(d.saved_weight_bytes == d.experts.size() * (8u << 20));
    assert(d.experts.front() == 0); // deterministic expert-ID tie break
    p.observe(29, 29, d.rows, 4, 1, 20, true);
    assert(p.row_limit(29, 29, 4096) == 2 * d.rows);
    assert(p.row_limit(16, 17, 4096) == 256);
    p.observe(29, 29, d.rows, 1000, 1, 20, true);
    assert(!choose(16, 17).experts.empty()); // a slow pair cannot blacklist the lane
    assert(choose().experts.empty()); // the failed size remains blocked in this request
    p.begin_request();
    d = choose();
    assert(!d.experts.empty() && d.rows <= 256);
    assert(choose().experts.empty()); // one recovery probe, not unlimited retries
    p.observe(29, 29, d.rows, 4, 1, 20, true);
    assert(!choose().experts.empty());
    assert(choose(16, 17, 0).experts.empty());
    assert(choose(16, 17, std::numeric_limits<double>::quiet_NaN()).experts.empty());
    // Return traffic dominates for wide batches: more HIP work is not a win.
    std::vector<ExecutorPolicy::Job> expensive{{0, 256, 4096, 0}};
    assert(p.choose(16, 16, expensive, 4096, 4096, 5120, 4096, 10, 0, .009, .045).experts.empty());
    // An unrelated CUDA compute bottleneck cannot be hidden by claimed PCIe savings.
    assert(p.choose(16, 16, jobs, 4096, 4096, 5120, 8u << 20, 40, 1000, .009, .045).experts.empty());
    // A small initial probe must be possible before a five-percent placement
    // is large enough to fit the validated row cap.
    ExecutorPolicy cold;
    auto probe = cold.choose(29, 16, {{7, 256, 8u << 20, 0}}, 4096, 4096, 5120,
                             8u << 20, 100, 0, .009, .045);
    assert(probe.rows == 256 && probe.predicted_ms < probe.baseline_ms);
    assert(probe.predicted_ms > .95 * probe.baseline_ms);

    // A seconds-long queue stall affects every format on that lane. Do not
    // pay another full timeout immediately on the next format or request.
    assert(ExecutorPolicy::severe_stall(12091 - 58, 184, 39));
    assert(ExecutorPolicy::severe_stall(8092 - 16, 100, 8075));
    assert(!ExecutorPolicy::severe_stall(1000, 20, 1000)); // ordinary slow format
    assert(!ExecutorPolicy::severe_stall(40, 184, 39)); // input waits excluded
    ExecutorPolicy health;
    auto healthy_choice = [&](int gu = 29, int down = 29) {
        return health.choose(gu, down, jobs, 4096, 4096, 5120, 8u << 20, 40, 0, .009, .045);
    };
    health.observe(16, 17, 512, 4, 1, 20, true, 3);
    assert(health.row_limit(16, 17, 4096) == 1024);
    health.observe(29, 29, 256, 12091, 1, 184, true, 39);
    assert(healthy_choice(16, 17).experts.empty());
    health.begin_request();
    assert(healthy_choice(16, 17).experts.empty()); // one request of cooldown
    health.begin_request();
    probe = healthy_choice();
    assert(!probe.experts.empty() && probe.rows <= 256);
    assert(healthy_choice(16, 17).experts.empty()); // only one lane recovery probe
    health.observe(29, 29, probe.rows, 4, 1, 20, true, 3);
    assert(!healthy_choice(16, 17).experts.empty());
    assert(health.row_limit(16, 17, 4096) == 256); // other formats must also regrow

    // A stall can also occur between GPU events. Repeated severe stalls
    // lengthen the cooldown, without permanently disabling the lane.
    health.observe(16, 17, 256, 8092, 1, 100, true, 8075);
    for (int i = 0; i < 2; ++i) {
        health.begin_request();
        assert(healthy_choice().experts.empty());
    }
    health.begin_request();
    assert(!healthy_choice().experts.empty());

    ExecutorPolicy limited;
    auto permitted = [&] { return limited.choose(29, 29, jobs, 4096, 4096, 5120, 8u << 20, 40, 0, .009, .045); };
    limited.begin_request(false);
    assert(permitted().experts.empty());
    limited.begin_request(true);
    assert(!permitted().experts.empty()); // a long request does not blacklist short ones

    ExecutorPolicy timed;
    auto timed_choice = [&](int gu = 29, int down = 29) {
        return timed.choose(gu, down, jobs, 4096, 4096, 5120, 8u << 20, 40, 0, .009, .045);
    };
    // Escalate to eight requests, then expire by elapsed time. Expiration does
    // not permit a second probe or restore previously validated large sizes.
    for (int i = 0; i < 4; ++i)
        timed.observe(29, 29, 256, 12000, 1, 100, true, 30, 11990, 1000);
    assert(timed.request_stats().stalls == 4 && timed.cooldown_requests() == 8);
    timed.begin_request(true, 20999, 20000);
    assert(timed_choice().experts.empty() && !timed.request_stats().elapsed_recovery);
    timed.begin_request(true, 21000, 20000);
    assert(timed.request_stats().elapsed_recovery);
    probe = timed_choice();
    assert(!probe.experts.empty() && probe.rows <= 256);
    assert(timed_choice(16, 17).experts.empty());
    timed.observe(29, 29, probe.rows, 4, 1, 20, true, 3, 3, 21004);
    assert(!timed_choice(16, 17).experts.empty());
    assert(timed.row_limit(16, 17, 4096) == 256);
    // A later stall restarts the timer; zero retains request-count behavior.
    timed.observe(29, 29, 256, 12000, 1, 100, true, 30, 11990, 50000);
    timed.begin_request(true, 69999, 20000);
    assert(timed_choice().experts.empty());
    timed.begin_request(true, 999999, 0);
    assert(timed_choice().experts.empty());
    timed.begin_request(true, 40000, 20000); // invalid backwards timestamp
    assert(timed_choice().experts.empty());
    timed.begin_request(false, 999999, 20000); // token limit still wins
    assert(timed_choice().experts.empty() && !timed.request_stats().elapsed_recovery);
    timed.begin_request(true, 999999, 20000);
    assert(!timed_choice().experts.empty());
    assert(timed.request_stats().observed_jobs == 0); // reset per request

    // Lane health and per-format profitability are separate. A recovery probe
    // that completes without a severe stall can miss its budget; other formats
    // must still be eligible, while the slow format remains backed off.
    ExecutorPolicy local_miss;
    auto local_choice = [&](int gu, int down) {
        return local_miss.choose(gu, down, jobs, 4096, 4096, 5120, 8u << 20, 40, 0, .009, .045);
    };
    local_miss.observe(29, 29, 256, 12000, 1, 100, true, 30, 11990);
    local_miss.begin_request();
    local_miss.begin_request();
    probe = local_choice(29, 29);
    assert(!probe.experts.empty());
    assert(local_choice(16, 17).experts.empty());
    local_miss.observe(29, 29, probe.rows, 220, 1, 20, true, 5, 5);
    assert(local_choice(29, 29).experts.empty());
    auto other = local_choice(16, 17);
    assert(!other.experts.empty() && other.rows <= 256);

    // Refused/failed work is not evidence of recovered lane health.
    ExecutorPolicy failed_probe;
    failed_probe.observe(29, 29, 256, 12000, 1, 100, true, 30, 11990);
    failed_probe.begin_request();
    failed_probe.begin_request();
    auto failed_choice = [&](int gu, int down) {
        return failed_probe.choose(gu, down, jobs, 4096, 4096, 5120, 8u << 20, 40, 0, .009, .045);
    };
    probe = failed_choice(29, 29);
    assert(!probe.experts.empty());
    failed_probe.observe(29, 29, probe.rows, 5, 1, 20, false, 5, 5);
    assert(failed_choice(16, 17).experts.empty());
}

static int unsafe_finish(mantic_igpu_rows_result*) { return -2; }
static void failed_drain_check() {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        AsyncJob<int> worker;
        worker.submit([] {
            mantic::igpu::RowsCall call(unsafe_finish);
            call.submitted(0);
            return call.drain();
        });
        AsyncJob<int>::Lease lease(worker);
        lease.collect();
        std::_Exit(99);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 3);
}

int main() {
    worker_checks();
    policy_checks();
    failed_drain_check();
}
