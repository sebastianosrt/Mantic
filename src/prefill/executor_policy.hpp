#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace mantic::prefill {

enum class ExecutorMode { legacy, overlap, balanced, balanced_v2 };
inline ExecutorMode executor_mode(const char* value) {
    if (value && std::strcmp(value, "overlap") == 0) return ExecutorMode::overlap;
    if (value && std::strcmp(value, "balanced") == 0) return ExecutorMode::balanced;
    if (value && std::strcmp(value, "balanced-v2") == 0) return ExecutorMode::balanced_v2;
    return ExecutorMode::legacy;
}
inline const char* executor_name(ExecutorMode mode) {
    return mode == ExecutorMode::balanced_v2 ? "balanced-v2" : mode == ExecutorMode::balanced ? "balanced" : mode == ExecutorMode::overlap ? "overlap" : "legacy";
}
inline bool executor_prompt_allowed(size_t tokens, uint64_t maximum) {
    return maximum == 0 || tokens <= maximum;
}

// Pure scheduling model. Timings are host-observed completion costs, including
// input readiness, plus the still-needed result upload; CUDA submission delay
// is deliberately excluded. Unknown pairs are restricted to a bounded probe.
class ExecutorPolicy {
    struct Samples {
        std::array<double, 8> values{};
        unsigned next = 0;
        void add(double value) { values[next++ % values.size()] = value; }
        double upper() const { return *std::max_element(values.begin(), values.end()); }
    };
    // host_fit_: a job's time as a * experts + b * rows, least squares over the pair's recent jobs of one size
    // class.  The lane reads an expert's weights once whatever its rows (about 150 us against 2-3 us a row on a
    // Radeon 8060S), so a cost per ROW - the samples below - prices an expert with 50 rows at ten times its time
    // and leaves the lane idle while the copies it could have saved run.
    struct Fit {
        double see = 0, ser = 0, srr = 0, sej = 0, srj = 0, weight = 0;
        Samples under;   // how far recent jobs ran past the fit (ms)
        bool predict(int experts, int rows, double& ms) const {
            if (weight < 4.0 || see <= 0) return false;
            const double det = see * srr - ser * ser;
            double a = -1, b = -1;
            if (det > 1e-6 * see * srr) {
                a = (sej * srr - srj * ser) / det;
                b = (see * srj - ser * sej) / det;
            }
            if (!(a >= 0) || !(b >= 0)) {   // (jobs of one shape, or noise: the time over the experts alone)
                a = sej / see;
                b = 0;
            }
            ms = a * experts + b * rows;
            return std::isfinite(ms) && ms >= 0;
        }
        void add(int experts, int rows, double job_ms) {
            double predicted = 0;
            under.add(predict(experts, rows, predicted) ? std::max(0.0, job_ms - predicted) : 0.0);
            constexpr double keep = 0.92;   // (about a dozen jobs of memory)
            see = see * keep + double(experts) * experts;
            ser = ser * keep + double(experts) * rows;
            srr = srr * keep + double(rows) * rows;
            sej = sej * keep + double(experts) * job_ms;
            srj = srj * keep + double(rows) * job_ms;
            weight = weight * keep + 1.0;
        }
    };
    struct Pair {
        int validated_rows = 0;
        int ceiling = 256, healthy_rows = 0, request_ceiling = 16384;
        double seed_row_ms = 0, seed_expert_ms = 0, input_bytes_ms = 0, output_bytes_ms = 0;
        Samples input_delays;
        // By request size class (delay_classes_): a long prompt's inputs arrive tens of
        // milliseconds late, a short prompt's in under one, and one ring for both lets
        // the last long prompt shrink the host's share of the next short ones.
        std::map<int, Samples> class_delays;
        std::map<int, Fit> fits;   // by the job's rows (4x-wide classes: the per-row term grows with a job's size)
        bool recovery = false, probe_used = false;
        std::map<int, Samples> costs;
        std::map<int, bool> blocked;
    };
    std::map<std::pair<int, int>, Pair> pairs_;
    std::map<std::tuple<int, int, int>, Samples> cuda_costs_;
    bool v2_ = false, long_request_ = false, delay_classes_ = false, host_fit_ = false;
    int reserved_rows_ = 16384;
    bool lane_blocked_ = false, lane_recovering_ = false, lane_probe_used_ = false;
    unsigned cooldown_requests_ = 0, severe_stalls_ = 0, healthy_jobs_ = 0;
    double last_stall_ms_ = -1;
    static int bucket(int rows) {
        int b = 0;
        for (int r = std::max(1, rows); r > 1; r >>= 1) ++b;
        return b;
    }
    static int delay_class(int tokens) { return bucket(tokens) / 2; } // 4x-wide classes
    double input_delay(const Pair& p, int tokens) const {
        if (!delay_classes_) return p.input_delays.upper();
        const auto it = p.class_delays.find(delay_class(tokens));
        return it == p.class_delays.end() ? 0.0 : it->second.upper();
    }
public:
    struct RequestStats {
        uint64_t observed_jobs = 0, rows = 0, stalls = 0;
        double max_job_ms = 0;
        bool elapsed_recovery = false;
    };
private:
    RequestStats request_stats_;
public:
    void enable_v2(int reserved_rows) { v2_ = true; reserved_rows_ = std::clamp(reserved_rows, 0, 16384); }
    void delay_classes(bool on) { delay_classes_ = on; }
    void host_fit(bool on) { host_fit_ = on; }
    bool seed(int gu, int down, int rows, double row_ms, double expert_ms, double input_rate, double output_rate) {
        if (!v2_ || rows < 256 || rows > reserved_rows_ || !std::isfinite(row_ms) || row_ms <= 0 ||
            !std::isfinite(expert_ms) || expert_ms < 0 || !std::isfinite(input_rate) || input_rate <= 0 ||
            !std::isfinite(output_rate) || output_rate <= 0) return false;
        auto& p = pairs_[{gu, down}];
        p.ceiling = p.healthy_rows = p.validated_rows = rows;
        p.seed_row_ms = row_ms; p.seed_expert_ms = expert_ms;
        p.input_bytes_ms = input_rate; p.output_bytes_ms = output_rate;
        return true;
    }
    const RequestStats& request_stats() const { return request_stats_; }
    unsigned cooldown_requests() const { return cooldown_requests_; }
    static bool severe_stall(double job_ms, double budget_ms, double device_ms) {
        if (!std::isfinite(job_ms) || !std::isfinite(budget_ms) || budget_ms < 0) return false;
        const bool device_valid = std::isfinite(device_ms) && device_ms >= 0;
        return job_ms > std::max(1000.0, 4.0 * budget_ms) &&
            ((device_valid && job_ms - device_ms > std::max(500.0, 2.0 * budget_ms)) ||
             job_ms > std::max(2000.0, 20.0 * budget_ms));
    }
    void observe_cuda(int gu, int down, int rows, int experts, double ms) {
        if (rows <= 0 || experts <= 0 || !std::isfinite(ms) || ms <= 0) return;
        cuda_costs_[{gu, down, bucket(std::max(1, rows / experts))}].add(ms / rows);
    }
    double cuda_cost(int gu, int down, int rows) const {
        if (rows <= 0) return 0;
        const auto it = cuda_costs_.find({gu, down, bucket(rows)});
        return it == cuda_costs_.end() ? 0 : it->second.upper() * rows;
    }
    struct Job {
        int expert, rows;
        size_t copy_bytes;
        double cuda_ms = 0; // zero when unmeasured: never invent a compute saving
    };
    struct Decision {
        std::vector<int> experts;
        int rows = 0, row_limit = 0;
        double baseline_ms = 0, predicted_ms = 0, host_ms = 0, budget_ms = 0;
        size_t saved_weight_bytes = 0;
        // What the choice was made of (the statistics file only): the inputs, the chosen plan's terms, and the
        // terms of the plan with every candidate on the host - which of them kept the lane from taking more.
        struct Terms { int experts = 0, rows = 0; double compute = 0, copies = 0, host = 0, upload = 0, finish = 0; };
        Terms chosen, all;
        double cuda_ms = 0, pending_copy_ms = 0, input_delay_ms = 0;
        int candidates = 0, fitted = 0;
    };
    void begin_request(bool lane_allowed = true, double now_ms = -1, double cooldown_max_ms = 0,
                       bool long_request = false) {
        long_request_ = long_request;
        request_stats_ = {};
        for (auto& [key, p] : pairs_) { p.blocked.clear(); p.probe_used = false; p.request_ceiling = 16384; }
        // A few long requests can otherwise suppress a healthy lane for minutes.
        // Expiration only permits the existing bounded recovery probe, and is
        // considered at request boundaries, never while a stalled job runs.
        if (lane_allowed && cooldown_requests_ && std::isfinite(cooldown_max_ms) && cooldown_max_ms > 0 &&
            std::isfinite(now_ms) && last_stall_ms_ >= 0 && now_ms >= last_stall_ms_ &&
            now_ms - last_stall_ms_ >= cooldown_max_ms) {
            cooldown_requests_ = 0;
            request_stats_.elapsed_recovery = true;
        }
        lane_blocked_ = !lane_allowed || cooldown_requests_ != 0;
        if (cooldown_requests_) --cooldown_requests_;
        lane_probe_used_ = false;
    }
    int row_limit(int gu, int down, int capacity) const {
        if (v2_) capacity = std::min(capacity, reserved_rows_);
        if (lane_recovering_) return std::min(capacity, 256);
        const auto it = pairs_.find({gu, down});
        if (it == pairs_.end()) return std::min(capacity, 256);
        const auto& p = it->second;
        return std::min(capacity, p.recovery ? 256 : v2_ ? std::min(p.ceiling, p.request_ceiling) : std::max(256, p.validated_rows * 2));
    }
    Decision choose(int gu, int down, std::vector<Job> jobs, int capacity, int tokens, int embedding,
                    double copy_bytes_per_ms, double pending_copy_ms, double cuda_ms,
                    double row_ms, double expert_ms) {
        Decision best;
        if (lane_blocked_ || (lane_recovering_ && lane_probe_used_)) return best;
        if (capacity <= 0 || tokens <= 0 || embedding <= 0 ||
            !std::isfinite(copy_bytes_per_ms) || copy_bytes_per_ms <= 0 ||
            !std::isfinite(pending_copy_ms) || pending_copy_ms < 0 ||
            !std::isfinite(cuda_ms) || cuda_ms < 0 ||
            !std::isfinite(row_ms) || row_ms < 0 || !std::isfinite(expert_ms) || expert_ms < 0)
            return best;
        auto& p = pairs_[{gu, down}];
        if (p.recovery && p.probe_used) return best;
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
            const double ar = double(a.rows) / std::max(size_t(1), a.copy_bytes);
            const double br = double(b.rows) / std::max(size_t(1), b.copy_bytes);
            return ar != br ? ar < br : a.expert < b.expert;
        });
        const int limit = row_limit(gu, down, capacity);
        const double input_delay_ms = v2_ ? input_delay(p, tokens) : 0.0;
        best.row_limit = limit;
        best.baseline_ms = best.predicted_ms = std::max(pending_copy_ms, cuda_ms);
        best.cuda_ms = cuda_ms; best.pending_copy_ms = pending_copy_ms; best.input_delay_ms = input_delay_ms;
        best.candidates = int(jobs.size());
        if (best.baseline_ms <= 0) return best;
        int rows = 0;
        size_t saved = 0;
        double saved_compute = 0;
        std::vector<int> chosen;
        for (const auto& job : jobs) {
            if (job.rows <= 0 || job.rows > limit - rows || !job.copy_bytes) continue;
            if (!std::isfinite(job.cuda_ms) || job.cuda_ms < 0) continue;
            if (v2_ && job.copy_bytes > SIZE_MAX - saved) continue;
            rows += job.rows;
            saved += job.copy_bytes;
            saved_compute += job.cuda_ms;
            chosen.push_back(job.expert);
            const auto blocked = p.blocked.find(bucket(rows));
            if (blocked != p.blocked.end() && blocked->second) continue;
            const double input_rate = v2_ && p.input_bytes_ms > 0 ? p.input_bytes_ms : copy_bytes_per_ms;
            const double output_rate = v2_ && p.output_bytes_ms > 0 ? p.output_bytes_ms : copy_bytes_per_ms;
            const double input = double(std::min(rows, tokens)) * embedding * sizeof(float) / input_rate;
            const double upload = double(rows) * embedding * sizeof(float) / output_rate;
            const double service = (v2_ && p.seed_expert_ms > 0 ? p.seed_expert_ms : expert_ms) * chosen.size() +
                                   (v2_ && p.seed_row_ms > 0 ? std::max(row_ms, p.seed_row_ms) : row_ms) * rows;
            double host = v2_ ? input + service + input_delay_ms
                              : input + expert_ms * chosen.size() + row_ms * rows;
            const auto measured = p.costs.find(bucket(rows));
            // The fitted time of a job of this shape, its recent worst overrun and 5% on top, replaces both the
            // seeded model and the per-row samples once the pair has jobs of this size to fit (never while the
            // lane or the pair recovers from a stall: the bounded probe keeps its own rules).
            double fitted = 0, overrun = 0;
            bool by_fit = false;
            if (host_fit_ && v2_ && !lane_recovering_ && !p.recovery) {
                // (a size class without jobs yet borrows the class below, a quarter dearer: the first larger job)
                const int cls = delay_class(rows);
                for (int back = 0; back < 2 && !by_fit; ++back) {
                    const auto fit = p.fits.find(cls - back);
                    if (fit == p.fits.end() || !fit->second.predict((int) chosen.size(), rows, fitted)) continue;
                    if (back) fitted *= 1.25;
                    overrun = fit->second.under.upper();
                    by_fit = true;
                }
            }
            if (by_fit)
                host = input + fitted * 1.05 + overrun + input_delay_ms;
            else if (!lane_recovering_ && !p.recovery && measured != p.costs.end())
                host = std::max(host, measured->second.upper() * rows * 1.1 +
                                      (v2_ ? input + input_delay_ms : 0));
            // Per-job limits replace a whole-prompt exclusion only in v2. Unseen
            // pairs retain the 256-row probe; healthy long jobs still need a deadline.
            if (v2_ && host + upload > (long_request_ ? 250.0 : 500.0)) continue;
            const double copies = std::max(0.0, pending_copy_ms - double(saved) / copy_bytes_per_ms);
            const double compute = std::max(0.0, cuda_ms - saved_compute);
            // H2D weights and output uploads share the link. Include the output
            // behind both its production and preceding weight copies.
            const double finish = std::max(compute, std::max(copies, host) + upload);
            // A bounded probe may save less than five percent. Requiring the
            // steady-state margin before any observation can prevent learning
            // altogether when 256 rows cover only a few whole experts.
            const double margin = lane_recovering_ || p.recovery || measured == p.costs.end() ? 1.0 : .95;
            best.all = {int(chosen.size()), rows, compute, copies, host, upload, finish};
            if (finish < best.baseline_ms * margin && finish < best.predicted_ms) {
                best.experts = chosen;
                best.rows = rows;
                best.predicted_ms = finish;
                best.host_ms = host;
                best.chosen = best.all;
                best.fitted = by_fit ? 1 : 0;
                // The job is judged against the finish of its own plan (observe: ready and uploaded within 1.2x of
                // it), whichever model priced it.  The plan lets the lane run as long as the copies it leaves and
                // puts the upload of the lane's rows on top; judged against the copies alone - the rule for a plan
                // without a fit until round 16 - a job exactly on its plan was a miss whenever that upload came to a
                // fifth of the copies, and a miss halves the pair's row ceiling for the rest of the request: the
                // first turns after a start ran with the lane idle in up to half their layers.
                best.budget_ms = v2_ ? finish : std::max(compute, copies);
                best.saved_weight_bytes = saved;
            }
        }
        if (!best.experts.empty() && p.recovery) p.probe_used = true;
        if (!best.experts.empty() && lane_recovering_) lane_probe_used_ = true;
        return best;
    }
    void observe(int gu, int down, int rows, double ready_ms, double upload_ms, double budget_ms, bool succeeded,
                 double device_ms = -1, double job_ms = -1, double now_ms = -1, double input_ms = -1,
                 int tokens = 0, int experts = 0) {
        if (rows <= 0) return;
        ++request_stats_.observed_jobs;
        request_stats_.rows += rows;
        const double elapsed = job_ms < 0 ? ready_ms : job_ms;
        if (std::isfinite(elapsed)) request_stats_.max_job_ms = std::max(request_stats_.max_job_ms, elapsed);
        auto& p = pairs_[{gu, down}];
        const bool valid = succeeded && std::isfinite(ready_ms) && ready_ms >= 0 &&
                           std::isfinite(upload_ms) && upload_ms >= 0 && std::isfinite(budget_ms) && budget_ms >= 0;
        const bool miss = !valid || ready_ms + upload_ms > std::max(budget_ms * 1.2, budget_ms + 2.0);
        // A multi-second queue stall is not evidence that just this format is
        // slow. Profiling found 39 ms of GPU work returning after 12 seconds,
        // followed by another format waiting seconds on the same HIP queue.
        // Stop new HIP jobs for this request and cool down across requests.
        // Normal cost misses remain local to their quantization pair.
        const bool queue_stall = valid && severe_stall(job_ms < 0 ? ready_ms : job_ms, budget_ms, device_ms);
        if (queue_stall) {
            ++request_stats_.stalls;
            last_stall_ms_ = std::isfinite(now_ms) && now_ms >= 0 ? now_ms : -1;
            lane_blocked_ = lane_recovering_ = lane_probe_used_ = true;
            cooldown_requests_ = 1u << std::min(severe_stalls_, 3u);
            severe_stalls_ = std::min(severe_stalls_ + 1, 3u);
            healthy_jobs_ = 0;
            for (auto& [key, pair] : pairs_) {
                pair.validated_rows = 0;
                if (v2_) { pair.ceiling = 256; pair.healthy_rows = 0; }
                pair.recovery = pair.probe_used = true;
            }
        } else if (valid) {
            // The recovery probe has established that the lane completes work.
            // A normal cost miss below still blocks this format, but must not
            // keep every other format behind the one-probe lane restriction.
            lane_recovering_ = false;
        }
        if (miss && v2_ && valid && !queue_stall) {
            // A cost miss is not a broken lane. Retain a smaller previously
            // healthy batch, and prohibit regrowth above it until new evidence.
            p.ceiling = std::max(256, std::min(rows / 2, std::max(256, p.healthy_rows)));
            p.request_ceiling = std::min(p.request_ceiling, p.ceiling);
            p.validated_rows = std::min(p.validated_rows, p.ceiling);
            p.healthy_rows = std::min(p.healthy_rows, p.ceiling);
            p.blocked[bucket(rows)] = true;
            p.recovery = false;
            p.probe_used = false;
        } else if (miss) {
            p.blocked[bucket(rows)] = true;
            p.recovery = true;
            p.probe_used = true; // recovery resumes at the next request
            p.validated_rows = 0;
        } else {
            healthy_jobs_ = std::min(healthy_jobs_ + 1, 64u);
            if (healthy_jobs_ == 64) severe_stalls_ = 0;
            if (p.recovery) { p.costs.clear(); p.recovery = false; }
            p.validated_rows = std::max(p.validated_rows, std::min(rows, 1 << 28));
            if (v2_) {
                p.healthy_rows = std::max(p.healthy_rows, rows);
                p.ceiling = std::min(reserved_rows_, std::max(p.ceiling, std::min(rows, 16384) * 2));
            }
        }
        if (valid) {
            const double service = v2_ && std::isfinite(job_ms) && job_ms >= 0 ? job_ms : ready_ms;
            p.costs[bucket(rows)].add(service / rows);
            if (v2_ && std::isfinite(job_ms) && job_ms >= 0) {
                const double delay = std::max(0.0, ready_ms - job_ms - std::max(0.0, input_ms));
                p.input_delays.add(delay);
                if (tokens > 0) p.class_delays[delay_class(tokens)].add(delay);
                if (experts > 0 && !queue_stall) p.fits[delay_class(rows)].add(experts, rows, job_ms);
            }
        }
    }
};

} // namespace mantic::prefill
