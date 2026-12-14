#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mantic::prefill {

// One reservation at a time, with a persistent worker. The owner must keep all
// borrowed inputs alive until collect(). A Lease enforces this on early returns.
template<class Result> class AsyncJob {
    std::mutex mutex_;
    std::condition_variable wake_;
    std::thread thread_;
    std::function<Result()> work_;
    Result result_{};
    std::exception_ptr error_;
    bool active_ = false, ready_ = false, stop_ = false;

    void loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || bool(work_); });
            if (!work_) return;
            auto work = std::move(work_);
            lock.unlock();
            Result result{};
            std::exception_ptr error;
            try { result = work(); } catch (...) { error = std::current_exception(); }
            // Release captured resources before publishing the completion.
            work = {};
            lock.lock();
            result_ = std::move(result);
            error_ = error;
            ready_ = true;
            wake_.notify_all();
        }
    }
public:
    AsyncJob() = default;
    AsyncJob(const AsyncJob&) = delete;
    AsyncJob& operator=(const AsyncJob&) = delete;
    ~AsyncJob() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    void submit(std::function<Result()> work) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || !work) throw std::logic_error("invalid prefill worker reservation");
        if (!thread_.joinable()) thread_ = std::thread([this] { loop(); });
        work_ = std::move(work);
        active_ = true;
        ready_ = false;
        error_ = {};
        wake_.notify_all();
    }
    bool ready() {
        std::lock_guard<std::mutex> lock(mutex_);
        return active_ && ready_;
    }
    Result collect() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!active_) throw std::logic_error("prefill worker has no reservation");
        wake_.wait(lock, [&] { return ready_; });
        active_ = ready_ = false;
        if (error_) std::rethrow_exception(std::exchange(error_, {}));
        return std::move(result_);
    }

    class Lease {
        AsyncJob* owner_ = nullptr;
    public:
        explicit Lease(AsyncJob& owner) : owner_(&owner) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            // Worker functions must drain device work before throwing. Errors
            // are reported by explicit collect; unwinding still waits for them.
            if (owner_) try { owner_->collect(); } catch (...) {}
        }
        Result collect() {
            auto* owner = std::exchange(owner_, nullptr);
            return owner->collect();
        }
    };
};

} // namespace mantic::prefill
