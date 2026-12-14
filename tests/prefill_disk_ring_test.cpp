#include "prefill/disk_ring.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

template<class Predicate> void wait_for(Predicate ready) {
    const auto end = std::chrono::steady_clock::now() + 3s;
    while (!ready()) {
        assert(std::chrono::steady_clock::now() < end && "landing ring made no progress");
        std::this_thread::yield();
    }
}

// Model real disk producers: data can arrive out of order, while the consumer
// observes a contiguous completion frontier and may skip predicted experts.
struct Ring {
    explicit Ring(int count) : slots(count), data(count), sequence(count, -1) {}
    int slots;
    std::vector<std::atomic<int>> data;
    std::vector<int> sequence;
    std::atomic<int> landed{0}, copied{0};
    std::mutex mu;
    bool ready(int k) const {
        return mantic::prefill::disk_slot_ready(k, slots, landed.load(std::memory_order_acquire),
                                                copied.load(std::memory_order_acquire));
    }
    void publish(int k) {
        data[k % slots].store(k);
        std::lock_guard<std::mutex> lock(mu);
        sequence[k % slots] = k;
        int next = landed.load(std::memory_order_relaxed);
        while (sequence[next % slots] == next) ++next;
        landed.store(next, std::memory_order_release);
    }
};

static void skipped_prediction_with_slow_read() {
    Ring ring(2);
    std::promise<void> started, release;
    auto delayed = release.get_future();
    std::thread first([&] {
        assert(ring.ready(0));
        started.set_value();
        delayed.wait();
        ring.publish(0);
    });
    started.get_future().wait();
    ring.publish(1);                    // later read completes before the first
    ring.copied.store(2);                // consumer skips both predicted experts
    std::promise<bool> initial_probe;
    std::thread wrapped([&] {
        initial_probe.set_value(ring.ready(2));
        wait_for([&] { return ring.ready(2); });
        ring.publish(2);
    });
    // The old copied-only guard starts this read, overwriting the completion
    // marker/data still owned by read zero. The frontier then stalls at two.
    assert(!initial_probe.get_future().get());
    release.set_value();
    first.join();
    wrapped.join();
    assert(ring.landed.load() == 3);
    assert(ring.data[0].load() == 2);
}

static void pending_copy_keeps_its_slot() {
    Ring ring(2);
    ring.publish(0);
    ring.publish(1);
    std::promise<bool> initial_probe;
    std::thread wrapped([&] {
        initial_probe.set_value(ring.ready(2));
        wait_for([&] { return ring.ready(2); });
        ring.publish(2);
    });
    assert(!initial_probe.get_future().get());
    assert(ring.data[0].load() == 0);       // the consumer's copy still reads zero
    ring.copied.store(1, std::memory_order_release);
    wrapped.join();
    assert(ring.landed.load() == 3 && ring.data[0].load() == 2);
}

static void wrap_with_skipped_predictions(int slots, int readers) {
    constexpr int count = 2048;
    Ring ring(slots);
    std::atomic<int> next{0};
    std::vector<std::thread> producers;
    for (int i = 0; i < readers; ++i) producers.emplace_back([&] {
        for (int k; (k = next.fetch_add(1)) < count;) {
            wait_for([&] { return ring.ready(k); });
            for (int n = 0; n < (k % 7 == 0 ? 64 : 0); ++n) std::this_thread::yield();
            ring.publish(k);
        }
    });
    for (int wanted = 0; wanted < count; wanted += 1 + wanted % 5) {
        ring.copied.store(wanted, std::memory_order_release);
        wait_for([&] { return ring.landed.load(std::memory_order_acquire) > wanted; });
        assert(ring.data[wanted % slots].load() == wanted);
        ring.copied.store(wanted + 1, std::memory_order_release);
    }
    ring.copied.store(count, std::memory_order_release);
    wait_for([&] { return ring.landed.load(std::memory_order_acquire) == count; });
    for (auto& producer : producers) producer.join();
}

int main() {
    skipped_prediction_with_slow_read();
    pending_copy_keeps_its_slot();
    for (int slots : {1, 2, 3, 8, 96})
        for (int readers : {1, 2, 8}) wrap_with_skipped_predictions(slots, readers);
}
