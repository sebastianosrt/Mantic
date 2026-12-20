// Faults are injected at compile time through the real staging owner's Runtime.
#include "../src/core/engram_staging.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace {
struct Mock {
    using Stream = uintptr_t;
    using Event = uintptr_t;
    static inline int operation = 0, fail_at = 0, fail_sync = 0, signal_fd = -1;
    static inline uintptr_t next = 1;
    static inline Stream owned_copy = 0;
    static inline bool pending_copy = false, pending_compute = false, bad_release = false;
    static inline std::set<uintptr_t> live;
    static inline std::vector<Stream> drains;
    static void reset(int fail = 0) {
        operation = 0; fail_at = fail; fail_sync = 0; signal_fd = -1; next = 1;
        owned_copy = 0; pending_copy = pending_compute = bad_release = false; live.clear(); drains.clear();
    }
    static bool create(uintptr_t* p) {
        if (++operation == fail_at) return false;
        *p = next++; live.insert(*p); return true;
    }
    static bool create_stream(Stream* p) { const bool ok = create(p); if (ok) owned_copy = *p; return ok; }
    static bool create_event(Event* p) { return create(p); }
    static bool alloc(void** p) { uintptr_t h = 0; const bool ok = create(&h); *p = (void*) h; return ok; }
    static inline std::vector<size_t> sizes;   // what each allocation asked for, in order
    static bool alloc_host(void** p, size_t n) { sizes.push_back(n); return alloc(p); }
    static bool alloc_device(void** p, size_t n) { sizes.push_back(n); return alloc(p); }
    static bool synchronize(Stream s) {
        drains.push_back(s);
        if ((fail_sync == 1 && s == owned_copy) || (fail_sync == 2 && s != owned_copy)) return false;
        if (s == owned_copy) pending_copy = false;
        else { if (pending_copy) bad_release = true; pending_compute = false; }
        return true;
    }
    static void release(uintptr_t p) {
        if (signal_fd >= 0 && write(signal_fd, "F", 1) != 1) std::_Exit(9);
        if (pending_copy || pending_compute || live.erase(p) != 1) bad_release = true;
    }
    static void destroy_event(Event e) { release(e); }
    static void destroy_stream(Stream s) { release(s); }
    static void free_host(void* p) { release((uintptr_t) p); }
    static void free_device(void* p) { release((uintptr_t) p); }
    [[noreturn]] static void drain_failed(const char*) { std::_Exit(3); }
};
using Pipeline = mantic::core::engram_detail::Staging<Mock>;
void demand(bool condition, const char* why) { if (!condition) throw std::runtime_error(why); }
void failed_drain_child(int fail) {
    int fds[2]; demand(pipe(fds) == 0, "pipe failed");
    const pid_t child = fork(); demand(child >= 0, "fork failed");
    if (child == 0) {
        close(fds[0]); Mock::reset(); Mock::signal_fd = fds[1];
        { Pipeline p(1000); if (!p.open(144)) std::_Exit(7); Mock::pending_copy = Mock::pending_compute = true; Mock::fail_sync = fail; }
        std::_Exit(8); // a failed drain must not return or continue unwinding
    }
    close(fds[1]);
    char released = 0; const ssize_t n = read(fds[0], &released, 1); close(fds[0]);
    int status = 0; demand(waitpid(child, &status, 0) == child, "waitpid failed");
    demand(WIFEXITED(status) && WEXITSTATUS(status) == 3, "failed drain did not fail closed");
    demand(n == 0, "a resource was released after an unconfirmed drain");
}
}
int main() {
    try {
        // Stream + two slots * (five allocations + two events) = 15 fallible calls.
        for (int fail = 1; fail <= 15; ++fail) {
            Mock::reset(fail);
            { Pipeline p(1000); demand(!p.open(144), "injected allocation failure accepted"); }
            demand(Mock::live.empty() && !Mock::bad_release, "partial allocation leaked or released early");
        }
        // Model returns after first/second copy, ready event, decode, GEMM or done
        // event: buffers can still be live on either stream, including slot two.
        for (int stage = 0; stage < 9; ++stage) {
            Mock::reset();
            { Pipeline p(1000); demand(p.open(144), "open failed");
              demand(!p.open(144), "owner allowed duplicate setup");
              Mock::pending_copy = stage >= 1; Mock::pending_compute = stage >= 3;
              p.slot[0].busy = stage >= 5; p.slot[1].busy = stage >= 8;
            }
            demand(Mock::live.empty() && !Mock::bad_release, "early exit released in-flight buffers");
            demand(Mock::drains.size() == 2 && Mock::drains[0] == Mock::owned_copy && Mock::drains[1] == 1000,
                   "stream drain order did not preserve ready-event dependency");
        }
        failed_drain_child(1); failed_drain_child(2);
        // The slots hold the table's own raw rows: 144 bytes (IQ4_NL), 176 (Q5_K) or 210 (Q6_K), nothing wider, nothing else.
        for (int bytes : {144, 176, 210}) {
            Mock::reset(); Mock::sizes.clear();
            { Pipeline p(1000); demand(p.open(bytes) && p.opened && p.row_bytes == bytes, "open failed");
              const size_t rows = mantic::core::engram_detail::kStageRows;
              const std::vector<size_t> slot = {rows * (size_t) bytes, rows * sizeof(int), rows * (size_t) bytes,
                                                rows * sizeof(int), rows * 256 * sizeof(uint16_t)};
              std::vector<size_t> both = slot; both.insert(both.end(), slot.begin(), slot.end());
              demand(Mock::sizes == both, "a slot's buffers are not sized by the row");
              // One staging serves every read: a read that ends drains both streams, frees its slots and keeps
              // every buffer; the next read finds them as the first did.
              for (int read = 0; read < 3; ++read) {
                  Mock::drains.clear();
                  Mock::pending_copy = Mock::pending_compute = true; p.slot[0].busy = p.slot[1].busy = true;
                  const size_t live = Mock::live.size();
                  p.drain();
                  demand(Mock::drains.size() == 2 && Mock::drains[0] == Mock::owned_copy && Mock::drains[1] == 1000,
                         "a read's end did not drain copy, then compute");
                  demand(!p.slot[0].busy && !p.slot[1].busy && Mock::live.size() == live && !Mock::bad_release,
                         "a read's end released or kept busy what the next read uses");
              }
            }
            demand(Mock::live.empty() && !Mock::bad_release, "the staging leaked at its release");
        }
        for (int bytes : {0, -1, 211, 264}) {
            Mock::reset();
            { Pipeline p(1000); demand(!p.open(bytes) && !p.opened, "a row size no slot holds was accepted"); }
            demand(Mock::live.empty() && Mock::operation == 0, "a refused row size allocated");
        }
        std::puts("Engram staging: 15 allocation faults, 9 early exits, 2 failed drains, 2 row sizes reused, "
                  "4 refused passed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
