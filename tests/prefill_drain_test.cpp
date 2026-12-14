// CPU-only fault injection through the production guard's compile-time adapter.
#include "../src/core/prefill_drain.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {
void demand(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
int trace_fd = -1;
void trace(char value) {
    if (trace_fd >= 0 && write(trace_fd, &value, 1) != 1) std::_Exit(9);
}
void exit_cleanup() { trace('A'); }
struct Owner {
    ~Owner() { trace('U'); }
};
struct Runtime {
    using Stream = int;
    static inline int operation = 0, fail_at = 0;
    static int set_device(int device) {
        if (device != 7) std::_Exit(8);
        trace('D');
        return ++operation == fail_at ? 19 : 0;
    }
    static int synchronize(Stream stream) {
        trace(stream == 1 ? 'C' : stream == 2 ? 'P' : stream == 3 ? 'T' : '0');
        return ++operation == fail_at ? 23 : 0;
    }
    static const char* error_string(int status) { return status == 19 ? "injected device failure" : "injected stream failure"; }
};
using Guard = mantic::core::prefill_detail::DrainGuard<Runtime>;

std::string read_all(int fd) {
    std::string out;
    char buffer[512];
    for (;;) {
        const ssize_t n = read(fd, buffer, sizeof buffer);
        if (n > 0) out.append(buffer, (size_t) n);
        else if (n == 0) break;
        else if (errno != EINTR) throw std::runtime_error("pipe read failed");
    }
    close(fd);
    return out;
}

void subprocess_case(bool destroy, int fail_at) {
    int events[2], diagnostic[2];
    demand(pipe(events) == 0 && pipe(diagnostic) == 0, "pipe failed");
    const pid_t child = fork();
    demand(child >= 0, "fork failed");
    if (child == 0) {
        alarm(5);
        close(events[0]); close(diagnostic[0]);
        if (dup2(diagnostic[1], STDERR_FILENO) < 0) std::_Exit(9);
        close(diagnostic[1]);
        trace_fd = events[1];
        Runtime::operation = 0; Runtime::fail_at = fail_at;
        if (std::atexit(exit_cleanup) != 0) std::_Exit(9);
        {
            Owner owner;
            const Guard guard(7, destroy ? "destroy" : "return");
            guard.stream(1, "compute stream drain");
            guard.stream(2, "copy stream drain");
            guard.stream(3, "transfer stream drain");
            trace('R'); // caller may now publish slots, reset state, or release resources
        }
        std::exit(0);
    }
    close(events[1]); close(diagnostic[1]);
    const auto events_seen = read_all(events[0]);
    const auto error = read_all(diagnostic[0]);
    int status = 0;
    demand(waitpid(child, &status, 0) == child && WIFEXITED(status), "child failed or timed out");
    if (fail_at == 0) {
        demand(WEXITSTATUS(status) == 0, "successful drain did not return normally");
        demand(events_seen == "DCPTRUA", "successful drain reordered cleanup");
        demand(error.empty(), "successful drain emitted an error");
    } else {
        demand(WEXITSTATUS(status) == 3, "failed drain did not exit 3");
        demand(events_seen == std::string("DCPT").substr(0, (size_t) fail_at),
               "failed drain continued, released ownership, or unwound destructors");
        demand(error.find(destroy ? "CUDA7 destroy" : "CUDA7 return") != std::string::npos,
               "fatal diagnostic omitted device or phase");
        const char* operation[] = {"", "select device", "compute stream drain", "copy stream drain", "transfer stream drain"};
        demand(error.find(operation[fail_at]) != std::string::npos, "fatal diagnostic omitted failed operation");
        demand(error.find("injected") != std::string::npos && error.find("exit 3") != std::string::npos,
               "fatal diagnostic omitted error or recovery action");
    }
}
} // namespace

int main() {
    try {
        // Successful return leaves normal cancellation recovery to the caller.
        // A failure never reaches that boundary or any automatic/atexit owner.
        for (int fail = 0; fail <= 4; ++fail) subprocess_case(false, fail);
        for (int fail = 0; fail <= 4; ++fail) subprocess_case(true, fail);
        Runtime::operation = Runtime::fail_at = 0;
        { const Guard guard(7, "partial setup"); }
        demand(Runtime::operation == 1, "empty setup did not validate device selection");
        // CUDA's default stream is a real stream: the guard must not skip null.
        { const Guard guard(7, "default stream"); guard.stream(0, "default stream drain"); }
        demand(Runtime::operation == 3, "default stream was silently skipped");
        std::puts("Prefill drain: 8 fatal faults, 2 successful lifecycles, partial setup and default stream passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
