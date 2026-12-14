// CPU-only profiling lifecycle checks. No model, CUDA API, sleeps or real clock.
#include "program/request_profile.hpp"
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <sys/wait.h>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct FakeClock {
    using duration = std::chrono::milliseconds;
    using time_point = std::chrono::time_point<FakeClock>;
    static inline int64_t milliseconds = 0;
    static inline int calls = 0;
    static time_point now() { ++calls; return time_point(duration(milliseconds)); }
    static void advance(int64_t ms) { milliseconds += ms; }
};
using Profile = mantic::program::NativeRequestProfile<FakeClock>;
using Span = mantic::program::NativeRequestSpan<FakeClock>;
using Phase = mantic::program::NativeRequestPhase;

struct Temporary {
    char path[64] = "/tmp/mantic-native-profile-XXXXXX";
    Temporary() {
        const int fd = mkstemp(path);
        require(fd >= 0, "temporary file failed");
        close(fd);
    }
    ~Temporary() { unlink(path); }
};
std::string contents(const char* path) {
    std::ifstream file(path);
    return std::string(std::istreambuf_iterator<char>(file), {});
}
std::string summary(const std::string& log, unsigned request) {
    const std::string prefix = "{\"kind\":\"native_request\",\"native_request\":" + std::to_string(request) + ",";
    const auto start = log.find(prefix);
    require(start != std::string::npos, "missing native summary or counter advanced while disabled");
    return log.substr(start, log.find('\n', start) - start);
}
void contains(const std::string& text, const char* value) {
    require(text.find(value) != std::string::npos, value);
}
void early_error(const char* path) {
    Profile request(path, 4096, 262144, 32);
    Span prefill(&request, Phase::batch_prefill);
    FakeClock::advance(9);
    return; // actual callers' error returns must retain partial timing/outcome
}
void stdout_alias() {
    Temporary protocol;
    const pid_t child = fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
        FILE* destination = std::fopen(protocol.path, "a");
        if (!destination || dup2(fileno(destination), STDOUT_FILENO) < 0) std::_Exit(9);
        std::fclose(destination);
        const int before = FakeClock::calls;
        {
            Profile rejected(protocol.path, 4, 16, 1);
            if (rejected.enabled() || FakeClock::calls != before) std::_Exit(8);
        }
        std::fputs("T 42\n", stdout);
        std::fflush(stdout);
        std::_Exit(0);
    }
    int status = 0;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "protocol destination guard failed");
    require(contents(protocol.path) == "T 42\n", "profiling contaminated native stdout or closed it");
}
} // namespace

int main() {
    try {
        Temporary output;
        {
            Profile disabled(nullptr, 4096, 262144, 32);
            Span null_span(nullptr, Phase::reset), disabled_span(&disabled, Phase::batch_prefill);
            disabled.reused(12); disabled.generated(3); disabled.done(); disabled.complete("stop");
        }
        require(FakeClock::calls == 0 && contents(output.path).empty(), "disabled profile performed work");
        {
            Profile request(output.path, 4096, 262144, 32);
            require(request.enabled(), "profile destination refused");
            Span restore(&request, Phase::conversation_restore_reset);
            FakeClock::advance(2);
            { Span reset(&request, Phase::reset); FakeClock::advance(3); }
            FakeClock::advance(5);
            restore.finish(); restore.finish(); // inclusive parent, exactly once
            request.reused(128);
            { Span prefill(&request, Phase::batch_prefill); FakeClock::advance(20); }
            { Span final(&request, Phase::final_prompt_forward); FakeClock::advance(2); }
            request.generated(2);
            request.done();
            { Span after_done(&request, Phase::post_done); FakeClock::advance(7); }
            request.complete("length");
        }
        early_error(output.path);
        {
            Profile request(output.path, 4096, 262144, 32);
            FakeClock::advance(3); request.done(); request.complete("cancel");
        }
        try {
            Profile request(output.path, 4096, 262144, 32);
            Span snapshot(&request, Phase::snapshot_save);
            FakeClock::advance(4);
            throw std::runtime_error("injected caller failure");
        } catch (const std::runtime_error&) {}
        const int before = FakeClock::calls;
        {
            const std::string impossible = std::string(output.path) + "/not-a-directory";
            Profile unavailable(impossible.c_str(), 4096, 262144, 32);
            Span inactive(&unavailable, Phase::reset);
            require(!unavailable.enabled(), "failed destination stayed enabled");
        }
        require(FakeClock::calls == before, "failed destination read the clock");
        { Profile request(output.path, 4, 16, 1); request.done(); request.complete("stop"); }

        const auto log = contents(output.path);
        require(log.find("\"request\":") == std::string::npos, "native IDs leaked into prefill namespace");
        require(log.find("\"device\":") == std::string::npos, "host phases claimed a CUDA device");
        contains(log, "\"phase\":\"conversation_restore_reset\",\"calls\":1,\"wall_ms\":10.000000");
        contains(log, "\"phase\":\"reset\",\"calls\":1,\"wall_ms\":3.000000");
        contains(log, "\"phase\":\"batch_prefill\",\"calls\":1,\"wall_ms\":20.000000");
        contains(log, "\"phase\":\"post_done\",\"calls\":1,\"wall_ms\":7.000000");
        const auto complete = summary(log, 1);
        contains(complete, "\"reused\":128,\"generated\":2");
        contains(complete, "\"outcome\":\"complete\",\"finish\":\"length\"");
        contains(complete, "\"wall_ms\":39.000000,\"done_ms\":32.000000");
        contains(summary(log, 2), "\"outcome\":\"error\",\"finish\":\"error\",\"wall_ms\":9.000000,\"done_ms\":null");
        contains(summary(log, 3), "\"outcome\":\"cancel\",\"finish\":\"cancel\"");
        contains(summary(log, 4), "\"outcome\":\"error\",\"finish\":\"error\",\"wall_ms\":4.000000");
        contains(summary(log, 5), "\"outcome\":\"complete\",\"finish\":\"stop\"");
        stdout_alias();
        std::puts("native request profile: disabled/error/cancel/success/clock/protocol cases passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native request profile test: %s\n", e.what());
        return 1;
    }
}
