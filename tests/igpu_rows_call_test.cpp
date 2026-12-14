#include "igpu/rows_call.hpp"
#include <cassert>
#include <initializer_list>
#include <sys/wait.h>
#include <unistd.h>

namespace {
int calls = 0, status = 0;
int finish(mantic_igpu_rows_result* result) { ++calls; result->elapsed_ms = 2.5; return status; }
void unsafe_cleanup() { std::_Exit(77); }
struct Cleanup { ~Cleanup() { unsafe_cleanup(); } };
void fatal_case(int which) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        // Neither atexit nor ordinary destructor cleanup may run after a failed drain.
        std::atexit(unsafe_cleanup);
        Cleanup cleanup;
        status = which == 3 ? 1 : -2;
        {
            mantic::igpu::RowsCall call(which == 4 ? nullptr : finish);
            call.submitted(which == 0 ? -2 : 0);
            if (which != 2) call.drain(); // case 2: cancellation/early return drains in the destructor
        }
        std::_Exit(99);
    }
    int result = 0;
    assert(waitpid(pid, &result, 0) == pid);
    assert(WIFEXITED(result) && WEXITSTATUS(result) == 3);
}
}
int main() {
    for (int rejected : {1, -1}) {
        mantic::igpu::RowsCall call(finish);
        call.submitted(rejected);
        assert(!call.pending());
    }
    assert(calls == 0);
    { // cancellation/early return: scope exit drains exactly once
        mantic::igpu::RowsCall call(finish);
        call.submitted(0);
    }
    assert(calls == 1);
    for (int rc : {0, -1}) {
        status = rc;
        mantic::igpu::RowsCall call(finish);
        call.submitted(0);
        assert(call.drain() == rc && !call.pending());
        assert(call.result.elapsed_ms == 2.5);
        assert(call.drain() == 1);
    }
    assert(calls == 3);
    for (int which = 0; which < 5; ++which) fatal_case(which);
}
