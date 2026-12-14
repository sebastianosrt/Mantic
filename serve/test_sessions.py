"""Several requests at once: the gate admits as many as the engine keeps sessions, a multiplexed engine's lines reach
the request they belong to (a fake engine process that says `mux=4` and interleaves their lines), a stopped request
stops alone, and the service tracks every request in flight with its own record."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as S  # noqa: E402
from serve.engine import EngineDied, Generation  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.lifecycle import FifoGate  # noqa: E402
from serve.server import ByteTokenizer, ManticEngine, MockEngine, Service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The fake engine: `READY 4096 stop mux=4`; every `GEN <n> rid=<id> ...` starts a request that emits n tokens
# (100 * id + i), a step each every FAKE_STEP seconds, the requests' lines interleaved - each prefixed "@<id> ";
# `STOP <id>` ends that request at its next step (DONE ... cancel), a bare STOP all of them; FAKE_MODE=die exits in
# the middle of the first request.  A request's DONE says its own figures (generated, prompt 10 * id).
FAKE_MUX = r"""#!/usr/bin/env python3
import os, sys, threading, time
step = float(os.environ.get("FAKE_STEP", "0.01"))
mode = os.environ.get("FAKE_MODE", "")
out = threading.Lock()
def say(line):
    with out:
        sys.stdout.write(line + "\n"); sys.stdout.flush()
say("INFO engine=fake sessions=4")
say("READY 4096 stop mux=4")
stops, every = {}, threading.Event()
def run(rid, n):
    say(f"@{rid} CACHE kind=miss reason=cold matched=0 reused=0 fresh={10 * int(rid)} restore_ms=0.0")
    say(f"@{rid} PP {int(rid)} {10 * int(rid)} 1.0 100.0 0 0.0")
    for i in range(n):
        time.sleep(step)
        if stops[rid].is_set() or every.is_set():
            say(f"@{rid} DONE {i} {10 * int(rid)} 1.0 1.0 cancel 0 0 0")
            return
        if mode == "die" and i == 3:
            os._exit(3)
        say(f"@{rid} T {100 * int(rid) + i}")
    say(f"@{rid} DONE {n} {10 * int(rid)} 1.0 {float(n)} stop 0 0 {int(rid)}")
for line in sys.stdin:
    f = line.split()
    if not f:
        continue
    if f[0] == "QUIT":
        sys.exit(0)
    if f[0] == "STOP":
        if len(f) > 1:
            if f[1] in stops: stops[f[1]].set()
        else:
            every.set()
    if f[0] == "GEN":
        rid = next(x[4:] for x in f if x.startswith("rid="))
        stops[rid] = threading.Event()
        threading.Thread(target=run, args=(rid, int(f[1])), daemon=True).start()
"""


def wait_for(what, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if what():
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting")


class GateCapacity(unittest.TestCase):
    def test_requests_share_the_gate_up_to_its_capacity(self):
        gate = FifoGate(3)
        waiters = [gate.waiter() for _ in range(4)]
        self.assertEqual([w.acquire(timeout=0) for w in waiters], [True, True, True, False])
        self.assertTrue(gate.locked())
        gate.release()
        self.assertTrue(waiters[3].acquire(timeout=1))
        for _ in range(3):
            gate.release()
        self.assertFalse(gate.locked())
        with self.assertRaises(RuntimeError):
            gate.release()

    def test_the_whole_gate_waits_for_the_requests_and_goes_before_later_ones(self):
        gate = FifoGate(2)
        first = gate.waiter()
        self.assertTrue(first.acquire(timeout=0))
        got = []
        whole = threading.Thread(target=lambda: got.append(gate.acquire(timeout=5)))
        whole.start()
        wait_for(lambda: len(gate.pending) == 1)          # the reload waits behind the request in flight
        late = gate.waiter()
        self.assertFalse(late.acquire(timeout=0.05))     # a place is free, but the reload is first in line
        gate.release()
        whole.join(5)
        self.assertEqual(got, [True])
        self.assertFalse(late.acquire(timeout=0.05))     # nothing runs beside the whole gate's owner
        gate.release()
        self.assertTrue(late.acquire(timeout=1))
        gate.release()

    def test_a_waiter_that_gives_up_leaves_the_line(self):
        gate = FifoGate(1)
        self.assertTrue(gate.acquire(timeout=0))
        gone, next_one = gate.waiter(), gate.waiter()
        self.assertFalse(gone.acquire(timeout=0.01))
        gone.close()
        gate.release()
        self.assertTrue(next_one.acquire(timeout=1))

    def test_one_place_is_the_old_gate(self):
        gate = FifoGate()
        with gate:
            self.assertTrue(gate.locked())
            self.assertFalse(gate.waiter().acquire(timeout=0))
        self.assertFalse(gate.locked())


class MuxEngine(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="fake-mux-")
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.exe = self.tmp / "fake-mux"
        self.exe.write_text(FAKE_MUX)
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self.patch = mock.patch.object(S, "wait_gpu_release", lambda pid, timeout=60.0: None)
        self.patch.start()
        self.engines = []

    def tearDown(self):
        self.patch.stop()
        for e in self.engines:
            try:
                e.proc.kill()
            except OSError:
                pass
            e.proc.wait(timeout=5)
            e.close()

    def engine(self, **env):
        e = ManticEngine(str(self.exe), ["--glm-pack", str(self.tmp / "m" / "pack.txt")],
                         env={**os.environ, **{k: str(v) for k, v in env.items()}})
        self.engines.append(e)
        return e

    def test_the_ready_line_says_how_many_run_at_once(self):
        e = self.engine()
        self.assertEqual((e.max_context, e.can_stop, e.parallel), (4096, True, 4))

    def test_interleaved_requests_get_their_own_lines(self):
        e = self.engine()
        gens = [e.generate([1, 2, 3], 20 + k, {}, threading.Event()) for k in range(4)]
        self.assertTrue(all(isinstance(g, Generation) for g in gens))
        self.assertEqual(len({g.rid for g in gens}), 4)
        out = [[] for _ in gens]
        threads = [threading.Thread(target=lambda k=k: out[k].extend(t for t in gens[k] if t is not None))
                   for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        for k, g in enumerate(gens):
            rid = int(g.rid)
            self.assertEqual(out[k], [100 * rid + i for i in range(20 + k)])       # its tokens, none of another's
            self.assertEqual((g.last["generated"], g.last["prompt_tokens"], g.last["finish"], g.last["reused"]),
                             (20 + k, 10 * rid, "stop", rid))                       # its own DONE figures
            self.assertEqual(g.last["cache"]["fresh"], 10 * rid)                    # ... and its own cache report
            self.assertEqual(g.progress, (rid, 10 * rid))
        self.assertFalse(e._streams)                                                # nothing is left registered

    def test_a_line_is_parsed_into_its_own_record(self):
        # Two requests' threads parse their lines at the same moment: each parser returns what its line said, and
        # never a record another line is still filling (the engine's own attribute only keeps the last one heard).
        e = self.engine()
        a = e._parse_done("DONE 11 100 1.0 2.0 stop 1 2 90 5 6 7", {"reused": 90})
        b = e._parse_done("DONE 22 200 3.0 4.0 length 3 4 180 8 9 10", {"reused": 180})
        self.assertEqual((a["generated"], a["finish"], a["reused"], a["cache"]), (11, "stop", 90, {"reused": 90}))
        self.assertEqual((b["generated"], b["finish"], b["reused"], b["cache"]), (22, "length", 180, {"reused": 180}))
        self.assertIs(e.last, b)
        self.assertIsNot(a, b)
        pa, pb = e._parse_pp("PP 10 100 5.0 2000.0 4 0.5"), e._parse_pp("PP 20 200 6.0 3000.0 8 0.7")
        self.assertEqual((pa, pb), (((10, 100), 2000.0, 4, 0.5), ((20, 200), 3000.0, 8, 0.7)))
        self.assertIsNone(e._parse_pp("PP not a progress line"))
        ca, cb = e._parse_cache("CACHE kind=exact reused=5 fresh=1"), e._parse_cache("CACHE kind=miss reused=0 fresh=9")
        self.assertEqual((ca["kind"], ca["reused"], cb["kind"], cb["fresh"]), ("exact", 5, "miss", 9))
        self.assertIs(e.cache_info, cb)

    def test_a_stopped_request_stops_alone(self):
        e = self.engine(FAKE_STEP=0.02)
        stay, go = threading.Event(), threading.Event()
        kept, cut = e.generate([1], 30, {}, stay), e.generate([1], 30, {}, go)
        tokens = []
        reader = threading.Thread(target=lambda: tokens.extend(t for t in kept if t is not None))
        reader.start()
        got = []
        for t in cut:
            if t is None:
                continue
            got.append(t)
            if len(got) == 3:
                go.set()
        reader.join(20)
        self.assertEqual(len(tokens), 30)                       # the other request ran to its end
        self.assertEqual(kept.last["finish"], "stop")
        self.assertEqual(cut.last["finish"], "cancel")          # this one's DONE came back as a cancel
        self.assertLess(cut.last["generated"], 30)

    def test_the_engine_dying_ends_every_request(self):
        e = self.engine(FAKE_MODE="die")
        gens = [e.generate([1], 50, {}, threading.Event()) for _ in range(3)]
        errors = []

        def drain(g):
            try:
                for _ in g:
                    pass
            except EngineDied as err:
                errors.append(err)
        threads = [threading.Thread(target=drain, args=(g,)) for g in gens]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual(len(errors), 3)
        self.assertFalse(e.alive())


class ConcurrentService(unittest.TestCase):
    def service(self, parallel, delay=0.01, script="</think>\n\nok ok ok ok ok ok ok ok ok ok ok ok"):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, script, max_context=4096, delay_s=delay, parallel=parallel), tok,
                       ChatTemplate(ROOT / "serve/chat_template.jinja")), tok

    def test_four_requests_are_in_flight_together_and_a_fifth_waits(self):
        svc, tok = self.service(4)
        self.assertEqual(svc.fifo.capacity, 4)
        results, most = [], [0]

        def one(k):
            done = None
            for kind, v in svc.run(tok.encode(f"hi {k}"), False, None, 64, {}, threading.Event()):
                with svc.status_lock:
                    most[0] = max(most[0], len(svc.flights))
                if kind == "done":
                    done = v
            results.append(done)
        threads = [threading.Thread(target=one, args=(k,)) for k in range(5)]
        for t in threads:
            t.start()
        wait_for(lambda: len(svc.flights) == 4 and svc.status["queued"] == 1)
        self.assertTrue(svc.status["busy"])
        live = svc.metrics()["live"]
        self.assertEqual((live["in_flight"], live["capacity"], len(live["sessions"]), live["queued"]), (4, 4, 4, 1))
        self.assertEqual(svc.v1_status()["concurrency"], {"serving": 4, "requested": 4})
        for t in threads:
            t.join(30)
        self.assertEqual(most[0], 4)
        self.assertEqual([r["finish"] for r in results], ["stop"] * 5)
        self.assertEqual(len({r["completion_tokens"] for r in results}), 1)
        self.assertEqual((svc.flights, svc.status["busy"], svc.status["queued"], svc.status["phase"]),
                         ((), False, 0, "idle"))
        self.assertFalse(svc.fifo.locked())
        self.assertEqual(svc.totals["requests"], 5)

    def test_a_cancelled_request_leaves_the_others_running(self):
        svc, tok = self.service(4, delay=0.02)
        cancels = [threading.Event() for _ in range(3)]
        finishes = [None] * 3

        def one(k):
            for kind, v in svc.run(tok.encode("hi"), False, None, 64, {}, cancels[k]):
                if kind == "done":
                    finishes[k] = v["finish"]
        threads = [threading.Thread(target=one, args=(k,)) for k in range(3)]
        for t in threads:
            t.start()
        wait_for(lambda: len(svc.flights) == 3 and all(f.st.get("first_token") for f in svc.flights))
        cancels[1].set()
        for t in threads:
            t.join(30)
        self.assertEqual(finishes, ["stop", "cancel", "stop"])
        self.assertEqual(svc.flights, ())

    def test_the_status_shown_is_the_first_request_in_flight(self):
        svc, tok = self.service(2, delay=0.03)
        long_cancel = threading.Event()
        threads = [threading.Thread(target=lambda n=n, c=c: list(svc.run(tok.encode("x" * n), False, None, 64, {}, c)))
                   for n, c in ((40, long_cancel), (7, threading.Event()))]
        threads[0].start()
        wait_for(lambda: len(svc.flights) == 1)
        first = svc.flights[0]
        threads[1].start()
        wait_for(lambda: len(svc.flights) == 2)
        self.assertEqual(svc.status["prompt_tokens"], first.st["prompt_tokens"])      # the one that started first
        long_cancel.set()
        wait_for(lambda: len(svc.flights) == 1 and svc.flights[0] is not first)
        self.assertTrue(svc.status["busy"])
        self.assertEqual(svc.status["prompt_tokens"], svc.flights[0].st["prompt_tokens"])   # then the one still running
        for t in threads:
            t.join(30)
        self.assertFalse(svc.status["busy"])

    def test_a_dead_engine_is_started_once(self):
        # Four requests are admitted together and all find the engine dead: one of them starts it, the others wait
        # for that start (each starting its own would be four engines wanting one GPU).
        class Dead(MockEngine):
            up, restarts = False, 0

            def alive(self):
                return self.up

            def exit_code(self):
                return 3

            def restart(self):
                self.restarts += 1
                time.sleep(0.2)
                self.up = True

        tok = ByteTokenizer()
        engine = Dead(tok, "</think>\n\nok", max_context=4096, parallel=4)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        finishes = []

        def one():
            for kind, v in svc.run(tok.encode("hi"), False, None, 8, {}, threading.Event()):
                if kind == "done":
                    finishes.append(v["finish"])
        threads = [threading.Thread(target=one) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(engine.restarts, 1)
        self.assertEqual(len(finishes), 4)                 # every one of them ran on the engine that was started

    def test_an_engine_that_takes_one_request_keeps_the_queue(self):
        svc, tok = self.service(1)
        self.assertEqual(svc.fifo.capacity, 1)
        threads = [threading.Thread(target=lambda: list(svc.run(tok.encode("hi"), False, None, 64, {}, threading.Event())))
                   for _ in range(3)]
        seen = [0]
        for t in threads:
            t.start()
        end = time.monotonic() + 20
        while any(t.is_alive() for t in threads) and time.monotonic() < end:
            seen[0] = max(seen[0], len(svc.flights))
            time.sleep(0.002)
        for t in threads:
            t.join(30)
        self.assertEqual(seen[0], 1)


if __name__ == "__main__":
    unittest.main()
