import contextlib
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.check_ds41_lifecycle import Engine, parser, run, verify_igpu, require_requested_calibration
from tools import calibrate_ds41_prefill as cal


class Placement(unittest.TestCase):
    def test_requested_hip_lane_cannot_silently_fall_back(self):
        with self.assertRaisesRegex(RuntimeError, "fell back to cpu"):
            verify_igpu({"lane": "cpu"}, "/missing/library", set())

    def test_expected_library_must_be_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libmantic_igpu.so"
            library.write_bytes(b"test-library")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                verify_igpu({"lane": "igpu"}, library, set())
            self.assertIn(str(library), verify_igpu({"lane": "igpu"}, library, {str(library)}))

    def test_calibration_is_prepared_before_lifecycle_and_quality_spawn(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "fake.py"
            capture = root / "environment.json"
            fake.write_text('''import json, os, sys
with open(os.environ["CAPTURE"], "w") as f: json.dump(dict(os.environ), f)
with open(os.environ["MANTIC_PREFILL_STATS"], "a") as f:
    f.write(json.dumps(dict(kind="executor_setup", request=0, device=0, reserved_rows=16384,
        calibration_status="accepted", calibration_pairs=8)) + "\\n")
print("READY 262144 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"): break
''')
            config = {"exe": sys.executable, "args": [str(fake)], "cwd": str(root)}
            args = SimpleNamespace(ready_timeout=2, write_timeout=2, shutdown_timeout=2, cleanup_timeout=2)
            env = dict(os.environ, CAPTURE=str(capture), **{cal.CALIBRATION: "artifact.json"})
            record = {}
            def prepare(actual_config, actual_env, output):
                self.assertEqual(actual_config, config)
                self.assertEqual(actual_env[cal.CALIBRATION], "artifact.json")
                actual_env[cal.CALIBRATION] = str(output / "validated.table")
                actual_env[cal.IDENTITY_TOKEN] = "validated-token"
                return {"model_id": "current-model"}, {"accepted": True, "source_sha256": "artifact-hash", "pairs": 8}
            with patch.object(cal, "prepare_environment", side_effect=prepare) as validated:
                engine = Engine(config, env, root / "engine", 262144, args, record)
                try:
                    engine.ready()
                    require_requested_calibration(env, record)
                    engine.quit()
                finally:
                    engine.close()
            validated.assert_called_once()
            actual = json.loads(capture.read_text())
            self.assertEqual(actual[cal.IDENTITY_TOKEN], "validated-token")
            self.assertTrue(actual[cal.CALIBRATION].endswith("validated.table"))
            self.assertEqual(env[cal.CALIBRATION], "artifact.json")
            self.assertEqual(record["calibration_identity"], {"model_id": "current-model"})
            self.assertTrue(record["calibration"]["accepted"])
            self.assertEqual(record["calibration_native"]["setups"][0]["reserved_rows"], 16384)

FAKE = r'''
import json, os, queue, sys, threading, time
mode = os.getenv("FAKE_MODE", "")
context = int(sys.argv[sys.argv.index("--max-context") + 1])
commands = queue.Queue(); stopped = threading.Event(); phase = ""
def reader():
    for line in sys.stdin:
        line = line.strip()
        if line == "STOP":
            if mode != "ignore_stop" and not (mode == "ignore_decode_stop" and phase == "decode"): stopped.set()
        else: commands.put(line)
    commands.put(None)
threading.Thread(target=reader, daemon=True).start()
if mode == "no_ready": time.sleep(60)
print("READY %d stop" % (context + (1 if mode == "bad_ready" else 0)), flush=True)
snap = []; first_snapshot = []
request = 0
while True:
    line = commands.get()
    if line is None: break
    if line == "QUIT":
        if mode == "hang_quit": time.sleep(60)
        # The real detached input reader also needs stdin EOF.
        while commands.get() is not None: pass
        break
    fields = line.split()
    if fields[0] != "GEN": continue
    maximum = int(fields[1]); ids = list(map(int, fields[-1].split(',')))
    phase = "prefill" if len(ids) == 48 else "decode"
    if mode == "exit_during": os._Exit(23)
    if len(ids) + maximum + 8 > context and mode != "accept_overflow":
        print("ERR prompt + max_new + reserve exceeds the context", flush=True); continue
    stopped.clear(); request += 1
    cached = len(snap) if snap and len(snap) < len(ids) and ids[:len(snap)] == snap else 0
    if mode == "bad_reuse": cached = 0
    with open(os.environ["MANTIC_PREFILL_STATS"], "a") as stream:
        stream.write(json.dumps(dict(kind="experts", request=request, layer=0, position=0, tokens=len(ids)-1)) + "\n")
        stream.flush()
    # The 48-ID fixture is the long prefill request. Wait for verified STOP.
    if len(ids) == 48:
        limit = time.monotonic() + .3
        while not stopped.is_set() and time.monotonic() < limit: time.sleep(.005)
    if stopped.is_set():
        snap = first_snapshot if mode == "stale_cancel_cache" else []
        finish = "length" if mode == "bad_cancel" else "cancel"
        print("DONE 0 %d 1 0 %s 0 0 %d 0 0 0" % (len(ids), finish, cached), flush=True)
        continue
    print("PP %d %d 1 1 %d 0" % (len(ids), len(ids), cached), flush=True)
    snap = ids[:-1]
    if not first_snapshot: first_snapshot = snap[:]
    if mode == "hang_decode" and maximum == 16: time.sleep(60)
    output = 0
    # Never actually execute the huge intentionally-invalid budget.
    actual_maximum = min(maximum, 512)
    # a thinking budget (GEN keys think_budget / think_end): its close is the token after it - two tokens late with
    # FAKE_MODE=think_late, never with think_never
    keys = dict(f.split("=", 1) for f in fields[2:-1] if "=" in f)
    budget, end = int(keys.get("think_budget", 0)), int(keys.get("think_end", -1))
    close_at = -1 if budget <= 0 or mode == "think_never" else budget + (2 if mode == "think_late" else 0)
    while output < actual_maximum and not stopped.is_set():
        token = end if output == close_at else 7 + output + (request if mode == "vary_outputs" else 0)
        print("T %d" % token, flush=True); output += 1
        time.sleep(.02 if maximum == 16 else .001)
    finish = "cancel" if stopped.is_set() else "length"
    count = output + (1 if mode == "bad_accounting" else 0)
    print("DONE %d %d 1 1 %s 0 0 %d 0 0 0" % (count, len(ids), finish, cached), flush=True)
'''


class Lifecycle(unittest.TestCase):
    def exercise(self, mode="", boundary=False, strict=False, capacity=262144, think=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake.py"
            fake.write_text(textwrap.dedent(FAKE))
            config = root / "config.json"
            context = capacity if boundary else 128
            config.write_text(json.dumps({"exe": sys.executable, "args": [str(fake), "--max-context", str(context)],
                                          "env": {"FAKE_MODE": mode}, "cwd": str(root)}))
            prompts = root / "prompts.json"
            cases = [{"name": "base", "ids": list(range(2,18)), "tokens": 4},
                     {"name": "long", "ids": list(range(20,68)), "tokens": 4}]
            if boundary:
                cases.append({"name": "boundary", "ids": [2] * (context - 512 - 8), "tokens": 512})
            prompts.write_text(json.dumps({"cases": cases}))
            argv = ["--config", str(config), "--prompts", str(prompts), "--out", str(root / "out"),
                    "--base-case", "base", "--prefill-cancel-case", "long", "--extension-tokens", "4",
                    "--cancel-tokens", "16", "--ready-timeout", ".5", "--request-timeout", "1.5",
                    "--cancel-timeout", "1", "--shutdown-timeout", "1", "--cleanup-timeout", "1"]
            if boundary: argv += ["--boundary-case", "boundary"]
            if strict: argv += ["--require-identical-output"]
            if think: argv += ["--think-budget", "--think-budgets", "4,8", "--think-seeds", "2", "--think-end", "1000"]
            args = parser().parse_args(argv)
            failure = None
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
            except (RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
                failure = exc
            result = json.loads((args.out / "result.json").read_text())
            for process in result["processes"]:
                self.assertIsNotNone(process["exit_code"])
                self.assertIn("binary_sha256_after", process)
                with self.assertRaises(ProcessLookupError):
                    os.kill(process["pid"], 0)
            self.assertTrue((args.out / "process-0/stdout.log").is_file())
            self.assertTrue((args.out / "process-0/commands.log").is_file())
            self.assertTrue((args.out / "config.json").is_file())
            self.assertTrue((args.out / "prompts.json").is_file())
            return result, failure

    def test_a_thinking_budget_closes_the_reasoning_at_the_token_after_it(self):
        result, failure = self.exercise(think=True)
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        tally = result["think_budget"]
        self.assertEqual((tally["requests"], tally["conclusive"], tally["late"], tally["never"]), (4, 4, [], []))
        sent = [s for s in result["steps"] if s.get("name", "").startswith("think_budget_")]
        self.assertEqual([s["output_ids"][int(s["name"].split("_")[2])] for s in sent], [1000] * 4)

    def test_a_late_or_missing_close_fails_the_suite(self):
        for mode, field in (("think_late", "late"), ("think_never", "never")):
            with self.subTest(mode=mode):
                result, failure = self.exercise(mode, think=True)
                self.assertIsNotNone(failure)
                self.assertIn("thinking budget's close", str(failure))
                self.assertFalse(result["passed"])
                self.assertEqual(len(result["think_budget"][field]), 4)

    def test_all_lifecycle_contracts(self):
        result, failure = self.exercise()
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["processes"]), 2)
        self.assertTrue(all(p["quit_ok"] for p in result["processes"]))
        steps = {s.get("name"): s for s in result["steps"]}
        self.assertEqual(steps["repeat_prefix"]["cached_tokens"], 15)
        self.assertEqual(steps["extend_prefix"]["processed_tokens"], 5)
        self.assertEqual(steps["valid_after_prefill_stop"]["cached_tokens"], 0)
        self.assertEqual(steps["stop_prefill"]["output_tokens"], 0)
        self.assertEqual(steps["stop_prefill"]["stop_evidence"]["layer"], 0)
        self.assertGreaterEqual(steps["stop_decode"]["output_tokens"], 2)
        self.assertEqual(steps["valid_after_restart"]["cached_tokens"], 0)

    def test_output_variation_is_visible_and_not_a_lifecycle_failure(self):
        result, failure = self.exercise("vary_outputs")
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        self.assertIn("unverified", result["numerical_stability"])
        self.assertIn("differences observed", result["numerical_stability"])
        self.assertTrue(any(not c["identical"] for c in result["output_comparisons"]))
        self.assertEqual(len(result["output_comparisons"]), 4)

    def test_strict_identity_remains_available(self):
        result, failure = self.exercise("vary_outputs", strict=True)
        self.assertIsNotNone(failure)
        self.assertFalse(result["passed"])
        self.assertIn("strict output identity failed", result["error"])
        self.assertFalse(result["output_comparisons"][0]["identical"])

    def test_exact_boundary_is_optional_and_enforced(self):
        for capacity in (262144, 524288, 1048576):
            with self.subTest(capacity=capacity):
                result, failure = self.exercise(boundary=True, capacity=capacity)
                self.assertIsNone(failure)
                name = 'exact_256k' if capacity == 262144 else 'exact_context'
                boundary = next(s for s in result["steps"] if s.get("name") == name)
                self.assertEqual(boundary["prompt_tokens"] + boundary["output_tokens"] + 8, capacity)

    def test_inexact_boundary_is_rejected_before_spawning(self):
        for delta in (-1, 1):
            with self.subTest(delta=delta), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = root / 'config.json'
                config.write_text(json.dumps({'args': ['--max-context', '1048576']}))
                prompts = root / 'prompts.json'
                prompts.write_text(json.dumps({'cases': [
                    {'name': 'base', 'ids': [2] * 16, 'tokens': 4},
                    {'name': 'long', 'ids': [3] * 48, 'tokens': 4},
                    {'name': 'boundary', 'ids': [2] * (1048576 - 520 + delta), 'tokens': 512}]}))
                args = parser().parse_args(['--config', str(config), '--prompts', str(prompts),
                    '--out', str(root / 'out'), '--base-case', 'base', '--prefill-cancel-case', 'long',
                    '--extension-tokens', '4', '--boundary-case', 'boundary'])
                with patch('tools.check_ds41_lifecycle.Engine') as engine:
                    with self.assertRaises((RuntimeError, ValueError)):
                        run(args)
                    engine.assert_not_called()
                self.assertFalse((root / 'out').exists())

    def test_false_success_is_rejected_and_process_is_reaped(self):
        for mode in ["bad_ready", "accept_overflow", "bad_reuse", "bad_cancel", "bad_accounting", "ignore_stop", "ignore_decode_stop", "exit_during", "stale_cancel_cache"]:
            with self.subTest(mode=mode):
                result, failure = self.exercise(mode)
                self.assertIsNotNone(failure)
                self.assertFalse(result["passed"])
                self.assertIn("error", result)

    def test_deadlines_reap_only_the_spawned_process(self):
        for mode in ["no_ready", "hang_decode", "hang_quit"]:
            with self.subTest(mode=mode):
                result, failure = self.exercise(mode)
                self.assertIsInstance(failure, (TimeoutError, subprocess.TimeoutExpired))
                self.assertFalse(result["passed"])
                self.assertEqual(result["processes"][0]["cleanup_signal"], "terminate")


# An engine with sessions (READY ... mux=4): it keeps up to four conversations - a prompt is cached as far as the
# longest kept boundary it goes on from, whichever conversation that is in - and runs requests that carry rid=<n> at
# once, their lines prefixed "@<n> "; `STOP <n>` stops that one, a bare STOP all; fresh=1 forgets every conversation.
# A 48-id prompt waits for its STOP (the prefill cancellation), as the single-conversation fake does.
FAKE_SESSIONS = r'''
import json, os, sys, threading, time
mode = os.getenv("FAKE_MODE", "")
context = int(sys.argv[sys.argv.index("--max-context") + 1])
out = threading.Lock(); state = threading.Lock()
def say(rid, line):
    with out:
        sys.stdout.write(("@%s " % rid if rid else "") + line + "\n"); sys.stdout.flush()
kept = []          # conversations: each a list of boundaries (the prompts read so far, without their last token)
stops = {}; every = threading.Event(); request = [0]; running = [0]
long_prompt = int(os.getenv("FAKE_LONG", "48"))
# FAKE_MODE=pool: a request reserves its prompt and the first tokens of its answer (32,768, or the GEN key room=<n>)
# as the extent the engine's cache arena gives it (rounded up to 1,024 positions), and waits, in arrival order, while
# the requests in flight leave no room for that in the context.  An answer that outgrows its reservation asks for
# more (room=<n> at a time), waits while the others hold the context, and when all of them wait the one that started
# last ends.  FAKE_MODE=pool_whole: the engine before that - prompt + token limit reserved, nothing grows.
# FAKE_MODE=pool_err: the engine before either - a request the context has no room for is refused.
room = threading.Condition(); waiting = []; need_of = {}; order = {}; growing = set(); ended = set(); clock = [0]
def ext(n): return (max(n, 1) + 4 + 1023) // 1024 * 1024
def run(rid, maximum, ids, fresh, allowance):
    if not (mode.startswith("pool") and rid):
        return answer(rid, maximum, ids, fresh)
    reach = min(len(ids) + maximum + 8, context - 4)
    whole = mode in ("pool_whole", "pool_err")
    need = ext(reach if whole else min(len(ids) + min(maximum, allowance or 32768) + 8, reach))
    with room:
        waiting.append(rid)
        told = False
        while not (waiting[0] == rid and sum(need_of.values()) + need <= context and not (growing - ended)):
            if mode == "pool_err":
                waiting.remove(rid)
                say(rid, "ERR deepseek41: the context pool is full"); return
            if not told:
                say(rid, "NOTE a request waits for room in the context pool (%d of %d positions are reserved by the "
                         "requests in flight)" % (sum(need_of.values()), context))
                told = True
            room.wait(.01)
        waiting.pop(0); need_of[rid] = need; clock[0] += 1; order[rid] = clock[0]
        room.notify_all()
    def grow(produced):                # room for the next step; False: the answer ends here
        nxt = min(len(ids) + produced + 1 + 8, reach)
        told = False
        with room:
            while ext(nxt) > need_of[rid]:
                if rid in ended: return False
                others = sum(need_of.values()) - need_of[rid]
                want = next((w for w in (min(nxt + (allowance or 8192), reach), nxt) if others + ext(w) <= context), None)
                if want is not None:
                    need_of[rid] = ext(want)
                    break
                growing.add(rid)
                if all(r in growing for r in need_of):
                    last = max(need_of, key=order.get)
                    if last == rid: return False
                    ended.add(last); room.notify_all()
                if not told:
                    say(rid, "NOTE an answer waits for room in the context pool (%d of %d positions are reserved by "
                             "the requests in flight)" % (sum(need_of.values()), context))
                    told = True
                room.wait(.01)
            growing.discard(rid); room.notify_all()
        return True
    try:
        answer(rid, maximum, ids, fresh, None if whole else grow)
    finally:
        with room:
            for held in (need_of, order): held.pop(rid, None)
            growing.discard(rid); ended.discard(rid)
            room.notify_all()
# FAKE_MODE=park: the kept conversations' extents must fit the context - the least recently used leave for host
# memory ("parked": still found by a prompt that goes on with them, and brought back).  FAKE_MODE=park_drop: the
# engine before that - they are given up.
parked = []
def extent(conversation): return (max(map(len, conversation)) + 4 + 1023) // 1024 * 1024
# FAKE_MODE=elastic: the conversations' memory is mapped as they grow and goes back to the expert pool when they
# leave - the log says what the extents hold and what is mapped after every change.  FAKE_MODE=elastic_leak: an
# engine that never gives it back.
most = [0]
def memory():
    if not mode.startswith("elastic"): return
    positions = sum(map(extent, kept))
    mapped = -(-positions * 3200 // 1048576) + 2
    most[0] = max(most[0], mapped)
    if mode == "elastic_leak": mapped = most[0]
    sys.stderr.write("glm cache: 1 granules mapped, 0 unmapped (0.1 ms): the sequences' extents hold %d positions "
                     "(%d MB mapped), the expert pool's tail has %d of 31 slot rows\n"
                     % (positions, mapped, 31 - mapped // 20))
    sys.stderr.flush()
if mode.startswith("elastic"):
    sys.stderr.write("deepseek41: CUDA0 attention caches: addresses for 4 conversations of up to %d tokens (0.10 GB, KV "
                     "slots of ratio 2/2/2/1), backed by the expert pool's tail as they grow, 3200 bytes a token in "
                     "granules of 2 MB; 0.07 GB of state now\n" % context)
    sys.stderr.flush()
def answer(rid, maximum, ids, fresh, grow=None):
    stop = stops[rid]
    with state:
        if fresh & 1: kept.clear(); parked.clear()
        if fresh & 2:   # (park=1: every kept conversation leaves first - or, in the engine before parking, is lost)
            for victim in kept:
                if mode == "park":
                    parked.append(victim)
                    sys.stderr.write("glm cache: the conversation at %d is parked (1 MB of host memory, 0 ms)\n"
                                     % max(map(len, victim)))
            kept.clear(); sys.stderr.flush()
        request[0] += 1; number = request[0]
        running[0] += 1; company = running[0]
        best, home = 0, None
        for conversation in kept + parked:
            for b in conversation:
                if len(b) < len(ids) and ids[:len(b)] == b and len(b) > best: best, home = len(b), conversation
        if mode == "shared_cache" and rid: best = 0
    with open(os.environ["MANTIC_PREFILL_STATS"], "a") as stream:
        stream.write(json.dumps(dict(kind="experts", request=number, layer=0, position=0, tokens=len(ids)-1)) + "\n")
    if len(ids) == long_prompt:
        limit = time.monotonic() + .3
        while not (stop.is_set() or every.is_set()) and time.monotonic() < limit: time.sleep(.005)
    if stop.is_set() or every.is_set():
        with state: running[0] -= 1
        say(rid, "DONE 0 %d 1 0 cancel 0 0 %d 0 0 0" % (len(ids), best)); return
    say(rid, "PP %d %d 1 1 %d 0" % (len(ids), len(ids), best))
    with state:
        if home is None:
            if len(kept) >= 4 and mode not in ("park", "park_drop"):   # (those: the least recently used, below)
                kept.remove(min(kept, key=lambda c: max(map(len, c))))
            home = []; kept.append(home)
        # (the conversation goes on from that boundary: the longer ones belonged to the branch it leaves)
        home[:] = [b for b in home if len(b) <= best]
        if ids[:-1] not in home: home.append(ids[:-1])
        memory()
        if mode in ("park", "park_drop"):
            if any(c is home for c in parked):
                parked[:] = [c for c in parked if c is not home]
                sys.stderr.write("glm cache: the parked conversation at %d is back (1 MB, 0 ms)\n" % max(map(len, home)))
            else:
                kept[:] = [c for c in kept if c is not home]
            kept.append(home)                       # (the most recently used last)
            while (sum(map(extent, kept)) > context or len(kept) > 4) and len(kept) > 1:   # (four sessions)
                victim = kept.pop(0)
                if mode == "park":
                    parked.append(victim)
                    sys.stderr.write("glm cache: the conversation at %d is parked (1 MB of host memory, 0 ms)\n"
                                     % max(map(len, victim)))
                else:
                    sys.stderr.write("glm cache: the conversation at %d is given up\n" % max(map(len, victim)))
            sys.stderr.flush()
    produced = 0
    cap = maximum if mode.startswith("pool") else min(maximum, 512)
    while produced < cap and not (stop.is_set() or every.is_set()):
        if grow is not None and not grow(produced):
            say(rid, "NOTE the answer ends here: its conversation has no room left in the context pool")
            break
        say(rid, "T %d" % ((sum(ids) + produced) % 997 + (company if mode == "vary_together" and rid else 0)))
        produced += 1
        time.sleep(.004 if cap <= 512 else .0003)
    finish = "cancel" if stop.is_set() or every.is_set() else "length"
    with state: running[0] -= 1
    say(rid, "DONE %d %d 1 1 %s 0 0 %d 0 0 0" % (produced, len(ids), finish, best))
print("READY %d stop mux=4" % context, flush=True)
bare = None
for line in sys.stdin:
    fields = line.split()
    if not fields: continue
    if fields[0] == "QUIT": break
    if fields[0] == "STOP":
        if len(fields) > 1:
            if fields[1] in stops: stops[fields[1]].set()
        else:
            every.set()
        continue
    if fields[0] != "GEN": continue
    maximum = int(fields[1]); ids = list(map(int, fields[-1].split(",")))
    rid = next((f[4:] for f in fields if f.startswith("rid=")), "")
    if len(ids) + maximum + 8 > context:
        say(rid, "ERR prompt + max_new + reserve exceeds the context"); continue
    stops[rid] = threading.Event()
    if not rid:
        if bare is not None: bare.join()
        every.clear()
    allowance = next((int(f[5:]) for f in fields if f.startswith("room=")), 0)
    worker = threading.Thread(target=run, args=(rid, maximum, ids, ("fresh=1" in fields) + 2 * ("park=1" in fields),
                                                allowance))
    worker.start()
    if not rid: bare = worker
'''


class Sessions(unittest.TestCase):
    def exercise(self, mode="", strict=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake.py"
            fake.write_text(textwrap.dedent(FAKE_SESSIONS))
            config = root / "config.json"
            config.write_text(json.dumps({"exe": sys.executable, "args": [str(fake), "--max-context", "256"],
                                          "env": {"FAKE_MODE": mode}, "cwd": str(root)}))
            prompts = root / "prompts.json"
            prompts.write_text(json.dumps({"cases": [{"name": "base", "ids": list(range(2, 18)), "tokens": 4},
                                                     {"name": "long", "ids": list(range(20, 68)), "tokens": 4}]}))
            argv = ["--config", str(config), "--prompts", str(prompts), "--out", str(root / "out"),
                    "--base-case", "base", "--prefill-cancel-case", "long", "--extension-tokens", "4",
                    "--cancel-tokens", "24", "--ready-timeout", "2", "--request-timeout", "5",
                    "--cancel-timeout", "2", "--shutdown-timeout", "2", "--cleanup-timeout", "2",
                    "--sessions", "--side-requests", "--side-tokens", "12"]
            if strict: argv += ["--require-identical-output"]
            args = parser().parse_args(argv)
            failure = None
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
            except (RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
                failure = exc
            return json.loads((args.out / "result.json").read_text()), failure

    def test_conversations_in_flight_together_keep_their_caches_and_answers(self):
        result, failure = self.exercise()
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        self.assertEqual(result["processes"][0]["sessions"], 4)
        steps = {s.get("name"): s for s in result["steps"]}
        # the conversation survives the other prompt: an engine with sessions keeps even a short one
        self.assertEqual(steps["valid_after_prefill_stop"]["cached_tokens"], 15)
        self.assertEqual(steps["turn_after_side"]["cached_tokens"], 15)
        for i in range(4):
            self.assertEqual(steps[f"session_first_{i}"]["cached_tokens"], 0)             # read once, together
            self.assertEqual(steps[f"session_together_{i}"]["cached_tokens"], 15)         # then from its own cache
            self.assertEqual(steps[f"session_together_{i}"]["output_ids"], steps[f"session_alone_{i}"]["output_ids"])
            self.assertEqual(steps[f"session_turn_first_{i}"]["cached_tokens"], 15)
            self.assertEqual(steps[f"session_together_turn_{i}"]["cached_tokens"], 19)
            self.assertEqual(steps[f"session_together_turn_{i}"]["output_ids"],
                             steps[f"session_alone_turn_{i}"]["output_ids"])
            self.assertTrue(steps[f"session_together_turn_{i}"]["together"])
        for i in range(2):   # the strict pair: beside one other request, beside all of them
            self.assertEqual(steps[f"session_beside_one_{i}"]["output_ids"], steps[f"session_beside_all_{i}"]["output_ids"])
            self.assertEqual(steps[f"session_beside_all_{i}"]["cached_tokens"], 15)
        self.assertEqual(steps["session_beside_stop_0"]["finish"], "cancel")
        self.assertLess(steps["session_beside_stop_0"]["output_tokens"], 24)
        for i in range(1, 4):
            self.assertEqual((steps[f"session_beside_stop_{i}"]["finish"], steps[f"session_beside_stop_{i}"]["output_tokens"]),
                             ("length", 24))
        self.assertGreaterEqual(steps["session_after_stop"]["cached_tokens"], 15)
        self.assertTrue(all(c["identical"] for c in result["output_comparisons"]))
        strict = [(c["reference"], c["observed"]) for c in result["output_comparisons"] if c["strict"]]
        for i in range(2):
            self.assertIn((f"session_beside_one_{i}", f"session_beside_all_{i}"), strict)
            self.assertIn((f"session_turn_beside_one_{i}", f"session_turn_beside_all_{i}"), strict)
            self.assertNotIn((f"session_turn_beside_one_{i}", f"session_together_turn_{i}"), strict)
            self.assertEqual(steps[f"session_turn_beside_one_{i}"]["cached_tokens"], 19)
            self.assertEqual(steps[f"session_turn_beside_all_{i}"]["cached_tokens"], 19)

    def test_a_conversation_that_loses_its_cache_beside_others_fails_the_suite(self):
        result, failure = self.exercise("shared_cache")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("cached 0, expected 15", str(failure))
        self.assertFalse(result["passed"])

    def test_answers_that_differ_beside_others_are_reported(self):
        result, failure = self.exercise("vary_together")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("strict output identity failed", str(failure))
        result, failure = self.exercise("vary_together", strict=False)
        self.assertIsNone(failure)
        self.assertTrue(any(not c["identical"] for c in result["output_comparisons"]))

    def pool(self, mode, suite="--pool-wait"):
        # a context of 8,192: the suite's prompts are 3,048 tokens, a request reserves 4,096 positions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake.py"
            fake.write_text(textwrap.dedent(FAKE_SESSIONS))
            config = root / "config.json"
            config.write_text(json.dumps({"exe": sys.executable, "args": [str(fake), "--max-context", "8192"],
                                          "env": {"FAKE_MODE": mode, "FAKE_LONG": "3100"}, "cwd": str(root)}))
            prompts = root / "prompts.json"
            prompts.write_text(json.dumps({"cases": [{"name": "base", "ids": list(range(2, 18)), "tokens": 4},
                                                     {"name": "long", "ids": list(range(20, 3120)), "tokens": 4}]}))
            args = parser().parse_args([
                "--config", str(config), "--prompts", str(prompts), "--out", str(root / "out"),
                "--base-case", "base", "--prefill-cancel-case", "long", "--extension-tokens", "4",
                "--cancel-tokens", "24", "--ready-timeout", "2", "--request-timeout", "60", "--cancel-timeout", "2",
                "--shutdown-timeout", "2", "--cleanup-timeout", "2", suite])
            failure = None
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
            except (RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
                failure = exc
            return json.loads((args.out / "result.json").read_text()), failure

    def test_requests_that_reserve_more_than_the_pool_wait_for_room(self):
        result, failure = self.pool("pool")
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        self.assertEqual((result["pool_wait"]["pool"], result["pool_wait"]["prompt_tokens"]), (8192, 3048))
        self.assertEqual(result["pool_wait"]["waited"], [False, False, True, True])
        steps = {s.get("name"): s for s in result["steps"]}
        for k in range(4):                                   # every one of them answered in full
            step = steps[f"pool_wait_{k}"]
            self.assertEqual((step["finish"], step["output_tokens"], step["cached_tokens"]), ("length", 24, 0))
        self.assertIn("waits for room", steps["pool_wait_2"]["notes"][0])
        # requests that ask for the whole context and write 24 tokens ran together
        self.assertTrue(result["pool_wait"]["asked_together"])
        for k in range(4):
            self.assertEqual((steps[f"pool_ask_{k}"]["finish"], steps[f"pool_ask_{k}"].get("notes")), ("cancel", None))
        # an answer that outgrew its reservation waited for the other's end and then reached its limit
        self.assertEqual(result["pool_wait"]["grow_waited"], [True, False])
        self.assertEqual(result["pool_wait"]["grow_tokens"], [2560, 2400])
        # two of them with the pool to themselves: the one that started last ended for room, the first went on
        first, last = result["pool_wait"]["stuck_tokens"]
        self.assertEqual(first, 2560)
        self.assertTrue(1024 < last < 2560)
        self.assertIn("no room left", " ".join(steps["pool_stuck_1"]["notes"]))

    def test_an_engine_that_reserves_the_whole_answer_fails_the_suite(self):
        result, failure = self.pool("pool_whole")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("should run together", str(failure))
        self.assertFalse(result["passed"])

    def test_an_engine_that_refuses_them_fails_the_suite(self):
        result, failure = self.pool("pool_err")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("the context pool is full", str(failure))
        self.assertFalse(result["passed"])
        result, failure = self.pool("")                      # (an engine that lets them all run: nobody waited)
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("the others wait for room", str(failure))

    def test_a_conversation_that_left_the_pool_comes_back_with_its_cache(self):
        result, failure = self.pool("park", "--parking")
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        self.assertEqual((result["parking"]["pool"], result["parking"]["prompt_tokens"]), (8192, 3048))
        self.assertGreaterEqual(result["parking"]["parked"], 3)
        self.assertGreaterEqual(result["parking"]["back"], 3)
        steps = {s.get("name"): s for s in result["steps"]}
        for k in range(2):                                   # its next turn reads only what is new
            self.assertEqual(steps[f"park_back_{k}"]["cached_tokens"], 3047)
        self.assertEqual(steps["park_trip_turn"]["cached_tokens"], 3047)   # (a fifth conversation took its session)
        # two more engines with the same two requests: in the second the turn sends the conversation out and back
        self.assertEqual(steps["park_exact_turn_2"]["cached_tokens"], 3047)
        self.assertEqual(steps["park_exact_turn_3"]["cached_tokens"], 3047)
        pair = [c for c in result["output_comparisons"] if c["observed"] == "park_exact_turn_3"]
        self.assertEqual([(c["reference"], c["identical"], c["strict"]) for c in pair],
                         [("park_exact_turn_2", True, True)])
        self.assertEqual(len(result["processes"]), 4)

    def test_an_engine_that_gives_it_up_fails_the_suite(self):
        result, failure = self.pool("park_drop", "--parking")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("cached 0, expected 3047", str(failure))
        self.assertFalse(result["passed"])

    def test_the_memory_mapped_follows_what_the_conversations_hold(self):
        result, failure = self.pool("elastic", "--elastic")
        self.assertIsNone(failure)
        self.assertTrue(result["passed"])
        memory = result["memory"]
        self.assertEqual((memory["prompt_tokens"], memory["bytes_a_token"], memory["granule_mb"]), (3099, 3200, 2))
        # four conversations of 3,099 tokens: an extent of 4,096 positions each, 12.5 MB - and nothing of it when they left
        self.assertEqual([g["positions"] for g in memory["grown"]], [5120, 9216, 13312, 16384])
        self.assertEqual(memory["back"], memory["cold"])
        self.assertLess(memory["grown"][-1]["rows"], memory["cold"]["rows"])
        steps = {s.get("name"): s for s in result["steps"]}
        for k in range(4):                                   # a turn on each reads only what is new
            self.assertEqual(steps[f"memory_turn_{k}"]["cached_tokens"], 3098)

    def test_an_engine_that_keeps_the_memory_fails_the_suite(self):
        result, failure = self.pool("elastic_leak", "--elastic")
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("did not go back to the expert pool", str(failure))
        self.assertFalse(result["passed"])
        result, failure = self.pool("", "--elastic")         # (an engine that reserves it at its load: no such lines)
        self.assertIsInstance(failure, RuntimeError)
        self.assertIn("do not say what a token of a conversation takes", str(failure))


if __name__ == "__main__":
    unittest.main()
