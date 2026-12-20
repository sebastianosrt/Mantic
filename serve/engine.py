"""Native process protocol, supervision and cancellation; extracted from Abyss."""
from __future__ import annotations

import collections
import itertools
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Protocol

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # support direct script and module execution

def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD)."""
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[mantic] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[mantic] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


CONTEXT_MIN = 4096          # the dashboard's Context size: the smallest it offers ...
CONTEXT_FALLBACK_MAX = 262144   # ... and the largest when the model file does not say what it was trained for
# the engine log's lines a report carries (abyss.py's --report reads the same ones)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm prefill: \d|ERR|error|"
                          r"failed|out of memory|WARNING", re.I)
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `mantic --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 parallel: int = 1):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        self.parallel = parallel              # the requests it takes at once (the service admits that many)
        endings = (IM_END, "<｜end▁of▁sentence｜>", "<|endoftext|>", "<|user|>", "<|observation|>")
        end = next((ids for marker in endings if len(ids := tokenizer.encode(marker, parse_special=True)) == 1), [])
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel):
        self.last_prompt = list(ids)
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


# CUDA errors after which the context is unusable: every later launch fails the same way, so an ERR with one of
# these means the engine is as good as dead (2026-10-19: a DeepSeek V4.1 chat's 16,385th token -> "an illegal memory
# access was encountered", then 125 answers of 0 tokens until the server was restarted by hand)
CUDA_CONTEXT_LOST = ("illegal memory access", "unspecified launch failure", "illegal instruction", "misaligned address",
                     "invalid address space", "invalid program counter", "launch timeout", "device-side assert",
                     "uncorrectable ecc", "hardware stack error", "context is destroyed", "invalid pc")


def cuda_context_lost(message: str) -> bool:
    """Whether an engine's ERR line names a CUDA error that ends its context (the process stays up, useless)."""
    m = message.lower()
    return any(k in m for k in CUDA_CONTEXT_LOST)


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# A FROZEN engine (Strata #1317).  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  MANTIC_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MANTIC_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()


def env_seconds(name: str, default: float) -> float:
    """A wait in seconds from the environment (0 = no limit); the default when unset or not a number."""
    try:
        return max(0.0, float(os.environ.get(name) or default))
    except ValueError:
        return float(default)


def readline_within(proc, timeout: float, what: str) -> str:
    """One line of proc's stdout within `timeout` seconds (0: no limit).  Past it the process is killed - the reader
    thread then ends on its EOF - and a TimeoutError names `what`, so a request waiting on it gets an error instead of
    holding the service forever."""
    if timeout <= 0:
        return proc.stdout.readline()
    box: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: box.put(proc.stdout.readline()), daemon=True).start()
    try:
        return box.get(timeout=timeout)
    except queue.Empty:
        try:
            proc.kill()
        except OSError:
            pass
        raise TimeoutError(f"{what} within {timeout:.0f} s") from None
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls (the GLM service threads sleep 2 ms at a time when quiet); work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
TIER_SERIES = ("tok_s", "ms_tok", "vram_hit", "ram_fetch", "disk", "promo")   # /metrics tiers.history: these first
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


# What the engine's start is doing, for GET /health while it loads (the port is bound before the engine starts, so
# Abyss Terminal on another PC sees "loading" and how far, not a refused connection): narrate_start fills it from the
# engine log, ManticEngine.__init__ resets it (a restart too - a context reload shows the same under "reloading").
LOADING = {"stage": None, "text": None, "pct": None, "done_gb": None, "total_gb": None, "started": None, "parts": {}}
LOAD_STAGES = ("weights", "experts", "loaded", "warming", "up")
WARMING_LINE = re.compile(r"glm fast: (\S+?)(\d+) warming the expert tiers \d+% \(([\d.]+) of ([\d.]+) GB")
WARMED_LINE = re.compile(r"glm fast: (\S+?)(\d+) tiers warm: \d+ experts \(([\d.]+) GB\)")


def load_progress() -> dict:
    """/health's `load` while the engine starts: the stage, its text, the warm-up's percent and GB (None until the
    engine says), the seconds since the start began."""
    st = LOADING
    parts = st.get("parts") or {}
    done = sum(d for d, _ in parts.values())
    total = sum(t for _, t in parts.values())
    return {"stage": st.get("stage"), "text": st.get("text"),
            "pct": round(100.0 * min(1.0, done / total), 1) if total > 0 else None,
            "done_gb": round(done, 2) if parts else None, "total_gb": round(total, 2) if parts else None,
            "elapsed_s": round(time.time() - st["started"], 1) if st.get("started") else None}


def load_line(line: str) -> None:
    """One engine-log line into LOADING (the warm-up of each GPU's expert tiers, in GB)."""
    if match := re.search(r"\[nemo\] loaded (\d+)/(\d+) blocks", line):
        LOADING.update(stage="weights", text=line.strip())
    elif m := WARMING_LINE.search(line):
        LOADING["parts"][int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
        LOADING["stage"], LOADING["text"] = "warming", line.split("glm fast: ", 1)[-1].strip()[:160]
    elif m := WARMED_LINE.search(line):
        LOADING["parts"][int(m.group(2))] = (float(m.group(3)), float(m.group(3)))
        LOADING["stage"], LOADING["text"] = "warming", line.split("glm fast: ", 1)[-1].strip()[:160]


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it.  The same lines
    fill LOADING for GET /health."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)
        if key in LOAD_STAGES and LOAD_STAGES.index(key) >= LOAD_STAGES.index(LOADING.get("stage") or "weights"):
            LOADING["stage"], LOADING["text"] = key, text.split("\n", 1)[0].replace("[mantic] ", "", 1)[:160]

    say("weights", "[mantic] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line:
                    say("experts", f"[mantic] loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait; the API becomes available when the model is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[mantic] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("warming", f"[mantic] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[mantic] almost ready ...")
                elif "WARNING - " in line:   # warnings from the native engine
                    print("[mantic] WARNING: " + line.split("WARNING - ", 1)[1].strip(), flush=True)
                else:
                    load_line(line)          # (the warm-up's GB: GET /health's `load` while the port waits)
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[mantic] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


def engine_model_path(args: list[str]) -> str:
    """The model the engine's arguments name, for /props: `--native`, `--glm-pack` (GLM, V4.1, Ornith) or `--pack`."""
    if "--model" in args[:-1]:
        return args[args.index("--model") + 1]
    paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--glm-pack", "--pack")}
    return paths.get("--native") or paths.get("--glm-pack") or paths.get("--pack", "pack/full")


def calibrated_engine_environment(exe, args, cwd, env):
    """Materialize a validated native table for this process, preserving spawn config."""
    effective = env if env is not None else os.environ
    name = "MANTIC_PREFILL_EXECUTOR_CALIBRATION"
    if not effective.get(name):
        return env, None, None
    from tools.calibrate_ds41_prefill import prepare_environment
    environment = dict(effective)
    base = Path(cwd or os.getcwd()).resolve()
    artifact = Path(environment[name])
    environment[name] = str(artifact if artifact.is_absolute() else base / artifact)
    resolved_args = list(args)
    if "--glm-pack" in resolved_args[:-1]:
        index = resolved_args.index("--glm-pack") + 1
        pack = Path(resolved_args[index])
        resolved_args[index] = str(pack if pack.is_absolute() else base / pack)
    executable = Path(exe)
    executable = executable if executable.is_absolute() else base / executable
    temp = tempfile.TemporaryDirectory(prefix="abyss-prefill-calibration-")
    try:
        _, status = prepare_environment({"exe": str(executable), "args": resolved_args, "cwd": str(base)}, environment, Path(temp.name))
    except BaseException:
        temp.cleanup()
        raise
    return environment, temp, status


class Generation:
    """One request on the engine: iterate it for the token ids (None: a heartbeat), close() it to stop early.  What the
    engine said about THIS request is kept here - its DONE record (`last`, None until it arrives), prompt progress,
    cache report and phases - because with several requests in flight the engine's own attributes of those names
    only say what it heard last."""

    def __init__(self, rid: str = ""):
        self.rid = rid
        self.last = None
        self.cache_info = {}
        self.progress = None
        self.prefill_phase = None
        self.prefill_tok_s_mean = None
        self.prompt_reused = self.prompt_disk_ms = None
        self.cancel_phase = None
        self._it = iter(())

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._it)

    def close(self):
        self._it.close()


class ManticEngine:
    """The resident engine: `mantic --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  An engine that says `mux=<n>` in its READY line runs up to n requests at once: each GEN carries
    `rid=<id>`, the engine prefixes that request's lines with `@<id> `, and the reader thread hands every line to
    its request (`STOP <id>` stops one).  Without it requests go one at a time, bare, as before.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts
    # (an engine object built without __init__ - the tests' - takes one request at a time over its bare pipe)
    parallel = 1
    _streams: dict = {}
    _streams_lock = threading.Lock()
    _write_lock = threading.Lock()

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        self.parallel = 1                               # the requests it runs at once (READY's mux=<n>)
        self._streams: dict[str, queue.Queue] = {}      # a request id's lines (the reader thread routes them)
        self._streams_lock = threading.Lock()
        self._write_lock = threading.Lock()             # one line at a time into the engine's stdin
        self._rids = itertools.count(1)
        launch_env, self._calibration_temp, calibration = calibrated_engine_environment(exe, args, cwd, env)
        self.model_path = engine_model_path(args)
        self.log_path = log
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0
        LOADING.update(stage="weights", text="starting the engine: reading the model's weights", parts={},
                       started=time.time())             # (GET /health's `load` while this start runs)
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start, args, loading),
                             daemon=True).start()
        try:
            self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=launch_env,
                                         start_new_session=True)
            if hasattr(self.log, "close"):
                self.log.close()  # The child has its own stderr descriptor.
            self.max_context = 0
            self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
            self.last = {}
            self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
            if calibration is not None:
                self.info["prefill_calibration"] = {k: calibration[k] for k in ("accepted", "reason", "pairs", "identity_id") if k in calibration}
                print("[mantic] prefill calibration: " + calibration["reason"], flush=True)
            self.prefill_tok_s_mean = None
            self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
            self.cache_info = {}
            try:                             # a ready-made engine's BUILD.json says its version
                self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
            except (OSError, ValueError):
                self.info["version"] = None
            # the engine's stdout on a thread from the start, so the READY wait and a request can wait with a timeout
            # (heartbeats, cancel checks); the thread is this process's own (a restart's old one must not mark the new
            # process ended when the old pipe closes)
            self.lines: queue.Queue = queue.Queue()
            threading.Thread(target=self._process_view()._pump, args=(self.proc, self.lines, self._streams), daemon=True).start()
            # a model that loads from the SSD takes minutes; past MANTIC_ENGINE_START_S (30 min; 0 = no limit) with no
            # READY the engine is ended and the start fails with a line that says so, instead of a server that never opens
            start_s = env_seconds("MANTIC_ENGINE_START_S", 1800)
            deadline = time.monotonic() + start_s if start_s > 0 else None
            while True:
                try:
                    line = self.lines.get(timeout=None if deadline is None else max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    raise RuntimeError(f"the engine did not become ready within {start_s:.0f} s (MANTIC_ENGINE_START_S "
                                       "raises it)" + (f" - see {log}" if log else "")) from None
                if line is None:
                    break
                if line.startswith("NOTE "):
                    print("[mantic] " + line[5:].strip(), flush=True)
                if line.startswith("INFO "):
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        self.info[k] = int(v) if v.lstrip("-").isdigit() else v
                if line.startswith("READY"):
                    f = line.split()
                    self.max_context = int(f[1])
                    self.can_stop = "stop" in f[2:]
                    for word in f[2:]:
                        if word.startswith("mux=") and word[4:].isdigit():
                            self.parallel = max(1, int(word[4:]))
                    break
            if self.max_context <= 0:
                raise RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else ""))
            # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
            # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
            if self.info.get("engine"):
                self.info["version"] = str(self.info["engine"])
            if log:
                self._context_cost(log_start)
        except BaseException:
            # __init__ did not return, so the server cannot close this process.
            if hasattr(self, "proc"):
                self._end("engine startup did not complete; ending it")
                self.proc.stdin.close()
                self.proc.stdout.close()
            if hasattr(self.log, "close"):
                self.log.close()
            raise
        finally:
            loading.set()
            if self._calibration_temp is not None:
                # READY consumed the table, or startup failed. A restart always
                # rechecks the original JSON rather than reusing this native table.
                self._calibration_temp.cleanup()
                self._calibration_temp = None

    def _context_cost(self, offset: int):
        """What this start's context costs in VRAM, from the GLM engine's own start lines ("CUDA0 VRAM before the
        expert pool: ... state/KV (32768 ctx) 0.66"), summed over its GPUs: the dashboard scales it to the context
        sizes it offers (measured here, so it fits this model, this split and these cards)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(offset)
                text = f.read(8 << 20).decode("utf-8", "replace")
        except OSError:
            return
        per = {}
        for m in re.finditer(r"\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)", text):
            per[m.group(1)] = (int(m.group(2)), float(m.group(3)))
        if per:
            self.info["kv_ctx"] = max(c for c, _ in per.values())
            self.info["kv_gb"] = round(sum(g for _, g in per.values()), 3)

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def _process_view(self):
        # The public handle may publish a different process after READY. Every
        # background reader and generator keeps the dictionary of its own child,
        # including its stream queues, locks, diagnostics and cancellation pipe.
        view = object.__new__(type(self))
        view.__dict__ = self.__dict__
        return view

    def _pump(self, proc, lines, streams):
        for line in proc.stdout:
            if line.startswith("@"):                    # a request's line: "@<rid> <line>"
                rid, _, rest = line[1:].partition(" ")
                with self._streams_lock:
                    q = streams.get(rid)
                if q is not None:                       # (nobody waits for that request any more: dropped)
                    q.put(rest)
                continue
            lines.put(line)
        proc.stdout.close()
        if self.proc is proc:
            self.ended = True                           # its output closed: it is gone, even before the OS says so
        lines.put(None)
        with self._streams_lock:
            for q in streams.values():
                q.put(None)

    def _send(self, text: str):
        with self._write_lock:
            self.proc.stdin.write(text)
            self.proc.stdin.flush()

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - include this line in a Mantic issue report.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'). Close other programs and check the expert RAM budget "
                "in mantic.yaml.")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (MANTIC_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[mantic] {why}", flush=True)
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except OSError:
            if self.proc.poll() is None:
                raise EngineDied("could not terminate the old engine; refusing to replace it") from None
        except subprocess.TimeoutExpired:
            # Do not hand the FIFO or GPU to another engine while this one can
            # still write its buffers. A driver may delay process termination.
            print("[mantic] waiting for the stopped engine process to exit", flush=True)
            self.proc.wait()

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self):
        """Start the engine again (the same command; set_context may have changed it): after it died, or for a new
        context.  An engine still running is asked to QUIT first (close(): with MANTIC_SLOT_KEEP it writes the
        conversation it holds) and killed only if it does not end in time - a plain kill lost that conversation on
        every context change.  The new process has its own line queue."""
        if self.alive():
            self.close()
        try:
            self.proc.kill()                            # (ended already: nothing; close() gave up: for sure)
            self.proc.wait(timeout=20)
        except OSError:
            if self.proc.poll() is None:
                raise EngineDied("could not terminate the old engine; refusing to replace it") from None
        except subprocess.TimeoutExpired:
            self.proc.wait()                            # never overlap the old and new GPU owners
        self._close_input()
        wait_gpu_release(self.proc.pid)
        self.ended = True
        replacement = type(self)(*self.spawn)
        replacement.info = {**self.info, **replacement.info}
        replacement.image_dir = self.image_dir
        self.__dict__ = replacement.__dict__  # publish only a completely initialized child

    # The three parsers below RETURN what a line says, built in locals: with several requests in flight each
    # request's thread parses its own lines, and a record assembled in the engine's attribute and copied afterwards
    # could be another request's by then (two DONE lines a moment apart: one finish record for both).  The engine's
    # own attributes of those names keep "what it heard last", set once, whole.
    def _parse_done(self, line, cache=None):
        f = line.split()
        last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                "decode_ms": float(f[4]), "finish": f[5]}
        last["cache"] = dict(cache if cache is not None else getattr(self, "cache_info", {}))
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 12:                                  # the drafter's verify steps (tokens a step = generated / it)
            last.update(spec_rounds=int(f[11]))
        if len(f) >= 14 and Path(self.spawn[0]).name == "mantic-nemochonk":
            last.update(draft_ms=float(f[12]), verify_ms=float(f[13]))
            if len(f) >= 19:
                last.update(joint_rounds=int(f[14]), peak_batch=int(f[15]), kv_bytes=int(f[16]),
                            host_bytes=int(f[17]), hot_ranks=int(f[18]))
        self.last = last
        return last

    def _parse_pp(self, line):
        """PP read total ms tok_s [reused disk_ms]: the prompt's progress and prefill rate; a phase-2 engine adds the
        reused tokens and the prompt's SSD wait so far (ms) - older engines leave those None.
        -> (progress, rate, reused, disk_ms), or None for a line that is not one."""
        f = line.split()
        if not (len(f) >= 3 and f[1].isdigit() and f[2].isdigit()):
            return None
        progress = (int(f[1]), int(f[2]))
        rate = float(f[4]) if len(f) >= 5 else None
        reused = int(f[5]) if len(f) >= 6 and f[5].isdigit() else None
        try:
            disk_ms = float(f[6]) if len(f) >= 7 else None
        except ValueError:
            disk_ms = None
        self.progress, self.prefill_tok_s_mean, self.prompt_reused, self.prompt_disk_ms = progress, rate, reused, disk_ms
        return progress, rate, reused, disk_ms

    def _parse_cache(self, line):
        """Additive native diagnostics, separate from expert-weight cache hit rates.  -> the report."""
        info = {}
        for field in line.split()[1:]:
            key, _, value = field.partition("=")
            try:
                # (shared: the longest start the prompt has in common with any conversation the engine keeps -
                #  beside a small `reused`, where a long conversation's prompt changed)
                if key in {"matched", "reused", "fresh", "shared"}:
                    info[key] = max(0, int(value))
                elif key == "restore_ms":
                    number = float(value)
                    if math.isfinite(number) and number >= 0:
                        info[key] = number
                elif key in {"kind", "reason"}:
                    info[key] = value
            except ValueError:
                continue
        self.cache_info = info
        return info

    def _parse_stat(self, line):
        """STAT key=value ... (the GLM engine, every few tokens): live expert-tier counters for the Monitor."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    @staticmethod
    def sampling_keys(sampling: dict, *, nemo=False) -> str:
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_budget={tb} think_end={te}" if isinstance(tb, int) and isinstance(te, int) and tb > 0 and \
            te >= 0 else ""
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune, tune_keys = sampling.get("mantic_tune"), ""
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    tune_keys += f" {k}={float(v)!r}"
            ct = tune.get("cpu_threads")   # the GLM engine's CPU lane threads (fewer than it started with)
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                tune_keys += f" cpu_threads={ct}"
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic)
            if nemo:
                return " temperature=0" + think
            return " temperature=0" + think + tune_keys + ManticEngine.projection_key(sampling) + \
                ManticEngine.uncensor_key(sampling)
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        # top_p and top_k always go: left out, the engine falls back to its own defaults (a 0.95 nucleus, 20 candidates),
        # which are not DeepSeek's recommended sampling for V4.1 - temperature 1.0, top_p 1.0, no top-k
        tp = sampling.get("top_p")
        if not (isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) <= 1.0):
            tp = 1.0                                   # (none given: no nucleus)
        keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if not (isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0):
            tk = 0                                     # (none given: no top-k)
        # 0 is no top-k: with top_p 1 and no min_p the engine draws over the whole vocabulary (else over its widest
        # shortlist, 64); 1..64 as given; a wider list is that shortlist
        keys += f" top_k={tk if nemo or tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and (0.0 < float(mp) <= 1.0 or (nemo and mp == 0)):
            keys += f" min_p={float(mp)!r}"
        if nemo:
            seed = sampling.get("seed")
            if isinstance(seed, int) and seed >= 0:
                keys += f" seed={seed}"
            return keys + think
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + tune_keys
        return keys + ManticEngine.projection_key(sampling) + ManticEngine.uncensor_key(sampling)

    image_dir: Path | None = None   # where the image encoder writes rows files (serve/vision.py; None: no images)

    def image_key(self, sampling: dict) -> str:
        """`img=<file>,<file>,...`: the rows files of the request's pictures, in prompt order (Service.prepare puts
        them in `_images`).  Only files the service's own encoder wrote are named: anything else is refused."""
        files = sampling.get("_images") or []
        if not files:
            return ""
        if self.image_dir is None or not all(
                isinstance(f, str) and Path(f).parent == self.image_dir and not any(c in f for c in ", \t\n")
                for f in files):
            raise ValueError("image rows files that are not the vision encoder's")
        return " img=" + ",".join(files)

    @staticmethod
    def uncensor_key(sampling: dict) -> str:
        """`abl=0|1`: the refusal-direction edit for this request, when the engine was started with one (the config's
        "uncensor": <file.abl>, --uncensor; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("uncensor")
        return f" abl={int(on)}" if isinstance(on, bool) else ""

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def generate(self, ids, max_new, sampling, cancel):
        """-> a Generation: its token ids, and None as a heartbeat every second while the engine is quiet (reading a
        long prompt) - the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a
        client that has gone.  A consumer that stops early (or `cancel`) makes the engine STOP that request, so it
        does not run to max_new."""
        child = self._process_view()
        g = Generation(str(next(child._rids)) if child.parallel > 1 else "")
        g._it = child._generate(g, ids, max_new, sampling, cancel)
        return g

    def _fatal_error(self, msg):
        if cuda_context_lost(msg):
            reason = f"the engine's CUDA context is lost: {msg}"
        elif "engine restart required:" in msg or "kernel launch(es) failed" in msg:
            reason = msg
        else:
            return None
        self._end(reason)
        return reason

    def _generate(self, g, ids, max_new, sampling, cancel):
        if cancel.is_set():
            return
        img = self.image_key(sampling or {})   # (checked before anything is registered or sent)
        rid = g.rid
        g.cancel_phase = self.cancel_phase = None
        g.progress = self.progress = None
        g.prefill_phase = self.prefill_phase = None
        g.cache_info = self.cache_info = {}
        g.prefill_tok_s_mean = self.prefill_tok_s_mean = None
        g.prompt_reused = g.prompt_disk_ms = self.prompt_reused = self.prompt_disk_ms = None
        if rid:                                           # its own line queue, before the engine can answer
            src: queue.Queue = queue.Queue()
            streams = self._streams
            with self._streams_lock:
                streams[rid] = src
        else:
            src, streams = self.lines, None
        nemo = Path(getattr(self, "spawn", [""])[0]).name == "mantic-nemochonk"
        head = f"GEN {int(max_new)}{' rid=' + rid if rid else ''}{img}{self.sampling_keys(sampling or {}, nemo=nemo)}"
        stop_line = f"STOP {rid}\n" if rid else "STOP\n"
        done = False
        try:
            try:
                self._send(f"{head} {','.join(map(str, map(int, ids)))}\n")
            except (OSError, ValueError):                # the pipe is gone: the engine died (not the client)
                done = True
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}           # the last line's time; the stall watchdog's samples
            while True:
                if cancel.is_set():
                    return
                try:
                    line = src.get(timeout=1)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True                   # no STOP and no drain: nothing is listening
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    pp = self._parse_pp(line)             # prompt progress, one per chunk: also a heartbeat (the
                    if pp is not None:
                        g.progress, g.prefill_tok_s_mean, g.prompt_reused, g.prompt_disk_ms = pp
                    if cancel.is_set():                   # lines reset the wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("PREFILL_PHASE "):
                    phase = line[len("PREFILL_PHASE "):].strip()
                    if phase in {"pool_lend", "compute", "host_buffers", "pool_return"}:
                        g.prefill_phase = self.prefill_phase = phase
                elif line.startswith("CACHE "):
                    g.cache_info = self._parse_cache(line)
                elif line.startswith("STAT "):
                    self._parse_stat(line)
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[mantic] " + line[5:].strip(), flush=True)
                elif line.startswith("DONE"):
                    g.last = self._parse_done(line, g.cache_info)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    msg = line[4:].strip()
                    if fatal := self._fatal_error(msg):
                        raise EngineDied(fatal)
                    raise ValueError(msg)
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                g.cancel_phase = self.cancel_phase = "cancelling"
                stopped_at = time.monotonic()
                if self.can_stop:
                    try:
                        self._send(stop_line)
                    except (OSError, ValueError):
                        pass
                # The absolute grace period cannot be renewed by PP/NOTE lines.
                # Retain the older inactivity limit as an independent bound.
                grace_s = env_seconds("MANTIC_ENGINE_CANCEL_GRACE_S", 15)
                drain_s = env_seconds("MANTIC_ENGINE_DRAIN_S", 120)
                heard, stall = time.monotonic(), {}
                g.cancel_phase = self.cancel_phase = "draining"
                while not getattr(self, "ended", False) or not src.empty():
                    now = time.monotonic()
                    if grace_s > 0 and now - stopped_at >= grace_s:
                        if self._others(rid):
                            # A stopped request ends at its next step - and waits for that step while another
                            # request reads a long prompt (one runs at a time there). The engine is working: its
                            # last lines for this request are dropped when they come, nothing is ended.
                            print(f"[mantic] a stopped request has not ended after {grace_s:g} s (other requests are "
                                  "running): not waited for", flush=True)
                            break
                        self._end(f"the engine did not finish cancellation within {grace_s:g} s "
                                  "(MANTIC_ENGINE_CANCEL_GRACE_S); restarting on the next request")
                        break
                    try:
                        timeout = min(1.0, max(0.001, stopped_at + grace_s - now)) if grace_s > 0 else 1.0
                        line = src.get(timeout=timeout)
                    except queue.Empty:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why is None and drain_s > 0 and time.monotonic() - heard > drain_s and not self._others(rid):
                            why = (f"the engine said nothing for {drain_s:.0f} s after the request was stopped "
                                   "(MANTIC_ENGINE_DRAIN_S sets this, 0 = no limit)")
                        if why:
                            self._end(why + "; ending it - the next request starts it again")
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None:
                        break
                    if line.startswith("ERR"):
                        self._fatal_error(line[4:].strip())
                        break
                    if line.startswith("DONE"):
                        g.last = self._parse_done(line, g.cache_info)
                        break
            g.cancel_phase = self.cancel_phase = None
            if streams is not None:
                with self._streams_lock:
                    if streams.get(rid) is src:
                        del streams[rid]

    def _others(self, rid: str) -> bool:
        """Other requests are in flight on the engine (a multiplexed one)."""
        with self._streams_lock:
            return any(k != rid for k in self._streams)

    def stop(self):
        """End the request in flight at its next step (its answer is cut there)."""
        if self.can_stop:
            try:
                self._send("STOP\n")
            except OSError:
                pass

    def _close_input(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass  # The engine exited with pending input.

    def close(self):
        """QUIT, then wait for the engine to end: with kept conversations (MANTIC_SLOT_KEEP) it first writes the
        one it holds, so it gets MANTIC_ENGINE_QUIT_S seconds (50; llama-swap's unloadTimeout should exceed it)."""
        wait = float(os.environ.get("MANTIC_ENGINE_QUIT_S", "50") or 50)
        if self.proc.poll() is not None:                # already ended (killed by a forced shutdown)
            self._close_input()
            return
        try:
            if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[mantic] " + line[5:].strip(), flush=True)
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except Exception:
            self._end(f"the engine did not end within {wait:.0f} s: stopped")
        finally:
            self._close_input()


