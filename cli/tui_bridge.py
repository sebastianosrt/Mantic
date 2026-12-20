"""The flow's side of ./mantic.sh's screen (cli/tui.py). The flow - pick a model, set it up, start it, watch it - is
plain code on a thread of its own; it hands a Bridge what it would print, ask and run. The Bridge queues all of it for
the screen in order, runs the commands with their output on the screen as it comes, and keeps what the terminal gets
when the screen closes (summary) and logs/setup.log. Nothing here draws: the screen reads `events` and answers
questions through their Future. LoadWatch reads how far a model's load is from the engine log.

Adapted from Project Maya's tools/setup_bridge.py (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
contributors, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""
from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

TAIL = 40                                               # the output lines a summary keeps of a step that stopped
# the engine's start, in its log: the GPU's expert tiers warmed up - "glm fast: CUDA0 warming the expert tiers 40% (5.4
# of 13.4 GB, 11 s)", then "glm fast: CUDA0 tiers warm: 1152 experts (13.4 GB) in 29 s"
WARMING = re.compile(r"glm fast: (\S+?)(\d+) warming the expert tiers \d+% \(([\d.]+) of ([\d.]+) GB")
WARMED = re.compile(r"glm fast: (\S+?)(\d+) tiers warm: \d+ experts \(([\d.]+) GB\)")
NEMO_LOAD = re.compile(r"\[nemo\] loaded (\d+)/(\d+) blocks")


def describe(cmd: list) -> str:
    """What a command does, for the card."""
    words = [str(c) for c in cmd]
    if "tools.prepare_assets" in words:
        return "Building the pack"
    if "tools.bench_ds41_prefill" in words:
        return "Measuring the prefill"
    if "cli.main" in words and "serve" in words:
        return "Starting Mantic"
    name = Path(words[0]).stem.lower()
    return f"Running {Path(words[1]).name if name.startswith('python') and len(words) > 1 else Path(words[0]).name}"


class LoadWatch:
    """How far the model's load is, from the engine log (read from where it stood when the load began): the warm-up
    of the GPU's expert tiers - the bulk of a start - in GB.  `gpus`: the start's, in the order the engine numbers its
    parts; `vram`: each one's GB of VRAM, by its number."""

    def __init__(self, path, gpus, vram=None):
        self.path, self.gpus, self.vram = path, list(gpus) or [0], dict(vram or {})
        try:
            self.pos = os.path.getsize(path) if path else 0
        except OSError:
            self.pos = 0
        self.reset()

    def reset(self) -> None:
        """A start (or a reload) begins: nothing warm yet."""
        self.parts, self.t0 = {}, time.monotonic()      # the part's number -> [GB warm, GB in all]
        self.blocks = None

    def read(self) -> None:
        """The log's new lines (on the screen's thread, once a second: a few KB)."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                chunk = f.read()
        except (OSError, TypeError):
            return
        cut = chunk.rfind(b"\n") + 1
        self.pos += cut
        for line in chunk[:cut].decode("utf-8", "replace").splitlines():
            if m := WARMING.search(line):
                self.parts[int(m.group(2))] = [float(m.group(3)), float(m.group(4))]
            elif m := WARMED.search(line):
                self.parts[int(m.group(2))] = [float(m.group(3))] * 2
            elif m := NEMO_LOAD.search(line):
                self.blocks = int(m.group(1)), int(m.group(2))

    def total(self) -> tuple:
        """(the GB the start warms in all, whether it is known)."""
        known = {k: whole for k, (_, whole) in self.parts.items()}
        waiting = [k for k in range(len(self.gpus)) if k not in known]
        if not waiting or not known:
            return sum(known.values()), not waiting
        return sum(known.values()) * (1 + len(waiting) / len(known)), False

    def fraction(self):
        """The share of the start done (None: no engine log to tell)."""
        if not self.path:
            return None
        if self.blocks:
            return self.blocks[0] / self.blocks[1]
        if not self.parts:
            return 0.0
        return min(1.0, sum(done for done, _ in self.parts.values()) / max(self.total()[0], 1e-9))


class Bridge:
    """What the flow's thread prints, asks and runs, queued for the screen in order.  After a stop the flow's thread
    ends at its next line (KeyboardInterrupt)."""

    def __init__(self, log_path: Path | None):
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.entries: list = []                         # (step, kind, text): what a summary is made of
        self.step_no = 0
        self.failure = None                             # fail()'s (message, hint)
        # (appended to: a second ./mantic.sh - a look at the dashboard while a setup runs in another terminal - must
        #  not empty the first one's log; a log past 4 MB starts again, the one before kept as <name>.1)
        if log_path and Path(log_path).is_file() and Path(log_path).stat().st_size > 4 << 20:
            os.replace(log_path, str(log_path) + ".1")
        self.log = open(log_path or os.devnull, "a", encoding="utf-8", buffering=1)
        self.log.write(f"\n##### ./mantic.sh, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.thread: threading.Thread | None = None     # the flow's
        self.proc: subprocess.Popen | None = None       # the command running now: a stop ends it
        self.interrupted: subprocess.Popen | None = None   # the one a stop interrupted
        self.stopped = threading.Event()
        self.stop_asked = threading.Event()             # the service was stopped on the screen (it did not end itself)
        self.closed = False

    def _here(self) -> bool:
        if threading.current_thread() is self.thread:
            if self.stopped.is_set():
                raise KeyboardInterrupt
            return True
        return not self.closed

    def _note(self, kind: str, text: str) -> None:
        self.entries.append((self.step_no, kind, text))
        self.log.write(("\n" if kind == "step" else "") + text + "\n")

    def _wait(self, *event):
        fut = Future()
        self.events.put((*event, fut))
        return fut.result()                             # the screen's answer; a stop raises KeyboardInterrupt here

    def _emit(self, event: tuple, text: str | None = None) -> bool:
        """`event` for the screen, `text` (the line printed without it) for the log and the summary."""
        if not self._here():
            return False
        if text is not None:
            self._note(event[0], text)
        self.events.put(event)
        return True

    def say(self, msg=""):
        return self._emit(("say", str(msg)), str(msg))

    def step(self, n, title):
        if self._here():
            self.step_no = n
        return self._emit(("step", n, title), f"=== Step {n}: {title} ===")

    def model(self, name):
        """The model this run is for, once it is chosen: the line under the logo names it (no log line)."""
        return self._emit(("model", str(name)))

    def ok(self, msg):
        return self._emit(("ok", str(msg)), f"  [ok] {msg}")

    def warn(self, msg):
        return self._emit(("warn", str(msg)), f"  [!]  {msg}")

    def progress(self, msg=None, frac=None):
        return self._emit(("progress", msg, frac))

    def again(self):
        """The service was stopped on the screen: the screen is the picker's again (no log line)."""
        return self._emit(("again",))

    def fail(self, msg, hint=None):
        """Shown until it is read; then the flow ends (SystemExit), and run() prints it once the screen is gone."""
        if not self._here():
            return False
        self.failure = (msg, hint)
        self.log.write(f"\n  [X]  {msg}\n" + (f"       {hint}\n" if hint else ""))
        self._wait("fail", str(msg), hint)
        raise SystemExit(1)

    def ask(self, question, choices, default):
        if not self._here():
            return None
        question = question.strip()
        answer = self._wait("ask", question, list(choices), default)
        self._note("answer", f"  {question} {answer}")
        return answer

    def choose(self, question, intro, options, default, outro=(), keys=None):
        """One of `options` ((label, note, about) each): its number.  keys: {a key: an option's number} besides the
        digits."""
        if not self._here():
            return None
        pick = self._wait("choose", question, list(intro), list(options), default, list(outro), dict(keys or {}))
        self._note("answer", f"  {question} {options[pick][0].strip()}")
        return pick

    def text(self, question, intro, default="", check=None, folders=False):
        """A typed answer (None: given up with Esc).  check(text) -> what is wrong with it, or nothing; folders: Tab
        completes a path."""
        if not self._here():
            return None
        answer = self._wait("text", question, intro, default, check, folders)
        if answer is not None:
            self._note("answer", f"  {question}: {answer}")
        return answer

    def run(self, cmd, cwd=None, env=None, keep=True):
        """The command with its output on the screen as it comes (stdin closed: nothing can wait for a key).  keep:
        its output also into the log and the summary (not the server's: it runs for days - "live" on the screen)."""
        if not self._here():
            return None
        cmd = [str(c) for c in cmd]
        self.events.put(("run", cmd))
        with subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, bufsize=0, start_new_session=True) as p:
            self.proc = p
            rest = b""
            while chunk := p.stdout.read(1 << 16):
                rest += chunk
                # a line ends at \n (or \r\n); a lone \r rewrites it (a progress meter); a last \r may be half a \r\n
                cut = len(rest) - rest.endswith(b"\r")
                parts = re.split(rb"(\r\n|\n|\r)", rest[:cut])
                rest = parts.pop() + rest[cut:]
                for text, end in zip(parts[::2], parts[1::2]):
                    self._output(text.decode("utf-8", "replace"), end == b"\r", keep)
            if rest.strip(b"\r\n"):
                self._output(rest.decode("utf-8", "replace").rstrip("\r\n"), False, keep)
        self.proc = None
        self.events.put(("ran", p.returncode))
        if self.stopped.is_set():
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(cmd, p.returncode)

    def _output(self, line: str, rewrite: bool, keep: bool = True) -> None:
        if rewrite:
            self.events.put(("status", line))
            return
        if keep:
            self._note("out", line)
        self.events.put(("out" if keep else "live", line))

    def serve(self, cmd, info: dict):
        """The running service on the screen until it ends: `cmd` follows its output (the container's log), `info` is
        what the screen shows of it (cli.tui.service_info).  -> the follower's exit code."""
        if not self._here():
            return None
        self.events.put(("serve", info))
        return self.run(cmd, keep=False).returncode

    def stop(self) -> None:
        """Stopped (or left) on the screen: the command running now gets Ctrl+C's SIGINT, with its children, and the
        flow's thread ends at its next line.  A service started detached is not this process's: it keeps running."""
        self.stopped.set()
        p = self.interrupted = self.proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except OSError:
                pass

    def finish(self, timeout: float = 60) -> None:
        """After a stop, with the screen gone: the command it interrupted gets `timeout` seconds to end, then it ends
        by force (with its children)."""
        p = self.interrupted
        if p is None:
            return
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass

    def summary(self, whole: bool) -> list:
        """The steps with their results and answers; `whole`: also the last step's messages and the end of its
        output (the flow ended there)."""
        out = [i for i, (n, kind, _) in enumerate(self.entries) if n == self.step_no and kind == "out"]
        keep = set(out[-TAIL:])
        lines = []
        for i, (n, kind, text) in enumerate(self.entries):
            if kind == "step":
                lines += ["", text]
            elif kind in ("ok", "warn", "answer") or whole and n == self.step_no and (kind == "say" or i in keep):
                lines.append(text)
        return lines
