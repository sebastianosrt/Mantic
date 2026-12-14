#!/usr/bin/env python3
"""Exercise native GEN lifecycle contracts; acquire the shared GPU flock externally."""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import selectors
import shutil
import subprocess
import threading
import time

try:
    from .bench_ds41_prefill import checked_cases, context_from_args, ids_hash, resource_sample
    from .ds41_calibration_evidence import native_calibration_evidence, require_native_calibration
except ImportError:
    from bench_ds41_prefill import checked_cases, context_from_args, ids_hash, resource_sample
    from ds41_calibration_evidence import native_calibration_evidence, require_native_calibration


# the engine's log about its conversations' memory (src/core/cache.cu, attention.cu): after every change what the
# sequences' extents hold and what is mapped for them, and at the start what a token takes
ELASTIC_LINE = re.compile(r"the sequences' extents hold (\d+) positions \((\d+) MB mapped\), the expert pool's tail has "
                          r"(\d+) of (\d+) slot rows")
ELASTIC_TOKEN = re.compile(r"(\d+) bytes a token in granules of (\d+) MB")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def require_requested_calibration(environment, record):
    """Qualification cannot silently exercise the product's conservative fallback."""
    if environment.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"):
        require(record.get("calibration", {}).get("accepted") is True,
                "requested calibration was not accepted for qualification")
        require_native_calibration(record["calibration"], record.get("calibration_native"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identities(config, environment):
    exe = Path(config["exe"]).resolve()
    library = Path(environment.get("MANTIC_IGPU_LIB", exe.parent / "libmantic_igpu.so"))
    if not library.is_absolute():
        library = Path(config.get("cwd", exe.parent)) / library
    return {str(p): digest(p) if p.is_file() else None for p in [exe, library.resolve()]}


def output_comparison(reference, observed):
    """Identity evidence only: adaptive mixed-lane prefill is not deterministic."""
    left, right = reference["output_ids"], observed["output_ids"]
    first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    if first is None and len(left) != len(right):
        first = min(len(left), len(right))
    return {"reference": reference["name"], "observed": observed["name"], "identical": left == right,
            "reference_sha256": reference["output_sha256"], "observed_sha256": observed["output_sha256"],
            "reference_tokens": len(left), "observed_tokens": len(right), "first_difference": first}


def think_end_id(config):
    """The checkpoint's </think> token (its pack's tokenizer), which the GEN key think_end names."""
    try:
        from .mantic_tokenizer import Tokenizer
    except ImportError:
        from mantic_tokenizer import Tokenizer
    args = config["args"]
    require(args.count("--glm-pack") == 1, "the thinking-budget suite needs the engine's --glm-pack (or --think-end)")
    ids = Tokenizer.from_dir(Path(args[args.index("--glm-pack") + 1]) / "tokenizer").encode("</think>", parse_special=True)
    require(len(ids) == 1, "this checkpoint has no single </think> token")
    return ids[0]


def think_close_tally(steps, end):
    """The thinking-budget suite's requests ({"name", "budget", "output_ids"}) -> where each one's reasoning was
    closed: the token at index `budget` must be </think> (the budget's own close).  A request that closed before it
    (the model's own close, or the loop guard's) or ended before it is not evidence either way."""
    tally = {"think_end": end, "requests": len(steps), "conclusive": 0, "own_close": 0, "ended_early": 0,
             "late": [], "never": []}
    for step in steps:
        out, budget = step["output_ids"], step["budget"]
        first = out.index(end) if end in out else None
        if first is not None and first < budget:
            tally["own_close"] += 1
        elif len(out) <= budget:
            tally["ended_early"] += 1
        else:
            tally["conclusive"] += 1
            if first is None:
                tally["never"].append(step["name"])
            elif first > budget:
                tally["late"].append({"name": step["name"], "budget": budget, "closed_at": first})
    return tally


def logit_distance(first, second, rows):
    """Two requests' scored logits (the engine's float32 file, `rows` rows of the vocabulary): are they the same
    bytes, and how far apart - the largest difference, the mean and largest KL of the rows' distributions."""
    import numpy
    x, y = (numpy.frombuffer(data, dtype=numpy.float32).astype(numpy.float64) for data in (first, second))
    require(x.size > 0 and x.size == y.size and x.size % rows == 0, "the engine did not write %d rows of logits" % rows)
    x, y = x.reshape(rows, -1), y.reshape(rows, -1)
    lx = x - x.max(axis=1, keepdims=True); lx -= numpy.log(numpy.exp(lx).sum(axis=1, keepdims=True))
    ly = y - y.max(axis=1, keepdims=True); ly -= numpy.log(numpy.exp(ly).sum(axis=1, keepdims=True))
    kl = (numpy.exp(lx) * (lx - ly)).sum(axis=1)
    return {"identical": first == second, "rows": rows, "max_abs": float(numpy.abs(x - y).max()),
            "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "argmax_equal": int((x.argmax(axis=1) == y.argmax(axis=1)).sum())}


def verify_igpu(info, expected_library, mapped_libraries):
    """A requested HIP lane must actually be active with the intended library."""
    require(info.get("lane") == "igpu", "Requested HIP placement fell back to " + str(info.get("lane")))
    expected = Path(expected_library).resolve()
    require(expected.is_file(), "Expected HIP library is missing: " + str(expected))
    loaded = {str(Path(path).resolve()): digest(path) for path in mapped_libraries}
    require(str(expected) in loaded and loaded[str(expected)] == digest(expected),
            "Loaded HIP library differs from the qualification configuration")
    return loaded


class Engine:
    def __init__(self, config, environment, directory, context, args, record):
        self.args, self.context, self.record = args, context, record
        self.directory = directory
        directory.mkdir()
        self.stats = directory / "prefill.jsonl"
        self.stats.touch()
        self.environment = dict(environment, MANTIC_PREFILL_STATS=str(self.stats))
        if not getattr(args, "profile", True):
            self.environment.pop("MANTIC_PREFILL_STATS", None)
        self.calibration_requested = bool(self.environment.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"))
        if self.environment.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"):
            try:
                from .calibrate_ds41_prefill import prepare_environment
            except ImportError:
                from calibrate_ds41_prefill import prepare_environment
            identity, calibration = prepare_environment(config, self.environment, directory)
            self.record.update(calibration_identity=identity, calibration=calibration)
        self.config = config
        self.events = queue.Queue()
        self.monitor_stop = threading.Event()
        self.counts = Counter()
        self.record.update(directory=str(directory), environment_overrides={k: v for k, v in self.environment.items()
                           if k.startswith(("MANTIC_", "CUDA_", "HIP_"))}, binary_sha256=identities(config, self.environment))
        self.log = (directory / "engine.log").open("w")
        self.protocol = (directory / "stdout.log").open("w")
        self.commands = (directory / "commands.log").open("w")
        try:
            self.proc = subprocess.Popen([config["exe"], *config["args"], "--serve"],
                cwd=config.get("cwd", str(Path(config["exe"]).resolve().parent)), env=self.environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        except BaseException:
            self.log.close(); self.protocol.close(); self.commands.close()
            raise
        self.record["pid"] = self.proc.pid
        os.set_blocking(self.proc.stdin.fileno(), False)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.monitor = threading.Thread(target=self._stats, daemon=True)
        self.reader.start(); self.monitor.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.protocol.write(line); self.protocol.flush()
                self.counts[line.split()[0] if line.split() else "blank"] += 1
                self.events.put((time.monotonic(), "stdout", line.strip()))
        finally:
            self.events.put((time.monotonic(), "stdout", None))

    def _stats(self):
        with self.stats.open() as stream:
            while not self.monitor_stop.is_set():
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(offset)
                    self.monitor_stop.wait(.02)
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    value = {"malformed": line}
                self.events.put((time.monotonic(), "stats", (offset, value)))

    def send(self, line):
        self.commands.write(line + "\n"); self.commands.flush()
        data = (line + "\n").encode()
        deadline = time.monotonic() + self.args.write_timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdin.fileno(), selectors.EVENT_WRITE)
            while data:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("engine stdin write deadline exceeded")
                try:
                    written = os.write(self.proc.stdin.fileno(), data)
                except BlockingIOError:
                    continue
                require(written > 0, "engine stdin closed")
                data = data[written:]

    def receive(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("protocol deadline exceeded")
        try:
            return self.events.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError("protocol deadline exceeded") from exc

    def ready(self):
        deadline = time.monotonic() + self.args.ready_timeout
        info = {}
        while True:
            _, source, value = self.receive(deadline)
            if source != "stdout":
                continue
            require(value is not None and not value.startswith("ERR"), "engine failed before READY: " + repr(value))
            if value.startswith("INFO "):
                info.update(field.split("=", 1) for field in value.split()[1:] if "=" in field)
            if value.startswith("READY "):
                fields = value.split()
                require(int(fields[1]) == self.context, "READY capacity differs from config")
                require("stop" in fields[2:], "READY does not advertise STOP")
                # "mux=<n>": it keeps n conversations and runs their requests at once (requests may carry rid=<id>)
                self.sessions = next((int(f[4:]) for f in fields[2:] if f.startswith("mux=") and f[4:].isdigit()), 1)
                self.record["sessions"] = self.sessions
                # (INFO context_pool=<n>: the positions its conversations share; without it, one conversation's)
                pool = info.get("context_pool", "")
                self.pool = int(pool) if pool.isdigit() and int(pool) > 0 else self.context
                self.record["info"] = info
                if self.environment.get("MANTIC_IGPU") == "1":
                    expected = Path(self.environment.get("MANTIC_IGPU_LIB",
                                    Path(self.config["exe"]).resolve().parent / "libmantic_igpu.so"))
                    if not expected.is_absolute(): expected = Path(self.config.get("cwd", ".")) / expected
                    mappings = (Path("/proc") / str(self.proc.pid) / "maps").read_text().splitlines()
                    libraries = {line.split()[-1] for line in mappings if "libmantic_igpu.so" in line}
                    self.record["loaded_igpu_sha256"] = verify_igpu(info, expected, libraries)
                self.record.update(ready=value, ready_at=time.time(), ready_resources=resource_sample(self.proc.pid))
                if self.calibration_requested:
                    # Native stats are line buffered, and setup precedes READY.
                    # Read the file directly so monitor-thread scheduling cannot
                    # make an already published startup event appear absent.
                    if "MANTIC_PREFILL_STATS" in self.environment:
                        events = [json.loads(line) for line in self.stats.read_text().splitlines() if line.strip()]
                        self.record["calibration_native"] = native_calibration_evidence(
                            self.record.get("calibration", {}), events=events)
                    else:
                        self.record["calibration_native"] = native_calibration_evidence(
                            self.record.get("calibration", {}), stderr=(self.directory / "engine.log").read_text())
                return

    def overflow(self, ids):
        maximum = self.context - len(ids) - 8 + 1
        require(maximum > 0, "overflow fixture itself exceeds context")
        start = time.monotonic()
        self.record["active_request"] = {"kind": "overflow", "prompt_tokens": len(ids), "requested_output_tokens": maximum}
        self.send(f"GEN {maximum} " + ",".join(map(str, ids)))
        deadline = start + self.args.request_timeout
        while True:
            _, source, value = self.receive(deadline)
            if source == "stats":
                continue
            require(value is not None and value.startswith("ERR ") and "context" in value,
                    "one-token overflow was not rejected before execution: " + repr(value))
            self.record.pop("active_request", None)
            return {"kind": "overflow", "prompt_tokens": len(ids), "requested_output_tokens": maximum,
                    "total_with_reserve": len(ids) + maximum + 8, "response": value,
                    "wall_s": time.monotonic() - start}

    def generate(self, name, ids, maximum, cancel=None, expected_cached=None, fresh=False, keys="", sampled_seed=None):
        """fresh: a cold start is asked for (GEN key fresh=1) - no saved conversation is reused or kept.
        keys: further GEN keys of this request.  sampled_seed: a sampled request (temperature 1, no top-p, no top-k:
        DeepSeek's sampling) with this seed instead of a greedy one."""
        require(len(ids) + maximum + 8 <= self.context, "valid lifecycle request exceeds context")
        stats_mark = self.stats.stat().st_size
        start = time.monotonic()
        output = []
        record = {"name": name, "output_ids": output, "prompt_tokens": len(ids), "prompt_ids_sha256": ids_hash(ids),
                  "requested_output_tokens": maximum, "cancel_phase": cancel, "pp": []}
        self.record["active_request"] = record
        sampler = ("temperature=0 top_p=1 top_k=0 seed=1017" if sampled_seed is None else
                   f"temperature=1 top_p=1 top_k=0 seed={int(sampled_seed)}")
        options = (f"{sampler} spec={self.args.spec}" + (" fresh=1" if fresh else "") + (" " + keys if keys else ""))
        self.send(f"GEN {maximum} {options} " + ",".join(map(str, ids)))
        deadline = start + self.args.request_timeout
        stopped = False
        while True:
            stamp, source, value = self.receive(deadline)
            if source == "stats":
                offset, event = value
                if offset < stats_mark:
                    continue
                require("malformed" not in event, "invalid prefill JSON evidence")
                if cancel == "prefill" and not stopped and event.get("kind") == "experts":
                    require(not output and int(event.get("tokens", 0)) > 0,
                            "prefill STOP evidence arrived after decoding")
                    self.send("STOP")
                    stopped = True
                    record["stop_evidence"] = event
                    record["stop_sent_s"] = time.monotonic() - start
                    deadline = time.monotonic() + self.args.cancel_timeout
                continue
            require(value is not None, "engine exited during request " + name)
            fields = value.split()
            require(fields and fields[0] != "ERR", "engine refused request: " + repr(value))
            if fields[0] == "PP":
                require(len(fields) >= 6, "malformed PP")
                done, total, cached = int(fields[1]), int(fields[2]), int(fields[5])
                require(total == len(ids) and 0 <= cached <= done <= total, "invalid PP accounting")
                require(not record["pp"] or done >= record["pp"][-1]["done"], "PP progress went backwards")
                record["pp"].append({"done": done, "cached": cached, "elapsed_ms": float(fields[3])})
            elif fields[0] == "T":
                require(len(fields) == 2 and int(fields[1]) >= 0, "malformed token")
                require(cancel != "prefill" or stopped, "generation began before verified prefill STOP")
                output.append(int(fields[1]))
                if len(output) == 1:
                    record["ttft_s"] = stamp - start
                if cancel == "decode" and not stopped and len(output) >= self.args.stop_after_tokens:
                    self.send("STOP"); stopped = True
                    record["stop_evidence"] = {"output_tokens": len(output)}
                    record["stop_sent_s"] = time.monotonic() - start
                    deadline = time.monotonic() + self.args.cancel_timeout
            elif fields[0] == "PREFILL_PHASE":
                record.setdefault("phases", []).append({"phase": fields[1], "wall_s": stamp - start})
            elif fields[0] == "CACHE":
                record["cache"] = dict(field.split("=", 1) for field in fields[1:])
            elif fields[0] == "DONE":
                require(len(fields) >= 9, "malformed DONE")
                nout, prompt = int(fields[1]), int(fields[2])
                pp_ms, tg_ms, finish, cached = float(fields[3]), float(fields[4]), fields[5], int(fields[8])
                require(nout == len(output) and 0 <= nout <= maximum, "DONE output accounting mismatch")
                require(prompt == len(ids) and 0 <= cached < prompt, "DONE prompt/reuse accounting mismatch")
                require(all(math.isfinite(v) and v >= 0 for v in [pp_ms, tg_ms]), "invalid DONE timings")
                require(all(p["cached"] == cached for p in record["pp"]), "PP and DONE reuse accounting disagree")
                if expected_cached is not None:
                    require(cached == expected_cached, f"{name}: cached {cached}, expected {expected_cached}")
                if cancel:
                    require(stopped and finish == "cancel", f"{name}: STOP was not acknowledged as cancel")
                    record["cancel_latency_s"] = stamp - start - record["stop_sent_s"]
                    require(record["cancel_latency_s"] <= self.args.cancel_timeout,
                            f"{name}: cancellation exceeded {self.args.cancel_timeout:g} seconds")
                    require(nout == 0 if cancel == "prefill" else 0 < nout < maximum,
                            f"{name}: STOP did not interrupt the requested phase")
                else:
                    require(nout > 0 and finish in {"length", "stop"}, "valid generation did not complete")
                    require(finish != "length" or nout == maximum, "length finish before requested output")
                record.update(output_tokens=nout, output_ids=output, output_sha256=ids_hash(output),
                              cached_tokens=cached, processed_tokens=prompt - cached, finish=finish,
                              prefill_ms=pp_ms, decode_ms=tg_ms, wall_s=stamp - start)
                self.record.pop("active_request", None)
                return record
            else:
                require(fields[0] == "STAT", "unexpected protocol message: " + value)

    def generate_many(self, requests):
        """Several requests in flight together (GEN key rid=<n>; their lines come back as "@<n> ..."), each to its own
        DONE.  A request: name, ids, maximum, and optionally expected_cached and cancel_after - a `STOP <n>` for that
        request alone once it has produced that many tokens.  -> their records, in the order given; `together` says
        whether every one of them had produced a token before the first one finished.  `keys`: more GEN keys for that
        request ("room=512"); `room_end`: it may end before its maximum when the engine says the pool had no room."""
        start = time.monotonic()
        state = {}
        for index, request in enumerate(requests):
            require(len(request["ids"]) + request["maximum"] + 8 <= self.context, "valid lifecycle request exceeds context")
            self.rid = getattr(self, "rid", 0) + 1
            state[str(self.rid)] = {
                "request": request, "output": [], "stopped": False, "done": False,
                "record": {"name": request["name"], "rid": str(self.rid), "output_ids": [],
                           "prompt_tokens": len(request["ids"]), "prompt_ids_sha256": ids_hash(request["ids"]),
                           "requested_output_tokens": request["maximum"], "cancel_after": request.get("cancel_after"),
                           "pp": []}}
        self.record["active_request"] = {"kind": "together", "names": [r["name"] for r in requests]}
        options = f"temperature=0 top_p=1 top_k=0 seed=1017 spec={self.args.spec}"
        for rid, entry in state.items():
            keys = options + (" " + entry["request"]["keys"] if entry["request"].get("keys") else "")
            self.send(f"GEN {entry['request']['maximum']} rid={rid} {keys} " + ",".join(map(str, entry["request"]["ids"])))
        deadline = start + self.args.request_timeout
        while not all(entry["done"] for entry in state.values()):
            stamp, source, value = self.receive(deadline)
            if source == "stats":
                continue
            require(value is not None, "engine exited during concurrent requests")
            require(value.startswith("@"), "a line without a request id while requests with ids run: " + value)
            rid, _, rest = value[1:].partition(" ")
            require(rid in state and not state[rid]["done"], "a line for a request that is not in flight: " + value)
            entry = state[rid]
            request, record, output = entry["request"], entry["record"], entry["output"]
            fields = rest.split()
            require(fields and fields[0] != "ERR", "engine refused request: " + repr(value))
            if fields[0] == "PP":
                require(len(fields) >= 6, "malformed PP")
                done, total, cached = int(fields[1]), int(fields[2]), int(fields[5])
                require(total == len(request["ids"]) and 0 <= cached <= done <= total, "invalid PP accounting")
                record["pp"].append({"done": done, "cached": cached, "elapsed_ms": float(fields[3])})
            elif fields[0] == "T":
                require(len(fields) == 2 and int(fields[1]) >= 0, "malformed token")
                output.append(int(fields[1]))
                if len(output) == 1:
                    record["ttft_s"] = stamp - start
                if request.get("cancel_after") and not entry["stopped"] and len(output) >= request["cancel_after"]:
                    self.send("STOP " + rid)
                    entry["stopped"] = True
                    record["stop_sent_s"] = time.monotonic() - start
            elif fields[0] == "CACHE":
                record["cache"] = dict(field.split("=", 1) for field in fields[1:])
            elif fields[0] == "DONE":
                require(len(fields) >= 9, "malformed DONE")
                nout, prompt = int(fields[1]), int(fields[2])
                pp_ms, tg_ms, finish, cached = float(fields[3]), float(fields[4]), fields[5], int(fields[8])
                name = request["name"]
                require(nout == len(output) and 0 <= nout <= request["maximum"], "DONE output accounting mismatch")
                require(prompt == len(request["ids"]) and 0 <= cached < prompt, "DONE prompt/reuse accounting mismatch")
                if request.get("expected_cached") is not None:
                    require(cached == request["expected_cached"],
                            f"{name}: cached {cached}, expected {request['expected_cached']}")
                if request.get("cancel_after"):
                    require(entry["stopped"] and finish == "cancel", f"{name}: STOP was not acknowledged as cancel")
                    require(0 < nout < request["maximum"], f"{name}: STOP did not interrupt the decode")
                    record["cancel_latency_s"] = stamp - start - record["stop_sent_s"]
                    require(record["cancel_latency_s"] <= self.args.cancel_timeout,
                            f"{name}: cancellation exceeded {self.args.cancel_timeout:g} seconds")
                else:
                    require(nout > 0 and finish in {"length", "stop"}, f"{name}: generation did not complete ({finish})")
                    no_room = request.get("room_end") and any("no room left" in n for n in record.get("notes", []))
                    require(finish != "length" or nout == request["maximum"] or no_room,
                            "length finish before requested output")
                record.update(output_tokens=nout, output_ids=output, output_sha256=ids_hash(output),
                              cached_tokens=cached, processed_tokens=prompt - cached, finish=finish,
                              prefill_ms=pp_ms, decode_ms=tg_ms, wall_s=stamp - start)
                entry["done"] = True
            elif fields[0] == "NOTE":       # (what the engine says about the request: a wait for room, a loop closed)
                record.setdefault("notes", []).append(rest[5:].strip())
                if "t_note_s" not in record:
                    record["t_note_s"] = stamp - start
            else:
                require(fields[0] in {"STAT", "PREFILL_PHASE"}, "unexpected protocol message: " + value)
        self.record.pop("active_request", None)
        records = [entry["record"] for entry in state.values()]
        together = (all("ttft_s" in r for r in records) and
                    max(r["ttft_s"] for r in records) < min(r["wall_s"] for r in records))
        for r in records:
            r["together"] = together
        return records

    def quit(self):
        self.send("QUIT")
        self.proc.stdin.close()  # the native stdin reader also needs EOF
        self.proc.wait(timeout=self.args.shutdown_timeout)
        require(self.proc.returncode == 0, f"normal QUIT exit code {self.proc.returncode}")
        self.record["quit_ok"] = True

    def close(self):
        if self.proc.poll() is None:
            self.record["cleanup_signal"] = "terminate"
            self.proc.terminate()
            try:
                self.proc.wait(timeout=self.args.cleanup_timeout)
            except subprocess.TimeoutExpired:
                self.record["cleanup_signal"] = "kill"
                self.proc.kill(); self.proc.wait(timeout=self.args.cleanup_timeout)
        self.reader.join(timeout=self.args.cleanup_timeout)
        self.monitor_stop.set(); self.monitor.join(timeout=self.args.cleanup_timeout)
        for stream in [self.proc.stdin, self.proc.stdout, self.log, self.protocol, self.commands]:
            if not stream.closed:
                stream.close()
        self.record.update(exit_code=self.proc.returncode, protocol_counts=dict(self.counts),
                           binary_sha256_after=identities(self.config, self.environment))
        with (self.directory / "engine.log").open() as stream:
            self.record["engine_log_tail"] = list(deque(stream, maxlen=40))
        require(self.record["binary_sha256"] == self.record["binary_sha256_after"], "binary/library changed during lifecycle run")


def run(args):
    args.out = args.out.resolve()
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    manifest = json.loads(args.prompts.read_text())
    selected = {c["name"]: c for c in checked_cases(manifest, context,
                [args.base_case, args.prefill_cancel_case], args.output_tokens)}
    base, long_prompt = selected[args.base_case]["ids"], selected[args.prefill_cancel_case]["ids"]
    require(len(long_prompt) > len(base), "prefill cancellation fixture must exceed base prompt length")
    require(0 < args.extension_tokens <= len(base), "invalid extension size")
    extended = base + base[-args.extension_tokens:]
    require(len(extended) + args.output_tokens + 8 <= context, "extension exceeds context")
    require(len(base) + args.cancel_tokens + 8 <= context, "decode cancellation budget exceeds context")
    boundary = None
    if args.boundary_case:
        boundary = checked_cases(manifest, context, [args.boundary_case])[0]
        require(len(boundary["ids"]) + boundary["tokens"] + 8 == context,
                f"boundary case must exactly fill {context} positions including the eight-token reserve")
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, args.out / "config.json")
    shutil.copyfile(args.prompts, args.out / "prompts.json")
    environment = dict(os.environ, **config.get("env", {}))
    environment.pop("MANTIC_NO_REUSE", None)
    environment.update(MANTIC_SLOTS="0", MANTIC_SLOT_KEEP="0")
    for item in args.env:
        key, sep, value = item.partition("=")
        require(bool(key and sep), "--env requires NAME=VALUE")
        environment[key] = value
    require("MANTIC_NO_REUSE" not in environment, "lifecycle reuse test requires MANTIC_NO_REUSE unset")
    score_files = None
    if args.parking and args.parking_logits:   # (the engine scores a request while the targets file names tokens)
        score_files = (args.out / "score-targets.txt", args.out / "score-logits.f32")
        score_files[0].write_text("")
        environment.update(MANTIC_DS41_CACHE_SCORE_TARGETS=str(score_files[0]),
                           MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_files[1]))
    data = {"passed": False, "started_at": time.time(), "context": context, "config": config,
            "config_sha256": digest(args.config), "prompt_manifest_sha256": digest(args.prompts),
            "token_hash_encoding": "UTF-8 comma-separated decimal IDs, no trailing newline",
            "environment_policy": "Enable in-memory reuse; disable disk slots; isolate per-process prefill statistics",
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "processes": [], "steps": [], "output_comparisons": [],
            "numerical_stability": "unverified; lifecycle checks do not replace score/ensemble qualification"}
    engine = None
    def save():
        temp = args.out / "result.tmp"
        temp.write_text(json.dumps(data, indent=2) + "\n"); temp.replace(args.out / "result.json")
    def record(step):
        data["steps"].append(step); save()
        print(json.dumps({k: v for k, v in step.items() if k not in {"output_ids", "pp"}}), flush=True)
        return step
    def compare(reference, observed, strict=True):
        # (strict=False: recorded and shown, never a failure - a pair whose paths differ by design)
        comparison = output_comparison(reference, observed)
        comparison["strict"] = strict
        data["output_comparisons"].append(comparison)
        if not comparison["identical"]:
            data["numerical_stability"] = "unverified: greedy token differences observed; run independent numerical qualification"
        save()
        print(json.dumps({"kind": "output_identity_diagnostic", **comparison,
                          "numerical_stability": "unverified"}), flush=True)
        if args.require_identical_output and strict:
            require(comparison["identical"], observed["name"] + ": strict output identity failed")

    def start(index):
        entry = {"index": index}; data["processes"].append(entry); save()
        process = Engine(config, environment, args.out / f"process-{index}", context, args, entry)
        return process
    try:
        engine = start(0); engine.ready()
        require_requested_calibration(environment, engine.record)
        save()
        record(engine.overflow(base))
        baseline = record(engine.generate("valid_after_overflow", base, args.output_tokens, expected_cached=0))
        record(engine.overflow(base))
        repeat = record(engine.generate("repeat_prefix", base, args.output_tokens, expected_cached=len(base) - 1))
        compare(baseline, repeat)
        record(engine.generate("extend_prefix", extended, args.output_tokens, expected_cached=len(base) - 1))
        record(engine.generate("stop_prefill", long_prompt, args.output_tokens, cancel="prefill"))
        # Suite order matters: the preceding successful extended snapshot, or
        # the cancelled longer snapshot, cannot be a shorter prefix of base.
        # A conversation survives a prompt that does not extend it: an engine with sessions gives that prompt
        # another one, so base resumes from its retained boundary. (An engine that keeps a single live conversation
        # set one of at least 1,024 tokens aside and brought it back; a shorter one was dropped.)
        kept = engine.sessions > 1 or len(extended) > 1024
        recovered = record(engine.generate("valid_after_prefill_stop", base, args.output_tokens,
                                           expected_cached=len(base) - 1 if kept else 0))
        compare(baseline, recovered)
        record(engine.generate("stop_decode", base, args.cancel_tokens, cancel="decode", expected_cached=len(base) - 1))
        recovered = record(engine.generate("valid_after_decode_stop", base, args.output_tokens, expected_cached=len(base) - 1))
        compare(baseline, recovered)
        if args.retained_turns:
            require(args.extension_tokens >= 42, "retained-turn suite requires at least 42 extension tokens")
            record(engine.generate("retain_parent", base, args.output_tokens, expected_cached=len(base) - 1))
            record(engine.generate("disconnect_longer", extended, args.cancel_tokens,
                                   cancel="decode", expected_cached=len(base) - 1))
            shorter = extended[:-41]
            shorter_retry = record(engine.generate("shorter_after_disconnect", shorter, args.output_tokens,
                                   expected_cached=len(base) - 1))
            parent_retry = record(engine.generate("parent_after_branch", base, args.output_tokens,
                                   expected_cached=len(base) - 1))
            record(engine.generate("complete_longer", extended, args.output_tokens,
                                   expected_cached=len(base) - 1))
            shorter_completed = record(engine.generate("shorter_after_completion", shorter, args.output_tokens,
                                   expected_cached=len(base) - 1))
            record(engine.generate("parent_before_prefill_cancel", base, args.output_tokens,
                                   expected_cached=len(base) - 1))
            record(engine.generate("cancel_extension_prefill", extended, args.output_tokens,
                                   cancel="prefill", expected_cached=len(base) - 1))
            parent_cancelled = record(engine.generate("parent_after_extension_cancel", base, args.output_tokens,
                                   expected_cached=len(base) - 1))
            compare(baseline, parent_retry)
            compare(baseline, parent_cancelled)
            compare(shorter_retry, shorter_completed)
        if getattr(args, "generated_turns", False) or environment.get("MANTIC_DS41_CACHE_GENERATED") == "1":
            require(environment.get("MANTIC_DS41_CACHE_GENERATED") == "1", "generated reuse is not enabled")
            for label, budget, cancel in (("odd", 63, None), ("even", 64, None),
                                          ("disconnect", args.cancel_tokens, "decode")):
                seed = record(engine.generate("generated_" + label, base, budget, cancel=cancel,
                                              expected_cached=len(base) - 1))
                require(seed["output_tokens"] > 1, "generated fixture stopped too early")
                continuation = base + seed["output_ids"] + base[-64:]
                result = record(engine.generate("follow_generated_" + label, continuation, args.output_tokens))
                require(len(base) + seed["output_tokens"] - 1 <= result["cached_tokens"] <=
                        len(base) + seed["output_tokens"], "consumed generated tokens were not reused")
                record(engine.generate("return_before_generated_" + label, base, args.output_tokens,
                                       expected_cached=len(base) - 1))
        if getattr(args, "side_requests", False):
            # A prompt that does not extend the conversation (an agent's title, summary or sub-agent request) starts
            # a sequence of its own; the conversation keeps its state and its next turn continues it.
            require(engine.sessions > 1 or len(base) > 1024,
                    "side-request suite needs an engine with sessions, or a base prompt past 1,024 tokens")
            first = next(t for t in long_prompt if t != base[0])
            side = [first] + long_prompt[1:args.side_tokens]
            record(engine.generate("side_parent", base, args.output_tokens, expected_cached=len(base) - 1))
            reference = record(engine.generate("turn_before_side", extended, args.output_tokens,
                                               expected_cached=len(base) - 1))
            record(engine.generate("side_parent_again", base, args.output_tokens, expected_cached=len(base) - 1))
            record(engine.generate("side_request", side, args.output_tokens, expected_cached=0))
            other = [first] + long_prompt[2:args.side_tokens // 2]
            record(engine.generate("second_side_request", other, args.output_tokens, expected_cached=0))
            after = record(engine.generate("turn_after_side", extended, args.output_tokens,
                                           expected_cached=len(base) - 1))
            compare(reference, after)
            again = record(engine.generate("side_parent_after_turn", base, args.output_tokens,
                                           expected_cached=len(base) - 1))
            compare(baseline, again)
        if getattr(args, "sessions", False):
            # SEVERAL CONVERSATIONS AT ONCE - different ones, so that a row read from the wrong conversation would
            # show. All of them in flight together from nothing: every one is read once and keeps its own cache.
            # Then each conversation's same prompt again, from its cached state: alone, and with the others in flight.
            #
            # What must be the same answer, token for token (--require-identical-output): a conversation beside ONE
            # other request and the same conversation beside ALL the others. Both are windows of several columns, and
            # a column's sums are the same in any window of two to eight. Alone against together is shown but is no
            # failure: a request alone takes the one-column kernels, which sum in another order (and with drafts,
            # which steps are windows follows what the drafter proposes).
            count = min(4, engine.sessions)
            require(count >= 2, "the sessions suite needs an engine that runs several requests (READY ... mux=<n>)")
            firsts = [t for t in dict.fromkeys(long_prompt) if t != base[0]][:count]
            require(len(firsts) == count, "the sessions suite needs %d distinct first tokens" % count)

            def conversation(k):   # the base prompt's text, then other stretches of the long prompt's
                own = k > 0 and len(long_prompt) >= (k + 1) * len(base)
                return [firsts[k]] + (long_prompt[k * len(base) + 1:(k + 1) * len(base)] if own else base[1:])
            conversations = [conversation(k) for k in range(count)]
            turns = [ids + base[-args.extension_tokens:] for ids in conversations]
            budget = args.cancel_tokens

            def at_once(name, prompts, cached, stop_first=False):
                steps = engine.generate_many([
                    {"name": f"{name}_{i}", "ids": ids, "maximum": budget, "expected_cached": cached(i),
                     "cancel_after": args.stop_after_tokens if stop_first and i == 0 else None}
                    for i, ids in enumerate(prompts)])
                for step in steps:
                    record(step)
                return steps

            def one_by_one(name, prompts):
                # (joint=1: alone, its tokens take the window several requests share - of one column here)
                return [record(engine.generate(f"{name}_{i}", ids, budget, expected_cached=len(ids) - 1, keys="joint=1"))
                        for i, ids in enumerate(prompts)]

            def beside(name, i, partners, prompts=None):
                # conversation i answers while `partners` answer three times as much: sent first, they are decoding
                # before it starts and after it ends, so every step of its answer has company
                prompts = prompts or conversations
                steps = engine.generate_many(
                    [{"name": f"{name}_{i}_partner_{j}", "ids": prompts[j], "maximum": 3 * budget,
                      "expected_cached": len(prompts[j]) - 1} for j in partners] +
                    [{"name": f"{name}_{i}", "ids": prompts[i], "maximum": budget,
                      "expected_cached": len(prompts[i]) - 1}])
                for step in steps:
                    record(step)
                require(steps[-1]["together"], f"{name}_{i}: the requests did not run side by side")
                return steps[-1]

            record(engine.generate("sessions_cold", base[:64], args.output_tokens, expected_cached=0, fresh=True))
            at_once("session_first", conversations, lambda i: 0)
            alone = one_by_one("session_alone", conversations)
            together = at_once("session_together", conversations, lambda i: len(conversations[i]) - 1)
            for i in range(count):
                compare(alone[i], together[i], strict=False)
            require(together[0]["together"], "the conversations did not run side by side")
            for i in range(min(2, count)):
                others = [j for j in range(count) if j != i]
                compare(beside("session_beside_one", i, others[:1]), beside("session_beside_all", i, others))
            at_once("session_turn_first", turns, lambda i: len(conversations[i]) - 1)
            alone_turn = one_by_one("session_alone_turn", turns)
            together_turn = at_once("session_together_turn", turns, lambda i: len(turns[i]) - 1)
            for i in range(count):
                compare(alone_turn[i], together_turn[i], strict=False)
            # the turn too: beside one partner, its answer beside all of them.  (Not against session_together_turn:
            # four turns sent at once are read one after another, so the first to finish its read decodes its
            # first steps alone, in the one-column kernels - the installed engine of 16 Nov 2026 differs there
            # too, at the same token.)
            for i in range(min(2, count)):
                others = [j for j in range(count) if j != i]
                compare(beside("session_turn_beside_one", i, others[:1], turns),
                        beside("session_turn_beside_all", i, others, turns))
            stopped = at_once("session_beside_stop", turns, lambda i: len(turns[i]) - 1, stop_first=True)
            for i in range(1, count):
                compare(alone_turn[i], stopped[i], strict=False)
            after = record(engine.generate("session_after_stop", turns[0], args.output_tokens))
            require(after["cached_tokens"] >= len(conversations[0]) - 1, "the stopped conversation lost its cache")
        if args.pool_wait:
            # ROOM IN THE CONTEXT POOL.  A request reserves what it may reach, its prompt and its token limit, as
            # the extent the engine's cache arena would give it (rounded up to 1,024 positions); these four
            # conversations' requests reserve half the pool each.  Two of them fit: the third and the fourth wait
            # for the first two to end - the engine says so in a NOTE - and every one of them finishes with its
            # whole answer.  (An engine that lets them all start ends the third with "the context pool is full".)
            # Use a configuration with a small --max-context: the prompts are a quarter of it and more.
            count = min(4, engine.sessions)
            require(count >= 3, "the pool suite needs an engine that runs three requests at once")
            align, pool, budget = 1024, engine.pool, args.cancel_tokens
            require(pool % (2 * align) == 0 and pool // 2 > 2 * align + budget,
                    "the pool suite needs a pool of a few thousand positions, a multiple of 2,048")
            size = pool // 2 - align - budget     # (+ budget + the engine's margin of 12: half the pool exactly)
            require(len(long_prompt) >= size, "the pool suite's prompts are %d tokens: --prefill-cancel-case is "
                    "shorter (use a smaller --max-context)" % size)
            heads = [t for t in dict.fromkeys(long_prompt) if t != long_prompt[0]][:count]
            require(len(heads) == count, "the pool suite needs %d distinct first tokens" % count)
            record(engine.generate("pool_cold", base[:64], args.output_tokens, expected_cached=0, fresh=True))
            steps = engine.generate_many([{"name": f"pool_wait_{k}", "ids": [heads[k]] + long_prompt[1:size],
                                           "maximum": budget, "expected_cached": 0} for k in range(count)])
            for step in steps:
                record(step)
            waited = [any("waits for room" in note for note in step.get("notes", [])) for step in steps]
            require(waited == [False, False] + [True] * (count - 2),
                    "of %d requests that reserve half the pool each, the first two should run and the others wait "
                    "for room: waited %s" % (count, waited))
            first_done = min(step["wall_s"] for step in steps[:2])
            for step in steps[2:]:
                require(step["ttft_s"] > first_done, step["name"] + " answered before a request ahead of it had ended")
            data["pool_wait"] = {"pool": pool, "prompt_tokens": size, "budget": budget, "waited": waited,
                                 "wall_s": [round(step["wall_s"], 3) for step in steps]}
            # WHAT IS RESERVED is the prompt and the first tokens of the answer (32,768 in service; the GEN key
            # room=<n> makes it n here, and n the positions an answer asks for at a time), not all the request may
            # write.  (1) Requests that ask for the whole context and write a few tokens run together: nobody waits.
            # (An engine that reserves prompt + token limit runs them one at a time.)
            waits = lambda step: any("waits for room" in note for note in step.get("notes", []))   # noqa: E731
            require(pool >= 8 * align and len(long_prompt) >= pool // 2 - 2 * align,
                    "the pool suite's growing answers need a pool of 8,192 positions or more and a "
                    "--prefill-cancel-case of half the pool")
            asked = engine.generate_many([{"name": f"pool_ask_{k}", "ids": [heads[k]] + long_prompt[1:align],
                                           "maximum": engine.context - align - 8, "cancel_after": budget,
                                           "keys": "room=512"} for k in range(count)])
            for step in asked:
                record(step)
            require(not any(waits(step) for step in asked) and asked[0]["together"],
                    "requests that ask for the whole context and write %d tokens should run together: waited %s"
                    % (budget, [waits(step) for step in asked]))
            # (2) An answer outgrows its reservation while the pool is held.  `long` reserves 512 tokens of its
            # answer; `whole` beside it reserves its whole answer, and the two reservations are the pool exactly.
            # At about 1,012 tokens `long` asks for more and waits for `whole` to end (a NOTE), then goes on to its
            # limit; `whole` never waits.  (`whole` writes 2,400 tokens: it would have to decode more than twice as
            # fast as `long` to end before `long` asks.)
            size_a, limit_a, limit_b = pool // 2 - 2 * align, 2 * align + 512, 2400
            grown = engine.generate_many([
                {"name": "pool_grow_long", "ids": [heads[0]] + long_prompt[1:size_a], "maximum": limit_a, "keys": "room=512"},
                {"name": "pool_grow_whole", "ids": [heads[1]] + long_prompt[1:size_a], "maximum": limit_b,
                 "keys": "room=%d" % (4 * align)}])
            for step in grown:
                record(step)
            require(waits(grown[0]) and not waits(grown[1]),
                    "an answer that outgrows its reservation beside a pool that is held should wait for room, "
                    "the other should not: waited %s" % [waits(step) for step in grown])
            require([step["output_tokens"] for step in grown] == [limit_a, limit_b],
                    "both answers should reach their limits: %s" % [step["output_tokens"] for step in grown])
            require(grown[0]["wall_s"] > grown[1]["wall_s"], "the answer that waited ended before the one it waited for")
            # (3) Both outgrow their reservations and the pool is theirs alone: neither will end and make room, so
            # the one that started last ends where it stands - finish "length", a NOTE - and the first goes on to
            # its limit.  (Nobody sleeps for ever, and nobody is refused.)
            stuck = engine.generate_many([
                {"name": f"pool_stuck_{k}", "ids": [heads[k]] + long_prompt[1:size_a], "maximum": limit_a,
                 "keys": "room=512", "room_end": True} for k in range(2)])
            for step in stuck:
                record(step)
            require(stuck[0]["output_tokens"] == limit_a and stuck[0]["finish"] == "length",
                    "the request that started first should reach its limit: %d tokens" % stuck[0]["output_tokens"])
            require(stuck[1]["finish"] == "length" and align < stuck[1]["output_tokens"] < limit_a and
                    any("no room left" in note for note in stuck[1].get("notes", [])),
                    "the request that started last should end for room: %d tokens, notes %s"
                    % (stuck[1]["output_tokens"], stuck[1].get("notes", [])))
            data["pool_wait"].update(
                asked_together=asked[0]["together"], grow_tokens=[step["output_tokens"] for step in grown],
                grow_waited=[waits(step) for step in grown], stuck_tokens=[step["output_tokens"] for step in stuck])
        if args.parking:
            # PARKED CONVERSATIONS.  Three conversations of nearly half the pool each, one after another: the pool
            # holds two, so the third one's prompt sends the first to host memory - and the first one's next turn
            # brings it back instead of reading it again (cached: all of it), which sends the second out, and so on.
            # An engine that gives a conversation up for room answers that turn with nothing cached.  With
            # --require-identical-output the turn after a round trip is, token for token, the same turn of the
            # same conversation when it never left (below).  Use a configuration with a small --max-context.
            align, pool, budget = 1024, engine.pool, args.cancel_tokens
            require(pool % (2 * align) == 0 and pool // 2 > 2 * align + budget,
                    "the parking suite needs a pool of a few thousand positions, a multiple of 2,048")
            size = pool // 2 - align - budget
            require(len(long_prompt) >= size, "the parking suite's prompts are %d tokens: --prefill-cancel-case is "
                    "shorter (use a smaller --max-context)" % size)
            heads = [t for t in dict.fromkeys(long_prompt) if t != long_prompt[0]][:3]
            require(len(heads) == 3, "the parking suite needs three distinct first tokens")
            prompts = [[head] + long_prompt[1:size] for head in heads]
            tail = base[-args.extension_tokens:]
            record(engine.generate("park_cold", base[:64], args.output_tokens, expected_cached=0, fresh=True))
            for k, ids in enumerate(prompts):
                record(engine.generate(f"park_first_{k}", ids, budget, expected_cached=0))
            back = [record(engine.generate(f"park_back_{k}", prompts[k] + tail, budget, expected_cached=size - 1))
                    for k in range(2)]
            # A session, too, can be what is missing: with four short other conversations after it the first is the
            # least recently used of five, leaves for the fifth - and its turn brings it back.
            others = [t for t in dict.fromkeys(long_prompt) if t != long_prompt[0] and t not in heads][:4]
            require(len(others) == 4, "the parking suite needs seven distinct first tokens")
            record(engine.generate("park_trip_first", prompts[0], budget, expected_cached=0, fresh=True))
            for k in range(4):
                record(engine.generate(f"park_trip_other_{k}", [others[k]] + base[1:64], args.output_tokens,
                                       expected_cached=0))
            record(engine.generate("park_trip_turn", prompts[0] + tail, budget, expected_cached=size - 1))
            log = (engine.directory / "engine.log").read_text(errors="replace")
            counts = {"parked": log.count(" is parked ("), "back": log.count(" is back (")}
            require(counts["parked"] >= 3 and counts["back"] >= 3,
                    "the engine's log does not show the conversations parked and brought back: %s" % counts)
            data["parking"] = {"pool": pool, "prompt_tokens": size, **counts,
                               "back_prefill_ms": [round(step["prefill_ms"], 1) for step in back]}
        if args.elastic:
            # CONVERSATION MEMORY.  The engine maps a conversation's attention-cache rows as it grows, out of the
            # expert pool's tail, and gives the memory back when the conversation leaves; its log says what the
            # sequences' extents hold and what is mapped after every change.  Four conversations one after
            # another, a turn on each, then a cold start that keeps nothing: what is mapped follows what the
            # conversations hold - up, and down again, with the pool's slot rows where they were.  (An engine that
            # reserves the memory at its load has no such lines; one that never gives it back ends mapped.)
            count = min(engine.sessions, 4)
            size = len(long_prompt) - 1
            heads = [t for t in dict.fromkeys(long_prompt) if t != long_prompt[0]][:count]
            require(len(heads) == count, "the memory suite needs %d distinct first tokens" % count)
            prompts = [[head] + long_prompt[1:size] for head in heads]
            tail = base[-args.extension_tokens:]
            log_path = engine.directory / "engine.log"

            def memory():
                found = ELASTIC_LINE.findall(log_path.read_text(errors="replace"))
                require(found, "the engine's log has no line about the sequences' extents and what is mapped")
                return dict(zip(("positions", "mapped_mb", "rows", "rows_all"), map(int, found[-1])))
            token = ELASTIC_TOKEN.search(log_path.read_text(errors="replace"))
            require(token, "the engine's start lines do not say what a token of a conversation takes")
            per_token, granule_mb = int(token.group(1)), int(token.group(2))
            # (an extent's rows, the row of its open pair and a few rows' pad in each of eight arrays, a granule
            #  begun at either end: what may be mapped beyond the positions' own bytes)
            slack_mb = 4 * 8 * 4 * granule_mb

            def follows(state, what):
                low = state["positions"] * per_token / 1048576
                require(low <= state["mapped_mb"] + 1 and state["mapped_mb"] <= low + slack_mb,
                        "%s: %d MB mapped for extents of %d positions (%.0f MB of rows, %d MB of slack at most)"
                        % (what, state["mapped_mb"], state["positions"], low, slack_mb))

            record(engine.generate("memory_cold", base[:64], args.output_tokens, expected_cached=0, fresh=True))
            cold = memory()
            follows(cold, "after a cold start")
            grown = []
            for k, ids in enumerate(prompts):
                record(engine.generate(f"memory_first_{k}", ids, args.cancel_tokens, expected_cached=0))
                grown.append(memory())
                follows(grown[-1], "conversation %d" % (k + 1))
                require(grown[-1]["positions"] >= (k + 1) * size,
                        "after %d conversations of %d tokens the extents hold %d positions"
                        % (k + 1, size, grown[-1]["positions"]))
            require(all(b["mapped_mb"] > a["mapped_mb"] for a, b in zip([cold] + grown, grown)),
                    "every conversation should have more mapped than the one before: %s"
                    % [g["mapped_mb"] for g in [cold] + grown])
            for k, ids in enumerate(prompts):
                record(engine.generate(f"memory_turn_{k}", ids + tail, args.cancel_tokens, expected_cached=size - 1))
            turned = memory()
            follows(turned, "after a turn on each")
            record(engine.generate("memory_fresh", base[:64], args.output_tokens, expected_cached=0, fresh=True))
            back = memory()
            follows(back, "after the cold start that keeps nothing")
            require(back["mapped_mb"] <= cold["mapped_mb"] + granule_mb and back["rows"] >= cold["rows"],
                    "the conversations left and their memory did not go back to the expert pool: %d MB mapped and "
                    "%d of %d slot rows, %d MB and %d rows before them"
                    % (back["mapped_mb"], back["rows"], back["rows_all"], cold["mapped_mb"], cold["rows"]))
            data["memory"] = {"prompt_tokens": size, "bytes_a_token": per_token, "granule_mb": granule_mb,
                              "cold": cold, "grown": grown, "turned": turned, "back": back}
        if boundary:
            name = "exact_256k" if context == 262144 else "exact_context"
            result = record(engine.generate(name, boundary["ids"], boundary["tokens"]))
            require(result["output_tokens"] == boundary["tokens"], "boundary case did not complete its full output budget")
        engine.quit(); engine.close(); engine = None; save()
        engine = start(1); engine.ready()
        require_requested_calibration(environment, engine.record)
        save()
        restarted = record(engine.generate("valid_after_restart", base, args.output_tokens, expected_cached=0))
        compare(baseline, restarted)
        engine.quit(); engine.close(); engine = None
        if args.parking:
            # THE ROUND TRIP CHANGES NOTHING.  Two engines started for this, each with the same two requests - a
            # conversation, then its next turn - and in the second the turn carries park=1: the conversation leaves
            # for host memory and comes back before the turn goes on with it.  Nothing else differs, so on the 3090
            # alone, where an engine repeats itself, the turns are the same token for token and, with
            # --parking-logits, logit for logit along one continuation.  (A reference with another history proves
            # nothing: the same turn's answer forks at a near tie with what the engine read before - measured
            # 2026-11-17 on the 3090 alone, a mean KL of 2e-4 to 6e-4 between turns of conversations that never left.)
            pair, scores, targets = [], [], back[0]["output_ids"][:48]
            for index, key in ((2, ""), (3, "park=1")):
                engine = start(index); engine.ready()
                record(engine.generate(f"park_exact_first_{index}", prompts[0], budget, expected_cached=0))
                if score_files:
                    score_files[0].write_text(" ".join(map(str, targets)) + "\n")
                    score_files[1].unlink(missing_ok=True)
                pair.append(record(engine.generate(f"park_exact_turn_{index}", prompts[0] + tail, budget,
                                                   expected_cached=size - 1, keys=key)))
                if score_files:
                    scores.append(score_files[1].read_bytes())
                    score_files[0].write_text("")
                    score_files[1].unlink()
                log = (engine.directory / "engine.log").read_text(errors="replace")
                require((" is back (" in log) == bool(key),
                        "park=1 is what sends a conversation out and back, and nothing else here: " + (key or "no key"))
                engine.quit(); engine.close(); engine = None
            compare(pair[0], pair[1])
            if score_files:
                data["parking"]["logits"] = logit_distance(scores[0], scores[1], len(targets))
                save()
                require(data["parking"]["logits"]["identical"] or not args.require_identical_output,
                        "the logits after a round trip are not those of the conversation that stayed: %s"
                        % data["parking"]["logits"])
        if args.think_budget:
            # THE THINKING BUDGET'S CLOSE. On 18 Nov 2026 a budget of 24,576 let the reasoning run to the request's
            # 32,768 tokens with no answer: the forced </think> was dropped and never asked for again. Sampled
            # requests through the speculative decode, each with a budget: the token after budget tokens must be
            # </think> every time (a late close is the engine retrying a dropped one, and also a failure here).
            if engine is None:
                engine = start(len(data["processes"])); engine.ready()
            end = args.think_end if args.think_end is not None else think_end_id(config)
            steps = []
            for budget in args.think_budgets:
                for seed in range(1, args.think_seeds + 1):
                    step = record(engine.generate(f"think_budget_{budget}_seed_{seed}", base, budget + 16,
                                                  sampled_seed=seed, keys=f"think_budget={budget} think_end={end}"))
                    steps.append({"name": step["name"], "budget": budget, "output_ids": step["output_ids"]})
                    data["think_budget"] = think_close_tally(steps, end); save()
            tally = data["think_budget"]
            require(tally["conclusive"] > 0, "no request reached its thinking budget: nothing was checked")
            require(not tally["never"] and not tally["late"],
                    "the thinking budget's close was not the token after the budget: never %s, late %s"
                    % (tally["never"], tally["late"]))
        data["passed"] = True
    except BaseException as exc:
        data["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if engine is not None:
            try:
                engine.close()
            except BaseException as exc:
                data["cleanup_error"] = type(exc).__name__ + ": " + str(exc)
                data["passed"] = False
        data["finished_at"] = time.time(); save()
    return data


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example (run in the configured engine environment):
  flock /tmp/abyss-ds41-gpu.lock python3 tools/check_ds41_lifecycle.py \
    --config config.json --prompts prompts-256k.json --out lifecycle-results

The default suite does not rerun a full-capacity prompt. Add --boundary-case NAME
for a fixture whose prompt + output + 8 equals the configured context (for example,
pp261624 at 256K). Reuse is enabled, disk slots are disabled, and per-process
prefill statistics are redirected into the artifact directory. No service is
stopped: cleanup only signals the exact child process launched by this checker.
Token differences are recorded as unverified numerical stability, not lifecycle
failures: adaptive mixed-lane prefill can vary on unchanged binaries. Use
--require-identical-output only for a deterministic placement configuration;
score/ensemble qualification is a separate acceptance gate.
Artifacts include input config/manifest, effective overrides, SHA256 identities,
full commands/stdout/stderr, prefill JSONL evidence, and atomic result.json.
""")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-case", default="pp4096")
    p.add_argument("--prefill-cancel-case", default="pp32768")
    p.add_argument("--boundary-case", help="optional exact-capacity case: prompt + output + 8 = context")
    p.add_argument("--retained-turns", action="store_true", help="test retained full prompt checkpoints across shortening and cancellation")
    p.add_argument("--generated-turns", action="store_true", help="test generated prefix reuse at both parities and after disconnect")
    p.add_argument("--side-requests", action="store_true",
                   help="test that a conversation survives prompts that do not extend it")
    p.add_argument("--sessions", action="store_true",
                   help="test several conversations in flight together: each keeps its cache and its answers, "
                        "and one stopped among them ends alone")
    p.add_argument("--pool-wait", action="store_true",
                   help="test that requests which together reserve more than the context pool wait for room "
                        "instead of failing (needs a configuration with a small --max-context)")
    p.add_argument("--parking", action="store_true",
                   help="test that a conversation which leaves the context pool for another comes back with its "
                        "cache instead of being read again (needs a configuration with a small --max-context)")
    p.add_argument("--elastic", action="store_true",
                   help="test that the memory mapped for the conversations follows what they hold: it grows with "
                        "them and goes back to the expert pool when they leave (the engine's log lines)")
    p.add_argument("--parking-logits", action="store_true",
                   help="with --parking: compare the turns' logits along one continuation as numbers too")
    p.add_argument("--think-budget", action="store_true",
                   help="test that a thinking budget closes the reasoning at exactly the token after it (sampled "
                        "requests through the speculative decode)")
    p.add_argument("--think-budgets", type=lambda s: [int(x) for x in s.split(",")], default=[64, 512, 4096],
                   help="the budgets the --think-budget suite asks for (comma-separated)")
    p.add_argument("--think-seeds", type=int, default=20, help="sampled requests per budget")
    p.add_argument("--think-end", type=int, help="the </think> token (default: the pack's tokenizer)")
    p.add_argument("--side-tokens", type=int, default=1200, help="length of the side request's prompt")
    p.add_argument("--extension-tokens", type=int, default=64)
    p.add_argument("--output-tokens", type=int, default=4)
    p.add_argument("--cancel-tokens", type=int, default=128)
    p.add_argument("--stop-after-tokens", type=int, default=2)
    p.add_argument("--spec", type=int, choices=[0, 1], default=1)
    p.add_argument("--require-identical-output", action="store_true",
                   help="also reject token differences; use only with deterministic placement")
    p.add_argument("--env", action="append", default=[])
    for name, default in [("ready", 900), ("request", 1800), ("cancel", 5), ("shutdown", 90), ("write", 30), ("cleanup", 15)]:
        p.add_argument(f"--{name}-timeout", type=float, default=default)
    return p


def main():
    p = parser(); args = p.parse_args()
    if any(getattr(args, n + "_timeout") <= 0 for n in ["ready", "request", "cancel", "shutdown", "write", "cleanup"]):
        p.error("timeouts must be positive")
    if args.output_tokens < 1 or not 0 < args.stop_after_tokens < args.cancel_tokens:
        p.error("invalid output/cancellation token budget")
    run(args)


if __name__ == "__main__":
    main()
