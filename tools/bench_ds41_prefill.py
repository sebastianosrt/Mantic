#!/usr/bin/env python3
"""Reproducible GEN benchmark; one engine, immutable prompt IDs, explicit artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import threading
import time

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def host_settings():
    """Record host controls that can affect a mixed CUDA/HIP comparison."""
    values = {"kernel": platform.release()}
    for name in ("/proc/sys/vm/compaction_proactiveness", "/proc/sys/vm/compact_unevictable_allowed",
                 "/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/defrag"):
        try:
            values[name] = Path(name).read_text().strip()
        except OSError:
            values[name] = None
    return values


def resource_sample(pid):
    """Container-wide pressure plus process RSS; never imply other jobs are excluded."""
    sample = {"time": time.time(), "scope": "benchmark container"}
    for name in ["memory.current", "memory.max", "memory.events", "memory.pressure", "io.pressure"]:
        try:
            sample[name] = (Path("/sys/fs/cgroup") / name).read_text().strip()
        except OSError:
            pass
    try:
        sample["process_memory"] = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                                    for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                                    if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:"))}
    except OSError:
        pass
    try:
        sample["process_io"] = {
            key: int(value.strip()) for key, value in
            (line.split(":", 1) for line in Path(f"/proc/{pid}/io").read_text().splitlines())}
    except (OSError, ValueError):
        pass
    try:
        counters = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
        sample["host_compaction"] = {key: int(value) for key, value in counters.items()
                                      if key.startswith("compact_")}
    except (OSError, ValueError):
        pass
    try:
        counters = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
        sample["memory_counters"] = {key: int(value) for key, value in counters.items()
                                     if key.startswith(("pgfault", "pgmajfault", "pgscan", "pgsteal", "workingset"))}
    except (OSError, ValueError):
        pass
    try:
        sample["io.stat"] = Path("/sys/fs/cgroup/io.stat").read_text().strip()
    except OSError:
        pass
    for path in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
        try:
            sample[str(path)] = int(path.read_text())
        except (OSError, ValueError):
            pass
    return sample


def context_from_args(args):
    indices = [i for i, value in enumerate(args) if value == "--max-context"]
    if len(indices) != 1 or indices[0] + 1 >= len(args):
        raise ValueError("config must contain exactly one --max-context value")
    context = int(args[indices[0] + 1])
    if context <= 8:
        raise ValueError("context must exceed the eight-token reserve")
    return context


def ids_hash(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def process_hugepages_kb(pid):
    # Read outside timed requests: smaps_rollup walks page tables on this large model.
    try:
        fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
                      if ":" in line)
        return int(fields["AnonHugePages"].split()[0])
    except (OSError, ValueError, KeyError):
        return None


def checked_cases(manifest, context, names=None, output=None):
    cases = []
    for original in manifest["cases"]:
        if names and original["name"] not in names:
            continue
        case = dict(original)
        ids = case["ids"]
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("prompt IDs must be a nonempty array of nonnegative integers")
        digest = ids_hash(ids)
        if case.get("ids_sha256", digest) != digest:
            raise ValueError("prompt hash mismatch: " + case["name"])
        case["ids_sha256"] = digest
        case["tokens"] = output if output is not None else int(case.get("tokens", 512))
        if case["tokens"] <= 0 or len(ids) + case["tokens"] + 8 > context:
            raise ValueError("prompt/output/reserve exceed context: " + case["name"])
        cases.append(case)
    if not cases or (names and set(names) != {c["name"] for c in cases}):
        raise ValueError("unknown or empty case selection")
    return cases


def scenario_cases(manifest, context, names, output, scenario):
    """Legacy ordering is unchanged; trajectories are fixed append continuations."""
    if scenario not in ("legacy", "prefill-only", "cached-trajectory", "cached-response"):
        raise ValueError("unknown benchmark scenario")
    prefill_only = scenario in ("prefill-only", "cached-trajectory")
    if prefill_only and output not in (None, 1):
        raise ValueError("prefill scenarios require exactly one output token")
    cases = checked_cases(manifest, context, names, 1 if prefill_only else output)
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("duplicate case names")
    if scenario in ("cached-trajectory", "cached-response"):
        previous = None
        for turn, case in enumerate(cases):
            expected = len(previous) - 1 if previous is not None else 0
            if previous is not None and (len(case["ids"]) <= len(previous) or
                                         case["ids"][:expected] != previous[:expected]):
                raise ValueError("cached trajectory must append to the previous fixed prompt")
            if case.get("expected_cached_tokens", expected) != expected:
                raise ValueError("cached trajectory expectation disagrees with its fixed prefix")
            case["expected_cached_tokens"] = expected
            case["trajectory_turn"] = turn
            previous = case["ids"]
    return cases


def request_schedule(cases, warmups, repetitions, scenario):
    if scenario in ("cached-trajectory", "cached-response"):
        return [(case, rep) for rep in range(warmups + repetitions) for case in cases]
    return [(case, rep) for case in cases for rep in range(warmups + repetitions)]


def run(args):
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    scenario = getattr(args, "scenario", "legacy")
    cases = scenario_cases(json.loads(args.prompts.read_text()), context, args.cases, args.output_tokens, scenario)
    if scenario == "prefill-only" and args.reuse:
        raise ValueError("prefill-only requires fresh KV; use cached-trajectory for reuse")
    trajectory = scenario in ("cached-trajectory", "cached-response")
    reuse = args.reuse or trajectory
    args.out.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, **config.get("env", {}))
    if reuse:
        environment.pop("MANTIC_NO_REUSE", None)
    else:
        environment["MANTIC_NO_REUSE"] = "1"
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError("--env requires NAME=VALUE")
        environment[key] = value
    if scenario != "legacy" and (("MANTIC_NO_REUSE" in environment) == reuse):
        raise ValueError("environment override contradicts scenario cache policy")
    calibration = None
    calibration_identity = None
    calibration_requested = bool(environment.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"))
    if scenario != "legacy" or calibration_requested or getattr(args, "record_calibration_identity", False):
        from tools.calibrate_ds41_prefill import prepare_environment
        calibration_identity, calibration = prepare_environment(config, environment, args.out)
    exe = Path(config["exe"])
    library = Path(environment.get("MANTIC_IGPU_LIB", exe.parent / "libmantic_igpu.so"))
    if not library.is_absolute():
        library = Path(config.get("cwd", exe.parent)) / library
    library = library.resolve()
    identities = {}
    for path in {exe, library, exe.parent / "libmantic_igpu.so"}:
        if path.is_file():
            with path.open("rb") as stream:
                identities[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    data = {"context": context, "config": config, "binary_sha256": identities,
            "hip_library_path": str(library),
            "environment_overrides": {k: v for k, v in environment.items() if k.startswith(("MANTIC_", "MANTIC_IGPU_"))},
            "prompt_manifest_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
            "token_hash_encoding": "UTF-8 comma-separated decimal IDs, no trailing newline",
            "reuse": reuse, "warmups": args.warmups, "repetitions": args.repetitions,
            "scenario": scenario, "resets": [],
            "calibration_identity": calibration_identity, "calibration": calibration,
            "host_settings": host_settings(), "host_settings_stable": True,
            "started_at": time.time(), "runs": [], "passed": False}
    profile_path = Path(environment["MANTIC_PREFILL_STATS"]) if environment.get("MANTIC_PREFILL_STATS") else None
    if profile_path is not None and not profile_path.is_absolute():
        profile_path = Path(config.get("cwd", exe.parent)) / profile_path
    if profile_path is not None:
        environment["MANTIC_PREFILL_STATS"] = str(profile_path.resolve())
        data["environment_overrides"]["MANTIC_PREFILL_STATS"] = str(profile_path.resolve())
    profile_new = False

    def save():
        temp = args.out / "result.tmp"
        temp.write_text(json.dumps(data, indent=2) + "\n")
        temp.replace(args.out / "result.json")

    events = queue.Queue()
    proc = None
    reader_thread = None
    monitor_thread = None
    gpu_monitor = None
    gpu_log = None
    monitor_stop = threading.Event()
    host_changed = threading.Event()

    def check_host_settings():
        if host_settings() != data["host_settings"]:
            host_changed.set()
        if host_changed.is_set():
            data["host_settings_stable"] = False
            raise RuntimeError("host settings changed during benchmark")

    try:
        if calibration_requested and (calibration or {}).get("accepted") is not True:
            raise RuntimeError("requested calibration failed Python identity validation")
        if profile_path is not None:
            if profile_path.exists():
                raise ValueError("diagnostic profile must not exist before benchmark launch")
            profile_new = True
        if getattr(args, "gpu_samples", False):
            gpu_log = (args.out / "nvidia.csv").open("w")
            gpu_monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,clocks.sm,"
                 "pcie.link.gen.current,pcie.link.width.current", "--format=csv", "--loop=1"],
                stdout=gpu_log, stderr=subprocess.DEVNULL, env=environment)
        with (args.out / "engine.log").open("w") as log, (args.out / "protocol.log").open("w") as protocol:
            proc = subprocess.Popen([str(exe), *config["args"], "--serve"],
                                    cwd=config.get("cwd", exe.parent), env=environment,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=log, text=True, bufsize=1)

            def monitor():
                with (args.out / "resources.jsonl").open("w") as stream:
                    while True:
                        stream.write(json.dumps(resource_sample(proc.pid)) + "\n")
                        stream.flush()
                        if host_settings() != data["host_settings"]:
                            host_changed.set()
                        if monitor_stop.wait(1):
                            break

            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()

            def read():
                for line in proc.stdout:
                    received = time.perf_counter()
                    if not protocol.closed:
                        protocol.write(line)
                        protocol.flush()
                    events.put((received, line.strip()))
                events.put((time.perf_counter(), None))

            reader_thread = threading.Thread(target=read, daemon=True)
            reader_thread.start()

            def receive():
                timestamp, line = events.get(timeout=args.idle_timeout)
                if line is None or line.startswith("ERR"):
                    raise RuntimeError("engine stopped/refused request: " + repr(line))
                return timestamp, line

            while True:
                _, line = receive()
                if line.startswith("READY "):
                    if int(line.split()[1]) != context:
                        raise RuntimeError("READY capacity differs from config")
                    break
            data["ready"] = line
            if calibration_requested:
                from tools.ds41_calibration_evidence import native_calibration_evidence
                data["calibration_native"] = native_calibration_evidence(
                    calibration, stderr=(args.out / "engine.log").read_text())
            data["hugepages_ready_kb"] = process_hugepages_kb(proc.pid)
            save()
            data["admission_rejections"] = 0
            if trajectory:
                first_tokens = {c["ids"][0] for c in cases}
                reset_token = next(t for t in range(len(first_tokens) + 1) if t not in first_tokens)
                reset_ids = [reset_token] + cases[0]["ids"][1:32]
                data["trajectory_reset_ids"] = reset_ids
            for case, repetition in request_schedule(cases, args.warmups, args.repetitions, scenario):
                    if trajectory and case["trajectory_turn"] == 0:
                        check_host_settings()
                        # fresh=1: the conversation of the repetition before is not kept either (the engine parks a
                        # conversation another prompt replaces and brings it back for a prompt that goes on with it)
                        proc.stdin.write("GEN 1 temperature=0 top_p=1 top_k=0 seed=1017 spec=0 fresh=1 " +
                                         ",".join(map(str, reset_ids)) + "\n")
                        proc.stdin.flush()
                        reset_output = []
                        while True:
                            _, reset_line = receive()
                            reset_fields = reset_line.split()
                            if reset_fields[0] == "T":
                                reset_output.append(int(reset_fields[1]))
                            elif reset_fields[0] == "DONE":
                                break
                        if (int(reset_fields[1]) != 1 or len(reset_output) != 1 or
                                int(reset_fields[2]) != len(reset_ids) or int(reset_fields[8]) != 0):
                            raise RuntimeError("trajectory reset failed its output/cache contract")
                        data["resets"].append({"repetition": repetition, "cached_tokens": 0,
                                               "prompt_ids_sha256": ids_hash(reset_ids),
                                               "output_sha256": ids_hash(reset_output)})
                    check_host_settings()
                    if getattr(args, "admission_checks", False):
                        # Reject exactly one token over capacity before a valid request.
                        # With --reuse this also checks that rejection preserves cached state.
                        too_many = context - len(case["ids"]) - 8 + 1
                        proc.stdin.write(f"GEN {too_many} " + ",".join(map(str, case["ids"])) + "\n")
                        proc.stdin.flush()
                        _, refusal = events.get(timeout=args.idle_timeout)
                        if refusal is None or not refusal.startswith("ERR ") or "context" not in refusal:
                            raise RuntimeError("overflow was not rejected before execution: " + repr(refusal))
                        data["admission_rejections"] += 1
                    sampling = {key: case.get(key, default) for key, default in
                                [("temperature", 0), ("top_p", 1), ("top_k", 0), ("seed", 1017), ("spec", 1)]}
                    options = " ".join(f"{key}={value}" for key, value in sampling.items())
                    start_unix = time.time()
                    start = time.perf_counter()
                    proc.stdin.write(f"GEN {case['tokens']} {options} " + ",".join(map(str, case["ids"])) + "\n")
                    proc.stdin.flush()
                    first = None
                    output = []
                    while True:
                        timestamp, line = receive()
                        fields = line.split()
                        if fields[0] == "T":
                            if first is None:
                                first = timestamp
                            output.append(int(fields[1]))
                        elif fields[0] == "DONE":
                            end = timestamp
                            break
                    n_out, n_prompt, pp_ms, tg_ms = int(fields[1]), int(fields[2]), float(fields[3]), float(fields[4])
                    cached = int(fields[8])
                    if n_prompt != len(case["ids"]) or cached < 0 or cached > n_prompt:
                        raise RuntimeError("invalid engine prompt accounting")
                    if not reuse and cached:
                        raise RuntimeError("unexpected prompt reuse")
                    if trajectory and cached != case["expected_cached_tokens"]:
                        raise RuntimeError("cached trajectory did not restore its exact expected prefix")
                    if n_out != len(output) or not output or fields[5] == "cancel":
                        raise RuntimeError("invalid or incomplete generation")
                    if scenario in ("prefill-only", "cached-trajectory") and n_out != 1:
                        raise RuntimeError("prefill scenario requires exactly one output")
                    record = {"name": case["name"], "repetition": repetition,
                              "started_at": start_unix, "finished_at": start_unix + end - start,
                              "warmup": repetition < args.warmups, "workload": case.get("workload", "unspecified"),
                              "prompt_tokens": n_prompt,
                              "cached_tokens": cached, "processed_tokens": n_prompt - cached,
                              "output_tokens": n_out, "requested_output_tokens": case["tokens"],
                              "prompt_ids_sha256": case["ids_sha256"], "output_sha256": ids_hash(output),
                              "output_ids": output, "sampling": sampling, "prefill_ms": pp_ms, "decode_ms": tg_ms,
                              "prefill_tps": 1000 * (n_prompt - cached) / pp_ms if pp_ms > 0 else None,
                              "decoded_intervals": max(0, n_out - 1),
                              "decode_tps": 1000 * (n_out - 1) / tg_ms if n_out > 1 and tg_ms > 0 else None,
                              "ttft_s": first - start, "wall_s": end - start, "finish": fields[5],
                              "drafts_accepted": int(fields[6]), "drafts_offered": int(fields[7])}
                    if trajectory:
                        record.update(trajectory_turn=case["trajectory_turn"],
                                      expected_cached_tokens=case["expected_cached_tokens"])
                    data["runs"].append(record)
                    # Preserve the failing output for diagnosis. The benchmark
                    # still fails closed and never includes it in speed medians.
                    if scenario == "cached-response" and (n_out != case["tokens"] or fields[5] != "length"):
                        raise RuntimeError("cached response requires the complete fixed output budget")
                    check_host_settings()
                    save()
                    print(json.dumps({k: v for k, v in record.items() if k != "output_ids"}), flush=True)
            data["hugepages_finished_kb"] = process_hugepages_kb(proc.pid)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
            proc.wait(timeout=90)
            if proc.returncode:
                raise RuntimeError(f"engine exit: {proc.returncode}")
            check_host_settings()
            data["medians"] = {}
            for case in cases:
                rows = [r for r in data["runs"] if r["name"] == case["name"] and not r["warmup"]]
                data["medians"][case["name"]] = {
                    key: statistics.median(r[key] for r in rows if r[key] is not None)
                    for key in ["prefill_tps", "decode_tps", "ttft_s", "wall_s"]
                    if any(r[key] is not None for r in rows)}
            data["passed"] = True
    except BaseException as exc:
        data["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if gpu_monitor is not None:
            gpu_monitor.terminate()
            try:
                gpu_monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gpu_monitor.kill()
                gpu_monitor.wait(timeout=5)
        if gpu_log is not None:
            gpu_log.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
                data["forced_cleanup"] = True
        if reader_thread is not None:
            reader_thread.join(timeout=5)
        monitor_stop.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=5)
        if proc is not None:
            for stream in [proc.stdin, proc.stdout]:
                if stream is not None and not stream.closed:
                    stream.close()
        data["engine_exit_code"] = proc.returncode if proc else None
        data["finished_at"] = time.time()
        identity_changed = False
        try:
            after = {}
            for name in identities:
                with Path(name).open("rb") as stream:
                    after[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            data["binary_sha256_after"] = after
            identity_changed = after != identities
        except OSError as error:
            data["binary_identity_error"] = type(error).__name__
            identity_changed = True
        previous_error = data.get("error")
        if identity_changed:
            if previous_error:
                data["prior_error"] = previous_error
            data.update(passed=False, error="binary/library changed during benchmark")
        if profile_new and profile_path.is_file():
            before = profile_path.stat()
            with profile_path.open("rb") as stream:
                profile_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            after = profile_path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                data.update(passed=False, error="diagnostic profile changed while finalizing provenance")
            data["profile_artifacts"] = {str(profile_path.resolve()): {
                "sha256": profile_hash, "bytes": after.st_size, "new_before_launch": True}}
        save()
        if identity_changed and previous_error is None:
            raise RuntimeError(data["error"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--output-tokens", type=int)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--scenario", choices=("legacy", "prefill-only", "cached-trajectory", "cached-response"), default="legacy",
                   help="cached scenarios reset and repeat the ordered chain; cached-response retains the fixed generation budget")
    p.add_argument("--record-calibration-identity", action="store_true",
                   help="record binary, model-file, device and driver identity for an opt-in calibration profile")
    p.add_argument("--admission-checks", action="store_true",
                   help="reject a one-token overflow before every valid generation")
    p.add_argument("--gpu-samples", action="store_true", help="record NVIDIA clocks, utilization and PCIe link")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--idle-timeout", type=float, default=900,
                   help="time without a protocol message; engine progress watchdog remains enabled")
    args = p.parse_args()
    if args.warmups < 0 or args.repetitions < 1 or args.idle_timeout <= 0:
        p.error("invalid repetition/timeout count")
    run(args)


if __name__ == "__main__":
    main()
