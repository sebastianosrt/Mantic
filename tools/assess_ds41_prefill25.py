#!/usr/bin/env python3
"""Independent, counterbalanced 25% fresh-prefill and cached-TTFT gates.

Each block JSON has fresh/cached objects, each containing baseline and candidate
arrays of two benchmark directories. Each directory is a separate process with
the complete case matrix. The process order must be ABBA or BAAB. Confirmation
must reverse the order and use new processes with unchanged identities.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.assess_ds41_speed import CONTROLS, DIAGNOSTICS, PRIMARY_LENGTHS, validate_controls
from tools.bench_ds41_prefill import context_from_args, ids_hash
from tools.calibrate_ds41_prefill import canonical, identity_id, validate as validate_calibration
from tools.compare_ds41_prefill import Inputs, digest, integer, number
from tools.ds41_calibration_evidence import native_calibration_evidence

METRICS = ("prefill_tps", "ttft_s", "wall_s")


def backing_matched(values):
    return bool(values) and max(values) - min(values) <= max(64 * 1024, .10 * max(values))


def speed_ratio(candidate, baseline, metric):
    return candidate / baseline if metric == "prefill_tps" else baseline / candidate


def load(folder, inputs, scenario, minimum_repetitions, *, screen=False):
    folder = Path(folder).resolve()
    data = json.loads(inputs.read(folder / "result.json"))
    if (data.get("passed") is not True or data.get("error") or data.get("forced_cleanup") or
            type(data.get("engine_exit_code")) is not int or data["engine_exit_code"] != 0):
        raise ValueError("benchmark did not complete cleanly")
    if data.get("scenario") != scenario or data.get("reuse") != (scenario == "cached-trajectory"):
        raise ValueError("benchmark scenario/cache contract differs")
    if data["context"] != 262144 or context_from_args(data["config"]["args"]) != 262144 or data["ready"].split()[:2] != ["READY", "262144"]:
        raise ValueError("original 262144 context contract changed")
    warmups = integer(data["warmups"], "warmups", 1)
    repetitions = integer(data["repetitions"], "repetitions", minimum_repetitions)
    start, end = number(data["started_at"], "start"), number(data["finished_at"], "end")
    if end <= start:
        raise ValueError("invalid process interval")
    host = data.get("host_settings")
    if not isinstance(host, dict) or not host or data.get("host_settings_stable") is not True:
        raise ValueError("missing or unstable host settings")
    config = data["config"]
    env = dict(config.get("env", {}), **data["environment_overrides"])
    validate_controls(env)
    if any(k in env for k in DIAGNOSTICS):
        raise ValueError("instrumented runs cannot qualify performance")
    binary = digest(data["binary_sha256"][config["exe"]])
    library = digest(data["binary_sha256"][data.get("hip_library_path", str(Path(config["exe"]).parent / "libmantic_igpu.so"))])
    manifest = digest(data["prompt_manifest_sha256"])
    calibration = data.get("calibration") or {}
    if env.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION") and calibration.get("accepted") is not True:
        raise ValueError("unvalidated calibration artifact")
    if calibration.get("accepted"):
        current = data.get("calibration_identity") or {}
        artifact_path = Path(calibration["source"])
        artifact = json.loads(inputs.read(artifact_path))
        validate_calibration(artifact, current)
        if (calibration.get("identity_id") != artifact["identity_id"] or
                calibration.get("source_sha256") != inputs.files[artifact_path] or
                current["engine_sha256"] != binary or current["hip_sha256"] != library):
            raise ValueError("calibration identity provenance disagrees")
        try:
            native = native_calibration_evidence(calibration, stderr=inputs.read(folder / "engine.log"))
        except (OSError, UnicodeError, RuntimeError) as error:
            raise ValueError("missing or invalid native calibration acceptance evidence") from error
        if data.get("calibration_native") != native:
            raise ValueError("native calibration acceptance evidence disagrees with engine log")
    runtime = data.get("calibration_identity")
    if runtime is None and not screen:
        raise ValueError("qualification requires full runtime identity")
    if runtime is not None:
        identity_id(runtime)
        if runtime["engine_sha256"] != binary or runtime["hip_sha256"] != library:
            raise ValueError("runtime identity disagrees with binaries")
    contract = canonical({"args": config["args"], "env": {k: v for k, v in env.items() if k not in CONTROLS}})
    effective = canonical({k: v for k, v in env.items() if k not in
                           {"MANTIC_PREFILL_EXECUTOR_CALIBRATION", "MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID",
                            "MANTIC_NO_REUSE"}})
    identity = (binary, library, canonical(config["args"]), effective, calibration.get("source_sha256"),
                canonical(runtime) if runtime is not None else None)
    runtime_contract = canonical({k: v for k, v in runtime.items() if k not in ("engine_sha256", "hip_sha256")}) if runtime else None
    hugepages = [data.get(k) for k in ("hugepages_ready_kb", "hugepages_finished_kb")]
    if not screen:
        if any(type(x) is not int or x < 0 for x in hugepages):
            raise ValueError("qualification requires actual huge-page observations")
        if not backing_matched(hugepages):
            raise ValueError("huge-page backing changed during benchmark")
    cases = defaultdict(list)
    for row in data["runs"]:
        name = row["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("invalid case name")
        prompt = integer(row["prompt_tokens"], "prompt tokens", 1)
        cached = integer(row["cached_tokens"], "cached tokens")
        if cached >= prompt or row["processed_tokens"] != prompt - cached or prompt + 9 > data["context"]:
            raise ValueError("invalid newly processed token accounting")
        if scenario == "prefill-only" and cached != 0:
            raise ValueError("fresh prefill reused tokens")
        if scenario == "cached-trajectory" and cached != row.get("expected_cached_tokens"):
            raise ValueError("unexpected cached trajectory prefix")
        if row["output_tokens"] != 1 or row["requested_output_tokens"] != 1 or len(row["output_ids"]) != 1 or row["finish"] not in ("length", "eos", "stop"):
            raise ValueError("prefill comparison requires exactly one output token")
        if any(type(x) is not int or x < 0 for x in row["output_ids"]) or digest(row["output_sha256"]) != ids_hash(row["output_ids"]):
            raise ValueError("output token/hash mismatch")
        digest(row["prompt_ids_sha256"])
        for key in (*METRICS, "prefill_ms"):
            number(row[key], key, positive=True)
        if row["ttft_s"] > row["wall_s"] or not math.isclose(row["prefill_tps"], 1000 * (prompt - cached) / row["prefill_ms"], rel_tol=1e-9):
            raise ValueError("invalid prefill or TTFT accounting")
        sampling = row.get("sampling")
        if not isinstance(sampling, dict) or set(sampling) != {"temperature", "top_p", "top_k", "seed", "spec"}:
            raise ValueError("missing sampling provenance")
        rep = integer(row["repetition"], "repetition")
        if rep >= warmups + repetitions or type(row["warmup"]) is not bool or row["warmup"] != (rep < warmups):
            raise ValueError("invalid warmup/repetition")
        cases[name].append(row)
    if not cases:
        raise ValueError("empty benchmark")
    summaries, fixtures = {}, {}
    for name, rows in cases.items():
        if sorted(r["repetition"] for r in rows) != list(range(warmups + repetitions)):
            raise ValueError("incomplete or duplicated repetitions")
        signatures = {canonical({k: r.get(k) for k in ("prompt_tokens", "cached_tokens", "prompt_ids_sha256", "sampling", "workload", "trajectory_turn")}) for r in rows}
        if len(signatures) != 1:
            raise ValueError("fixture/cache/sampling changed within case")
        fixtures[name] = json.loads(signatures.pop())
        summaries[name] = {k: statistics.median(r[k] for r in rows if not r["warmup"]) for k in METRICS}
    if scenario == "cached-trajectory":
        turns = sorted((r["trajectory_turn"], name) for name, r in fixtures.items())
        if [t for t, _ in turns] != list(range(len(turns))) or fixtures[turns[0][1]]["cached_tokens"] != 0:
            raise ValueError("invalid trajectory turn ordering")
        for (_, previous), (_, current) in zip(turns, turns[1:]):
            if fixtures[current]["cached_tokens"] != fixtures[previous]["prompt_tokens"] - 1:
                raise ValueError("trajectory cached count does not match previous prompt")
        expected = [(name, rep) for rep in range(warmups + repetitions) for _, name in turns]
        if [(r["name"], r["repetition"]) for r in data["runs"]] != expected:
            raise ValueError("cached benchmark repeated turns instead of entire trajectories")
        resets = data.get("resets", [])
        reset_hash = ids_hash(data.get("trajectory_reset_ids", []))
        if len(resets) != warmups + repetitions or any(r.get("repetition") != i or r.get("cached_tokens") != 0 or r.get("prompt_ids_sha256") != reset_hash for i, r in enumerate(resets)):
            raise ValueError("missing or invalid trajectory reset evidence")
    return {"directory": str(folder), "interval": [start, end], "host": host, "identity": identity,
            "contract": contract, "manifest": manifest, "fixtures": fixtures, "medians": summaries,
            "runtime_contract": runtime_contract, "hugepages_kb": hugepages,
            "args": config["args"], "environment": env,
            "warmups": warmups, "repetitions": repetitions}


def assess_block(block, *, screen=False, baseline_identity=None, baseline_config=None):
    inputs = Inputs()
    phases, intervals, paths = {}, [], set()
    all_hosts = set()
    cohort_identities = {"baseline": set(), "candidate": set()}
    actual_hugepages = []
    if not screen and (baseline_identity is None or baseline_config is None):
        raise ValueError("qualification requires approved baseline identity and configuration manifests")
    for phase, scenario in (("fresh", "prefill-only"), ("cached", "cached-trajectory")):
        spec = block[phase]
        sides = {}
        for label in ("baseline", "candidate"):
            if len(spec[label]) != 2:
                raise ValueError("each block needs two independent processes per cohort")
            sides[label] = []
            for folder in spec[label]:
                path = Path(folder).resolve()
                if path in paths:
                    raise ValueError("duplicate benchmark process")
                paths.add(path)
                item = load(path, inputs, scenario, 1 if screen else 3, screen=screen)
                if label == "baseline" and baseline_identity is not None and baseline_config is not None:
                    hashes = baseline_identity["binary_sha256"]
                    def approved(name):
                        matches = [v for k, v in hashes.items() if Path(k).name == name]
                        if len(matches) != 1:
                            raise ValueError("ambiguous approved baseline binary manifest")
                        return digest(matches[0])
                    if item["identity"][:2] != (approved("mantic"), approved("libmantic_igpu.so")):
                        raise ValueError("baseline differs from approved deployment binary")
                    actual_env = {k: v for k, v in item["environment"].items() if k != "MANTIC_NO_REUSE"}
                    approved_env = {k: v for k, v in baseline_config.get("env", {}).items() if k != "MANTIC_NO_REUSE"}
                    if item["args"] != baseline_config["args"] or actual_env != approved_env:
                        raise ValueError("baseline differs from approved deployment configuration")
                    if actual_env.get("MANTIC_PREFILL_EXECUTOR") != "balanced" or actual_env.get("MANTIC_DS41_ENGRAM_IO", "legacy") != "legacy":
                        raise ValueError("baseline must retain repaired balanced executor and legacy Engram")
                sides[label].append(item)
                cohort_identities[label].add(canonical(item["identity"]))
                actual_hugepages.extend(x for x in item["hugepages_kb"] if type(x) is int and x >= 0)
                intervals.append((*item["interval"], label, phase))
                all_hosts.add(canonical(item["host"]))
            sides[label].sort(key=lambda x: x["interval"][0])
            if len({canonical(s["identity"]) for s in sides[label]}) != 1:
                raise ValueError("cohort binary/configuration/calibration identity changed")
        sources = sides["baseline"] + sides["candidate"]
        if any(s["fixtures"] != sources[0]["fixtures"] or s["manifest"] != sources[0]["manifest"] or s["contract"] != sources[0]["contract"] for s in sources):
            raise ValueError("model/fixture/sampling/cache contract differs beyond declared controls")
        if len({s["runtime_contract"] for s in sources if s["runtime_contract"] is not None}) > 1:
            raise ValueError("model/device/driver identity differs between cohorts")
        if len({(s["warmups"], s["repetitions"]) for s in sources}) != 1:
            raise ValueError("cohort repetition counts differ")
        order = [label for _, label in sorted((x["interval"][0], label) for label, rr in sides.items() for x in rr)]
        if order not in (["baseline", "candidate", "candidate", "baseline"], ["candidate", "baseline", "baseline", "candidate"]):
            raise ValueError("comparison block must be counterbalanced ABBA or BAAB")
        fixtures = sources[0]["fixtures"]
        if not screen and phase == "fresh":
            for length in PRIMARY_LENGTHS:
                if {r["workload"] for r in fixtures.values() if r["prompt_tokens"] == length} != {"code", "prose"}:
                    raise ValueError("fresh acceptance requires code and prose at 4K, 32K, and 130560")
        if not screen and phase == "cached" and sum(r["cached_tokens"] > 0 for r in fixtures.values()) < 3:
            raise ValueError("cached acceptance requires at least three continuation turns")
        drift, cases = [], {}
        for name in fixtures:
            for label, runs in sides.items():
                for metric in METRICS:
                    a, b = (r["medians"][name][metric] for r in runs)
                    ratio = max(a, b) / min(a, b)
                    if ratio > 1.05 + 1e-12:
                        drift.append({"case": name, "cohort": label, "metric": metric, "ratio": ratio})
            ratios = {metric: [speed_ratio(sides["candidate"][i]["medians"][name][metric],
                                          sides["baseline"][i]["medians"][name][metric], metric) for i in range(2)]
                      for metric in METRICS}
            cases[name] = {"fixture": fixtures[name], "paired_speed_ratios": ratios,
                           "speed_ratios": {k: math.exp(statistics.mean(math.log(x) for x in v)) for k, v in ratios.items()}}
        if phase == "fresh":
            groups = defaultdict(list)
            for case in cases.values():
                f = case["fixture"]
                if f["prompt_tokens"] not in PRIMARY_LENGTHS or f["workload"] not in ("code", "prose"):
                    continue
                groups[(f["prompt_tokens"], f["workload"])].append(math.log(case["speed_ratios"]["prefill_tps"]))
            if not groups:
                raise ValueError("no primary fresh-prefill cases")
            by_length = defaultdict(list)
            for (length, _), values in groups.items():
                by_length[length].append(statistics.mean(values))
            gain = math.exp(statistics.mean(statistics.mean(v) for v in by_length.values()))
        else:
            logs = [math.log(c["speed_ratios"]["ttft_s"]) for c in cases.values() if c["fixture"]["cached_tokens"] > 0]
            if not logs:
                raise ValueError("no cached continuation measurements")
            gain = math.exp(statistics.mean(logs))
        phases[phase] = {"order": order, "sources": sides, "cases": cases, "aa_drift": drift, "speed_ratio": gain}
    ordered = sorted(intervals)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("benchmark processes overlap")
    if len(all_hosts) != 1:
        raise ValueError("host settings differ")
    if any(len(ids) != 1 for ids in cohort_identities.values()):
        raise ValueError("fresh/cached cohort binary or effective configuration changed")
    if not screen and not backing_matched(actual_hugepages):
        raise ValueError("huge-page backing differs materially between processes")
    inputs.verify()
    drift = any(p["aa_drift"] for p in phases.values())
    return {"schema": 1, "screen": screen, "valid_comparison": not drift,
            "passed": not drift and all(p["speed_ratio"] >= 1.25 - 1e-12 for p in phases.values()),
            "status": "aa_drift_rejected" if drift else "measured", "target_ratio": 1.25,
            "phases": phases, "process_intervals": ordered,
            "input_sha256": {str(p): h for p, h in inputs.files.items()}, "host_settings": json.loads(all_hosts.pop()),
            "approved_baseline": {"identity": baseline_identity, "configuration": baseline_config},
            "hugepages_kb": actual_hugepages}


def confirmed(first, second):
    if first["screen"] or second["screen"]:
        raise ValueError("screens cannot qualify the 25 percent target")
    if set(first["input_sha256"]) & set(second["input_sha256"]):
        raise ValueError("confirmation must use independent processes")
    if first["host_settings"] != second["host_settings"]:
        raise ValueError("confirmation host settings changed")
    if first.get("approved_baseline") != second.get("approved_baseline"):
        raise ValueError("confirmation approved baseline changed")
    hugepages = first["hugepages_kb"] + second["hugepages_kb"]
    if not backing_matched(hugepages):
        raise ValueError("confirmation huge-page backing changed materially")
    intervals = sorted(first["process_intervals"] + second["process_intervals"])
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("confirmation process intervals overlap")
    regressions = []
    for phase in ("fresh", "cached"):
        a, b = first["phases"][phase], second["phases"][phase]
        if a["order"] != list(reversed(b["order"])):
            # ABBA is palindromic: reverse the cohort that starts the block.
            opposite = ["candidate" if x == "baseline" else "baseline" for x in a["order"]]
            if b["order"] != opposite:
                raise ValueError("confirmation must reverse the starting cohort")
        elif a["order"] == b["order"]:
            raise ValueError("confirmation must reverse the starting cohort")
        if a["cases"].keys() != b["cases"].keys():
            raise ValueError("confirmation case matrix changed")
        for label in ("baseline", "candidate"):
            if a["sources"][label][0]["identity"] != b["sources"][label][0]["identity"]:
                raise ValueError("confirmation cohort identity changed")
        for name in a["cases"]:
            if a["cases"][name]["fixture"] != b["cases"][name]["fixture"]:
                raise ValueError("confirmation fixture/cache/sampling changed")
            for metric in METRICS:
                ratios = a["cases"][name]["paired_speed_ratios"][metric] + b["cases"][name]["paired_speed_ratios"][metric]
                if sum(x < .98 - 1e-12 for x in ratios) >= 2:
                    regressions.append({"phase": phase, "case": name, "metric": metric, "paired_speed_ratios": ratios})
    return {"schema": 1, "passed": first["passed"] and second["passed"] and not regressions,
            "target_ratio": 1.25, "aa_drift_limit": .05, "repeatable_regression_limit": .02,
            "hugepage_matching": {"relative_tolerance": .10, "absolute_tolerance_kib": 64 * 1024},
            "regressions": regressions, "initial": first, "confirmation": second,
            "scope": "Fresh prefill throughput and cached inverse TTFT independently. Decode, coding quality and lifecycle qualification remain separate."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--baseline-identity", type=Path, help="approved archived deployment binary identity manifest")
    parser.add_argument("--baseline-config", type=Path, help="approved repaired deployment configuration")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        approved = {"baseline_identity": json.loads(args.baseline_identity.read_text()) if args.baseline_identity else None,
                    "baseline_config": json.loads(args.baseline_config.read_text()) if args.baseline_config else None}
        report = assess_block(json.loads(args.initial.read_text()), screen=args.screen, **approved)
        if args.confirmation:
            report = confirmed(report, assess_block(json.loads(args.confirmation.read_text()), **approved))
        elif not args.screen:
            report.update(initial_passed=report["passed"], passed=False, status="independent_confirmation_required")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        report = {"passed": False, "status": "invalid_inputs", "error": str(exc)}
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report.get(k) for k in ("passed", "status", "error")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
