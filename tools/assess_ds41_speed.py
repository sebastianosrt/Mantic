#!/usr/bin/env python3
"""Strict mixed-length throughput gate, separate from numerical qualification."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compare_ds41_prefill import compare


PRIMARY_LENGTHS = {4096, 32768, 130560}
COMPACTION_CONTROL = "/proc/sys/vm/compaction_proactiveness"
CONTROLS = {
    "MANTIC_PREFILL_EXECUTOR",
    "MANTIC_PREFILL_EXECUTOR_MAX_TOKENS",
    "MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS",
    "MANTIC_PREFILL_EXECUTOR_CALIBRATION", "MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID",
    "MANTIC_DS41_ENGRAM_IO",
    "MANTIC_DS41_CACHE_GENERATED",
    "MANTIC_DS41_PREFILL_JOIN_CUT",
    "MANTIC_DS41_PREFILL_TRIM_TAIL", "MANTIC_PREFILL_IGPU_WAIT_US",
    "MANTIC_DS41_SAMPLE_BATCH", "MANTIC_DS41_VERIFY_BATCH", "MANTIC_DS41_SPEC_COST",
    "MANTIC_RAM_THP",  # allocation policy; model weights and expert routing are still invariant
}
BOOLEAN_CONTROLS = {"MANTIC_DS41_SAMPLE_BATCH", "MANTIC_DS41_VERIFY_BATCH", "MANTIC_DS41_SPEC_COST",
                    "MANTIC_DS41_CACHE_GENERATED",
                    "MANTIC_DS41_PREFILL_JOIN_CUT", "MANTIC_DS41_PREFILL_TRIM_TAIL"}


def validate_controls(env):
    if env.get("MANTIC_PREFILL_EXECUTOR", "legacy") not in ("legacy", "overlap", "balanced", "balanced-v2"):
        raise ValueError("unknown executor mode")
    if env.get("MANTIC_DS41_ENGRAM_IO", "legacy") not in ("legacy", "coordinated"):
        raise ValueError("unknown Engram IO mode")
    if any(env.get(k, "0") not in ("0", "1") for k in BOOLEAN_CONTROLS):
        raise ValueError("invalid boolean control")
    for name, maximum, label in (("MANTIC_PREFILL_EXECUTOR_MAX_TOKENS", 262144, "executor token limit"),
                                 ("MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS", 3600000, "executor cooldown time limit"),
                                 ("MANTIC_PREFILL_IGPU_WAIT_US", 2000, "HIP mutex wait limit")):
        value = env.get(name, "0")
        if not isinstance(value, str) or not value or not value.isascii() or not value.isdigit() or int(value) > maximum:
            raise ValueError("invalid " + label)
DIAGNOSTICS = {
    "MANTIC_PROF", "MANTIC_PREFILL_PROF", "MANTIC_PREFILL_STATS",
    "MANTIC_PREFILL_TRACE", "MANTIC_DS41_SPEC_STATS", "MANTIC_DS41_VERIFY_STATS",
    "MANTIC_DS41_EXPERT_DETAIL_LAYER",
    "MANTIC_DS41_DENSE_DETAIL_LAYER",
    "MANTIC_DS41_CACHE_SCORE_TARGETS", "MANTIC_DS41_CACHE_SCORE_LOGITS", "MANTIC_DS4_DSPARK_FORCE",
    "MANTIC_ROUTE_LOG", "MANTIC_DS4_DSPARK_LOG",
    "MANTIC_DS41_INDEX_CAPTURE", "MANTIC_DS41_TRACE_ROWS",
    "MANTIC_GAP_PROF", "MANTIC_SVC_STAT", "MANTIC_SPEC_PROF", "MANTIC_IGPU_POKE_STAT",
    "MANTIC_DS4_DSPARK_PROF", "MANTIC_IGPU_FUSED_CHECK", "MANTIC_IGPU_TEST_STALL",
    "MANTIC_IGPU_TEST_ROWS_FAIL", "MANTIC_STALL_TEST", "MANTIC_PREFILL_LIGHT_CHECK",
    "MANTIC_DS4_WIN_COLS_CHECK", "MANTIC_IGPU_DISPATCH_STATS",
    "MANTIC_IGPU_ROWS_REFUSAL_STATS",
}


def assess(baseline, candidate, *, screen=False, require_both=False, compaction_control=False):
    output = 256 if screen else 512
    report = compare(baseline, candidate, minimum_prefill_reduction=0,
                     decode_regression_limit=.05, minimum_repetitions=2 if screen else 5,
                     output_tokens=output)
    manifests, contracts, samplings, intervals, workloads = set(), set(), {}, [], {}
    host_contracts = set()
    cohort_hosts = {"baseline": set(), "candidate": set()}
    for label, folder in [("baseline", p) for p in baseline] + [("candidate", p) for p in candidate]:
        path = Path(folder).resolve() / "result.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != report["input_sha256"][str(path)]:
            raise ValueError("benchmark changed after validation")
        data = json.loads(raw)
        host = data.get("host_settings")
        if host is not None:
            if not isinstance(host, dict) or not host or data.get("host_settings_stable") is not True:
                raise ValueError("invalid or unstable host settings")
        elif not screen:
            raise ValueError("acceptance requires explicit host settings")
        cohort_hosts[label].add(json.dumps(host, sort_keys=True))
        host_contract = dict(host) if host is not None else None
        if compaction_control:
            expected = "20" if label == "baseline" else "0"
            if host_contract is None or host_contract.pop(COMPACTION_CONTROL, None) != expected:
                raise ValueError("declared compaction control requires baseline 20 and candidate 0")
        host_contracts.add(json.dumps(host_contract, sort_keys=True))
        manifests.add(data["prompt_manifest_sha256"])
        env = dict(data["config"].get("env", {}), **data["environment_overrides"])
        validate_controls(env)
        # Several native switches enable profiling by presence, even at "0".
        if any(key in env for key in DIAGNOSTICS):
            raise ValueError("instrumented runs cannot qualify performance")
        contracts.add(json.dumps({"args": data["config"]["args"],
                                  "env": {k: v for k, v in env.items() if k not in CONTROLS}}, sort_keys=True))
        intervals.append((data["started_at"], data["finished_at"], label))
        for row in data["runs"]:
            if row["output_tokens"] != output or row["finish"] != "length":
                raise ValueError("acceptance requires the complete fixed output budget")
            sampling = row.get("sampling")
            if not isinstance(sampling, dict) or set(sampling) != {"temperature", "top_p", "top_k", "seed", "spec"}:
                raise ValueError("explicit sampling provenance is required")
            key = row["name"]
            signature = json.dumps(sampling, sort_keys=True)
            if key in samplings and samplings[key] != signature:
                raise ValueError("sampling changed for " + key)
            samplings[key] = signature
            workload = row.get("workload", "unspecified")
            if key in workloads and workloads[key] != workload:
                raise ValueError("workload category changed")
            workloads[key] = workload
    if len(manifests) != 1 or len(contracts) != 1:
        raise ValueError("model/configuration/fixture contract changed beyond the declared controls")
    if len(host_contracts) != 1 or any(len(values) != 1 for values in cohort_hosts.values()):
        raise ValueError("host settings differ between benchmark cohorts")
    ordered = sorted(intervals)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("benchmark processes overlap")
    primary = {k: v for k, v in report["cases"].items() if v["prompt_tokens"] in PRIMARY_LENGTHS and workloads[k] in ("code", "prose")}
    lengths = {v["prompt_tokens"] for v in primary.values()}
    if not screen and lengths != PRIMARY_LENGTHS:
        raise ValueError("acceptance requires 4K, 32K and 130560-token cases")
    if not screen and any({workloads[k] for k, v in primary.items() if v["prompt_tokens"] == length}
                          != {"code", "prose"} for length in PRIMARY_LENGTHS):
        raise ValueError("acceptance requires code and prose at each primary length")
    if not primary:
        raise ValueError("no primary benchmark cases")
    # Equal weight by length, and by workload within each length. Extra cases
    # at one length cannot silently give that length greater influence.
    gains, regressions = {}, []
    for metric in ("prefill_tps", "decode_tps"):
        logs = []
        for length in sorted(lengths):
            categories = {workloads[k] for k, v in primary.items() if v["prompt_tokens"] == length}
            workload_logs = []
            for workload in sorted(categories):
                ratios = [1 + v["candidate_relative_change"][metric] for k, v in primary.items()
                          if v["prompt_tokens"] == length and workloads[k] == workload]
                workload_logs.append(statistics.mean(math.log(r) for r in ratios))
            logs.append(statistics.mean(workload_logs))
        gains[metric] = math.exp(statistics.mean(logs))
        for name, case in report["cases"].items():
            ratio = 1 + case["candidate_relative_change"][metric]
            if ratio < .95 - 1e-12:
                regressions.append({"case": name, "metric": metric, "ratio": ratio})
    target = 1.05 if screen else 1.15
    eligible = [key for key, value in gains.items() if value >= target - 1e-12]
    return {"schema": 1, "passed": len(eligible) >= (2 if require_both else 1) and not regressions,
            "screen": screen, "require_both": require_both,
            "target_ratio": target, "geometric_mean_speed_ratios": gains,
            "eligible_metrics": eligible, "regressions": regressions,
            "primary_cases": sorted(primary), "comparison": report,
            "host_settings": {label: json.loads(next(iter(values))) for label, values in cohort_hosts.items()},
            "compaction_control": compaction_control,
            "process_intervals": ordered, "process_order": [x[2] for x in ordered],
            "scope": ("Combined engine and declared host-tuning performance; do not attribute the whole gain to engine code. "
                      if compaction_control else "Engine performance with matched host settings. ") +
                     "Independent confirmation, quality and lifecycle gates remain separate."}


def confirmed(first, second):
    if first.get("screen") or second.get("screen"):
        raise ValueError("screens cannot establish the 15 percent target")
    if first.get("require_both") != second.get("require_both"):
        raise ValueError("confirmation changed the required phases")
    if first["primary_cases"] != second["primary_cases"]:
        raise ValueError("confirmation changed the workload matrix")
    if first.get("host_settings") != second.get("host_settings"):
        raise ValueError("confirmation changed host settings")
    if first.get("compaction_control") != second.get("compaction_control"):
        raise ValueError("confirmation changed declared host control")
    a, b = first["comparison"], second["comparison"]
    if set(a["input_sha256"]) & set(b["input_sha256"]):
        raise ValueError("confirmation must use independent benchmark processes")
    if first["process_order"] != list(reversed(second["process_order"])):
        raise ValueError("confirmation must reverse the cohort order")
    intervals = sorted(first["process_intervals"] + second["process_intervals"])
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("confirmation processes must be independent and disjoint")
    for name in first["primary_cases"]:
        if (a["cases"][name]["prompt_ids_sha256"], a["cases"][name]["prompt_tokens"]) != (
                b["cases"][name]["prompt_ids_sha256"], b["cases"][name]["prompt_tokens"]):
            raise ValueError("confirmation changed fixture identity")
    for side in ("baseline", "candidate"):
        def identities(report):
            return {(x["binary_sha256"], x["library_sha256"], x["config_sha256"], x["manifest_sha256"])
                    for x in report["sources"][side]}
        if identities(a) != identities(b):
            raise ValueError("confirmation changed " + side + " identity")
    common = sorted(set(first["eligible_metrics"]) & set(second["eligible_metrics"]))
    return {"passed": first["passed"] and second["passed"] and bool(common),
            "confirmed_metrics": common, "initial": first, "confirmation": second}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "confirmation-baseline", "confirmation-candidate"):
        p.add_argument("--" + name, action="append", type=Path, required=name in ("baseline", "candidate"))
    p.add_argument("--screen", action="store_true")
    p.add_argument("--require-both", action="store_true", help="require the target gain in both prefill and decode")
    p.add_argument("--compaction-control", action="store_true",
                   help="declare a host-tuning experiment: baseline compaction_proactiveness=20, candidate=0; all other host settings must match")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("output already exists")
    try:
        report = assess(args.baseline, args.candidate, screen=args.screen, require_both=args.require_both,
                        compaction_control=args.compaction_control)
        if args.confirmation_baseline or args.confirmation_candidate:
            report = confirmed(report, assess(args.confirmation_baseline or [], args.confirmation_candidate or [],
                                             require_both=args.require_both, compaction_control=args.compaction_control))
        elif not args.screen:
            report["initial_passed"] = report["passed"]
            report["passed"] = False
            report["status"] = "independent_confirmation_required"
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as e:
        report = {"passed": False, "status": "invalid_inputs", "error": str(e)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: report.get(k) for k in ("passed", "status", "error", "geometric_mean_speed_ratios", "confirmed_metrics")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
