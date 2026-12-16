#!/usr/bin/env python3
"""Compare completed DS4.1 benchmark directories; no inference or GPU work is run.

Repeat --baseline DIR and --candidate DIR for the acceptance lengths. Each input
must contain at least one warmup and five measured repetitions, request 512 output
tokens, and disable prefix reuse. EOS may shorten actual output, which is reported.
By default the gate requires 5% geometric-mean prefill time reduction. A >2% per-case prefill,
decode-rate or TTFT regression requires another independent comparison; the CLI
can set the minimum prefill reduction and decode regression limit. Five
repetitions alone do not establish a reproducible regression. Numerical quality
and uncontended execution must be qualified separately.

--parity-only applies the rewrite contract: no required speedup, a complete fixed
output budget, and the 2% repeat threshold for wall time as well as prefill/TTFT.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

try:
    from .bench_ds41_prefill import context_from_args, ids_hash
except ImportError:
    from bench_ds41_prefill import context_from_args, ids_hash


METRICS = ("prefill_ms", "prefill_tps", "decode_tps", "ttft_s", "wall_s", "draft_acceptance")
HASH = re.compile(r"[0-9a-f]{64}\Z")


def legacy_name(key):
    """A frozen Abyss variable under its Mantic name: STRATA_GLM_X is MANTIC_X, any other STRATA_X is MANTIC_X."""
    for old in ("STRATA_GLM_", "STRATA_"):
        if key.startswith(old):
            return "MANTIC_" + key[len(old):]
    return key


def digest(value):
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise ValueError("missing or invalid SHA256 identity")
    return value


def number(value, label, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("invalid " + label)
    return value


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid " + label)
    return value


def summary(values):
    values = [x for x in values if x is not None]
    return {"count": len(values), "median": statistics.median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


class Inputs:
    def __init__(self):
        self.files = {}

    def read(self, path):
        raw = path.read_bytes()
        self.files[path] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8")

    def verify(self):
        for path, expected in self.files.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("input changed during comparison: " + str(path))


def resource_report(folder, inputs):
    report = {"scope": "Entire process interval, including load and warmup; cgroup/AMD/NVIDIA samples may include other jobs."}
    path = folder / "resources.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in inputs.read(path).splitlines() if line.strip()]
        if not rows:
            raise ValueError("empty resource telemetry: " + str(path))
        memory, rss, hwm, amd, events = [], [], [], defaultdict(list), []
        for row in rows:
            if "memory.current" in row:
                memory.append(integer(int(row["memory.current"]), "cgroup memory"))
            for key, dest in (("VmRSS", rss), ("VmHWM", hwm)):
                if key in row.get("process_memory", {}):
                    value, unit = row["process_memory"][key].split()
                    if unit != "kB":
                        raise ValueError("unknown process memory unit")
                    dest.append(integer(int(value), key) * 1024)
            for key, value in row.items():
                if key.endswith("/gpu_busy_percent"):
                    if number(value, "AMD utilization") > 100:
                        raise ValueError("invalid AMD utilization")
                    amd[key].append(value)
            if "memory.events" in row:
                pairs = [line.split() for line in row["memory.events"].splitlines()]
                counters = {k: integer(int(v), "memory event counter") for k, v in pairs}
                if events and (counters.keys() != events[-1].keys() or
                               any(counters[k] < events[-1][k] for k in counters)):
                    raise ValueError("memory event counters reset or changed keys")
                events.append(counters)
        report["resources"] = {"samples": len(rows), "peak_cgroup_bytes": max(memory, default=None),
                               "peak_rss_bytes": max(rss, default=None), "peak_hwm_bytes": max(hwm, default=None),
                               "amd_utilization_percent": {k: summary(v) for k, v in amd.items()},
                               "memory_events_delta": {k: events[-1][k] - events[0][k] for k in events[0]} if events else None}
    else:
        report["resources"] = None
    path = folder / "nvidia.csv"
    if path.exists():
        rows = list(csv.DictReader(io.StringIO(inputs.read(path)), skipinitialspace=True))
        if not rows:
            raise ValueError("empty NVIDIA telemetry: " + str(path))
        devices = defaultdict(lambda: defaultdict(list))
        names = {"utilization.gpu": "utilization_percent", "memory.used": "memory_MiB", "power.draw": "power_W",
                 "clocks.current.sm": "sm_MHz", "clocks.sm": "sm_MHz",
                 "pcie.link.gen.current": "pcie_generation", "pcie.link.width.current": "pcie_width"}
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("incomplete NVIDIA sample")
            device = str(integer(int(row["index"]), "NVIDIA device"))
            for key, raw in row.items():
                metric = names.get(key.split(" [", 1)[0].strip())
                if metric is None or raw.strip() in ("N/A", "[N/A]", "[Not Supported]"):
                    continue
                value = float(raw.split()[0])
                devices[device][metric].append(number(value, "NVIDIA " + metric))
        report["nvidia"] = {device: {k: summary(v) for k, v in metrics.items()}
                            for device, metrics in devices.items()}
    else:
        report["nvidia"] = None
    return report


def load_run(folder, inputs, *, minimum_repetitions=5, output_tokens=512):
    folder = Path(folder).resolve()
    data = json.loads(inputs.read(folder / "result.json"))
    if (data.get("passed") is not True or data.get("error") or data.get("forced_cleanup") or
            type(data.get("engine_exit_code")) is not int or data["engine_exit_code"] != 0):
        raise ValueError("benchmark did not complete cleanly: " + str(folder))
    if number(data["finished_at"], "finish time") < number(data["started_at"], "start time"):
        raise ValueError("benchmark has invalid completion time")
    capacity = integer(data["context"], "context capacity", 262144)
    config = data["config"]
    if context_from_args(config["args"]) != capacity or data["ready"].split()[:2] != ["READY", str(capacity)]:
        raise ValueError("configured/ready/reported capacity differs")
    if data.get("reuse") is not False:
        raise ValueError("acceptance requires fresh prefill")
    warmups, repetitions = integer(data["warmups"], "warmups", 1), integer(data["repetitions"], "repetitions", minimum_repetitions)
    identity = data["binary_sha256"]
    binary = digest(identity[config["exe"]])
    namespace = config.get("reference_namespace", "mantic")
    if namespace not in ("mantic", "strata"):
        raise ValueError("unknown benchmark engine namespace")
    library_name = "libabyss_igpu.so" if namespace == "strata" else "libmantic_igpu.so"
    library_path = data.get("hip_library_path", str(Path(config["exe"]).parent / library_name))
    library = digest(identity[library_path])
    if namespace == "strata":
        frozen = json.loads(inputs.read(Path(__file__).resolve().parents[1] / "rollback/reference/manifest.json"))["files"]
        if binary != frozen["strata"] or library != frozen["libabyss_igpu.so"]:
            raise ValueError("legacy benchmark is not the frozen Abyss checkpoint")
    digest(data["prompt_manifest_sha256"])
    # The harness records effective STRATA variables separately from the config.
    env = dict(config.get("env", {}), **data["environment_overrides"])
    config_hash = hashlib.sha256(json.dumps({"args": config["args"], "env": env}, sort_keys=True).encode()).hexdigest()
    normalized_env = {legacy_name(key): value for key, value in env.items()}
    # Library bytes are validated above; its location necessarily changes in the extraction.
    normalized_env.pop("MANTIC_IGPU_LIB", None)
    rewrite_contract = {"args": config["args"], "env": normalized_env, "host": data.get("host_settings")}
    cases = defaultdict(list)
    for original in data["runs"]:
        row = dict(original)
        name = row["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("invalid case name")
        prompt = integer(row["prompt_tokens"], "prompt length", 1)
        if (integer(row["cached_tokens"], "cached tokens") != 0 or
                integer(row["processed_tokens"], "processed tokens") != prompt or
                integer(row["requested_output_tokens"], "requested output tokens") != output_tokens):
            raise ValueError("cached/incomplete prompt or unexpected output budget")
        if prompt + output_tokens + 8 > capacity:
            raise ValueError("prompt/output/reserve exceed capacity")
        digest(row["prompt_ids_sha256"])
        count = integer(row["output_tokens"], "output count", 1)
        if (count > output_tokens or row["finish"] not in ("length", "stop", "eos") or
                (row["finish"] == "length" and count != output_tokens)):
            raise ValueError("invalid or truncated generation")
        if (len(row["output_ids"]) != count or any(type(t) is not int or t < 0 for t in row["output_ids"]) or
                digest(row["output_sha256"]) != ids_hash(row["output_ids"])):
            raise ValueError("output IDs/count/hash mismatch")
        for key in ("prefill_ms", "decode_ms", "prefill_tps", "decode_tps", "ttft_s", "wall_s"):
            number(row[key], key, positive=True)
        if row["ttft_s"] > row["wall_s"]:
            raise ValueError("TTFT exceeds total request time")
        # Legacy reports timed all outputs. New reports start at the first token.
        intervals = count
        if "decoded_intervals" in row:
            intervals = integer(row["decoded_intervals"], "decode intervals")
            if intervals != count - 1:
                raise ValueError("inconsistent decode interval accounting")
        for key, expected in (("prefill_tps", 1000 * prompt / row["prefill_ms"]),
                              ("decode_tps", 1000 * intervals / row["decode_ms"])):
            if not math.isclose(row[key], expected, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("inconsistent " + key + " accounting")
        accepted = integer(row["drafts_accepted"], "accepted drafts")
        offered = integer(row["drafts_offered"], "offered drafts")
        if accepted > offered:
            raise ValueError("accepted drafts exceed offered drafts")
        row["draft_acceptance"] = accepted / offered if offered else None
        rep = integer(row["repetition"], "repetition")
        if rep >= warmups + repetitions or type(row["warmup"]) is not bool or row["warmup"] != (rep < warmups):
            raise ValueError("invalid warmup/repetition accounting")
        row["source_directory"] = str(folder)
        cases[name].append(row)
    if not cases:
        raise ValueError("benchmark has no cases")
    for rows in cases.values():
        if sorted(r["repetition"] for r in rows) != list(range(warmups + repetitions)):
            raise ValueError("incomplete or duplicate repetitions")
        if len({(r["prompt_tokens"], r["prompt_ids_sha256"]) for r in rows}) != 1:
            raise ValueError("fixture changed within case")
    metadata = {"directory": str(folder), "binary_sha256": binary, "library_sha256": library,
                "engine_namespace": namespace,
                "rewrite_contract": rewrite_contract, "host_settings_stable": data.get("host_settings_stable"),
                "config_sha256": config_hash, "manifest_sha256": data["prompt_manifest_sha256"],
                "telemetry": resource_report(folder, inputs)}
    return capacity, (binary, library, config_hash), cases, metadata


def summarize_runs(rows):
    offered, accepted = sum(r["drafts_offered"] for r in rows), sum(r["drafts_accepted"] for r in rows)
    return {"count": len(rows), "metrics": {k: summary([r[k] for r in rows]) for k in METRICS},
            "actual_output_tokens": summary([r["output_tokens"] for r in rows]),
            "output_counts": [r["output_tokens"] for r in rows],
            "finish_counts": dict(Counter(r["finish"] for r in rows)),
            "eos_runs": sum(r["finish"] in ("eos", "stop") for r in rows),
            "drafts_accepted": accepted, "drafts_offered": offered,
            "draft_acceptance_weighted": accepted / offered if offered else None,
            "output_hash_counts": dict(Counter(r["output_sha256"] for r in rows))}


def compare(baseline_dirs, candidate_dirs, *, minimum_prefill_reduction=.05, decode_regression_limit=.02,
            minimum_repetitions=5, output_tokens=512, parity_only=False):
    for value in (minimum_prefill_reduction, decode_regression_limit):
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError("performance thresholds must be finite fractions in [0, 1)")
    if not baseline_dirs or not candidate_dirs:
        raise ValueError("both cohorts are required")
    paths = [Path(p).resolve() for p in [*baseline_dirs, *candidate_dirs]]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate benchmark directory")
    inputs, cohorts, metadata, capacities = Inputs(), {}, {}, set()
    for label, folders in (("baseline", baseline_dirs), ("candidate", candidate_dirs)):
        cases, identities, sources = defaultdict(list), set(), []
        for folder in folders:
            capacity, identity, loaded, source = load_run(folder, inputs, minimum_repetitions=minimum_repetitions, output_tokens=output_tokens)
            if label == "candidate" and source["engine_namespace"] != "mantic":
                raise ValueError("only the baseline may use the frozen Abyss checkpoint")
            if parity_only and any(row["output_tokens"] != output_tokens or row["finish"] != "length"
                                   for rows in loaded.values() for row in rows):
                raise ValueError("rewrite parity requires the complete fixed output budget")
            capacities.add(capacity)
            identities.add(identity)
            sources.append(source)
            for name, rows in loaded.items():
                cases[name].extend(rows)
        if len(identities) != 1:
            raise ValueError("binary/library/configuration differs within " + label + " cohort")
        cohorts[label], metadata[label] = cases, sources
    if parity_only:
        sources = [source for cohort in metadata.values() for source in cohort]
        if any(not source["rewrite_contract"]["host"] or source["host_settings_stable"] is not True
               for source in sources):
            raise ValueError("rewrite parity requires recorded stable host settings")
        contracts = {json.dumps(source["rewrite_contract"], sort_keys=True) for source in sources}
        if len(contracts) != 1:
            raise ValueError("rewrite model, environment or host settings differ beyond the namespace/library path")
    if len(capacities) != 1 or cohorts["baseline"].keys() != cohorts["candidate"].keys():
        raise ValueError("cohort capacities or case matrices differ")
    results, ratios, repeat = {}, [], []
    for name in sorted(cohorts["baseline"]):
        sides = {label: cohort[name] for label, cohort in cohorts.items()}
        if len({(r["prompt_tokens"], r["prompt_ids_sha256"]) for rows in sides.values() for r in rows}) != 1:
            raise ValueError("baseline/candidate fixture differs for " + name)
        counts = {(sum(not r["warmup"] for r in rows), sum(r["warmup"] for r in rows)) for rows in sides.values()}
        if len(counts) != 1:
            raise ValueError("baseline/candidate repetition counts differ for " + name)
        result = {"prompt_tokens": sides["baseline"][0]["prompt_tokens"],
                  "prompt_ids_sha256": sides["baseline"][0]["prompt_ids_sha256"], "requested_output_tokens": output_tokens}
        for label, rows in sides.items():
            result[label] = {"measured": summarize_runs([r for r in rows if not r["warmup"]]),
                             "warmups": summarize_runs([r for r in rows if r["warmup"]]),
                             "first_warmup_per_process": [{"source_directory": r["source_directory"],
                                                           **summarize_runs([r])} for r in rows if r["repetition"] == 0]}
        bm, cm = (result[label]["measured"]["metrics"] for label in ("baseline", "candidate"))
        changes = {k: cm[k]["median"] / bm[k]["median"] - 1 for k in METRICS
                   if k != "draft_acceptance"}
        result["candidate_relative_change"] = changes
        ratios.append(cm["prefill_ms"]["median"] / bm["prefill_ms"]["median"])
        regressions = [("prefill_ms", changes["prefill_ms"]),
                       ("decode_tps", -changes["decode_tps"]), ("ttft_s", changes["ttft_s"])]
        if parity_only:
            regressions.append(("wall_s", changes["wall_s"]))
        for metric, degradation in regressions:
            limit = decode_regression_limit if metric == "decode_tps" else .02
            if degradation > limit + 1e-12:
                repeat.append({"case": name, "metric": metric, "degradation_fraction": degradation,
                               "status": "requires_independent_repeat"})
        results[name] = result
    reduction = 1 - math.exp(statistics.mean(math.log(r) for r in ratios))
    speed_passed = parity_only or reduction >= minimum_prefill_reduction - 1e-12
    inputs.verify()
    return {"schema_version": 1, "context": capacities.pop(), "cases": results, "sources": metadata,
            "input_sha256": {str(p): h for p, h in inputs.files.items()},
            "geometric_mean_prefill_time_reduction": reduction, "prefill_speed_gate_passed": speed_passed,
            "parity_only": parity_only,
            "thresholds": {"minimum_prefill_time_reduction": None if parity_only else minimum_prefill_reduction,
                           "per_case_regression_requires_repeat": .02,
                           "decode_regression_requires_repeat": decode_regression_limit},
            "repeat_required": repeat, "passed": speed_passed and not repeat,
            "status": "requires_repeat" if repeat else "passed" if speed_passed else "prefill_speed_gate_failed",
            "scope": "Performance comparison only. Five repetitions do not establish reproducibility; repeat flagged cases independently. "
                     "Numerical quality and uncontended execution require separate evidence. Actual EOS output counts may differ."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-prefill-reduction", type=float, default=.05,
                        help="minimum time reduction as a fraction (0.25 means 25%%)")
    parser.add_argument("--decode-regression-limit", type=float, default=.02,
                        help="decode slowdown requiring an independent repeat, as a fraction")
    parser.add_argument("--parity-only", action="store_true",
                        help="require rewrite parity without a speedup target; also gate total wall time")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    try:
        report = compare(args.baseline, args.candidate, minimum_prefill_reduction=args.minimum_prefill_reduction,
                         decode_regression_limit=args.decode_regression_limit, parity_only=args.parity_only)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        report = {"passed": False, "status": "invalid_inputs", "error": str(error)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: report.get(k) for k in ("passed", "status", "error", "geometric_mean_prefill_time_reduction", "repeat_required")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
