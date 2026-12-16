"""Paired screening of one frozen sessions workload. Run per length and mode.

This is throughput evidence only. Keep approximate modes, score comparisons
and end-to-end agent task checks separate. Repeated --pair arguments should
come from independent processes with alternating launch order.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def positive(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid or empty interval")
    return value


def rates(level, closed, rounds):
    n = level["sessions"]
    if n < 1 or len(level["cases"]) != n:
        raise ValueError("wrong number of sessions")
    if closed:
        rows = level["requests"]
        if {(r["session"], r["turn"]) for r in rows} != {(i, j) for i in range(n) for j in range(11)} or len(rows) != n * 11:
            raise ValueError("need a fresh turn and ten continuations per session")
        if any(r["finish"] not in ("stop", "length") or r["generated"] < 1 or
               not 0 <= r["cached"] <= r["prompt_tokens"] or (r["turn"] == 0 and r["cached"]) or
               not 0 <= r["sent_s"] < r["done_s"] for r in rows):
            raise ValueError("invalid turn or warm initial prompt")
        elapsed = positive(max(r["done_s"] for r in rows) - min(r["sent_s"] for r in rows))
        for i in range(n):
            stream = sorted((r for r in rows if r["session"] == i), key=lambda r: r["turn"])
            if any(a["done_s"] > b["sent_s"] for a, b in zip(stream, stream[1:])):
                raise ValueError("concurrent turns within the same session")
        return {"turns_per_min": len(rows) * 60 / elapsed,
                "generated": sum(r["generated"] for r in rows),
                "output_tok_s": sum(r["generated"] for r in rows) / elapsed,
                "misses": sum(bool(r["turn"]) and not r["cached"] for r in rows),
                "waits": sum(r["waited"] for r in rows),
                "max_gap_ms": max(r["longest_gap_ms"] for r in rows)}
    turns = level["turns"]
    if not turns or len(turns) != rounds or any(t["sessions_with_intervals"] != n or not t["together"]
                                              or len(t["requests"]) != n for t in turns):
        raise ValueError("missing simultaneous decode interval")
    intervals = [t["together"] for t in turns]
    if any(len(i["each_tok_s"]) != n or min(i["each_tok_s"]) <= 0 for i in intervals):
        raise ValueError("a client made no progress in the common interval")
    return {"aggregate_tok_s": sum(positive(i["tokens"]) for i in intervals) /
            sum(positive(i["span_s"]) for i in intervals),
            "slowest_tok_s": min(min(i["each_tok_s"]) for i in intervals)}


def stable_power_limits(run):
    if "power_limits_w" not in run:
        return []
    limits = run["power_limits_w"]
    if (not isinstance(limits, list) or not limits or len(limits) != 2 * len(run["levels"]) or
            not isinstance(limits[0], list) or not limits[0] or
            not all(type(w) in (float, int) and math.isfinite(w) and w > 0 for w in limits[0]) or
            any(sample != limits[0] for sample in limits)):
        raise ValueError("missing or unstable NVIDIA power limit readings")
    return limits[0]


def compare(pairs):
    if not pairs:
        raise ValueError("no measurements")
    contract = None
    results = {}
    seen = set()
    identities = {}
    power = None
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("each pair needs a control and a candidate")
        for side, run in enumerate(pair):
            if run["mode"] not in ("closed-loop", "synchronized"):
                raise ValueError("unknown mode")
            current = stable_power_limits(run)
            if power is not None and current != power:
                raise ValueError("NVIDIA power limits differ between runs")
            power = current
            signature = [run[k] for k in ("mode", "manifest_sha256", "options", "max_new", "ask", "rounds", "engine_sessions")]
            signature.append([(lv["sessions"], lv["cases"]) for lv in run["levels"]])
            if not run["levels"] or (contract is not None and signature != contract):
                raise ValueError("workload, levels or sampler changed")
            contract = signature
            if run["run_id"] in seen:
                raise ValueError("repeated run")
            seen.add(run["run_id"])
            identity = (run["config_sha256"], run["binary_sha256"])
            if identities.setdefault(side, identity) != identity:
                raise ValueError("mixed configurations or binaries on the same side")
            if run.get("calibration") is not None and not run["calibration"].get("accepted"):
                raise ValueError("prefill calibration rejected")
        closed = pair[0]["mode"] == "closed-loop"
        rounds = pair[0]["rounds"]
        key = "turns_per_min" if closed else "aggregate_tok_s"
        for a, b in zip(pair[0]["levels"], pair[1]["levels"], strict=True):
            left, right = (rates(x, closed, rounds) for x in (a, b))
            delta = right[key] / left[key] - 1
            results.setdefault(a["sessions"], []).append(dict(control=left, candidate=right, change=delta))
    report = {}
    for n, rows in results.items():
        changes = [r["change"] for r in rows]
        gain = statistics.median(changes)
        samples = len(rows)
        report[n] = dict(metric=key, pairs=rows, median_change=gain,
                         worst_change=min(changes), enough_pairs=samples >= 5, screen_gain=gain >= .05,
                         all_positive=min(changes) > 0, regression=min(changes) < -.05,
                         decode_target_observed=not closed and gain >= .15)
    return report


def session_table(runs):
    """Pool simultaneous intervals within a run, then take medians across processes."""
    if not runs:
        raise ValueError("no measurements")
    seen = set()
    contract = None
    columns = {}
    for run in runs:
        if run["mode"] != "closed-loop" or not run["levels"] or run["run_id"] in seen:
            raise ValueError("expected independent closed-loop measurements")
        seen.add(run["run_id"])
        if run.get("calibration") is not None and not run["calibration"].get("accepted"):
            raise ValueError("prefill calibration rejected")
        signature = [run[k] for k in ("manifest_sha256", "options", "max_new", "config_sha256", "binary_sha256")]
        signature.extend([stable_power_limits(run), [(l["sessions"], l["cases"], len(l["decode_rounds"]))
                                                      for l in run["levels"]]])
        if contract is not None and signature != contract:
            raise ValueError("incompatible measurement conditions")
        contract = signature
        if len(set(level["sessions"] for level in run["levels"])) != len(run["levels"]):
            raise ValueError("repeated session level")
        for level in run["levels"]:
            turns = level["decode_rounds"]
            if rates(level, True, 10)["misses"] or any(
                    r["cached"] <= 0 or r["finish"] not in ("stop", "length")
                    for turn in turns for r in turn["requests"]):
                raise ValueError("incomplete or uncached follow-up")
            decode = rates(dict(level, turns=turns), False, len(turns))
            fresh = [r for r in level["requests"] if r["turn"] == 0]
            start = min(r["sent_s"] for r in fresh)
            if any(not 0 <= r["first_token_s"] <= r["done_s"] - r["sent_s"] for r in fresh):
                raise ValueError("invalid first token time")
            elapsed = positive(max(r["sent_s"] + r["first_token_s"] for r in fresh) - start)
            prefill = sum(positive(r["prompt_tokens"]) for r in fresh) / elapsed
            columns.setdefault(level["sessions"], []).append((elapsed, prefill, decode["aggregate_tok_s"]))
    lines = ["| Sessions | Time to first token | Prefill tok/s | Decode tok/s |", "| ---: | ---: | ---: | ---: |"]
    for n, rows in sorted(columns.items()):
        seconds, prefill, decode = map(statistics.median, zip(*rows))
        lines.append(f"| {n} | {seconds:.2f} s | {prefill:.1f} | {decode:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pair", nargs=2, metavar=("CONTROL", "CANDIDATE"), type=Path, action="append")
    modes.add_argument("--table", nargs="+", type=Path, help="closed-loop JSON runs with synchronized decode rounds")
    args = parser.parse_args()
    if args.table:
        print(session_table([json.loads(p.read_text()) for p in args.table]))
        return
    print(json.dumps(compare([[json.loads(p.read_text()) for p in pair] for pair in args.pair]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
