"""Compare paired throughput or capacity runs, checking inputs, reuse and outputs."""
import argparse
import hashlib
import math
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


DEFAULT_LENGTHS = {"throughput": [4096, 16384, 32768], "sustained": [4096],
                   "capacity": [65536, 131072, 261120]}


def case_matrix(plan):
    """Expected groups in emission order, including warmup and capacity fills."""
    suite, repeats = plan["suite"], range(plan["repeats"])
    if suite not in DEFAULT_LENGTHS:
        raise ValueError(f"Unknown paired suite {suite}")
    if suite == "throughput":
        yield (None, 1, "warmup", 0)
    lengths = plan["lengths"]
    if suite == "capacity" and lengths[-1] == 261120:
        lengths = [*lengths, 262112]
    for size in lengths:
        if suite == "capacity":
            full = size == 262112
            for j in range(4):
                yield (size, 1, "fill" if full else "warm", j)
            for n in ([4] if full else range(1, 5)):
                for rep in repeats:
                    yield (size, n, "full" if full else "steady", rep)
        elif suite == "sustained":
            for n in range(1, 4):
                yield (size, n, "fresh", 0)
                for rep in repeats:
                    yield (size, n, "arrival", rep)
        else:
            for n in range(1, plan["sessions"] + 1):
                yield (size, n, "fresh", 0)
                for rep in repeats:
                    yield (size, n, "steady", rep)
                if plan["arrivals"] and n < plan["sessions"]:
                    yield (size, n, "arrival", 0)
                for rep in repeats:
                    yield (size, n, "followup", rep)


def run_manifest(directory, plan):
    raw = (directory / "results.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    cases = [(r.get("size"), r["count"], r["case"], r.get("rep", 0)) for r in rows]
    if cases != list(case_matrix(plan)):
        raise ValueError(f"Incomplete or unexpected case matrix in {directory}")
    for row in rows:
        if len(row["streams"]) != row["count"] + (row["case"] == "arrival"):
            raise ValueError(f"Missing streams in {directory}")
        for stream in row["streams"]:
            if not all(key in stream for key in ("limit", "sampler", "options")):
                raise ValueError(f"Incomplete request identity in {directory}")
    return dict(version=1, exit_code=0, plan=plan, groups=len(rows),
                build=json.loads((directory / "build.json").read_text()),
                results_sha256=hashlib.sha256(raw).hexdigest())


def check_manifest(directory, legacy):
    path = directory / "run.json"
    if not path.exists():
        if legacy:
            return None
        raise ValueError(f"Missing completed run manifest in {directory}")
    manifest = json.loads(path.read_text())
    plan = manifest["plan"]
    if manifest != run_manifest(directory, plan):
        raise ValueError(f"Run manifest mismatch in {directory}")
    return plan


def load_runs(directory):
    runs = {}
    for line in (directory / "results.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["case"] == "warmup":
            continue
        key = (item["size"], item["count"], item["case"], item.get("rep", 0))
        if key in runs:
            raise ValueError(f"Duplicate measurement {key} in {directory}")
        if item["case"] == "arrival" and not item["prompt_slices"]:
            raise ValueError(f"Missing prompt overlap in {directory}")
        if item["case"] in ("arrival", "steady") and not item["overlap"]:
            raise ValueError(f"Missing decode overlap in {directory}")
        runs[key] = item
    if not runs:
        raise ValueError(f"No measurements in {directory}")
    return runs


def identity(item):
    return [(s["agent"], s["length"], s["sampled"], s["ids_sha256"], s["reused"], s["finish"], s["tokens"],
             s.get("limit"), s.get("sampler"), s.get("options"))
            for s in item["streams"]]


def metrics(item):
    values = {"turns_min": item["turns_min"],
              "last_ttft_ms": max(s["ttft_ms"] for s in item["streams"])}
    if item["case"] in ("fresh", "warm", "fill", "followup"):
        values["prefill_tok_s"] = item["fresh_tok_s"]
    if item["case"] == "arrival":
        prompt = item["streams"][-1]
        active = item["streams"][:-1]
        values["arrival_ttft_ms"] = prompt["ttft_ms"]
        values["prompt_slices"] = item["prompt_slices"]
        # Exclude generation before the arrival and after its first token.
        # BLOCK is an interrupted layer, only PP certifies completed input.
        start = prompt["sent"]
        end = min(prompt["times"][0], min(s["times"][-1] for s in active))
        if end <= start:
            raise ValueError("No generation during arrival")
        done = max((n for t, n in prompt.get("progress", []) if t <= end), default=0)
        values["overlap_prompt_tokens"] = done
        values["overlap_prompt_tok_s"] = done / (end - start)
        # Include gaps straddling a boundary. Clipping them hides the
        # interruption seen by an existing client during a long prefill.
        gaps = [sorted(1000 * (v-u) for u, v in zip(s["times"], s["times"][1:])
                       if u < end and v > start) for s in active]
        values["overlap_p95_gap_ms"] = max(g[math.ceil(.95*len(g))-1] for g in gaps if g)
        values["overlap_max_gap_ms"] = max(g[-1] for g in gaps if g)
        # Compare the same amount of work even when a decoder finishes early.
        for t, n in prompt.get("progress", []):
            if n >= 1024:
                values["arrival_1024_ms"] = 1000 * (t - start)
                values["arrival_1024_during_overlap"] = int(t <= end)
                break
        outputs = [sum(start < t <= end for t in s["times"]) for s in active]
        values["overlap_output_tok_s"] = sum(outputs) / (end - start)
        for i, count in enumerate(outputs, 1):
            values[f"overlap_client_{i}_tok_s"] = count / (end - start)
    if item["overlap"]:
        values["decode_tok_s"] = item["overlap"]["tok_s"]
        for i, tps in enumerate(item["overlap"]["each_tok_s"]):
            values[f"client_{i+1}_tok_s"] = tps
    active = item["streams"][:item["count"]]
    values["p95_gap_ms"] = max(s["p95_ms"] for s in active)
    values["max_gap_ms"] = max(s["max_ms"] for s in active)
    return values


def target_plan(plan):
    """Allow only the choice of a pinned Preview drafter to differ between builds."""
    from tools.nemochonk import DMTP, PINS, pins
    if not plan:
        raise ValueError("A completed benchmark manifest is required for drafter comparisons")
    native = list(plan["native"])
    if native.count("--drafter") != 1 or native[-1] == "--drafter":
        raise ValueError("Missing or repeated drafter path")
    index = native.index("--drafter") + 1
    dmtp = Path(native[index]).name == DMTP
    if (str(native[index]).endswith(".strata") != dmtp or
            plan["assets"] != pins({"nemo_drafter": "dmtp5" if dmtp else "dflash2"})):
        raise ValueError("Expected pinned Preview assets")
    del native[index-1:index+1]
    return dict(plan, native=native, assets={k: v for k, v in PINS.items()
                                           if k not in ("config.json", "model.safetensors")})


def compare(pairs, *, legacy=False, compare_drafters=False):
    """Collapse repeats within a process before taking medians across process pairs."""
    samples = defaultdict(list)
    identities = {}
    builds = [None, None]
    plans = []
    settings = {}
    for pair in pairs:
        for i, folder in enumerate(pair):
            plan = check_manifest(folder, legacy)
            if compare_drafters:
                if settings.setdefault(i, plan) != plan:
                    raise ValueError(f"Drafter settings changed within a build in {folder}")
                plan = target_plan(plan)
            if plans and plan != plans[0]:
                raise ValueError(f"Benchmark settings mismatch in {folder}")
            plans.append(plan)
            build = json.loads((folder / "build.json").read_text())
            if builds[i] is not None and build != builds[i]:
                raise ValueError(f"Build changed in {folder}")
            builds[i] = build
        base, candidate = map(load_runs, pair)
        if base.keys() != candidate.keys() or (identities and base.keys() != identities.keys()):
            raise ValueError("Unpaired cases")
        process = defaultdict(list)
        for key, a in base.items():
            b = candidate[key]
            expected = identities.setdefault(key, identity(a))
            if identity(a) != expected or identity(b) != expected:
                raise ValueError(f"Workload, cache or output mismatch at {key} in {pair}")
            left, right = metrics(a), metrics(b)
            if left.keys() != right.keys():
                raise ValueError(f"Different decode overlap at {key} in {pair}")
            for name in left:
                process[(*key[:3], name)].append((left[name], right[name]))
        for key, values in process.items():
            samples[key].append(tuple(map(median, zip(*values))))
    for (size, count, case, name), values in sorted(samples.items()):
        before, after = map(median, zip(*values))
        changes = [100 * (y / x - 1) for x, y in values if x]
        yield dict(size=size, sessions=count, case=case, metric=name,
                   baseline=before, candidate=after, paired_pct=median(changes) if changes else None,
                   changes_pct=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                        metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--legacy", action="store_true", help="allow historical runs without completion checks")
    parser.add_argument("--compare-drafters", action="store_true", help="allow different pinned Preview drafters")
    args = parser.parse_args()
    for row in compare(args.pair, legacy=args.legacy, compare_drafters=args.compare_drafters):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
