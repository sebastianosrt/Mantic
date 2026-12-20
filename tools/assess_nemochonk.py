"""Compare paired throughput or capacity runs, checking inputs, reuse and outputs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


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
    return [(s["agent"], s["length"], s["sampled"], s["ids_sha256"], s["reused"], s["finish"], s["tokens"])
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


def compare(pairs):
    """Collapse repeats within a process before taking medians across process pairs."""
    samples = defaultdict(list)
    identities = {}
    builds = [None, None]
    for pair in pairs:
        for i, folder in enumerate(pair):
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
    for row in compare(parser.parse_args().pair):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
