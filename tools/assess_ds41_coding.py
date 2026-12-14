#!/usr/bin/env python3
"""Check HumanEval and HumanEval+ pass@1 retention against a chosen threshold."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.assess_ds41_speed import CONTROLS
from tools.ds41_coding import TASKS, SAMPLING
from tools.compare_ds41_prefill import digest, legacy_name


def rewrite_contract(manifest, side, frozen):
    """Allow the extraction's namespace/path change, while pinning the old engine."""
    config = manifest["config"]
    namespace = config.get("reference_namespace", "mantic")
    if namespace not in ("mantic", "strata") or (side != "baseline" and namespace != "mantic"):
        raise ValueError("only the baseline may use the frozen strata namespace")
    env = dict(config.get("env", {}), **manifest["environment_overrides"])
    prefix = "STRATA_" if namespace == "strata" else "MANTIC_"
    library_name = "libabyss_igpu.so" if namespace == "strata" else "libmantic_igpu.so"
    expert = "STRATA_GLM_" if namespace == "strata" else prefix   # the frozen binary keeps its original names
    library = Path(env.get(expert + "IGPU_LIB", Path(config["exe"]).parent / library_name))
    if not library.is_absolute():
        library = Path(config.get("cwd", Path(config["exe"]).parent)) / library
    identity = manifest["binary_sha256"]
    binary_hash = digest(identity[config["exe"]])
    library_hash = digest(identity[str(library.resolve())])
    if namespace == "strata" and (binary_hash != frozen["strata"] or library_hash != frozen["libabyss_igpu.so"]):
        raise ValueError("coding baseline is not the frozen Abyss checkpoint")
    normalized = {}
    for key, value in env.items():
        name = legacy_name(key)
        if name in normalized and normalized[name] != value:
            raise ValueError("conflicting legacy and Mantic environment settings")
        normalized[name] = value
    normalized.pop("MANTIC_IGPU_LIB", None)  # Bytes are checked above; the owned path changes.
    return config["args"], normalized


def counts(result):
    rows = result["eval"]
    if set(rows) != TASKS or any(len(rr) != 1 for rr in rows.values()):
        raise ValueError("exactly one graded sample for every HumanEval task is required")
    if result.get("sanitizer") != "official evalplus.sanitize.sanitize":
        raise ValueError("the pinned official sanitizer is required")
    scores = {"base": 0, "plus": 0}
    for task, rr in rows.items():
        r = rr[0]
        if r.get("task_id") != task:
            raise ValueError("graded task identity mismatch")
        for metric in scores:
            status = r.get(metric + "_status")
            if status not in ("pass", "fail"):
                raise ValueError("incomplete grading status")
            scores[metric] += status == "pass"
        if r["plus_status"] == "pass" and r["base_status"] != "pass":
            raise ValueError("plus pass requires base pass")
    for metric, n in scores.items():
        value = result["pass_at_k"][metric]["pass@1"]
        if not math.isclose(value, n / 164, rel_tol=0, abs_tol=1e-12):
            raise ValueError("reported score disagrees with per-task outcomes")
    return scores


def compare(baseline, candidate, minimum_retained_fraction=.9):
    if not math.isfinite(minimum_retained_fraction) or not 0 < minimum_retained_fraction <= 1:
        raise ValueError("minimum retained fraction must be greater than zero and at most one")
    threshold = Fraction(str(minimum_retained_fraction))
    numerator, denominator = threshold.numerator, threshold.denominator
    if baseline.get("hash") != candidate.get("hash") or not baseline.get("hash"):
        raise ValueError("EvalPlus dataset identities differ")
    b, c = counts(baseline), counts(candidate)
    if any(n == 0 for n in b.values()):
        raise ValueError("zero baseline cannot establish quality retention")
    metrics = {name: {"baseline_passed": b[name], "candidate_passed": c[name], "tasks": 164,
                      "retained_fraction": c[name] / b[name],
                      "minimum_passed": (numerator * b[name] + denominator - 1) // denominator}
               for name in b}
    return {"passed": all(c[name] * denominator >= b[name] * numerator for name in b),
            "minimum_retained_fraction": minimum_retained_fraction,
            "metrics": metrics, "scope": "One sample per task; coding benchmark retention, not general quality equivalence."}


def assess(baseline, candidate, minimum_retained_fraction=.9):
    results, manifests, hashes = [], [], {}
    for folder in (baseline, candidate):
        folder = Path(folder)
        def read(name):
            raw = (folder / name).read_bytes()
            hashes[str((folder / name).resolve())] = hashlib.sha256(raw).hexdigest()
            return json.loads(raw)
        manifest = read("samples.manifest.json")
        generation = read("result.json")
        if hashes[str((folder / "result.json").resolve())] != manifest["generation_sha256"]:
            raise ValueError("generation artifact changed after sample export")
        if (generation.get("passed") is not True or generation.get("engine_exit_code") != 0 or
                generation.get("forced_cleanup") or generation.get("error")):
            raise ValueError("generation did not finish cleanly")
        for field in ("binary_sha256", "config", "environment_overrides"):
            if generation[field] != manifest[field]:
                raise ValueError("generation identity disagrees with exported samples")
        if generation["prompt_manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("generation prompt identity disagrees with exported samples")
        raw = (folder / "samples.jsonl").read_bytes()
        samples = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(samples) != 164 or {row.get("task_id") for row in samples} != TASKS:
            raise ValueError("missing or duplicated generated coding tasks")
        sample_hash = hashlib.sha256(raw).hexdigest()
        hashes[str((folder / "samples.jsonl").resolve())] = sample_hash
        result = read("eval_results.json")
        if manifest["samples_sha256"] != sample_hash or result.get("samples_sha256") != sample_hash:
            raise ValueError("grading is not bound to the generated samples")
        if manifest["sampling"] != SAMPLING or manifest["max_tokens"] != 2048 or manifest["reasoning_effort"] != "none":
            raise ValueError("coding generation policy changed")
        manifests.append(manifest)
        results.append(result)
    for field in ("dataset_sha256", "manifest_sha256"):
        if manifests[0][field] != manifests[1][field]:
            raise ValueError("coding dataset or prompt identities differ")
    def contract(m):
        env = dict(m["config"].get("env", {}), **m["environment_overrides"])
        return m["config"]["args"], {k: v for k, v in env.items() if k not in CONTROLS}
    namespaces = [m["config"].get("reference_namespace", "mantic") for m in manifests]
    if namespaces[1] != "mantic" or namespaces[0] not in ("mantic", "strata"):
        raise ValueError("only the baseline may use the frozen strata namespace")
    if namespaces[0] == "strata":
        path = Path(__file__).resolve().parents[1] / "rollback/reference/manifest.json"
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        frozen = json.loads(raw)["files"]
        contracts = [rewrite_contract(m, side, frozen) for m, side in zip(manifests, ("baseline", "candidate"))]
        if contracts[0] != contracts[1]:
            raise ValueError("rewrite coding settings differ beyond namespace and library path")
    elif contract(manifests[0]) != contract(manifests[1]):
        raise ValueError("model configuration changed beyond the declared controls")
    report = compare(*results, minimum_retained_fraction=minimum_retained_fraction)
    report.update(input_sha256=hashes, generation=[{k: m[k] for k in
                  ("binary_sha256", "generation_sha256", "dataset_sha256", "manifest_sha256")} for m in manifests])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--minimum-retained-fraction", type=float, default=.9,
                   help="required fraction of each baseline score (default: 0.9)")
    args = p.parse_args()
    report = assess(args.baseline, args.candidate, args.minimum_retained_fraction)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "input_sha256"}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
