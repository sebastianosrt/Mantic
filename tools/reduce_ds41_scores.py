#!/usr/bin/env python3
"""Compare independent full-vocabulary DS4.1 score dumps as probability ensembles.

Requires NumPy. No inference is run. Example (three fresh processes per cohort):
  python tools/reduce_ds41_scores.py --baseline b1 --baseline b2 --baseline b3 \
      --candidate c1 --candidate c2 --candidate c3 --out ensemble.json
A directory may have :baseline or :candidate appended to choose its result.json
slot. Defaults follow the cohort name. New dump_file/dump_sha256 row fields are
used; old baseline reference.f32/reference_sha256 artifacts also work. tokens.txt
supplies the actual targets. A reused baseline reference is not a fresh sample.

The gate compares equal-weight mean probabilities, using logmeanexp, with the
original KL<=.001 and NLL-delta<=.01 limits. Both ensemble and mean-run NLL deltas
must pass. This is a gate on average behavior, not on every execution: within-
cohort pairs, all cross pairs, and leave-one-out sensitivity remain in the report.
It does not replace deterministic CUDA-only or matched-input HIP kernel gates,
nor establish sampling independence or statistical confidence from 3-5 runs.
Collect both cohorts with the same fixture and CUDA-only scored-tail controls.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

try:
    from .bench_ds41_prefill import ids_hash
except ImportError:
    from bench_ds41_prefill import ids_hash


HASH = re.compile(r"[0-9a-f]{64}\Z")
OUTPUT_ENV = {"MANTIC_SCORE_DUMP", "MANTIC_SCORE_REF", "MANTIC_PREFILL_STATS"}
IDENTITY = ("case", "ids_sha256", "context", "capacity", "scored_tokens", "vocabulary")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(value, label):
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise ValueError(f"invalid {label} SHA256")
    return value


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass
class Run:
    label: str
    folder: Path
    slot: str
    dump: Path
    dump_hash: str
    result_hash: str
    tokens_hash: str
    identity: dict
    binary_hash: str
    library_hash: str | None
    config_hash: str
    reported_nll: float
    targets: np.ndarray
    files: list
    data: object = None

    def verify_stable(self):
        for path, before, digest in self.files:
            if stamp(path) != before or sha256(path) != digest:
                raise ValueError(f"input changed during reduction: {path}")

    def close(self):
        if self.data is not None:
            self.data._mmap.close()
            self.data = None

    def report(self):
        return {"name": self.label, "run_directory": str(self.folder), "slot": self.slot,
                "dump_file": str(self.dump), "dump_sha256": self.dump_hash,
                "result_sha256": self.result_hash, "tokens_file_sha256": self.tokens_hash,
                "binary_sha256": self.binary_hash, "library_sha256": self.library_hash,
                "config_sha256": self.config_hash, "reported_nll": self.reported_nll}


def load_run(spec, default_slot, number):
    path, sep, suffix = str(spec).rpartition(":")
    if not sep or suffix not in ("baseline", "candidate"):
        path, suffix = str(spec), default_slot
    folder = Path(path).resolve()
    result_path, tokens_path = folder / "result.json", folder / "tokens.txt"
    raw = result_path.read_bytes()
    result = json.loads(raw)
    identity = {k: result[k] for k in IDENTITY}
    require_hash(identity["ids_sha256"], "fixture")
    for key in ("context", "capacity", "scored_tokens", "vocabulary"):
        if type(identity[key]) is not int or identity[key] < (0 if key == "context" else 1):
            raise ValueError(f"invalid {key}: {folder}")
    if identity["context"] + identity["scored_tokens"] + 1 > identity["capacity"]:
        raise ValueError(f"fixture exceeds context capacity: {folder}")
    matches = [r for r in result["runs"] if r.get("name") == suffix]
    if len(matches) != 1 or matches[0].get("tokens") != identity["scored_tokens"]:
        raise ValueError(f"missing or incomplete {suffix} score: {folder}")
    if suffix == "baseline" and result.get("reused_reference"):
        raise ValueError(f"reused baseline reference is not an independent sample: {folder}")
    row = matches[0]
    binary_hash = require_hash(row.get("binary_sha256"), "binary")
    library_hash = row.get("library_sha256")
    if library_hash is not None:
        require_hash(library_hash, "library")
    reported_nll = row.get("nll")
    if not isinstance(reported_nll, (float, int)) or not math.isfinite(reported_nll):
        raise ValueError(f"invalid reported NLL: {folder}")
    if ("dump_file" in row) != ("dump_sha256" in row):
        raise ValueError(f"partial full-vocabulary dump metadata: {folder}")
    if "dump_file" in row:
        dump_path, dump_hash = Path(row["dump_file"]), row["dump_sha256"]
    elif suffix == "baseline":
        dump_path, dump_hash = Path("reference.f32"), result.get("reference_sha256")
    else:
        raise ValueError(f"candidate full-vocabulary dump is missing: {folder}")
    require_hash(dump_hash, "dump")
    dump_path = (folder / dump_path).resolve() if not dump_path.is_absolute() else dump_path.resolve()
    if dump_path.stat().st_size != identity["scored_tokens"] * identity["vocabulary"] * 4:
        raise ValueError(f"incomplete or oversized full-vocabulary dump: {dump_path}")
    dump_stamp = stamp(dump_path)
    if sha256(dump_path) != dump_hash or stamp(dump_path) != dump_stamp:
        raise ValueError(f"dump hash mismatch or unstable file: {dump_path}")
    token_bytes = tokens_path.read_bytes()
    try:
        ids = [int(t) for t in token_bytes.decode("ascii").strip().split(",")]
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"invalid token IDs: {tokens_path}") from error
    if (len(ids) != identity["context"] + identity["scored_tokens"] + 1 or
            any(t < 0 or t >= identity["vocabulary"] for t in ids) or ids_hash(ids) != identity["ids_sha256"]):
        raise ValueError(f"token fixture mismatch: {folder}")
    config = result["configs"][0 if suffix == "baseline" else 1]
    # Executables/libraries are identified by content. Output paths may differ;
    # enabling an output remains visible, as it can affect adaptive scheduling.
    semantic = {"args": config.get("args"),
                "env": {k: "<output>" if k in OUTPUT_ENV else v for k, v in config.get("env", {}).items()}}
    config_hash = hashlib.sha256(json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    result_hash, tokens_hash = hashlib.sha256(raw).hexdigest(), hashlib.sha256(token_bytes).hexdigest()
    files = [(result_path, stamp(result_path), result_hash),
             (tokens_path, stamp(tokens_path), tokens_hash), (dump_path, dump_stamp, dump_hash)]
    return Run(f"{default_slot}-{number}", folder, suffix, dump_path, dump_hash, result_hash, tokens_hash,
               identity, binary_hash, library_hash, config_hash, float(reported_nll),
               np.asarray(ids[identity["context"] + 1:], dtype=np.int64), files)


def logmean(logs):
    return np.logaddexp.reduce(logs, axis=0) - math.log(logs.shape[0])


def kl_rows(logp, logq):
    # Inputs are finite, normalized float64 log probabilities. Underflowed mass
    # contributes zero; no clipping or subtraction of baseline variability.
    return np.sum(np.exp(logp) * (logp - logq), axis=-1, dtype=np.float64)


def stats(values):
    return {"mean": float(np.mean(values)), "max": float(np.max(values)),
            "min": float(np.min(values)), "per_position": values.tolist()}


def reduce_ensemble(baseline_specs, candidate_specs, chunk_rows=4, max_kl=.001, max_nll_delta=.01):
    if len(baseline_specs) != len(candidate_specs) or not 3 <= len(baseline_specs) <= 32:
        raise ValueError("equal baseline/candidate cohorts of 3-32 independent runs are required")
    if (type(chunk_rows) is not int or chunk_rows < 1 or
            not math.isfinite(max_kl) or max_kl < 0 or not math.isfinite(max_nll_delta) or max_nll_delta < 0):
        raise ValueError("invalid chunk size or numerical gate")
    runs = []
    try:
        for cohort, specs in (("baseline", baseline_specs), ("candidate", candidate_specs)):
            for i, spec in enumerate(specs):
                runs.append(load_run(spec, cohort, i))
        identity = runs[0].identity
        if any(r.identity != identity for r in runs):
            raise ValueError("fixture/context/vocabulary identities differ")
        if len({r.dump for r in runs}) != len(runs):
            raise ValueError("the same dump cannot count as multiple independent runs")
        if len({stamp(r.dump)[:2] for r in runs}) != len(runs):
            raise ValueError("the same dump inode cannot count as multiple independent runs")
        count, rows, vocab = len(baseline_specs), identity["scored_tokens"], identity["vocabulary"]
        for cohort in (runs[:count], runs[count:]):
            if len({(r.binary_hash, r.library_hash, r.config_hash) for r in cohort}) != 1:
                raise ValueError("binary/library/engine configuration differs within a cohort")
        for r in runs:
            r.data = np.memmap(r.dump, dtype="<f4", mode="r", shape=(rows, vocab))
        pair_kl = np.zeros((2 * count, 2 * count, rows), dtype=np.float64)
        own_loo = np.zeros((2 * count, rows), dtype=np.float64)
        delete_pair = np.zeros((count, count, rows), dtype=np.float64)
        delete_nll_delta = np.zeros((count, count, rows), dtype=np.float64)
        nll = np.zeros((2 * count, rows), dtype=np.float64)
        ensemble_nll = np.zeros((2, rows), dtype=np.float64)
        ensemble_kl = np.zeros(rows, dtype=np.float64)
        norm_error = np.zeros(2 * count, dtype=np.float64)
        for begin in range(0, rows, chunk_rows):
            end = min(rows, begin + chunk_rows)
            logs = np.stack([np.asarray(r.data[begin:end], dtype=np.float64) for r in runs])
            if not np.all(np.isfinite(logs)):
                raise ValueError("nonfinite log probabilities in a dump")
            maxima = np.max(logs, axis=-1, keepdims=True)
            logz = maxima + np.log(np.sum(np.exp(logs - maxima), axis=-1, keepdims=True, dtype=np.float64))
            norm_error = np.maximum(norm_error, np.max(np.abs(logz), axis=(1, 2)))
            if np.any(np.abs(logz) > 1e-4):
                raise ValueError("dump rows are not normalized full-vocabulary log probabilities")
            # Correct only float32 dump rounding, validated above, before computing probability mixtures.
            logs -= logz
            target = runs[0].targets[begin:end]
            nll[:, begin:end] = -logs[:, np.arange(end - begin), target]
            means = [logmean(logs[:count]), logmean(logs[count:])]
            for c in range(2):
                ensemble_nll[c, begin:end] = -means[c][np.arange(end - begin), target]
            ensemble_kl[begin:end] = kl_rows(means[0], means[1])
            for i in range(2 * count):
                for j in range(2 * count):
                    if i != j:
                        pair_kl[i, j, begin:end] = kl_rows(logs[i], logs[j])
            loo = []
            for c in range(2):
                group = logs[c * count:(c + 1) * count]
                group_loo = [logmean(group[np.arange(count) != i]) for i in range(count)]
                loo.append(group_loo)
                for i in range(count):
                    own_loo[c * count + i, begin:end] = kl_rows(group[i], group_loo[i])
            for i in range(count):
                for j in range(count):
                    delete_pair[i, j, begin:end] = kl_rows(loo[0][i], loo[1][j])
                    delete_nll_delta[i, j, begin:end] = (loo[0][i][np.arange(end - begin), target] -
                                                        loo[1][j][np.arange(end - begin), target])
        individual_nll = np.mean(nll, axis=1)
        for i, r in enumerate(runs):
            # SCORE prints five decimals; allow that rounding and tiny dump normalization corrections only.
            if abs(individual_nll[i] - r.reported_nll) > 2e-5:
                raise ValueError(f"dump/target NLL does not match its reported SCORE: {r.folder}:{r.slot}")
            r.verify_stable()
        mean_nll = [float(np.mean(individual_nll[:count])), float(np.mean(individual_nll[count:]))]
        ens_nll = np.mean(ensemble_nll, axis=1)
        delta, mean_delta = float(ens_nll[1] - ens_nll[0]), mean_nll[1] - mean_nll[0]
        mean_kl = float(np.mean(ensemble_kl))
        passed = mean_kl <= max_kl and delta <= max_nll_delta and mean_delta <= max_nll_delta
        pair_report = lambda i, j: {"reference": runs[i].label, "candidate": runs[j].label,
                                    "kl": stats(pair_kl[i, j])}
        output_runs = []
        for i, r in enumerate(runs):
            entry = r.report()
            entry.update(nll=float(individual_nll[i]), max_log_normalization_error=float(norm_error[i]),
                         kl_to_own_leave_one_out=stats(own_loo[i]))
            output_runs.append(entry)
        duplicates = {}
        for r in runs:
            duplicates.setdefault(r.dump_hash, []).append(r.label)
        sensitivity = [{"removed_baseline": runs[i].label, "removed_candidate": runs[count + j].label,
                        "kl": stats(delete_pair[i, j]), "ensemble_nll_delta": float(np.mean(delete_nll_delta[i, j])),
                        "mean_run_nll_delta": float((sum(individual_nll[count:]) - individual_nll[count + j] -
                                                     sum(individual_nll[:count]) + individual_nll[i]) / (count - 1))}
                       for i in range(count) for j in range(count)]
        stable = all(r["kl"]["mean"] <= max_kl and r["ensemble_nll_delta"] <= max_nll_delta and
                     r["mean_run_nll_delta"] <= max_nll_delta for r in sensitivity)
        return {"schema_version": 1, "kind": "mixed_prefill_probability_ensemble", "fixture": identity,
                "runs_per_cohort": count, "runs": output_runs,
                "thresholds": {"max_kl": max_kl, "max_nll_delta": max_nll_delta},
                "ensemble": {"kl": stats(ensemble_kl), "baseline_nll": float(ens_nll[0]),
                             "candidate_nll": float(ens_nll[1]), "nll_delta": delta},
                "mean_run_nll": {"baseline": mean_nll[0], "candidate": mean_nll[1], "delta": mean_delta},
                "baseline_pairs": [pair_report(i, j) for i in range(count) for j in range(count) if i != j],
                "candidate_pairs": [pair_report(i, j) for i in range(count, 2 * count)
                                    for j in range(count, 2 * count) if i != j],
                "cross_pairs": [pair_report(i, j) for i in range(count) for j in range(count, 2 * count)],
                "leave_one_out_cross": sensitivity, "stable_under_leave_one_out": stable,
                "duplicate_content_hashes": {k: v for k, v in duplicates.items() if len(v) > 1},
                "passed": bool(passed),
                "scope": "Mean-distribution gate only; per-run, CUDA-only, and matched-kernel evidence remains required. "
                         "Leave-one-out sensitivity is diagnostic, not a confidence interval or proof of independence."}
    finally:
        for r in runs:
            r.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", action="append", required=True, help="RUN_DIR[:baseline|candidate]")
    parser.add_argument("--candidate", action="append", required=True, help="RUN_DIR[:baseline|candidate]")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=4)
    parser.add_argument("--max-kl", type=float, default=.001)
    parser.add_argument("--max-nll-delta", type=float, default=.01)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    try:
        result = reduce_ensemble(args.baseline, args.candidate, args.chunk_rows, args.max_kl, args.max_nll_delta)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result = {"passed": False, "error": str(error)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "out": str(args.out), "error": result.get("error"),
                      "ensemble": result.get("ensemble"),
                      "stable_under_leave_one_out": result.get("stable_under_leave_one_out")}, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
