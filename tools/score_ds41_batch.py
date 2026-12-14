#!/usr/bin/env python3
"""Batch full-vocabulary GEN quality fixtures in one loaded engine per cohort.

Uses the existing test-only CACHE_SCORE interface. Prefix reuse and speculation
are disabled. Timings include teacher forcing and profiling, and cannot qualify
performance. Independent mixed-device samples still need separate processes.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

try:
    from .bench_ds41_prefill import checked_cases, context_from_args, ids_hash
    from .check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from .check_ds41_prefix_reuse import score_comparison
    from .ds41_prefill_evidence import optimization_evidence
except ImportError:
    from bench_ds41_prefill import checked_cases, context_from_args, ids_hash
    from check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from check_ds41_prefix_reuse import score_comparison
    from ds41_prefill_evidence import optimization_evidence


def validate_targets(targets, vocabulary):
    require(type(vocabulary) is int and vocabulary > 0, "invalid vocabulary")
    require(isinstance(targets, list) and 1 <= len(targets) <= 256 and
            all(type(t) is int and 0 <= t < vocabulary for t in targets),
            "teacher forcing requires 1-256 valid target IDs")


def normalize_dump(source, destination, targets, vocabulary):
    """Stream raw logits to the existing ensemble reducer's log-probability format."""
    validate_targets(targets, vocabulary)
    require(Path(source).stat().st_size == len(targets) * vocabulary * 4, "incomplete score dump")
    nll = []
    with Path(source).open("rb") as raw, Path(destination).open("xb") as output:
        for start in range(0, len(targets), 8):
            stop = min(start + 8, len(targets))
            rows = np.fromfile(raw, dtype="<f4", count=(stop - start) * vocabulary)
            require(rows.size == (stop - start) * vocabulary and np.isfinite(rows).all(),
                    "incomplete or nonfinite logits")
            rows = rows.astype(np.float64).reshape(-1, vocabulary)
            rows -= rows.max(axis=1, keepdims=True)
            rows -= np.log(np.exp(rows).sum(axis=1, keepdims=True))
            nll.extend(-rows[np.arange(stop - start), targets[start:stop]])
            rows.astype("<f4").tofile(output)
    return {"nll": float(np.mean(nll)), "tokens": len(targets),
            "dump_file": Path(destination).name, "dump_sha256": digest(destination)}


def reference_case(reference, case, targets, vocabulary):
    require(reference.get("completed") is True, "reference batch did not complete")
    matches = [r for r in reference["cases"] if r["name"] == case["name"]]
    require(len(matches) == 1, "missing or duplicate reference case")
    row = matches[0]
    require(row["prompt_ids_sha256"] == case["ids_sha256"] and
            row["prompt_tokens"] == len(case["ids"]) and
            reference["targets_sha256"] == ids_hash(targets) and
            reference["vocabulary"] == vocabulary, "reference fixture identity differs")
    require(digest(row["raw_logits"]) == row["raw_logits_sha256"], "reference logits changed")
    return row


def run(args):
    args.out = args.out.resolve()
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    targets = json.loads(args.targets.read_text())["ids"]
    validate_targets(targets, args.vocabulary)
    cases = checked_cases(json.loads(args.prompts.read_text()), context, args.cases, output=1)
    for case in cases:
        require(len(case["ids"]) + len(targets) - 1 <= context, "teacher forcing exceeds context")
        require(all(t < args.vocabulary for t in case["ids"]), "prompt token outside vocabulary")
        require(Path(case["name"]).name == case["name"] and case["name"] not in (".", ".."),
                "case name is not a safe directory name")
    require(len({c["name"] for c in cases}) == len(cases), "duplicate case names")
    reference = json.loads((args.reference / "result.json").read_text()) if args.reference else None
    if reference:
        require(reference["capacity"] == context, "reference capacity differs")
        for case in cases:
            reference_case(reference, case, targets, args.vocabulary)
    args.out.mkdir(parents=True, exist_ok=False)
    target_file, score_file = args.out / "targets.txt", args.out / "latest.f32"
    target_file.write_text(" ".join(map(str, targets)))
    env = dict(os.environ, **config.get("env", {}))
    env.update(MANTIC_NO_REUSE="1", MANTIC_SLOTS="0", MANTIC_SLOT_KEEP="0",
               MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    data = {"passed": False, "completed": False, "started_at": time.time(), "config": config,
            "config_sha256": digest(args.config), "prompt_manifest_sha256": digest(args.prompts),
            "targets_sha256": ids_hash(targets), "target_file_sha256": digest(target_file),
            "vocabulary": args.vocabulary, "capacity": context, "cases": [], "process": {},
            "reference": str(args.reference.resolve()) if args.reference else None,
            "reference_result_sha256": digest(args.reference / "result.json") if args.reference else None,
            "thresholds": {"mean_kl": .001, "mean_nll_delta": .01},
            "scope": "GEN teacher forcing including the first continuation row; one model load, cold prefix per case; diagnostic timings only"}
    engine = None
    exports = []

    def save():
        temp = args.out / "result.tmp"
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out / "result.json")

    try:
        engine = Engine(config, env, args.out / "engine", context, args, data["process"])
        engine.ready()
        require_requested_calibration(env, data["process"])
        save()
        for case in cases:
            mark = engine.stats.stat().st_size
            record = engine.generate(case["name"], case["ids"], 1, expected_cached=0, fresh=True)
            with engine.stats.open() as stream:
                stream.seek(mark)
                events = [json.loads(line) for line in stream if line.strip()]
            prefills = [r for r in events if r.get("kind") == "prefill"]
            require(prefills and all(r.get("ok") is True and r.get("tokens") == len(case["ids"]) - 1
                                    for r in prefills), "missing complete batched prefill evidence")
            record["prefill_evidence"] = prefills
            record["optimization_evidence"] = [optimization_evidence(events, prefill, len(case["ids"]), 0, env)
                                               for prefill in prefills]
            record["weight_reuse"] = [r for r in events if r.get("kind") == "weight_reuse"]
            require(digest(target_file) == data["target_file_sha256"], "teacher targets changed during scoring")
            folder = args.out / case["name"]
            folder.mkdir()
            raw = folder / "logits.f32"
            shutil.move(score_file, raw)
            score = normalize_dump(raw, folder / "reference.f32", targets, args.vocabulary)
            record.update(raw_logits=str(raw), raw_logits_sha256=digest(raw), nll=score["nll"],
                          scored_tokens=len(targets), passed=True)
            if reference:
                prior = reference_case(reference, case, targets, args.vocabulary)
                comparison = score_comparison(prior["raw_logits"], raw, targets, args.vocabulary)
                require(digest(prior["raw_logits"]) == prior["raw_logits_sha256"], "reference logits changed during comparison")
                record["comparison"] = comparison
                record["passed"] = comparison["kl"] <= .001 and comparison["nll_delta"] <= .01
            data["cases"].append(record)
            # Export an individually checkable normalized dump for reduce_ds41_scores.
            # Its legacy `context` is the position before the first scored target,
            # so N prompt tokens correspond to context N-1, followed by all targets.
            ids = case["ids"] + targets
            (folder / "tokens.txt").write_text(",".join(map(str, ids)))
            effective = copy.deepcopy(config)
            effective.setdefault("env", {}).update(MANTIC_NO_REUSE="1", MANTIC_SLOTS="0", MANTIC_SLOT_KEEP="0")
            hashes = data["process"]["binary_sha256"]
            exe = str(Path(config["exe"]).resolve())
            library = str(Path(env.get("MANTIC_IGPU_LIB", Path(exe).parent / "libmantic_igpu.so")).resolve())
            score.update(name="baseline", binary_sha256=hashes[exe], library_sha256=hashes.get(library))
            exported = {"case": case["name"], "ids_sha256": ids_hash(ids), "context": len(case["ids"]) - 1,
                        "prompt_tokens": len(case["ids"]), "capacity": context, "scored_tokens": len(targets),
                        "vocabulary": args.vocabulary, "configs": [effective], "runs": [score],
                        "reference_sha256": score["dump_sha256"], "passed": record["passed"],
                        "scoring_method": data["scope"], "scoring_environment": data["process"]["environment_overrides"],
                        "batch": str(args.out / "result.json")}
            exports.append((folder, exported))
            save()
            print(json.dumps({"case": case["name"], "nll": score["nll"], "passed": record["passed"],
                              "kl": record.get("comparison", {}).get("kl"),
                              "nll_delta": record.get("comparison", {}).get("nll_delta")}), flush=True)
            require(record["passed"] or args.keep_going, "numerical gate failed; remaining cases deferred")
        engine.quit()
        require(digest(args.config) == data["config_sha256"] and
                digest(args.prompts) == data["prompt_manifest_sha256"], "configuration or fixtures changed during scoring")
        if reference:
            require(digest(args.reference / "result.json") == data["reference_result_sha256"],
                    "reference batch changed during scoring")
        data["completed"] = True
        data["passed"] = all(r["passed"] for r in data["cases"])
    except BaseException as error:
        data["error"] = str(error)
        raise
    finally:
        try:
            if engine is not None:
                engine.close()
        except BaseException as error:
            data.update(passed=False, completed=False, cleanup_error=str(error))
            raise
        finally:
            data["finished_at"] = time.time()
            save()
    # Publish reducer inputs only after normal QUIT and the executable/library
    # identity checks in close(). A partial or invalid cohort cannot look complete.
    for folder, exported in exports:
        exported["batch_sha256"] = digest(args.out / "result.json")
        (folder / "result.json").write_text(json.dumps(exported, indent=2, allow_nan=False) + "\n")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prompts", "targets", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--reference", type=Path, help="completed baseline batch with matching fixtures")
    p.add_argument("--vocabulary", type=int, default=129280)
    p.add_argument("--keep-going", action="store_true", help="retain failing per-run scores for independent mixed cohorts")
    args = p.parse_args()
    args.spec, args.stop_after_tokens = 0, 1
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 1800
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 15, 90, 15
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        p.exit(1, str(error) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
