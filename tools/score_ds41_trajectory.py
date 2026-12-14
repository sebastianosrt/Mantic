#!/usr/bin/env python3
"""Score novel cached DS4.1 continuations and fresh controls in one loaded engine.

Acquire the shared GPU lock externally. Full-vocabulary teacher forcing uses
spec=0 and resets DSpark state; timings are diagnostic, and production spec=1
decode/lifecycle qualification remains separate.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

try:
    from .assess_ds41_speed import CONTROLS, DIAGNOSTICS, validate_controls
    from .bench_ds41_prefill import checked_cases, context_from_args, host_settings, ids_hash
    from .calibrate_ds41_prefill import canonical, capture_identity, identity_id
    from .check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from .check_ds41_prefix_reuse import score_comparison
    from .ds41_prefill_evidence import optimization_evidence
    from .score_ds41_batch import normalize_dump, validate_targets
except ImportError:
    from assess_ds41_speed import CONTROLS, DIAGNOSTICS, validate_controls
    from bench_ds41_prefill import checked_cases, context_from_args, host_settings, ids_hash
    from calibrate_ds41_prefill import canonical, capture_identity, identity_id
    from check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from check_ds41_prefix_reuse import score_comparison
    from ds41_prefill_evidence import optimization_evidence
    from score_ds41_batch import normalize_dump, validate_targets

CASES = ("cached19876", "cached21413", "cached32828", "cached34118")
LENGTHS = (19876, 21413, 32828, 34118)
SCORING_KEYS = {"MANTIC_PREFILL_STATS", "MANTIC_DS41_CACHE_SCORE_TARGETS",
                "MANTIC_DS41_CACHE_SCORE_LOGITS", "MANTIC_PROMPT_LOGITS"}
CALIBRATION_KEYS = {"MANTIC_PREFILL_EXECUTOR_CALIBRATION", "MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID"}
THRESHOLDS = {"mean_kl": .001, "mean_nll_delta": .01}


def trajectory_cases(manifest, capacity, vocabulary):
    selected = checked_cases(manifest, capacity, list(CASES), output=1)
    require(len(selected) == len(CASES), "duplicate trajectory cases")
    by_name = {case["name"]: case for case in selected}
    ordered = [by_name[name] for name in CASES]
    previous = None
    for case, length in zip(ordered, LENGTHS):
        require(len(case["ids"]) == length and all(t < vocabulary for t in case["ids"]),
                "trajectory length or vocabulary differs")
        if previous:
            require(case["ids"][:len(previous) - 1] == previous[:-1], "trajectory is not an exact extension")
        case["expected_cached"] = len(previous) - 1 if previous else 0
        previous = case["ids"]
    return ordered


def environment_record(environment):
    return {k: v for k, v in environment.items() if k.startswith(
        ("MANTIC_", "MANTIC_", "CUDA_", "HIP_", "ROCR_", "GGML_", "OMP_")) or
        k in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}


def comparison_contract(config, environment, runtime):
    identity_id(runtime)
    return {"args": config["args"],
            "environment": {k: v for k, v in environment_record(environment).items()
                            if k not in CONTROLS | SCORING_KEYS | CALIBRATION_KEYS},
            "runtime": {k: v for k, v in runtime.items()
                        if k not in {"engine_sha256", "hip_sha256", "kernel_contract"}}}


def numerical_pass(comparison):
    values = [comparison.get("kl"), comparison.get("nll_delta")]
    require(all(type(v) in (int, float) and math.isfinite(v) for v in values), "invalid numerical comparison")
    return values[0] <= THRESHOLDS["mean_kl"] and values[1] <= THRESHOLDS["mean_nll_delta"]


def runtime_binding(data):
    runtime = data["runtime_identity"]
    require(identity_id(runtime) == data.get("runtime_identity_id") and
            runtime == data.get("runtime_identity_after"), "runtime identity missing or changed")
    require(hashlib.sha256(canonical(data["model_files"]).encode()).hexdigest() == runtime["model_id"],
            "model identity records disagree")
    config, process = data["config"], data["process"]
    require(process.get("quit_ok") is True and process.get("exit_code") == 0,
            "trajectory process did not quit cleanly")
    hashes = process.get("binary_sha256", {})
    exe = Path(config["exe"]).resolve()
    environment = data["launch_environment"]
    library = Path(environment.get("MANTIC_IGPU_LIB", exe.parent / "libmantic_igpu.so"))
    if not library.is_absolute():
        library = Path(config.get("cwd", exe.parent)) / library
    require(hashes == process.get("binary_sha256_after") and hashes.get(str(exe)) == runtime["engine_sha256"] and
            hashes.get(str(library.resolve())) == runtime["hip_sha256"], "runtime and process binary identities disagree")
    require(data["contract"] == comparison_contract(config, data["effective_environment"], runtime),
            "stored configuration contract disagrees")
    require_requested_calibration(data["effective_environment"], process)
    if data["effective_environment"].get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"):
        calibration = process["calibration"]
        require(calibration.get("identity_id") == identity_id(runtime) and
                digest(environment["MANTIC_PREFILL_EXECUTOR_CALIBRATION"]) == calibration.get("native_table_sha256"),
                "accepted calibration table or identity changed")
    require(data.get("host_settings") == data.get("host_settings_after"), "host settings changed")


def prefill_evidence(events, record, expected_cached, capacity, environment):
    require(record.get("cached_tokens") == expected_cached and
            record.get("processed_tokens") == record["prompt_tokens"] - expected_cached,
            "trajectory protocol reuse mismatch")
    require(record.get("cache", {}).get("kind") == ("exact" if expected_cached else "miss"),
            "trajectory did not use expected native cache path")
    prefills = [r for r in events if r.get("kind") == "prefill"]
    require(len(prefills) == 1, "missing or duplicate completed batched prefill")
    prefill = prefills[0]
    require(prefill.get("ok") is True and prefill.get("tokens") == record["processed_tokens"] - 1 and
            prefill.get("capacity") == capacity and type(prefill.get("request")) is int and
            type(prefill.get("device")) is int,
            "invalid completed prefill evidence")
    return {"prefill": prefill, **optimization_evidence(events, prefill, record["prompt_tokens"], expected_cached, environment)}


def reference_rows(reference, folder, cases, targets, vocabulary, contract):
    require(reference.get("schema") == 1 and reference.get("completed") is True and reference.get("passed") is True and
            reference.get("process", {}).get("quit_ok") is True and reference["process"].get("exit_code") == 0,
            "reference trajectory did not complete cleanly")
    require(reference.get("vocabulary") == vocabulary and reference.get("targets_sha256") == ids_hash(targets) and
            reference.get("contract") == contract and reference.get("thresholds") == THRESHOLDS,
            "reference targets, runtime or configuration contract differs")
    runtime_binding(reference)
    require(digest(folder / "config.json") == reference["config_sha256"], "reference config snapshot changed")
    require(json.loads((folder / "config.json").read_text()) == reference["config"], "reference config data disagrees")
    profile = folder / "engine" / "prefill.jsonl"
    require(reference["profile"]["path"] == str(profile) and reference["profile"]["bytes"] == profile.stat().st_size and
            digest(profile) == reference["profile"]["sha256"], "reference native profile changed")
    expected = {(phase, c["name"]): c for phase in ("cached", "fresh") for c in cases}
    rows = {}
    for row in reference.get("cases", []):
        key = row.get("phase"), row.get("case")
        require(key in expected and key not in rows, "invalid or duplicate reference case")
        case = expected[key]
        cached = case["expected_cached"] if key[0] == "cached" else 0
        require(row.get("prompt_ids_sha256") == case["ids_sha256"] and row.get("prompt_tokens") == len(case["ids"]) and
                row.get("cached_tokens") == cached and row.get("scored_tokens") == len(targets),
                "reference fixture or reuse identity differs")
        path = folder / key[0] / key[1] / "logits.f32"
        require(Path(row["raw_logits"]).resolve() == path.resolve() and digest(path) == row["raw_logits_sha256"],
                "reference logits changed or escaped cohort")
        rows[key] = row
    require(rows.keys() == expected.keys(), "incomplete reference trajectory")
    return rows


def run(args):
    args.spec = 0
    args.stop_after_tokens = 1
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 1800
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 15, 90, 15
    args.out = args.out.resolve()
    fixture_bytes = {str(p.resolve()): p.read_bytes() for p in (args.config, args.prompts, args.targets)}
    fixture_hashes = {p: hashlib.sha256(raw).hexdigest() for p, raw in fixture_bytes.items()}
    config = json.loads(fixture_bytes[str(args.config.resolve())])
    capacity = context_from_args(config["args"])
    require(capacity == 262144, "trajectory requires unchanged262144 context")
    targets = json.loads(fixture_bytes[str(args.targets.resolve())])["ids"]
    validate_targets(targets, args.vocabulary)
    require(len(targets) == 256, "trajectory requires frozen256 teacher targets")
    cases = trajectory_cases(json.loads(fixture_bytes[str(args.prompts.resolve())]), capacity, args.vocabulary)
    environment = dict(os.environ, **config.get("env", {}))
    for key in SCORING_KEYS | {"MANTIC_NO_REUSE"}:
        environment.pop(key, None)
    require(not any(k in environment for k in DIAGNOSTICS), "unrelated diagnostics enabled during scoring")
    validate_controls(environment)
    environment.update(MANTIC_SLOTS="0", MANTIC_SLOT_KEEP="0")
    runtime, model_files = capture_identity(config, environment)
    contract = comparison_contract(config, environment, runtime)
    reference = None
    reference_hash = None
    references = {}
    if args.reference:
        args.reference = args.reference.resolve()
        reference_bytes = (args.reference / "result.json").read_bytes()
        reference = json.loads(reference_bytes)
        reference_hash = hashlib.sha256(reference_bytes).hexdigest()
        references = reference_rows(reference, args.reference, cases, targets, args.vocabulary, contract)
        require(digest(args.reference / "result.json") == reference_hash, "reference result changed during validation")
    require(all(digest(p) == h for p, h in fixture_hashes.items()), "configuration or fixtures changed before scoring")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_bytes(fixture_bytes[str(args.config.resolve())])
    target_file, score_file = args.out / "targets.txt", args.out / "latest.f32"
    target_text = " ".join(map(str, targets))
    environment.update(MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    data = {"schema": 1, "passed": False, "completed": False, "started_at": time.time(), "config": config,
            "config_sha256": fixture_hashes[str(args.config.resolve())], "fixture_hashes": fixture_hashes,
            "targets_sha256": ids_hash(targets), "vocabulary": args.vocabulary, "capacity": capacity,
            "runtime_identity": runtime, "runtime_identity_id": identity_id(runtime), "model_files": model_files,
            "contract": contract, "effective_environment": environment_record(environment),
            "host_settings": host_settings(), "thresholds": THRESHOLDS, "cases": [], "resets": [],
            "cache_comparisons": [], "process": {}, "reference": str(args.reference) if reference else None,
            "reference_result_sha256": reference_hash,
            "scope": "Actual GEN novel cached trajectory and fresh controls; spec0 teacher forcing; diagnostic timings only",
            "sampling": {"temperature": 0, "top_p": 1, "top_k": 0, "seed": 1017, "spec": 0}}
    engine = None
    exports = []

    def save():
        temp = args.out / "result.tmp"
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out / "result.json")

    def score(case, phase):
        target_file.write_text(target_text)
        target_sha = digest(target_file)
        score_file.unlink(missing_ok=True)
        expected = case["expected_cached"] if phase == "cached" else 0
        marker = engine.stats.stat().st_size
        row = engine.generate(phase + "_" + case["name"], case["ids"], 1, expected_cached=expected)
        with engine.stats.open() as stream:
            stream.seek(marker)
            events = [json.loads(line) for line in stream if line.strip()]
        evidence = prefill_evidence(events, row, expected, capacity, environment)
        require(digest(target_file) == target_sha, "teacher targets changed during request")
        folder = args.out / phase / case["name"]
        folder.mkdir(parents=True)
        raw = folder / "logits.f32"
        shutil.move(score_file, raw)
        normalized = normalize_dump(raw, folder / "reference.f32", targets, args.vocabulary)
        row.update(case=case["name"], phase=phase, evidence=evidence, raw_logits=str(raw),
                   raw_logits_sha256=digest(raw), scored_tokens=len(targets), nll=normalized["nll"], passed=True)
        if references:
            prior = references[phase, case["name"]]
            row["comparison"] = score_comparison(prior["raw_logits"], raw, targets, args.vocabulary)
            require(digest(prior["raw_logits"]) == prior["raw_logits_sha256"], "reference logits changed during scoring")
            row["passed"] = numerical_pass(row["comparison"])
        data["cases"].append(row)
        # Reducer inputs retain phase in fixture identity: a fresh control must
        # never accidentally substitute for a cached independent sample.
        fixture_ids = case["ids"] + targets
        (folder / "tokens.txt").write_text(",".join(map(str, fixture_ids)))
        effective = copy.deepcopy(config)
        effective.setdefault("env", {}).pop("MANTIC_NO_REUSE", None)
        effective["env"].update(MANTIC_SLOTS="0", MANTIC_SLOT_KEEP="0")
        normalized.update(name="baseline", binary_sha256=runtime["engine_sha256"], library_sha256=runtime["hip_sha256"])
        exports.append((folder, {"case": phase + "_" + case["name"], "trajectory_phase": phase,
            "cached_tokens": expected, "ids_sha256": ids_hash(fixture_ids), "context": len(case["ids"]) - 1,
            "prompt_tokens": len(case["ids"]), "capacity": capacity, "scored_tokens": len(targets),
            "vocabulary": args.vocabulary, "configs": [effective], "runs": [normalized],
            "reference_sha256": normalized["dump_sha256"], "passed": row["passed"],
            "scoring_method": data["scope"], "scoring_environment": data["launch_environment"],
            "runtime_identity": runtime, "prefill_evidence": evidence, "batch": str(args.out / "result.json")}))
        save()
        print(json.dumps({"phase": phase, "case": case["name"], "cached_tokens": expected,
                          "passed": row["passed"], "kl": row.get("comparison", {}).get("kl"),
                          "nll_delta": row.get("comparison", {}).get("nll_delta")}), flush=True)
        require(row["passed"] or args.keep_going, "numerical gate failed; remaining cases deferred")

    try:
        target_file.write_text(target_text)
        engine = Engine(config, environment, args.out / "engine", capacity, args, data["process"])
        engine.ready()
        require_requested_calibration(environment, data["process"])
        data["launch_environment"] = environment_record(engine.environment)
        for case in cases:
            score(case, "cached")
        first_tokens = {case["ids"][0] for case in cases}
        unrelated = next(i for i in range(args.vocabulary) if i not in first_tokens)
        for case in cases:
            target_file.write_text("")
            reset = engine.generate("reset_" + case["name"], [unrelated] * 17, 1, expected_cached=0, fresh=True)
            require(reset.get("cache", {}).get("kind") == "miss", "unrelated reset restored a cache")
            data["resets"].append(reset)
            score(case, "fresh")
        for case in cases:
            pair = {r["phase"]: r for r in data["cases"] if r["case"] == case["name"]}
            comparison = score_comparison(pair["fresh"]["raw_logits"], pair["cached"]["raw_logits"], targets, args.vocabulary)
            numerical_pass(comparison)  # validates finite statistics; this diagnostic does not gate the cohort
            data["cache_comparisons"].append({"case": case["name"], **comparison, "acceptance_gate": False})
        engine.quit()
        engine.close()
        engine = None
        data["runtime_identity_after"], _ = capture_identity(config, environment)
        data["host_settings_after"] = host_settings()
        require(runtime == data["runtime_identity_after"], "runtime/model changed during trajectory")
        require(data["host_settings"] == data["host_settings_after"], "host settings changed during trajectory")
        require(all(digest(p) == h for p, h in fixture_hashes.items()), "configuration or fixtures changed during scoring")
        require(digest(args.out / "config.json") == data["config_sha256"], "config snapshot changed")
        if reference:
            require(digest(args.reference / "result.json") == data["reference_result_sha256"], "reference result changed")
        profile = args.out / "engine" / "prefill.jsonl"
        data["profile"] = {"path": str(profile), "sha256": digest(profile), "bytes": profile.stat().st_size}
        runtime_binding(data)
        data["completed"] = True
        data["passed"] = all(row["passed"] for row in data["cases"])
    except BaseException as error:
        data.update(passed=False, completed=False, error=str(error))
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
    # Keep-going may publish numerically failing independent samples, but a
    # failed lifecycle, incomplete fixture or identity change publishes none.
    batch_hash = digest(args.out / "result.json")
    for folder, exported in exports:
        exported["batch_sha256"] = batch_hash
        (folder / "result.json").write_text(json.dumps(exported, indent=2, allow_nan=False) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prompts", "targets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--vocabulary", type=int, default=129280)
    parser.add_argument("--keep-going", action="store_true", help="retain all numerical failures, still return failure")
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        parser.exit(1, str(error) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
