#!/usr/bin/env python3
"""Measure how far a candidate engine is from a reference one: full-vocabulary KL on real text.

Every case is a piece of text - a prefix that goes through the prompt path, then up to 256 of the text's own next
tokens teacher-forced through the token path (the engine's test-only CACHE_SCORE interface, as
score_ds41_batch.py uses it, but with each case's own continuation instead of one fixed target list). The same
cases run in a reference engine and in a candidate; the report is the mean KL(reference || candidate), the NLL
change on the text and the top-1 agreement, overall and by slice (code, english, ...).

  fixture   cut cases out of local text files with the pack's tokenizer
  score     run one engine over the cases (with --reference: compare as it goes, and gate)
  compare   compare two completed score directories (reference against reference gives the noise floor)

Prefix reuse and speculation are off while scoring. Timings from these runs are not performance evidence.
Acquire the deployment GPU lock externally.
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np

try:
    from .bench_ds41_prefill import context_from_args, ids_hash
    from .check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from .check_ds41_prefix_reuse import score_comparison
except ImportError:
    from bench_ds41_prefill import context_from_args, ids_hash
    from check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from check_ds41_prefix_reuse import score_comparison

MAX_TARGETS = 256   # the engine's limit on teacher-forced tokens a request
SCORE_ENV = {"MANTIC_NO_REUSE": "1", "MANTIC_SLOTS": "0", "MANTIC_SLOT_KEEP": "0"}


def split_case(case, default_targets, vocabulary):
    """(prompt ids, target ids) of a case: its prefix_tokens when given, else its last default_targets ids."""
    ids = case["ids"]
    require(isinstance(ids, list) and all(type(t) is int and 0 <= t < vocabulary for t in ids), "invalid token ids: " + str(case.get("name")))
    prefix = case.get("prefix_tokens", len(ids) - default_targets)
    require(type(prefix) is int and 0 < prefix < len(ids), "a case needs a prefix and at least one scored token: " + str(case.get("name")))
    targets = ids[prefix:prefix + MAX_TARGETS]
    return ids[:prefix], targets


def safe_name(name):
    folder = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    require(folder not in ("", ".", ".."), "case name is not usable as a directory: " + repr(name))
    return folder


def text_nll(path, targets, vocabulary):
    """Mean NLL of the targets under a raw full-vocabulary logits dump (rows x vocabulary f32)."""
    require(Path(path).stat().st_size == len(targets) * vocabulary * 4, "incomplete score dump")
    total = 0.0
    with Path(path).open("rb") as raw:
        for start in range(0, len(targets), 8):
            stop = min(start + 8, len(targets))
            rows = np.fromfile(raw, dtype="<f4", count=(stop - start) * vocabulary).astype(np.float64).reshape(-1, vocabulary)
            require(np.isfinite(rows).all(), "nonfinite logits")
            rows -= rows.max(axis=1, keepdims=True)
            rows -= np.log(np.exp(rows).sum(axis=1, keepdims=True))
            total -= rows[np.arange(stop - start), targets[start:stop]].sum()
    return total / len(targets)


def summarize(cases, max_kl, max_nll_delta):
    """Position-weighted means over the compared cases, overall and by slice, and the gate on each."""
    compared = [c for c in cases if c.get("comparison")]
    require(bool(compared), "no compared cases")

    def mean(rows, key):
        weight = sum(r["scored_tokens"] for r in rows)
        return sum(r["comparison"][key] * r["scored_tokens"] for r in rows) / weight

    def block(rows):
        worst = max(rows, key=lambda r: r["comparison"]["kl"])
        out = {"cases": len(rows), "positions": sum(r["scored_tokens"] for r in rows), "kl": mean(rows, "kl"),
               "nll_delta": mean(rows, "nll_delta"), "same_top1_fraction": mean(rows, "same_top1_fraction"),
               "worst_case": worst["name"], "worst_case_kl": worst["comparison"]["kl"]}
        out["passed"] = out["kl"] <= max_kl and out["nll_delta"] <= max_nll_delta
        return out

    slices = {}
    for row in compared:
        slices.setdefault(row.get("slice", "all"), []).append(row)
    summary = {"overall": block(compared), "slices": {name: block(rows) for name, rows in sorted(slices.items())},
               "thresholds": {"mean_kl": max_kl, "mean_nll_delta": max_nll_delta}}
    # the bar holds on every slice: a pack that is fine on code and broken on prose does not pass on the average
    summary["passed"] = summary["overall"]["passed"] and all(b["passed"] for b in summary["slices"].values())
    return summary


def compare_case(reference_row, row, targets, vocabulary):
    require(reference_row["prompt_ids_sha256"] == row["prompt_ids_sha256"] and
            reference_row["targets_sha256"] == row["targets_sha256"], "reference case differs: " + row["name"])
    require(digest(reference_row["logits"]) == reference_row["logits_sha256"], "reference logits changed: " + row["name"])
    comparison = score_comparison(reference_row["logits"], row["logits"], targets, vocabulary)
    comparison.pop("per_position_nll_delta", None)
    return comparison


def load_cases(manifest, names, default_targets, vocabulary, context):
    cases = []
    for original in manifest["cases"]:
        if names and original["name"] not in names:
            continue
        prompt, targets = split_case(original, default_targets, vocabulary)
        require(len(prompt) + len(targets) + 8 <= context, "case exceeds the context: " + original["name"])
        cases.append({"name": original["name"], "slice": original.get("slice", "all"), "prompt": prompt, "targets": targets})
    require(bool(cases) and (not names or set(names) == {c["name"] for c in cases}), "unknown or empty case selection")
    require(len({safe_name(c["name"]) for c in cases}) == len(cases), "case names collide as directories")
    return cases


def score(args):
    out = args.out.resolve()
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    cases = load_cases(json.loads(args.prompts.read_text()), args.cases, args.targets, args.vocabulary, context)
    reference = json.loads((args.reference / "result.json").read_text()) if args.reference else None
    if reference:
        require(reference.get("completed") is True and reference["vocabulary"] == args.vocabulary, "reference run is not complete")
        reference_rows = {r["name"]: r for r in reference["cases"]}
        require(all(c["name"] in reference_rows for c in cases), "reference run lacks a case")
    out.mkdir(parents=True, exist_ok=False)
    target_file, score_file = out / "targets.txt", out / "latest.f32"
    env = dict(os.environ, **config.get("env", {}))
    env.update(SCORE_ENV, MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    data = {"passed": False, "completed": False, "started_at": time.time(), "config": config,
            "config_sha256": digest(args.config), "prompts_sha256": digest(args.prompts), "vocabulary": args.vocabulary,
            "capacity": context, "cases": [], "process": {},
            "reference": str(args.reference.resolve()) if args.reference else None,
            "scope": "prefix through the prompt path, the text's own continuation teacher-forced through the token "
                     "path, full vocabulary; one model load, cold prefix a case; timings are diagnostic only"}

    def save():
        temp = out / "result.tmp"
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(out / "result.json")

    engine = None
    try:
        engine = Engine(config, env, out / "engine", context, args, data["process"])
        engine.ready()
        require_requested_calibration(env, data["process"])
        save()
        for case in cases:
            target_file.write_text(" ".join(map(str, case["targets"])))
            record = engine.generate(case["name"], case["prompt"], 1, expected_cached=0, fresh=True)
            folder = out / safe_name(case["name"])
            folder.mkdir()
            logits = folder / "logits.f32"
            shutil.move(score_file, logits)
            row = {"name": case["name"], "slice": case["slice"], "prompt_tokens": len(case["prompt"]),
                   "prompt_ids_sha256": ids_hash(case["prompt"]), "targets_sha256": ids_hash(case["targets"]),
                   "scored_tokens": len(case["targets"]), "logits": str(logits), "logits_sha256": digest(logits),
                   "nll": text_nll(logits, case["targets"], args.vocabulary),
                   "prefill_ms": record.get("prefill_ms"), "wall_s": record.get("wall_s")}
            if reference:
                row["comparison"] = compare_case(reference_rows[case["name"]], row, case["targets"], args.vocabulary)
                if not args.keep_logits:
                    logits.unlink()
                    row["logits"] = None
            data["cases"].append(row)
            save()
            print(json.dumps({"case": row["name"], "slice": row["slice"], "nll": round(row["nll"], 5),
                              "kl": row.get("comparison", {}).get("kl"),
                              "nll_delta": row.get("comparison", {}).get("nll_delta")}), flush=True)
        engine.quit()
        require(digest(args.config) == data["config_sha256"] and digest(args.prompts) == data["prompts_sha256"],
                "configuration or fixtures changed during scoring")
        data["completed"] = True
        if reference:
            data["summary"] = summarize(data["cases"], args.max_kl, args.max_nll_delta)
            data["passed"] = data["summary"]["passed"]
        else:
            data["passed"] = True
    except BaseException as error:
        data["error"] = str(error)
        raise
    finally:
        try:
            if engine is not None:
                engine.close()
        finally:
            data["finished_at"] = time.time()
            save()
    return data


def compare(args):
    reference = json.loads((args.reference / "result.json").read_text())
    candidate = json.loads((args.candidate / "result.json").read_text())
    require(reference.get("completed") is True and candidate.get("completed") is True, "both runs must be complete")
    require(reference["vocabulary"] == candidate["vocabulary"], "vocabulary differs")
    manifest = json.loads(args.prompts.read_text())
    cases = {c["name"]: c for c in load_cases(manifest, None, args.targets, reference["vocabulary"], reference["capacity"])}
    reference_rows = {r["name"]: r for r in reference["cases"]}
    rows = []
    for row in candidate["cases"]:
        require(row["name"] in reference_rows and row["name"] in cases and row.get("logits"), "case is missing or its logits were not kept: " + row["name"])
        targets = cases[row["name"]]["targets"]
        require(ids_hash(targets) == row["targets_sha256"], "fixture differs from the scored run: " + row["name"])
        require(digest(row["logits"]) == row["logits_sha256"], "candidate logits changed: " + row["name"])
        rows.append(dict(row, comparison=compare_case(reference_rows[row["name"]], row, targets, reference["vocabulary"])))
    report = {"reference": str(args.reference.resolve()), "candidate": str(args.candidate.resolve()),
              "summary": summarize(rows, args.max_kl, args.max_nll_delta),
              "cases": [{"name": r["name"], "slice": r["slice"], **{k: r["comparison"][k] for k in ("kl", "nll_delta", "same_top1_fraction", "max_row_kl")}} for r in rows]}
    report["passed"] = report["summary"]["passed"]
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def build_fixture(encode, slices, prefix, targets, per_slice):
    """Cases cut from text files: per slice the first per_slice files (sorted) long enough for prefix + targets.

    A file contributes one window, placed by its own hash so that neighbouring files do not all start at their
    licence header.  Only token ids and file hashes are kept.
    """
    require(prefix > 0 and 0 < targets <= MAX_TARGETS and per_slice > 0, "invalid fixture geometry")
    cases = []
    for name, paths in sorted(slices.items()):
        taken = 0
        for path in sorted(map(Path, paths)):
            if taken == per_slice:
                break
            raw = path.read_bytes()
            try:
                ids = encode(raw.decode("utf-8"))
            except UnicodeDecodeError:
                continue
            need = prefix + targets
            if len(ids) < need:
                continue
            content = hashlib.sha256(raw).hexdigest()
            start = int(content[:8], 16) % (len(ids) - need + 1)
            window = ids[start:start + need]
            cases.append({"name": f"{name}-{taken:03d}", "slice": name, "source": path.name, "source_sha256": content,
                          "prefix_tokens": prefix, "scored_tokens": targets, "ids_sha256": ids_hash(window), "ids": window})
            taken += 1
        require(taken > 0, "no file of slice %s holds %d tokens" % (name, prefix + targets))
    return {"schema": 1, "prefix_tokens": prefix, "scored_tokens": targets, "cases": cases}


def fixture(args):
    try:
        from .mantic_tokenizer import Tokenizer
    except ImportError:
        from mantic_tokenizer import Tokenizer
    encode = Tokenizer.from_dir(args.tokenizer).encode
    slices = {}
    for name, pattern in args.slice:
        slices.setdefault(name, []).extend(p for p in glob.glob(pattern, recursive=True) if Path(p).is_file())
    manifest = build_fixture(encode, slices, args.prefix, args.targets, args.per_slice)
    args.out.write_text(json.dumps(manifest) + "\n")
    return {name: sum(c["slice"] == name for c in manifest["cases"]) for name in slices}


def slice_argument(value):
    name, _, pattern = value.partition("=")
    if not name or not pattern:
        raise argparse.ArgumentTypeError("expected name=glob")
    return name, pattern


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixture", help="cut cases out of text files")
    f.add_argument("--tokenizer", type=Path, required=True)
    f.add_argument("--slice", type=slice_argument, action="append", required=True, metavar="NAME=GLOB")
    f.add_argument("--prefix", type=int, default=1024)
    f.add_argument("--targets", type=int, default=128)
    f.add_argument("--per-slice", type=int, default=24)
    f.add_argument("--out", type=Path, required=True)
    for name in ("score", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--prompts", type=Path, required=True)
        s.add_argument("--targets", type=int, default=128, help="scored tokens of a case without prefix_tokens")
        s.add_argument("--max-kl", type=float, default=.03)
        s.add_argument("--max-nll-delta", type=float, default=.03)
        s.add_argument("--reference", type=Path, required=name == "compare", help="a completed score directory")
        if name == "score":
            s.add_argument("--config", type=Path, required=True)
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--cases", nargs="+")
            s.add_argument("--vocabulary", type=int, default=129280)
            s.add_argument("--keep-logits", action="store_true", help="keep a compared run's dumps (66 MB a case)")
        else:
            s.add_argument("--candidate", type=Path, required=True)
            s.add_argument("--out", type=Path)
    return p


def main():
    p = parser()
    args = p.parse_args()
    args.spec, args.stop_after_tokens = 0, 1
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 1800
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 15, 90, 15
    try:
        if args.command == "fixture":
            print(json.dumps(fixture(args)))
            return 0
        result = score(args) if args.command == "score" else compare(args)
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        p.exit(1, str(error) + "\n")
    if "summary" in result:
        print(json.dumps(result["summary"], indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
