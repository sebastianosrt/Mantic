#!/usr/bin/env python3
"""Prepare fixed HumanEval prompts or export native GEN samples for sandbox grading.

Generation uses bench_ds41_prefill: all 164 tasks share one engine process,
--warmups 0 --repetitions 1, without --output-tokens or --reuse. This tool never
executes generated code. Use the pinned EvalPlus evaluator in a sandbox.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bench_ds41_prefill import ids_hash

INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
SAMPLING = {"temperature": 0, "top_p": 1, "top_k": 0, "seed": 1017, "spec": 1}
TASKS = {f"HumanEval/{i}" for i in range(164)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(dataset, tokenizer_path):
    from serve.frontend import ChatTemplate
    from tools.mantic_tokenizer import Tokenizer
    problems = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    if len(problems) != 164 or {p["task_id"] for p in problems} != TASKS:
        raise ValueError("the complete 164-task HumanEval dataset is required")
    tokenizer = Tokenizer.from_dir(tokenizer_path)
    bos = tokenizer.special_ids.get("tokenizer.ggml.bos_token_id")
    template = ChatTemplate(tokenizer_path / "chat_template.jinja",
                            bos_token=tokenizer.tokens[bos] if isinstance(bos, int) else "", dsml41=True)
    cases = []
    for problem in sorted(problems, key=lambda p: int(p["task_id"].split("/")[1])):
        text = INSTRUCTION + "\n```python\n" + problem["prompt"].strip() + "\n```"
        prompt = template.render([{"role": "user", "content": text}], enable_thinking=False)
        ids = tokenizer.encode(prompt, parse_special=True)
        cases.append({"name": problem["task_id"], "workload": "coding_quality", "ids": ids,
                      "ids_sha256": ids_hash(ids), "tokens": 2048, **SAMPLING})
    return {"schema": 1, "dataset": str(dataset.resolve()), "dataset_sha256": digest(dataset),
            "tokenizer": str(tokenizer_path.resolve()),
            "tokenizer_sha256": {p.name: digest(p) for p in sorted(tokenizer_path.iterdir()) if p.is_file()},
            "reasoning_effort": "none", "instruction": INSTRUCTION, "samples_per_task": 1, "cases": cases}


def checked_runs(manifest, result):
    if not result.get("passed") or result.get("engine_exit_code") != 0 or result.get("forced_cleanup"):
        raise ValueError("generation did not finish cleanly")
    if result.get("warmups") != 0 or result.get("repetitions") != 1 or result.get("reuse"):
        raise ValueError("quality requires one fresh sample per task without warmups or retries")
    cases = {case["name"]: case for case in manifest["cases"]}
    runs = result["runs"]
    if set(cases) != TASKS or len(manifest["cases"]) != 164 or len(runs) != 164 or {r["name"] for r in runs} != TASKS:
        raise ValueError("missing or duplicated coding tasks")
    for row in runs:
        case = cases[row["name"]]
        if row.get("warmup") or row.get("repetition") != 0 or row.get("sampling") != SAMPLING:
            raise ValueError("coding sampling changed")
        if (row.get("cached_tokens") != 0 or row.get("prompt_tokens") != len(case["ids"]) or
                row.get("prompt_ids_sha256") != ids_hash(case["ids"])):
            raise ValueError("coding prompt changed")
        if (row.get("requested_output_tokens") != 2048 or row.get("finish") not in ("stop", "length") or
                not 0 < row.get("output_tokens", 0) <= 2048 or
                row["output_tokens"] != len(row["output_ids"]) or
                row.get("output_sha256") != ids_hash(row["output_ids"])):
            raise ValueError("invalid coding output")
    return runs


def export(manifest_path, result_path, out):
    from tools.mantic_tokenizer import Tokenizer
    manifest, result = (json.loads(p.read_text()) for p in (manifest_path, result_path))
    if result["prompt_manifest_sha256"] != digest(manifest_path):
        raise ValueError("coding manifest changed")
    runs = checked_runs(manifest, result)
    tokenizer_path = Path(manifest["tokenizer"])
    if any(digest(tokenizer_path / name) != value for name, value in manifest["tokenizer_sha256"].items()):
        raise ValueError("tokenizer changed")
    tokenizer = Tokenizer.from_dir(tokenizer_path)
    samples = [{"task_id": r["name"], "solution": tokenizer.decode(r["output_ids"])} for r in runs]
    with out.open("x") as stream:
        stream.write("".join(json.dumps(r) + "\n" for r in samples))
    metadata = {"schema": 1, "tasks": 164, "dataset_sha256": manifest["dataset_sha256"],
                "manifest_sha256": digest(manifest_path), "generation_sha256": digest(result_path),
                "samples_sha256": digest(out), "binary_sha256": result["binary_sha256"],
                "config": result["config"], "environment_overrides": result["environment_overrides"],
                "sampling": SAMPLING, "max_tokens": 2048, "reasoning_effort": "none"}
    with out.with_suffix(".manifest.json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    exp = commands.add_parser("export")
    exp.add_argument("--prompts", type=Path, required=True)
    exp.add_argument("--result", type=Path, required=True)
    exp.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.dataset, args.tokenizer)
        with args.out.open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    else:
        export(args.prompts, args.result, args.out)


if __name__ == "__main__":
    main()
