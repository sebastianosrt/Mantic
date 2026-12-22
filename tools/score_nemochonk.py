"""Measure S8_K drift on fixed, teacher-forced Preview or Derisked histories."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from mantic_config import ROOT, load, validate_assets
from serve.frontend import ShieldedPrompt
from serve.nemochonk import Tekken, NemoTemplate
from tools import launch
from tools.bench_ds41_sessions import Engine
from tools.bench_nemochonk import VOCAB
from tools.nemochonk import benchmark_drafters, select
from tools.setup_model import gpu

QUESTIONS = {
    "code": "Implement a Python priority queue with stable tie breaking. Include tests and complexity analysis.",
    "italian": "Descrivi in italiano la storia del trasporto ferroviario in Italia e le principali tappe.",
    "math": "Prove the sum of the first n cubes formula in two different ways, justifying every step.",
    "tools": "Write twelve JSON tool calls for a file editor replacing lines in separate files. Use realistic examples.",
    "science": "Explain how astronomers determine the masses and distances of binary stars. Include a worked example.",
    "agent": "Review this source for performance bottlenecks. Give a detailed patch and benchmarks.\n",
}


def fixtures(cfg):
    tok = Tekken(Path(cfg["model_dir"]) / "tekken.json")
    tpl = NemoTemplate(Path(cfg["nemo_template"]))
    source = (ROOT / "serve/nemochonk.py").read_text()
    for i in range(100):
        for topic, question in QUESTIONS.items():
            text = question + (source[:4096 * (1 + i % 4)] if topic == "agent" else "")
            # The source excerpt contains literal Tekken markers. Render it
            # as user text with the same boundaries as Service.prepare().
            messages = [dict(role="user", content=f"Task {i+1}. {text}")]
            prompt = ShieldedPrompt(messages, None, tok, tpl.source)
            ids = prompt.encode(tpl.render(prompt.messages, enable_thinking=i % 2 == 0))
            for cached in (False, True):
                yield topic, ids, cached


def scores(reference, trial, tokens):
    def logp(x):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite target logits")
        y = x.astype(np.float64) - x.max(axis=1, keepdims=True)
        return y - np.log(np.exp(y).sum(axis=1, keepdims=True))

    if reference.shape != trial.shape or reference.shape != (len(tokens), VOCAB):
        raise ValueError("Mismatched target rows")
    if any(not 0 <= t < VOCAB for t in tokens):
        raise ValueError("Invalid history token")
    for start in range(0, len(tokens), 8):
        a, b = logp(reference[start:start+8]), logp(trial[start:start+8])
        delta = a - b
        yield from zip(a.argmax(1) == b.argmax(1), (np.exp(a) * delta).sum(1),
                       delta[np.arange(len(a)), tokens[start:start+8]])


def measure(cfg, directory, out, raw, *, reference=None, minimum=5760):
    exe = directory / "mantic-nemochonk"
    cmd = launch.tool_command(cfg, "mantic-validation", [
        "env", *(f"{k}={v}" for k, v in cfg["env"].items()), exe, *cfg["args"],
        "--benchmark", "--check-rows", "--export-controls", raw])
    cmd.insert(2, "-i")
    engine = Engine(dict(exe=cmd[0], args=cmd[1:]), os.environ.copy(), out / "engine.log")
    cases = []
    count = 0
    try:
        for i, (topic, ids, cached) in enumerate(fixtures(cfg)):
            if reference is not None and i >= len(reference):
                raise ValueError("Reference fixtures exhausted")
            options = f"mode=off fresh={int(not cached)} temperature={int(cached)} top_k=64 top_p=0.95 seed={100+i}"
            limit = 160
            if reference is not None:
                tokens = reference[i]["tokens"]
                limit = len(tokens)
                options += " force=" + ",".join(map(str, tokens))
            row = engine.generate(ids, limit, options)
            if row["cached"] != (len(ids) if cached else 0):
                raise ValueError("Unexpected cache state")
            tokens = row["ids"] + ([2] if row["finish"] == "stop" else [])
            prompt_hash = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            case = dict(topic=topic, cached=cached, tokens=tokens, prompt=prompt_hash)
            if reference is not None and case != reference[i]:
                raise ValueError(f"Different teacher-forced history at case {i}")
            count += len(tokens)
            cases.append(case)
            if count >= minimum and cached and topic == "agent":
                break
    finally:
        engine.close()
    if reference is not None and len(cases) != len(reference):
        raise ValueError("Incomplete history replay")
    if engine.proc.returncode or count < minimum or raw.stat().st_size != count * VOCAB * 4:
        raise ValueError("Incomplete score capture")
    (out / "cases.json").write_text(json.dumps(cases))
    return cases


def compare(reference, trial, cases):
    groups = defaultdict(list)
    with reference.open("rb") as a, trial.open("rb") as b:
        for case in cases:
            tokens = case["tokens"]
            def read(f):
                return np.fromfile(f, dtype="<f4", count=len(tokens)*VOCAB).reshape(len(tokens), VOCAB)
            metrics = list(scores(read(a), read(b), tokens))
            for key in ("overall", case["topic"], "cached" if case["cached"] else "fresh"):
                groups[key].extend(metrics)
        if a.read(1) or b.read(1):
            raise ValueError("Extra score rows")
    return {key: dict(rows=len(rows), **dict(zip(("top1", "kl", "nll_delta"), np.mean(rows, axis=0))))
            for key, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", default="nemochonk")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build-dev/src/nemochonk")
    benchmark_drafters(parser)
    parser.add_argument("--quantize", action="store_true", required=True, help="compare S8_K against BF16")
    args = parser.parse_args()
    directory = args.binary_dir.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True)
    configs = [load(args.config, model=args.model, quantize=q) for q in (False, True)]
    if args.drafter:
        configs = [select(cfg, args.drafter) for cfg in configs]
    for cfg in configs:
        validate_assets(cfg, binary=False)
    files = ("mantic-nemochonk", "libmantic_nemo_hip.so")
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in files}
    # Retain rows only until both captures can be compared.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base, trial = out / "base", out / "trial"
        base.mkdir()
        trial.mkdir()
        with gpu():
            cases = measure(configs[0], directory, base, Path(tmp) / "base")
            measure(configs[1], directory, trial, Path(tmp) / "trial", reference=cases)
        results = compare(Path(tmp) / "base", Path(tmp) / "trial", cases)
    report = dict(model=args.model, binaries=hashes, results=results)
    (out / "scores.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not (results["overall"]["top1"] >= .98 and results["overall"]["kl"] <= .01):
        raise SystemExit("S8_K quality gate failed")


if __name__ == "__main__":
    main()
