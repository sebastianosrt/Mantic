"""Measure speculative decoding against identical target execution in one resident process.

Use --reference to check the GGUF against Strata on original shards.
--contexts measures successive extensions of one deterministic token stream.
"""
import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from mantic_config import ROOT, load, validate_assets
from serve.nemochonk import NemoTemplate, Tekken
from tools import launch
from tools.nemochonk import TARGET, benchmark_drafters, select

PROMPTS = (
    "What is 17 times 23? Reply with the number only.",
    "Write a Python function that computes the length of the longest increasing subsequence, explaining its complexity.",
    "Complete the sentence in Italian. Il cielo di Roma al tramonto",
)
VOCAB = 262144


def draft_modes(drafter, boundary):
    """Only request paths that the selected proposal kernel implements."""
    linear = ("linear depth=2",) if boundary else tuple(f"linear depth={d}" for d in (1, 2, 3, 5))
    if drafter == "dmtp5":
        return ("off", *linear, "linear depth=6", "auto")
    tree = ("tree depth=7",) if boundary else tuple(f"tree depth={d}" for d in (3, 5, 7))
    return ("off", *linear, *tree, "auto")


def score(ref, actual):
    """KL(reference || target) and NLL change on the reference argmax, in nats."""
    def logp(x):
        if x.size != VOCAB or not np.isfinite(x).all():
            raise ValueError("Invalid logits")
        y = x.astype(np.float64) - x.max()
        return y - np.log(np.exp(y).sum())
    a, b = logp(ref), logp(actual)
    return dict(kl=float(np.sum(np.exp(a) * (a - b))), nll_delta=float((a - b)[a.argmax()]),
                top1=bool(a.argmax() == b.argmax()))


def reference(exe, model, directory, index, ids):
    path = directory / f"ref{index}"
    path.mkdir()
    with (directory / f"ref{index}.log").open("w") as log:
        subprocess.run([exe, "--model", model, "--expert-profile", "off", "--cpu-threads", "1",
                        "--vram-experts-gb", "0", "--promote", "0", "--reasoning", "none",
                        "--chat", PROMPTS[index], "--gen", "1", "--dump-taps", path],
                       stdout=log, stderr=log, check=True)
    record = (directory / f"ref{index}.log").read_text()
    match = re.search(r"Prompt tokens \(\d+\): ([\d ]+)", record)
    if not match or [int(v) for v in match[1].split()] != ids:
        raise ValueError(f"Shard reference used different prompt tokens for case {index}")
    return np.fromfile(path / "last_logits.bin", "<f4")


def requests(folder, contexts, limit, boundary=None, template=None, *, drafter):
    tok = Tekken(folder / "tekken.json")
    tpl = NemoTemplate(Path(template) if template else folder / "chat_template.jinja")
    ids = [tok.encode(tpl.render([dict(role="user", content=p)], enable_thinking=False), True)
           for p in PROMPTS]
    if contexts or boundary:
        body = ids[1][2:-3]
        def repeated(n):
            return [1, 3] + (body * (n // len(body) + 1))[:n-2]
        if contexts:
            for n in (512, 4096, 32768, 131072, 262144-limit-8):
                yield n, "auto", False, repeated(n), f"GEN {limit} temperature=0"
            return
        # Cross either the dense/sparse attention switch or a virtual memory
        # and draft window boundary during verification, including rejected rows.
        ids = [repeated(boundary - 4)]
    shapes = draft_modes(drafter, boundary)
    for sampled in (False, True):
        for i, seq in enumerate(ids):
            for mode in shapes:
                keys = "temperature=0.8 top_p=0.95 seed=777" if sampled else "temperature=0"
                yield boundary or i, mode, sampled, seq, f"GEN {limit} mode={mode} {keys}"


def run(cfg, args, folder):
    drafter = cfg["nemo_drafter"]
    cases = list(requests(Path(cfg["model_dir"]), args.contexts, args.tokens, args.boundary, cfg["nemo_template"],
                          drafter=drafter))
    refs = []
    if args.reference:
        source = Path(cfg["model_dir"])
        if not cfg.get("nemochonk_derisked"):
            source = source.parent / TARGET
        for i, mode, sampled, ids, _ in cases:
            if not sampled and mode == "off":
                refs.append(reference(args.reference, source, folder, i, ids))
    inputs = "".join(f"{line} {','.join(map(str, ids))}\n" for _, _, _, ids, line in cases)
    dump = folder / "prompt.bin"
    cmd = launch.tool_command(cfg, "mantic-validation", [
        "env", *(f"{k}={v}" for k, v in cfg["env"].items()), cfg["exe"], *cfg["args"],
        "--benchmark", *(["--check-rows"] if args.check_rows else []), "--prefill", args.prefill, "--decode", args.decode, "--dump", dump])
    cmd.insert(2, "-i")
    with (folder / "engine.log").open("w") as log:
        proc = subprocess.run(cmd, input=inputs, text=True, stdout=log, stderr=subprocess.STDOUT)
    proc.check_returncode()
    rows = []
    tokens = []
    for line in (folder / "engine.log").read_text().splitlines():
        if line.startswith("T "):
            tokens.append(int(line[2:]))
        if line.startswith("DONE "):
            rows.append((tokens, line.split()))
            tokens = []
    logits = np.memmap(dump, "<f4", mode="r").reshape(-1, VOCAB)
    if len(cases) != len(rows) or len(cases) != len(logits):
        raise RuntimeError(f"Incomplete run in {folder}")
    results, baseline = [], {}
    for (i, mode, sampled, ids, _), (tokens, row), values in zip(cases, rows, logits):
        if len(tokens) != int(row[1]) or int(row[2]) != len(ids) or row[5] not in ("stop", "length"):
            raise ValueError(f"Unexpected completion {row}")
        key = (i, sampled)
        if mode == "off":
            baseline[key] = (tokens, values)
        item = dict(case=i, mode=mode, drafter=drafter, sampled=sampled, tokens=len(tokens), reused=int(row[8]),
                    prompt_tokens=len(ids), finish=row[5], expert_hits=int(row[9]), expert_routes=int(row[10]),
                    prompt_ms=float(row[3]), decode_ms=float(row[4]), draft_ms=float(row[12]),
                    verify_ms=float(row[13]), accepted=int(row[6]), offered=int(row[7]), rounds=int(row[11]),
                    tps=max(0, len(tokens)-1) * 1000 / float(row[4]) if float(row[4]) else None)
        # DMTP can decline even its first proposal below the confidence floor.
        if drafter == "dflash2" and mode != "off" and len(tokens) > 1 and not item["offered"]:
            raise ValueError(f"The selected drafter did not draft in case {i}")
        if args.contexts and results and item["reused"] < results[-1]["prompt_tokens"]:
            raise ValueError(f"Lost the previous prefix in case {i}")
        if args.boundary and len(tokens) <= 5:
            raise ValueError(f"Generation ended before crossing {i}")
        if not args.contexts:
            plain, logits0 = baseline[key]
            item.update(same_tokens=tokens == plain, same_prompt_logits=np.array_equal(values, logits0))
            if refs and mode == "off" and not sampled:
                item.update(score(refs[i], values))
        print(json.dumps(item), flush=True)
        results.append(item)
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(not v.get("same_tokens", True) or not v.get("same_prompt_logits", True) or
           not v.get("top1", True) or v.get("kl", 0) > .001 or abs(v.get("nll_delta", 0)) > .01 for v in results):
        raise SystemExit(f"Numerical checks failed. See {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    benchmark_drafters(parser)
    parser.add_argument("--quantize", action="store_true", help="run with S8_K target projections")
    parser.add_argument("--binary-dir", type=Path, help="frozen engine and HIP helper under the checkout")
    parser.add_argument("--config")
    parser.add_argument("--model", default="nemochonk")
    parser.add_argument("--tokens", type=int, default=56)
    for name in ("prefill", "decode"):
        parser.add_argument("--" + name, choices=("ordered", "hip", "cpu", "mixed"), default="ordered")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--reference", type=Path, help="path to strata-nemochonk")
    options.add_argument("--contexts", action="store_true")
    options.add_argument("--boundary", type=int, choices=(2048, 4096),
                         help="measure matched trajectories starting four tokens before a context boundary")
    parser.add_argument("--check-rows", action="store_true",
                        help="compare all visited target logits bit for bit, including EOS (adds timing overhead)")
    args = parser.parse_args()
    if args.check_rows and (args.contexts or args.tokens > 512):
        parser.error("--check-rows requires paired requests of at most 512 tokens")
    if (args.prefill == "ordered") != (args.decode == "ordered"):
        parser.error("Use the ordered layout for both phases or neither")
    cfg = load(args.config, quantize=args.quantize, model=args.model)
    if cfg["checkpoint"] != "nemochonk" or not 1 <= args.tokens <= 4096:
        parser.error("Select NemoChonk and a token count from 1 through 4096")
    if args.drafter:
        cfg = select(cfg, args.drafter)
    if args.contexts and cfg["max_context"] < 262144:
        parser.error("--contexts needs max_context of 262144")
    if args.boundary and (args.tokens <= 5 or args.boundary - 4 + args.tokens > cfg["max_context"]):
        parser.error("Choose at least six output tokens and enough context to cross the boundary")
    validate_assets(cfg, binary=not args.binary_dir)
    if args.binary_dir:
        cfg["exe"] = str(args.binary_dir.resolve() / "mantic-nemochonk")
    folder = ROOT / "artifacts" / "nemochonk" / str(time.time_ns())
    folder.mkdir(parents=True)
    print(folder, flush=True)
    with launch.GPU_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if launch.capture(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
            raise RuntimeError("The GPU is in use")
        run(cfg, args, folder)


if __name__ == "__main__":
    main()
