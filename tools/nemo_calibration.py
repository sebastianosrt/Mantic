"""Measure the optional Preview drafter under the service GPU lock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import tempfile

from tools import nemochonk
from tools.source_integrity import file_hash

# Separate from the release benchmark and quality corpora.
QUESTIONS = (
    "Implement a ring buffer in Python with push, pop and unit tests covering wraparound.",
    "Explain how the water cycle influences weather near a large lake. Give several examples.",
    "Write six short sections for a field guide to the geology of the Alps.",
)
CANDIDATES = ("dflash2", "dmtp5")


def companion(cfg):
    return Path(cfg["model_dir"]).parent / (nemochonk.TARGET + "-Strata") / nemochonk.DMTP


def select(cfg, draft):
    """Return a separate launch config. Never replace the configured DFlash2 folder."""
    if draft not in CANDIDATES or (draft == "dmtp5" and cfg.get("nemochonk_derisked")):
        raise ValueError("Unsupported NemoChonk drafter")
    args = list(cfg["args"])
    folder = cfg["draft_dir"]
    if draft == "dmtp5":
        path = companion(cfg)
        folder = str(path.parent)
        args[args.index("--drafter") + 1] = str(path)
    return dict(cfg, draft_dir=folder, args=args, nemo_drafter=draft)


def identity(cfg):
    from tools.launch import capture, image
    folder = Path(cfg["exe"]).parent
    with (folder / "BUILD.json").open() as manifest:
        files = json.load(manifest)["files"]
    hardware = capture(["nvidia-smi", "--query-gpu=uuid,driver_version,power.limit,pcie.link.width.max",
                        "--format=csv,noheader", "--id=0"]).strip()
    return dict(version=1, gpu=hardware, image=image(), context=cfg["max_context"],
                sessions=cfg["nemochonk_sessions"], precision=cfg["precision"],
                assets={**nemochonk.PINS, nemochonk.DMTP: nemochonk.DMTP_HASH},
                build={k: files[k] for k in nemochonk.BINARIES})


def winner(scores):
    """Require a reproducible gain and protect throughput at the configured capacity."""
    rates = {}
    for name in CANDIDATES:
        groups = scores[name]
        if not isinstance(groups, dict) or set(groups) not in ({"solo"}, {"solo", "full"}):
            raise ValueError("Invalid calibration levels")
        rates[name] = {}
        for level, samples in groups.items():
            if len(samples) != 3 or not all(math.isfinite(x) and x > 0 for x in samples):
                raise ValueError("Invalid calibration timing")
            rates[name][level] = statistics.median(samples)
    base, candidate = (rates[key] for key in CANDIDATES)
    if base.keys() != candidate.keys():
        raise ValueError("Mismatched calibration levels")
    ratios = [candidate[key] / rate for key, rate in base.items()]
    return "dmtp5" if min(ratios) >= .98 and statistics.geometric_mean(ratios) > 1.02 else "dflash2"


def measure(cfg, directory):
    from serve.nemochonk import Tekken, NemoTemplate
    from tools.bench_ds41_sessions import Engine
    from tools.launch import tool_command
    tok = Tekken(Path(cfg["model_dir"]) / "tekken.json")
    tpl = NemoTemplate(Path(cfg["nemo_template"]))
    sessions = cfg["nemochonk_sessions"]
    prompts = [[tok.encode(tpl.render([dict(role="user", content=f"Task {i+1}. {q}")],
                                     enable_thinking=False), True) for i in range(sessions)] for q in QUESTIONS]
    cmd = tool_command(cfg, "mantic-calibration",
                       ["env", *(f"{k}={v}" for k, v in cfg["env"].items()), cfg["exe"], *cfg["args"]])
    cmd.insert(2, "-i")
    log = directory / (cfg["nemo_drafter"] + ".log")
    engine = Engine(dict(exe=cmd[0], args=cmd[1:]), os.environ.copy(), log)
    outputs, rates = [], {}
    try:
        if engine.parallel != sessions:
            raise RuntimeError("Unexpected calibration parallelism")
        with ThreadPoolExecutor(sessions) as pool:
            def group(rows, limit, sampler):
                jobs = [pool.submit(engine.generate, p, limit, sampler, 90) for p in rows]
                return [job.result() for job in jobs]
            group(prompts[0], 24, "temperature=0")
            for n in sorted({1, sessions}):
                samples = []
                for rep in range(3):
                    count = elapsed = 0
                    for j, prompt in enumerate(prompts):
                        sampler = "temperature=0" if j < 2 else "temperature=0.8 top_p=0.96 top_k=40 seed=419"
                        group(prompt[:n], 1, sampler)
                        rows = group(prompt[:n], 64, sampler)
                        if any(len(r["ids"]) < 2 or r["finish"] not in ("length", "stop")
                               or r["cached"] != len(prompt[i]) for i, r in enumerate(rows)):
                            raise RuntimeError("Incomplete drafter calibration")
                        count += sum(len(r["ids"]) - 1 for r in rows)
                        elapsed += max(r["times"][-1] for r in rows) - min(r["times"][0] for r in rows)
                        outputs.extend(r["ids"] for r in rows)
                    samples.append(count / elapsed)
                rates["solo" if n == 1 else "full"] = samples
    finally:
        engine.close()
    if engine.proc.returncode:
        raise RuntimeError(f"Calibration engine failed. See {log}")
    return rates, hashlib.sha256(json.dumps(outputs).encode()).hexdigest()


def resolve(cfg, root, *, calibrate=False):
    """Check never benchmarks. Only launch calls with calibrate=True under both locks."""
    fallback = dict(drafter="dflash2")
    if cfg.get("nemochonk_derisked") or not cfg.get("model_dir") or not companion(cfg).is_file():
        return dict(fallback, calibration="unavailable")
    try:
        file_hash(companion(cfg), expected=nemochonk.DMTP_HASH)
        key = identity(cfg)
        tag = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        directory = root / "runtime" / "nemo-calibration" / tag
        path = directory / "result.json"
        if path.is_file():
            try:
                result = json.loads(path.read_text())
                if (result["key"] == key and result["drafter"] == winner(result["scores"])
                        and result["outputs"]["dflash2"] == result["outputs"]["dmtp5"]
                        and ("full" in result["scores"]["dflash2"]) == (key["sessions"] > 1)):
                    return dict(drafter=result["drafter"], calibration="cached")
            except (ValueError, KeyError, TypeError, OverflowError):
                pass
        if not calibrate:
            return dict(fallback, calibration="pending")
        directory.mkdir(parents=True, exist_ok=True)
        scores, hashes = {}, {}
        for draft in CANDIDATES:
            print(f"Calibrating NemoChonk {draft} for {key['sessions']} sessions", file=sys.stderr, flush=True)
            scores[draft], hashes[draft] = measure(select(cfg, draft), directory)
        if hashes["dflash2"] != hashes["dmtp5"]:
            raise RuntimeError("Drafter token mismatch")
        draft = winner(scores)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as out:
            json.dump(dict(key=key, scores=scores, drafter=draft, outputs=hashes), out, indent=2)
        Path(out.name).replace(path)
        return dict(drafter=draft, calibration="measured")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError, queue.Empty) as exc:
        print(f"NemoChonk using DFlash2 after calibration error ({exc})", file=sys.stderr)
        return dict(fallback, calibration="failed")
