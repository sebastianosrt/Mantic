#!/usr/bin/env python3
"""Teacher-forced comparison using immutable IDs and complete full-vocabulary references.

Run inside the inference container under the same host GPU lock as the throughput harness.
The manifest contains complete prefix+continuation IDs; --context is the unscored prefix.
The engine intentionally scores positions strictly after that context boundary.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

try:
    from .bench_ds41_prefill import context_from_args, ids_hash
except ImportError:
    from bench_ds41_prefill import context_from_args, ids_hash


SCORE = re.compile(r"^SCORE (\d+) tokens: nll ([\d.eE+-]+)([^\n]*)$", re.MULTILINE)
KL = re.compile(r"\| vs ref: KL ([\d.eE+-]+) \(max ([\d.eE+-]+)\)")


def expert_prefix(prefix):
    """The expert engine's variables: MANTIC_X, but STRATA_GLM_X in the frozen reference binary."""
    return 'STRATA_GLM_' if prefix == 'STRATA_' else prefix


def score_environment(config, index, context, reference, dump_path):
    namespace = config.get('reference_namespace', 'mantic')
    if namespace not in ('mantic', 'strata') or (namespace == 'strata' and index != 0):
        raise ValueError('Only the frozen baseline may use the strata reference namespace')
    prefix = 'STRATA_' if namespace == 'strata' else 'MANTIC_'
    expert = expert_prefix(prefix)
    env = dict(os.environ, **config.get('env', {}))
    for key in list(env):
        if key.startswith(('MANTIC_SCORE', 'STRATA_GLM_SCORE')):
            del env[key]
    env.update({expert + 'SCORE': str(context), expert + 'SCORE_PREFILL': 'required',
                expert + 'NO_REUSE': '1', expert + 'SCORE_DUMP': str(dump_path)})
    if index == 1:
        env[expert + 'SCORE_REF'] = str(reference)
    return env, prefix


def parse_score(text, expected, reference=False):
    matches = list(SCORE.finditer(text))
    if len(matches) != 1 or int(matches[0][1]) != expected:
        raise ValueError("missing, duplicate, or incomplete SCORE result")
    row = matches[0]
    result = {"tokens": int(row[1]), "nll": float(row[2])}
    if reference:
        comparison = KL.search(row[3])
        if comparison is None:
            raise ValueError("missing reference comparison")
        result.update(kl=float(comparison[1]), kl_max=float(comparison[2]))
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite score")
    return result


def run(args):
    configs = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
    capacities = [context_from_args(c["args"]) for c in configs]
    if capacities[0] != capacities[1]:
        raise ValueError("baseline/candidate context capacities differ")
    manifest = json.loads(args.prompts.read_text())
    cases = [c for c in manifest["cases"] if c["name"] == args.case]
    if len(cases) != 1:
        raise ValueError("case must identify exactly one fixture")
    ids = cases[0]["ids"]
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("invalid token IDs")
    digest = ids_hash(ids)
    if cases[0].get("ids_sha256", digest) != digest:
        raise ValueError("fixture hash mismatch")
    expected = len(ids) - args.context - 1
    if args.context < 0 or expected < 1 or len(ids) + 1 + 8 > capacities[0]:
        raise ValueError("invalid scoring prefix or context budget")
    args.out.mkdir(parents=True, exist_ok=False)
    tokens = args.out.resolve() / "tokens.txt"
    tokens.write_text(",".join(map(str, ids)))
    reference = args.out.resolve() / "reference.f32"
    result = {"case": args.case, "ids_sha256": digest, "context": args.context,
              "capacity": capacities[0], "scored_tokens": expected, "started_at": time.time(),
              "configs": configs, "runs": [], "passed": False}
    try:
        for index, config in enumerate(configs):
            name = ["baseline", "candidate"][index]
            dump_path = reference if index == 0 else args.out.resolve() / "candidate.f32"
            env, prefix = score_environment(config, index, args.context, reference, dump_path)
            exe = Path(config["exe"])
            with exe.open("rb") as stream:
                binary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if prefix == 'STRATA_':
                frozen = Path(__file__).resolve().parents[1] / 'rollback/reference/manifest.json'
                if binary_hash != json.loads(frozen.read_text())['files']['strata']:
                    raise ValueError('Legacy baseline is not the frozen reference executable')
            library_hash = None
            library = exe.parent / ('libabyss_igpu.so' if prefix == 'STRATA_' else 'libmantic_igpu.so')
            if library.is_file():
                with library.open("rb") as stream:
                    library_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if prefix == 'STRATA_' and library_hash != json.loads(frozen.read_text())['files']['libabyss_igpu.so']:
                raise ValueError('Legacy baseline is not using the frozen reference HIP library')
            if index == 0 and args.reference_run:
                prior = json.loads((args.reference_run / "result.json").read_text())
                previous = prior["runs"][0]
                if (prior["ids_sha256"] != digest or prior["context"] != args.context or
                        prior["configs"][0] != config or previous["binary_sha256"] != binary_hash or
                        previous["tokens"] != expected):
                    raise ValueError("saved baseline identity or scoring fixture differs")
                if (config.get("env", {}).get(expert_prefix(prefix) + 'IGPU') != "0" and
                        previous.get("library_sha256") != library_hash):
                    raise ValueError("saved baseline HIP library identity differs or was not recorded")
                source = args.reference_run / "reference.f32"
                with source.open("rb") as stream:
                    ref_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                if (ref_hash != prior["reference_sha256"] or
                        source.stat().st_size != expected * 4 * prior["vocabulary"]):
                    raise ValueError("saved reference is incomplete or has changed")
                shutil.copyfile(source, reference)
                result.update(reference_sha256=ref_hash, vocabulary=prior["vocabulary"],
                              reused_reference=str(args.reference_run))
                result["runs"].append(previous)
                continue
            command = [str(exe), *config["args"], "--tokens-file", str(tokens), "--max-new", "1"]
            with (args.out / (name + ".log")).open("w") as log:
                completed = subprocess.run(command, env=env, cwd=config.get("cwd", exe.parent),
                                           stdout=subprocess.PIPE, stderr=log, text=True,
                                           timeout=args.timeout, check=True)
            (args.out / (name + ".stdout")).write_text(completed.stdout)
            row = parse_score(completed.stdout, expected, reference=index == 1)
            row.update(binary_sha256=binary_hash, library_sha256=library_hash, name=name)
            if not dump_path.stat().st_size or dump_path.stat().st_size % (expected * 4):
                raise ValueError("incomplete full-vocabulary dump")
            with dump_path.open("rb") as stream:
                row["dump_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            row["dump_file"] = dump_path.name
            result["runs"].append(row)
            if index == 0:
                size = reference.stat().st_size
                if not size or size % (expected * 4):
                    raise ValueError("incomplete full-vocabulary reference")
                result["vocabulary"] = size // (expected * 4)
                with reference.open("rb") as stream:
                    result["reference_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        baseline, candidate = result["runs"]
        result["nll_delta"] = candidate["nll"] - baseline["nll"]
        result["passed"] = candidate["kl"] <= args.max_kl and result["nll_delta"] <= args.max_nll_delta
        if not result["passed"]:
            raise RuntimeError("numerical qualification failed")
    except BaseException as error:
        result["error"] = str(error)
        raise
    finally:
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path,
                        help="reuse a complete baseline dump after verifying config, binary and fixture hashes")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--max-kl", type=float, default=0.001)
    parser.add_argument("--max-nll-delta", type=float, default=0.01)
    run(parser.parse_args())
