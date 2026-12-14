#!/usr/bin/env python3
"""Record expert usage profiles, a slice of text at a time, and blend them into the tiers' routing profile.

Which experts the tiers hold when the engine starts follows how often each is routed on real text. The engine counts
routes itself (MANTIC_USAGE=<file>, rewritten after every request: "layer expert:count ..."), on the prompt
path and the token path alike; this tool feeds it text and keeps one profile a slice:

  corpus   long prompts made of local files (a slice is a set of globs): routes of the prompt path
  chat     chat-template prompts from a JSON list of conversations, each with a number of tokens to generate
  run      one engine over the cases, slice by slice: <out>/<slice>.txt holds the routes that slice added.
           With --fixture, the cases that generated become scoring cases for tools/assess_ds41_prepared.py:
           the prompt is the prefix, the engine's own continuation the scored tokens
  profile  blend slice profiles into a routing profile (MANTIC_PRIOR=<file>, the expert_counts.txt format:
           "layer share_0 ... share_383" in parts per million): the tiers then warm in this order - the hot
           experts in VRAM, the least routed on disk - without changing a route.

Usage text and scoring text must differ: `corpus --exclude` drops every file a scoring fixture was cut from.
Prefix reuse is off while recording, so a shared system prompt is routed every time. Timings from these runs are
not performance evidence. Acquire the deployment GPU lock externally.
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

try:
    from .assess_ds41_prepared import MAX_TARGETS, SCORE_ENV, safe_name
    from .bench_ds41_prefill import context_from_args, ids_hash
    from .check_ds41_lifecycle import Engine, digest, require
except ImportError:
    from assess_ds41_prepared import MAX_TARGETS, SCORE_ENV, safe_name
    from bench_ds41_prefill import context_from_args, ids_hash
    from check_ds41_lifecycle import Engine, digest, require


def build_corpus(encode, slices, prompt_tokens, slice_tokens, excluded=frozenset()):
    """Prompts of whole files, each under a path heading, up to prompt_tokens a prompt and slice_tokens a slice.

    Files are taken in the order of their content hashes, so a budget takes a spread of a tree instead of its
    first directories; a file longer than a prompt contributes its head. Only token ids and hashes are kept.
    """
    require(prompt_tokens >= 64 and slice_tokens >= prompt_tokens, "invalid corpus geometry")
    cases = []
    for name, paths in sorted(slices.items()):
        files = {}
        for path in map(Path, paths):
            raw = path.read_bytes()
            content = hashlib.sha256(raw).hexdigest()
            if content in excluded or content in files:
                continue
            try:
                files[content] = (path, raw.decode("utf-8"))
            except UnicodeDecodeError:
                continue
        prompts, current, sources, total = [], [], [], 0
        for content in sorted(files):
            if total >= slice_tokens:
                break
            path, text = files[content]
            if not text.strip():
                continue
            ids = encode(f"### {path.name}\n```\n{text.rstrip()}\n```\n\n")[:prompt_tokens]
            if current and len(current) + len(ids) > prompt_tokens:
                prompts.append((current, sources))
                current, sources = [], []
            current = current + ids
            sources.append(content)
            total += len(ids)
        if current:
            prompts.append((current, sources))
        require(bool(prompts), "no usable file in slice " + name)
        for index, (ids, sources) in enumerate(prompts):
            cases.append({"name": f"{name}-u{index:03d}", "slice": name, "tokens": 1, "ids_sha256": ids_hash(ids),
                          "source_sha256": sources, "ids": ids})
    return {"schema": 1, "kind": "usage-corpus", "prompt_tokens": prompt_tokens, "slice_tokens": slice_tokens, "cases": cases}


def build_chat(render, encode, conversations, tokens):
    """Chat prompts: each conversation's messages (and tools) through the model's template."""
    cases = []
    for item in conversations:
        require(isinstance(item.get("name"), str) and isinstance(item.get("slice"), str) and item.get("messages"),
                "a conversation needs a name, a slice and messages")
        options = dict(item.get("template", {}))
        ids = encode(render(item["messages"], tools=item.get("tools"), **options))
        cases.append({"name": item["name"], "slice": item["slice"], "tokens": int(item.get("tokens", tokens)),
                      "ids_sha256": ids_hash(ids), "ids": ids})
    require(len({c["name"] for c in cases}) == len(cases), "conversation names repeat")
    return {"schema": 1, "kind": "usage-chat", "cases": cases}


def read_usage(path, layers, experts):
    """The engine's usage profile as a (layers, experts) array of route counts."""
    counts = np.zeros((layers, experts), dtype=np.float64)
    seen = set()
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        layer = int(fields[0])
        if not 0 <= layer < layers or layer in seen:
            raise ValueError(f"{path}: layer {layer} is outside the model or repeated")
        seen.add(layer)
        for field in fields[1:]:
            expert, _, count = field.partition(":")
            expert, count = int(expert), float(count)
            if not 0 <= expert < experts or not np.isfinite(count) or count < 0:
                raise ValueError(f"{path}: invalid entry {field!r} in layer {layer}")
            counts[layer, expert] = count
    if not counts.any():
        raise ValueError(f"{path}: no routes recorded")
    return counts


def write_usage(path, counts):
    """A (layers, experts) array of route counts in the engine's own profile format."""
    lines = ["# mantic expert usage: routes per expert (recorded by tools/record_ds41_usage.py)"]
    for layer, row in enumerate(np.asarray(counts)):
        entries = [f"{expert}:{int(count)}" for expert, count in enumerate(row) if count > 0]
        if entries:
            lines.append(" ".join([str(layer)] + entries))
    Path(path).write_text("\n".join(lines) + "\n")


def blend(usages):
    """{name: (counts, weight)} -> each layer's routing shares (rows sum to 1): the weighted mean of the slices' own
    shares."""
    shares = None
    for counts, weight in usages.values():
        require(weight > 0, "usage weights must be positive")
        totals = counts.sum(axis=1, keepdims=True)
        part = weight * np.divide(counts, totals, out=np.zeros_like(counts, dtype=np.float64), where=totals > 0)
        shares = part if shares is None else shares + part
    require(shares is not None, "at least one usage profile is required")
    totals = shares.sum(axis=1, keepdims=True)
    require((totals > 0).all(), "a layer has no routes in any profile")
    return shares / totals


def write_profile(path, shares):
    """The engine's routing-profile format (expert_counts.txt): one line a layer, a value an expert id."""
    lines = [" ".join([str(layer)] + [str(int(round(1e6 * v))) for v in row]) for layer, row in enumerate(shares)]
    Path(path).write_text("\n".join(lines) + "\n")


def scoring_cases(rows, cases, minimum):
    """Scoring cases out of the requests that generated: the prompt, then up to MAX_TARGETS of the engine's tokens."""
    by_name = {c["name"]: c for c in cases}
    out = []
    for row in rows:
        produced = row.get("output_ids") or []
        if len(produced) < minimum:
            continue
        prompt = by_name[row["name"]]["ids"]
        ids = prompt + produced[:MAX_TARGETS]
        out.append({"name": row["name"], "slice": row["slice"], "source": "generated", "prefix_tokens": len(prompt),
                    "scored_tokens": len(ids) - len(prompt), "ids_sha256": ids_hash(ids), "ids": ids})
    return {"schema": 1, "kind": "generated-continuations", "cases": out}


def load_cases(paths, slices, context):
    cases = []
    for path in paths:
        for case in json.loads(Path(path).read_text())["cases"]:
            if slices and case["slice"] not in slices:
                continue
            ids, tokens = case["ids"], int(case.get("tokens", 1))
            require(isinstance(ids, list) and ids and all(type(t) is int and t >= 0 for t in ids), "invalid token ids: " + str(case.get("name")))
            require(tokens >= 1 and len(ids) + tokens + 8 <= context, "case exceeds the context: " + case["name"])
            cases.append({"name": case["name"], "slice": case["slice"], "ids": ids, "tokens": tokens})
    require(bool(cases), "no cases selected")
    require(len({c["name"] for c in cases}) == len(cases), "case names repeat")
    require(len({safe_name(c["slice"]) for c in cases}) == len({c["slice"] for c in cases}), "slice names collide as files")
    order = []
    for case in cases:   # slices in the order they first appear, each in one run of requests
        if case["slice"] not in order:
            order.append(case["slice"])
    return [c for name in order for c in cases if c["slice"] == name], order


def saved_usage(path, after_ns, layers, experts, timeout):
    """The profile once the engine has rewritten it after after_ns (it saves right after a request's DONE)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if Path(path).stat().st_mtime_ns >= after_ns:
                return read_usage(path, layers, experts)
        except FileNotFoundError:
            pass
        require(time.monotonic() < deadline, "the engine did not save its usage profile")
        time.sleep(.05)


def run(args):
    out = args.out.resolve()
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    cases, order = load_cases(args.cases, args.slices, context)
    out.mkdir(parents=True, exist_ok=False)
    live = out / "live-usage.txt"
    env = dict(os.environ, **config.get("env", {}))
    env.update(SCORE_ENV, MANTIC_USAGE=str(live))
    data = {"passed": False, "completed": False, "started_at": time.time(), "config": config,
            "config_sha256": digest(args.config), "cases_sha256": {str(p): digest(p) for p in args.cases},
            "capacity": context, "requests": [], "slices": {}, "process": {},
            "scope": "expert routes per slice from the engine's own usage profile; prefix reuse off; timings are "
                     "diagnostic only"}

    def save():
        temp = out / "result.tmp"
        temp.write_text(json.dumps(data, allow_nan=False) + "\n")
        temp.replace(out / "result.json")

    engine = None
    try:
        engine = Engine(config, env, out / "engine", context, args, data["process"])
        engine.ready()
        save()
        before = np.zeros((args.layers, args.experts))
        for name in order:
            rows, mark = [], 0
            for case in [c for c in cases if c["slice"] == name]:
                mark = time.time_ns()
                record = engine.generate(case["name"], case["ids"], case["tokens"], expected_cached=0)
                rows.append({"name": case["name"], "slice": name, "prompt_tokens": len(case["ids"]),
                             "output_tokens": record["output_tokens"], "finish": record["finish"],
                             "output_ids": record["output_ids"] if case["tokens"] > 1 else None,
                             "prefill_ms": record["prefill_ms"], "decode_ms": record["decode_ms"]})
            time.sleep(.5)   # (the save follows DONE by milliseconds; the previous request's must not be read instead)
            now = saved_usage(live, mark, args.layers, args.experts, args.request_timeout)
            delta = now - before
            require((delta >= 0).all(), "the usage profile went backwards in slice " + name)
            write_usage(out / (safe_name(name) + ".txt"), delta)
            routes = delta.sum(axis=1)
            data["slices"][name] = {"file": str(out / (safe_name(name) + ".txt")), "requests": len(rows),
                                    "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                                    "output_tokens": sum(r["output_tokens"] for r in rows),
                                    "routes_a_layer": [float(routes.min()), float(routes.max())],
                                    "experts_routed": int((delta > 0).sum())}
            data["requests"].extend(rows)
            before = now
            save()
            print(json.dumps({"slice": name, **{k: v for k, v in data["slices"][name].items() if k != "file"}}), flush=True)
        engine.quit()
        if args.fixture:
            manifest = scoring_cases(data["requests"], cases, args.min_targets)
            args.fixture.write_text(json.dumps(manifest) + "\n")
            data["fixture"] = {"file": str(args.fixture.resolve()), "cases": len(manifest["cases"])}
        data["completed"] = data["passed"] = True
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


def corpus(args):
    try:
        from .mantic_tokenizer import Tokenizer
    except ImportError:
        from mantic_tokenizer import Tokenizer
    excluded = set()
    for path in args.exclude or []:
        for case in json.loads(path.read_text())["cases"]:
            hashes = case.get("source_sha256", [])
            excluded.update([hashes] if isinstance(hashes, str) else hashes)
    slices = {}
    for name, pattern in args.slice:
        slices.setdefault(name, []).extend(p for p in glob.glob(pattern, recursive=True) if Path(p).is_file())
    manifest = build_corpus(Tokenizer.from_dir(args.tokenizer).encode, slices, args.prompt_tokens, args.slice_tokens, excluded)
    args.out.write_text(json.dumps(manifest) + "\n")
    return {name: {"prompts": sum(c["slice"] == name for c in manifest["cases"]),
                   "tokens": sum(len(c["ids"]) for c in manifest["cases"] if c["slice"] == name)} for name in slices}


def chat(args):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.frontend import ChatTemplate
    from tools.mantic_tokenizer import Tokenizer
    tokenizer = Tokenizer.from_dir(args.tokenizer)
    bos = tokenizer.special_ids.get("tokenizer.ggml.bos_token_id")
    template = ChatTemplate(args.tokenizer / "chat_template.jinja",
                            bos_token=tokenizer.tokens[bos] if isinstance(bos, int) else "", dsml41=True)
    manifest = build_chat(template.render, lambda text: tokenizer.encode(text, parse_special=True),
                          json.loads(args.conversations.read_text()), args.tokens)
    args.out.write_text(json.dumps(manifest) + "\n")
    summary = {}
    for case in manifest["cases"]:
        row = summary.setdefault(case["slice"], {"prompts": 0, "prompt_tokens": 0})
        row["prompts"] += 1
        row["prompt_tokens"] += len(case["ids"])
    return summary


def profile(args):
    names = [name for name, _ in args.usage]
    require(len(set(names)) == len(names), "usage names repeat")
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("the profile already exists; existing files are never overwritten")
    usages = {name: (read_usage(path, args.layers, args.experts), weight) for name, (path, weight) in args.usage}
    shares = blend(usages)
    write_profile(args.out, shares)
    order = np.sort(shares, axis=1)[:, ::-1]
    return {"layers": int(shares.shape[0]), "experts_routed": int((shares > 0).sum()),
            "share_of_the_best": {str(n): round(float(order[:, :n].sum(axis=1).mean()), 4) for n in args.report}}


def usage_argument(value):
    """name=path[:weight]"""
    name, _, rest = value.partition("=")
    path, _, weight = rest.rpartition(":") if re.search(r":[0-9.]+$", rest) else (rest, "", "1")
    if not name or not path:
        raise argparse.ArgumentTypeError("expected name=path[:weight]")
    return name, (Path(path), float(weight))


def slice_argument(value):
    name, _, pattern = value.partition("=")
    if not name or not pattern:
        raise argparse.ArgumentTypeError("expected name=glob")
    return name, pattern


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("corpus", help="long prompts made of local files")
    c.add_argument("--tokenizer", type=Path, required=True)
    c.add_argument("--slice", type=slice_argument, action="append", required=True, metavar="NAME=GLOB")
    c.add_argument("--prompt-tokens", type=int, default=16384)
    c.add_argument("--slice-tokens", type=int, default=400000)
    c.add_argument("--exclude", type=Path, action="append", help="a scoring fixture whose source files stay out")
    c.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("chat", help="chat-template prompts from a JSON list of conversations")
    h.add_argument("--tokenizer", type=Path, required=True)
    h.add_argument("--conversations", type=Path, required=True)
    h.add_argument("--tokens", type=int, default=256, help="tokens to generate for a conversation without its own")
    h.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="record each slice's routes in one engine")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--cases", type=Path, nargs="+", required=True)
    r.add_argument("--slices", nargs="+", help="only these slices")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--layers", type=int, default=40)
    r.add_argument("--experts", type=int, default=384)
    r.add_argument("--spec", type=int, default=1, help="the drafter while generating, as in service")
    r.add_argument("--fixture", type=Path, help="write the generated continuations as scoring cases")
    r.add_argument("--min-targets", type=int, default=16)
    f = sub.add_parser("profile", help="blend slice profiles into a routing profile (MANTIC_PRIOR)")
    f.add_argument("--usage", type=usage_argument, action="append", required=True, metavar="NAME=PATH[:WEIGHT]")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--layers", type=int, default=40)
    f.add_argument("--experts", type=int, default=384)
    f.add_argument("--report", type=int, nargs="+", default=[35, 64, 128, 256], help="route share of the best N experts")
    return p


def main():
    p = parser()
    args = p.parse_args()
    args.stop_after_tokens = 1
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 1800
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 15, 90, 15
    try:
        if args.command == "run":
            if args.fixture and (args.fixture.exists() or args.fixture.is_symlink()):
                raise ValueError("the fixture already exists; existing files are never overwritten")
            result = run(args)
            print(json.dumps({"slices": list(result["slices"]), "fixture": result.get("fixture")}))
        else:
            print(json.dumps({"corpus": corpus, "chat": chat, "profile": profile}[args.command](args)))
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        p.exit(1, str(error) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
