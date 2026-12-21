"""Replay the Flash 1214 closed-loop benchmark with NemoChonk's template and tokenizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import uuid

from mantic_config import ROOT, load, validate_assets
from serve.frontend import ShieldedPrompt
from serve.nemochonk import NemoTemplate, Tekken
from tools import launch
from tools.assess_ds41_sessions import session_table
from tools.bench_ds41_sessions import Engine, SUFFIX_TOKENS, power_limits_w, run_closed_loop
from tools.make_ds41_long_fixtures import FILE_CHARS, TOOLS, Transcript, source_files
from tools.nemochonk import pins
from tools.setup_model import gpu

TASKS = ("write", "edit", "heredoc", "recall")
OPTIONS = "temperature=1.0 top_k=64 top_p=0.95 min_p=0 seed=1017"
MAX_NEW = 192
DECODE_ROUNDS = 3
EOS = 2


def tool_results(root, tok, seed):
    paths = source_files(root, seed)
    start = tok.encode("[TOOL_RESULTS]", True)
    end = tok.encode("[/TOOL_RESULTS]", True)
    results = []
    for i, size in enumerate([32, 256, 1024, 64, 4096, 128, 512, 2048, 24, 768]):
        text = paths[i % len(paths)].read_text(encoding="utf-8", errors="replace")
        results.append(start + tok.encode_plain(text[:FILE_CHARS])[:size] + end)
    return results


def context_needed(case):
    # Every timed continuation can add an answer, EOS and a tool result.
    # Each synchronized round appends a 48-token excerpt of the initial prompt.
    results = case["tool_results"]
    return (len(case["ids"]) + sum(len(t) + 1 for t in results) +
            (1 + len(results) + DECODE_ROUNDS) * MAX_NEW + DECODE_ROUNDS * SUFFIX_TOKENS)


def transcript(root, tok, tpl, length, index, extra):
    task = TASKS[index]
    session = Transcript(root, 1017 + 31 * index + length)

    def render(closing):
        messages = session.messages + [dict(role="user", content=closing)]
        prompt = ShieldedPrompt(messages, TOOLS, tok, tpl.source)
        return prompt.encode(tpl.render(prompt.messages, tools=prompt.tools))

    budget = length + extra - len(render("x" * 400))
    for at, path in enumerate(session.files):
        if budget < 600:
            break
        text = path.read_text(encoding="utf-8", errors="replace")[:FILE_CHARS]
        cost = len(tok.encode_plain(text)) + 90
        if cost > budget:
            session.add_read(path, int(len(text) * (budget - 120) / cost))
            break
        session.add_read(path)
        budget -= cost
        if at % 4 == 3:
            session.add_grep()
            budget -= len(tok.encode_plain(session.messages[-1]["content"])) + 110
    return render(session.closing(task))


def make_case(root, tok, tpl, length, index):
    # Correct for the actual tokenization of the last excerpt and tool wrappers.
    task = TASKS[index]
    extra = 0
    for _ in range(6):
        ids = transcript(root, tok, tpl, length, index, extra)
        if abs(length - len(ids)) <= max(64, length // 500):
            break
        extra += length - len(ids)
    if not .98 * length <= len(ids) <= 1.02 * length:
        raise ValueError(f"{task} yielded {len(ids)} tokens for a target of {length}")
    return dict(name=f"agent-{length}-{task}", ids=ids, tool_results=tool_results(root, tok, 1017 + index))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reset_histories(engine):
    """Replace all four histories, including idle slots from the previous level."""
    prompts = [[100 + i] * 64 for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda ids: engine.generate(ids, 1, OPTIONS + " fresh=1"), prompts))
    # Verify all four distinct prompts were resident before starting the timer.
    # Sequential misses would keep evicting only the shortest idle history.
    for ids in prompts:
        if engine.generate(ids, 1, OPTIONS)["cached"] != len(ids):
            raise RuntimeError("Failed to replace all four histories between levels")


def check_history(level):
    """A continuation can restore at most its own preceding prompt."""
    previous = [0] * level["sessions"]
    for row in level["requests"]:
        i = row["session"]
        if row["cached"] > previous[i]:
            raise ValueError("Unexpected cached history in timed turn")
        previous[i] = row["prompt_tokens"]
    for turn in level["decode_rounds"]:
        for i, row in enumerate(turn["requests"]):
            if row["cached"] > previous[i]:
                raise ValueError("Unexpected cached history in synchronized round")
            previous[i] = row["prompt_tokens"]


def measure(cfg, cases, out):
    if cfg["nemochonk_sessions"] != 4 or max(map(context_needed, cases)) > cfg["max_context"]:
        raise ValueError("Need four sessions and enough context for every tool result and generated answer")
    exe = Path(cfg["exe"])
    files = {"engine": exe, "hip": exe.with_name("libmantic_nemo_hip.so")}
    identity = dict(model=cfg["model_name"], assets=pins(cfg), args=cfg["args"], env=cfg["env"],
                    reset_histories=True)
    record = dict(mode="closed-loop", precision=cfg["precision"], run_id=uuid.uuid4().hex, model=cfg["model_name"],
                  binary_sha256={k: digest(v.read_bytes()) for k, v in files.items()},
                  config_sha256=digest(json.dumps(identity, sort_keys=True).encode()),
                  manifest_sha256=digest(json.dumps(cases, sort_keys=True).encode()),
                  options=OPTIONS, max_new=MAX_NEW, ask=0, rounds=10, engine_sessions=4,
                  power_limits_w=[], levels=[])
    with gpu():
        cmd = launch.tool_command(cfg, "mantic-validation", [
            "env", *(f"{k}={v}" for k, v in cfg["env"].items()), exe, *cfg["args"], "--benchmark"])
        cmd.insert(2, "-i")
        engine = Engine(dict(exe=cmd[0], args=cmd[1:]), os.environ.copy(), out / "engine.log")
        try:
            if engine.parallel != 4:
                raise RuntimeError("The engine did not enable four sessions")
            for n in range(1, 5):
                print(f"{n} session(s)", flush=True)
                reset_histories(engine)
                record["power_limits_w"].append(power_limits_w())
                level = run_closed_loop(engine, cases, n, MAX_NEW, OPTIONS, decode_rounds=DECODE_ROUNDS,
                                        eos=EOS, fresh_first=True)
                record["levels"].append(level)
                record["power_limits_w"].append(power_limits_w())
                (out / "sessions.json").write_text(json.dumps(record, indent=1) + "\n")
                check_history(level)
                print(session_table([record]), flush=True)
        finally:
            engine.close()
    if engine.proc.returncode:
        raise RuntimeError("Engine failed during shutdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dmtp", action="store_true", help="benchmark the pinned Preview DMTP-5 drafter")
    parser.add_argument("--quantize", action="store_true", help="run with S8_K target projections")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT, help="frozen checkout for the coding prompts")
    parser.add_argument("--length", type=int, required=True, choices=[4096, 60000, 131072, 245760, 250000])
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    cfg = load(args.config, quantize=args.quantize, model="nemochonk")
    if args.dmtp:
        from tools.nemo_calibration import select
        cfg = select(cfg, "dmtp5")
    if args.staged:
        cfg["exe"] = str(ROOT / "build-dev/src/nemochonk/mantic-nemochonk")
        cfg["nemochonk_staged"] = True
    validate_assets(cfg)
    if cfg.get("nemochonk_derisked") or cfg["checkpoint"] != "nemochonk":
        parser.error("Select the Preview GGUF for this benchmark")
    root = args.source.resolve()
    tok = Tekken(Path(cfg["model_dir"]) / "tekken.json")
    tpl = NemoTemplate(Path(cfg["nemo_template"]))
    cases = [make_case(root, tok, tpl, args.length, i) for i in range(4)]
    print([(c["name"], len(c["ids"]), context_needed(c)) for c in cases], flush=True)
    args.out.mkdir(parents=True)
    (args.out / "cases.json").write_text(json.dumps(cases) + "\n")
    if not args.prepare_only:
        measure(cfg, cases, args.out)


if __name__ == "__main__":
    main()
