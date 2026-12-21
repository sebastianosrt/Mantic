#!/usr/bin/env python3
"""Several conversations on the engine at once: what they get together, and what each of them gets.

The engine keeps up to four conversations and runs their requests side by side (README, "Concurrent sessions"): a
request's prompt is read alone, and while several requests decode their tokens go through one window.  This tool
measures that at the engine's own protocol (GEN ... rid=<id>, replies "@<id> ..."), without the HTTP server:

  for every level N of --sessions (say 1,2,4), N conversations - a case of --prompts each - run --rounds turns:
    turn 0   the case's prompt, one conversation after another (a fresh read each, nothing shared)
    turn r   all N at the same moment: the conversation so far, a fixed stretch of the case's own tokens as the
             next "message", and --max-new tokens of answer

Reported a level (turns 1.. only; means over the rounds):
  together      tokens a second of all the conversations while every one of them was generating - from the moment
                the last one produced its first token to the moment the first one finished
  each          the same span, a conversation
  first token   from the request to its first token: the others' prompt reads are in it (they run alone)
  longest gap   the longest wait between two tokens of one answer
  cached        the prompt tokens the engine did not read again

The --sessions level 1 is the engine as one client sees it, so the levels compare on the same texts and settings.
The follow-up "message" is a stretch of the prompt, not a real chat turn: the text an answer continues is
artificial, which is fine for timing and says nothing about answers.

  waited        the requests the engine made wait for room in the context pool (its NOTE)

--ask N: every request ASKS for N tokens, as an agent client does (opencode: 256,000), and is stopped after
--max-new of them - what a request reserves in the context pool depends on what it asks for, not on what it writes.

  bench_ds41_sessions.py --config <engine config.json> --prompts <cases.json> --out <directory>
                         [--sessions 1,2,4] [--rounds 3] [--max-new 384] [--ask 256000]
                         [--options "temperature=1.0 top_k=64 top_p=0.95"]

With --closed-loop, start all the fresh prompts together. Every conversation
then submits ten independent follow-ups containing its answer and the next
tool result. Measure completions per minute from first GEN to last DONE.
With --decode-rounds, run synchronized cached requests after the timer
stops, using the conversations retained by the closed loop.

Acquire the deployment GPU lock externally. Generated token IDs are not saved.
"""
import argparse
import contextlib
import hashlib
import math
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EOS = 1                      # <｜end▁of▁sentence｜>: an answer's last token, not part of the next prompt
SUFFIX_TOKENS = 48           # the artificial next message: this many of the case's own tokens


class Engine:
    """The engine process and its lines, routed by request id (a line without one goes to `loose`)."""

    def __init__(self, config, env, log):
        self.log = open(log, "w")
        self.proc = subprocess.Popen([config["exe"], *config["args"], "--serve"], cwd=config.get("cwd", str(ROOT)),
                                     env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     text=True, bufsize=1)
        self.parallel = 1
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("the engine ended before READY")
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
            if line.startswith("READY"):
                for word in line.split()[2:]:
                    if word.startswith("mux="):
                        self.parallel = int(word[4:])
                break
        self.streams, self.lock, self.write = {}, threading.Lock(), threading.Lock()
        self.loose = queue.Queue()
        self.rid = 0
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            now = time.monotonic()
            if line.startswith("@"):
                rid, _, rest = line[1:].partition(" ")
                with self.lock:
                    q = self.streams.get(rid)
                if q is not None:
                    q.put((now, rest))
                continue
            self.loose.put((now, line))
        with self.lock:
            for q in self.streams.values():
                q.put((time.monotonic(), None))

    def generate(self, ids, max_new, options, idle_timeout=3600.0, stop_after=None):
        """One request, to its DONE: the times of its tokens and the engine's own figures.  stop_after: a STOP for
        this request once it has produced that many tokens (it asked for max_new)."""
        with self.lock:
            self.rid += 1
            rid = str(self.rid)
            q = self.streams[rid] = queue.Queue()
        sent = time.monotonic()
        with self.write:
            self.proc.stdin.write("GEN %d rid=%s %s %s\n" % (max_new, rid, options, ",".join(map(str, ids))))
            self.proc.stdin.flush()
        out, times, cache, notes, stopped = [], [], {}, [], False
        try:
            while True:
                stamp, line = q.get(timeout=idle_timeout)
                if line is None:
                    raise RuntimeError("the engine ended during a request")
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "T":
                    out.append(int(fields[1]))
                    times.append(stamp)
                    if stop_after and not stopped and len(out) >= stop_after:
                        stopped = True
                        with self.write:
                            self.proc.stdin.write("STOP %s\n" % rid)
                            self.proc.stdin.flush()
                elif fields[0] == "NOTE":
                    notes.append(line.strip()[5:])
                elif fields[0] == "CACHE":
                    cache = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
                elif fields[0] == "ERR":
                    raise RuntimeError(line.strip())
                elif fields[0] == "DONE":
                    if int(fields[1]) != len(out):
                        raise RuntimeError("DONE count differs from streamed output")
                    return {"drafted": int(fields[7]), "accepted": int(fields[6]),
                            "expert_hits": int(fields[9]) if len(fields) >= 11 else None,
                            "expert_routes": int(fields[10]) if len(fields) >= 11 else None,
                            "ids": out, "times": times, "sent": sent, "done": stamp, "finish": fields[5],
                            "prompt_tokens": int(fields[2]), "prefill_ms": float(fields[3]),
                            "decode_ms": float(fields[4]), "cached": int(fields[8]) if len(fields) > 8 else 0,
                            "cache": cache, "waited": any("waits for room" in note for note in notes)}
        finally:
            with self.lock:
                self.streams.pop(rid, None)

    def close(self):
        try:
            with self.write:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.close()
            self.proc.wait(timeout=120)
        except Exception:  # noqa: BLE001 - ending anyway
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.log.close()


def together(answers):
    """What several answers produced while every one of them was generating: tokens a second of all of them and of
    each, over the span from the last first token to the first last token.  None when they never overlapped."""
    if not answers or any(len(a["times"]) < 2 for a in answers):
        return None
    start = max(a["times"][0] for a in answers)
    end = min(a["times"][-1] for a in answers)
    if end - start <= 0:
        return None
    counts = [sum(1 for t in a["times"] if start < t <= end) for a in answers]
    return {"span_s": end - start, "tokens": sum(counts), "tok_s": sum(counts) / (end - start),
            "each_tok_s": [c / (end - start) for c in counts]}


def longest_gap(times):
    return max((b - a for a, b in zip(times, times[1:])), default=0.0)


def next_prompt(case_ids, prompt, answer, round_index, eos=EOS):
    """The conversation so far and the artificial next message: a stretch of the case's own tokens, another one
    every round."""
    body = answer[:-1] if answer and answer[-1] == eos else answer
    at = (1024 + 97 * round_index) % max(1, len(case_ids) - SUFFIX_TOKENS)
    return prompt + body + case_ids[at:at + SUFFIX_TOKENS]


def run_level(engine, cases, sessions, rounds, max_new, options, say=print, ask=0):
    chosen = cases[:sessions]
    # nothing kept from the level before: a cold start, while nothing else runs
    engine.generate(chosen[0]["ids"][:64], 1, options + " fresh=1")
    prompts, answers = [], []
    for case in chosen:                                # turn 0: one conversation after another
        first = engine.generate(case["ids"], 8, options)
        prompts.append(case["ids"])
        answers.append(first["ids"])
        say("  %-28s read %d tokens in %.1f s" % (case["name"][:28], len(case["ids"]), first["prefill_ms"] / 1000))
    return synchronized_rounds(engine, chosen, prompts, answers, rounds, max_new, options, say, ask)


def synchronized_rounds(engine, chosen, prompts, answers, rounds, max_new, options, say, ask=0, *, eos=EOS):
    sessions = len(chosen)
    turns = []
    for r in range(rounds):
        prompts = [next_prompt(c["ids"], p, a, r, eos) for c, p, a in zip(chosen, prompts, answers)]
        results = [None] * sessions
        errors = []

        def one(k):
            try:
                results[k] = engine.generate(prompts[k], ask or max_new, options, stop_after=max_new if ask else None)
            except Exception as e:  # noqa: BLE001 - reported after the round
                errors.append(e)
        threads = [threading.Thread(target=one, args=(k,)) for k in range(sessions)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        answers = [x["ids"] for x in results]
        both = together(results)
        turn = {"round": r, "together": both, "expected_sessions": sessions,
                "sessions_with_intervals": sum(len(x["times"]) >= 2 for x in results),
                "requests": [{"prompt_tokens": x["prompt_tokens"], "cached": x["cached"], "generated": len(x["ids"]),
                              "finish": x["finish"], "prefill_ms": x["prefill_ms"], "decode_ms": x["decode_ms"],
                              "waited": x["waited"],
                              "first_token_s": (x["times"][0] - x["sent"]) if x["times"] else None,
                              "longest_gap_ms": 1000 * longest_gap(x["times"]),
                              "alone_tok_s": (len(x["times"]) - 1) / (x["times"][-1] - x["times"][0])
                              if len(x["times"]) >= 2 and x["times"][-1] > x["times"][0] else None}
                             for x in results]}
        turns.append(turn)
        say("  round %d: %s%s" % (r, "together %.1f tok/s, each %s" % (
            both["tok_s"], " ".join("%.1f" % v for v in both["each_tok_s"])) if both else "the answers did not overlap",
            "; %d waited for room" % sum(x["waited"] for x in results) if any(x["waited"] for x in results) else ""))
    return {"sessions": sessions, "cases": [c["name"] for c in chosen], "turns": turns, "summary": summary(turns)}


def run_closed_loop(engine, cases, sessions, max_new, options, say=print, decode_rounds=0, *,
                    eos=EOS, fresh_first=False):
    """Each worker immediately submits its own next turn. No barrier between replies.

    Frozen tool outputs isolate inference work from external tools. A request
    reaching its output limit counts as a completed generation. Agent behavior
    and successful tool execution are evaluated separately by bench_ds41_agent.
    """
    chosen = cases[:sessions]
    if (len(chosen) != sessions or sessions < 1 or max_new < 1 or
            any(not c.get("ids") or len(c.get("tool_results", [])) != 10 or
                any(not isinstance(tool, list) or not tool or
                    any(type(t) is not int or t < 0 for t in tool) for tool in c["tool_results"])
                for c in chosen)):
        raise ValueError("closed loop requires ten nonempty tool results per conversation")
    if any(key.split("=")[0] in ("fresh", "force", "rid") for key in options.split()):
        raise ValueError("closed loop owns cache and request identity and requires sampled answers")
    # Warm up before timing. DeepSeek clears all histories here and would
    # suppress saving a fresh turn. NemoChonk bypasses only one slot's lookup
    # and still saves the result, so each first turn needs its own fresh flag.
    engine.generate([2 if chosen[0]["ids"][0] != 2 else 3] * 64, 1, options + " fresh=1")
    start = threading.Barrier(sessions)

    def worker(case):
        ids = case["ids"].copy()
        answers = []
        start.wait(timeout=30)
        for turn in range(11):
            a = engine.generate(ids, max_new, options + " fresh=1" if fresh_first and turn == 0 else options)
            if (not a["ids"] or a["finish"] not in ("stop", "length") or a["prompt_tokens"] != len(ids)
                    or len(a["ids"]) > max_new or (a["finish"] == "length" and len(a["ids"]) != max_new)
                    or len(a["ids"]) != len(a["times"]) or a["cached"] < 0 or a["cached"] > len(ids)):
                raise RuntimeError(f"invalid or incomplete generation for {case['name']} turn {turn}")
            stamps = [a["sent"], *a["times"], a["done"]]
            if not all(map(math.isfinite, stamps)) or stamps != sorted(stamps) or stamps[-1] <= stamps[0]:
                raise RuntimeError("invalid generation timestamps")
            answers.append(a)
            if turn < 10:
                ids.extend(a["ids"])
                if ids[-1] != eos:
                    ids.append(eos)
                ids.extend(case["tool_results"][turn])
        return ids, answers

    with ThreadPoolExecutor(max_workers=sessions) as pool:
        prompts, streams = zip(*pool.map(worker, chosen))
    flat = [a for stream in streams for a in stream]
    begin, end = min(a["sent"] for a in flat), max(a["done"] for a in flat)
    elapsed = end - begin
    if elapsed <= 0:
        raise ValueError("invalid elapsed time")
    rows, gaps = [], []
    for i, stream in enumerate(streams):
        for turn, a in enumerate(stream):
            ts = a["times"]
            gaps.extend(1000 * (v - u) for u, v in zip(ts, ts[1:]))
            rows.append(dict(session=i, turn=turn, generated=len(ts), first_token_s=ts[0] - a["sent"],
                             sent_s=a["sent"] - begin, done_s=a["done"] - begin,
                             longest_gap_ms=1000 * longest_gap(ts),
                             **{k: a[k] for k in ("finish", "cached", "prompt_tokens", "prefill_ms",
                                                  "decode_ms", "waited", "expert_hits", "expert_routes",
                                                  "drafted", "accepted")}))

    def p95(values):
        return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None

    cached = [r for r in rows if r["turn"]]
    startup = max(s[0]["times"][0] for s in streams) - begin
    fresh_tokens = sum(s[0]["prompt_tokens"] - s[0]["cached"] for s in streams)
    result = dict(elapsed_s=elapsed, turns_per_min=60 * len(rows) / elapsed,
                  all_first_tokens_s=startup,
                  effective_prefill_tok_s=fresh_tokens / startup if startup > 0 else None,
                  output_tok_s=sum(r["generated"] for r in rows) / elapsed,
                  per_session_turns_per_min=[660 / (s[-1]["done"] - s[0]["sent"]) for s in streams],
                  cached_share=sum(r["cached"] for r in cached) / sum(r["prompt_tokens"] for r in cached),
                  cache_misses=sum(r["cached"] == 0 for r in cached),
                  unexpected_initial_hits=sum(r["cached"] > 0 for r in rows if not r["turn"]),
                  max_fresh_first_token_s=max(s[0]["times"][0] - s[0]["sent"] for s in streams),
                  p95_cached_first_token_s=p95([r["first_token_s"] for r in cached]),
                  p95_gap_ms=p95(gaps), longest_gap_ms=max(gaps, default=0.0),
                  waited=sum(r["waited"] for r in rows))
    level = dict(sessions=sessions, cases=[c["name"] for c in chosen], requests=rows, summary=result)
    if decode_rounds:
        sync = synchronized_rounds(engine, chosen, prompts, [s[-1]["ids"] for s in streams],
                                   decode_rounds, max_new, options, say, eos=eos)
        level["decode_rounds"] = sync["turns"]
        common = [t["together"] for t in sync["turns"]]
        if all(common):
            result["aggregate_decode_tok_s"] = sum(r["tokens"] for r in common) / sum(r["span_s"] for r in common)
    say(json.dumps(result))
    return level


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summary(turns):
    requests = [q for t in turns for q in t["requests"]]
    return {"together_tok_s": mean([t["together"]["tok_s"] if t["together"] else None for t in turns]),
            "each_tok_s": mean([v for t in turns if t["together"] for v in t["together"]["each_tok_s"]]),
            "first_token_s": mean([q["first_token_s"] for q in requests]),
            "longest_gap_ms": max((q["longest_gap_ms"] for q in requests), default=None),
            "waited": sum(1 for q in requests if q.get("waited")), "requests": len(requests),
            "cached_share": mean([q["cached"] / q["prompt_tokens"] for q in requests if q["prompt_tokens"]])}


def table(levels):
    rows = ["sessions  together tok/s  each tok/s  first token s  longest gap ms  cached  waited"]
    for level in levels:
        s = level["summary"]
        cell = lambda v, f: (f % v) if v is not None else "-"   # noqa: E731
        rows.append("%8d  %14s  %10s  %13s  %14s  %6s  %6s" % (
            level["sessions"], cell(s["together_tok_s"], "%.1f"), cell(s["each_tok_s"], "%.1f"),
            cell(s["first_token_s"], "%.2f"), cell(s["longest_gap_ms"], "%.0f"),
            cell(100 * s["cached_share"] if s["cached_share"] is not None else None, "%.0f%%"),
            "%d/%d" % (s.get("waited", 0), s.get("requests", 0))))
    return "\n".join(rows)


@contextlib.contextmanager
def configured_engine(config, log):
    env = {**os.environ, **{k: str(v) for k, v in (config.get("env") or {}).items()}}
    calibration = temp = None
    env.pop("MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID", None)
    if env.get("MANTIC_PREFILL_EXECUTOR_CALIBRATION"):
        sys.path.insert(0, str(ROOT))
        from serve.engine import calibrated_engine_environment
        env, temp, calibration = calibrated_engine_environment(config["exe"], config["args"], config.get("cwd"), env)
    engine = Engine(config, env, log)
    try:
        yield engine, calibration
    finally:
        engine.close()
        if temp:
            temp.cleanup()


def power_limits_w():
    """Read the configured board limits outside the timed interval."""
    data = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
        text=True, timeout=10)
    limits = [float(line) for line in data.splitlines()]
    if not limits or not all(math.isfinite(w) and w > 0 for w in limits):
        raise ValueError("invalid NVIDIA power limit")
    return limits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the resolved engine configuration (exe, args, env)")
    parser.add_argument("--prompts", required=True, help='{"cases": [{"name": .., "ids": [..]}, ..]}: a conversation each')
    parser.add_argument("--out", required=True)
    parser.add_argument("--sessions", default="1,2,4", help="the levels: how many conversations at once")
    parser.add_argument("--record-power-limit", action="store_true",
                        help="read NVIDIA power limits before and after each session level")
    parser.add_argument("--closed-loop", action="store_true",
                        help="include concurrent fresh reads and ten cached turns using frozen tool results")
    parser.add_argument("--decode-rounds", type=int, default=0,
                        help="additional synchronized cached rounds after each closed loop")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=384)
    parser.add_argument("--ask", type=int, default=0,
                        help="the tokens every request asks for (0: --max-new); it is stopped after --max-new of them")
    parser.add_argument("--options", default="temperature=1.0 top_k=64 top_p=0.95 seed=1017",
                        help="the GEN keys of every request")
    args = parser.parse_args(argv)
    levels = [int(x) for x in args.sessions.split(",") if x]
    manifest = Path(args.prompts).read_bytes()
    cases = json.loads(manifest)["cases"]
    if args.closed_loop and args.ask:
        parser.error("--ask is for synchronized decode only")
    if args.decode_rounds < 0 or (args.decode_rounds and not args.closed_loop):
        parser.error("--decode-rounds requires --closed-loop and a nonnegative count")
    if not levels or min(levels) < 1 or max(levels) > len(cases):
        raise SystemExit("--sessions: levels from 1 up to the number of cases in --prompts (%d)" % len(cases))
    if any(not c.get("ids") or len(c["ids"]) < 2 * SUFFIX_TOKENS + 1024 for c in cases[:max(levels)]):
        raise SystemExit("--prompts: every case needs at least %d tokens" % (2 * SUFFIX_TOKENS + 1024))
    config = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.ask and args.ask <= args.max_new:
        raise SystemExit("--ask: more than --max-new (the request is stopped after --max-new tokens)")
    if len(set(levels)) != len(levels) or args.rounds < 1 or args.max_new < 1:
        parser.error("distinct levels, positive --rounds and --max-new required")
    cwd = Path(config.get("cwd") or ROOT)
    binary = cwd / config["exe"]
    native_env = {k: v for k, v in os.environ.items() if k.startswith("MANTIC_")}
    native_env.update(config.get("env") or {})
    lib = native_env.get("MANTIC_IGPU_LIB", binary.parent / "libmantic_igpu.so")
    binaries = {}
    for key, path in (("engine", binary), ("hip", cwd / lib)):
        if path.is_file():
            with path.open("rb") as stream:
                binaries[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    with configured_engine(config, out / "engine.log") as (engine, calibration):
        record = {"calibration": calibration, "mode": "closed-loop" if args.closed_loop else "synchronized",
                  "run_id": uuid.uuid4().hex, "binary_sha256": binaries,
                  "config_sha256": hashlib.sha256(json.dumps(dict(config, env=native_env),
                                                              sort_keys=True).encode()).hexdigest(),
                  "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                  "config": str(Path(args.config).resolve()), "options": args.options, "max_new": args.max_new,
                  "ask": args.ask,
                  "rounds": 10 if args.closed_loop else args.rounds, "engine_sessions": engine.parallel, "levels": []}
        if max(levels) > engine.parallel:
            raise SystemExit("the engine runs %d request(s) at once; --sessions asks for %d" % (engine.parallel, max(levels)))
        for n in levels:
            print("%d conversation(s):" % n, flush=True)
            if args.record_power_limit:
                record.setdefault("power_limits_w", []).append(power_limits_w())
            if args.closed_loop:
                record["levels"].append(run_closed_loop(engine, cases, n, args.max_new, args.options,
                                                        decode_rounds=args.decode_rounds))
            else:
                record["levels"].append(run_level(engine, cases, n, args.rounds, args.max_new, args.options, ask=args.ask))
            if args.record_power_limit:
                record["power_limits_w"].append(power_limits_w())
            (out / "sessions.json").write_text(json.dumps(record, indent=1) + "\n")
    if args.closed_loop:
        text = "\n".join(f"{r['sessions']} sessions  {r['summary']['turns_per_min']:.3f} turns/min"
                         for r in record["levels"])
    else:
        text = table(record["levels"])
    (out / "sessions.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
