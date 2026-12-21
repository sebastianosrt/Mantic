"""Measure independent NemoChonk sessions with the serving process's GPU lock and container.

Example: .venv/bin/python -m tools.bench_nemochonk_sessions --suite cached
The cached suite grows four real histories and can take over an hour.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np

from mantic_config import ROOT, load, validate_assets
from serve.frontend import ShieldedPrompt
from serve.nemochonk import NemoTemplate, Tekken
from tools import launch
from tools.assess_nemochonk import DEFAULT_LENGTHS, run_manifest
from tools.nemochonk import benchmark_drafters, pins, select
from tools.bench_ds41_sessions import together
from tools.bench_nemochonk import PROMPTS, VOCAB, score
from tools.setup_model import gpu


def percentile(values, fraction=.95):
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else 0


def summarize(item):
    times = item["times"]
    gaps = [1000 * (b - a) for a, b in zip(times, times[1:])]
    item.update(ttft_ms=1000 * (times[0] - item["sent"]) if times else None,
                p95_ms=percentile(gaps), max_ms=max(gaps, default=0),
                tps=(len(times) - 1) * 1000 / item["decode_ms"] if len(times) > 1 else None)


def agent_tail(tok, tpl, messages):
    """Render the chat after the synthetic document inside the first [INST]."""
    prompt = ShieldedPrompt(messages, [], tok, tpl.source)
    ids = prompt.encode(tpl.render(prompt.messages, enable_thinking=False))
    if ids[:2] != [1, 3] or ids[-3:] != [4, 34, 35]:
        raise ValueError("Unexpected NemoChonk prompt format")
    return ids[2:]


class Bench:
    sampling = "mixed"

    def __init__(self, process, body, directory):
        self.process, self.body, self.directory = process, body, directory
        self.serial = 0
        self.inbox = queue.SimpleQueue()
        threading.Thread(target=self.pump, daemon=True).start()

    def pump(self):
        for line in self.process.stdout:
            self.inbox.put((time.monotonic(), line.rstrip()))
        self.inbox.put((time.monotonic(), ""))

    def receive(self):
        when, line = self.inbox.get(timeout=300)
        if not line or line.startswith("ERR "):
            raise RuntimeError(f"Native error or EOF {line}. See {self.directory}/engine.log")
        return when, line

    def request(self, agent, length, tokens, options="", sampled=False, *, suffix=()):
        # Distinct exact prefixes, same periodic code workload as the solo control.
        body = self.body[agent:] + self.body[:agent]
        pad = length - 2 - len(suffix)
        if pad < 0:
            raise ValueError("Chat suffix exceeds the requested prompt length")
        ids = [1, 3] + (body * (pad // len(body) + 1))[:pad] + list(suffix)
        self.serial += 1
        if self.sampling != "mixed":
            sampled = self.sampling in ("sampled", "default")
        sampler = f"temperature=0.8 top_p=0.96 top_k=40 min_p=0.005 seed={42+agent}" if sampled else "temperature=0"
        if self.sampling == "default":
            sampler = f"temperature=1 top_p=1 top_k=0 min_p=0.005 seed={42+agent}"
        return dict(rid=str(self.serial), agent=agent, length=length, sampled=sampled, times=[], tokens=[],
                    limit=tokens, sampler=sampler, options=options,
                    ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4")).hexdigest(),
                    line=f"GEN {tokens} rid={self.serial} {sampler} {options} {','.join(map(str, ids))}\n")

    def send(self, group):
        for a in group:
            a["sent"] = time.monotonic()
            self.process.stdin.write(a.pop("line"))
        self.process.stdin.flush()

    def run(self, case, group, arrival=None, *, cancel_arrival=False, **meta):
        cancel_rid = arrival["rid"] if cancel_arrival else None
        start = time.monotonic()
        self.send(group)
        pending = {a["rid"]: a for a in group}
        count = len(group)
        while pending:
            when, line = self.receive()
            rid, payload = line.split(" ", 1)
            a = pending[rid.removeprefix("@")]
            f = payload.split()
            if f[0] == "T":
                a["times"].append(when)
                a["tokens"].append(int(f[1]))
                if arrival and all(len(x["times"]) >= 8 for x in group):
                    self.send([arrival])
                    pending[arrival["rid"]] = arrival
                    group.append(arrival)
                    arrival = None
            elif f[0] == "PP":
                a.setdefault("progress", []).append((when, int(f[1])))
                if int(f[1]) % 16384 == 0:
                    print(f"  agent {a['agent']} read {f[1]}/{f[2]} at {f[4]} tok/s", flush=True)
            elif f[0] == "BLOCK":
                a.setdefault("blocks", []).append((when, int(f[1]), int(f[2])))
                if a["rid"] == cancel_rid and len(a["blocks"]) == 1:
                    self.process.stdin.write(f"STOP {cancel_rid}\n")
                    self.process.stdin.flush()
            elif f[0] == "DONE":
                del pending[a["rid"]]
                expected = ("cancel",) if a["rid"] == cancel_rid else ("length", "stop")
                if int(f[1]) != len(a["times"]) or a["length"] != int(f[2]) or f[5] not in expected:
                    raise ValueError(line)
                a.update(end=when, prompt_ms=float(f[3]), decode_ms=float(f[4]), finish=f[5],
                         accepted=int(f[6]), offered=int(f[7]), reused=int(f[8]), hits=int(f[9]), routes=int(f[10]),
                         rounds=int(f[11]), draft_ms=float(f[12]), verify_ms=float(f[13]),
                         joint=int(f[14]), peak=int(f[15]), kv=int(f[16]), host=int(f[17]), hot=int(f[18]))
                summarize(a)
            elif f[0] != "CACHE":
                raise ValueError(line)
        if arrival is not None:
            raise RuntimeError("No overlap with arriving prompt")
        active = group[:count]
        overlap = together(active)
        result = dict(case=case, count=count, **meta, overlap=overlap, streams=group,
                      turns_min=60 * len(group) / (max(a["end"] for a in group) - start))
        if all(a["times"] for a in group):
            result["fresh_tok_s"] = (sum(a["length"] - a["reused"] for a in group) /
                                     (max(a["times"][0] for a in group) - start))
        if len(group) > count:
            prompt = group[-1]
            until = min(a["end"] for a in active)
            progress = [t for t, *_ in prompt.get("blocks", []) + prompt.get("progress", []) if t < until]
            result["prompt_slices"] = len(progress)
        with (self.directory / "results.jsonl").open("a") as out:
            print(json.dumps(result), file=out)
        print(case, meta, f"{count} streams, {overlap['tok_s'] if overlap else 0:.1f} tok/s",
              "peak", max(a["peak"] for a in active), "p95", round(max(a["p95_ms"] for a in active)),
              "first", [round(a["ttft_ms"] or 0) for a in group], "reused", [a["reused"] for a in group],
              "hot", a["hot"], "host MiB", a["host"] >> 20, flush=True)
        return group

    def parity(self, lengths, compare_placement, drafter):
        long_mode = "linear depth=5" if drafter == "dmtp5" else "tree depth=5"
        for length in lengths:
            refs = []
            for j in range(4):
                refs += self.run("control", [self.request(j, length, 48, f"mode=off control={j}", bool(j % 2))])
            for width, mode in ((8, "linear depth=3"), (12, long_mode), (16, "auto"), (8, "auto")):
                batch = [self.request(j, length, 48, f"mode={mode} control={j} width={width} fresh=0", bool(j % 2))
                         for j in range(4)]
                self.run("parity", batch, width=width, mode=mode, drafter=drafter)
                if any(a["tokens"] != b["tokens"] or not b["joint"] for a, b in zip(refs, batch)):
                    raise RuntimeError("Mismatch or missing joint verification")
            if compare_placement:
                # Check cold prefill under different expert placement too.
                for j, a in enumerate(refs):
                    b, = self.run("cold", [self.request(j, length, 48, f"mode=auto control={j}", bool(j % 2))])
                    if a["tokens"] != b["tokens"]:
                        raise RuntimeError("Placement changed a cold response")

    def anchor(self, lengths):
        for i, size in enumerate(lengths):
            agent = 5 + i
            tail = [4] + (self.body * 34)[:34]
            remainder = (size - 2) % 512
            expected = size - 2 - (remainder if remainder < 32 else 0)

            def extension(mode):
                primer = self.request(agent, size, 4, "mode=off control=1", suffix=(4, 34, 35))
                self.run("empty_thinking", [primer])
                query = self.request(agent, size+32, 32, f"mode={mode} control=0 fresh=0", suffix=tail)
                cached, = self.run("anchor", [query], mode=mode)
                if cached["reused"] != expected:
                    raise RuntimeError("Missed prefix before thinking markers")
                return cached
            plain = extension("off")
            draft = extension("auto")
            if draft["tokens"] != plain["tokens"]:
                raise RuntimeError("Draft changed a cached continuation")
            # Compare every target draw to the cached plain control.
            cold, = self.run("fresh", [self.request(agent, size+32, 32, "mode=auto control=0", suffix=tail)])
            logits = np.memmap(self.directory / "anchor.bin", "<f4", mode="r").reshape(-1, VOCAB)
            comparison = dict(size=size, same_tokens=cold["tokens"] == draft["tokens"],
                              **score(logits[-1], logits[-2]))
            print("anchor vs cold", comparison, flush=True)
            with (self.directory / "anchor.jsonl").open("a") as out:
                print(json.dumps(comparison), file=out)
            if not comparison["same_tokens"] or not np.array_equal(logits[-1], logits[-2]):
                raise RuntimeError("Cold and restored target rows differ")
            # Raw prefixes ending inside a block have to replay its tail.
            self.run("partial", [self.request(agent, size, 4, "mode=off control=1")])
            warm, = self.run("replay", [self.request(agent, size+32, 32, "mode=off control=0 fresh=0")])
            fresh, = self.run("cold", [self.request(agent, size+32, 32, "mode=auto control=0")])
            if warm["reused"] != size // 512 * 512 or warm["tokens"] != fresh["tokens"]:
                raise RuntimeError("Inconsistent partial block replay")

    def cancel(self, compare_placement=False):
        """Cancel an interrupted extension while three independent streams verify."""
        refs = []
        for j in range(4):
            refs += self.run("control", [self.request(j, 640, 48, f"mode=off control={j}", bool(j % 2))])
        if compare_placement:
            control, compared = self.run("mixed_controls", [
                self.request(0, 640, 48, "mode=off control=0 fresh=0"),
                self.request(1, 640, 48, "mode=auto control=1 fresh=0", True),
            ])
            if (not control["routes"] or control["hits"] or control["joint"] or
                    control["tokens"] != refs[0]["tokens"] or compared["tokens"] != refs[1]["tokens"]):
                raise RuntimeError("A concurrent request changed the target-only control")
        group = [self.request(j, 640, 48, f"control={j}", bool(j % 2)) for j in range(3)]
        extension = self.request(3, 4096, 8, "control=3")
        self.run("cancel", group, extension, cancel_arrival=True)
        if extension["reused"] != 512 or not extension.get("blocks") or extension["tokens"]:
            raise RuntimeError("Missed cancellation during an extension")
        retry, = self.run("retry", [self.request(3, 640, 48, "control=3", True)])
        if retry["reused"] or any(a["tokens"] != b["tokens"] for a, b in zip(refs, group[:3] + [retry])):
            raise RuntimeError("Restored an invalidated checkpoint or changed another response")

        # A complete block can survive a cancelled tail. Unlike an anchor
        # rewind this has not overwritten any KV covered by the saved prompt.
        self.run("sealed", [self.request(3, 4096, 4, "mode=off control=3 fresh=0")])
        peers = [self.request(j, 640, 48, f"control={j}", bool(j % 2)) for j in range(3)]
        tail = self.request(3, 4192, 8, "control=3 slice=1")
        self.run("cancel_tail", peers, tail, cancel_arrival=True)
        if tail["reused"] != 4096 or not tail.get("blocks") or tail["tokens"]:
            raise RuntimeError("Missed cancellation in the final partial block")
        resumed, = self.run("retry_tail", [self.request(3, 4192, 8, "mode=off control=3 fresh=0")])
        cold, = self.run("cold_tail", [self.request(3, 4192, 8, "mode=auto control=3")])
        if resumed["reused"] != 4096 or cold["reused"] or resumed["tokens"] != cold["tokens"]:
            raise RuntimeError("Lost a sealed checkpoint or changed its continuation")
        self.check_id_reuse()

    def check_id_reuse(self):
        """A terminal reply frees its ID even in the middle of a peer's prefill."""
        peer = self.request(0, 3072, 1, "mode=off control=0 fresh=1")
        probe = self.request(3, 4192, 1, "mode=off control=3 fresh=0")
        self.send([peer])
        while True:
            _, line = self.receive()
            if line.startswith(f"@{peer['rid']} PP "):
                break
            if " DONE " in line:
                raise RuntimeError("Missed peer prefill")
        # Reuse the same ID after a parse error, a conflicting control
        # writer, and a successful completion. The peer must stay alive.
        bad = f"GEN 1 rid={probe['rid']} top_k=3.5 1\n"
        conflict = f"GEN 1 rid={probe['rid']} mode=off control=0 1\n"
        for command, expected in ((bad, "ERR invalid number"), (conflict, "ERR score control in use"),
                                  (probe["line"], "DONE 1 "), (probe["line"], "DONE 1 ")):
            self.process.stdin.write(command)
            self.process.stdin.flush()
            while True:
                _, line = self.receive()
                if line.startswith(f"@{peer['rid']} ") and " DONE " not in line:
                    continue
                if not line.startswith(f"@{probe['rid']} "):
                    raise RuntimeError(f"Missed concurrent ID reuse at {line}")
                if " ERR " in line or " DONE " in line:
                    if not line.startswith(f"@{probe['rid']} {expected}"):
                        raise RuntimeError(f"Wrong terminal reply at {line}")
                    break
        while True:
            _, line = self.receive()
            if not line.startswith(f"@{peer['rid']} ") or " ERR " in line:
                raise RuntimeError(f"Unexpected peer reply at {line}")
            if " DONE " in line:
                break

    def spill(self):
        """One short window fits in 64 MiB. Its second page forces mapped host KV."""
        before, = self.run("baseline", [self.request(0, 96, 8, "mode=off control=0")])
        large, = self.run("spill", [self.request(1, 4140, 8, "mode=off control=1")])
        cached, = self.run("spilled_repeat", [self.request(1, 4140, 8, "mode=auto control=1 fresh=0")])
        after, = self.run("replacement", [self.request(0, 96, 8, "mode=auto control=0")])
        if (before["host"] or not large["host"] or cached["reused"] != 4140 or
                after["host"] or after["kv"] != before["kv"] or after["reused"] or
                before["tokens"] != after["tokens"] or large["tokens"] != cached["tokens"]):
            raise RuntimeError("Spill, cached verification or reclamation failed")

    def solo(self, sizes, repeats, limit):
        for size in sizes:
            for rep in range(repeats+1):
                length = size + 64 * rep
                a, = self.run("solo", [self.request(0, length, limit)], size=size, rep=rep)
                if rep and a["reused"] < (length-64)//512*512:
                    raise RuntimeError("Lost a solo prefix")

    def agents(self, tok, tpl, sizes, repeats, limit):
        """Grow to four windows, then carry each agent's actual answer into the next turn."""
        base = sizes[-1] + repeats * 64
        topics = ("graph traversal", "a parser", "a sorting algorithm", "a task queue")

        def question(topic):
            return dict(role="user", content=f"\nWrite a detailed Python tutorial about {topic}. Include code and examples.")

        histories = [[question(topic)] for topic in topics]
        tails = [agent_tail(tok, tpl, messages) for messages in histories]
        self.solo(sizes, repeats, limit)

        def turn(j, budget=limit):
            return self.request(j, base + len(tails[j]), budget, suffix=tails[j])

        for n in range(1, 5):
            j = n-1
            ready, = self.run("history", [turn(j, 1)])
            if ready["reused"] < (min(base, 32768) if j else base)//512*512:
                raise RuntimeError("Cold reread while growing an agent")
            for rep in range(repeats):
                group = [turn(i) for i in range(n)]
                self.run("steady", group, rep=rep)
                if any(a["reused"] != a["length"] or a["peak"] != n for a in group):
                    raise RuntimeError("Missing simultaneous cached decoding")
            if n == 4:
                break
            # Short smoke runs must also leave a prefix of the next
            # history in the new slot. Keep 4K and 32K arrivals at scale.
            for length in [min(base, 4096)] * repeats + [min(base, 32768)]:
                group = [turn(i) for i in range(n)]
                self.run("cold_arrival", group, self.request(n, length, 1, "fresh=1"), length=length)
                if group[-1]["reused"] or not group[-1].get("blocks"):
                    raise RuntimeError("The arriving prompt did not progress during decode")

        for rep in range(repeats):
            previous = group
            for j, a in enumerate(previous):
                histories[j].extend([dict(role="assistant", content=tok.decode(a["tokens"])),
                                     question(f"more advanced uses of {topics[j]}")])
                tails[j] = agent_tail(tok, tpl, histories[j])
            group = [turn(i) for i in range(4)]
            self.run("followup", group, rep=rep)
            # A very short final user block can share the next prefill
            # with the reply. Never reuse the removed thinking markers.
            if any(not old["length"]-33 <= a["reused"] <= old["length"]-2 for a, old in zip(group, previous)):
                raise RuntimeError("Lost an agent's history")
        if sizes[-1] == 261120:
            for j in range(4):
                new = agent_tail(tok, tpl, [question(topics[j])])
                pad = 262112 - base - len(tails[j]) - len(new)
                if pad < 2:
                    raise RuntimeError("Too many turns for the full-window check")
                tails[j] += [2, 3] + (self.body * (pad // len(self.body) + 1))[:pad-2] + new
                self.run("fill", [turn(j, 1)])
            group = [self.request(j, 262112, 32, sampled=bool(j % 2), suffix=tails[j]) for j in range(4)]
            self.run("full", group)
            if any(a["reused"] != 262112 or len(a["tokens"]) != 32 or a["peak"] != 4 for a in group):
                raise RuntimeError("Four-window test incomplete")

    def cached(self, sizes, widths, repeats, limit, arrivals):
        lengths = [0] * 4
        for stage, size in enumerate(sizes):
            # Warm one independent history at a time. Subsequent requests
            # must actually reuse it, including after other agents run.
            for j in range(4):
                if arrivals and j == 3:
                    # Interleave two additions to agent 4's prompt with real
                    # cached histories. Rotate the number of ongoing decoders.
                    n = 1 + stage % 3
                    for addition in (4096, 32768):
                        length = lengths[j] + addition
                        if length >= size:
                            break
                        group = [self.request(i, size, limit, "width=8") for i in range(n)]
                        self.run("arrival", group, self.request(j, length, 1),
                                 size=size, addition=addition)
                        if group[-1]["reused"] < lengths[j]//512*512:
                            raise RuntimeError("New prompt lost its prefix")
                        lengths[j] = length
                a, = self.run("warm", [self.request(j, size, 1)])
                if a["reused"] < lengths[j]//512*512:
                    raise RuntimeError("Lost an existing history")
                lengths[j] = size
            for n in range(1, 5):
                for width in widths if n == 4 else (12,):
                    for rep in range(repeats if n in (1, 4) else 1):
                        before = lengths.copy()
                        group = []
                        for j in range(n):
                            lengths[j] += 64
                            group.append(self.request(j, lengths[j], limit, f"width={width}"))
                        self.run("extend", group, size=size, width=width, rep=rep)
                        if any(a["reused"] < before[j]//512*512 for j, a in enumerate(group)):
                            raise RuntimeError("Cached extension missed")
            for n in range(2, 5):
                for width in widths:
                    for rep in range(repeats):
                        group = [self.request(j, lengths[j], limit, f"width={width}") for j in range(n)]
                        self.run("repeat", group, size=size, width=width, rep=rep)
                        if any(a["reused"] != lengths[j] or a["peak"] != n for j, a in enumerate(group)):
                            raise RuntimeError("Missing simultaneous decoding")
        if sizes[-1] == 261120:
            for j in range(4):
                self.run("fill", [self.request(j, 262112, 1)])
            group = [self.request(j, 262112, 32, sampled=bool(j % 2)) for j in range(4)]
            self.run("full", group)
            if any(a["reused"] != 262112 or len(a["tokens"]) != 32 or a["peak"] != 4 for a in group):
                raise RuntimeError("Four-window test incomplete")

    def capacity(self, tok, tpl, sizes, repeats, limit):
        """Grow four chats at fixed memory pressure and measure the automatic controller."""
        topics = ("graph traversal", "a parser", "a sorting algorithm", "a task queue")
        histories = [[] for _ in topics]
        previous = 0
        for size in sizes + ([262112] if sizes[-1] == 261120 else []):
            full = size == 262112
            for j, history in enumerate(histories):
                # Raw truncated text may predict EOS before all four clients
                # start. End each document with a real instruction instead.
                question = dict(role="user", content=f"\nWrite a detailed Python tutorial about {topics[j]}."
                                " Include several code examples.")
                tail = agent_tail(tok, tpl, [question])
                pad = size - 2 - len(history) - len(tail)
                if pad < 0:
                    raise ValueError("Insufficient space for the next document and question")
                body = self.body[j:] + self.body[:j]
                history.extend((body * (pad // len(body) + 1))[:pad])
                history.extend(tail)
                ready, = self.run("fill" if full else "warm", [self.request(j, size, 1, suffix=history)],
                                  size=size, rep=j)
                if not max(0, previous - 33) <= ready["reused"] <= max(0, previous - 2):
                    raise RuntimeError("Lost a long conversation prefix")
            for n in ([4] if full else range(1, 5)):
                for rep in range(repeats):
                    group = [self.request(j, size, 32 if full else limit, sampled=bool(j % 2), suffix=histories[j])
                             for j in range(n)]
                    self.run("full" if full else "steady", group, size=size, rep=rep)
                    if any(a["reused"] != size or a["peak"] != n for a in group) or not together(group):
                        raise RuntimeError("Missing simultaneous long-context decoding")
                    if full and any(len(a["tokens"]) != 32 for a in group):
                        raise RuntimeError("Four-window test incomplete")
            for history, answer in zip(histories, group):
                # Replace the empty thinking markers with the previous
                # answer and the next user message boundary.
                history[-2:] = [*answer["tokens"], 2, 3]
            previous = size

    def throughput(self, tok, tpl, sizes, repeats, limit, arrivals, sessions):
        """Cold prompts, exact repeats, then actual rendered multi-turn extensions."""
        topics = ("graph traversal", "a parser", "a sorting algorithm", "a task queue")
        self.run("warmup", [self.request(0, 512, 16, "fresh=1")])
        for size in sizes:
            for n in range(1, sessions + 1):
                # Separate concurrency levels even when a prior final turn is
                # still cached in a spare slot.
                histories = [[dict(role="user", content=f"\nProject {n}. Write a detailed Python tutorial about {topic}."
                                   " Include several code examples.")] for topic in topics[:n]]
                prefix = [size - len(agent_tail(tok, tpl, history)) for history in histories]

                def turns(tokens, options=""):
                    group = []
                    for j, history in enumerate(histories):
                        tail = agent_tail(tok, tpl, history)
                        group.append(self.request(j, prefix[j] + len(tail), tokens, options,
                                                  sampled=bool(j % 2), suffix=tail))
                    return group

                cold = self.run("fresh", turns(1, "fresh=1"), size=size)
                if any(a["reused"] or not a["times"] for a in cold):
                    raise RuntimeError("Expected uncached first tokens")
                for rep in range(repeats):
                    group = self.run("steady", turns(limit), size=size, rep=rep)
                    if any(a["reused"] != size or a["peak"] != n for a in group) or not together(group):
                        raise RuntimeError("Missing simultaneous cached decoding")
                if arrivals and n < sessions:
                    tail = agent_tail(tok, tpl, [dict(role="user", content="\nSummarize this code in detail.")])
                    incoming = self.request(n, size, 8, "fresh=1", suffix=tail)
                    result = self.run("arrival", turns(limit), incoming, size=size)
                    if result[-1]["reused"] or not result[-1].get("blocks"):
                        raise RuntimeError("Missing simultaneous cold prompt progress")
                for rep in range(repeats):
                    for j, a in enumerate(group):
                        histories[j].extend([dict(role="assistant", content=tok.decode(a["tokens"])),
                                             dict(role="user", content=f"Explain advanced use {rep+1} "
                                                  f"of {topics[j]} with detailed code examples.")])
                    previous = group
                    group = self.run("followup", turns(limit), size=size, rep=rep)
                    if any(not old["length"]-33 <= a["reused"] <= old["length"]-2
                           for old, a in zip(previous, group)):
                        raise RuntimeError("Lost a rendered conversation prefix")

    def sustained(self, tok, tpl, lengths, repeats, limit):
        """Keep all original decoders busy until the arriving prompt has a token."""
        topics = ("graph traversal", "a parser", "a sorting algorithm")
        incoming = agent_tail(tok, tpl, [dict(role="user", content="\nSummarize this code in detail.")])
        for size in lengths:
            for n in range(1, 4):
                tails = [agent_tail(tok, tpl, [dict(role="user", content=(
                    f"\nProject {n} of {size}. Write 100 detailed Python exercises about {topic}. "
                    "Give a complete example solution and explanation for every exercise."))])
                         for topic in topics[:n]]

                def readers(tokens, options=""):
                    return [self.request(j, size, tokens, options, sampled=bool(j % 2), suffix=tail)
                            for j, tail in enumerate(tails)]

                self.run("fresh", readers(1, "fresh=1"), size=size)
                for rep in range(repeats):
                    arrival = self.request(n, size, 8, "fresh=1", suffix=incoming)
                    group = self.run("arrival", readers(limit), arrival, size=size, rep=rep)
                    active = group[:-1]
                    if any(a["reused"] != size or a["peak"] < n for a in active) or arrival["reused"]:
                        raise RuntimeError("Expected cached decoders and a cold arrival")
                    if not arrival["times"] or not all(a["times"][-1] > arrival["times"][0] for a in active):
                        raise RuntimeError("Arrival outlasted the active streams. Increase --tokens or shorten --lengths.")

    def mixed(self, slices, lengths, repeats, limit):
        for length in lengths:
            for n in range(1, 4):
                for ms in slices:
                    for rep in range(repeats):
                        self.run("prime", [self.request(j, 512, 1) for j in range(n)])
                        group = self.run("mixed", [self.request(j, 512, limit) for j in range(n)],
                                         self.request(4, length, 8, f"fresh=1 slice={ms}"),
                                         length=length, slice=ms, rep=rep)
                        if any(a["reused"] != 512 for a in group[:-1]) or group[-1]["reused"]:
                            raise RuntimeError("Invalid cached/cold mix")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    benchmark_drafters(parser)
    parser.add_argument("--quantize", action="store_true", help="run with S8_K target projections")
    parser.add_argument("--suite", choices=["parity", "anchor", "spill", "cancel", "solo", "cached", "capacity", "mixed", "sustained", "agents", "throughput"], required=True)
    parser.add_argument("--config")
    parser.add_argument("--model", default="nemochonk")
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--slices", nargs="+", type=int, default=[65])
    parser.add_argument("--tokens", type=int, help="output limit (768 for sustained, otherwise 128)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sessions", type=int, choices=range(1, 5), help="slot count for solo or throughput")
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--staged", action="store_true")
    build.add_argument("--binary-dir", type=Path, help="frozen engine and HIP helper under the checkout")
    parser.add_argument("--arrivals", action="store_true", help="submit a new prompt while other sessions decode")
    parser.add_argument("--sampling", choices=("mixed", "greedy", "sampled", "default"), default="mixed",
                        help="sampler for throughput, sustained, capacity or parity (default uses unbounded top_k)")
    parser.add_argument("--profile", action="store_true", help="log native MoE timings to engine.log")
    parser.add_argument("--document", type=Path, help="use a plain UTF-8 prompt body for throughput, sustained or parity")
    parser.add_argument("--compare-placement", action="store_true", help="run plain controls entirely on Radeon for MoE")
    parser.add_argument("--cache-mib", type=int, help="cap the dynamic RTX budget to test host spill")
    parser.add_argument("--export-controls", action="store_true",
                        help="write the plain reference rows to controls.bin (1 MiB per draw)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.tokens is None:
        args.tokens = 768 if args.suite == "sustained" else 128
    if args.suite in DEFAULT_LENGTHS:
        args.lengths = args.lengths or DEFAULT_LENGTHS[args.suite]
        if len(set(args.lengths)) != len(args.lengths):
            parser.error("Use --repeats for repeated lengths")
    elif args.sampling != "mixed" and args.suite != "parity":
        parser.error("--sampling requires throughput, sustained, capacity or parity")
    if args.document and args.suite not in ("throughput", "parity", "sustained"):
        parser.error("--document requires --suite throughput, sustained or parity")
    if args.export_controls and args.suite not in ("parity", "anchor"):
        parser.error("--export-controls requires parity or anchor")
    cfg = load(args.config, quantize=args.quantize, model=args.model)
    if args.drafter:
        cfg = select(cfg, args.drafter)
    if cfg["checkpoint"] != "nemochonk":
        parser.error("Select a NemoChonk model")
    validate_assets(cfg, binary=not (args.staged or args.binary_dir))
    if args.sessions and args.suite not in ("solo", "throughput"):
        parser.error("--sessions applies to the solo and throughput suites")
    if args.suite == "spill":
        if args.cache_mib not in (None, 64) or cfg["max_context"] < 4148:
            parser.error("spill requires a 64 MiB cap and at least 4148 context positions")
        args.cache_mib = 64
    sessions = 1 if args.suite in ("anchor", "spill") else args.sessions or cfg["nemochonk_sessions"]
    if args.suite not in ("solo", "anchor", "spill", "throughput") and sessions != 4:
        parser.error("The concurrency benchmark requires four configured sessions")
    native = cfg["args"].copy()
    if args.profile:
        native.append("--profile")
    native[native.index("--parallel") + 1] = str(sessions)
    if args.compare_placement and args.suite not in ("parity", "cancel"):
        parser.error("--compare-placement requires --suite parity or cancel")
    if args.suite == "cancel" and cfg["max_context"] < 4200:
        parser.error("cancel requires at least 4200 context positions")
    if args.tokens < 1 or args.repeats < 1 or any(n < 4 for n in args.lengths or ()):
        parser.error("Use positive tokens and repeats and at least four prompt tokens")
    if args.suite in ("throughput", "sustained") and (min(args.lengths or [4096]) < 128 or args.tokens < 9):
        parser.error("Use at least 128 prompt and nine output tokens")
    if args.suite in ("mixed", "agents") and args.tokens < 9:
        parser.error("The new prompt arrives after eight tokens")
    if args.suite == "anchor" and any(n < 5 for n in args.lengths or ()):
        parser.error("The turn boundary check needs at least five tokens")
    folder = Path(cfg["model_dir"])
    tok, tpl = Tekken(folder / "tekken.json"), NemoTemplate(Path(cfg["nemo_template"]))
    ids = tok.encode(tpl.render([dict(role="user", content=PROMPTS[1])], enable_thinking=False), True)
    body = ids[2:-3]
    if args.document:
        body = tok.encode_plain(args.document.read_text(encoding="utf-8"))
        default_size = {"parity": 4092, "sustained": 4096}.get(args.suite, 32768)
        if len(body) < max(args.lengths or [default_size]):
            parser.error("--document must cover the longest prompt without repetition")
    directory = args.out or ROOT / "artifacts" / time.strftime("nemo-sessions-%Y%m%d-%H%M%S")
    directory.mkdir(parents=True)
    print(directory, flush=True)
    exe = ROOT / "build-dev/src/nemochonk/mantic-nemochonk" if args.staged else cfg["exe"]
    if args.binary_dir:
        exe = args.binary_dir.resolve() / "mantic-nemochonk"
    files = [Path(exe), Path(exe).with_name("libmantic_nemo_hip.so")]
    (directory / "build.json").write_text(json.dumps({
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }, indent=2))
    with gpu(), (directory / "engine.log").open("w") as log:
        cmd = launch.tool_command(cfg, "mantic-validation", [
            "env", *(f"{k}={v}" for k, v in cfg["env"].items()), exe, *native, "--benchmark",
            *(["--dump", directory.resolve() / "anchor.bin"] if args.suite == "anchor" else []),
            *(["--export-controls", directory.resolve() / "controls.bin"] if args.export_controls else []),
            *(["--compare-placement"] if args.compare_placement else []),
            *(["--cache-mib", args.cache_mib] if args.cache_mib else []),
            *(["--check-rows"] if args.suite in ("parity", "anchor", "spill", "cancel") else [])])
        cmd.insert(2, "-i")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as proc:
            bench = Bench(proc, body, directory)
            bench.sampling = args.sampling
            try:
                while not bench.receive()[1].startswith("READY "):
                    pass
                if args.suite == "parity":
                    bench.parity(args.lengths or [96, 2044, 4092], args.compare_placement, cfg["nemo_drafter"])
                elif args.suite == "anchor":
                    bench.anchor(args.lengths or [96, 513, 514, 1960])
                elif args.suite == "cancel":
                    bench.cancel(args.compare_placement)
                elif args.suite == "spill":
                    bench.spill()
                elif args.suite == "solo":
                    bench.solo(args.lengths or [65536, 131072, 261120], args.repeats, args.tokens)
                elif args.suite == "agents":
                    bench.agents(tok, tpl, args.lengths or [65536, 131072, 261120], args.repeats, args.tokens)
                elif args.suite == "sustained":
                    bench.sustained(tok, tpl, args.lengths, args.repeats, args.tokens)
                elif args.suite == "throughput":
                    bench.throughput(tok, tpl, args.lengths,
                                     args.repeats, args.tokens, args.arrivals, sessions)
                elif args.suite == "capacity":
                    bench.capacity(tok, tpl, args.lengths, args.repeats, args.tokens)
                elif args.suite == "cached":
                    bench.cached(args.lengths or [65536, 131072, 261120], args.widths, args.repeats, args.tokens,
                                 args.arrivals)
                else:
                    bench.mixed(args.slices, args.lengths or [4096, 32768], args.repeats, args.tokens)
            finally:
                # Close stdin before Popen.__exit__ waits on the reader's stdout lock.
                if proc.poll() is None:
                    try:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
            if proc.wait(timeout=60):
                raise RuntimeError(f"Engine failed. See {directory}/engine.log")
    if args.suite in DEFAULT_LENGTHS:
        plan = dict(suite=args.suite, lengths=args.lengths, tokens=args.tokens, repeats=args.repeats,
                    sessions=sessions, arrivals=args.arrivals, sampling=args.sampling, native=native,
                    cache_mib=args.cache_mib, assets=pins(cfg), env=cfg["env"],
                    body_sha256=hashlib.sha256(np.asarray(body, dtype="<i4")).hexdigest())
        # Last write only after successful native exit and the entire matrix.
        manifest = run_manifest(directory, plan)
        (directory / "run.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
