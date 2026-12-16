#!/usr/bin/env python3
"""A long agent session through the engine the way the service runs one, with a scripted environment.

What the single-prompt runs do not have: dozens of turns in ONE conversation, each continuing from the state the
last answer's decode left (the generated tokens are reused, a small tool result goes through the short-prompt
path), the sampler the service applies, and the thinking budget keys the server sends.  The model works through a
list of small jobs on a snapshot of this repository with the four tools of the `pi` agent:

  read   the snapshot's file (offset / limit as the tool has them)
  edit   applied to the snapshot in memory: success, or the tool's own "could not find the exact text"
  write  kept in memory
  bash   a few read-only commands answered from the snapshot (ls, cat, head, tail, wc -l, grep -n); anything else
         - a python heredoc included - is answered with a fixed line: nothing the model writes is executed

Every turn is judged as a client sees it (serve.frontend.OutputParser): a usable call, a call the tool rejects
(missing parameter, unknown tool, an edit whose oldText is not in the file), a broken call block (text instead of
a call: the reported failure), no call (the model says it is done), or cut by the token limit.  A turn with a
broken block is recorded and drawn again with the next seed, so one failure does not end the session.

  bench_ds41_agent.py --config <engine config.json> --out <directory> [--turns 48] [--sessions 2]
                      [--top-p 1.0] [--top-k 0] [--start-tokens 60000] [--seed 1] [--max-new 4096]

The repetition guard's events (the engine's NOTE lines) are kept with each turn: a session that starts to loop
shows there before a call breaks.  This is how the lenient draft rule the engine once had was caught - guard
events from the 55th turn of a session on, none without the rule.

Acquire the deployment GPU lock externally.  Only token counts are kept, and the text of broken turns.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from bench_ds41_prefill import context_from_args  # noqa: E402
from make_ds41_long_fixtures import BOS, FILE_CHARS, SYSTEM, TOOLS, Transcript  # noqa: E402
from mantic_tokenizer import Tokenizer  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser, ShieldedPrompt, openai_to_messages  # noqa: E402

DSML = "\uff5cDSML\uff5c"
REQUIRED = {"read": ["path"], "bash": ["command"], "edit": ["path", "oldText", "newText"], "write": ["path", "content"]}
JOBS = """Work through this list one item at a time, and tell me when all of it is done. Use the tools for every step.

1. List the files in serve/ and in tools/ with bash.
2. Read serve/lifecycle.py. Add a one-line comment above its first function that says what the function does.
3. With a python3 heredoc through bash, print the number 0x4354c41 in decimal.
4. Read tools/launch.py. Find with grep where GPU_LOCK is used in tools/ and in serve/.
5. In tools/launch.py, add a comment above the line that defines GPU_LOCK explaining who takes the lock.
6. Read mantic_config.py up to line 120 and write notes/config.md: a bullet for every top-level constant with one line on what it is for.
7. Read cli/main.py and add a comment above each add_argument call that has none.
8. Count the lines of every .py file in serve/ with bash (wc -l) and write the table to notes/serve-lines.md.
9. Read tests/tool_guard_test.cpp if it exists; if it does not, say so and go on.
10. Read serve/telemetry_cpu.py and add a docstring to any function that lacks one (edit them one at a time).
11. With a python3 heredoc through bash, print the sha256 of the string "mantic".
12. Read tools/test_host.py and tools/install_build.py, then write notes/tools.md explaining in five lines how a build gets installed.
13. Read the first 80 lines of src/program/main.cpp and add a comment above the Options struct's first field.
14. Finally write notes/done.md listing every file you changed, one per line."""


HIDDEN = {"artifacts", "runtime", "models", "logs", "build", "build-dev", ".git", ".venv", "third_party", "__pycache__"}


class Snapshot:
    """The repository's text files as the session sees them (edits and writes stay in memory)."""

    def __init__(self, root):
        self.root = Path(root)
        self.files = {}
        self.changed = set()

    def text(self, path):
        """(the path as the session names it, the file's text or None) - the sources only, nothing outside them"""
        path = str(path)
        if path.startswith(str(self.root) + "/"):
            path = path[len(str(self.root)) + 1:]
        while path.startswith("./"):
            path = path[2:]
        if path in self.files:
            return path, self.files[path]
        parts = Path(path).parts
        if not parts or path.startswith("/") or ".." in parts or parts[0] in HIDDEN:
            return path, None
        file = self.root / path
        try:
            if file.is_file() and file.stat().st_size < 2_000_000:
                self.files[path] = file.read_text(encoding="utf-8", errors="replace")
                return path, self.files[path]
        except OSError:
            pass
        return path, None

    def read(self, args):
        path, text = self.text(args.get("path", ""))
        if text is None:
            return "ENOENT: no such file or directory: %s" % path, False
        lines = text.split("\n")
        offset = max(1, int(args.get("offset") or 1))
        limit = int(args.get("limit") or 2000)
        part = "\n".join(lines[offset - 1:offset - 1 + limit])[:50000]
        return part, True

    def edit(self, args):
        path, text = self.text(args.get("path", ""))
        if text is None:
            return "ENOENT: no such file or directory: %s" % path, False
        old, new = args.get("oldText"), args.get("newText")
        if not isinstance(old, str) or not isinstance(new, str):
            return "Validation failed: oldText and newText must be strings", False
        count = text.count(old)
        if count == 0:
            return ("Could not find the exact text in %s. The old text must match exactly including all whitespace "
                    "and newlines." % path), False
        if count > 1:
            return "Found %d occurrences of the text in %s. The text must be unique." % (count, path), False
        self.files[path] = text.replace(old, new, 1)
        self.changed.add(path)
        return "Successfully replaced text in %s." % path, True

    def write(self, args):
        path = str(args.get("path", "")).lstrip("./")
        content = args.get("content")
        if not path or not isinstance(content, str):
            return "Validation failed: path and content are required", False
        self.files[path] = content
        self.changed.add(path)
        return "Successfully wrote %d bytes to %s" % (len(content.encode()), path), True

    def bash(self, args):
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Validation failed: command is required", False
        first = command.strip().split("\n")[0]
        if "<<" in command or any(x in first for x in (";", "&&", "|", ">", "$(", "`")) and not re.match(
                r"^(grep|wc|ls|cat|head|tail)\b[^;&>`$|]*(\|\s*(head|tail|wc|sort)\b[^;&>`$|]*)?$", first):
            return "(this environment does not run that command; use the read, edit and write tools)", True
        try:
            words = shlex.split(first.split("|")[0])
        except ValueError:
            return "bash: syntax error", False
        if not words:
            return "", True
        name, rest = words[0], [w for w in words[1:] if not w.startswith("-")]
        flags = [w for w in words[1:] if w.startswith("-")]
        try:
            if name == "ls":
                blocks = []
                for target in rest or ["."]:
                    parts = Path(target).parts
                    base = self.root / target
                    if target.startswith("/") or ".." in parts or (parts and parts[0] in HIDDEN) or not base.is_dir():
                        return "ls: cannot access '%s': No such file or directory" % target, False
                    names = sorted(p.name + ("/" if p.is_dir() else "") for p in base.iterdir()
                                   if not p.name.startswith(".") and p.name not in HIDDEN)
                    blocks.append(("%s:\n" % target if len(rest) > 1 else "") + "\n".join(names))
                return "\n\n".join(blocks)[:8000], True
            if name in ("cat", "head", "tail"):
                count, files, at = 10, [], 1
                while at < len(words):
                    word = words[at]
                    if word == "-n" and at + 1 < len(words) and words[at + 1].lstrip("+-").isdigit():
                        count = int(words[at + 1].lstrip("+-"))
                        at += 1
                    elif word.startswith("-n") and word[2:].isdigit():
                        count = int(word[2:])
                    elif word.startswith("-") and word[1:].isdigit():
                        count = int(word[1:])
                    elif not word.startswith("-"):
                        files.append(word)
                    at += 1
                if not files:
                    return "%s: missing file operand" % name, False
                path, text = self.text(files[0])
                if text is None:
                    return "%s: %s: No such file or directory" % (name, files[0]), False
                lines = text.split("\n")
                out = lines if name == "cat" else lines[:count] if name == "head" else lines[-count:]
                return "\n".join(out)[:50000], True
            if name == "wc" and rest:
                rows = []
                for pattern in rest:
                    matches = sorted(self.root.glob(pattern)) if "*" in pattern else [self.root / pattern]
                    for file in matches:
                        _, text = self.text(str(file.relative_to(self.root)) if file.is_absolute() else pattern)
                        if text is not None:
                            rows.append("%7d %s" % (text.count("\n"), file.relative_to(self.root)))
                return ("\n".join(rows) or "wc: no such file"), bool(rows)
            if name == "grep" and len(rest) >= 2:
                pattern, targets = rest[0], rest[1:]
                rows = []
                for target in targets:
                    base = self.root / target
                    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in
                                   (".py", ".cpp", ".hpp", ".cu", ".md", ".sh", ".json", ".yaml")) if base.is_dir() \
                        else sorted(self.root.glob(target)) if "*" in target else [base]
                    for file in files[:400]:
                        _, text = self.text(str(file.relative_to(self.root)))
                        for number, line in enumerate((text or "").split("\n"), 1):
                            if pattern in line:
                                rows.append("%s:%d:%s" % (file.relative_to(self.root), number, line[:200]))
                return "\n".join(rows[:60]), True
        except (OSError, ValueError, IndexError):
            return "bash: the command failed", False
        return "(this environment does not run that command; use the read, edit and write tools)", True


class Engine:
    def __init__(self, config, env, log):
        self.log = open(log, "w")
        self.proc = subprocess.Popen([config["exe"], *config["args"], "--serve"], cwd=config.get("cwd", str(ROOT)),
                                     env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     text=True, bufsize=1)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("the engine ended before READY")
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
            if line.startswith("READY"):
                return

    def generate(self, ids, max_new, options):
        self.proc.stdin.write("GEN %d %s %s\n" % (max_new, options, ",".join(map(str, ids))))
        self.proc.stdin.flush()
        out, notes, cache = [], [], {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("the engine ended during a request")
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "T":
                out.append(int(fields[1]))
            elif fields[0] == "NOTE":
                notes.append(line.strip()[5:])
            elif fields[0] == "CACHE":
                cache = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
            elif fields[0] == "ERR":
                raise RuntimeError(line.strip())
            elif fields[0] == "DONE":
                return {"ids": out, "finish": fields[5], "prefill_ms": float(fields[3]), "decode_ms": float(fields[4]),
                        "cached": int(fields[8]), "notes": notes, "cache": cache}

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.close()
            self.proc.wait(timeout=90)
        except Exception:
            self.proc.kill()
        self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--turns", type=int, default=48)
    parser.add_argument("--sessions", type=int, default=2)
    # (the service's sampling: DeepSeek's recommended temperature 1.0, top_p 1.0, no top-k - the whole vocabulary)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-new", type=int, default=4096)
    parser.add_argument("--root", type=Path, default=ROOT, help="the checkout the session works on (read only)")
    parser.add_argument("--start-tokens", type=int, default=0,
                        help="begin each session after a history of file reads about this long (0: from nothing)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    context = context_from_args(config["args"])
    tokenizer_dir = Path(config["tokenizer"])
    tokenizer = Tokenizer.from_dir(tokenizer_dir)
    template = ChatTemplate(tokenizer_dir / "chat_template.jinja", bos_token=BOS, dsml41=True)
    think_end = tokenizer.encode("</think>", parse_special=True)[0]
    tools = TOOLS
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, **config.get("env", {}))
    data = {"completed": False, "config": str(args.config), "top_p": args.top_p, "top_k": args.top_k, "sessions": [],
            "started_at": time.time()}

    def save():
        temp = out / "result.tmp"
        temp.write_text(json.dumps(data) + "\n")
        temp.replace(out / "result.json")

    engine = Engine(config, env, out / "engine.log")
    try:
        for number in range(args.sessions):
            snapshot = Snapshot(args.root)
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": JOBS}]
            if args.start_tokens > 0:      # a session that is already long: file reads first, then the list
                history = Transcript(args.root, args.seed * 7 + number)
                budget = args.start_tokens - 1500
                for at, path in enumerate(history.files):
                    cost = len(tokenizer.encode(path.read_text(encoding="utf-8", errors="replace")[:FILE_CHARS])) + 90
                    if cost > budget:
                        break
                    history.add_read(path)
                    budget -= cost
                    if at % 4 == 3:
                        history.add_grep()
                        budget -= 300
                messages = history.messages + [
                    {"role": "assistant", "content": "I have read those files and noted what each one defines.",
                     "reasoning_content": "That is enough of the sources for now."},
                    {"role": "user", "content": JOBS}]
            session = {"turns": [], "counts": {"call": 0, "rejected": 0, "bad args": 0, "broken": 0, "none": 0, "cut": 0},
                       "edits": 0, "edits_ok": 0, "tokens": 0, "decoded_intervals": 0, "decode_ms": 0.0, "prefill_ms": 0.0, "broken_text": []}
            data["sessions"].append(session)
            seed = args.seed * 1000 + number * 100
            nudges = 0
            while len(session["turns"]) < args.turns:
                rendered, flat, kwargs = openai_to_messages({"messages": messages, "tools": tools}, dsv4=template.dsv4)
                # (as the server's Service.prepare: a file that spells one of the model's control tokens - this
                #  repository's chat frontend does - reaches the model as the text it is)
                shielded = ShieldedPrompt(rendered, flat, tokenizer, template.source)
                ids = shielded.encode(template.render(shielded.messages, tools=shielded.tools,
                                                      add_generation_prompt=True, **kwargs))
                if len(ids) + args.max_new + 16 > context:
                    break
                seed += 1
                budget = max(1, args.max_new - max(1024, args.max_new // 4))
                options = "temperature=1.0 top_p=%r top_k=%d seed=%d think_budget=%d think_end=%d" % (
                    args.top_p, args.top_k, seed, budget, think_end)
                answer = engine.generate(ids, args.max_new, options)
                tokens = answer["ids"][:answer["ids"].index(1)] if 1 in answer["ids"] else answer["ids"]
                parser_ = OutputParser(thinking=True, tools=[t["function"] for t in tools], stream_tools=False,
                                       think_token=True)
                if think_end in tokens:
                    at = tokens.index(think_end)
                    events = parser_.feed(tokenizer.decode(tokens[:at]))
                    events += parser_.feed("</think>", think_end=True)
                    events += parser_.feed(tokenizer.decode(tokens[at + 1:]))
                else:
                    events = parser_.feed(tokenizer.decode(tokens))
                events += parser_.finish()
                reasoning = "".join(e.text for e in events if e.kind == "reasoning")
                content = "".join(e.text for e in events if e.kind == "content")
                calls = [e.call for e in events if e.kind == "tool_call"]
                turn = {"prompt": len(ids), "cached": answer["cached"], "out": len(answer["ids"]),
                        "finish": answer["finish"], "notes": answer["notes"], "calls": [c.name for c in calls]}
                session["tokens"] += len(answer["ids"])
                if len(answer["ids"]) > 1 and answer["decode_ms"] > 0:
                    session["decoded_intervals"] += len(answer["ids"]) - 1
                    session["decode_ms"] += answer["decode_ms"]
                session["prefill_ms"] += answer["prefill_ms"]
                if not calls and (DSML in content or DSML in reasoning):
                    turn["kind"] = "broken"
                    session["broken_text"].append({"turn": len(session["turns"]), "ids": answer["ids"][-400:],
                                                   "text": (content or reasoning)[-600:]})
                elif not calls and answer["finish"] == "length":
                    turn["kind"] = "cut"
                elif not calls:
                    turn["kind"] = "none"
                else:
                    results, rejected, bad = [], False, False
                    for call in calls:
                        if call.name not in REQUIRED or any(k not in call.arguments for k in REQUIRED[call.name]):
                            bad = True
                            results.append("Validation failed for tool %s" % call.name)
                            continue
                        text, ok = getattr(snapshot, call.name)(call.arguments)
                        if call.name == "edit":
                            session["edits"] += 1
                            session["edits_ok"] += ok
                        rejected = rejected or (not ok and call.name == "edit")
                        results.append(text)
                    turn["kind"] = "bad args" if bad else "rejected" if rejected else "call"
                session["counts"][turn["kind"]] += 1
                session["turns"].append(turn)
                save()
                print(json.dumps({"session": number, "turn": len(session["turns"]), "prompt": turn["prompt"],
                                  "cached": turn["cached"], "out": turn["out"], "kind": turn["kind"],
                                  "calls": turn["calls"], "notes": turn["notes"]}), flush=True)
                if turn["kind"] in ("broken", "cut"):
                    continue                      # (the client would have stopped: the turn is drawn again)
                if turn["kind"] == "none":
                    nudges += 1
                    if nudges > 3:
                        break
                    messages.append({"role": "assistant", "content": content, "reasoning_content": reasoning})
                    messages.append({"role": "user", "content": "Go on with the next item of the list; if every item "
                                     "is done, start the list again from item 2 on other files of the same folders."})
                    continue
                messages.append({"role": "assistant", "content": content, "reasoning_content": reasoning,
                                 "tool_calls": [{"id": c.id, "type": "function", "function": {
                                     "name": c.name, "arguments": json.dumps(c.arguments)}} for c in calls]})
                for call, text in zip(calls, results):
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        data["completed"] = True
    finally:
        engine.close()
        data["finished_at"] = time.time()
        save()
    for number, session in enumerate(data["sessions"]):
        c = session["counts"]
        rate = "%.1f" % (1000 * session["decoded_intervals"] / session["decode_ms"]) if session["decode_ms"] else "n/a"
        print("session %d: %d turns | call %d, rejected by the tool %d, bad args %d, BROKEN %d, none %d, cut %d | edits "
              "%d/%d exact | %s tok/s" % (number, len(session["turns"]), c["call"], c["rejected"], c["bad args"],
                                            c["broken"], c["none"], c["cut"], session["edits_ok"], session["edits"],
                                            rate))


if __name__ == "__main__":
    main()
