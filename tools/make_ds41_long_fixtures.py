#!/usr/bin/env python3
"""Long agent transcripts for scoring the engine where agents use it: tens to hundreds of thousands of tokens.

The quality cases of tools/assess_ds41_prepared.py are cut from text files and were always short (a 1,024-token
prefix).  DeepSeek V4.1's candidate-block attention only begins past 16,384 positions, and an agent session grows
to hundreds of thousands, so a change to the index, the candidate masks or the compressed caches can pass every
short case and still change what the model sees.  These fixtures are what such a session looks like to the model:

  the chat template's own rendering of a system prompt, four tools (read, bash, edit, write), and a history of
  tool calls whose results are this repository's files - then a request that needs the early part of the context
  (an exact edit of a file read at the start, a heredoc that uses numbers from it, a summary of every file).

  prompts   render transcripts of the lengths asked for -> a prompt file for tools/bench_ds41_prefill.py
            (token ids only)
  cases     the prompts joined with a completed benchmark run's own continuations -> a manifest for
            `assess_ds41_prepared.py score` (the continuation is teacher-forced through the token path): two
            cases a prompt, the start of the reasoning and the tool call that follows it

Nothing is run here: CPU only, no engine.  The continuations come from the engine configuration taken as the
control (greedy, speculation off), so every other configuration is scored on the text the control wrote.
"""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from bench_ds41_prefill import ids_hash  # noqa: E402
from mantic_tokenizer import Tokenizer  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402

BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
SYSTEM = """You are an expert coding assistant working in a terminal on the user's repository.
You help by reading files, running commands, editing code and writing new files.

Guidelines:
- Use bash for file operations such as ls, grep and find.
- Use read to look at a file before you edit it.
- Use edit for precise changes: the old text must match the file exactly.
- Use write only for new files or complete rewrites.
- Be concise. Show file paths clearly when you work with files."""
TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read the contents of a file. Output is truncated to 2000 lines or 50KB; "
        "use offset and limit for large files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
            "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
            "limit": {"type": "number", "description": "Maximum number of lines to read"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Execute a bash command in the current working directory. Returns stdout "
        "and stderr. Output is truncated to the last 2000 lines or 50KB.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Bash command to execute"},
            "timeout": {"type": "number", "description": "Timeout in seconds (optional)"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Edit a file by replacing exact text. The oldText must match exactly "
        "(including whitespace). Use this for precise, surgical edits.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
            "oldText": {"type": "string", "description": "Exact text to find and replace (must match exactly)"},
            "newText": {"type": "string", "description": "New text to replace the old text with"}},
            "required": ["path", "oldText", "newText"]}}},
    {"type": "function", "function": {
        "name": "write", "description": "Write content to a file. Creates the file if it does not exist, "
        "overwrites it if it does. Creates parent directories.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
            "content": {"type": "string", "description": "Content to write to the file"}},
            "required": ["path", "content"]}}},
]
SOURCES = ("src/**/*.cu", "src/**/*.hpp", "src/**/*.cpp", "serve/*.py", "tools/*.py", "cli/**/*.py", "tests/*.cpp")
FILE_CHARS = 48000   # a read's result: the tool's own cap, about 50 KB


def source_files(root, seed):
    """The files a session reads, in its own order. A file that spells one of the model's special tokens (the
    chat frontend's sources do) is left out: in a tool result its text would be read as the token itself."""
    files = sorted({p for pattern in SOURCES for p in root.glob(pattern) if p.is_file() and p.stat().st_size > 2000})
    files = [p for p in files if "\uff5c" not in p.read_text(encoding="utf-8", errors="replace")]
    random.Random(seed).shuffle(files)
    return files


def distinctive_line(text):
    """A line of the file an edit can name: long enough, and there only once."""
    lines = text.split("\n")
    for at in range(len(lines) // 3, len(lines)):
        line = lines[at]
        if 48 <= len(line.strip()) <= 110 and text.count(line) == 1 and "\t" not in line:
            return at + 1, line
    return None, None


class Transcript:
    """One session: its messages, and what the closing request can ask about the files read first."""

    def __init__(self, root, seed):
        self.root = root
        self.files = source_files(root, seed)
        self.messages = [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "I want to understand how this engine is put together before "
                          "changing it. Read through the sources one file at a time and keep notes as you go."}]
        self.read = []      # (relative path, text as it was returned)
        self.calls = 0

    def add_read(self, path, limit=None):
        text = path.read_text(encoding="utf-8", errors="replace")[:FILE_CHARS]
        if limit is not None:
            text = text[:limit]
        rel = str(path.relative_to(self.root))
        self.calls += 1
        call_id = "call_%04d" % self.calls
        self.messages.append({
            "role": "assistant", "content": "",
            "reasoning_content": "Next is %s. I will read it and note what it defines and what it depends on." % rel,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": "read", "arguments": json.dumps({"path": rel})}}]})
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
        self.read.append((rel, text))

    def add_grep(self):
        rel, text = self.read[-1]
        word = max((w for w in set(text.replace("(", " ").replace(")", " ").split()) if w.isidentifier()),
                   key=lambda w: (min(text.count(w), 12), len(w), w), default="include")
        hits = ["%d:%s" % (n + 1, line) for n, line in enumerate(text.split("\n")) if word in line][:20]
        self.calls += 1
        call_id = "call_%04d" % self.calls
        self.messages.append({
            "role": "assistant", "content": "",
            "reasoning_content": "Where is %s used in that file? A grep answers that faster than reading it again." % word,
            "tool_calls": [{"id": call_id, "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": "grep -n '%s' %s | head -20" % (word, rel)})}}]})
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": "\n".join(hits)})

    def closing(self, task):
        """The request the scored turn answers. Each needs the START of the context, far behind the last tokens."""
        early = self.read[:max(3, len(self.read) // 4)]
        if task == "edit":
            for rel, text in early:
                number, line = distinctive_line(text)
                if line is not None:
                    return ("Go back to %s, which you read near the start. Around line %d there is this line:\n\n%s\n\n"
                            "Add a comment line directly above it that says what it does. Use the edit tool and do "
                            "not read the file again." % (rel, number, line))
        if task == "heredoc":
            names = ", ".join(rel for rel, _ in early[:3])
            return ("Without reading anything again: with one bash call that runs a python3 heredoc, print a JSON "
                    "object that maps each of the first three files you read (%s) to the number of lines you saw "
                    "in it." % names)
        if task == "write":
            return ("Write notes/files.md now: one bullet for every file you have read so far, in the order you read "
                    "them, with its path and its first non-empty line copied exactly.")
        rel, text = early[0]
        number, line = distinctive_line(text)
        return ("Which file did you read first, and what is on line %d of it? Then read 30 lines of it starting "
                "there, to check." % (number or 10))


def render(template, messages, closing=None):
    request = {"messages": messages + ([{"role": "user", "content": closing}] if closing else []), "tools": TOOLS}
    rendered, tools, kwargs = openai_to_messages(request, dsv4=template.dsv4)
    return template.render(rendered, tools=tools, add_generation_prompt=True, **kwargs)


def build(root, tokenizer, template, length, task, seed):
    """Render within two percent. Short prompts may fit only a single file.

    A particular final excerpt can leave too little room for the tool wrapper.
    Retry deterministic file orderings without truncating the closing request.
    """
    for attempt in range(16 if length <= 8192 else 1):
        ids, files = render_transcript(root, tokenizer, template, length, task, seed + attempt)
        if .98 * length <= len(ids) <= 1.02 * length:
            return ids, files
    raise ValueError("%d tokens for a target of %d (%d files): not enough sources?" % (len(ids), length, files))


def render_transcript(root, tokenizer, template, length, task, seed):
    encode = lambda text: tokenizer.encode(text, parse_special=True)  # noqa: E731
    session = Transcript(root, seed)
    if length >= 1_000_000:
        # The standalone release needs more source material for a full window.
        # Keep the original file order and all shorter workloads unchanged.
        extra = sorted((*root.glob("tests/*.cu"), *root.glob("include/**/*.hpp")))
        session.files.extend(p for p in extra if p.is_file() and p.stat().st_size > 2000
                             and "\uff5c" not in p.read_text(encoding="utf-8", errors="replace"))
    budget = length - len(encode(render(template, session.messages, "x" * 400)))
    for at, path in enumerate(session.files):
        if budget < 600:
            break
        text = path.read_text(encoding="utf-8", errors="replace")[:FILE_CHARS]
        cost = len(encode(text)) + 90
        if cost > budget:      # the last read: as much of the file as still fits
            keep = int(len(text) * (budget - 120) / cost)
            if keep < 400:
                break
            session.add_read(path, keep)
            break
        session.add_read(path)
        budget -= cost
        if at % 4 == 3:
            before = len(session.messages)
            session.add_grep()
            budget -= len(encode(session.messages[before + 1]["content"])) + 110
    closing = session.closing(task)
    ids = encode(render(template, session.messages, closing))
    return ids, len(session.read)


def tool_results(tokenizer, root, seed):
    """Fixed replay inputs. Vary the size and ordering of file excerpts across sessions."""
    paths = source_files(root, seed)
    sizes = [32, 256, 1024, 64, 4096, 128, 512, 2048, 24, 768]
    prefix = tokenizer.encode("<｜User｜><tool_result>", parse_special=True)
    suffix = tokenizer.encode("</tool_result><｜Assistant｜><think>", parse_special=True)
    results = []
    for i, size in enumerate(sizes):
        source = paths[i % len(paths)].read_text(encoding="utf-8", errors="replace")
        body = tokenizer.encode(source[:FILE_CHARS])
        results.append(prefix + body[:size] + suffix)
    return results


def prompts(args):
    tokenizer = Tokenizer.from_dir(args.tokenizer)
    template = ChatTemplate(args.tokenizer / "chat_template.jinja", bos_token=BOS, dsml41=True)
    cases = []
    for length in args.lengths:
        for at, task in enumerate(args.tasks):
            ids, files = build(args.root.resolve(), tokenizer, template, length, task, args.seed + 31 * at + length)
            name = "agent-%dk-%s" % (round(length / 1000), task)
            cases.append({"name": name, "slice": "%dk" % round(length / 1000), "workload": "agent", "task": task,
                          "files": files, "ids_sha256": ids_hash(ids), "tokens": args.targets, "ids": ids})
            if args.tool_results:
                cases[-1]["tool_results"] = tool_results(tokenizer, args.root.resolve(), args.seed + at)
            print(json.dumps({"case": name, "tokens": len(ids), "files": files}), flush=True)
    args.out.write_text(json.dumps({"description": "agent transcripts over this repository's sources (token ids only)",
                                    "schema": 1, "cases": cases}) + "\n")


def cases(args):
    """Two cases a prompt: the first tokens of the answer (the reasoning: what the model recalls of the context),
    and the tokens from the end of the reasoning on (the tool call: where one wrong token breaks it)."""
    manifest = json.loads(args.prompts.read_text())
    think_end = Tokenizer.from_dir(args.tokenizer).encode("</think>", parse_special=True)
    if len(think_end) != 1:
        raise ValueError("</think> is not one token in this tokenizer")
    runs = {}
    for run in json.loads((args.run / "result.json").read_text())["runs"]:
        if not run.get("warmup"):
            runs.setdefault(run["name"], run)
    out = []

    def add(case, suffix, prefix, targets):
        if len(targets) < 16:
            return
        ids = prefix + targets
        out.append({"name": case["name"] + suffix, "slice": case["slice"] + suffix,
                    "source": "agent transcript, " + case["task"], "prefix_tokens": len(prefix),
                    "scored_tokens": len(targets), "ids_sha256": ids_hash(ids), "ids": ids})

    for case in manifest["cases"]:
        run = runs.get(case["name"])
        if run is None:
            raise ValueError("the run has no continuation for " + case["name"])
        if run["prompt_ids_sha256"] != case["ids_sha256"]:
            raise ValueError("the run's prompt is not this prompt: " + case["name"])
        answer = [int(t) for t in run["output_ids"]]
        add(case, "-think", case["ids"], answer[:args.targets])
        if think_end[0] in answer:
            at = answer.index(think_end[0]) + 1
            add(case, "-call", case["ids"] + answer[:at], answer[at:at + args.targets])
    args.out.write_text(json.dumps({"schema": 1, "cases": out}) + "\n")
    print(json.dumps({c["name"]: [c["prefix_tokens"], c["scored_tokens"]] for c in out}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--tokenizer", type=Path, required=True, help="the pack's tokenizer directory")
    p.add_argument("--root", type=Path, default=ROOT, help="the checkout whose sources are the files read")
    p.add_argument("--lengths", type=int, nargs="+", default=[20000, 60000, 131072])
    p.add_argument("--tasks", nargs="+", default=["edit", "heredoc", "write", "recall"],
                   choices=["edit", "heredoc", "write", "recall"])
    p.add_argument("--targets", type=int, default=256)
    p.add_argument("--tool-results", action="store_true", help="freeze ten tool outputs for closed-loop throughput")
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cases")
    c.add_argument("--prompts", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True, help="a completed benchmark directory over the prompts")
    c.add_argument("--tokenizer", type=Path, required=True, help="the pack's tokenizer directory")
    c.add_argument("--targets", type=int, default=256)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"prompts": prompts, "cases": cases}[args.command](args)


if __name__ == "__main__":
    main()
