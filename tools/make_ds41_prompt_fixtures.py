#!/usr/bin/env python3
"""The prompts DeepSeek's own encoder writes for the requests agents send -> serve/fixtures/ds41_prompts.json.

serve/test_tools.py (DeepSeekPrompts) holds Mantic's request adapters and a pack's chat template to that file: the
model must read the prompt it was trained behind, whatever the client's way of sending a conversation.

The encoder is encoding/encoding.py of deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT). It is not part of this repository:

    .venv/bin/python tools/make_ds41_prompt_fixtures.py --encoding <path>/encoding.py

A request reaches it as DeepSeek's serving gives it one: the messages as they came (a developer message is a system
message), the tools on the first system message (an empty one when the request has none), thinking mode at the
request's effort unless that is none.  A picture is the encoder's own marker in the prompt.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (a 1x1 PNG: the encoder never opens it)
PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5E"
       "rkJggg==")
TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command.", "parameters": {
        "type": "object", "properties": {"command": {"type": "string", "description": "The command"},
                                         "timeout": {"type": "number"}, "description": {"type": "string"}},
        "required": ["command"], "additionalProperties": False,
        "$schema": "http://json-schema.org/draft-07/schema#"}}},
    {"type": "function", "function": {"name": "write", "description": "Write a file.", "parameters": {
        "type": "object", "properties": {"filePath": {"type": "string"}, "content": {"type": "string"}},
        "required": ["filePath", "content"]}}},
    {"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {
        "type": "object", "properties": {"filePath": {"type": "string"}}, "required": ["filePath"]}}},
]
# the server's names for a client's effort (serve/frontend.py EFFORT) in the encoder's: None = thinking off
EFFORT = {"none": None, "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


def call(ident, name, arguments):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def picture():
    return {"type": "image_url", "image_url": {"url": PNG}}


def text(value):
    return {"type": "text", "text": value}


AGENT = [
    {"role": "system", "content": "You are opencode, an interactive CLI agent.\nBe concise."},
    {"role": "user", "content": [text("Build a three.js page.")]},
    {"role": "assistant", "content": "", "reasoning_content": "Plan: look at the folder first.",
     "tool_calls": [call("call_a1", "bash", {"command": "ls -la", "description": "List files"})]},
    {"role": "tool", "tool_call_id": "call_a1", "content": "total 0\n"},
    {"role": "assistant", "content": "I will write the file now.",
     "reasoning_content": "Empty folder. Write index.html, then check it.",
     "tool_calls": [call("call_b1", "write", {"filePath": "/tmp/x/index.html",
                                              "content": "<html>\n<body>hi</body>\n</html>"}),
                    call("call_b2", "bash", {"command": "wc -c index.html", "timeout": 5000})]},
    {"role": "tool", "tool_call_id": "call_b1", "content": "Wrote file successfully."},
    {"role": "tool", "tool_call_id": "call_b2", "content": [text("31 index.html")]},
    {"role": "assistant", "content": "Done. The page is written.", "reasoning_content": "Both calls worked."},
    {"role": "user", "content": "Now make the tower taller."},
    {"role": "assistant", "content": "", "reasoning_content": "Read the file again.",
     "tool_calls": [call("call_c1", "read", {"filePath": "/tmp/x/index.html"})]},
    {"role": "tool", "tool_call_id": "call_c1", "content": "<html>\n<body>hi</body>\n</html>"},
]
CASES = {
    # one system message, every result in its call's order: these prompts were DeepSeek's before round 15 too
    "agent-in-order": {"messages": AGENT, "tools": TOOLS, "reasoning_effort": "max"},
    "agent-default-effort": {"messages": AGENT, "tools": TOOLS},
    "agent-low": {"messages": AGENT[:2], "tools": TOOLS, "reasoning_effort": "low"},
    "agent-thinking-off": {"messages": AGENT[:9], "tools": TOOLS, "reasoning_effort": "none"},
    "chat-without-tools": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                                        {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."},
                                        {"role": "user", "content": "Bye"}]},
    # a message in parts: a blank line between them
    "system-in-parts": {"messages": [{"role": "system", "content": [text("You are opencode."), text("Env: /tmp/x")]}]
                        + AGENT[1:], "tools": TOOLS, "reasoning_effort": "max"},
    "user-in-parts": {"messages": [AGENT[0], {"role": "user", "content": [
        text("Build a page."), text("<system-reminder>Plan first.</system-reminder>")]}],
        "tools": TOOLS, "reasoning_effort": "max"},
    "tool-result-in-parts": {"messages": AGENT[:3] + [{"role": "tool", "tool_call_id": "call_a1",
                                                       "content": [text("total 0"), text("(exit 0)")]}],
                             "tools": TOOLS},
    # a system message after the first stays a system message
    "two-system-messages": {"messages": [AGENT[0], {"role": "system", "content": "Environment:\n  cwd /tmp/x"}]
                            + AGENT[1:], "tools": TOOLS, "reasoning_effort": "max"},
    "late-system": {"messages": AGENT + [{"role": "system", "content": "Reminder: be brief."},
                                         {"role": "user", "content": "go on"}], "tools": TOOLS},
    "late-system-last": {"messages": AGENT[:9] + [{"role": "system", "content": "The user is away. Continue."}],
                         "tools": TOOLS},
    "late-developer": {"messages": AGENT[:2] + [{"role": "developer", "content": "Use tabs."},
                                                {"role": "user", "content": "ok?"}], "tools": TOOLS},
    # parallel results in another order than their calls
    "results-out-of-order": {"messages": AGENT[:5] + [AGENT[6], AGENT[5]] + AGENT[7:], "tools": TOOLS,
                             "reasoning_effort": "max"},
    # pictures: a user's, a tool's (a screenshot), and the user message agents send a tool's pictures in
    "user-picture": {"messages": [AGENT[0], {"role": "user", "content": [text("What is this?"), picture()]}],
                     "tools": TOOLS},
    "tool-picture": {"messages": AGENT[:3] + [{"role": "tool", "tool_call_id": "call_a1",
                                               "content": [text("screenshot:"), picture()]}], "tools": TOOLS},
    "tool-then-picture-message": {"messages": AGENT[:4] + [{"role": "user", "content": [
        text("Attached media from tool result:"), picture()]}], "tools": TOOLS},
}


def reference_prompt(encoder, request):
    messages = copy.deepcopy(request["messages"])
    for message in messages:
        if message.get("role") == "developer":
            message["role"] = "system"
    if request.get("tools"):
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = copy.deepcopy(request["tools"])
    effort = EFFORT[request["reasoning_effort"]] if "reasoning_effort" in request else "high"
    return encoder.encode_messages(messages, thinking_mode="thinking" if effort else "chat",
                                   reasoning_effort=effort)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoding", type=Path, required=True, help="DeepSeek-V4.1-Flash-1017's encoding/encoding.py")
    p.add_argument("--out", type=Path, default=ROOT / "serve/fixtures/ds41_prompts.json")
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("ds41_reference_encoding", a.encoding)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    cases = [{"name": name, "request": request, "prompt": reference_prompt(encoder, request)}
             for name, request in CASES.items()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "about": "Prompts written by DeepSeek's encoder (deepseek-ai/DeepSeek-V4.1-Flash-1017, encoding/encoding.py, "
                 "MIT) for the requests of tools/make_ds41_prompt_fixtures.py, which wrote this file.",
        "encoding_sha256": hashlib.sha256(a.encoding.read_bytes()).hexdigest(),
        "cases": cases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cases)} prompts -> {a.out}")


if __name__ == "__main__":
    main()
