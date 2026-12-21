"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either template's XML form - GLM's (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`)
    or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) - never
    emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import collections
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


# ------------------------------------------------------------------------------------------------ template
class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path, bos_token: str = "", dsml41: bool = False):
        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.filters["from_json"] = json.loads           # DeepSeek V4's template parses tool-call arguments
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        # DeepSeek V4.1 writes <｜DSML｜ calls> (a space after the token); a V4.1 pack whose template spells V4's
        # <｜DSML｜tool_calls> (ISTA-DASLab's GSQ-RCO GGUFs) shows the model V4.1's spelling instead, so the model
        # sees the form it writes.  Only the template's own strings change, never a message's.
        tree = env.parse(self.source)
        self.dsml41 = dsml41 and respell_dsml41(tree)
        self.template = env.from_string(tree)
        self.bos_token = bos_token
        # DeepSeek V4 (the DSML tool-call template): thinking is the template's `thinking` (off unless asked), with
        # reasoning_effort on top.  The server's levels map to: none -> off, low / high / max -> thinking at that
        # effort (V4.1's encoder: 50 / 75 / 100); a request without a level thinks at the template's default (V4.1:
        # "high", 75).  (Until 18 Nov 2026 "low" was served at the default, 75.)
        self.dsv4 = "\uff5cDSML\uff5c" in self.source or "｜DSML｜" in self.source
        # (V4.1's template maps "low" too; V4's knows "high" and "max" only)
        self.dsv4_efforts = ("low", "high", "max") if '"low"' in self.source else ("high", "max")
        # GLM-5.x: the template knows reasoning_effort "low" and "high" only - anything else, an absent one included,
        # is "Max", its most verbose - and it always opens <think> (no enable_thinking).  The server's levels are
        # GLM's own (low / high / max, or thinking off: the think block closed the way the template writes a turn
        # without reasoning).  Another model's template gets them in its own words (Qwen: low / medium / xhigh).
        self.low_high_effort = "reasoning_effort in ['low', 'high']" in self.source

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        off = False
        if self.dsv4:
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs["thinking"] = not off and level != "none"
            kwargs["reasoning_effort"] = level if level in self.dsv4_efforts else None
            kwargs.setdefault("bos_token", self.bos_token)
            # the template reads OpenAI's form ({"type": "function", "function": {...}}); the server's are flat
            if tools:
                tools = [t if t.get("type") == "function" and "function" in t else {"type": "function", "function": t}
                         for t in tools]
        elif self.low_high_effort:
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs["reasoning_effort"] = "low" if off else level if level in ("low", "high") else "max"
        elif kwargs.get("reasoning_effort") in QWEN_EFFORT:
            kwargs["reasoning_effort"] = QWEN_EFFORT[kwargs["reasoning_effort"]]
        out = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                   **kwargs)
        if off and add_generation_prompt and out.endswith("<think>"):
            out += "</think>"
        return out


# ------------------------------------------------------------------------------------- control-token text
# A MESSAGE IS TEXT.  The prompt is one rendered string, tokenized with the vocabulary's control tokens recognised -
# the template writes them: the role markers, the end of a turn, the reasoning tags, the tool-call markup.  A tool
# result, a pasted file or a quoted answer that merely SPELLS one of them became that token too: a turn boundary in
# the middle of a file the agent had read, a closed reasoning block inside a user's question - and the image marker,
# which the model's own template refuses in text, failed the request and every later turn of its conversation.  (An
# agent working on this repository reads such files all day: serve/frontend.py itself is one.)
# So every such spelling inside a message or a tool definition is set aside before the template runs - a private
# marker takes its place - and tokenized afterwards as the characters it is (Tokenizer.encode_plain).  The template's
# own text is tokenized as before, and a prompt whose messages spell no control token is not touched at all: its ids
# are what they were, so a conversation the engine has cached is still recognised.
_PRIVATE_USE = re.compile("[-]")
_SHIELD_MEMO_MIN = 256                # a longer string that spells none is remembered (an agent re-sends its history)
_SHIELD_MEMO_CHARS = 32 << 20
_shield_memo: collections.OrderedDict = collections.OrderedDict()
_shield_memo_chars = 0
_shield_lock = threading.Lock()


def _spells_none(text: str, pattern) -> bool:
    """`text` contains none of the control-token spellings (remembered for long strings: the scan is the cost)."""
    global _shield_memo_chars
    if len(text) < _SHIELD_MEMO_MIN:
        return pattern.search(text) is None
    key = (pattern, text)
    with _shield_lock:
        if key in _shield_memo:
            _shield_memo.move_to_end(key)
            return True
    if pattern.search(text) is not None:
        return False
    with _shield_lock:
        if key not in _shield_memo:
            _shield_memo[key] = True
            _shield_memo_chars += len(text)
            while _shield_memo_chars > _SHIELD_MEMO_CHARS and len(_shield_memo) > 1:
                (_, old), _ = _shield_memo.popitem(last=False)
                _shield_memo_chars -= len(old)
    return True


def _map_text(node, fn):
    """Map all text, including keys serialized in schemas and arguments.

    Preserve the original objects when nothing changes.
    """
    if isinstance(node, str):
        return fn(node)
    if isinstance(node, list):
        new = [_map_text(x, fn) for x in node]
        return new if any(a is not b for a, b in zip(new, node)) else node
    if isinstance(node, dict):
        new = {}
        changed = False
        for key, value in node.items():
            k = fn(key) if isinstance(key, str) else key
            v = _map_text(value, fn)
            changed |= k is not key or v is not value
            new[k] = v
        return new if changed else node
    return node


class ShieldedPrompt:
    """A request's messages and tools with the control-token spellings in their text set aside (see above).
    Render `messages` / `tools` with the chat template, then `encode` the rendered prompt."""

    def __init__(self, messages, tools, tokenizer, template_source: str = ""):
        self.messages, self.tools, self.tok = messages, tools, tokenizer
        self.literals: list[str] = []
        self.marker = None
        pattern = getattr(tokenizer, "special_re", None)
        if pattern is None or not hasattr(tokenizer, "encode_plain"):
            return                                       # (a tokenizer that cannot say: the prompt as it was)
        found = []

        def look(text):
            if not _spells_none(text, pattern):
                found.append(text)
            return text
        _map_text(messages, look)
        _map_text(tools, look)
        if not found:
            return
        # A marker is <open>index<close>. Both the raw and ASCII JSON
        # spellings must be absent, including in user-supplied object keys.
        used = set()
        private_text = []

        def chars(text):
            if "\\" in text:
                text = re.sub(r"\\u([ef][0-9a-f]{3})", lambda m: chr(int(m[1], 16)), text, flags=re.IGNORECASE)
            if _PRIVATE_USE.search(text):
                private_text.append(text)
                used.update(_PRIVATE_USE.findall(text))
            return text
        _map_text(messages, chars)
        _map_text(tools, chars)
        chars(template_source)
        free = [c for c in map(chr, range(0xF8F0, 0xE0FF, -1)) if c not in used][:2]
        if len(free) == 2:
            opening, closing = free
        else:
            # A document can contain the entire private-use alphabet.
            opening, closing = "\uf8f0", "\uf8ef"
            while any(opening in t or closing in t for t in private_text):
                opening *= 2
                closing *= 2
        self._markers: dict[str, str] = {}

        def mark(match):
            literal = match[0]
            if literal not in self._markers:
                self._markers[literal] = f"{opening}{len(self.literals)}{closing}"
                self.literals.append(literal)
            return self._markers[literal]

        def shield(text):
            return text if _spells_none(text, pattern) else pattern.sub(mark, text)
        self.messages = _map_text(messages, shield)
        self.tools = _map_text(tools, shield)
        # (a template that writes a value as ASCII-only JSON has escaped the marker's characters: found as well, and
        #  the spelling goes back in the same escaped form, which is no control token's spelling either)
        esc = lambda c: re.escape(json.dumps(c)[1:-1])             # noqa: E731
        self.marker = re.compile(f"(?:{re.escape(opening)}|{esc(opening)})(\\d+)(?:{re.escape(closing)}|{esc(closing)})",
                                 re.IGNORECASE)
        self._opening = opening

    def declared_text(self, text: str) -> str:
        """Reuse the markers for text already present in the tool declarations."""
        if self.marker is None:
            return text
        return self.tok.special_re.sub(lambda m: self._markers[m[0]], text)

    def text(self, prompt: str) -> str:
        """The rendered prompt as a reader sees it: every marker replaced by the spelling it stands for."""
        if self.marker is None:
            return prompt
        return self.marker.sub(lambda m: self._spelling(m), prompt)

    def _spelling(self, match) -> str:
        literal = self.literals[int(match.group(1))]
        return literal if match.group(0).startswith(self._opening) else json.dumps(literal)[1:-1]

    def encode(self, prompt: str) -> list[int]:
        """The rendered prompt's ids: the template's text with its control tokens, a set-aside spelling as plain text."""
        if self.marker is None:
            return self.tok.encode(prompt, parse_special=True)
        ids, at = [], 0
        for match in self.marker.finditer(prompt):
            if int(match.group(1)) >= len(self.literals):
                continue                                 # (not one of ours)
            if match.start() > at:
                ids.extend(self.tok.encode(prompt[at:match.start()], parse_special=True))
            ids.extend(self.tok.encode_plain(self._spelling(match)))
            at = match.end()
        if at < len(prompt):
            ids.extend(self.tok.encode(prompt[at:], parse_special=True))
        return ids


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content, sep: str = "") -> str:
    """A message's text: a string as it is, a list's text parts joined by `sep`."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return sep.join(part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") in
                    ("text", "input_text", None))


# DeepSeek V4.1's own encoder (encoding/encoding.py of deepseek-ai/DeepSeek-V4.1-Flash-1017) is what the model was
# trained behind, and the pack's template follows it.  Three things it does that the other templates' requests do
# not need, and that the adapters below keep for it (dsv4=True; until round 15 they were lost on the way to the
# template, so the prompt differed from DeepSeek's for these requests):
#   - the parts of one message are separated by a blank line (an agent's prompt and the reminder it appends, a
#     system prompt sent in two parts) - they used to be glued together;
#   - a system message after the first stays one (<｜System｜> in place) - it used to become user text;
#   - a tool result carries its call's id, and parallel results are put in the order of their calls.
DSV4_PART_SEP = "\n\n"


IMAGE_PARTS = ("image_url", "input_image", "image")

# Thinking levels: GLM-5.x's own - Off, Low, High and Max (its template's default, the most thorough).  Clients spell
# them many ways and everything maps onto those four: OpenAI's "medium" (GLM has none) is High, "xhigh" is Max.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words


def effort_level(value) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max); None when none is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    return (EFFORT[key] or "none") if key in EFFORT else None


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, high or max")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content, sep: str = ""):
    """Message content for the template: a string when there is no image (its text parts joined by `sep`), otherwise
    the template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content, sep)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# DeepSeek V4.1 reads a picture as a block of rows in the prompt (serve/vision.py), where DeepSeek's encoding.py
# writes one <｜deepseek_image｜> marker - a message with pictures joins its text parts and markers with a blank line.
# The GGUF templates (ISTA's, unsloth's) print a message's content as it is, so a list content becomes that text first,
# with a sentinel for each picture; the server splits the rendered prompt at the sentinels and puts each picture's
# block there (Service.prepare).  A "<｜deepseek_image｜>" a client typed stays text (ShieldedPrompt).
IMAGE_ROLES = ("user", "tool")   # the messages a picture may come in (a tool's: a screenshot it took)


def images_as_text(messages: list[dict], template_source: str = "") -> tuple[list[dict], list[str], str | None]:
    """-> (messages with every list content as one string, the pictures' sources in prompt order, the sentinel).
    The sentinel is private-use text found nowhere in the request or the template, so the rendered prompt splits at
    it and nowhere else.  (messages, [], None) when no message has a picture."""
    if not any(_has_image(m.get("content")) for m in messages):
        return messages, [], None
    used = set(_PRIVATE_USE.findall(template_source))

    def chars(text):
        used.update(_PRIVATE_USE.findall(text))
        return text
    # (every text of the request but the pictures' data: base64 has no private-use character, and an agent's
    #  conversation sends hundreds of MB of it again with each turn)
    for m in messages:
        for key, value in m.items():
            if key == "content" and isinstance(value, list):
                _map_text([p for p in value if not (isinstance(p, dict) and p.get("type") in IMAGE_PARTS)], chars)
            else:
                _map_text(value, chars)
    # (U+E000-E0FF: below the range ShieldedPrompt takes its markers from)
    free = next((c for c in map(chr, range(0xE000, 0xE100)) if c not in used), None)
    if free is None:
        raise ValueError("the request uses every private-use character a picture's place could be marked with")
    sentinel = f"{free}image{free}"
    out, sources = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            if _has_image(content) and m.get("role") not in IMAGE_ROLES:
                raise ValueError(f"pictures are read in user and tool messages, not in {m.get('role')!r} ones")
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in IMAGE_PARTS:
                    # (the template form - {"type": "image", "source": <string>} - or a client's part as it came)
                    source = part.get("source")
                    sources.append(source if part.get("type") == "image" and isinstance(source, str)
                                   else _image_source(part))
                    parts.append(sentinel)
                elif "text" in part:
                    parts.append(part.get("text") or "")
            m = dict(m, content="\n\n".join(parts))
        out.append(m)
    return out, sources, sentinel


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _tool_id(dest, key, value, *, nemo):
    # Dropping malformed IDs on both sides would turn a mismatched call
    # and result into an apparently valid anonymous pair.
    if nemo and value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("tool call IDs must be nonempty strings")
    if isinstance(value, str) and value:
        dest[key] = value


def _history_call(name, arguments, *, nemo):
    if nemo:
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("tool calls require a nonempty name without surrounding spaces")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a JSON object")
        json.dumps(arguments, allow_nan=False, ensure_ascii=False).encode()
    return {"function": {"name": name, "arguments": arguments or {}}}


def openai_to_messages(req: dict, dsv4: bool = False, *, nemo: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  dsv4 (ChatTemplate.dsv4):
    the request is for DeepSeek V4's template, which gets what its encoder reads (DSV4_PART_SEP above)."""
    sep = DSV4_PART_SEP if dsv4 else ""
    messages = []
    for m in req.get("messages", []):
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        content = m.get("content")
        out = {"role": role, "content": (_parts_of(content, sep) if role in ("user", "tool", "assistant")
                                         else _text_of(content, sep))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if (dsv4 or nemo) and role == "tool":
            _tool_id(out, "tool_call_id", m.get("tool_call_id"), nemo=nemo)
        if m.get("tool_calls"):
            if nemo and (role != "assistant" or not isinstance(m["tool_calls"], list)):
                raise ValueError("tool_calls must be a list on an assistant message")
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c) if isinstance(c, dict) else None
                if not isinstance(fn, dict):
                    raise ValueError("expected a tool call object")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                calls.append(_history_call(fn.get("name"), args, nemo=nemo))
                if dsv4 or nemo:
                    _tool_id(calls[-1], "id", c.get("id"), nemo=nemo)
            out["tool_calls"] = calls
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = [t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
             for t in req.get("tools") or []] or None
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    effort = req.get("reasoning_effort")
    kwargs.update(effort_kwargs(reasoning.get("effort") if effort in (None, "") else effort))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790)
    if (tools or nemo) and tc == "required":
        kwargs["_force_tool"] = ""
    elif (tools or nemo) and isinstance(tc, dict) and tc.get("type") == "function":
        fn = tc.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if nemo and (not isinstance(name, str) or not name):
            raise ValueError("tool_choice requires a function name")
        if name:
            kwargs["_force_tool"] = name
    return (messages if dsv4 else _late_system_to_user(messages)), tools, kwargs


def anthropic_to_messages(req: dict, dsv4: bool = False, *, nemo: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  dsv4: as openai_to_messages."""
    sep = DSV4_PART_SEP if dsv4 else ""
    messages = []
    system = req.get("system")
    if system:
        messages.append({"role": "system", "content": _text_of(system, sep)})
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        # (a user message's text and pictures in order - its tool results go first, as their own messages)
        text, reasoning, calls, parts = [], [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append({"type": "text", "text": block.get("text", "")})
            elif kind == "image" and m.get("role") == "user":
                parts.append({"type": "image", "source": _image_source(block)})
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                if nemo and m["role"] != "assistant":
                    raise ValueError("tool_use requires an assistant message")
                calls.append(_history_call(block.get("name"), block.get("input"), nemo=nemo))
                if dsv4 or nemo:
                    _tool_id(calls[-1], "id", block.get("id"), nemo=nemo)
            elif kind == "tool_result":   # (its pictures too: a screenshot a tool took)
                if nemo and m["role"] != "user":
                    raise ValueError("tool_result requires a user message")
                messages.append({"role": "tool", "content": _parts_of(block.get("content"), sep)})
                if dsv4 or nemo:
                    _tool_id(messages[-1], "tool_call_id", block.get("tool_use_id"), nemo=nemo)
        pictures = any(p["type"] == "image" for p in parts)
        if text or calls or reasoning or pictures:
            out = {"role": m["role"], "content": parts if pictures else sep.join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in req.get("tools") or []] or None
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    if (tools or nemo) and tc.get("type") == "any":
        kwargs["_force_tool"] = ""
    elif (tools or nemo) and tc.get("type") == "tool":
        if nemo and (not isinstance(tc.get("name"), str) or not tc["name"]):
            raise ValueError("tool_choice requires a tool name")
        if tc.get("name"):
            kwargs["_force_tool"] = tc["name"]
    return (messages if dsv4 else _late_system_to_user(messages)), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # GLM's form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"
# DeepSeek V4's DSML form: one block holds every call of the turn -
#   <｜DSML｜tool_calls>
#   <｜DSML｜invoke name="NAME">
#   <｜DSML｜parameter name="P" string="true|false">VALUE</｜DSML｜parameter>
#   </｜DSML｜invoke>
#   </｜DSML｜tool_calls>
# string="true" values are written as they are, the others as JSON (the chat template's own encoding).
DSML_CALLS, DSML_CALLS_END = "<\uff5cDSML\uff5ctool_calls>", "</\uff5cDSML\uff5ctool_calls>"
# DeepSeek V4.1 writes a space after the DSML token and `calls` for the block (<｜DSML｜ calls>, <｜DSML｜ invoke ...>,
# <｜DSML｜ parameter ...>), whatever spelling the pack's template shows; both are read.
DSML41_CALLS, DSML41_CALLS_END = "<\uff5cDSML\uff5c calls>", "</\uff5cDSML\uff5c calls>"
DSML_ENDS = {DSML_CALLS: DSML_CALLS_END, DSML41_CALLS: DSML41_CALLS_END}


def _dsml41_text(text: str, after_token: bool = False) -> str:
    """V4's DSML tags in a string -> V4.1's spelling; after_token: the string follows the token itself."""
    import re
    head = "^" if after_token else "(?<=\uff5cDSML\uff5c)"
    text = re.sub(head + "tool_calls>", " calls>", text)
    return re.sub(head + r"(invoke|parameter)\b", r" \1", text)


def respell_dsml41(tree) -> bool:
    """Respell a parsed chat template's DSML tags in V4.1's form, in place: the string constants that hold the token
    and the ones that follow a variable assigned the token (`'<' + dsml_token + 'invoke name="'`).  True when one
    changed.  Messages are values, not constants, so a message's text is never touched."""
    from jinja2 import nodes
    from collections import Counter
    sets = Counter(a.target.name for a in tree.find_all(nodes.Assign) if isinstance(a.target, nodes.Name)
                   and isinstance(a.node, nodes.Const) and a.node.value == "\uff5cDSML\uff5c")
    stores = Counter(n.name for n in tree.find_all(nodes.Name) if n.ctx in ("store", "param"))
    names = {k for k, c in sets.items() if stores[k] == c}     # never given another value (a loop, a macro, a set)

    def token(n) -> bool:                               # the expression ends with the token variable
        while isinstance(n, (nodes.Add, nodes.Concat, nodes.Filter)):
            n = n.right if isinstance(n, nodes.Add) else n.nodes[-1] if isinstance(n, nodes.Concat) else n.node
        return isinstance(n, nodes.Name) and n.name in names

    def consts(n):                                      # a constant, or the constants of a conditional's branches
        if isinstance(n, nodes.Const):
            yield n
        elif isinstance(n, nodes.CondExpr):
            yield from consts(n.expr1)
            if n.expr2 is not None:
                yield from consts(n.expr2)

    changed = False

    def fix(n, after_token: bool) -> None:
        nonlocal changed
        attr = "data" if isinstance(n, nodes.TemplateData) else "value"
        old = getattr(n, attr)
        if isinstance(old, str):
            new = _dsml41_text(old, after_token)
            if new != old:
                setattr(n, attr, new)
                changed = True

    for n in tree.find_all((nodes.Const, nodes.TemplateData)):
        fix(n, False)
    for n in tree.find_all(nodes.Add):
        if token(n.left):
            for c in consts(n.right):
                fix(c, True)
    for n in tree.find_all(nodes.Concat):
        for a, b in zip(n.nodes, n.nodes[1:]):
            if token(a):
                for c in consts(b):
                    fix(c, True)
    return changed


# A PARAMETER'S VALUE IS TEXT, AND THE TEXT MAY SPELL THE MARKUP.  An agent that edits this very parser, its tests or
# a document about tool calls writes `</\uff5cDSML\uff5c parameter>` and whole call blocks inside a `content` argument.  Taking
# the first closing tag as the value's end cut such a call there, and the rest of it reached the client as text.  So:
#   * inside a value, a parameter that OPENS is matched with the closing tag that follows it (a quoted element is
#     whole: it does not end the value it is quoted in);
#   * a closing tag ends the value only where the block's structure can go on from it - the next parameter, the
#     invoke's end, or the end of what was written;
#   * and a call block ends only at an end tag that is not inside a parameter's value (_dsml_inside_value).
_DSML = "\uff5cDSML\uff5c"
_INVOKE_OPEN = re.compile(r'<' + _DSML + r'\s*invoke\s+name="([^"]*)"\s*>')
_INVOKE_CLOSE = re.compile(r'</' + _DSML + r'\s*invoke>')
_PARAM_OPEN = re.compile(r'\s*<' + _DSML + r'\s*parameter\s+name="([^"]*)"(?:\s+string="(true|false)")?\s*>')
_PARAM_TAG = re.compile(r'<' + _DSML + r'\s*parameter\s+name="[^"]*"(?:\s+string="(?:true|false)")?\s*>|</' + _DSML +
                        r'\s*parameter>')
_AFTER_PARAM = re.compile(r'\s*(?:<' + _DSML + r'\s*parameter\s|</' + _DSML + r'\s*invoke>|\Z)')


def _dsml_value_end(body: str, at: int, strict: bool = False):
    """The value that starts at `at`: (where it ends, where its closing tag ends).  None: not closed in `body`.
    strict: only an end the rules above give; else, for a body that follows none of them, the first closing tag the
    structure can go on from, then the first closing tag at all (what the parser did before)."""
    depth, first, structural = 0, None, None
    for m in _PARAM_TAG.finditer(body, at):
        if not m.group(0).startswith("</"):
            depth += 1
            continue
        fits = _AFTER_PARAM.match(body, m.end()) is not None
        first = first or m
        structural = structural or (m if fits else None)
        if depth > 0:
            depth -= 1
        elif fits:
            return m.start(), m.end()
    m = None if strict else structural or first
    return (m.start(), m.end()) if m else None


def _dsml_inside_value(body: str) -> bool:
    """`body` - a call block as far as it has been written - ends inside a parameter's value: an end tag found
    right after it is part of that value, not the block's end."""
    at = 0
    while True:
        m = _INVOKE_OPEN.search(body, at)
        if m is None:
            return False
        at = m.end()
        while True:
            pm = _PARAM_OPEN.match(body, at)
            if pm is None:
                break
            end = _dsml_value_end(body, pm.end(), strict=True)
            if end is None:
                return True
            at = end[1]
        cm = _INVOKE_CLOSE.search(body, at)
        if cm is None:
            return False
        at = cm.end()


def parse_dsml_calls(body: str) -> list[ToolCall]:
    """The body of a DSML tool_calls block -> its calls, in order."""
    calls, at = [], 0
    while True:
        m = _INVOKE_OPEN.search(body, at)
        if m is None:
            break
        at, args, closed = m.end(), {}, False
        while True:
            pm = _PARAM_OPEN.match(body, at)
            if pm is None:
                # (text between the parameters that is none: skipped up to the next one this invoke still holds)
                cm, nxt = _INVOKE_CLOSE.search(body, at), _PARAM_OPEN.search(body, at)
                if nxt is None or (cm is not None and cm.start() < nxt.start()):
                    closed, at = cm is not None, cm.end() if cm is not None else len(body)
                    break
                pm = nxt
            end = _dsml_value_end(body, pm.end())
            if end is None:                             # (a parameter never closed: the invoke is not a call)
                at = len(body)
                break
            value = body[pm.end():end[0]]
            if pm.group(2) == "true":
                args[pm.group(1)] = value
            else:
                try:
                    args[pm.group(1)] = json.loads(value)
                except ValueError:
                    args[pm.group(1)] = value
            at = end[1]
        if closed:
            calls.append(ToolCall(name=m.group(1), arguments=args))
    if not calls:
        raise ValueError("malformed DSML tool calls: " + body[:80])
    return calls


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays), else as written."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def call_name(body: str) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0]
    return body.split("<", 1)[0].strip()


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """A call body -> ToolCall, in GLM's form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what GLM-5.x
    writes: issue #5) or Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans)."""
    body = body.strip()
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    if not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise ValueError("malformed tool call: " + body[:80])
        args = {}
        while ARG_KEY in rest:
            rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
            end = rest.find(ARG_KEY_END)
            if end < 0:
                raise ValueError("malformed tool call: " + body[:80])
            key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
            v0 = rest.find(ARG_VAL)
            if v0 < 0 or rest[:v0].strip():
                raise ValueError("malformed tool call: " + body[:80])
            rest = rest[v0 + len(ARG_VAL):]
            end = rest.find(ARG_VAL_END)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
            args[key] = _arg_value(value, (props.get(key) or {}).get("type"))
        return ToolCall(name=name, arguments=args)
    if ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len(FUNC_START):body.index(">")]
    rest = body[body.index(">") + 1:]
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        close = rest.find(">")
        if close < 0 or "<" in rest[:close]:   # an unclosed <parameter= tag: malformed like the other cases
            raise ValueError("malformed tool call: " + body[:80])
        pname = rest[:close]
        rest = rest[close + 1:]
        end = rest.find("</parameter>")
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len("</parameter>"):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        declared = (props.get(pname) or {}).get("type")
        if declared == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    return ToolCall(name=name, arguments=args)


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 think_token: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.dsml_tag = DSML_CALLS                      # the block opening seen last (V4 or V4.1 spelling)
        # think_token: the model ends its reasoning with a SPECIAL token the caller reports (feed(..., think_end=True));
        # the text "</think>" inside the reasoning is then the model writing about the tag (DeepSeek V4.1 explaining
        # a chat template), not the end of it
        self.think_token = think_token
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # the answer text that has gone out, followed to tell a call from a quoted one (Strata #1058): the open code
        # fence, the current line, and the backticks of the current paragraph
        self.fence, self.line, self.ticks = "", "", 0
        # characters looked at for an end tag or a streamed value, in all: a test hook - a long tool argument fed in
        # small pieces must cost about its length, not its length times the pieces (Maya #626's idea: each new piece
        # searched the whole call again, and a Write of a 100 KB file took minutes of CPU on the way out)
        self.scanned = 0
        self._reset_scan()
        self._reset_body()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def _reset_body(self):
        """The body of the call being read (the text after <tool_call> or a DSML opening) is kept as pieces, not grown
        as one string, and its end tag is looked for in each new piece plus the tail that a tag split across pieces
        needs - the whole body is joined once, when the end is there."""
        self.body: list[str] = []    # the pieces
        self.blen = 0                # their length
        self.win = ""                # the body's tail not yet known to be free of the end tag
        self.seen = 0                # where `win` starts in the body
        self.bend = -1               # where the end tag starts in the body; -1: not there yet

    def _body_end(self) -> str:
        return DSML_ENDS[self.dsml_tag] if self.state == "dsml" else CALL_END

    def _body_push(self, text: str) -> None:
        """A piece of the call body (see _reset_body).  With stream_tools the scanner gets it too."""
        self.body.append(text)
        self.blen += len(text)
        if self.stream_tools and self.state == "call":
            self.srest += text
        if self.bend >= 0 or not text:
            return
        end = self._body_end()
        self.win += text
        self.scanned += len(self.win)
        while True:
            k = self.win.find(end)
            if k < 0:
                break
            at = self.seen + k
            if self.state == "dsml" and _dsml_inside_value("".join(self.body)[:at]):
                # the end tag's text inside a parameter's value (a file that quotes a call block): not the end
                self.seen, self.win = at + len(end), self.win[k + len(end):]
                continue
            self.bend = at
            return
        keep = len(end) - 1          # a suffix this long may be the start of the end tag
        if len(self.win) > keep:
            self.seen += len(self.win) - keep
            self.win = self.win[-keep:]

    def _body_take(self) -> tuple[str, str]:
        """(the body before its end tag, the text after the tag); the body is forgotten."""
        whole = "".join(self.body)
        body, rest = whole[:self.bend], whole[self.bend + len(self._body_end()):]
        self._reset_body()
        return body, rest

    def _body_text(self) -> str:
        return "".join(self.body)

    def _reset_scan(self):
        self.srest = ""              # the call body not yet consumed by the scanner (only the body: never past its end)
        self.sraw = 0                # how far `srest` was searched for the end of a raw value
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.arg_key_form = False    # the call is in GLM's form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.vend = "</parameter>"   # what ends the value being streamed

    def _start_call(self, name: str, out: list, args) -> None:
        self.scall = ToolCall(name=name, arguments={})
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body (see stream_tools): self.srest holds what the scanner has not
        consumed yet, so each piece is looked at about once however many pieces the call comes in."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))

        def take(n):
            self.srest = self.srest[n:]
        while True:
            rest = self.srest
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    if b < 0:
                        return out
                    self._start_call(rest[a + len(FUNC_START):b], out, args)
                    take(b + 1)
                    self.ss = "between"
                else:
                    # GLM: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    take(b)
                    self.arg_key_form, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.arg_key_form:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = stripped[len(ARG_KEY):k1].strip()
                args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                self.sfirst = False
                take((len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL))
                if self.sdeclared.get(pname) == "string":
                    args('"')
                    self.ss, self.sval_started = "str", True     # GLM's values are written as they are
                else:
                    self.ss, self.sraw = "raw", 0
            elif self.ss == "between":
                stripped = rest.lstrip()
                take(len(rest) - len(stripped))
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    take(b + 1)
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss, self.sraw = "raw", 0
                elif stripped.startswith("</function>"):
                    args("}")
                    take(len("</function>"))
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        take(1)
                        rest = rest[1:]
                    self.sval_started = True
                self.scanned += len(rest)
                end = rest.find(self.vend)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n") and not self.arg_key_form:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    take(end + len(self.vend))
                    self.ss = "between"
                    continue
                safe = len(rest) - self._hold(rest, (self.vend,))
                if safe > 0 and rest[safe - 1] == "\n" and not self.arg_key_form:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    take(safe)         # (what stays is at most the tag's length: the next piece is searched with it)
                return out
            elif self.ss == "raw":
                # a value of another type goes out whole, once complete: searched from where the last look ended
                self.scanned += len(rest) - self.sraw
                end = rest.find(self.vend, self.sraw)
                if end < 0:
                    self.sraw = max(0, len(rest) - len(self.vend) + 1)
                    return out
                value = rest[:end]
                if not self.arg_key_form:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                args(json.dumps(v, ensure_ascii=False))
                take(end + len(self.vend))
                self.ss, self.sraw = "between", 0
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.srest.strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def feed(self, delta: str, think_end: bool = False) -> list[Event]:
        if self.state in ("call", "dsml"):
            self._body_push(delta)       # (the text before a call is short: it goes out as it comes; a call's body is not)
        else:
            self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" and self.think_token:
                if not think_end:   # (no tag to hold back: the end comes as its own token)
                    if self.buf:
                        out.append(Event("reasoning", self.buf))
                        self.buf = ""
                    return out
                i = self.buf.rfind(THINK_END)   # the special token's text ends this delta
                if i < 0:
                    i = len(self.buf)
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):] if self.buf[i:].startswith(THINK_END) else ""
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
                think_end = False
            elif self.state == "reasoning":
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                hits = [(d, t) for t in DSML_ENDS for d in (self.buf.find(t),) if d >= 0]
                d, dtag = min(hits) if hits else (-1, DSML_CALLS)
                dsml = d >= 0 and (i < 0 or d < i)
                if dsml:
                    i = d
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START, DSML_CALLS, DSML41_CALLS))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # Strata #1058: a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                tag = dtag if dsml else CALL_START
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(tag)])))
                    self.buf = self.buf[i + len(tag):]
                    continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.state = "dsml" if dsml else "call"
                self.dsml_tag = dtag
                rest, self.buf = self.buf[i + len(tag):], ""
                self._body_push(rest)
            elif self.state == "dsml":
                if self.bend < 0:
                    return out
                body, self.buf = self._body_take()
                try:
                    calls = parse_dsml_calls(body)
                except ValueError:                  # a malformed block is returned as text, never a failed request
                    calls = None
                    out.append(Event("content", self._track(self.dsml_tag + body)))
                for call in calls or []:
                    out.append(Event("tool_call", call=call))
                self.state, self.lead = "content", True
            else:
                i = self.bend
                if self.stream_tools:
                    if i >= 0:                    # scan only the body: the scanner never sees past its end tag
                        over = self.blen - i
                        self.srest = self.srest[:len(self.srest) - over] if len(self.srest) >= over else ""
                        out += self._scan()
                        out += self._close_scan()
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body, self.buf = self._body_take()
                try:
                    call = parse_tool_call(body, self.schemas.get(call_name(body)))
                except ValueError:                  # a malformed call is returned as text, never a failed request
                    call = None
                if call is None and self.scall is None:
                    out.append(Event("content", self._track(CALL_START + body)))
                elif call is None:                  # already announced while streaming: close it as scanned
                    out.append(Event("tool_call", call=self.scall))
                else:
                    if self.scall is not None:
                        call.id = self.scall.id
                    out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        out = []
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            out += self._close_scan()
            out.append(Event("tool_call", call=self.scall))
            self._reset_body()
            self._reset_scan()
            return out
        if self.state == "dsml":
            # A block that never ended as its end tags were read: a value that quotes an OPENING parameter tag
            # without its closing one makes every later closing tag look quoted too. The whole text is here now, so
            # the block is read up to the last end tag it holds - its calls, if that is a block of calls.
            body, end = self._body_text(), self._body_end()
            k = body.rfind(end)
            if k >= 0:
                try:
                    calls = parse_dsml_calls(body[:k])
                except ValueError:
                    calls = []
                if calls:
                    out += [Event("tool_call", call=call) for call in calls]
                    rest = body[k + len(end):].lstrip("\n")
                    if rest:
                        out.append(Event("content", rest))
                    self._reset_body()
                    self.state, self.buf = "content", ""
                    return out
        body = self._body_text() if self.state in ("call", "dsml") else self.buf
        if body or self.state == "dsml":               # (a block that ended at its opening tag stays text too)
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = CALL_START + body if self.state == "call" else self.dsml_tag + body if self.state == "dsml" else body
            out.append(Event(kind, text))
            self.buf = ""
            self._reset_body()
        return out
