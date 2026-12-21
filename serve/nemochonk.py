"""Tekken v15 and the NemoChonk chat and streaming formats."""
import base64
from collections import OrderedDict
import functools
import heapq
import json
from pathlib import Path
import re
import sys
import threading

import regex

from serve.frontend import ChatTemplate, Event, ToolCall


class Tekken:
    segment_budget = 32 << 20

    def __init__(self, path):
        data = json.loads(Path(path).read_bytes())
        cfg = data["config"]
        special = data["special_tokens"]
        if (cfg["version"] != "v15" or len(special) != cfg["default_num_special_tokens"] or
                len(special) + len(data["vocab"]) != 262144):
            raise ValueError("Expected the NemoChonk Tekken v15 vocabulary")
        self.pattern = regex.compile(cfg["pattern"])
        self.special = {s["token_str"]: s["rank"] for s in special}
        self.special_re = re.compile("|".join(map(re.escape, sorted(self.special, key=len, reverse=True))))
        self.tokens = [s["token_str"] for s in special]
        self.special_ids = {"tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2}
        self.raw = [s.encode() for s in self.tokens]
        self.rank = {}
        for v in data["vocab"]:
            b = base64.b64decode(v["token_bytes"])
            self.rank[b] = len(special) + v["rank"]
            self.raw.append(b)
        self._cached = functools.lru_cache(maxsize=32768)(self._bpe)
        self._segments = OrderedDict()
        self._segment_bytes = 0
        self._segment_lock = threading.Lock()

    def _bpe(self, b):
        if b in self.rank:
            return (self.rank[b],)
        # Keep each live byte interval's neighbours. Tied ranks merge leftmost first.
        n = len(b)
        end = list(range(1, n + 1))
        prev = list(range(-1, n - 1))
        queue = []

        def consider(i):
            if i >= 0 and end[i] < n:
                j = end[i]
                rank = self.rank.get(b[i:end[j]])
                if rank is not None:
                    heapq.heappush(queue, (rank, i, j, end[j]))

        for i in range(n - 1):
            consider(i)
        while queue:
            _, i, j, k = heapq.heappop(queue)
            if end[i] != j or end[j] != k:
                continue
            end[i], end[j] = k, -1
            if k < n:
                prev[k] = i
            consider(prev[i])
            consider(i)
        return tuple(self.rank[b[i:j]] for i, j in enumerate(end) if j > 0)

    def encode_plain(self, text):
        ids = []
        for m in self.pattern.finditer(text, concurrent=False):
            word = m[0].encode()
            ids.extend(self._cached(word) if len(word) <= 256 else self._bpe(word))
        return ids

    def _segment(self, text):
        # Cache only whole plain spans between template controls. A different
        # suffix can change regex boundaries and merges within the last word.
        if not 1024 <= len(text) <= 1 << 20:
            return self.encode_plain(text)
        with self._segment_lock:
            hit = self._segments.get(text)
            if hit is not None:
                self._segments.move_to_end(text)
                return hit[0]
        ids = tuple(self.encode_plain(text))
        # IDs reference the tokenizer's existing rank values.
        size = sys.getsizeof(text) + sys.getsizeof(ids)
        with self._segment_lock:
            if size <= self.segment_budget and text not in self._segments:
                while len(self._segments) >= 64 or self._segment_bytes + size > self.segment_budget:
                    _, (_, old_size) = self._segments.popitem(last=False)
                    self._segment_bytes -= old_size
                self._segments[text] = ids, size
                self._segment_bytes += size
        return ids

    def encode(self, text, parse_special=False):
        if not parse_special:
            return self.encode_plain(text)
        ids, start = [], 0
        for match in self.special_re.finditer(text):
            ids.extend(self._segment(text[start:match.start()]))
            ids.append(self.special[match[0]])
            start = match.end()
        ids.extend(self._segment(text[start:]))
        return ids

    def token_bytes(self, i):
        return self.raw[i]

    def decode(self, ids, errors="replace"):
        return b"".join(self.raw[i] for i in ids).decode(errors=errors)


def ordered_results(messages):
    """The pinned template identifies results by position within each turn."""
    ordered = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if message.get("role") not in ("assistant", "tool", "user", "system"):
            raise ValueError("unsupported NemoChonk message role")
        if message["role"] == "tool":
            raise ValueError("tool result without a preceding call")
        ordered.append(message)
        i += 1
        calls = message.get("tool_calls")
        if not calls:
            continue
        if message["role"] != "assistant" or not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            raise ValueError("expected a list of assistant tool calls")
        start = i
        while i < len(messages) and messages[i]["role"] == "tool":
            i += 1
        results = messages[start:i]
        if len(results) != len(calls):
            raise ValueError("expected one result for each tool call")
        ids = [call.get("id") for call in calls]
        # A single anonymous pair is unambiguous in the positional format.
        result_ids = [result.get("tool_call_id") for result in results]
        if len(calls) == 1 and ids[0] is None and result_ids[0] is None:
            ordered.extend(results)
            continue
        if not all(isinstance(i, str) and i.strip() for i in ids + result_ids):
            raise ValueError("tool call IDs must be nonempty strings")
        by_id = dict(zip(result_ids, results))
        if len(set(ids)) != len(ids) or set(ids) != by_id.keys():
            raise ValueError("tool results must match distinct tool call IDs")
        ordered.extend(by_id[ident] for ident in ids)
    return ordered


def tool_names(tools):
    names = set()
    for tool in tools or ():
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("each tool must have a name without surrounding spaces")
        if name in names:
            raise ValueError("each tool must have a distinct name")
        names.add(name)
    return names


class NemoTemplate(ChatTemplate):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        effort = kwargs.get("reasoning_effort", "high")
        if kwargs.get("enable_thinking") is False or effort == "none":
            effort = None
        if effort not in (None, "low", "high", "max"):
            raise ValueError("Unsupported NemoChonk reasoning effort")
        tools = [t if "function" in t else {"type": "function", "function": t} for t in (tools or [])]
        text = self.template.render(messages=ordered_results(messages), tools=tools, bos_token="<s>", eos_token="</s>",
                                    reasoning_effort=effort)
        if add_generation_prompt and messages:
            if messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls"):
                return text.removesuffix("</s>")
            if effort is None or kwargs.get("skip_thinking"):
                text += "[THINK][/THINK]"
        return text


class NemoParser:
    """Only real control IDs can switch channels. Literal bracketed prose stays text."""
    def __init__(self, tools=(), *, stream_tools=True):
        self.allowed = tool_names(tools)
        self.stream_tools = stream_tools
        self.state = "content"
        self.call = None
        self.buf = []
        self.invalid_call = False

    def is_control(self, token):
        return ((token == 34 and self.state == "content") or
                (token == 35 and self.state == "reasoning") or
                (token == 9 and self.state != "reasoning") or
                (token == 32 and self.state == "name"))

    def feed(self, text, *, token=None, think_end=False):
        if token is None and text.startswith("[TOOL_CALLS]") and not self.buf:
            # A required or named tool is prefilled by the service.
            self.state = "name"
            name = text.removeprefix("[TOOL_CALLS]")
            if name.endswith("[ARGS]"):
                name = name.removesuffix("[ARGS]")
                self.allowed.intersection_update({name})
                self.buf.append(name)
                return self.feed("[ARGS]", token=32)
            return []
        if token == 34 and self.state == "content":
            self.state = "reasoning"
            return []
        if think_end and self.state == "reasoning":
            self.state = "content"
            return []
        if token == 9 and self.state != "reasoning":
            events = self.finish()
            self.state = "name"
            return events
        if self.state == "name" and token == 32:
            name = "".join(self.buf).strip()
            self.buf.clear()
            if name not in self.allowed:
                self.state = "discard"
                return []
            self.call = ToolCall(name, {})
            self.state = "args"
            return [Event("tool_start", call=self.call)] if self.stream_tools else []
        if not text or self.state == "discard":
            return []
        if self.state in ("name", "args"):
            self.buf.append(text)
            return [Event("tool_args", text, self.call)] if self.call and self.stream_tools else []
        return [Event(self.state, text)]

    def finish(self):
        call, raw = self.call, "".join(self.buf)
        self.call, self.buf = None, []
        if not call:
            if self.state in ("name", "discard"):
                self.invalid_call = True
            return []
        try:
            args = json.loads(raw)
            # Reject nonfinite constants, exponent overflow and lone surrogates
            # even in nested values before acknowledging a streamed call.
            json.dumps(args, allow_nan=False, ensure_ascii=False).encode()
            if not isinstance(args, dict) or not call.name:
                raise ValueError("invalid tool call")
        except (ValueError, RecursionError):
            self.invalid_call = True
            return []
        call.arguments = args
        return [Event("tool_call", call=call)]
