#!/usr/bin/env python3
"""Check a running DS4.1 HTTP boundary; never start, stop, or reconfigure services.

Only short prompts are generated. This checks advertised context and admission,
not long-context numerical correctness. Credentials are read from an environment
variable; response bodies, headers, and credentials are never written to reports.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

MAX_BODY = 2 * 1024 * 1024
QUESTION = "What is 6 * 7? Reply with exactly 42 and no other text."
PATHS = {"openai": "/v1/chat/completions", "anthropic": "/v1/messages"}
HEALTH_PATHS = ("/health", "/health/readiness")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # never forward credentials to a redirected origin


def normalize_base(value):
    if any(ord(character) <= 32 or ord(character) == 127 for character in value):
        raise ValueError("base URL cannot contain whitespace or control characters")
    parts = urllib.parse.urlsplit(value)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or
            parts.username is not None or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("base URL must be HTTP(S), without credentials, query, or fragment")
    _ = parts.port  # reject malformed/out-of-range ports
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


@dataclass
class Reply:
    status: int | None
    body: object
    elapsed_s: float
    error: str | None = None
    ttft_s: float | None = None
    stream_done: bool | None = None
    request_id: str | None = None
    cancelled: bool = False


class Client:
    def __init__(self, base_url, key="", timeout=180, server_timings=False):
        self.base = normalize_base(base_url)
        self.key, self.timeout, self.server_timings = key, timeout, server_timings

    def request(self, path, payload=None, stream=False, cancel_after_content=False):
        started = time.monotonic()
        request_id = uuid.uuid4().hex
        headers = {"Accept": "application/json", "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        if self.server_timings and payload is not None:
            headers.update({"X-Abyss-Timings": "1", "X-Abyss-Request-ID": request_id})
        if self.key:
            headers.update({"Authorization": "Bearer " + self.key, "x-api-key": self.key})
        req = urllib.request.Request(self.base + path, headers=headers,
                                     data=json.dumps(payload).encode() if payload is not None else None)
        status = None
        try:
            opener = urllib.request.build_opener(NoRedirect())
            try:
                response = opener.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as failure:
                response = failure
            with response:
                status = response.status
                if stream and status == 200:
                    body, first, done, cancelled = self._stream(response, started, path.endswith("/messages"), cancel_after_content)
                    return Reply(status, body, time.monotonic() - started, ttft_s=first, stream_done=done,
                                 request_id=request_id, cancelled=cancelled,
                                 error=None if done or cancelled else "incomplete_stream")
                raw = response.read(MAX_BODY + 1)
                if len(raw) > MAX_BODY:
                    raise ValueError("response too large")
                body = json.loads(raw)
            return Reply(status, body, time.monotonic() - started, request_id=request_id)
        except Exception as failure:
            # Exception strings can contain a URL, server response, or credential.
            return Reply(status, None, time.monotonic() - started, error=type(failure).__name__, request_id=request_id)

    def _stream(self, response, started, anthropic=False, cancel_after_content=False):
        text, data, usage, model, first, size, finish, timings = [], [], {}, None, None, 0, None, None
        done = cancelled = False
        while True:
            raw = response.readline(MAX_BODY + 1 - size)
            size += len(raw)
            if size >= MAX_BODY or time.monotonic() - started > self.timeout:
                raise ValueError("stream limit")
            if not raw:
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            if line or not data:
                continue
            event = "\n".join(data)
            data.clear()
            if event == "[DONE]":
                done = not anthropic
                break
            item = json.loads(event)
            if not isinstance(item, dict) or "error" in item:
                raise ValueError("invalid stream event")
            content = None
            if anthropic:
                kind = item.get("type")
                if kind == "message_start":
                    message = item["message"]
                    model = message.get("model")
                    usage.update(message.get("usage") or {})
                elif kind == "content_block_delta" and item.get("delta", {}).get("type") == "text_delta":
                    content = item["delta"].get("text")
                elif kind == "message_delta":
                    finish = item.get("delta", {}).get("stop_reason") or finish
                    usage.update(item.get("usage") or {})
                elif kind == "message_stop":
                    done = True
                    break
            else:
                model = item.get("model", model)
                if item.get("usage") is not None:
                    usage = item["usage"]
                choices = item.get("choices", [])
                if len(choices) > 1:
                    raise ValueError("multiple stream choices")
                for choice in choices:
                    content = choice.get("delta", {}).get("content")
                    finish = choice.get("finish_reason") or finish
            if item.get("timings") is not None:
                timings = item["timings"]
            if isinstance(content, str) and content:
                if first is None:
                    first = time.monotonic() - started
                text.append(content)
                if cancel_after_content:
                    cancelled = True
                    break  # request() closes the HTTP response and its socket
        if anthropic:
            body = {"model": model, "content": [{"type": "text", "text": "".join(text)}],
                    "usage": usage, "stop_reason": finish}
        else:
            body = {"model": model, "choices": [{"message": {"content": "".join(text)}, "finish_reason": finish}],
                    "usage": usage}
        if timings is not None:
            body["timings"] = timings
        return body, first, done, cancelled


def positive_integer(value, allow_zero=False):
    return type(value) is int and value >= (0 if allow_zero else 1)


def metadata_values(body, paths, expected):
    values = []
    for path in paths:
        value = body
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                break
            value = value[part]
        else:
            valid = positive_integer(value)
            values.append({"field": path, "value": value if valid else None, "matches": valid and value == expected})
    return values


def metadata_check(reply, model, capacity, output, models=False):
    result = {"status": reply.status, "elapsed_s": reply.elapsed_s, "ok": False}
    if reply.error:
        result["error"] = reply.error
    if reply.status != 200 or not isinstance(reply.body, dict) or reply.error:
        return result
    body = reply.body
    if models:
        items = body.get("data")
        matched = [item for item in items if isinstance(item, dict) and item.get("id") == model] if isinstance(items, list) else []
        result["model_found"] = len(matched) == 1
        if len(matched) != 1:
            return result
        body = matched[0]
    else:
        result["ready"] = body.get("status", "ok") in ("ok", "ready", "healthy", "up")
        result["model_matches"] = "model" not in body or body["model"] == model
        if not result["ready"] or not result["model_matches"]:
            return result
    context = metadata_values(body, ["max_context", "context_length", "context_window", "max_model_len",
                                     "meta.n_ctx", "meta.max_context", "meta.context_length"], capacity)
    maximum = metadata_values(body, ["max_output_tokens", "max_completion_tokens", "meta.max_output_tokens",
                                     "meta.max_completion_tokens", "limits.max_output_tokens"], output)
    result.update(context=context, max_output=maximum, ok=all(item["matches"] for item in context + maximum))
    return result


def payload(model, api, budget, stream=False):
    result = {"model": model, "messages": [{"role": "user", "content": QUESTION}],
              "max_tokens": budget, "temperature": 0, "stream": stream}
    if api == "openai":
        result["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            result["stream_options"] = {"include_usage": True}
    else:
        result["thinking"] = {"type": "disabled"}
    return result


def overflow_payload(model, api, capacity, budget):
    """A request no service may take: a prompt longer than the whole context (each word is at least one token) under
    a small output cap. A service that serves an output cap larger than the room left as that room (Mantic's
    fit_max_tokens) refuses it as surely as one that rejects such a cap: a prompt is never shortened."""
    result = payload(model, api, budget)
    result["messages"] = [{"role": "user", "content": " the" * (capacity + 1024) + "\n\n" + QUESTION}]
    return result


def server_measurement(body, request_id):
    value = body.get("timings", {}).get("server") if isinstance(body.get("timings"), dict) else None
    if value is None:
        return {"available": False}
    valid = isinstance(value, dict) and value.get("request_id") == request_id
    names = ("queue_ms", "service_ms", "first_token_ms")
    valid = valid and all(type(value.get(name)) in (int, float) and math.isfinite(value[name]) and value[name] >= 0 for name in names)
    if not valid:
        return {"available": False, "invalid": True}
    return {"available": True, **{name: value[name] for name in names}}


def recorded_finish(client, request_id, wait_s=10.0):
    """How the service's own history (/metrics) says a request ended, or None when it holds no single record of it.

    The record of a request whose client went away is waited for: a service that runs requests side by side answers
    the next request before it is done with the disconnected one - it notices the closed stream at its next write,
    stops that request in the engine and only then files the record."""
    deadline = time.monotonic() + wait_s
    while True:
        observed = client.request("/metrics")
        history = observed.body.get("requests", []) if observed.status == 200 and isinstance(observed.body, dict) else []
        matches = [entry for entry in history if isinstance(entry, dict) and
                   isinstance(entry.get("server_timings"), dict) and
                   entry["server_timings"].get("request_id") == request_id]
        if matches or time.monotonic() >= deadline:
            return matches[0].get("finish") if len(matches) == 1 else None
        time.sleep(0.1)


def answer_check(reply, api, model, budget, expected="42", require_server_timings=False):
    result = {"status": reply.status, "elapsed_s": reply.elapsed_s, "ok": False}
    if reply.error:
        result["error"] = reply.error
    if reply.ttft_s is not None:
        result["ttft_content_s"] = reply.ttft_s
    if reply.stream_done is not None:
        result["stream_done"] = reply.stream_done
    if reply.status != 200 or not isinstance(reply.body, dict) or reply.error:
        return result
    body, text, finish = reply.body, None, None
    if api == "openai":
        choices = body.get("choices")
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            finish = choices[0].get("finish_reason")
            message = choices[0].get("message")
            if isinstance(message, dict):
                text = message.get("content")
    else:
        finish = body.get("stop_reason")
        content = body.get("content")
        if isinstance(content, list):
            text = "".join(block.get("text", "") for block in content
                           if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str))
    result["answer_is_42"] = isinstance(text, str) and text.strip() == "42"
    result["answer_matches"] = isinstance(text, str) and text.strip() == expected
    result["model_matches"] = "model" not in body or body["model"] == model
    usage = body.get("usage")
    usage_ok = isinstance(usage, dict)
    safe_usage = {}
    if usage_ok and api == "openai":
        names = ["prompt_tokens", "completion_tokens", "total_tokens"]
        usage_ok = all(positive_integer(usage.get(name)) for name in names)
        if usage_ok:
            safe_usage = {name: usage[name] for name in names}
            usage_ok = (usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] and
                        usage["completion_tokens"] <= budget)
            details = usage.get("prompt_tokens_details", {})
            if isinstance(details, dict) and "cached_tokens" in details:
                cached = details["cached_tokens"]
                usage_ok = usage_ok and positive_integer(cached, True) and cached <= usage["prompt_tokens"]
                if positive_integer(cached, True):
                    safe_usage["cached_tokens"] = cached
    elif usage_ok:
        names = ["input_tokens", "output_tokens"]
        names += [name for name in ["cache_read_input_tokens", "cache_creation_input_tokens"] if name in usage]
        usage_ok = all(positive_integer(usage.get(name), name != "output_tokens") for name in names)
        if usage_ok:
            safe_usage = {name: usage[name] for name in names}
            total_input = sum(usage.get(name, 0) for name in ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"])
            usage_ok = total_input > 0 and usage["output_tokens"] <= budget
            safe_usage["total_input_tokens"] = total_input
    result["usage"], result["usage_ok"] = safe_usage, bool(usage_ok)
    result["server_timing"] = server_measurement(body, reply.request_id)
    timing_ok = not result["server_timing"].get("invalid") and (not require_server_timings or result["server_timing"]["available"])
    result["ok"] = result["answer_matches"] and result["model_matches"] and bool(usage_ok) and timing_ok
    if reply.stream_done is not None:
        result["stream_finish_received"] = isinstance(finish, str) and bool(finish)
        result["ok"] = result["ok"] and reply.stream_done and result["stream_finish_received"]
    return result


def run_checks(client, model, capacity=262144, max_output=32768, budget=64, stream=False, health_path="/health", lifecycle=False,
               api="both", health_base_url=None, expect_concurrent=0):
    if health_path not in HEALTH_PATHS:
        raise ValueError("unsupported health path")
    if api not in ("both", "openai"):
        raise ValueError("unsupported API selection")
    apis = tuple(PATHS) if api == "both" else ("openai",)
    # A public backend readiness endpoint needs neither API credentials nor
    # generation diagnostics. Only the selected health path uses this client.
    health_client = Client(health_base_url, timeout=client.timeout) if health_base_url is not None else client
    checks = []
    def record(name, result):
        result["name"] = name
        checks.append(result)
        return result
    report = {"schema": 1, "base_url": client.base, "model": model, "expected_context": capacity,
              "health_path": health_path, "health_base_url": health_client.base,
              "health_credential_used": bool(health_client.key),
              "api_selection": api, "selected_apis": list(apis),
              "skipped_apis": [{"api": name, "reason": "outside explicitly selected public API scope"}
                               for name in PATHS if name not in apis],
              "expected_max_output": max_output, "credential_used": bool(client.key),
              "server_timings_required": client.server_timings, "lifecycle_enabled": lifecycle,
              "scope": "short generation, metadata and overflow admission; no long-context numerical test",
              "checks": checks}
    for name, path, models, target in [("health", health_path, False, health_client),
                                      ("models", "/v1/models", True, client)]:
        result = metadata_check(target.request(path), model, capacity, max_output, models)
        result["base_url"] = target.base
        record(name, result)
    report["metadata_verification"] = {
        item["name"]: {"base_url": item["base_url"],
                       **{field + "_verified": bool(item.get(field)) and all(value["matches"] for value in item[field])
                          for field in ("context", "max_output")}}
        for item in checks
    }
    report["context_metadata_verified"] = any(item.get("context") for item in checks) and all(
        value["matches"] for item in checks for value in item.get("context", []))
    report["max_output_metadata_verified"] = any(item.get("max_output") for item in checks) and all(
        value["matches"] for item in checks for value in item.get("max_output", []))
    if not all(item["ok"] for item in checks):
        report.update(ok=False, generation_skipped="metadata_or_health_failed")
        return report
    def short(api, name, streaming=False, messages=None, expected="42"):
        request = payload(model, api, budget, streaming)
        if messages is not None:
            request["messages"] = messages
        return {"name": name, "api": api, **answer_check(client.request(PATHS[api], request, stream=streaming), api, model, budget,
                                            expected, client.server_timings)}
    for selected_api in apis:
        checks.append(short(selected_api, selected_api + "_short"))
        response = client.request(PATHS[selected_api], overflow_payload(model, selected_api, capacity, budget))
        record(selected_api + "_overflow", {"status": response.status, "elapsed_s": response.elapsed_s,
               "error": response.error,
               "error_response": isinstance(response.body, dict) and "error" in response.body,
               "ok": response.status == 400 and response.error is None and isinstance(response.body, dict) and "error" in response.body})
        checks.append(short(selected_api, selected_api + "_recovery"))
    barrier = threading.Barrier(4)
    def concurrent(index):
        name = "concurrent_" + str(index + 1)
        try:
            barrier.wait(timeout=client.timeout)
            return short(apis[index % len(apis)], name, streaming=True)
        except Exception as failure:
            return {"name": name, "status": None, "ok": False, "error": type(failure).__name__}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks.extend(pool.map(concurrent, range(4)))
    report["four_request_wall_s"] = time.monotonic() - started
    report["concurrency_semantics"] = "four HTTP requests submitted together; engine may process them sequentially"
    # The server's own queue time of the four, where it reports one (--server-timings). A service that runs four
    # requests at once (--expect-concurrent 4: Mantic's sessions) admits all of them on arrival: none waits for
    # another's answer. No further endpoint is asked - what the tool may request is part of its contract.
    waits = [item.get("server_timing", {}).get("queue_ms") for item in checks[-4:]]
    report["four_request_queue_ms"] = waits if all(type(w) in (int, float) for w in waits) else None
    if expect_concurrent >= 4:
        report["concurrency_semantics"] = (f"four HTTP requests submitted together; the service is expected to run "
                                           f"{expect_concurrent} at once")
        record("concurrent_admission", {
            "status": 200, "queue_ms": report["four_request_queue_ms"],
            "ok": report["four_request_queue_ms"] is not None and max(waits) < 250.0,
            **({} if report["four_request_queue_ms"] is not None else {"error": "server queue timings unavailable"})})
    report["timing_semantics"] = "client TTFT is first text content; server queue/service durations are reported only when measured upstream, never inferred from client wall time"
    if lifecycle:
        sessions = [(apis[0], "a", "17", "18"), (apis[1 % len(apis)], "b", "29", "30")]
        for followup in (False, True):
            for api, session, number, incremented in sessions:
                messages = [{"role": "user", "content": f"Remember the code {number}. Reply with exactly {number} and nothing else."}]
                if followup:
                    messages += [{"role": "assistant", "content": number},
                                 {"role": "user", "content": "Add 1 to the code I asked you to remember. Reply with only the resulting number."}]
                checks.append(short(api, "session_" + session + ("_followup" if followup else "_first"),
                                    streaming=True, messages=messages, expected=incremented if followup else number))
        request = payload(model, "openai", min(max_output, 256), True)
        request["messages"] = [{"role": "user", "content": "Count upward from 1 to 1000, one integer per line. Do not summarize or stop early."}]
        cancelled = client.request(PATHS["openai"], request, stream=True, cancel_after_content=True)
        cancel_result = {"status": cancelled.status, "elapsed_s": cancelled.elapsed_s,
                         "error": cancelled.error,
                         "ttft_content_s": cancelled.ttft_s, "client_closed_before_completion": cancelled.cancelled and not cancelled.stream_done,
                         "server_cancel_confirmed": None,
                         "ok": cancelled.status == 200 and cancelled.error is None and cancelled.cancelled and not cancelled.stream_done}
        record("stream_cancel", cancel_result)
        checks.append(short("openai", "cancel_recovery", streaming=True))
        if client.server_timings:
            finish = recorded_finish(client, cancelled.request_id, min(client.timeout, 10.0))
            cancel_result["server_cancel_confirmed"] = finish in ("cancel", "disconnect")
            cancel_result["server_finish"] = finish if finish in ("cancel", "disconnect", "length", "stop", "error") else None
            cancel_result["ok"] = cancel_result["ok"] and cancel_result["server_cancel_confirmed"]
        else:
            cancel_result["confirmation_limit"] = "transport disconnected and next request recovered; upstream cancellation not observable"
    if stream:
        reply = client.request(PATHS["openai"], payload(model, "openai", budget, True), stream=True)
        record("openai_stream", answer_check(reply, "openai", model, budget, require_server_timings=client.server_timings))
    report["ok"] = all(item["ok"] for item in checks)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="HTTP origin or API base ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api", choices=("both", "openai"), default="both",
                        help="API scope: both OpenAI/Anthropic (default), or only a configured OpenAI public route")
    parser.add_argument("--health-path", choices=HEALTH_PATHS, default="/health",
                        help="use /health/readiness for LiteLLM; its /health actively probes configured models")
    parser.add_argument("--health-base-url", help="separate public backend health origin; receives only the health request, without API credentials")
    parser.add_argument("--expected-context", type=int, default=262144)
    parser.add_argument("--expected-max-output", type=int, default=32768)
    parser.add_argument("--output-tokens", type=int, default=64, help="short-answer budget (default: 64)")
    parser.add_argument("--timeout", type=float, default=180, help="per-request socket/stream timeout in seconds")
    parser.add_argument("--api-key-env", default="MANTIC_API_KEY", help="environment variable containing a key, if required")
    parser.add_argument("--stream", action="store_true", help="also check OpenAI SSE completion and content TTFT")
    parser.add_argument("--server-timings", action="store_true", help="request and require direct Abyss queue/service measurements; verify cancellation in local request history")
    parser.add_argument("--lifecycle", action="store_true", help="also test interleaved conversations and SSE disconnect followed by recovery")
    parser.add_argument("--expect-concurrent", type=int, default=0,
                        help="the requests the service runs at once (Mantic: 4); with 4 or more, the four requests "
                             "submitted together must all be admitted on arrival (needs --server-timings)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.expected_context > 8 and 0 < args.output_tokens <= args.expected_max_output < args.expected_context and
            args.timeout > 0 and math.isfinite(args.timeout)):
        parser.error("invalid context, output budget, maximum output, or timeout")
    try:
        client = Client(args.base_url, os.environ.get(args.api_key_env, ""), args.timeout, args.server_timings)
        health_base_url = normalize_base(args.health_base_url) if args.health_base_url is not None else None
    except ValueError:
        parser.error("invalid base URL; omit credentials, query parameters, and fragments")
    report = run_checks(client, args.model, args.expected_context, args.expected_max_output,
                        args.output_tokens, args.stream, args.health_path, args.lifecycle, args.api, health_base_url,
                        args.expect_concurrent)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"ok": report["ok"], "checks": len(report["checks"]),
                      "failed": [item["name"] for item in report["checks"] if not item["ok"]],
                      "context_metadata_verified": report["context_metadata_verified"],
                      "max_output_metadata_verified": report["max_output_metadata_verified"]}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
