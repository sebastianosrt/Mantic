"""Measure streaming first text and engine decode rate on an idle local Mantic server.

Start ./mantic serve, then run .venv/bin/python -m tools.bench_context.
For the extended DS4.1 run set max_context to 1048576 before launch and
pass --lengths 262144 524288 786432 1048312 to this script.
Each sweep starts with a 512-token warm-up. Input comes from tracked Python files.
Restart the server between sweeps to clear conversation caches.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

from mantic_config import ROOT, load
from serve.engine import CTX_SLACK
from serve.frontend import openai_to_messages
from serve.server import ChatTemplate, MockEngine, Service
from tools.mantic_tokenizer import Tokenizer


LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 245760)
OUTPUT = 256


def requests(cfg, lengths):
    """Fit repository excerpts to the exact rendered chat length for DeepSeek."""
    folder = Path(cfg["tokenizer"])
    tok = Tokenizer.from_dir(folder)
    bos = tok.special_ids.get("tokenizer.ggml.bos_token_id")
    template = ChatTemplate(folder / "chat_template.jinja", bos_token=tok.tokens[bos] if bos is not None else "",
                            dsml41=True)
    # Intermediate estimates can exceed the window before template overhead is removed.
    # Only the local counter needs headroom. The server limit applies to the final prompt.
    counter = Service(MockEngine(tok, "", max_context=cfg["max_context"] + 4096), tok, template)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "serve", "cli", "tools"], cwd=ROOT, text=True)
    files = [ROOT / f for d in ("serve", "cli", "tools") for f in tracked.split("\0")
             if Path(f).parent == Path(d) and f.endswith(".py") and not f.endswith("bench_context.py")]
    corpus = "\n".join(f"# {p.relative_to(ROOT)}\n{p.read_text()}" for p in files)
    ids = tok.encode_plain(corpus + "\n")
    # Keep the same workload when the requested length exceeds the repository excerpts.
    if max(lengths) > len(ids):
        ids *= (max(lengths) + len(ids) - 1) // len(ids)
    for length in lengths:
        req = {"model": cfg["model_name"], "temperature": 0, "reasoning_effort": "none",
               "max_tokens": OUTPUT, "stream": True}
        size, padding = length - 128, 0
        for _ in range(10):
            if not 0 < size <= len(ids):
                raise ValueError(f"Cannot fit {length} tokens from this corpus")
            text = (f"{length} token sample. Read the following Python source excerpts.\n\n"
                    + tok.decode(ids[:size], errors="ignore") + "\n# End" + " ." * padding
                    + "\n\nEnd of excerpts. Write a detailed 800-word guide to testing a streaming "
                      "chat API in Python. Include practical examples of testing timing, cancellation, "
                      "error handling and concurrent requests. Start directly with the guide.")
            req["messages"] = [{"role": "user", "content": text}]
            messages, tools, kwargs = openai_to_messages(req, dsv4=template.dsv4)
            prompt, _, _ = counter.prepare(messages, tools, kwargs, OUTPUT)
            delta = length - len(prompt)
            if not delta:
                break
            if 0 < delta <= 8:
                padding += delta
            else:
                size += delta - 2
        else:
            raise ValueError(f"Could not match {length} tokens")
        yield length, req


def measure(url, req):
    request = Request(url + "/v1/chat/completions", data=json.dumps(req).encode(),
                      headers={"Content-Type": "application/json"})
    first = final = None
    start = time.perf_counter()
    with urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if first is None and (chunk["choices"][0]["delta"].get("content") or "").strip():
                first = time.perf_counter() - start
            if chunk.get("usage"):
                final = chunk
    if first is None or not final or not final.get("timings", {}).get("predicted_per_second"):
        raise RuntimeError("Missing streamed text, final usage or engine timing")
    return {"first_text_s": round(first, 4), "elapsed_s": round(time.perf_counter() - start, 4),
            "usage": final["usage"], "timings": final["timings"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="base")
    parser.add_argument("--port", type=int)
    parser.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    args = parser.parse_args()
    cfg = load(model=args.model, port=args.port)
    url = f"http://127.0.0.1:{cfg['port']}"
    with urlopen(url + "/health", timeout=10) as response:
        health = json.load(response)
    if health["status"] != "ok" or health["model"] != cfg["model_name"]:
        raise RuntimeError("Start the matching model and wait for readiness")
    if max(args.lengths) + OUTPUT + CTX_SLACK > health["max_context"]:
        raise ValueError(f"Choose shorter prompts for context {health['max_context']}")
    for i, (length, req) in enumerate(requests(cfg, [512, *args.lengths])):
        result = measure(url, req)
        if result["usage"]["prompt_tokens"] != length or result["timings"]["cache_n"]:
            raise RuntimeError(f"Unexpected token count or reused prompt at {length} tokens: {result['usage']}")
        print(json.dumps({"model": health["model"], "target": length, "warmup": i == 0, **result}), flush=True)


if __name__ == "__main__":
    main()
