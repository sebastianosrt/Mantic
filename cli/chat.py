"""Interactive API client; no local tool execution or second inference process."""
import json
import os
from pathlib import Path
import urllib.request
import urllib.error


def completion(url, messages, *, api_key="", thinking=True, model="ds41"):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "stream": True,
                         "reasoning_effort": "high" if thinking else "none"}).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    with urllib.request.urlopen(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            item = json.loads(data)
            if "error" in item:
                raise RuntimeError(item["error"])
            for choice in item.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning_content"):
                    yield "reasoning", delta["reasoning_content"]
                if delta.get("content"):
                    yield "content", delta["content"]
                if delta.get("tool_calls"):
                    yield "tool", json.dumps(delta["tool_calls"])


def chat(cfg, prompt=None):
    import readline
    history = Path(__file__).resolve().parents[1] / "runtime/cli/history"
    history.parent.mkdir(parents=True, exist_ok=True)
    try:
        readline.read_history_file(history)
    except FileNotFoundError:
        pass
    messages, thinking = [], True
    if prompt is None:
        print(f"Mantic / {cfg['model_name']} — /help for commands; Ctrl+C cancels the current answer.")
    try:
        while True:
            try:
                text = prompt if prompt is not None else input("you> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not text.strip():
                if prompt is not None:
                    return 0
                continue
            if text in ("/quit", "/exit"):
                return 0
            if text == "/help":
                print("/clear  /read FILE  /think  /nothink  /quit; end a line with \\ for multiline input")
                if prompt is not None:
                    return 0
                continue
            if text == "/clear":
                messages.clear()
                if prompt is not None:
                    return 0
                continue
            if text in ("/think", "/nothink"):
                thinking = text == "/think"
                if prompt is not None:
                    return 0
                continue
            if text.startswith("/read "):
                try:
                    text = Path(text[6:].strip()).expanduser().read_text()
                except (OSError, UnicodeError) as e:
                    print(e)
                    if prompt is not None:
                        return 1
                    continue
            while prompt is None and text.endswith("\\"):
                text = text[:-1] + "\n" + input("...> ")
            messages.append({"role": "user", "content": text})
            answer, reasoning, phase = "", "", None
            try:
                host = "127.0.0.1" if cfg["host"] in ("0.0.0.0", "::") else cfg["host"]
                for kind, piece in completion(f"http://{host}:{cfg['port']}", messages,
                        api_key=cfg.get("api_key") or os.environ.get("MANTIC_API_KEY", ""), thinking=thinking, model=cfg["model_name"]):
                    if kind != phase:
                        print("\n" + ("thinking> " if kind == "reasoning" else "assistant> "), end="", flush=True)
                        phase = kind
                    print(piece, end="", flush=True)
                    if kind == "content":
                        answer += piece
                    elif kind == "reasoning":
                        reasoning += piece
                print()
                messages.append({"role": "assistant", "content": answer, "reasoning_content": reasoning})
            except KeyboardInterrupt:
                # Closing the streaming response triggers server-side cancellation/drain.
                messages.pop()
                print("\nCancelled.")
            except (OSError, ValueError, RuntimeError) as e:
                messages.pop()
                print(f"\nRequest failed: {e}")
                if prompt is not None:
                    return 1
            if prompt is not None:
                return 0
    finally:
        readline.set_history_length(500)
        readline.write_history_file(history)
        history.chmod(0o600)
