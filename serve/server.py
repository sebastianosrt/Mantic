"""Mantic's OpenAI and Anthropic HTTP API.

The resident DS4.1 engine behind a FIFO gate: as many requests at once as the
engine keeps sessions (four; one for an engine that takes one at a time), the
rest wait their turn. Prompt overflow is rejected without truncation. Tools are emitted to clients; the server never executes them.
The native process adapter lives in serve.engine. Use ./mantic serve to launch.
"""
from __future__ import annotations

import argparse
import collections
import hmac
import codecs
import json
import math
import os
from serve.lifecycle import FifoGate, fifo_request
import re
import secrets
import select
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # support direct script and module execution
from serve.nemochonk import NemoParser, NemoTemplate, Tekken, tool_names
from serve.frontend import (CALL_START, DSML_CALLS, DSML41_CALLS, ChatTemplate, Event, OutputParser, ShieldedPrompt,  # noqa: E402
                            anthropic_to_messages, effort_kwargs, effort_level, images_as_text, openai_to_messages)
from serve.vision import MAX_IMAGES, EncoderError, Vision, block_rows, picture_bytes, picture_size  # noqa: E402
try:
    MANTIC_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MANTIC_VERSION = None
from serve.engine import (
    wait_gpu_release,
    CONTEXT_MIN,
    CONTEXT_FALLBACK_MAX,
    REPORT_LINES,
    IM_END,
    IMAGE_PAD,
    VISION_START,
    CTX_SLACK,
    RATE_WINDOW_S,
    RATE_MIN_SPAN_S,
    Engine,
    Generation,
    MockEngine,
    EngineDied,
    CUDA_CONTEXT_LOST,
    cuda_context_lost,
    client_stop_strings,
    _stall_seconds,
    ENGINE_STALL_S,
    env_seconds,
    readline_within,
    STALL_CPU_SHARE,
    STALL_IO_EPS_B,
    TIER_SERIES,
    STALL_GPU_BUSY,
    engine_frozen,
    LOADING,
    LOAD_STAGES,
    WARMING_LINE,
    WARMED_LINE,
    load_progress,
    load_line,
    narrate_start,
    engine_model_path,
    calibrated_engine_environment,
    ManticEngine
)





def trained_context(model_dir) -> int | None:
    """The context the model was trained for (`<arch>.context_length` in its first GGUF's header; GLM-5.3-Flash:
    1,048,576): the top of the dashboard's Context size.  None when there is no readable GGUF."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        from gguf_reader import GGUFFile
        shards = sorted(Path(model_dir).glob("*-00001-of-*.gguf")) or sorted(Path(model_dir).glob("*.gguf"))
        if not shards:
            return None
        md = GGUFFile(shards[0]).metadata
        n = md.get(f"{md.get('general.architecture', '')}.context_length")
        return int(n) if isinstance(n, int) and n > 0 else None
    except Exception:  # noqa: BLE001 - a header it can't read: the fallback range
        return None


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    # "uncensor": <file.abl> (--abl-build's, docs/MANUAL): the refusal-direction edit, switched per request ("uncensor")
    if cfg.get("uncensor") and "--uncensor" not in args:
        args += ["--uncensor", str(cfg["uncensor"])]
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    return args


# the integrated Radeons the iGPU lane (libmantic_igpu.so) runs on
IGPU_ARCHS = ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153")


def amd_gpu_nodes(base: str = "/sys/class/kfd/kfd/topology/nodes") -> list[dict]:
    """The AMD GPUs as HIP numbers them (the KFD topology's GPU nodes in order, the CPU nodes skipped): index, arch,
    PCI address ("0000:c7:00.0", from the node's domain and location_id) and whether it is an integrated Radeon."""
    try:
        nodes = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return []
    found = []
    for n in nodes:
        try:
            props = dict(l.split(" ", 1) for l in Path(base, n, "properties").read_text().splitlines() if " " in l)
            ver = int(props.get("gfx_target_version") or 0)
            if ver == 0 or int(props.get("simd_count") or 0) == 0:
                continue
            loc, dom = int(props.get("location_id") or 0), int(props.get("domain") or 0)
        except (OSError, ValueError):
            continue
        arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
        found.append({"index": len(found), "arch": arch, "igpu": arch in IGPU_ARCHS,
                      "pci": f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}"})
    return found


def amd_igpu_index(base: str = "/sys/class/kfd/kfd/topology/nodes") -> int | None:
    """The integrated Radeon's HIP number, or None."""
    return next((g["index"] for g in amd_gpu_nodes(base) if g["igpu"]), None)


def hip_gpu_list(cfg: dict) -> list[int]:
    """The config's AMD GPUs as HIP numbers them now.  HIP's order is the order the driver found the GPUs at boot,
    which can change (an OCuLink / USB4 card attached after boot comes after the iGPU, a BIOS update renumbers the
    buses): setup also writes their PCI addresses ("gpu_pci"), which name the same cards whatever their numbers."""
    gpus = gpu_list(cfg)
    want = cfg.get("gpu_pci")
    if not want:
        return gpus
    nodes = amd_gpu_nodes()
    by_pci = {g["pci"]: g["index"] for g in nodes}
    found = [by_pci.get(str(a).lower()) for a in want]
    if nodes and all(i is not None for i in found):
        if found != gpus:
            print(f"[mantic] the AMD GPU(s) at {', '.join(want)} are HIP number {','.join(map(str, found))} now "
                  f"(the config says {','.join(map(str, gpus))}): using {','.join(map(str, found))}", flush=True)
        return found
    if nodes:
        print(f"[mantic] WARNING: no AMD GPU at {', '.join(str(a) for a in want if str(a).lower() not in by_pci)} "
              f"(the config's gpu_pci): using the config's GPU numbers {','.join(map(str, gpus))}", flush=True)
    return gpus


def _cfg_env(cfg: dict, key: str) -> str:
    """An engine setting as the engine will see it: the config's "env" first, then this server's environment."""
    v = (cfg.get("env") or {}).get(key)
    return str(v if v is not None else os.environ.get(key, ""))


def gpu_roles(cfg: dict, gpus: list[int]) -> dict:
    """{GPU number: "main" | "split" | "helper"} for the Monitor: the first card holds the model, the others a layer
    split's share - but the MANTIC_EXPERT_HELPER card (its place in the visible list, docs/EXPERT_HELPER.md)
    only holds decode experts beside it."""
    roles = {g: "main" if n == 0 else "split" for n, g in enumerate(gpus)}
    helper = _cfg_env(cfg, "MANTIC_EXPERT_HELPER").strip()
    if helper.isdigit() and 0 < int(helper) < len(gpus):
        roles[gpus[int(helper)]] = "helper"
    return roles


def igpu_lane_device(cfg: dict, gpus: list[int]) -> tuple | None:
    """(HIP number or None, PCI address, arch) of the integrated Radeon the iGPU lane can compute on, for the Monitor -
    None when the lane is off (MANTIC_IGPU=0), there is none, the model itself runs on it or a HIP layer split
    leaves it out (child_env lists it only beside one discrete card).  A CUDA run numbers it nowhere: None."""
    if _cfg_env(cfg, "MANTIC_IGPU").strip() == "0":
        return None
    hip = cfg.get("backend") == "hip"
    if hip and len(gpus) > 1:
        return None
    node = next((g for g in amd_gpu_nodes() if g["igpu"]), None)
    if node is None or (hip and node["index"] in gpus):
        return None
    return (node["index"] if hip else None), node["pci"], node["arch"]


def model_drives(cfg: dict, model_dir) -> list[tuple[str, str]]:
    """[(role, folder)] whose drives the Monitor reads: the model's shards ("model") and each MANTIC_MIRROR copy
    ("mirror", folders separated by ':')."""
    out = [("model", str(model_dir))] if model_dir else []
    for d in _cfg_env(cfg, "MANTIC_MIRROR").split(":"):
        if d.strip():
            out.append(("mirror", d.strip()))
    return out


QUANT_RE = re.compile(r"(?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|MXFP4|BF16|F16|F32)(?![A-Za-z0-9])")


def model_label(model_dir) -> tuple[str | None, str | None]:
    """(the model's name with its quant, the quant) from its GGUF set, as `--bench` names it (abyss.py model_key: the
    first shard's name without "-00001-of-0000N", else the largest .gguf): ("DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS",
    "UD-IQ2_XXS").  None for what can't be told (no GGUF beside the pack: EXL3)."""
    try:
        names = sorted(p.name for p in Path(model_dir).glob("*.gguf")) if model_dir else []
    except OSError:
        names = []
    first = [n for n in names if re.search(r"-00001-of-\d{5}\.gguf$", n)]
    if first:
        stem = re.sub(r"-00001-of-\d{5}\.gguf$", "", first[0])
    elif names:
        stem = Path(max(names, key=lambda n: (Path(model_dir) / n).stat().st_size)).stem
    else:
        return None, None
    q = QUANT_RE.findall(stem)
    return stem, (q[-1] if q else None)


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        gpus = hip_gpu_list(cfg)
        # one discrete GPU on an APU: the iGPU listed after it, for the iGPU lane (the engine runs on the first)
        lane = str((cfg.get("env") or {}).get("MANTIC_IGPU", env.get("MANTIC_IGPU", ""))) != "0"
        igpu = amd_igpu_index() if lane and len(gpus) == 1 else None
        if igpu is not None and igpu not in gpus:
            gpus = gpus + [igpu]
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpus)
        # two hardware queues a device unless the shell or the config says otherwise: an AI PRO R9700's DeepSeek V4
        # prompts 8K / 16K ran 586-650 / 676-684 tok/s on 1 (a setting R9700 guides spread against a MES firmware's
        # idle power; the same 12 W idle here either way), 653-737 / 748-756 on ROCm's 4 and 866-995 / 999-1,011 on 2
        env.setdefault("GPU_MAX_HW_QUEUES", "2")
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    # (as mantic_tokenizer.Tokenizer: the spellings a message's text must not become, and how such text is encoded)
    special_re = re.compile("|".join(re.escape(s) for s in SPECIALS))

    def encode_plain(self, text):
        return self.encode(text, parse_special=False)

    def encode(self, text, parse_special=False):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


class Flight:
    """One request in flight: its own status record (the fields GET /status shows), its live-rate samples, when its
    prompt read began, and the engine's record of it (a Generation; None for an engine that keeps one for all)."""
    __slots__ = ("st", "rate", "prefill_started", "view", "n")

    def __init__(self, st: dict, prefill_started: float, n: int):
        self.st, self.rate, self.prefill_started, self.view, self.n = st, collections.deque(maxlen=32), prefill_started, None, n


class Service:
    flights: tuple = ()       # (a Service built without __init__ - the tests' - has none in flight)
    _flight_n = 0
    _restart_lock = threading.Lock()   # (... and these two; __init__ gives a service its own lock)
    _penalty_noted = False

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "ds41",
                 sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model = engine, tokenizer, template, model_name
        self.vision: Vision | None = None             # the image encoder (serve/vision.py; mmproj_file in mantic.yaml)
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        # as many requests at once as the engine runs (ManticEngine.parallel: its READY line's mux=<n>)
        self.fifo = FifoGate(getattr(engine, "parallel", 1))
        # The requests in flight, in the order they started. `status`, `rate` and `_prefill_log_started` below are the
        # FIRST one's (what they were when one request ran at a time), with "busy" for any and "queued" for the rest:
        # a client that asks what the model is doing gets one answer; /metrics' live.sessions has them all.
        self.flights = ()
        self._flight_n = 0
        # several requests are admitted at once: the one that finds the engine dead starts it again, the others wait
        # for that start instead of each starting an engine of its own
        self._restart_lock = threading.Lock()
        self._penalty_noted = False      # the notice that this engine applies no penalties has been printed
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.quit = threading.Event()    # POST /api/shutdown: main() ends the server (cut_in_flight, then the engine)
        self.quit_force = False          # ... killing the engine instead of asking it to end
        self.allow_shutdown = True       # the run config's "allow_shutdown": false turns POST /api/shutdown off
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self._prefill_log_started = None               # monotonic clock for progress logging only
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0, "decoded_intervals": 0, "drafts_accepted": 0, "drafts_offered": 0}
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.config_path = None                          # the run config (a context change is saved into it)
        self.model_dir = None                            # the model's folder (free disk on the dashboard)
        # what the Monitor and Abyss Terminal name the run by (main: the config, the GGUF set): /metrics "engine"
        self.label = {"display_name": None, "quant": None, "config": None, "backend": None}
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.reload = None                               # a context change: {state, from, to, started, error}
        self.updater = None             # About > Updates: a newer release, and updating to it
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # (GLM-5.3 has no <|im_end|>) encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        # GLM ends an assistant turn with the next role's token (<|user|> / <|observation|>): the engine stops on it,
        # and it must not reach the answer's text either
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("<|endoftext|>") + _special_ids("<|user|>") +
                            _special_ids("<|observation|>") + _special_ids("<\uff5cend\u2581of\u2581sentence\uff5c>"))
        # ... and a model that spells a role marker out of ordinary pieces ('<|', 'user', '|>') has ended its turn just
        # the same: the text stops there.  Only markers that are special tokens in this vocabulary count.
        self.stop_texts = [s for s in ("<|user|>", "<|observation|>", "<|endoftext|>") if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none; None = none fixed, only the answer's
        # quarter of max_tokens): a reasoning block that reaches it is closed with the template's </think> and the
        # answer follows
        self.think_budget = 0
        self.nemo = isinstance(self.template, NemoTemplate)
        if self.nemo:
            self.stop_ids = {2}
            self.think_budget = None
        # Tekken generates the opening and closing delimiters. Leave a
        # usable answer when the model would spend most of a tiny limit on them.
        self.short_limit = 5 if self.nemo else 2
        end = _special_ids("[/THINK]" if self.nemo else "</think>")
        self.think_end_id = end[0] if end else None

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults, nemo=self.nemo)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[mantic] could not save the shared settings: {e}", flush=True)
        return self.shared

    def with_shared(self, req: dict, api: str) -> dict:
        """Fill omitted output limits and thinking settings, with shared settings overriding the config."""
        s = {k: v for k, v in self.sampling_defaults.items() if k == "max_tokens"}
        s.update(self.shared)
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and req.get("max_tokens") is None and req.get("max_completion_tokens") is None:
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def close_for_restart(self):
        """Close the engine before restarting the service."""
        for part in (self.engine,):
            try:
                if part is not None and hasattr(part, "close"):
                    part.close()
            except Exception as e:  # noqa: BLE001 - ending anyway
                print(f"[mantic] stopping {type(part).__name__}: {e}", flush=True)

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def context_limits(self) -> dict:
        """The dashboard's Context size: the range it offers and the engine's measured cost of the current one."""
        info = dict(getattr(self.engine, "info", {}) or {})
        top = self.trained_context or CONTEXT_FALLBACK_MAX
        if self.nemo:
            top = min(top, 262144)
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        return {"context": self.engine.max_context, "min": CONTEXT_MIN, "max": max(top, self.engine.max_context),
                "trained": self.trained_context, "kv_gb": info.get("kv_gb"), "kv_ctx": info.get("kv_ctx"),
                "vram_gb": info.get("vram_gb"), "vram_slots": info.get("vram_slots"), "reload": reload}

    def set_context(self, n: int) -> dict:
        """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
        flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
        a good one is saved into the run config, so the next start keeps it."""
        lim = self.context_limits()
        if not lim["min"] <= n <= lim["max"]:
            raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
        with self.status_lock:
            if self.reload and self.reload.get("state") in ("waiting", "running"):
                raise ValueError("the model is already reloading")
            self.reload = {"state": "waiting", "from": self.engine.max_context, "to": n, "started": time.time(),
                           "error": None}
            reload = dict(self.reload)
        threading.Thread(target=self._reload, args=(reload["from"], n), daemon=True).start()
        return reload

    def _restart_with(self, n: int):
        if hasattr(self.engine, "set_context"):     # (restart() ends the running engine with QUIT first)
            self.engine.set_context(n)
            self.engine.restart()
        else:                                            # the mock engine: nothing to start
            time.sleep(float(os.environ.get("MANTIC_MOCK_RELOAD_S", "2")))
            self.engine.max_context = n

    def _reload(self, old: int, n: int):
        with self.fifo:                                  # the request in flight finishes first
            with self.status_lock:
                self.reload["state"] = "running"
            print(f"[mantic] reloading the model with a {n}-token context (was {old}) ...", flush=True)
            err = None
            try:
                self._restart_with(n)
            except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
                err = f"the engine did not start with a {n}-token context ({e})"
                print(f"[mantic] {err}; starting it again with {old} ...", flush=True)
                try:
                    self._restart_with(old)
                except Exception as e2:  # noqa: BLE001
                    err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
            if err is None:
                self._save_context(n)
                print(f"[mantic] the model runs with a {n}-token context now", flush=True)
            with self.status_lock:
                self.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                                   context=self.engine.max_context)

    def _save_context(self, n: int):
        """--max-context in the run config (its other keys as they are), so the next start keeps the new size."""
        if not self.config_path:
            return
        try:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            args = list(cfg.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = str(int(n))
            else:
                args += ["--max-context", str(int(n))]
            cfg["args"] = args
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except (OSError, ValueError) as e:
            print(f"[mantic] could not save the new context in {self.config_path}: {e}", flush=True)

    def storage(self) -> dict | None:
        """The model's folder and the free space on its drive (About)."""
        if not self.model_dir:
            return None
        try:
            import shutil
            u = shutil.disk_usage(self.model_dir)
            return {"path": str(self.model_dir), "free": u.free, "total": u.total}
        except OSError:
            return None

    def report(self) -> str:
        """A plain-text report for an issue (the dashboard's Copy report): versions, this PC, the engine's facts, the
        run config without its secrets, and the engine log's telling lines."""
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, st = tel.get("now") or {}, tel.get("static") or {}
        gib = lambda b: f"{b / 2**30:.1f} GB" if isinstance(b, (int, float)) else "?"  # noqa: E731
        import platform
        out = [f"Mantic {MANTIC_VERSION or '?'} - report of {time.strftime('%Y-%m-%d %H:%M')}",
               f"System: {platform.platform()}, Python {platform.python_version()}",
               f"GPU: {st.get('gpu_name') or 'not readable'} ({gib(hw.get('gpu_mem_total'))} VRAM)",
               f"CPU: {st.get('cpu_name') or '?'}, {st.get('threads') or '?'} threads; RAM {gib(hw.get('ram_total'))}",
               f"Model: {self.model}, context {self.engine.max_context}"]
        info = dict(getattr(self.engine, "info", {}) or {})
        if info:
            out.append("Engine: " + " ".join(f"{k}={v}" for k, v in sorted(info.items())))
        if self.config_path:
            try:
                cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))
                secret = re.compile(r"key|token|secret|password", re.I)
                env = {k: ("***" if secret.search(k) else v) for k, v in (cfg.get("env") or {}).items()}
                out.append(f"Config: {Path(self.config_path).name}: args {' '.join(map(str, cfg.get('args') or []))}; "
                           f"gpu {cfg.get('gpu')}; env {json.dumps(env)}")
            except (OSError, ValueError):
                pass
        log = getattr(self.engine, "log_path", None)
        if log:
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - (2 << 20)))
                    lines = f.read().decode("utf-8", "replace").splitlines()
                keep = [ln for ln in lines if REPORT_LINES.search(ln)]
                out += ["", f"Engine log ({log}), the telling lines of the last 2 MB:"] + keep[-150:]
            except OSError:
                pass
        return "\n".join(out) + "\n"

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "amd_gpus", None), roles=getattr(self, "gpu_roles", None),
                                       igpu=getattr(self, "igpu", None), drives=getattr(self, "drives", None))
            if isinstance(self.engine, ManticEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work

    def _mirror(self):
        """(status_lock held) `status`, `rate` and the prefill clock follow the first request in flight."""
        if self.flights:
            first = self.flights[0]
            self.status.update(first.st)
            self.status["busy"] = True
            self.rate = first.rate
            self._prefill_log_started = first.prefill_started
        else:
            self.status["busy"] = False
            self.status["phase"] = "idle"
            self._prefill_log_started = None

    @staticmethod
    def _rate_of(s: dict, rate, now: float) -> float:
        """A request's tok/s over the last RATE_WINDOW_S seconds, 0.0 before its first token."""
        if not s.get("first_token"):
            return 0.0
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return max(0, s.get("generated", 0) - 1) / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second); the
        iGPU lane's Radeon is not counted - it also draws the desktop."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or [] if g.get("role") != "igpu"] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating."""
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
            others = [(dict(f.st), list(f.rate)) for f in self.flights[1:]]
        if not s.get("busy"):
            return 0.0
        now = time.time()
        # (every request in flight: the engine's output is the sum of theirs)
        return self._rate_of(s, rate, now) + sum(self._rate_of(st, r, now) for st, r in others)

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
            others = [dict(f.st) for f in self.flights[1:]]
        if not s.get("busy"):
            return 0.0
        now = time.time()
        return sum(max(0, x.get("generated", 0) - 1) / max(RATE_MIN_SPAN_S, now - x["first_token"])
                   for x in [s, *others] if x.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        cancel_phase = getattr(self.engine, "cancel_phase", None)
        if s.get("busy") and cancel_phase:
            state = s["phase"] = cancel_phase
        elif s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
            live["prompt_reused"] = getattr(self.engine, "prompt_reused", None)
            live["prompt_disk_ms"] = getattr(self.engine, "prompt_disk_ms", None)
        if s.get("busy"):
            live["prompt_cache"] = dict(getattr(self.engine, "cache_info", {}))
        # the requests in flight, each with its own figures (the fields above are the first one's, tok_s all of theirs)
        with self.status_lock:
            flights = [(dict(f.st), list(f.rate), f.view) for f in self.flights]
        live["in_flight"] = len(flights)
        live["capacity"] = self.fifo.capacity if isinstance(self.fifo, FifoGate) else 1
        live["sessions"] = [{
            "state": "reading" if st.get("first_token") is None else "generating", "phase": st.get("phase"),
            "prompt_tokens": st.get("prompt_tokens"), "generated": st.get("generated"), "max_tokens": st.get("max_tokens"),
            "elapsed_s": round(now - st["started"], 1) if st.get("started") else None,
            "tok_s": round(self._rate_of(st, rate, now), 1) if st.get("first_token") else None,
            "prompt_read": (getattr(view, "progress", None) or (None, None))[0] if st.get("first_token") is None else None,
            "prompt_cache": dict(getattr(view, "cache_info", None) or {}),
        } for st, rate, view in flights]
        engine = {"model": self.model, "max_context": self.engine.max_context, "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {}), "mantic_version": MANTIC_VERSION,
                  "trained_context": self.trained_context, **self.label}
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # the GLM engine's expert tiers (STAT lines): the latest reading and the recent series for the sparklines -
        # every numeric key the lines carried, so keys a newer engine adds have their series too (None where a line
        # had no such key)
        tiers = None
        stat = getattr(self.engine, "stat", None)
        if stat:
            sh = list(getattr(self.engine, "stat_history", []) or [])
            keys = list(TIER_SERIES) + sorted({k for st in sh for k, v in st.items()
                                               if k != "time" and k not in TIER_SERIES and isinstance(v, (int, float))})
            tiers = {"now": stat, "history": {k: [s.get(k) for s in sh] for k in keys}}
        return {"engine": engine, "live": live, "tiers": tiers, "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now, "reload": reload, "storage": self.storage()}

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        return {
            "service": "mantic", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # (as many requests at once as the engine keeps sessions; more wait their turn)
            "concurrency": {"serving": self.fifo.capacity if isinstance(self.fifo, FifoGate) else 1,
                            "requested": self.fifo.capacity if isinstance(self.fifo, FifoGate) else 1},
            "dialects": ["/v1/chat/completions", "/v1/messages"],
            "vision": {"enabled": images, "available": images, "error": None},
            "activity": {"requests": totals["requests"] + max(int(busy), len(self.flights)),
                         "in_flight": max(int(busy), len(self.flights)) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _prompt(self, messages, tools, kwargs, max_new):
        """Render and size the whole prompt before the image helper does any work."""
        result = self._render_prompt(messages, tools, kwargs, max_new)
        _, _, _, size, thinking, _ = result
        room = self.engine.max_context - CTX_SLACK - size
        if self.nemo and kwargs.get("_force_tool") is not None:
            # Keep the stable header wherever the forced turn fits. At the
            # window edge the shorter rendering still includes the tool prefix.
            required = 1 if self.fit_max_tokens else max(1, max_new or 0)
            if room < required:
                return self._render_prompt(messages, tools, {**kwargs, "enable_thinking": False}, max_new)
            return result
        # A fitted request may have less room than its original limit suggested.
        if thinking and self.think_budget != 0 and room <= self.short_limit and (
                max_new is None or max_new <= 0 or self.fit_max_tokens):
            if room > 0:
                max_new = room
                result = self._render_prompt(messages, tools, kwargs, max_new)
            elif self.nemo:
                # The settings header alone can consume the last available
                # positions. Try the compact prompt before rejecting the turn.
                return self._render_prompt(messages, tools, {**kwargs, "enable_thinking": False}, max_new)
        # At a full window the stable header and empty THINK pair can
        # consume the last answer tokens. Retain the compact rendering there.
        if (self.nemo and self.think_budget != 0 and
                max_new and 0 < max_new <= self.short_limit and
                result[3] + max_new + CTX_SLACK > self.engine.max_context):
            return self._render_prompt(messages, tools, {**kwargs, "enable_thinking": False}, max_new)
        return result

    def _render_prompt(self, messages, tools, kwargs, max_new):
        force = kwargs.get("_force_tool")
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        names = tool_names(tools) if self.nemo else None
        if self.nemo and force is not None:
            if not names or (force and force not in names):
                raise ValueError("tool_choice must select a declared tool")
            # Keep the header stable through the follow-up with the result.
            kwargs["skip_thinking"] = True
        elif (force is not None and tools) or (max_new and 0 < max_new <= self.short_limit and self.think_budget != 0):
            if self.nemo:
                kwargs["skip_thinking"] = True
            else:
                kwargs["enable_thinking"] = False
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **effort_kwargs(self.default_effort)}   # the run config's thinking level
        # pictures: each one's place in the text is a sentinel until the prompt is rendered (serve/frontend.py
        # images_as_text); every picture is read before any is encoded, so a bad one costs no encoder time
        messages, sources, sentinel = images_as_text(messages, getattr(self.template, "source", ""))
        pictures = self._pictures(sources)
        # (a message's text that spells a control token stays text: serve/frontend.py ShieldedPrompt)
        shielded = ShieldedPrompt(messages, tools, self.tok, getattr(self.template, "source", ""))
        prompt = self.template.render(shielded.messages, tools=shielded.tools, **kwargs)
        if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
            # GLM-5.3's template opens the thinking block whatever it is told (no enable_thinking, and an effort it
            # does not know means 'max'): with thinking off the answer was written inside an open <think>.  Close
            # it empty, the form the same template writes for a past turn that did not think.
            prompt += "</think>"
        prefill = ""
        if force is not None and tools:
            if self.nemo:
                name = shielded.declared_text(force)
                prefill = "[TOOL_CALLS]" + (name + "[ARGS]" if name else "")
            elif getattr(self.template, "dsv4", False):
                v41 = getattr(self.template, "dsml41", False) or DSML41_CALLS in self.template.source
                prefill = (DSML41_CALLS if v41 else DSML_CALLS) + "\n"
                if force:
                    prefill += f'<｜DSML｜{" " if v41 else ""}invoke name="{force}">\n'
            else:
                arg_key_calls = "<arg_key>" in self.template.source
                prefill = CALL_START + (force if arg_key_calls else "\n" + (f"<function={force}>\n" if force else ""))
            prompt += prefill
            if self.nemo:
                prefill = shielded.text(prefill)
        pieces = prompt.split(sentinel) if pictures else [prompt]
        if len(pieces) != len(pictures) + 1:
            raise ValueError(f"the chat template kept {len(pieces) - 1} of the request's {len(pictures)} pictures")
        parts = [shielded.encode(piece) if piece else [] for piece in pieces]
        rows = [block_rows(*picture_size(data)) for data in pictures]
        size = sum(map(len, parts)) + sum(rows)
        thinking = kwargs.get("enable_thinking", True) is not False and not kwargs.get("skip_thinking")
        if self.nemo and kwargs.get("reasoning_effort", "high") in ("none", None):
            thinking = False
        return parts, pictures, rows, size, thinking, prefill

    def prepare(self, messages, tools, kwargs, max_new=None):
        """Return prompt IDs, thinking and output allowance. Keep image leases in the request."""
        parts, pictures, rows, size, thinking, prefill = self._prompt(messages, tools, kwargs, max_new)
        room = self.engine.max_context - CTX_SLACK - size
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ValueError(f"prompt ({size} tokens) leaves no room to answer in the context "
                                 f"({self.engine.max_context}); requests are never truncated")
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise ValueError(f"prompt ({size} tokens) + max tokens ({max_new}) exceeds the context "
                                 f"({self.engine.max_context}); requests are never truncated")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        ids, paths = parts[0], []
        for data, count, suffix in zip(pictures, rows, parts[1:]):
            path, block = self.vision.encode(data)
            if len(block) != count:
                raise EncoderError(f"image encoder returned {len(block)} rows, expected {count}")
            paths.append(path)
            ids.extend(block)
            ids.extend(suffix)
        kwargs["_prefill"], kwargs["_images"] = prefill, paths
        return ids, thinking, max_new

    def _pictures(self, sources: list[str]) -> list[bytes]:
        """A request's picture sources -> their file bytes, checked (ValueError: the request is answered 400)."""
        if not sources:
            return []
        if self.vision is None:
            raise ValueError("this service reads no images: it runs without the vision encoder (mmproj_file in "
                             "mantic.yaml)")
        if len(sources) > MAX_IMAGES:
            raise ValueError(f"a request may carry {MAX_IMAGES} images, this one has {len(sources)}")
        return [picture_bytes(source) for source in sources]

    def output_limit(self, req: dict, *, openai=True) -> int:
        # Zero and -1 reserve the remaining window. Truncating a fraction
        # to zero would silently request a full-context generation.
        if self.nemo:
            keys = ("max_completion_tokens", "max_tokens") if openai else ("max_tokens",)
            for key in keys:
                value = req.get(key)
                if value is not None and (type(value) is not int or value < -1):
                    raise ValueError(f"{key} must be an integer >= -1")
        return int((openai and req.get("max_completion_tokens")) or req.get("max_tokens") or 0)

    def count_tokens(self, req: dict) -> dict:
        """How many tokens this chat request's prompt takes - the same template, thinking level, tools and tokenizer
        as prepare(), with nothing run: a picture counts the rows of its block, which its size decides
        (serve/vision.py block_rows), so the count is exact without the encoder.  (Abyss's web app asked for it at
        POST /api/tokens; Mantic routes no such endpoint.)"""
        req = self.with_shared(req, "openai")
        messages, tools, kw = openai_to_messages(req, dsv4=getattr(self.template, "dsv4", False),
                                                nemo=self.nemo)
        limit = self.output_limit(req)
        _, pictures, _, size, _, _ = self._prompt(messages, tools, kw, limit)
        return {"tokens": size, "images": len(pictures), "approximate": False, "max_context": self.engine.max_context}

    def _note(self, n, evs, flight=None):
        with self.status_lock:
            s = flight.st if flight is not None else self.status
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
                s["phase"] = "generating"
            # the live rate's window over the last RATE_WINDOW_S
            (flight.rate if flight is not None else self.rate).append((time.time(), n))
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]
            if flight is not None:
                self._mirror()

    def _progress(self, last_print, every=1.0, flight=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(flight.st if flight is not None else self.status)
            prefill_started = flight.prefill_started if flight is not None else getattr(self, "_prefill_log_started", None)
            # (several in flight: which request the line is about)
            who = f"#{flight.n} " if flight is not None and len(self.flights) > 1 else ""
        view = flight.view if flight is not None and flight.view is not None else getattr(self, "engine", None)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            elapsed = time.monotonic() - prefill_started if prefill_started is not None else None
            valid_elapsed = elapsed is not None and math.isfinite(elapsed) and elapsed > 0
            el = elapsed if valid_elapsed else 0.0
            pr = getattr(view, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            valid_progress = (isinstance(pr, (tuple, list)) and len(pr) == 2
                              and all(type(n) is int for n in pr) and 0 <= pr[0] <= pr[1] and pr[1] > 0)
            done = f"{pr[0]:,} of {pr[1]:,}" if valid_progress else f"{s.get('prompt_tokens', 0):,}"
            cached = getattr(view, "prompt_reused", None)
            valid_cached = valid_progress and type(cached) is int and 0 <= cached <= pr[0]
            detail = f", {cached:,} cached, {pr[0] - cached:,} newly read" if valid_cached and cached else ""
            # Recompute at each heartbeat: a PP snapshot stays fixed while the next chunk is running.
            # Include setup and pool return, exclude known reused tokens; keep engine/API metrics separate.
            rate = (pr[0] - cached) / elapsed if valid_cached and valid_elapsed else None
            speed = f"{rate:,.1f}" if rate is not None and math.isfinite(rate) and rate >= 0 else "n/a"
            detail += f", prefill avg {speed} tok/s"
            phase = getattr(view, "prefill_phase", None)
            if phase: detail += f", phase={phase}"
            print(f"[mantic] {who}reading the prompt: {done} tokens{detail}, {el:.0f} s so far", flush=True)
        else:
            rate = (max(0, s.get("generated", 0) - 1) / max(RATE_MIN_SPAN_S, now - s["first_token"])
                    if flight is not None else self._tok_s_mean())
            print(f"[mantic] {who}{s['phase']}: {s['generated']} of max {s.get('max_tokens')} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def _log_prefill_complete(self, prompt_tokens, elapsed, last=None, view=None):
        """Log the prompt-to-first-token wall average, including setup and pool return.

        CACHE can precede the first PP (or be the only cache report for a short
        prompt). Never count an unknown reused prefix as newly processed tokens.
        """
        cached = None
        view = view if view is not None else self.engine
        for value in ((last or {}).get("reused"), getattr(view, "prompt_reused", None),
                      (getattr(view, "cache_info", None) or {}).get("reused")):
            if type(value) is int and 0 <= value <= prompt_tokens:
                cached = value
                break
        valid_elapsed = isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed > 0
        fresh = prompt_tokens - cached if cached is not None else None
        rate = fresh / elapsed if fresh is not None and valid_elapsed else None
        speed = f"{rate:,.1f}" if rate is not None and math.isfinite(rate) else "n/a"
        counts = f"{cached:,} cached, {fresh:,} newly read" if cached is not None else "cached/newly read n/a"
        # a long read: how far the prompt goes along with a conversation the engine keeps (a few thousand tokens of a
        # long one: its head changed - the system prompt, the tool list; most of it: a turn was rewritten)
        shared = (getattr(view, "cache_info", None) or {}).get("shared")
        if fresh is not None and fresh >= 8192 and type(shared) is int:
            counts += f" (the closest kept conversation shares its first {shared:,} tokens)"
        duration = f"{elapsed:.2f} s" if valid_elapsed else "elapsed n/a"
        print(f"[mantic] prefill complete: {prompt_tokens:,} tokens, {counts}, "
              f"prefill avg {speed} tok/s, {duration}", flush=True)

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..})."""
        # (the sampler fields the client itself sent: the request record says them apart from the config's defaults)
        sent = sorted(k for k, v in (sampling or {}).items() if v is not None and k in SAMPLER_FIELDS)
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        # A request that names no seed draws its own.  Without one the engine samples every request with seed 0 from
        # draw 0: the same random numbers for every answer, so a retry of a prompt repeated itself and every answer's
        # first token was drawn at the same 0.958.  A seed the request (or the config) gives is kept, 0 included: it
        # asked to be reproducible.  A greedy request draws nothing and gets none.
        seed, temperature = (sampling or {}).get("seed"), (sampling or {}).get("temperature")
        greedy = isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and temperature <= 0
        if not greedy and not (isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0):
            sampling = {**(sampling or {}), "seed": fresh_seed()}
        if not self._penalty_noted and penalties_asked(sampling):
            self._penalty_noted = True
            print("[mantic] a request set a repetition, frequency or presence penalty: this engine applies none, so "
                  "its answer is sampled without them (said once)", flush=True)
        # Collectors receive only validated calls. SSE clients can consume
        # argument fragments while the model is still generating them.
        parser = (NemoParser(tools, stream_tools=bool((sampling or {}).get("stream"))) if self.nemo else
                  OutputParser(thinking=thinking, tools=tools, stream_tools=True,
                               think_token=self.think_end_id is not None))
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        pre_events = parser.feed(prefill) if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        stopped = False
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        diagnostic = (sampling or {}).get("_mantic_timings") is True
        request_id = (sampling or {}).get("_mantic_request_id")
        queued_at, acquired_at, first_token_at = time.monotonic(), None, None
        received_at = (sampling or {}).get("_received_at", queued_at)
        acquired, history_entry = False, None
        flight = None                                   # this request once it is in flight (its own status record)
        raw_ids = []                                    # every generated id (MANTIC_DEBUG: dump raw model text)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.
        engine_last0 = getattr(self.engine, "last", None)
        with self.status_lock:
            self.status["queued"] += 1
        admission = fifo_request(self.fifo)
        try:
            while not cancel.is_set():
                if admission.acquire(timeout=1):
                    acquired = True
                    break
                yield "ping", None
            if not acquired:
                finish = "cancel"
                return
            acquired_at = time.monotonic()
            with self.status_lock:
                self.status["queued"] -= 1
            if cancel.is_set():
                finish = "cancel"
                return
            if self.stopping:
                raise ValueError("the server is stopping: send the request again once the model is back")
            if hasattr(self.engine, "alive") and not self.engine.alive():
                # issue #27: it died in an earlier request - start it again instead of failing every request.  One
                # request does it: the others admitted beside it wait here and find it running.
                with self._restart_lock:
                    if not self.engine.alive():
                        code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                        print(f"[mantic] the engine had stopped (exit code {code}); starting it again "
                              "(a minute or two) ...", flush=True)
                        self.engine.restart()
                        print("[mantic] the engine is running again", flush=True)
            if cancel.is_set():
                finish = "cancel"
                return
            with self.status_lock:
                self._flight_n += 1
                flight = Flight(dict(phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                     started=time.time(), first_token=None, tool=None, tail="", max_tokens=max_new),
                                time.monotonic(), self._flight_n)
                self.flights = (*self.flights, flight)   # (its own rate samples: the previous request's do not leak in)
                self.last_request_at = time.time()
                self._mirror()
            # A prefill shorter than the heartbeat interval must still have a token-count log.
            # Engine progress/cache fields reset lazily inside generate(); do not read them here.
            print(f"[mantic] reading the prompt: {len(ids):,} tokens, prefill starting", flush=True)
            before = getattr(self.engine, "last", None)
            engine_last0 = before  # snapshot after waiting for earlier requests
            last_print = time.time()
            # the thinking budget goes to the engine with the request: a reasoning block still open after that many
            # tokens is closed there (its next token is </think>) and the answer follows in the same decode
            # (think_budget None: no fixed budget - only the answer's share below; 0: none at all)
            in_think = bool(thinking) and self.think_end_id is not None and self.think_budget != 0
            # never let the reasoning use the whole output: a request whose max_tokens is reached while still
            # thinking ends with no answer at all. Count the closing token in the reserve.
            # Cap the default floor at half of short requests to allow useful reasoning.
            think_budget = self.think_budget if self.think_budget is not None else int(max_new or 0)
            if in_think and max_new:
                floor = int(os.environ.get("MANTIC_THINK_RESERVE") or min(1024, int(max_new) // 2))
                reserve = max(2, floor, int(max_new) // 4)
                think_budget = max(1, min(think_budget, int(max_new) - reserve))
            if in_think:
                sampling = {**(sampling or {}), "_think_budget": think_budget, "_think_end": self.think_end_id}
            gen = self.engine.generate(ids, max_new, sampling, cancel)
            # (an engine that runs several requests keeps a record a request; else the engine's own is this one's)
            flight.view = gen if isinstance(gen, Generation) else None
            for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                yield "event", ev
            try:
                for t in gen:
                    if t is None:                   # heartbeat while the engine is quiet
                        last_print = self._progress(last_print, every=10.0, flight=flight)
                        yield "ping", None
                        continue
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                        self._log_prefill_complete(len(ids), first_token_at - flight.prefill_started, view=flight.view)
                    n += 1
                    is_think_end = self.think_end_id is not None and t == self.think_end_id
                    if in_think and t == self.think_end_id:
                        in_think = False
                        if n > think_budget:   # (later than token budget + 1: the engine retried a dropped close)
                            late = f", {n - think_budget - 1} token(s) late" if n > think_budget + 1 else ""
                            print(f"[mantic] thinking reached its budget ({think_budget} tokens): closed{late}, "
                                  "answering", flush=True)
                    if t in self.stop_ids:
                        finish = "stop"
                        raw_ids.append(t)
                        break
                    raw_ids.append(t)
                    control = self.nemo and parser.is_control(t)
                    # A real channel switch is outside the visible text. Finish
                    # the preceding UTF-8 sequence and any partial stop there.
                    if control:
                        text = detok.inc.decode(b"", final=True) if detok.inc else ""
                    else:
                        text = detok.push(t)
                    stopped = False
                    in_answer = parser.state == "content" if self.nemo else parser.state != "reasoning"
                    stops = self.stop_texts + (client_stops if in_answer else [])
                    if control or (is_think_end and parser.state == "reasoning"):
                        text, held, stops = held + text, "", []
                    if stops:
                        held += text
                        hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                        if hits:
                            cut, s = min(hits)
                            text, held, stopped = held[:cut], "", True
                            matched = s if s in client_stops and s not in self.stop_texts else None
                        else:               # keep back the longest tail that could still grow into a marker
                            k = max((j for s in stops for j in range(1, len(s))
                                     if held.endswith(s[:j])), default=0)
                            text, held = held[:len(held) - k], held[len(held) - k:]
                    if control:
                        evs = parser.feed(text, token=-1) if text else []
                        evs.extend(parser.feed("", token=t, think_end=is_think_end))
                    else:
                        evs = parser.feed(text, think_end=is_think_end, **({"token": t} if self.nemo else {}))
                    self._note(n, evs, flight)
                    last_print = self._progress(last_print, flight=flight)
                    for ev in evs:
                        yield "event", ev
                    if stopped:
                        finish = "stop"
                        break
                if self.nemo and detok.inc and not stopped:
                    held += detok.inc.decode(b"", final=True)
                if held:                    # the run ended on what only looked like a marker's start
                    for ev in parser.feed(held, **({"token": -1} if self.nemo else {})):
                        yield "event", ev
                    held = ""
                if cancel.is_set():
                    finish = "cancel"
            except EngineDied as e:
                finish = "error"
                note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                print(f"[mantic] {e}. {note} The next request starts the engine again."
                      f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                      flush=True)
                raise
            except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                finish = "error"
                print(f"[mantic] the engine reported an error: {e}", flush=True)
                raise
            finally:
                with self.status_lock:
                    flight.st["phase"] = "cancelling" if cancel.is_set() else "draining"
                    self._mirror()
                gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                #                                     fifo, so a stop-token break can't leave the shared engine
                #                                     queue mid-drain for the next request to read as its own DONE
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        finally:
            try:
                with self.status_lock:
                    if flight is not None:
                        # only this request's DONE counts: its own record's, or - an engine that keeps one for all -
                        # a new object there (the same one means no DONE arrived: death, error, disconnect)
                        own = flight.view.last if flight.view is not None else (
                            getattr(self.engine, "last", None)
                            if getattr(self.engine, "last", None) is not engine_last0 else None)
                        last = dict(own or {})
                        if self.nemo and finish == "length" and last.get("finish") == "stop":
                            finish = "stop"
                        # A successful zero-output request has no first-token boundary. Only its
                        # own DONE can confirm completion; cancelled/failed prefills stay partial.
                        if (first_token_at is None and last.get("finish") in {"stop", "length"}
                                and finish not in {"cancel", "disconnect", "error"} and not cancel.is_set()):
                            self._log_prefill_complete(len(ids), time.monotonic() - flight.prefill_started, last,
                                                       view=flight.view)
                        started = flight.st.get("started", time.time())
                        loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
                        hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                        self.history.append({
                            "projection": (sampling or {}).get("experimental_speed_projection") is not False
                            if loaded else None,
                            "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                            "api": (sampling or {}).get("_api"),
                            # the sampler settings the engine was given, and which of them the client sent itself (a
                            # sampled request keeps a draft only when its own draw picks the drafted token)
                            "sampling": {**{k: (sampling or {}).get(k) for k in SAMPLER_FIELDS
                                            if (sampling or {}).get(k) is not None}, "from_request": sent},
                            "prefill_tok_s": round((len(ids) - (last.get("reused") or 0)) / (last["prompt_ms"] / 1000), 1)
                            if last.get("prompt_ms") and len(ids) > (last.get("reused") or 0) else None,
                            "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                            "prompt_cache": last.get("cache"),
                            **{k: last[k] for k in ("joint_rounds", "peak_batch", "kv_bytes", "host_bytes",
                                                   "hot_ranks") if k in last},
                            "engine_generated": last.get("generated"),
                            "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                            "decode_tok_s": round((last["generated"] - 1) / (last["decode_ms"] / 1000), 1)
                            if n and (last.get("generated") or 0) > 1 and last.get("decode_ms") else None,
                            "hit_rate": hit_rate,
                            # DSpark's proposals this request: None without a DONE that says
                            "drafts_accepted": last.get("drafts_accepted"), "drafts_offered": last.get("drafts_offered"),
                            # ... and its verify steps (a phase-2 engine): tokens a step = engine_generated / spec_rounds
                            "spec_rounds": last.get("spec_rounds")})
                        history_entry = self.history[-1]
                        t = self.totals
                        t["requests"] += 1
                        t["prompt_tokens"] += len(ids)
                        t["reused"] += last.get("reused") or 0
                        t["output_tokens"] += n
                        t["prompt_ms"] += last.get("prompt_ms") or 0.0
                        if (last.get("generated") or 0) > 1 and last.get("decode_ms"):
                            t["decode_ms"] += last["decode_ms"]
                            t["decoded_intervals"] += last["generated"] - 1
                        t["drafts_accepted"] += last.get("drafts_accepted") or 0
                        t["drafts_offered"] += last.get("drafts_offered") or 0
                        if own is not None:                                # the engine's clock for THIS request
                            timings = request_timings(len(ids), n, last)
                            self.last_timings = dict(timings, at=int(time.time())) if timings else None
                        self.last_request_at = time.time()
                        now = time.time()
                        el = now - flight.st.get("started", now)
                        ft = flight.st.get("first_token")
                        rate = max(0, n - 1) / max(RATE_MIN_SPAN_S, now - ft) if ft else 0.0
                        hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                        print(f"[mantic] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                              f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                        if os.environ.get("MANTIC_DEBUG") and raw_ids:
                            print(f"[mantic] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                    if flight is not None:
                        self.flights = tuple(f for f in self.flights if f is not flight)
                    if acquired:
                        self._mirror()          # (the next request in flight is the one shown; none: idle)
                    else:
                        self.status["queued"] -= 1
                if diagnostic and acquired_at is not None:
                    measurement = {
                        "request_id": request_id,
                        "prepare_ms": (queued_at - received_at) * 1000,
                        "queue_ms": (acquired_at - queued_at) * 1000,
                        "service_ms": (time.monotonic() - acquired_at) * 1000,
                        "first_token_ms": (first_token_at - received_at) * 1000 if first_token_at is not None else None,
                    }
                    timings = {**(timings or {}), "server": measurement}
                    if history_entry is not None:
                        with self.status_lock:
                            history_entry["server_timings"] = measurement
            finally:
                # Finalize this request's status, last DONE and timings before the
                # next waiter can replace shared engine/status state.
                admission.close()
                if acquired:
                    self.fifo.release()
        for ev in parser.finish():
            yield "event", ev
        yield "done", {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                       "invalid_tool": self.nemo and parser.invalid_call,
                       "timings": timings, "stop_sequence": matched if finish == "stop" else None}


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (ManticEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    native = int(last["generated"] if last.get("generated") is not None else generated)
    decoded = max(0, native - 1)
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "engine_generated": native, "decoded_intervals": decoded,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            **{k: round(last[k], 2) for k in ("draft_ms", "verify_ms", "spec_rounds", "joint_rounds",
                                             "peak_batch", "kv_bytes", "host_bytes", "hot_ranks") if k in last},
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set MANTIC_DEBUG=1 to enable."""
    if not os.environ.get("MANTIC_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[mantic] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# -------------------------------------------------------------------------------- API response formatting
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """Translate native events into OpenAI-compatible response chunks."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end (Strata #762)
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held = []
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel):
        if kind == "ping":
            yield None
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                if json_mode:
                    held.append(ev.text)
                    continue
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                del streamed[ev.call.id]
                continue
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            if held:
                yield chunk({"content": json_from_text("".join(held))})
            finish = "tool_calls" if calls and not streamed and not x.get("invalid_tool") and x["finish"] == "stop" else \
                {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield last


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last = [], [], {}, None
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed = set()
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                streamed.remove(ev.call.id)
                used_tool = True
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "tool_use" if used_tool and not streamed and not x.get("invalid_tool") and x["finish"] == "stop" else \
                "stop_sequence" if x.get("stop_sequence") else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt)
            reused = min(x.get("reused") or 0, len(ids))
            final = {"type": "message_delta", "delta": {"stop_reason": stop,
                                                        "stop_sequence": x.get("stop_sequence")},
                     "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                               "output_tokens": x["completion_tokens"]}}
            if req.get("_mantic_timings") is True and x.get("timings"):
                final["timings"] = x["timings"]
            yield "message_delta", final
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("timings"):
                msg["timings"] = e["timings"]
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("MANTIC_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; MANTIC_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("MANTIC_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class ClientGone(Exception):
    """The client closed its connection while a response that is sent whole was still being generated."""


def socket_closed(sock) -> bool:
    """The peer has closed `sock` (nothing left to read, end of stream). A client waiting for its response sends
    nothing, so a socket that is readable and gives no byte is one nobody listens on any more."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        return bool(readable) and sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except (OSError, ValueError):
        return True


def watched(items, sock, cancel, every: float = 1.0):
    """`items` - a response's pieces, None for a heartbeat - until the client is gone: then `cancel` is set, the
    generation is closed and ClientGone raised.  A streamed response learns that from its next write; one that is
    sent whole at the end had no way to, and its request ran to its token limit for nobody (a client that timed
    out and asked again waited behind it)."""
    last = time.monotonic()
    for item in items:
        now = time.monotonic()
        if now - last >= every:
            last = now
            if socket_closed(sock):
                cancel.set()
                items.close()
                raise ClientGone()
        yield item


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma)."""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def is_loopback(addr: str) -> bool:
    """A client on this PC itself (127.0.0.0/8, ::1, an IPv4-mapped 127.x).  A reverse proxy here - `tailscale serve`,
    nginx - makes every client look like this: give such a server an API key."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback or (ip.version == 6 and ip.ipv4_mapped is not None and ip.ipv4_mapped.is_loopback)


def cut_in_flight(svc: Service, engine, wait_s: float = 15.0, force: bool = False) -> str:
    """The server stops (shutdown_server): the requests in flight end now - STOP (each answer is cut at its next
    step), then up to `wait_s` for them to let go of the FIFO.  An engine that does not get there (a runaway: stuck
    in a kernel, deaf to STOP) or `force` is killed: the requests then end with an error and let go themselves.
    -> "idle" | "stopped" | "killed" | "stuck" (killed, and a request still did not end: the server ends anyway)."""
    with svc.status_lock:
        busy = bool(svc.status.get("busy"))
    if busy and not force and hasattr(engine, "stop"):
        engine.stop()
        if svc.fifo.acquire(timeout=wait_s):
            svc.fifo.release()
            return "stopped"
        print(f"[mantic] stopping: the engine did not stop the request in {wait_s:.0f} s - ending it", flush=True)
    if not (busy or force) or not hasattr(engine, "_end"):
        return "idle" if not busy else "stuck"
    engine._end("stopping: the engine is ended")
    if svc.fifo.acquire(timeout=20):
        svc.fifo.release()
        return "killed"
    return "stuck"


LOG_SECRET = re.compile(r"(?i)(api[_-]?key|bearer|x-api-key|authorization)([\s=:\"']+)([^\s\"',]+)")


def log_tail(path, since: int | None, max_bytes: int = 65536, api_key: str = "") -> dict:
    """GET /api/log: the engine log from byte `since` (None or past the end: the last `max_bytes`), whole lines, at most
    `max_bytes` (<= 1 MiB).  `next` is where the next call continues; `size` the file's size now.  The API key's
    values (and any `api_key=...` / Bearer tokens in a line) are masked."""
    max_bytes = max(64, min(int(max_bytes), 1 << 20))
    out = {"path": os.path.basename(path) if path else None, "size": 0, "since": 0, "next": 0, "text": "",
           "more": False}
    if not path:
        out["error"] = "this server has no engine log (no \"log\" in its config)"
        return out
    try:
        size = os.path.getsize(path)
        start = size - max_bytes if since is None or since < 0 or since > size else since
        start = max(0, start)
        with open(path, "rb") as f:
            f.seek(start)
            chunk = f.read(max_bytes + 1)
    except OSError as e:
        out["error"] = str(e)
        return out
    more = len(chunk) > max_bytes
    chunk = chunk[:max_bytes]
    if start > 0 and since is None:                     # (a tail: start at a whole line)
        nl = chunk.find(b"\n")
        if 0 <= nl < len(chunk) - 1:
            start += nl + 1
            chunk = chunk[nl + 1:]
    cut = chunk.rfind(b"\n") + 1                       # (whole lines only; the rest comes next time)
    if cut == 0 and not more and start + len(chunk) >= size:
        cut = len(chunk)                                # (the file's last line without its newline yet)
    text = chunk[:cut].decode("utf-8", "replace")
    text = LOG_SECRET.sub(lambda m: m.group(1) + m.group(2) + "***", text)
    for k in [x for x in (api_key or "").split(",") if len(x.strip()) >= 6]:
        text = text.replace(k.strip(), "***")
    out.update(size=size, since=start, next=start + cut, text=text, more=more or start + cut < size)
    return out


def gate(httpd) -> type:
    """The request handler of a server bound before the engine is ready: a handler class that serves `loading` answers
    until `httpd.handler` is set to the real one (serve(svc, httpd=...)).  One listening socket for the whole life,
    so a client never sees the port closed between the two."""
    def handler(request, client_address, server):
        cls = getattr(server, "handler", None) or loading_handler(server)
        return cls(request, client_address, server)
    return handler


def loading_handler(httpd) -> type:
    facts = getattr(httpd, "facts", None) or {}

    class Loading(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _json(self, code, obj, retry=None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if retry:
                self.send_header("Retry-After", str(retry))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                # 503 while loading (a client that reads 200 as "ready", e.g. a llama-swap health check, waits);
                # the body still says "loading" and how far, for Abyss Terminal
                self._json(503, {"status": "loading", "max_context": None, "model": facts.get("model"),
                                 "images": False, "api_key": bool(facts.get("api_key")), "defaults": {},
                                 "version": MANTIC_VERSION, "mcp_tools": False, "service": "mantic",
                                 "config": facts.get("config"), "load": load_progress()}, retry=5)
                return
            self._json(503, {"error": {"type": "overloaded_error", "message": "the model is still loading; "
                                       "GET /health says how far"}}, retry=15)

        def do_POST(self):
            self._json(503, {"error": {"type": "overloaded_error", "message": "the model is still loading; "
                                       "GET /health says how far"}}, retry=15)

        do_DELETE = do_PUT = do_OPTIONS = do_POST

    return Loading


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        # TCP_NODELAY on every connection: a stream's small SSE pieces (one token each) leave as they are written - with
        # Nagle's algorithm on, a piece waited for the client's ACK of the one before, up to 40 ms (the delayed ACK)
        # on a slow link (Maya #626's idea); the whole answers are one write, nothing changes for them
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it."""
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(MANTIC_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(MANTIC_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _key_given(self) -> bool:
            """The configured API key is in this request (Bearer or x-api-key), or none is configured."""
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            return bool(given) and any(hmac.compare_digest(given.encode(), k.encode()) for k in key_list(svc.api_key))

        def _authorized(self) -> bool:
            if self._key_given():
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            path = self.path.split('?')[0].rstrip('/')
            if path not in {'/health', '/status', '/v1/status', '/v1/models', '/models', '/props', '/slots', '/metrics'}:
                self._json(404, {'error': {'message': 'not found'}})
                return
            if path == '/metrics':
                if self._authorized():
                    self._json(200, svc.metrics(all_requests='requests=all' in self.path))
                return
            if path == '/health':
                rec = {k: v for k, v in svc.sampling_defaults.items() if k in ('temperature', 'top_p', 'top_k')}
                if svc.default_effort:
                    rec['reasoning_effort'] = effort_level(svc.default_effort) or svc.default_effort
                reloading = svc.reloading()
                info = getattr(svc.engine, "info", None) or {}
                precision = info.get("precision")
                self._json(200, {**({"precision": precision} if precision else {}),
                                 **({"drafter": info["draft"]} if info.get("family") == "nemochonk" and info.get("draft") else {}),
                                 'status': 'reloading' if reloading else 'ok', 'max_context': svc.engine.max_context, 'model': svc.model, 'images': svc.vision is not None, 'api_key': bool(svc.api_key), 'defaults': rec, 'version': MANTIC_VERSION, 'mcp_tools': False, 'service': 'mantic', 'config': svc.label.get('config'), 'load': load_progress() if reloading else None})
            else:
                if path == '/status':
                    with svc.status_lock:
                        s = dict(svc.status)
                    if s.get('busy') and (not s.get('first_token')):
                        s['prefill_phase'] = getattr(svc.engine, 'prefill_phase', None)
                    if s.get('busy') and getattr(svc.engine, 'cancel_phase', None):
                        s['phase'] = svc.engine.cancel_phase
                    now = time.time()
                    if s.get('busy'):
                        s['elapsed_s'] = round(now - s['started'], 1)
                        if s.get('first_token'):
                            s['tokens_per_s'] = round(svc._tok_s(), 1)
                            s['tokens_per_s_mean'] = round(svc._tok_s_mean(), 1)
                    for k in ('started', 'first_token'):
                        s.pop(k, None)
                    if not self._key_given():
                        s = {k: s[k] for k in ('busy', 'queued') if k in s}
                    self._json(200, s)
                elif path in ('/v1/models', '/models'):
                    if self._authorized():
                        loaded = not hasattr(svc.engine, 'alive') or svc.engine.alive()
                        model = {'id': svc.model, 'object': 'model', 'status': {'value': 'loaded'}, 'meta': {'n_ctx': svc.engine.max_context}, 'architecture': {'input_modalities': ['text', 'image'] if svc.vision is not None else ['text'], 'output_modalities': ['text']}}
                        self._json(200, {'object': 'list', 'data': [model] if loaded else []})
                elif path == '/props':
                    if self._authorized():
                        self._props()
                elif path == '/slots':
                    if self._authorized():
                        loaded = not hasattr(svc.engine, 'alive') or svc.engine.alive()
                        with svc.status_lock:
                            busy = max(int(bool(svc.status.get('busy'))), len(svc.flights))
                        slots = [{'id': i, 'n_ctx': svc.engine.max_context, 'is_processing': i < busy}
                                 for i in range(svc.fifo.capacity if isinstance(svc.fifo, FifoGate) else 1)]
                        self._json(200, slots if loaded else [])
                elif path == '/v1/status':
                    if self._authorized():
                        self._json(200, svc.v1_status())
                else:
                    self._json(404, {'error': {'message': 'not found'}})

        def do_POST(self):
            self._received_at = time.monotonic()
            if not self._authorized():
                return
            path = self.path.split('?')[0].rstrip('/')
            if path not in {'/v1/chat/completions', '/v1/messages'}:
                self._json(404, {'error': {'message': 'not found'}})
                return
            try:
                req = json.loads(self._body() or b'{}')
                if not isinstance(req, dict):
                    raise ValueError('the request body must be a JSON object')
                if svc.reloading():
                    why = 'the model is reloading with a new context size; try again in a minute'
                    body = json.dumps({'error': {'type': 'overloaded_error', 'message': why}}).encode()
                    self.send_response(503)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Retry-After', '30')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == '/v1/chat/completions':
                    self._openai(req)
                elif path == '/v1/messages':
                    self._anthropic(req)
                else:
                    self._json(404, {'error': {'message': 'not found'}})
            except BadBody as e:
                self._json(e.status, {'error': {'type': 'invalid_request_error', 'message': str(e)}})
            except jinja2.TemplateError as e:
                # The model's chat template refused the messages (a role it does not know, a tool name it does not
                # take, an effort it cannot spell). It is no ValueError: uncaught, the connection closed without a
                # response and the client saw a network failure - and sent the same request again.
                if not self.answer_started:
                    self._json(400, {'error': {'type': 'invalid_request_error',
                                               'message': f'the chat template refused the request: {e}'}})
            except ValueError as e:
                self._json(400, {'error': {'type': 'invalid_request_error', 'message': str(e)}})
            except EngineDied as e:
                self._json(503, {'error': {'type': 'server_error', 'message': f'{e}; the next request restarts it'}})
            except EncoderError as e:   # (the picture encoder's own failure, before any answer: serve/vision.py)
                if not self.answer_started:
                    self._json(503, {'error': {'type': 'server_error', 'message': str(e)}})
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                traceback.print_exc()
                if not self.answer_started:
                    self._json(400, {'error': {'type': 'invalid_request_error', 'message': f'malformed request ({type(e).__name__}: {e})'}})

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive():
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     # (the requests it runs at once: /slots lists as many)
                     "total_slots": svc.fifo.capacity if isinstance(svc.fifo, FifoGate) else 1,
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Mantic " + str(version)
            self._json(200, props)






        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _diagnostic_request(self, req):
            req = {k: v for k, v in req.items() if k not in ("_mantic_timings", "_mantic_request_id")}
            if svc.nemo:
                for key in NEMO_SAMPLING:
                    if req.get(key) is not None:
                        req[key] = nemo_sampler_value(key, req[key])
            if self.headers.get("X-Abyss-Timings") != "1":
                return req
            request_id = self.headers.get("X-Abyss-Request-ID", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id):
                request_id = None
            return {**req, "_mantic_timings": True, "_mantic_request_id": request_id}

        def _openai(self, req):
            req = self._diagnostic_request(svc.with_shared(req, "openai"))
            req["_api"] = "openai"   # the Monitor's request table
            messages, tools, kw = openai_to_messages(req, dsv4=getattr(svc.template, "dsv4", False),
                                                    nemo=svc.nemo)
            max_new = svc.output_limit(req)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
            req.update(_received_at=self._received_at, _images=kw["_images"], _prefill=kw["_prefill"])
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            run = None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                try:
                    return self._json(200, openai_collect(watched(chunks, self.connection, cancel)))
                except ClientGone:
                    return
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")




        def _anthropic(self, req):
            req = self._diagnostic_request(svc.with_shared(req, "anthropic"))
            req["_api"] = "anthropic"
            messages, tools, kw = anthropic_to_messages(req, dsv4=getattr(svc.template, "dsv4", False),
                                                       nemo=svc.nemo)
            max_new = svc.output_limit(req, openai=False)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
            req.update(_received_at=self._received_at, _images=kw["_images"], _prefill=kw["_prefill"])
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                try:
                    return self._json(200, anthropic_collect(watched(events, self.connection, cancel)))
                except ClientGone:
                    return
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (MANTIC_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)


SERVER_ENV = ("MANTIC_ENGINE_STALL_S", "MANTIC_HTTP_BACKLOG", "MANTIC_MAX_BODY_MIB", "MANTIC_SHUTDOWN_WAIT_S")
# ... read by this server at the moment they matter (the thinking budget's floor, the shutdown's waits): the config's
# values reach it the same way (MANUAL lists MANTIC_THINK_RESERVE as a config setting; they went to the engine only)
SERVER_ENV_LATE = ("MANTIC_THINK_RESERVE", "MANTIC_ENGINE_QUIT_S",
                   "MANTIC_ENGINE_CANCEL_GRACE_S", "MANTIC_ENGINE_DRAIN_S")
# every one of them is a number: a value that is not one is dropped here, with a line, instead of a float() / int() at
# shutdown or in a request (`MANTIC_ENGINE_QUIT_S=50s` ended the server with a traceback)
SERVER_ENV_INT = ("MANTIC_HTTP_BACKLOG", "MANTIC_MAX_BODY_MIB", "MANTIC_THINK_RESERVE")


def clean_server_env() -> list[str]:
    """Drops the server's own MANTIC_* settings whose value is not a number (an int where one is read as int), so the
    default applies; returns what was dropped, for the log."""
    bad = []
    for k in SERVER_ENV + SERVER_ENV_LATE:
        v = os.environ.get(k)
        if v is None or v.strip() == "":
            continue
        try:
            n = float(v)
            if k in SERVER_ENV_INT:
                os.environ[k] = str(int(n))
        except ValueError:
            bad.append(f"{k}={v!r}")
            del os.environ[k]
    return bad


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S
    for k in SERVER_ENV + SERVER_ENV_LATE:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            os.environ[k] = str(v)
    for what in clean_server_env():
        print(f"[mantic] {what} is not a number: ignored (the default applies)", flush=True)
    ENGINE_STALL_S = _stall_seconds()
    Server.request_queue_size = _backlog()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux may end the engine when memory runs out.
    Report tight headroom at startup."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[mantic] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + "Linux may stop the engine in the middle of an answer. "
              + "Close other programs and check the expert RAM budget in mantic.yaml.", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095, httpd=None) -> ThreadingHTTPServer:
    """The HTTP server on `host:port`, serving on a thread - or, with `httpd` (bound before the engine started,
    answering "loading"), that one from now on with the real handler."""
    svc.start_telemetry()
    if httpd is not None:
        httpd.handler = make_handler(svc)
        return httpd
    httpd = Server((host, port), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def bind_early(host: str, port: int, facts: dict | None = None) -> ThreadingHTTPServer:
    """The port, bound and answering before the engine loads: GET /health says "loading" and how far (LOADING), every
    other request gets 503 + Retry-After.  serve(svc, httpd=...) puts the real handler in.  OSError: the port is taken."""
    httpd = Server((host, port), None)
    httpd.RequestHandlerClass = gate(httpd)
    httpd.facts = dict(facts or {})
    httpd.handler = None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


SAMPLER_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed")   # (a request record's "sampling")
# A request's sampling is applied as it is given (the configuration's `sampling` block for what it leaves out): a
# top_p of 1.0 is no nucleus and a top_k of 0 no top-k - the whole vocabulary, DeepSeek's recommended sampling for
# V4.1 (temperature 1.0, top_p 1.0).  From 14 to 18 Nov 2026 a 1.0 was served as a 0.95 nucleus (README, "Sampling").
SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection",
               "uncensor")


NEMO_SAMPLING = ("temperature", "top_p", "min_p", "top_k", "seed")


def nemo_sampler_value(key, value):
    if key in ("temperature", "top_p", "min_p"):
        # Match the worker's float32 range before starting an HTTP stream.
        maximum = float.fromhex("0x1.fffffep127") if key == "temperature" else 1
        if (type(value) not in (int, float) or not 0 <= value <= maximum or
                (value == 0 and key == "top_p") or 0 < value < 2**-126):
            bounds = {"temperature": ">= 0", "top_p": "in (0, 1]", "min_p": "in [0, 1]"}
            raise ValueError(f"{key} must be a finite float32 number {bounds[key]}")
        return float(value)
    maximum = 262144 if key == "top_k" else (1 << 64) - 1
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{key} must be an integer between 0 and {maximum}")
    return value


def clean_shared_defaults(d, *, nemo=False) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if effort_level(value) is None:
                raise ValueError("reasoning_effort: none, low, high or max")
            value = effort_level(value)
        elif nemo and key in NEMO_SAMPLING:
            value = nemo_sampler_value(key, value)
        elif nemo and key == "max_tokens":
            if type(value) is not int or value <= 0:
                raise ValueError("max_tokens must be a positive integer")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "min_p":                            # the Chat's Min-p (the Creative preset's 0.05)
            if not number or not 0 <= value < 1:
                raise ValueError("min_p: 0 <= min_p < 1")
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= 64:
                raise ValueError("top_k: an integer 0..64 (0: no top-k, the whole vocabulary)")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key in ("experimental_speed_projection", "uncensor"):
            if not isinstance(value, bool):
                raise ValueError(f"{key}: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p", "min_p") else value
    return out


def fresh_seed() -> int:
    """A seed for a request that names none (Service.run): positive, and inside what the engine's line parses."""
    return secrets.randbelow((1 << 62) - 1) + 1


def penalties_asked(sampling: dict | None) -> bool:
    """A repetition, frequency or presence penalty that would change the draw (ManticEngine.sampling_keys sends
    them; the DS4.1 engine reads none of them)."""
    s = sampling or {}
    def number(key, neutral):
        v = s.get(key)
        return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != neutral
    return number("repetition_penalty", 1.0) or number("frequency_penalty", 0.0) or number("presence_penalty", 0.0)


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed, max_tokens.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if cfg.get("checkpoint") == "nemochonk" and key in NEMO_SAMPLING:
            try:
                out[key] = nemo_sampler_value(key, value)
            except ValueError as exc:
                raise SystemExit(f"[mantic] config sampling.{exc}") from exc
        elif key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[mantic] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[mantic] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[mantic] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= 64:
                raise SystemExit(f"[mantic] config sampling.top_k={value!r}: the sampled path takes 0 (no top-k: the "
                                 "whole vocabulary) or an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[mantic] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[mantic] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[mantic] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[mantic] config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "max_tokens":
            if type(value) is not int or value <= 0:
                raise SystemExit(f"[mantic] config sampling.max_tokens={value!r}: expected a positive integer")
            out[key] = value
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[mantic] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key in ("experimental_speed_projection", "uncensor"):
            if not isinstance(value, bool):
                raise SystemExit(f"[mantic] config sampling.{key}={value!r}: expected true or false (the default for "
                                 "requests that leave it out, when the engine has the vector / the edit)")
            out[key] = value
        else:
            print(f"[mantic] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def shutdown_server(httpd, engine, svc):
    """Release the listener and engine, including a partially initialized server."""
    try:
        if svc is not None:
            # A stop (`podman stop`, Ctrl+C, the screen's Stop; svc.quit) ends the requests in flight NOW, each answer
            # cut at its next step, and refuses the ones still queued.  (Until 27 Nov 2026 a request first closed its
            # thinking and answered, for up to 40 s: the stop waited for the model.)  STOP goes out before the listener
            # closes - its accept loop takes up to half a second to notice - and only when the cut requests have let
            # go does QUIT follow, so their last lines are read by them and not by close().  An engine that does not
            # stop them in MANTIC_SHUTDOWN_WAIT_S seconds (15) is killed.
            svc.stopping = True
            how = cut_in_flight(svc, engine, float(os.environ.get("MANTIC_SHUTDOWN_WAIT_S", "15") or 15),
                                force=svc.quit.is_set() and svc.quit_force)
            if how != "idle":
                print(f"[mantic] stopping: the request in progress was {'cut' if how == 'stopped' else 'ended with the engine'}",
                      flush=True)
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
    finally:
        if svc is not None and svc.vision is not None:
            svc.vision.close()
        if engine is not None and hasattr(engine, "close"):
            engine.close()


def start_vision(cfg: dict, engine) -> Vision | None:
    """The image encoder when the configuration names a projector (mmproj_file, mantic_config.load) and the engine
    reads images (its INFO images=1: the pack's image router bias is loaded); None otherwise.  The helper process
    itself starts with the first picture."""
    if not cfg.get("mmproj_file"):
        return None
    if (getattr(engine, "info", {}) or {}).get("images") != 1:
        print("[mantic] images: off - the engine has no image router bias for this pack (exp_probs_b_vl.f32)",
              flush=True)
        return None
    vision = Vision(cfg["vision_exe"], cfg["mmproj_file"], cfg["vision_model"], cfg["vision_dir"])
    engine.image_dir = vision.dir
    print(f"[mantic] images: on (JPEG and PNG as base64 data: URLs; the encoder: {Path(cfg['mmproj_file']).name})",
          flush=True)
    return vision


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "mantic"], default="mock")
    ap.add_argument("--config", help="mantic engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by mantic_config")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("MANTIC_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); several separated by "
                         "commas; also $MANTIC_API_KEY")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # Notepad adds a BOM
    if any(cfg.get(k) for k in ("vision", "mcp_servers", "mcpServers", "layer_split")):
        ap.error("MCP execution and layer splitting are disabled, and pictures are read "
                 "with mmproj_file (not a vision entry)")
    apply_server_env(cfg)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    httpd = engine = svc = None
    stopping = False
    interrupted = None

    def on_stop(signum, frame):
        nonlocal stopping, interrupted
        if stopping:
            return
        stopping = True
        interrupted = signum
        raise KeyboardInterrupt

    # Install before model loading, and keep both handlers through cleanup.
    previous = {sig: signal.signal(sig, on_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        try:                                                # before the minutes of loading: the port, bound now - /health
            httpd = bind_early(a.host, a.port, {            # says "loading" and how far until the engine is ready
                "model": cfg.get("model_name"), "api_key": a.api_key or cfg.get("api_key", ""),
                "config": Path(a.config).name if a.config else None})
        except OSError:
            ap.error(f"port {a.port} is already in use - is another server already running? "
                     f"Close it, or start this one with a different --port")
        if cfg.get("tokenizer"):
            a.tokenizer = cfg["tokenizer"]
        tok = ByteTokenizer()
        tpath = Path(a.tokenizer)
        nemo = cfg.get("checkpoint") == "nemochonk"
        if nemo:
            tok = Tekken(tpath / "tekken.json")
        elif a.engine == "mantic" and not (tpath / "vocab.json").exists():
            ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
        elif (tpath / "vocab.json").exists():
            import mantic_tokenizer as ST
            tok = ST.Tokenizer.from_dir(tpath)              # with the pack's own pre-tokenizer (GLM: glm4, #27)
        if a.engine == "mantic":
            if not cfg:
                ap.error("--engine mantic needs --config")
            env = child_env(cfg)
            sampling_defaults = sampling_defaults_from_config(cfg)
            pretty = [f"max_context={cfg.get('max_context', 'engine default')}"]
            pretty.extend(f"sampling.{k}={v}" for k, v in sampling_defaults.items())
            print(f"[mantic] config: {', '.join(pretty)}", flush=True)
            print("loading the model ...", flush=True)
            engine = ManticEngine(cfg["exe"], engine_args(cfg), cwd=cfg.get("cwd"), log=cfg.get("log"), env=env)
            warn_tight_ram(engine.info.get("arena_mib"))
        else:
            # (as many requests at once as the real engine keeps sessions)
            greeting = ("[THINK]Thinking about it.[/THINK]Hello from the mock engine.</s>" if nemo else
                        "Thinking about it.</think>\n\nHello from the mock engine.")
            engine, sampling_defaults = MockEngine(tok, a.script or [greeting],
                max_context=cfg.get("max_context", 32768) if nemo else 32768,
                parallel=cfg.get("nemochonk_sessions", 4) if nemo else 4), {}
        # the model's own chat template (exported with its tokenizer), else the original model's
        tpl = Path(cfg["nemo_template"]) if nemo and cfg.get("nemo_template") else tpath / "chat_template.jinja"
        bos_id = (getattr(tok, "special_ids", None) or {}).get("tokenizer.ggml.bos_token_id")
        bos = tok.tokens[bos_id] if isinstance(bos_id, int) and 0 <= bos_id < len(tok.tokens) else ""
        # a V4.1 pack (iq_pack.py writes engram.txt for deepseek41 only), relative to the engine's working directory
        dsml41 = (Path(cfg.get("cwd") or ".") / engine_model_path(cfg.get("args") or []) / "engram.txt").exists()
        template = (NemoTemplate(tpl) if nemo else
                    ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja", bos_token=bos, dsml41=dsml41))
        svc = Service(engine, tok, template,
                      model_name=cfg.get("model_name", "ds41"),
                      sampling_defaults=sampling_defaults,
                      fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
        if a.engine == "mantic":
            svc.vision = start_vision(cfg, engine)
        if cfg.get("reasoning_effort"):
            try:
                effort_kwargs(cfg["reasoning_effort"])
            except ValueError as e:
                raise SystemExit(f"[mantic] config reasoning_effort: {e}")
            svc.default_effort = cfg["reasoning_effort"]
            print(f"[mantic] thinking level when a request names none: {effort_level(svc.default_effort) or 'none'}"
                  f"{'' if effort_level(svc.default_effort) == svc.default_effort else f' (the config says {svc.default_effort})'}",
                  flush=True)
        # the run config's `thinking_budget`: absent - none fixed (DeepSeek's reasoning runs as long as the output
        # allows: it is closed only where the answer's quarter of max_tokens begins); tokens; 0 - never closed
        budget = cfg.get("thinking_budget")
        svc.think_budget = (None if budget is None else int(budget or 0)) if svc.think_end_id is not None else 0
        if svc.think_budget is None:
            print("[mantic] thinking budget: none fixed (reasoning is closed only where the last quarter of "
                  "max_tokens, kept for the answer, begins)", flush=True)
        elif svc.think_budget:
            print(f"[mantic] thinking budget: {svc.think_budget} tokens (then the answer)", flush=True)
        svc.api_key = a.api_key or cfg.get("api_key", "")
        svc.allow_shutdown = cfg.get("allow_shutdown", True) is not False
        svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
        svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
        if cfg.get("backend") == "hip":                     # AMD: those cards from sysfs, never NVML's card 0 (issue #14)
            nodes = {g["index"]: g for g in amd_gpu_nodes()}
            svc.amd_gpus = [(i, nodes[i]["pci"] if i in nodes else None, nodes[i]["arch"] if i in nodes else "")
                            for i in (hip_gpu_list(cfg) or [0])]
        cards = hip_gpu_list(cfg) if cfg.get("backend") == "hip" else gpu_list(cfg)
        if a.engine == "mantic":                            # the cards' roles and the iGPU lane's Radeon (the Monitor)
            svc.gpu_roles = gpu_roles(cfg, cards or [0])
            svc.igpu = igpu_lane_device(cfg, cards or [0])
        if a.config:
            svc.config_path = str(Path(a.config).resolve())  # a context change from the dashboard is saved there
        args = [str(x) for x in cfg.get("args") or []]
        if "--glm-pack" in args[:-1]:                       # the model's folder: the pack's parent holds its GGUF files
            pack = Path(args[args.index("--glm-pack") + 1]).resolve()
            svc.model_dir = pack.parent
            try:                                            # (or the folder its shard manifest names: --coder's IQ2_XXS/)
                rows = (pack / "shards.txt").read_text().splitlines()[1:]
                if rows:
                    svc.model_dir = Path(rows[0].split("\t")[1]).parent
            except (OSError, IndexError):
                pass
            threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(svc.model_dir)),
                             daemon=True).start()
        if nemo:
            svc.model_dir = tpath
            svc.trained_context = 1048576
            from tools.nemochonk import label
            name = "NemoChonk Nano 95B-A7B" + (" Derisked" if cfg.get("nemochonk_derisked") else "")
            quant = label(cfg)
        else:
            name, quant = model_label(svc.model_dir)
        # the quant: the GGUF name's, else the installer's pick (its model list's name: "Maya-S-v2-IQ2_XXS", "EXL3-3.05bpw")
        svc.label = {"display_name": name or (cfg.get("installer") or {}).get("quant") or None,
                     "quant": quant or (cfg.get("installer") or {}).get("quant") or None,
                     "config": Path(a.config).name if a.config else None,
                     "backend": (cfg.get("backend") or "cuda") if a.engine == "mantic" else "mock"}
        svc.drives = model_drives(cfg, svc.model_dir) if a.engine == "mantic" else None
        svc.log_path = cfg.get("log") if a.engine == "mantic" else None   # (GET /api/log)
        httpd = serve(svc, host=a.host, port=a.port, httpd=httpd)
        here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
        print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
              f"context {engine.max_context} tokens"
              f"{', API key required' if svc.api_key else ''})", flush=True)
        selector = f" --model {cfg['model']}" if nemo and cfg.get("model") else ""
        print(f"       CLI: ./mantic chat{selector} --port {a.port}", flush=True)
        if a.host not in ("127.0.0.1", "localhost", "::1"):
            # issue #26: reachable from other devices - say at which address, and what can still block it
            ips = lan_addresses()
            for ip in ips:
                print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
            if not ips:
                print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
            if not svc.api_key:
                print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                      "to the config (clients send it as their API key)", flush=True)
        while not svc.quit.wait(0.5):
            pass
    except KeyboardInterrupt:
        print("[mantic] stopping: the engine ends", flush=True)
        if interrupted is None:
            interrupted = signal.SIGINT
    finally:
        stopping = True
        try:
            shutdown_server(httpd, engine, svc)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return 130 if interrupted == signal.SIGINT else 0


if __name__ == "__main__":
    sys.exit(main())
