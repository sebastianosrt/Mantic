"""./mantic.sh: pick a model, set up what it still needs, start it, and watch it - on one screen.

    ./mantic.sh                 Enter starts a model, `d` downloads one, `a` adds a folder of shards
    ./mantic.sh --port 18031    ... on another port than the file's

A model that was never served here gets its pack built and its prefill calibration measured first
(tools/setup_model.py); then Mantic starts detached and the screen becomes its dashboard: the numbers of GET /metrics
and, behind Tab, the server's output. `q` leaves the screen with Mantic running (./mantic.sh opens the dashboard of a
running Mantic again), `s` or Ctrl+C stops it after a question.

The flow (`flow`, below) is plain code on a thread of its own: it talks to the screen through a Bridge
(cli/tui_bridge.py), so every step is the function a script would call. The screen is laid out like binsider
(github.com/orhun/binsider): the steps as tabs along the top, the logo, a card with what runs now, the output in a
box below it, a question in a box of its own, the keys in the bottom border. Textual (MIT) draws it.

The screen is adapted from Project Maya's tools/setup_tui.py (MIT, Copyright (c) 2026 Peasant Smith and the Project
Maya contributors, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, RichLog, Static
from textual.widgets.option_list import Option

import mantic_config
from mantic_config import MODELS, MODEL_NAME, OWN_ENGRAM, SHARD, load, model_files
from cli.tui_bridge import TAIL, Bridge, LoadWatch, describe
from cli.tui_dash import Dashboard
from cli.tui_look import (ACCENT, ACCENT_TEXT, DANGER, EDGE, FAINT, INK, LINE, MUTED, OK, OK_TEXT, SETUP_CSS, THEME,
                          TINT, WARN, Card, EntryScreen, Output, StopScreen, clock, hints, serving_card, setup_card,
                          splash, styled, title)
from tools import restore_assets, setup_model
from tools.hub_download import disk_space
from tools.flash1214 import LAYOUTS

# the flow's steps as tabs, then Mantic running: its dashboard, its log
STEPS = {1: "Model", 2: "Pack", 3: "Calibration", 4: "Start", 5: "Dashboard", 6: "Log"}
PICK, PACK, CALIBRATE, START, SERVE, LOG = 1, 2, 3, 4, 5, 6
SERVICE = "mantic"                                          # the service's container (tools/launch.py)
READY = re.compile(r"(?:^|\s|\x1b\[[0-9;]*m)ready: http")      # the server's "ready:" line, wherever it sits in the chunk
PROBE_S = 3.0                                       # while it loads: ask /health this often (a missed "ready:" line)
DONE = re.compile(r"\] done: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)")   # the server, after an answer
HASHING = re.compile(r"hashing the model files: ([\d.]+) of ([\d.]+) GB")     # tools/prepare_assets.py
TRANSFER = re.compile(r"(Downloading|Verifying) (\d+/\d+) (\d+)/(\d+) bytes")
MEASURED = re.compile(r'^\{"name": "agent\d+", "repetition": \d+')            # tools/bench_ds41_prefill.py, a run
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
DRAIN_S, IDLE_DRAIN_S = 0.05, 0.25                        # the flow's events: looked for this often / when quiet
TICK_S, IDLE_TICK_S = 0.12, 1.0                        # the card's timer: a spinner moving / only seconds counting
STOP_S = 60                                                 # what a stop gives the service before it is ended


def root() -> Path:
    return Path(mantic_config.ROOT)


def is_ready(line: str) -> bool:
    return bool(READY.search(line)) or "engine is running again" in line


def health_ok(api: str) -> bool:
    """The server answers /health with 200: the model is loaded (api: http://host:port/v1)."""
    import urllib.request
    try:
        with urllib.request.urlopen(api.rstrip("/").removesuffix("/v1") + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:                                # noqa: BLE001 - not up yet (503 while it loads)
        return False


# ------------------------------------------------------------------------------------------------ what the flow knows
def running_service():
    """The checkpoint the running Mantic serves ("base" when its container does not say), or None: none runs."""
    try:
        out = subprocess.run(["podman", "ps", "--filter", f"name=^{SERVICE}$", "--format", "json"],
                             capture_output=True, text=True, timeout=20)
        found = json.loads(out.stdout or "[]") if out.returncode == 0 else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not found:
        return None
    return (found[0].get("Labels") or {}).get("local.ds41.checkpoint") or "base"


def stop_service(name: str = SERVICE) -> None:
    subprocess.run(["podman", "stop", "--time", str(STOP_S), name], capture_output=True)


def service_gone(name: str = SERVICE, seconds: float = STOP_S + 30) -> bool:
    """Wait until the container is gone (its output ends a moment before Podman has removed it)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if subprocess.run(["podman", "container", "exists", name], capture_output=True).returncode != 0:
            return True
        time.sleep(0.5)
    return False


def service_info(cfg: dict) -> dict:
    """What the screen shows of a service and where it reads its numbers."""
    host = "127.0.0.1" if cfg.get("host") in ("0.0.0.0", "", "::", None) else cfg["host"]
    base = f"http://{host}:{cfg['port']}"
    quant = None
    engram = cfg.get("engram")
    try:
        shards, tables = model_files(cfg)
        quant = (mantic_config.nemochonk.label(cfg) if cfg.get("checkpoint") == "nemochonk" else
                 setup_model.quant_label(SHARD.fullmatch(shards[0].name)["prefix"]))
        engram = setup_model.engram_label(tables) or engram
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if cfg.get("checkpoint") == "nemochonk":
        engram = None
    return {"model": cfg.get("model", "base"), "quant": quant, "engram": engram, "context": cfg.get("max_context"),
            "api": base + "/v1", "metrics": base + "/metrics", "key": (cfg.get("api_key") or "").split(",")[0],
            "log": cfg.get("log"), "gpus": [0], "vram": {0: 24}}


def model_folders(config):
    """Resolve names without trying to open each model's shards or vision assets."""
    base = load(config, model="base", engram=OWN_ENGRAM)
    folders = {name: base[spec.get("key", "model_dir")] for name, spec in MODELS.items()}
    return base, {**folders, **base.get("models", {})}


def model_rows(config) -> list:
    """The models of a configuration - the built-in ones, then `models:` - with what each needs before a start."""
    rows = []
    _, folders = model_folders(config)
    for name, folder in folders.items():
        if name in MODELS and not Path(folder).is_dir():
            continue
        row = {"name": name, "quant": setup_model.quant_label(MODELS[name]["prefix"]) if name in MODELS else "",
               "bytes": None, "steps": [], "blocked": None, "folder": None}
        try:
            cfg = load(config, model=name)
            row["folder"] = cfg["model_dir"]
            if not Path(cfg["model_dir"]).is_dir():
                row["blocked"] = "its folder is missing"
            else:
                shards, _ = model_files(cfg)
                row["quant"] = (mantic_config.nemochonk.label(cfg) if cfg.get("checkpoint") == "nemochonk" else
                                setup_model.quant_label(SHARD.fullmatch(shards[0].name)["prefix"]))
                row["bytes"] = sum(p.stat().st_size for p in shards if p.is_file())
                row["steps"], row["blocked"] = setup_model.pending(cfg)
        except (OSError, ValueError) as e:
            row["blocked"] = str(e)
        rows.append(row)
    return rows


def engram_rows(config, model: str) -> list:
    """The Engram tables a model can read - the checkpoint's own, then `engrams:` - each with what the model needs
    before a start with it; `default` marks the one a start reads when none is chosen (mantic.yaml's `engram:`)."""
    base = load(config, model="base", engram=OWN_ENGRAM)
    preferred = setup_model.configured(config).get("engram", OWN_ENGRAM)
    rows = []
    own_only = False
    for name in (OWN_ENGRAM, *base.get("engrams", {})):
        row = {"name": name, "quant": "", "bytes": None, "steps": [], "blocked": None, "where": None,
               "default": name == preferred}
        try:
            cfg = load(config, model=model, engram=name)
            if cfg["checkpoint"] == "nemochonk":
                row["steps"], row["blocked"] = setup_model.pending(cfg)
                return [dict(row, default=True)]
            own_only = cfg["checkpoint"] == "1214"
            if own_only:
                row["default"] = True
            _, tables = model_files(cfg)
            row["where"] = str(tables[0] if len(tables) == 1 else tables[0].parent)
            row["quant"] = setup_model.engram_label(tables)
            row["bytes"] = sum(p.stat().st_size for p in tables if p.is_file())
            row["steps"], row["blocked"] = setup_model.pending(cfg)
        except (OSError, ValueError) as e:
            row["blocked"] = str(e)
        rows.append(row)
        if own_only:
            break
    return rows


def engram_option(row: dict) -> tuple:
    size = f"{row['bytes'] / 1e9:,.0f} GB" if row["bytes"] else "–"
    about = (row["where"] or "") + (f" - {row['blocked']}" if row["blocked"] else "")
    name = "own" if row["name"] == OWN_ENGRAM and row["quant"] in ("Q5_K", "Q6_K") else row["name"]
    return (f"{name:<14} {row['quant']:<8} {size:>7}   {'default' if row['default'] else '':<7}",
            state_text(row), about)


def state_text(row: dict) -> str:
    if row["blocked"]:
        return "folder missing" if row["blocked"] == "its folder is missing" else "cannot start"
    return "first run: " + " and ".join(row["steps"]) if row["steps"] else "ready"


def row_option(row: dict) -> tuple:
    size = f"{row['bytes'] / 1e9:,.0f} GB" if row["bytes"] else "–"
    about = (f"{row['folder'] or ''}" + (f" - {row['blocked']}" if row["blocked"] else
                                         " - its pack is built and its prefill measured before it starts"
                                         if "pack" in row["steps"] else
                                         " - its prefill is measured on the GPU before it starts"
                                         if row["steps"] else ""))
    return (f"{row['name']:<14} {row['quant']:<24} {size:>7}", state_text(row), about)


# ------------------------------------------------------------------------------------------------ the flow
class Quit(Exception):
    """Quit was picked: the screen closes, nothing runs."""


def download_model(ui, config):
    """Restore a model for launch or just its shared companion."""
    catalog = restore_assets.catalog()
    models = list(catalog["models"].items())
    width = max(len(spec["label"]) for _, spec in models)
    options = []
    for model, spec in models:
        label = spec["label"]
        try:
            plan = restore_assets.inventory(config, model, entries=catalog)
            size = sum(a.size for a in plan.files)
            options.append((label.ljust(width), f"{size / 1e9:.1f} GB", str(plan.folder)))
        except (OSError, ValueError) as e:
            options.append((label, "unavailable", str(e)))
    pick = ui.choose("Download a model", ["Sizes include required companions. Existing files are verified."],
                     options + [("Back", None, "")], 0, keys={"b": len(options)})
    if pick == len(options):
        return None
    model, spec = models[pick]
    label = spec["label"]
    plan = restore_assets.inventory(config, model, entries=catalog)
    layout = LAYOUTS.get(model)
    extra = 0
    if layout and layout.maya:
        from tools.maya_companions import cache_bytes
        extra = cache_bytes(plan.folder.parent, any(a.filename in layout.vision for a in plan.files))
    space = disk_space(plan.files, reservations=[(plan.folder.parent, extra)]) if extra else disk_space(plan.files)
    if plan.checkpoint == 1214:
        destination = f"{plan.folder}\nCompanion files go in its parent folder."
    else:
        destination = "\n".join(dict.fromkeys(str(a.path.parent) for a in plan.files))
    purpose = "needed" if extra else "to download"
    summary = "\n".join(f"{need / 1e9:.2f} GB {purpose} · {free / 1e9:.2f} GB free"
                        + (f" on {where}" if len(space) > 1 else "") for where, need, free in space)
    if extra:
        summary += f"\nIncludes {extra / 1e9:.2f} GB for the shared Maya companion cache."
    if any(need > free for _, need, free in space):
        ui.ask(f"Insufficient disk space for {label}.\n{summary}", ["Back"], "Back")
        return None
    action = "Download and verify the companion?" if plan.companion_only else "Download, verify, prepare and start?"
    question = f"{label}\n{destination}\n{summary}\n{action}"
    if ui.ask(question, ["y", "n"], "n") != "y":
        return None
    ui.say(f"Restoring {label} ...")
    code = command(ui, [sys.executable, "-m", "tools.restore_assets", "--config", str(config), "--model", model])
    if code:
        ui.ask("Download or verification failed. See the output above. Press d again to resume.", ["Back"], "Back")
        return None
    if restore_assets.inventory(config, model) != plan:
        raise ValueError("The configured model files changed. Reload the picker.")
    ui.ok(f"Verified {label}")
    return None if plan.companion_only else plan.model


def add_model(ui, config):
    """`a`: a folder of shards as a model of mantic.yaml -> its name (None: given up)."""
    base, known = model_folders(config)

    def folder_problem(value):
        if not value:
            return "type the folder's path (Tab completes it)"
        found = setup_model.inspect_folder(value, base["model_dir"])
        same = [name for name, folder in known.items() if Path(folder) == found["folder"]]
        return f"that folder is the model {same[0]} already" if same else None

    def name_problem(value):
        if not MODEL_NAME.fullmatch(value) or value in MODELS or value in mantic_config.RESERVED_MODELS:
            return "lowercase letters, digits, '.', '_' and '-' (at most 40), and not a built-in model's name"
        return f"{value} is a model already" if value in known else None
    folder = ui.text("Add a model folder",
                     "Choose NemoChonk GGUF, Derisked safetensors or DeepSeek V4.1 Flash shards. "
                     "1214 needs all shards and its own companions. A 1017 model can use the installed Engram table.",
                     str(Path(base["model_dir"]).parent) + "/", folder_problem, folders=True)
    if folder is None:
        return None
    found = setup_model.inspect_folder(folder, base["model_dir"])
    size = f"{len(found['shards'])} shards, {found['bytes'] / 1e9:,.1f} GB"
    name = ui.text("Its name", f"{found['quant']}: {size}. The name the list shows and `./mantic serve --model "
                               "<name>` takes.", setup_model.suggested_name(found["quant"], known), name_problem)
    if name is None:
        return None
    setup_model.register_model(config, name, found["folder"])
    tables = ", ".join(str(p) for p in found["engrams"])
    ui.ok(f"{name} added to {Path(config).name} ({size})" + (f". Engram files are {tables}" if tables else ""))
    return name


def add_engram(ui, config):
    """`e`: a folder (or file) with Engram tables as an Engram of mantic.yaml -> its name (None: given up)."""
    base = load(config, model="base")
    known = dict(base.get("engrams", {}))

    def folder_problem(value):
        if not value:
            return "type the folder's path (Tab completes it)"
        found = setup_model.inspect_engram(value)
        same = [name for name, where in known.items() if Path(where) == found["path"]]
        return f"that is the Engram {same[0]} already" if same else None

    def name_problem(value):
        if not MODEL_NAME.fullmatch(value) or value == OWN_ENGRAM:
            return f"lowercase letters, digits, '.', '_' and '-' (at most 40), and not {OWN_ENGRAM}"
        return f"{value} is an Engram already" if value in known else None
    folder = ui.text("Add an Engram folder",
                     "The folder (or the one file) that holds the two Engram tables as GGUF and nothing else: the "
                     "same rows as the checkpoint's own IQ4_NL file at another quantization, e.g. a Q6_K release's "
                     "table shards.", str(Path(base["model_dir"]).parent) + "/", folder_problem, folders=True)
    if folder is None:
        return None
    found = setup_model.inspect_engram(folder)
    size = f"{found['quant']}, {len(found['files'])} file{'s' if len(found['files']) > 1 else ''}, " \
           f"{found['bytes'] / 1e9:,.1f} GB"
    name = ui.text("Its name", f"{size}. The name the list shows and `./mantic serve --engram <name>` takes.",
                   setup_model.suggested_name(found["quant"], (OWN_ENGRAM, *known)), name_problem)
    if name is None:
        return None
    setup_model.register_engram(config, name, found["path"])
    ui.ok(f"Engram {name} added: {found['path']} ({size}), saved in {Path(config).name}")
    if ui.ask(f"Read {name} by default? (Now: {base['engram']}; the list still offers the other.)", ["y", "n"],
              "n") == "y":
        setup_model.set_default_engram(config, name)
        ui.ok(f"{name} is the default Engram now (engram: {name} in {Path(config).name})")
    return name


def pick_model(ui, config, default=None):
    """The picker: -> (the row of the model to start, the row of the Engram it reads).  Quit raises Quit; a folder
    added shows the list again.  The Engram is asked for when there is more than the checkpoint's own."""
    while True:
        try:
            removed = setup_model.prune_missing_models(config, keep=restore_assets.catalog()["models"])
            if removed:
                ui.ok("Removed missing model folders from the list — " + ", ".join(removed))
        except (OSError, ValueError) as e:
            ui.warn(f"Could not update the model list in {Path(config).name}. {e}")
        rows = model_rows(config)
        actions = {
            "d": ("Download a model ...", None, "Download a NemoChonk or DeepSeek model or the shared DMTP-5 companion."),
            "a": ("Add a model folder ...", None, "Register a folder of local model shards."),
            "e": ("Add an Engram folder ...", None, "Add an alternative Engram table for Flash 1017."),
            "q": ("Quit", None, ""),
        }
        options = [row_option(row) for row in rows] + list(actions.values())
        keys = {key: len(rows) + i for i, key in enumerate(actions)}
        preferred = default or setup_model.configured(config).get("default_model", "base")
        at = next((i for i, row in enumerate(rows) if row["name"] == preferred), 0)
        pick = ui.choose("Which model?", ["Press d to download or Enter to start a local model. "
                                          "DeepSeek models need packing and prefill calibration on first use."],
                         options, at, keys=keys)
        if pick == keys["q"]:
            raise Quit
        if pick == keys["a"]:
            try:
                default = add_model(ui, config) or default
            except (OSError, ValueError) as e:
                ui.ask(f"Could not add that model. {e}", ["Back"], "Back")
            continue
        if pick == keys["e"]:
            add_engram(ui, config)
            continue
        downloading = pick == keys["d"]
        if downloading:
            try:
                name = download_model(ui, config)
                if name is None:
                    continue
                row = next((r for r in model_rows(config) if r["name"] == name), None)
                if not row:
                    raise ValueError(f"{name} is missing from the model list.")
            except (OSError, ValueError) as e:
                ui.ask(f"Could not download that model. {e}", ["Back"], "Back")
                continue
        else:
            row = rows[pick]
        default = row["name"]
        tables = engram_rows(config, row["name"])
        chosen = tables[0]
        if row["blocked"] == "its folder is missing":   # (nothing an Engram changes)
            ui.ask(f"{row['name']} cannot be started: {row['blocked']}", ["Back"], "Back")
            continue
        if len(tables) > 1 and not downloading:
            at = next((i for i, t in enumerate(tables) if t["default"]), 0)
            pick = ui.choose("Which Engram tables?",
                             [f"The n-gram memory {row['name']} reads: the same rows at another quantization. Each "
                              "has a pack and a calibration of its own."],
                             [engram_option(t) for t in tables] + [("Back", None, "")], at, keys={"b": len(tables)})
            if pick == len(tables):
                continue
            chosen = tables[pick]
        if chosen["blocked"]:
            ui.ask(f"{row['name']} cannot be started: {chosen['blocked']}", ["Back"], "Back")
            continue
        return row, chosen


def command(ui, cmd):
    """A command of the flow, said and run from the checkout: -> its exit code.  (Of a container only its name and
    the program are said: the devices and mounts before them are the service's, forty lines of them.)"""
    said = [str(c) for c in cmd]
    if said[:2] == ["podman", "run"] and "--" in said and "--name" in said:
        said = ["podman", "run", "--name", said[said.index("--name") + 1], "...", *said[said.index("--"):]]
    ui.say("  > " + shlex.join(said))
    return ui.run(cmd, cwd=root()).returncode


def watch_load(ui, log, stop):
    """While the calibration's engine loads the model: how far, from its log, for the card's bar."""
    watch = None
    while not stop.wait(1.0):
        if watch is None:
            if not Path(log).is_file():
                continue
            watch = LoadWatch(log, [0])
            watch.pos = 0
        watch.read()
        frac = watch.fraction() or 0.0
        ui.progress("loading the model for the measurement", frac)
        if frac >= 1.0:
            return


def set_up(ui, config, row, table, port=None, quantize=False):
    """What the picked model still needs with the picked Engram, then its start (detached): -> its configuration."""
    name, engram = row["name"], table["name"]
    said = name if engram == OWN_ENGRAM else f"{name} with the {table['quant'] or engram} Engram"
    ui.model((f"{name} ({row['quant']})" if row["quant"] else name) +
             (f" · Engram {table['quant'] or engram}" if table["quant"] or engram != OWN_ENGRAM else ""))
    cfg = load(config, model=name, port=port, engram=engram)
    if quantize:
        if cfg.get("checkpoint") != "nemochonk":
            ui.fail("--quantize requires NemoChonk", "Choose Preview or Derisked")
        cfg = load(config, model=name, port=port, engram=engram, quantize=True)
        said += " (S8_K)"
    steps = list(table["steps"])
    if "pack" in steps:
        ui.step(PACK, "Pack")
        ui.say(f"Building the pack of {said} ...")
        ui.say("Hashing unverified files takes several minutes. Allow up to 600 MB for the pack beside the shards.")
        if mantic_config.is_maya(cfg):
            ui.say("Maya also caches the converted companions beside the model folder (up to 5.3 GB).")
        code = command(ui, setup_model.pack_command(cfg, config))
        if code:
            ui.fail(f"The pack of {said} could not be built (exit code {code})",
                    "the output above says why; logs/setup.log keeps all of it")
        cfg = load(config, model=name, port=port, engram=engram)
        steps, blocked = setup_model.pending(cfg)
        if blocked:
            ui.fail(f"{said} cannot be started", blocked)
        ui.ok(f"pack built: {cfg['args'][1]}")
    if "calibration" in steps:
        ui.step(CALIBRATE, "Calibration")
        ui.say(f"Measuring the prefill of {said} on the GPU ...")
        ui.say("The engine loads the model, reads a 4,096-token and a 32,768-token prompt twice, and unloads.")
        notes, done = [], threading.Event()
        log = root() / "runtime/calibration/work" / setup_model.setup_name(cfg) / "run/engine.log"
        threading.Thread(target=watch_load, args=(ui, log, done), daemon=True).start()
        try:
            path = setup_model.calibrate(cfg, run=lambda cmd: command(ui, cmd), note=notes.append)
        except RuntimeError as e:
            ui.fail(f"The calibration of {said} did not run", str(e))
        finally:
            done.set()
        ui.progress(None)
        if path is not None:
            ui.ok(notes[-1])
        else:
            ui.warn(notes[-1] + " - Mantic plans its prompts from what it measures as it runs")
        for left in range(setup_model.SETTLE_S, 0, -1):   # (back-to-back loads had systemd-oomd end the second one)
            ui.progress(f"memory settles before the model loads again: {left} s", 1 - left / setup_model.SETTLE_S)
            time.sleep(1)
        ui.progress(None)
        cfg = load(config, model=name, port=port, engram=engram)
    ui.step(START, "Start")
    ui.say(f"Starting Mantic with {said} ...")
    code = command(ui, [sys.executable, "-m", "cli.main", "--config", config, "serve", "--model", name,
                        "--engram", engram, *(["--quantize"] if quantize else []), *(["--port", port] if port else []), "--detach", "--no-wait"])
    if code:
        ui.fail(f"Mantic did not start (exit code {code})", "the output above says why: a GPU in use, a missing file")
    ui.ok(f"Mantic runs with {said}: the model is loading")
    return cfg


def flow(ui, config, port=None, quantize=False):
    """The whole of ./mantic.sh: a running Mantic's dashboard - or pick a model, set it up, start it, its dashboard;
    after a stop on the screen, the picker again.  Returns when Quit is picked."""
    last = None
    while True:
        serving = running_service()
        if serving is not None:
            try:   # (the configuration it was started with: its port, its key, its log)
                cfg = json.loads((root() / "runtime/effective-config.json").read_text())
            except (OSError, ValueError):
                cfg = load(config, model=serving if serving in model_folders(config)[1] else "base")
            ui.model(serving)
        else:
            ui.step(PICK, "Model")
            try:
                row, table = pick_model(ui, config, last)
            except Quit:
                return 0
            last = row["name"]
            cfg = set_up(ui, config, row, table, port, quantize)
        ui.serve(["podman", "logs", "--follow", "--tail", "400", SERVICE], service_info(cfg))
        if not ui.stop_asked.is_set():   # it ended, and not from this screen
            if ui.ask("Mantic stopped. The Log tab (Tab) has its last output.", ["Pick a model", "Quit"],
                      "Pick a model") == "Quit":
                return 1
        else:
            service_gone()                              # (the picker must not find the Mantic that is just leaving)
        ui.stop_asked.clear()
        ui.again()


# ------------------------------------------------------------------------------------------------ the screen
class ManticApp(App):
    CSS = SETUP_CSS
    BINDINGS = [Binding("ctrl+c", "stop", show=False, priority=True),
                Binding("ctrl+q", "stop", show=False, priority=True),
                Binding("tab", "browse(1)", show=False, priority=True),
                Binding("shift+tab", "browse(-1)", show=False, priority=True),
                Binding("escape", "live", show=False)]
    ENABLE_COMMAND_PALETTE = False
    TITLE = "Mantic"

    def __init__(self, bridge: Bridge, body, version: str, log_path: Path | None):
        super().__init__()
        self.bridge, self.body, self.version, self.log_path = bridge, body, version, log_path
        self.frame = 0
        self.pending = None                             # the question shown: (future, values, kind)
        self.abouts: list = []                          # its options' descriptions (under the highlighted one)
        self.hotkeys: dict = {}                         # its keys besides the digits
        self.shown = 0                                  # the Bridge's entries handled so far
        self.written, self.flow = 0, 0                  # lines in the output box, and the width they wrap at
        self.printed = ""                               # print() from other threads, until its line ends
        self.probed, self.probing = 0.0, None            # the last /health look while it loads, and its thread
        self.served = deque(maxlen=5000)                # the server's output (only here: it can run for days)
        self.over = False                               # the screen is closing: its timers have nothing to draw on
        self.fresh()

    def fresh(self) -> None:
        """A round begins (the first, or the picker again after a stop): no step yet, no service."""
        self.state = {n: "wait" for n in STEPS}
        self.times: dict = {}                           # step -> [start, end or None]
        self.titles: dict = {}                          # step -> its title, as the flow says it
        self.warned: set = set()
        self.cur = 0                                    # the step running now
        self.view = None                                # the step whose output the box shows (None: the live one)
        self.doing, self.doing_since, self.said_doing, self.last = "", 0.0, False, ""
        self.bar, self.bar_since = None, 0.0            # (share done, what to show) while a command tells it
        self.reads = 0                                  # the calibration's prompt reads so far
        self.since = self.shown                         # this round's first entry
        self.serving = None                             # the service, once it runs: what the card shows
        self.stopping = False
        self.served.clear()

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), "mantic-edge": EDGE, "mantic-line": LINE, "mantic-tint": TINT,
                "mantic-muted": MUTED, "mantic-accent-text": ACCENT_TEXT}

    # ---------------------------------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(id="tabs")
            where = str(root()).replace(str(Path.home()), "~")
            yield Static(where if len(where) <= 32 else "…/" + root().name, id="where")
        with Vertical(id="main"):
            with Vertical(id="page"):                   # the flow's page: logo, card, output, a question
                yield Static(splash(), id="splash")
                with Center():
                    yield Card(id="card")
                with Vertical(id="lower"):
                    yield Output(id="output", wrap=True, min_width=20, max_lines=5000)
                    with Vertical(id="ask"):
                        yield Static(id="intro")
                        yield OptionList(id="options")
                        yield Static(id="about")
            yield Dashboard(id="dash")                  # the service's, once it runs

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "mantic"
        self.query_one("#dash").display = False
        self.query_one("#top").border_title = Text.assemble(("│", EDGE), ("Mantic", f"bold {INK}"),
                                                            (f" v{self.version}", MUTED), ("│", EDGE))
        out = self.query_one("#output")
        out.border_title = title("Output")
        out.border_subtitle = Text(self.log_path.name if self.log_path else "", f"italic {FAINT}")
        self.show_keys()
        self.quiet, self.drain_every = 0, DRAIN_S
        self.drain_timer = self.set_interval(DRAIN_S, self.drain)
        self.tick_every = TICK_S
        self.tick_timer = self.set_interval(TICK_S, self.tick)
        self.begin_capture_print(self)
        self.stop_on_signals()

    def stop_on_signals(self) -> None:
        """SIGTERM / SIGHUP (`kill`, the terminal closed) close the screen as `q` does: what it started detached -
        the service - keeps running, a setup step under way ends.  A signal that is ignored (nohup) stays ignored."""
        import signal

        def gone():
            if not getattr(self, "signalled", False):
                self.signalled = True
                self.leave("left" if self.serving is not None else "stopped")
        try:
            import asyncio
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGHUP):
                if signal.getsignal(sig) is not signal.SIG_IGN:
                    loop.add_signal_handler(sig, gone)
        except (ImportError, NotImplementedError, RuntimeError, ValueError):
            pass
        self.bridge.thread = threading.Thread(target=self.work, name="flow", daemon=True)
        self.bridge.thread.start()

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 100, "narrow")
        self.screen.set_class(event.size.height < 32, "short")      # (the logo goes first,
        self.screen.set_class(event.size.height < 44, "tight")      # and while a question needs the room)
        self.call_after_refresh(self.draw_tabs)
        self.call_after_refresh(self.show_keys)
        self.call_after_refresh(self.reflow)

    def reflow(self) -> None:
        """The output again at the box's new width (a line keeps the wrap it was written with)."""
        if self.written and self.query_one("#output").scrollable_content_region.width != self.flow:
            self.show_view(self.view)

    def on_print(self, event: events.Print) -> None:
        """print() from another thread as output."""
        self.printed += event.text
        *lines, self.printed = self.printed.split("\n")
        self.bridge.entries.extend((self.bridge.step_no, "out", line) for line in lines)

    def work(self) -> None:
        """The flow's thread; then the screen closes."""
        try:
            end = ("done", self.body(self.bridge))
        except KeyboardInterrupt:
            end = ("stopped", None)
        except SystemExit as e:
            end = ("fail", self.bridge.failure or (f"the flow ended (exit {e.code})", None))
        except BaseException as e:                     # noqa: BLE001 - a bug: raised again once the screen is gone
            end = ("error", e)
        self.bridge.events.put(("end", end))

    # ---------------------------------------------------------------------------------------- the flow's events
    def close(self, end: tuple) -> None:
        """The screen ends with `end` (what run() goes by)."""
        self.over = True
        self.drain_timer.stop()
        self.tick_timer.stop()
        self.exit(end)

    def drain(self) -> None:
        if self.over:
            return
        worked = False
        for _ in range(500):
            if self.pending is not None:                # the flow waits for this answer
                break
            try:
                event = self.bridge.events.get_nowait()
            except queue.Empty:
                break
            worked = True
            self.flush()                                # (its lines come before what the event writes itself)
            getattr(self, "ev_" + event[0])(*event[1:])
            if event[0] != "live" or self.animating():  # (the timer slows itself again once nothing moves)
                self.set_tick(TICK_S)
        worked = self.flush() or worked
        # (twenty looks a second while something comes in; once it has been quiet for a second, four a second)
        self.quiet = 0 if worked else self.quiet + 1
        want = DRAIN_S if self.quiet < 20 else IDLE_DRAIN_S
        if want != self.drain_every:
            self.drain_every = want
            self.drain_timer.stop()
            self.drain_timer = self.set_interval(want, self.drain)

    def flush(self) -> bool:
        """The Bridge's new entries into the output box (when it shows the live output); whether there were any."""
        new = self.bridge.entries[self.shown:]
        self.shown += len(new)
        for n, kind, text in new:
            if self.view is None:
                self.write(kind, text)
        return bool(new)

    def write(self, kind: str, text: str) -> None:
        out = self.query_one("#output", RichLog)
        width = out.scrollable_content_region.width     # (wrapped at the box's width, not the console's 80)
        if kind == "step" and self.written:
            out.write(Text(""))
        out.write(styled(kind, text), width=width if width > 20 else None)
        self.written, self.flow = self.written + 1, width

    def ev_model(self, name: str) -> None:
        self.query_one("#splash", Static).update(splash(name))

    def ev_say(self, msg: str) -> None:
        line = msg.strip()
        if line.endswith("..."):                        # "Building the pack of ud-iq1_m ...": what runs now
            self.set_doing(line.rstrip(". "))
            self.said_doing = True
        elif line and not line.startswith(">"):
            self.last = line

    def ev_step(self, n: int, title: str) -> None:
        self.end_step()
        self.cur, self.state[n], self.times[n] = n, "run", [time.monotonic(), None]
        self.titles[n] = title[:1].upper() + title[1:]
        self.set_doing("")
        self.bar, self.last, self.reads = None, "", 0
        self.draw_tabs()

    def end_step(self, state: str | None = None) -> None:
        if self.cur in self.times:
            self.times[self.cur][1] = time.monotonic()
            self.state[self.cur] = state or ("warn" if self.cur in self.warned else "done")
            self.draw_tabs()

    def ev_ok(self, msg: str) -> None:
        self.last = msg

    def ev_warn(self, msg: str) -> None:
        self.warned.add(self.cur)
        self.last = msg

    def ev_out(self, line: str) -> None:
        if m := TRANSFER.fullmatch(line):
            self.transfer_progress(m)
        elif m := HASHING.search(line):
            done, total = float(m.group(1)), float(m.group(2))
            took = time.monotonic() - self.bar_since if self.bar else 0.0
            left = f" · about {clock(took * (total - done) / done)} left" if took > 15 and done > total * 0.03 else ""
            self.set_bar(done / max(total, 1e-9), f"{done:,.0f} of {total:,.0f} GB hashed{left}")
        elif MEASURED.match(line):
            self.reads += 1
            runs = len(setup_model.CASES) * setup_model.REPETITIONS
            self.set_bar(min(1.0, self.reads / runs), f"{self.reads} of {runs} prompt reads")

    def transfer_progress(self, match) -> None:
        action, index, done, size = match.groups()
        label = f"{action} file {index}"
        if self.doing != label:
            self.set_doing(label)
        self.set_bar(int(done) / max(int(size), 1), f"{int(done) / 1e9:.2f} of {int(size) / 1e9:.2f} GB")

    def ev_status(self, line: str) -> None:
        if m := TRANSFER.fullmatch(line):
            self.transfer_progress(m)
        elif self.serving and is_ready(line):           # (a "ready:" that came with a carriage return: still ready)
            self.ev_live(line)
        elif line.strip():
            self.last = line.strip()

    def ev_progress(self, msg, frac) -> None:
        if msg is None:
            self.bar = None
        elif frac is not None:
            self.set_bar(frac, msg)
        else:
            self.last = msg

    def ev_run(self, cmd: list) -> None:
        if not self.said_doing:
            self.set_doing(describe(cmd))
        self.bar = None

    def ev_ran(self, rc: int) -> None:
        self.bar = None
        self.set_doing("")
        if self.cur == SERVE and self.serving is not None:   # the service's output ended: it stopped
            self.serving["state"] = "Stopped" if self.stopping else f"Stopped (not from this screen, exit code {rc})"
            self.state[SERVE] = "done" if self.stopping else "fail"
            self.draw_tabs()

    def ev_serve(self, info: dict) -> None:
        """Mantic runs: its dashboard is the screen now."""
        self.end_step()
        self.cur, self.state[SERVE], self.times[SERVE] = SERVE, "run", [time.monotonic(), None]
        self.state[LOG], self.times[LOG] = "done", [time.monotonic(), None]
        self.serving = {**info, "state": "Loading the model", "since": time.monotonic(), "speed": None}
        log = Path(info["log"]).name if info.get("log") else ""
        self.query_one("#output").border_subtitle = Text(f"engine log: {log}" if log else "", f"italic {FAINT}")
        self.query_one(Dashboard).follow(info["metrics"], info.get("key") or "", info.get("log"),
                                         info.get("gpus") or [], info.get("vram"))
        self.probed = 0.0
        self.show_view(None)

    def ev_live(self, line: str) -> None:
        self.served.append(line)
        if self.view == LOG:
            self.write("live", line)
        s, m = self.serving, DONE.search(line)
        if s is None:
            return
        if is_ready(line):
            s["state"], s["since"], self.state[SERVE] = "ready", time.monotonic(), "ready"
            self.draw_tabs()
        elif "reloading the model" in line or "the engine had stopped" in line:   # (a load again: from 0%)
            self.query_one(Dashboard).load.reset()
            s["state"], s["since"], self.state[SERVE] = ("Reloading the model" if "reloading" in line else
                                                         "Starting the engine again"), time.monotonic(), "run"
        elif m:
            s["speed"] = f"{m.group(1)} tokens at {m.group(2)} tok/s"

    def ev_up(self) -> None:
        """/health answered while the screen still said it loads: the line that says so was missed (or was written
        before the screen opened on a Mantic that was running already)."""
        s = self.serving
        if s and s["state"] in ("Loading the model", "Reloading the model", "Starting the engine again"):
            s["state"], s["since"], self.state[SERVE] = "ready", time.monotonic(), "ready"
            self.draw_tabs()

    def probe(self) -> None:
        """While the screen says the model loads, /health is asked now and then (a thread; never blocks the screen)."""
        s, now = self.serving, time.monotonic()
        if not s or s["state"] == "ready" or s["state"].startswith(("Stop", "Stopped")) or now - self.probed < PROBE_S:
            return
        self.probed = now
        api = s["api"]
        if self.probing and self.probing.is_alive():
            return
        self.probing = threading.Thread(target=lambda: health_ok(api) and self.bridge.events.put(("up",)),
                                        daemon=True)
        self.probing.start()

    def ev_again(self) -> None:
        """The service was stopped here: the screen is the picker's again."""
        self.query_one(Dashboard).unfollow()
        self.fresh()
        self.query_one("#splash", Static).update(splash())
        self.query_one("#output").border_subtitle = Text(self.log_path.name if self.log_path else "", f"italic {FAINT}")
        self.show_view(None)

    def ev_end(self, end: tuple) -> None:
        self.end_step("fail" if end[0] in ("fail", "error") else None)
        self.close(end)

    def set_doing(self, what: str) -> None:
        self.doing, self.doing_since, self.said_doing = what, time.monotonic(), False

    def set_bar(self, frac: float, info: str) -> None:
        if self.bar is None:
            self.bar_since = time.monotonic()
        self.bar = (frac, info)

    # ---------------------------------------------------------------------------------------- questions
    def ev_ask(self, question: str, choices: list, default: str, fut: Future) -> None:
        if [c.lower() for c in choices] == ["y", "n"]:
            self.show_question(fut, "yn", question, [], [("Yes", None, None), ("No", None, None)], choices,
                               choices.index(default), [])
        else:
            self.show_question(fut, "ask", question, [], [(c, None, None) for c in choices], choices,
                               choices.index(default) if default in choices else 0, [])

    def ev_choose(self, question, intro, options, default, outro, keys, fut: Future) -> None:
        self.show_question(fut, "choose", question, intro, options, list(range(len(options))), default, outro, keys)

    def ev_text(self, question, intro, default, check, folders, fut: Future) -> None:
        """A typed answer, in a box over the screen."""
        self.pending = (fut, [None], "text")

        def answered(value) -> None:
            self.pending = None
            fut.set_result(value)
        self.push_screen(EntryScreen(question, intro, default, check, folders), answered)

    def ev_fail(self, msg: str, hint, fut: Future) -> None:
        self.end_step("fail")
        self.set_doing("")
        self.query_one("#output", RichLog).write(Text.assemble(("✗ ", f"bold {DANGER}"), (msg, f"bold {DANGER}")))
        self.show_question(fut, "fail", msg, [hint] if hint else [], [("Exit", None, None)], [None], 0, [])

    def show_question(self, fut, kind, question, intro, options, values, default, outro, keys=None) -> None:
        if self.serving is not None and self.view is None:   # (the dashboard shows: the log's page has the box)
            self.show_view(LOG)
        self.pending, self.hotkeys = (fut, values, kind), dict(keys or {})
        self.abouts = [" ".join(x for x in (o[2], " ".join(outro)) if x) for o in options]
        box = self.query_one("#ask")
        named = kind != "fail" and len(question) <= 40  # a short question names the box, a long one opens it
        box.border_title = title("Stopped", f"bold {DANGER}") if kind == "fail" else \
            title(question if named else "Question")
        body = Text.assemble((question, f"bold {DANGER if kind == 'fail' else INK}") if not named else "",
                             ("\n" if intro and not named else "") + " ".join(intro))
        self.query_one("#intro", Static).update(body)
        self.query_one("#intro").display = bool(body.plain)
        ol = self.query_one("#options", OptionList)
        ol.clear_options()
        ol.add_options([Option(Text.assemble(f"{i}) " if kind == "choose" and len(options) < 10 else "", label,
                                             (f"   {note}", f"italic {OK_TEXT if note == 'ready' else WARN}")
                                             if note else ""))
                        for i, (label, note, _) in enumerate(options, 1)])
        ol.highlighted = default
        self.query_one("#about", Static).update(self.abouts[default])
        box.set_class(kind == "fail", "fail")
        box.add_class("on")
        self.screen.add_class("asking")
        ol.focus()
        self.show_keys()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if self.pending is not None and event.option_list.id == "options" and event.option_index < len(self.abouts):
            self.query_one("#about", Static).update(self.abouts[event.option_index])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if self.pending is not None and event.option_list.id == "options":
            self.answer(event.option_index)

    def on_key(self, event) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if self.pending is None:
            if self.serving is not None and event.key in ("q", "s"):
                event.stop()
                if event.key == "q":
                    self.leave("left")
                else:
                    self.action_stop()
            return
        kind, n = self.pending[2], len(self.pending[1])
        if kind == "yn" and event.key in ("y", "n"):
            event.stop()
            self.answer(0 if event.key == "y" else 1)
        elif kind == "choose" and event.key in self.hotkeys:
            event.stop()
            self.answer(self.hotkeys[event.key])
        elif kind == "choose" and n < 10 and event.key.isdigit() and 1 <= int(event.key) <= n:
            event.stop()
            self.answer(int(event.key) - 1)

    def answer(self, i: int) -> None:
        fut, values, _ = self.pending
        self.pending = None
        self.query_one("#ask").remove_class("on")
        self.screen.remove_class("asking")
        self.show_keys()
        fut.set_result(values[i])

    # ---------------------------------------------------------------------------------------- keys
    def action_stop(self) -> None:
        if self.stopping:                               # (Mantic is being stopped: the picker follows)
            return
        if isinstance(self.screen, StopScreen):         # Ctrl+C twice
            self.screen.dismiss(True)
        elif isinstance(self.screen, EntryScreen):      # (in a typed answer: as Esc)
            self.screen.dismiss(None)
        elif self.pending is not None and self.pending[2] == "fail":
            self.answer(0)
        elif self.serving is None and self.pending is not None and self.cur == PICK:
            self.leave("stopped")                       # (at the picker nothing runs: Ctrl+C is Quit)
        else:
            self.push_screen(StopScreen(self.serving is not None), self.stop_answered)

    def stop_answered(self, stop: bool) -> None:
        if not stop:
            return
        if self.serving is not None:
            # Mantic itself: it ends, its output ends with it, and the flow shows the picker again
            self.stopping = True
            self.bridge.stop_asked.set()
            self.serving["state"], self.serving["since"] = "Stopping", time.monotonic()
            threading.Thread(target=stop_service, daemon=True).start()
            return
        self.leave("stopped")

    def leave(self, how: str) -> None:
        """The screen closes: the command running now ends; a service started detached keeps running."""
        self.bridge.stop()
        if self.pending is not None:
            fut, self.pending = self.pending[0], None
            fut.set_exception(KeyboardInterrupt())
        self.close((how, None))

    def action_browse(self, by: int) -> None:
        """Tab / Shift+Tab: the output of the next / the step before (back at the one running: the live page)."""
        if isinstance(self.screen, EntryScreen):
            self.screen.complete()
            return
        seen = [n for n in STEPS if n in self.times]
        if isinstance(self.screen, ModalScreen) or not seen:
            return
        at = seen.index(self.view if self.view is not None else self.cur)
        pick = seen[(at + by) % len(seen)]
        self.show_view(None if pick == self.cur else pick)

    def action_live(self) -> None:
        if self.view is not None:
            self.show_view(None)

    def show_view(self, view) -> None:
        """The output of a step, or the service's log - or (None) the live page: the flow's, then the dashboard."""
        self.view = view
        dash = self.serving is not None and view is None
        self.query_one("#dash").display, self.query_one("#page").display = dash, not dash
        if dash:
            self.query_one(Dashboard).focus()           # (↑↓ and PgUp / PgDn scroll it)
        self.call_after_refresh(self.replay)            # (once the output box has its width back)
        self.draw_tabs()
        self.show_keys()

    def replay(self) -> None:
        view, out = self.view, self.query_one("#output", RichLog)
        out.clear()
        self.written = 0
        for n, kind, text in ([(LOG, "live", x) for x in self.served] if view == LOG else
                              self.bridge.entries[self.since:self.shown][-5000:]):
            if view is None or n == view:
                self.write(kind, text)
        out.border_title = title("Output" if view is None else "Log" if view == LOG else STEPS[view])

    # ---------------------------------------------------------------------------------------- drawing
    def animating(self) -> bool:
        """Whether anything on the screen moves faster than the clock: the spinner (a step or the model loading, a
        question waiting, a stop) - not a service waiting for requests, which only counts seconds."""
        s = self.serving
        return s is None or bool(self.pending) or s["state"] != "ready" or self.state.get(self.cur) == "run"

    def set_tick(self, every: float) -> None:
        if every != self.tick_every:
            self.tick_every = every
            self.tick_timer.stop()
            self.tick_timer = self.set_interval(every, self.tick)

    def tick(self) -> None:
        if self.over:
            return
        self.set_tick(TICK_S if self.animating() else IDLE_TICK_S)
        self.frame += 1
        self.probe()
        if self.state.get(self.cur) == "run":
            self.draw_tabs()
        if self.serving is None:
            self.query_one("#card", Card).show(setup_card(self, SPIN[self.frame % len(SPIN)]))
        else:                                           # (the log's page and the dashboard show the same card)
            text = serving_card(self.serving, SPIN[self.frame % len(SPIN)])
            self.query_one("#card", Card).show(text)
            self.query_one("#dash-card", Card).show(text)

    def draw_tabs(self) -> None:
        spin = SPIN[self.frame % len(SPIN)]
        tabs = []
        for n in STEPS:
            if n not in self.times:                     # (a step shows once it started)
                continue
            state = self.state[n]
            style = {"wait": FAINT, "run": f"bold {INK}", "ready": f"bold {OK}", "fail": f"bold {DANGER}"}.get(
                state, ACCENT_TEXT) + (" bold underline" if n == self.view else "")   # (done, warned or not: alike)
            mark = (spin + " ", ACCENT) if state == "run" else ("● ", OK) if state == "ready" else ""
            tabs.append(Text.assemble(mark, (STEPS[n], style)))
        room = self.query_one("#tabs").size.width or 70
        for sep in (" │ ", "│"):                        # (an 80-column terminal: closer together)
            line = Text(sep, LINE).join(tabs)
            if line.cell_len <= room:
                break
        self.query_one("#tabs", Static).update(line)

    def show_keys(self) -> None:
        kind, keys = self.pending[2] if self.pending else None, []
        if kind == "fail":
            self.query_one("#main").border_subtitle = hints(("Enter", "Exit"))
            return
        if kind == "yn":
            keys = [("Enter", "Choose"), ("y n", "Answer")]
        elif kind == "choose":
            labels = {"d": "Download", "a": "Add a model", "e": "Add an Engram", "q": "Quit", "b": "Back"}
            if self.size.width < 100:
                labels.update(a="Model", e="Engram")
            keys = [("Enter", "Choose"), ("↑↓", "Move"), *((key, labels.get(key, "Pick")) for key in self.hotkeys)]
        elif kind:
            keys = [("Enter", "Choose"), ("↑↓", "Move")]
        live, serving = self.view is None, self.serving is not None
        if serving:   # (Tab goes on from the log through the steps' output; Esc is the dashboard from anywhere)
            keys += ([("↑↓", "Scroll"), ("Tab", "Log")] if live else [("Tab", "Next"), ("Esc", "Dashboard")]) + \
                [("q", "Leave it running"), ("s", "Stop Mantic")]
        elif not self.hotkeys or kind != "choose":
            keys += [("Tab", "Steps")] * (len(self.times) > 1) + ([] if live else [("Esc", "Live")]) + \
                [("Ctrl+C", "Stop")]
        self.query_one("#main").border_subtitle = hints(*keys)


def run(body, log_path: Path | None = None) -> int:
    """body(ui) - the flow - on the screen: -> the exit code.  What the screen showed of the steps is printed once it
    has closed, and log_path keeps the whole output."""
    bridge = Bridge(log_path)
    try:
        version = (root() / "VERSION").read_text().strip()
    except OSError:
        version = ""
    app = ManticApp(bridge, body, version, log_path)
    try:
        end = app.run()
    except BaseException:
        bridge.stop()                                   # the screen broke: the flow's thread ends too
        raise
    finally:
        bridge.closed = True
    if not isinstance(end, tuple):                      # the screen ended by itself (its reason is printed above)
        bridge.stop()
        end = ("stopped", None)
    kind, value = end
    if any(k in ("ok", "warn", "out") for _, k, _ in bridge.entries) or kind in ("fail", "error"):
        # (a look at the list and Quit leaves nothing to say)
        for line in bridge.summary(whole=kind in ("fail", "error", "stopped") and app.serving is None):
            print(line)
        if log_path:
            print(f"\n  The whole output: {log_path}")
    bridge.log.close()
    if kind == "error":
        raise value
    if kind == "fail":
        print(f"\n  [X]  {value[0]}" + (f"\n       {value[1]}" if value[1] else ""))
        return 1
    if kind == "left":
        print(f"\n  Mantic keeps running ({app.serving['api']}). ./mantic.sh opens its dashboard again; "
              f"`podman stop {SERVICE}` stops it.")
        return 0
    if kind == "stopped":
        if bridge.interrupted is not None:
            print("  Stopping ...", flush=True)
            bridge.finish()
        if app.cur == PICK:
            return 130 if bridge.interrupted is not None else 0
        # what a stopped setup may have left on the GPU: the measurement's container, a start that was under way
        for name in (setup_model.CONTAINER, *([SERVICE] if app.cur == START else [])):
            if subprocess.run(["podman", "container", "exists", name], capture_output=True).returncode == 0:
                print(f"  Stopping {name} ...", flush=True)
                stop_service(name)
        return 130 if bridge.interrupted is not None or app.cur > PICK else 0
    if value and app.serving is not None and app.served:   # Mantic ended by itself: the end of its output
        print("\n  Mantic stopped. Its last output:\n\n" + "\n".join(list(app.served)[-TAIL:]))
    return int(value or 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mantic.sh", allow_abbrev=False, description="Pick or download a model, set it up, start it and watch it.")
    ap.add_argument("--config", help="another configuration than mantic.yaml")
    ap.add_argument("--port", type=int, help="serve on another port than the configuration's")
    ap.add_argument("--quantize", action="store_true", help="launch NemoChonk with S8_K target projections")
    a = ap.parse_args(argv)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("mantic.sh draws a screen and needs a terminal; without one: ./mantic serve --model <name>",
              file=sys.stderr)
        return 2
    config = Path(a.config or root() / "mantic.yaml").resolve()
    try:
        load(config, model="base", engram=OWN_ENGRAM, port=a.port)         # stale model entries are handled inside the picker
    except (OSError, ValueError) as e:
        print(f"mantic: {e}", file=sys.stderr)
        return 1
    (root() / "logs").mkdir(exist_ok=True)
    return run(lambda ui: flow(ui, config, a.port, a.quantize), root() / "logs/setup.log")


if __name__ == "__main__":
    raise SystemExit(main())
