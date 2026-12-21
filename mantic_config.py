"""Resolve Mantic's YAML configuration into the native serving contract."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import warnings

import yaml

from tools import flash1214, nemochonk
from tools.flash1214 import DRAFT_1214, PREFIX_1214, PROJECTOR_1214

ROOT = Path(__file__).resolve().parent
DRAFT = "DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf"
PREFIX = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS"
ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
# The checkpoints Mantic serves, all ISTA-DASLab GSQ-RCO builds of DeepSeek-V4.1-Flash-1017 (pinned in
# config/downloads.yaml): "base" is the IQ2_XXS build in model_dir - what `mantic serve` runs; `--small` runs the
# IQ1_M build (1.75 bits a weight, the same 384 experts) and `--coder` the Coder build (the IQ2_XXS experts with 192 of
# 384 a layer kept for code and agentic use), each from its own folder (small_dir / coder_dir in mantic.yaml, by
# default beside model_dir). The Engram file is the same in every build: a folder without its own copy uses
# model_dir's. Each serves its base pack (<folder>/pack, built by tools/prepare_assets.py --small / --coder).
MODELS = {
    "base": {"prefix": PREFIX, "shards": "", "experts": 384},
    "small": {"prefix": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M", "shards": "", "experts": 384,
              "key": "small_dir", "folder": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M"},
    "coder": {"prefix": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS", "shards": "IQ2_XXS", "experts": 192,
              "key": "coder_dir", "folder": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder"},
}
# ... and the ones a mantic.yaml adds (`models:` - a name: the folder with its shards; `--model <name>`, or picked on
# ./mantic.sh's screen): any GGUF shard set of the same 1017 checkpoint with all 384 experts a layer, e.g. another
# publisher's quant. After registration, its files are found in the folder
# (added_files) and its pack's own source record is its pin (validate_assets). The Engram table is the set's last shard
# when the folder has it, else an Engram file in the folder, else model_dir's - the table is the same in every build.
MODEL_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
RESERVED_MODELS = ("ablate",)   # (--ablate's own calibration and manifest name)
SHARD = re.compile(r"(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf")
# "iq4_nl" is the legacy selector for a model's own Engram tables. Flash 1214 always uses its
# numbered tables, whose actual format depends on the layout. Flash 1017 can also use named
# alternatives from `engrams:`, each with a separate pack and calibration.
OWN_ENGRAM = "iq4_nl"
ENGRAM_TENSORS = ("per_layer_token_embd.weight", "engram_embd.weight")
MAX_CONTEXT = 1048576  # deepseek41.context_length in the pinned checkpoint
SESSIONS = 4           # the conversations the engine keeps and serves at once (Ds41Model::kSeqs)
DEFAULT_CONTEXT = 262144
# The engine container's memory limit (GiB). It bounds the expert RAM tier (env MANTIC_RAM_GB) plus the engine's
# other host memory and its page cache (TIER_HEADROOM_GB); raise both together when the tier grows.
DEFAULT_CONTAINER_MEMORY_GB = 119
TIER_HEADROOM_GB = 18
# THE ENGINE PROFILE: every switch `mantic serve` runs the engine with on the supported hardware (an RTX 3090 beside a
# Ryzen AI Max+ 395 / Radeon 8060S, 128 GB). This is code, not configuration: a mantic.yaml cannot set, change or
# drop any of these names - load() refuses them in env - so editing the file cannot make the service slower or
# change what it computes. The profile balances speed and numerical agreement between one-token and
# windowed generation. The README describes the settings and their tradeoffs. Development tools
# can compare individual switches by running the engine with a resolved environment of their own.
ENGINE_ENV = {
    # tiers, lanes and what stays exact
    "MANTIC_IGPU": "1", "MANTIC_IGPU_FUSED": "1", "MANTIC_USAGE": "0", "MANTIC_RAM_THP": "1",
    "MANTIC_DEFER": "0", "MANTIC_NATIVE_F16_ROWS": "0", "MANTIC_SPLIT_PROJECTION": "0",
    "MANTIC_TIMING": "1", "MANTIC_HC3_V41": "1",
    # Use one warp per dense row on both paths. Background tier moves otherwise
    # depend on where window boundaries fall, changing the expert reduction order.
    "MANTIC_MV_SPLIT": "0", "MANTIC_PROMOTE": "0", "MANTIC_DS41_WIN_ROUTE_XQ": "1",
    # decode: the index, the drafter and its verify windows
    "MANTIC_DS41_INDEX_MODE": "mma-refine", "MANTIC_DS4_IDX32_MMA": "0", "MANTIC_DS41_DECODE_INDEX": "7",
    "MANTIC_DS41_DECODE_COMPACT": "1", "MANTIC_DS41_VERIFY_COMPACT": "1", "MANTIC_DS41_VERIFY_BATCH": "1",
    "MANTIC_DS41_SAMPLE_BATCH": "1", "MANTIC_DS41_SPEC_COST": "2", "MANTIC_DS4_DSPARK_CHAIN": "0.6",
    "MANTIC_DS41_WIN_HC_COLS": "1", "MANTIC_DS41_WIN_CPU_COLS": "1", "MANTIC_DS41_WIN_SELECT_COLS": "1",
    "MANTIC_DS41_WIN_ROUTE_COLS": "1", "MANTIC_DS41_DSPARK_HC_COLS": "1",
    # the prompt path and the conversation caches
    "MANTIC_DS41_PREFIX_CACHE": "1", "MANTIC_DS41_CACHE_GENERATED": "1", "MANTIC_DS41_PROMPT_WINDOWS": "24",
    "MANTIC_DS41_PREFILL_COMPACT": "1", "MANTIC_DS41_PREFILL_JOIN_CUT": "1", "MANTIC_DS41_PREFILL_TRIM_TAIL": "1",
    "MANTIC_PROMPT_SKIP_MIN": "0",
    "MANTIC_V41_MASK_PACKED": "1", "MANTIC_PREFILL_UNIQUE_X": "1", "MANTIC_PREFILL_IGPU_ASYNC": "1",
    "MANTIC_PREFILL_IGPU_IQ1M": "1", "MANTIC_PREFILL_IGPU_WAIT_US": "2000", "MANTIC_IGPU_ROWS_LIGHT": "8",
    "MANTIC_PREFILL_EXECUTOR": "balanced-v2", "MANTIC_PREFILL_EXECUTOR_MAX_TOKENS": "32768",
    "MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS": "20000", "MANTIC_PREFILL_HOST_COST": "1",
    "MANTIC_PREFILL_DELAY_CLASSES": "1", "MANTIC_PREFILL_HOST_FIT": "1",
}
# The only names env may hold: how much of THIS machine the engine takes - the expert RAM tier,
# the VRAM kept free, CPU-lane threads, disk readers and the Engram caches. The defaults are this hardware's measured
# best, so a mantic.yaml needs no env at all; a tier of 100 GB goes with container_memory_gb 119.
SIZING_ENV = {"MANTIC_RAM_GB": "100", "MANTIC_RESERVE_MB": "2048", "MANTIC_CPU_LANE": "12",
              "MANTIC_DISK_READERS": "8", "MANTIC_DS41_ENGRAM_CACHE_MB": "2048", "MANTIC_DS41_ENGRAM_GPU_MB": "320",
              # the host memory idle conversations may take when they leave their session (parked, about 3 KB a
              # token: 2 GiB hold some 650,000 tokens of them); out of the container's 18 GiB beside the RAM tier
              "MANTIC_DS41_PARK_MB": "2048"}
# ... and two that change nothing the engine computes: an execution pack's path, and recording which experts real
# traffic uses (MANTIC_USAGE: <file> together with MANTIC_USAGE_SEED: "0" - the file is written, never read
# back into the tiers).
ASSET_ENV = ("MANTIC_EXECUTION_PACK",)
# Set by load() itself from the paths it resolves.
OWNED_ENV = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "MANTIC_DS4_DSPARK",
             "MANTIC_PREFILL_EXECUTOR_CALIBRATION", "MANTIC_PRIOR")


def pack_dir(cfg, ablate=None):
    """The pack a configuration serves: <folder>/pack is the pack as converted - what `mantic serve` runs; --ablate
    has its own, <folder>/ablate/pack, built on it with the overlay's attention tensors. With another Engram than the
    checkpoint's own both carry its name (pack-engram-<name>, ablate-engram-<name>/pack). The checkpoint's GGUF
    shards and a pack that is built are never modified."""
    engram = cfg.get("engram", OWN_ENGRAM)
    suffix = "" if engram == OWN_ENGRAM else f"-engram-{engram}"
    ablate = cfg.get("variant") == "ablate" if ablate is None else ablate
    return Path(cfg["model_dir"]) / (f"ablate{suffix}/pack" if ablate else f"pack{suffix}")


def added_engrams(cfg, resolve=str):
    """The `engrams:` section of a configuration, checked: {name: its folder or file}."""
    engrams = cfg.get("engrams") or {}
    if not isinstance(engrams, dict):
        raise ValueError("engrams must be a mapping of a name to the folder or file with the Engram tables")
    for name in engrams:
        if not isinstance(name, str) or not MODEL_NAME.fullmatch(name) or name == OWN_ENGRAM:
            raise ValueError(f"engrams: {name!r} is not a usable name (lowercase letters, digits, '.', '_' and '-', "
                             f"at most 40, and not {OWN_ENGRAM}: that is the checkpoint's own table)")
    return {name: resolve(path) for name, path in engrams.items()}


def engram_sources(path):
    """The GGUF files of an added Engram: the file itself, or every GGUF file of the folder."""
    path = Path(path)
    return [path] if path.is_file() else sorted(path.glob("*.gguf")) if path.is_dir() else []


def added_models(cfg, resolve=str):
    """The `models:` section of a configuration, checked: {name: its folder}."""
    models = cfg.get("models") or {}
    if not isinstance(models, dict):
        raise ValueError("models must be a mapping of a name to the folder with its shards")
    for name in models:
        if not isinstance(name, str) or not MODEL_NAME.fullmatch(name) or name in MODELS or name in RESERVED_MODELS:
            raise ValueError(f"models: {name!r} is not a usable name (lowercase letters, digits, '.', '_' and '-', "
                             f"at most 40, and not {', '.join((*MODELS, *RESERVED_MODELS))})")
    return {name: resolve(folder) for name, folder in models.items()}


def added_files(folder):
    """Return weight shards and a list of their own Engram files, or None when absent."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    firsts = sorted(p for p in folder.glob("*-00001-of-*.gguf") if SHARD.fullmatch(p.name))
    if len(firsts) != 1:
        raise ValueError(f"{folder} holds " + ("no <name>-00001-of-0000N.gguf shard set" if not firsts else
                                              "more than one shard set: " + ", ".join(p.name for p in firsts)))
    match = SHARD.fullmatch(firsts[0].name)
    total = int(match["total"])
    if total < 2:
        raise ValueError(f"{firsts[0].name}: a shard set of one file has no shard for the Engram table")
    paths = [folder / f"{match['prefix']}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    if "Flash-1214-" in match["prefix"]:
        return flash1214.split_shards(paths, match["prefix"])
    engram = next((p for p in (paths[-1], folder / ENGRAM) if p.exists()), None)
    return paths[:-1], [engram] if engram else None


def builtin_shards(model):
    """Shard paths relative to a built-in model's configured folder."""
    spec = MODELS[model]
    return [Path(spec["shards"]) / f"{spec['prefix']}-{i:05d}-of-00006.gguf" for i in range(1, 6)]


def model_files(cfg):
    """Weight shards and Engram files in pack manifest order."""
    folder = Path(cfg["model_dir"])
    if cfg.get("checkpoint") == "nemochonk":
        return nemochonk.targets(folder), []
    chosen = None
    if cfg.get("engram", OWN_ENGRAM) != OWN_ENGRAM:   # another table than the checkpoint's own: an `engrams:` entry
        where = cfg["engrams"][cfg["engram"]]
        chosen = engram_sources(where)
        if not chosen:
            raise ValueError(f"the Engram {cfg['engram']} has no GGUF file: {where}")
    if cfg.get("model", "base") not in MODELS:
        shards, tables = added_files(folder)
        if cfg.get("checkpoint") == "1214":
            layout = flash1214.LAYOUTS.get(cfg["layout_1214"], flash1214.ATOMIC)
            if shards[0].name != layout.shard(1) or not tables:
                raise ValueError(f"{folder} does not match the selected 1214 layout")
        return shards, chosen or tables or [Path(cfg["base_model_dir"]) / ENGRAM]
    shards = [folder / path for path in builtin_shards(cfg.get("model", "base"))]
    engram = folder / ENGRAM
    if not engram.exists() and cfg.get("base_model_dir"):
        engram = Path(cfg["base_model_dir"]) / ENGRAM
    return shards, chosen or [engram]


def coder_prior(cfg, prior):
    """The routing prior (one line a layer: the layer, then a count for each of the 384 experts) in the Coder's
    numbering - its expert j of layer L is the base model's kept_experts[L][j] (the release's expert-selection file) -
    written beside the prior as prior-coder.txt. Its whole expert set fits VRAM and the RAM tier, so nothing is ever
    read from the disk or promoted: the warm-up order alone decides which experts the 3090 holds (without it, expert
    id order). None when the selection file or the prior does not fit."""
    selection = Path(cfg["model_dir"]) / "expert-selection" / f"{MODELS['coder']['prefix']}.kept-experts.json"
    try:
        kept = json.loads(selection.read_text())["kept_experts"]
        rows = []
        for line in prior.read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            ids, counts = kept[str(int(fields[0]))], fields[1:]
            if len(counts) != 384 or len(ids) != MODELS["coder"]["experts"] or not all(0 <= i < 384 for i in ids):
                return None
            rows.append(" ".join([fields[0]] + [counts[i] for i in ids]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    out = prior.with_name("prior-coder.txt")
    text = "\n".join(rows) + "\n"
    if not out.is_file() or out.read_text() != text:
        out.write_text(text)
    return out


def site_env(cfg):
    """The `env` section of a configuration, checked: sizing names (and the two harmless ones) only."""
    env = cfg.get("env") or {}
    if not isinstance(env, dict):
        raise ValueError("env must be a mapping")
    if any(not isinstance(k, str) for k in env):
        raise ValueError('environment names must be strings')
    if any(k.startswith(("STRATA_", "ABYSS_")) for k in env):
        raise ValueError("legacy environment names are not accepted; use config/legacy_names.yaml")
    if any(isinstance(v, bool) or not isinstance(v, (str, int, float)) for v in env.values()):
        raise ValueError("environment values must be strings or numbers, not YAML booleans")
    env = {k: str(v) for k, v in env.items()}
    # recording expert usage: the file with the seed off, or neither
    recording = env.get("MANTIC_USAGE", "0") not in ("0", "") and env.get("MANTIC_USAGE_SEED") == "0"
    allowed = set(SIZING_ENV) | set(ASSET_ENV) | ({"MANTIC_USAGE", "MANTIC_USAGE_SEED"} if recording else set())
    fixed = sorted(k for k in env if k not in allowed and (k in ENGINE_ENV or k in OWNED_ENV))
    if fixed:
        raise ValueError(f"{', '.join(fixed)}: fixed by the engine profile (mantic_config.py) and not configurable - "
                         "remove from env")
    other = sorted(k for k in env if k not in allowed)
    if other:
        raise ValueError(f"{', '.join(other)}: env holds only this machine's sizing ({', '.join(sorted(SIZING_ENV))}); "
                         "engine switches are not configuration")
    for key in SIZING_ENV:
        if key in env and not (env[key].isdigit() and int(env[key]) > 0):
            raise ValueError(f"{key} must be a positive whole number")
    # (a prompt's Engram rows are staged on the GPU inside this allowance - 20 MiB of it - and the engine takes no
    #  more than 320: src/core/engram_pipeline.hpp)
    if not 20 <= int(env.get("MANTIC_DS41_ENGRAM_GPU_MB", SIZING_ENV["MANTIC_DS41_ENGRAM_GPU_MB"])) <= 320:
        raise ValueError("MANTIC_DS41_ENGRAM_GPU_MB must be between 20 and 320")
    return env


def load(path=None, *, ablate=False, port=None, model=None, engram=None, quantize=False):
    path = Path(path or ROOT / "mantic.yaml").resolve()
    if not path.is_file():
        hint = " (copy mantic.example.yaml to mantic.yaml first)" if path == ROOT / "mantic.yaml" else ""
        raise FileNotFoundError(f"Missing configuration {path}{hint}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in {path} at {getattr(e, 'problem_mark', 'unknown location')}") from e
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    cfg = copy.deepcopy(raw)
    if cfg.get('backend', 'cuda') != 'cuda':
        raise ValueError('Mantic requires the CUDA coordinator and HIP expert lane')
    for name in ("vision", "mcp_servers", "mcpServers", "layer_split"):
        if cfg.get(name):
            raise ValueError(f"{name} is outside Mantic's supported configuration")
    def resolve(value):
        if not isinstance(value, str) or not value:
            raise ValueError('asset paths must be nonempty strings')
        p = Path(value).expanduser()
        return str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    for name, default in (("model_dir", "models/ds41"), ("draft_dir", "models/dspark"),
                          ("overlay_file", "models/overlay/attention.gguf")):
        cfg[name] = resolve(cfg.get(name, default))
    if "nemochonk_dmtp_dir" in cfg:
        cfg["nemochonk_dmtp_dir"] = resolve(cfg["nemochonk_dmtp_dir"])
    added = added_models(cfg, resolve)
    for name, subdir, marker in (("nemochonk", nemochonk.TARGET + "-GGUF", nemochonk.GGUF),
                                 (nemochonk.DERISKED_ID, nemochonk.DERISKED, nemochonk.INDEX)):
        local = Path(cfg["model_dir"]).parent / subdir
        if (local / marker).is_file() and str(local) not in added.values():
            added.setdefault(name, str(local))
            cfg["models"] = added
    if model is None:
        model = "base" if ablate else cfg.get("default_model", "base")
    if not isinstance(model, str):
        raise ValueError("default_model must be a model name")
    if "models" in cfg:
        cfg["models"] = added
    if model not in MODELS and model not in added:
        raise ValueError(f"unknown model {model!r}: the built-in ones are {', '.join(MODELS)}; mantic.yaml's "
                         f"`models:` names {', '.join(added) or 'none'}")
    for spec in MODELS.values():
        if "key" in spec:
            folder = cfg.get(spec["key"])
            cfg[spec["key"]] = resolve(folder) if folder is not None else str(Path(cfg["model_dir"]).parent / spec["folder"])
    if model != "base":
        if ablate:
            raise ValueError("--ablate applies to the base checkpoint only")
        # the served checkpoint's folder becomes model_dir; the base folder stays known for its Engram file
        cfg["base_model_dir"] = cfg["model_dir"]
        cfg["model_dir"] = cfg[MODELS[model]["key"]] if model in MODELS else added[model]
    cfg["model"] = model
    folder = Path(cfg["model_dir"])
    nemo = model in added and ((folder / nemochonk.GGUF).is_file() or nemochonk.is_derisked(folder))
    if "quantize" in raw or "nemochonk_quantize" in raw:
        raise ValueError("Use the --quantize launch flag instead of a configuration setting")
    if quantize and not nemo:
        raise ValueError("--quantize requires a NemoChonk model")
    cfg["layout_1214"] = flash1214.identify(folder, model) if model in added and not nemo else None
    cfg["checkpoint"] = "1214" if cfg["layout_1214"] else "1017"
    if cfg["layout_1214"]:
        layout = flash1214.LAYOUTS.get(cfg["layout_1214"], flash1214.ATOMIC)
        cfg["engram_format"] = layout.rows
        cfg["draft_dir"] = str(folder.parent)
        projector = flash1214.projector_path(folder, layout, raw)
        if projector:
            cfg["mmproj_file"] = str(projector)
    elif not nemo and "mmproj_file" not in raw:
        for directory in (folder, Path(cfg.get("base_model_dir", folder))):
            projector = directory / "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf"
            if projector.is_file():
                cfg["mmproj_file"] = str(projector)
                break
    # the Engram tables: the one asked for, else the file's `engram:`, else the checkpoint's own
    engrams = added_engrams(cfg, resolve)
    if "engrams" in cfg:
        cfg["engrams"] = engrams
    preferred = OWN_ENGRAM if nemo or cfg["checkpoint"] == "1214" else cfg.get("engram", OWN_ENGRAM)
    chosen = engram if engram is not None else preferred
    if chosen != OWN_ENGRAM and chosen not in engrams:
        raise ValueError(f"unknown Engram {chosen!r}: {OWN_ENGRAM} is the checkpoint's own; mantic.yaml's `engrams:` "
                         f"names {', '.join(engrams) or 'none'}")
    cfg["engram"] = chosen
    if cfg["checkpoint"] == "1214" and chosen != OWN_ENGRAM:
        raise ValueError("1214 requires its own Engram table")
    context =cfg.get("max_context", DEFAULT_CONTEXT)
    if type(context) is not int or not 4096 <= context <= MAX_CONTEXT:
        raise ValueError(f"max_context must be an integer between 4096 and {MAX_CONTEXT}")
    # The memory of the engine's resident conversations (up to SESSIONS at once; one is bounded by max_context):
    # their attention caches take about 3 KB of VRAM a token, and the expert pool has what they leave.
    # dynamic_pool: true - nothing is reserved: a conversation takes the memory out of the expert pool as it grows
    #   and gives it back when it leaves, and every conversation may reach max_context (the engine's start lines say
    #   what the card allows of that). context_pool is not used then.
    # otherwise - context_pool tokens are reserved when the engine loads (default: max_context, which the
    #   conversations then share), and the conversations hold that many together: beyond it idle ones are parked in
    #   host memory and requests wait for room. The expert pool and the prompt chunk are fixed at the load.
    dynamic_kv = cfg.get("dynamic_kv", True)
    if type(dynamic_kv) is not bool:
        raise ValueError("dynamic_kv must be true or false")
    dynamic = cfg.get("dynamic_pool", True)
    if type(dynamic) is not bool:
        raise ValueError("dynamic_pool must be true or false")
    pool = cfg.get("context_pool", context)
    if type(pool) is not int or not context <= pool <= SESSIONS * MAX_CONTEXT:
        raise ValueError(f"context_pool must be an integer between max_context ({context}) and {SESSIONS * MAX_CONTEXT}")
    if dynamic and "context_pool" in cfg:
        warnings.warn("context_pool is ignored with dynamic pooling. Set dynamic_pool: false to reserve it.",
                      stacklevel=2)
    memory = cfg.get("container_memory_gb", DEFAULT_CONTAINER_MEMORY_GB)
    if type(memory) is not int or not 32 <= memory <= 4096:
        raise ValueError("container_memory_gb must be an integer between 32 and 4096")
    cfg["container_memory_gb"] = memory
    variant = model if model != "base" else "ablate" if ablate else "base"
    cfg.update(host=cfg.get("host", "127.0.0.1"), port=port if port is not None else cfg.get("port", 18030),
               model_name=cfg.get("model_name", "ds41"), max_context=context, dynamic_pool=dynamic, dynamic_kv=dynamic_kv,
               context_pool=SESSIONS * context if dynamic else pool,
               # setup: what this model with this Engram is called where each has files of its own - the
               # calibration, the pack's manifest (the variant alone with the checkpoint's own table, as before)
               variant=variant, setup=variant if chosen == OWN_ENGRAM else f"{variant}+{chosen}",
               cwd=str(ROOT), gpu=[0])
    if type(cfg["port"]) is not int or not 1 <= cfg["port"] <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")
    if nemo:
        if chosen != OWN_ENGRAM:
            raise ValueError("NemoChonk has no Engram table")
        return nemochonk.configure(cfg, ROOT, resolve, quantize=quantize)
    if cfg["model_name"] != "ds41":
        raise ValueError("the supported served model name is ds41")
    pack = pack_dir(cfg)
    cfg.update(exe=str(ROOT / "build/mantic-engine"),
               args=["--glm-pack", str(pack), "--max-context", str(context),
                     *(["--dynamic-kv"] if dynamic_kv else []),
                     *(["--dynamic-pool"] if dynamic else ["--context-pool", str(pool)] if pool != context else []),
                     "--prefill", "auto"],
               tokenizer=str(pack / "tokenizer"), log=str(ROOT / "logs/engine.log"))
    # mtmd only needs the vocabulary from the language model. Maya's vocabulary-only GGUF
    # translates its pre-tokenizer name for the pinned mtmd build.
    if cfg.get("mmproj_file") is not None:
        cfg["mmproj_file"] = resolve(cfg["mmproj_file"])
        if cfg["layout_1214"]:
            vocab = folder.parent / flash1214.MAYA_CACHE / "vocab.gguf" if layout.maya else folder / layout.shard(1)
        else:
            vocab = model_files(cfg)[0][0]
        cfg.update(vision_exe=str(ROOT / "build/mantic-vision"), vision_model=str(vocab),
                   vision_dir=str(ROOT / "runtime/vision"))
    # The engine's environment: its profile (ENGINE_ENV - code, never the file's), then this machine's sizing (the
    # defaults, then the file's env).
    merged = {**ENGINE_ENV, **SIZING_ENV, **site_env(cfg)}
    if int(merged["MANTIC_RAM_GB"]) + TIER_HEADROOM_GB > memory:
        raise ValueError(f"MANTIC_RAM_GB {merged['MANTIC_RAM_GB']} needs container_memory_gb of at least "
                         f"{int(merged['MANTIC_RAM_GB']) + TIER_HEADROOM_GB} (the tier plus {TIER_HEADROOM_GB} GiB)")
    cfg["env"] = merged
    if cfg['env'].get('MANTIC_EXECUTION_PACK'):
        cfg['env']['MANTIC_EXECUTION_PACK'] = resolve(cfg['env']['MANTIC_EXECUTION_PACK'])
    cfg["env"].update(CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0",
                      MANTIC_DS4_DSPARK=str(draft_path(cfg)))
    # the tiers' warm-up order (it changes no route): this machine's routing profile when it has one
    # (recorded on the 384-expert checkpoints; the Coder gets it in its own numbering)
    prior = ROOT / "runtime/usage/prior.txt"
    if prior.is_file():
        # (an added model has the checkpoint's 384 experts in its own numbering: validate_assets)
        prior = prior if model not in MODELS or MODELS[model]["experts"] == 384 else coder_prior(cfg, prior)
        if prior is not None:
            cfg["env"]["MANTIC_PRIOR"] = str(prior)
    # DeepSeek's recommended sampling for V4.1-Flash-1017 (model card): temperature 1.0, top_p 1.0, no top-k (0: the
    # whole vocabulary), max_tokens of at least 256K
    cfg.setdefault("sampling", {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_tokens": 262144})
    # New executable/paths are a new calibration identity. Never bless the old artifact.
    cfg["env"].pop("MANTIC_PREFILL_EXECUTOR_CALIBRATION", None)
    calibration = ROOT / "runtime/calibration" / (cfg["setup"] + ".json")
    if calibration.is_file():
        cfg["env"]["MANTIC_PREFILL_EXECUTOR_CALIBRATION"] = str(calibration)
    cfg["allow_shutdown"] = False
    # an output cap larger than the context leaves room for is served as that room (the prompt itself is never
    # truncated: one that leaves no room is still refused) - with a 256K max_tokens, a prompt over 262,136 tokens
    # at max_context 524,288 would otherwise be refused outright
    cfg["fit_max_tokens"] = True
    cfg.setdefault('api_key', os.environ.get('MANTIC_API_KEY', ''))
    return cfg


class StalePack(ValueError):
    """The pack was built from other files than the configuration names now: it has to be built again."""


def is_maya(cfg):
    return flash1214.LAYOUTS.get(cfg.get("layout_1214"), flash1214.ATOMIC).maya


def draft_path(cfg):
    root = Path(cfg["draft_dir"])
    if cfg.get("checkpoint") != "1214":
        return root / DRAFT
    layout = flash1214.LAYOUTS.get(cfg.get("layout_1214"), flash1214.ATOMIC)
    return root / (flash1214.MAYA_CACHE + "/dspark.gguf" if layout.maya else layout.draft[0])


def verify_1214(cfg, sources, *, prepare=False, progress=None):
    """AtomicChat ships SHA256SUMS. Other publishers use the pinned catalog directly."""
    from tools.source_integrity import file_hash, stamped_hash
    folder = Path(cfg["draft_dir"])
    name = cfg.get("layout_1214")
    if name in flash1214.LAYOUTS:
        from tools.download_catalog import read_catalog
        spec = read_catalog(ROOT)["models"].get(name)
        if not spec:
            raise ValueError(f"Missing download pins for {name}")
        layout = flash1214.LAYOUTS[name]
        # Check every size before spending minutes hashing the model shards.
        checks = []
        for path in sources:
            key = path.relative_to(folder).as_posix()
            if path.parent == Path(cfg["model_dir"]):
                key = path.name if path.name in layout.vision else f"{layout.folder}/{path.name}"
            pin = spec["files"].get(key)
            if not pin:
                raise ValueError(f"{name}: unexpected file {path}")
            size = path.stat().st_size
            if size != pin["bytes"]:
                raise ValueError(f"{name}: {path} has {size} bytes, expected {pin['bytes']} bytes. "
                                 f"Use {key} from {spec['repo']} at {spec['revision']}.")
            checks.append((path, pin))
        for path, pin in checks:
            if prepare:
                file_hash(path, pin["sha256"], progress=progress)
            elif stamped_hash(path) != pin["sha256"]:
                raise StalePack(f"{path} needs verification against the download catalog")
        return
    manifest = folder / "SHA256SUMS"
    expected = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        if name in expected or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid checksum entry for {name}")
        expected[name] = digest
    for path in sources:
        name = path.relative_to(folder).as_posix()
        if path.name == PROJECTOR_1214:
            name = PROJECTOR_1214
        if name not in expected:
            raise ValueError(f"Missing SHA256SUMS entry for {name}")
        if prepare:
            file_hash(path, expected[name], progress=progress)
        elif stamped_hash(path) != expected[name]:
            raise StalePack(f"{name} needs verification against SHA256SUMS")


def pinned_pack(cfg):
    """Whether the release pins every source of this configuration's pack (config/downloads.yaml): a built-in
    model with the checkpoint's own Engram table. An added model or another Engram is held to its pack's own record."""
    return cfg.get('model', 'base') in MODELS and cfg.get('engram', OWN_ENGRAM) == OWN_ENGRAM


def validate_assets(cfg, *, binary=True):
    if cfg.get("checkpoint") == "nemochonk":
        return nemochonk.assets(cfg, binary=binary)
    shards, engrams = model_files(cfg)
    required = [*shards, *engrams]
    count = len(required)   # the pack's sources: the shards, then the file or files with the Engram tables
    required += [draft_path(cfg),
                 Path(cfg["tokenizer"]) / "vocab.json", Path(cfg["tokenizer"]) / "chat_template.jinja"]
    pack = Path(cfg["args"][1])
    required += [pack / n for n in ("index.txt", "native_experts.txt", "engram.txt", "dense.bin", "shards.txt", "sources.sha256")]
    if cfg["variant"] == "ablate":
        required += [Path(cfg["overlay_file"]), pack.parent / "overlay.json"]
    if binary:
        required += [Path(cfg["exe"]), ROOT / "build/libmantic_igpu.so"]
    if cfg.get("mmproj_file"):   # (appended last: the shard checks below index the list from its start)
        required.append(Path(cfg["mmproj_file"]))
        if binary:
            required.append(Path(cfg["vision_exe"]))
    if cfg['env'].get('MANTIC_EXECUTION_PACK'):
        required.append(Path(cfg['env']['MANTIC_EXECUTION_PACK']))
    if is_maya(cfg):
        from tools.maya_companions import cache_current
        if not cache_current(Path(cfg["draft_dir"]), bool(cfg.get("mmproj_file"))):
            raise StalePack("Maya companions need preparation")
        if cfg.get("mmproj_file"):
            required.append(Path(cfg["vision_model"]))
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise ValueError("missing assets:\n" + "\n".join(missing))
    from tools.shard_manifest import read_manifest
    entries = read_manifest(pack)
    if any(p.is_symlink() or p.stat().st_nlink != 1 for p in required):
        raise ValueError('Model assets must be independent regular files, without links')
    sources = ([required[0], Path(cfg['overlay_file']), *required[1:count]] if cfg['variant'] == 'ablate'
               else required[:count])
    model = cfg.get('model', 'base')
    added = model not in MODELS
    if [p for _, p in entries] != sources:
        raise StalePack('Shard manifest does not match the configured model')
    actual = {p.name for p in Path(cfg["draft_dir"]).glob("*.gguf")}
    if cfg.get("checkpoint") == "1214":
        verify_1214(cfg, [*sources, *flash1214.companions(cfg)])
    elif actual != {DRAFT}:
        raise ValueError("draft_dir must contain exactly the pinned DSpark GGUF")
    from tools.download_catalog import read_catalog
    catalog = read_catalog(ROOT)
    shared = catalog['shared_1017']
    pins = {ENGRAM: shared['engram'], DRAFT: shared['draft']}
    if not added:
        if model not in catalog['models']:
            raise ValueError(f'Missing pins for {model} in config/downloads.yaml')
        files = catalog['models'][model]['files']
        pins.update({Path(filename).name: pin for filename, pin in files.items()})

    def pinned_hash(path):
        if path == Path(cfg['overlay_file']):
            return shared['overlay']['sha256']
        return pins.get(path.name, {}).get('sha256')

    if not pinned_pack(cfg):
        # An added model or another Engram's tables use the record the pack was built with
        # (sources.sha256: the hash, size and name of every source). A start never rereads the weights - the pinned
        # builds are held to their sizes too - so each source must still be the file that was hashed then: the same
        # size, and the hash stamp beside it (tools/source_integrity.py: bound to the file's inode, size and times)
        # still saying that hash. A source the release does pin (a built-in model's shards under another Engram, the
        # overlay) must have been the release's file as well.
        from tools.source_integrity import stamped_hash
        rows = [row.split() for row in (pack / 'sources.sha256').read_text().splitlines()]
        if len(rows) != len(entries) or any(len(row) != 3 for row in rows):
            raise StalePack('Source record does not match the shard manifest')
        for (digest, size, name), (alias, path) in zip(rows, entries):
            if name != alias or size != str(path.stat().st_size) or stamped_hash(path) != digest:
                raise StalePack(f'{path} is not the file its pack was built from')
            pin = pinned_hash(path)
            if not added and pin is not None and digest != pin:
                raise ValueError(f'Source differs from the pinned checkpoint: {path}')
    else:
        source_pins = {}
        for alias, path in entries:
            source_pins[alias] = f'{pinned_hash(path)} {path.stat().st_size} {alias}'
        if (pack / 'sources.sha256').read_text().splitlines() != list(source_pins.values()):
            raise ValueError('Source manifest differs from the pinned checkpoint')
    served = {p.name: p for p in required}
    for name, pin in pins.items():
        path = served.get(name)
        if path is not None and path.stat().st_size != pin['bytes']:
            raise ValueError(f'Asset size differs from the pinned checkpoint: {path}')
    from tools.gguf_reader import GGUFFile
    metadata = GGUFFile(required[0]).metadata
    expected = {'general.architecture': 'deepseek41', 'deepseek41.block_count': 40,
                'deepseek41.embedding_length': 5120,
                'deepseek41.expert_count': 384 if added else MODELS[cfg.get('model', 'base')]['experts'],
                'deepseek41.expert_used_count': 6}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('GGUF geometry differs from the supported DS4.1 checkpoint')
    if cfg['variant'] == 'ablate':
        overlay = json.loads((pack.parent / 'overlay.json').read_text())
        for name, expected_hash in overlay['sha256'].items():
            with Path(name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected_hash:
                    raise ValueError(f'Overlay asset changed: {name}')
    if cfg.get('mmproj_file'):
        # The downloader checks the digest. A start checks the size and encoder geometry.
        mmproj = Path(cfg['mmproj_file'])
        if cfg.get('checkpoint') != '1214' and mmproj.stat().st_size != shared['mmproj']['bytes']:
            raise ValueError(f'The vision projector differs from the pinned one ({shared["mmproj"]["file"]}): {mmproj}')
        projector = GGUFFile(mmproj).metadata
        if projector.get('clip.projector_type') != 'deepseek41v' or projector.get('clip.vision.projection_dim') != 5120:
            raise ValueError(f'{mmproj} is not DeepSeek V4.1\'s vision projector')
    if binary:
        build = json.loads((ROOT / 'build/BUILD.json').read_text())
        if not isinstance(build, dict) or not isinstance(build.get('files'), dict):
            raise ValueError('Malformed installed build manifest')
        for name in ('mantic-engine', 'libmantic_igpu.so', *(['mantic-vision'] if cfg.get('mmproj_file') else [])):
            with (ROOT / 'build' / name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != build['files'].get(name):
                    raise ValueError(f'Installed build identity differs: {name}')
    return required


def write_effective(cfg):
    path = ROOT / "runtime/effective-config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(cfg, indent=2) + "\n")
    temp.chmod(0o600)
    temp.replace(path)
    return path
