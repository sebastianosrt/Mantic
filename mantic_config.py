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

ROOT = Path(__file__).resolve().parent
DRAFT = "DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf"
PREFIX_1214 = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS"
DRAFT_1214 = "DeepSeek-V4.1-Flash-1214-DSpark.gguf"
PROJECTOR_1214 = "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
PREFIX = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS"
ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
# The checkpoints Mantic serves, all ISTA-DASLab GSQ-RCO builds of DeepSeek-V4.1-Flash-1017 (pinned in
# config/models.lock.yaml): "base" is the IQ2_XXS build in model_dir - what `mantic serve` runs; `--small` runs the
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
# publisher's quant. Nothing pins such a model's bytes in this repository: its files are found in the folder
# (added_files) and its pack's own source record is its pin (validate_assets). The Engram table is the set's last shard
# when the folder has it, else an Engram file in the folder, else model_dir's - the table is the same in every build.
MODEL_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
RESERVED_MODELS = ("ablate",)   # (--ablate's own calibration and manifest name)
SHARD = re.compile(r"(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf")
# The Engram tables a start reads. "iq4_nl" is the checkpoint's own: the pinned IQ4_NL file (an added folder's own
# last shard when it has one). A mantic.yaml adds others (`engrams:` - a name: the folder, or the file, that holds the
# two tables as GGUF - one file with both, or a file a table as Project Maya's Q6_K ones), and `engram:` names the one
# a start reads unless --engram says another. The tables are the same rows in every release - only their quantization
# differs - so any of them serves any model. A model has a pack for each: <folder>/pack with its own table (as
# before), <folder>/pack-engram-<name> with another one, and a calibration for each (cfg["setup"]: <variant>+<name>).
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
    """Return weight shards and the separate Engram table, when present."""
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
    if "Flash-1214-" in match["prefix"] and match["prefix"] != PREFIX_1214:
        raise ValueError(f"{folder}: the supported 1214 bundle is GSQ-RCO IQ2_XXS")
    if match["prefix"] == PREFIX_1214:
        from tools.gguf_reader import GGUFFile
        if total != 7:
            raise ValueError(f"{folder}: expected seven 1214 IQ2_XXS shards")
        tables = []
        for path in paths:
            if not path.is_file():
                raise ValueError(f"{path.name}: missing shard, download may still be in progress")
            try:
                gguf = GGUFFile(path)
                file_size = path.stat().st_size
                for tensor in gguf.tensors:
                    size = tensor.expected_bytes()
                    if size is None or gguf.data_start + tensor.offset + size > file_size:
                        raise ValueError(f"unsupported or incomplete tensor {tensor.name}")
                if any(t.name.endswith(ENGRAM_TENSORS) for t in gguf.tensors):
                    table = gguf.tensors[0]
                    if (len(gguf.tensors) != 1 or table.name != "per_layer_token_embd.weight" or
                            table.type_name != "IQ4_NL" or len(table.shape) != 2 or table.shape[0] != 256):
                        raise ValueError("expected a standalone IQ4_NL Engram table with width 256")
                    tables.append(path)
            except Exception as e:
                raise ValueError(f"{path.name}: {e}") from e
        if len(tables) != 1:
            raise ValueError(f"{folder}: expected one Engram table")
        return [p for p in paths if p != tables[0]], tables[0]
    engram = next((p for p in (paths[-1], folder / ENGRAM) if p.exists()), None)
    return paths[:-1], engram


def model_files(cfg):
    """The served checkpoint's shards (five in the pinned builds) and the file or files with its Engram tables (one
    for the checkpoint's own table), in the order the pack's shard manifest lists them."""
    folder = Path(cfg["model_dir"])
    chosen = None
    if cfg.get("engram", OWN_ENGRAM) != OWN_ENGRAM:   # another table than the checkpoint's own: an `engrams:` entry
        where = cfg["engrams"][cfg["engram"]]
        chosen = engram_sources(where)
        if not chosen:
            raise ValueError(f"the Engram {cfg['engram']} has no GGUF file: {where}")
    if cfg.get("model", "base") not in MODELS:
        shards, engram = added_files(folder)
        return shards, chosen or [engram or Path(cfg["base_model_dir"]) / ENGRAM]
    spec = MODELS[cfg.get("model", "base")]
    shards = [folder / spec["shards"] / f"{spec['prefix']}-{i:05d}-of-00006.gguf" for i in range(1, 6)]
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


def load(path=None, *, ablate=False, port=None, model=None, engram=None):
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
    added = added_models(cfg, resolve)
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
    if model in added and (Path(cfg["model_dir"]) / f"{PREFIX_1214}-00001-of-00007.gguf").is_file():
        root = Path(cfg["model_dir"]).parent
        cfg["checkpoint"] = "1214"
        cfg["draft_dir"] = str(root)
        if cfg.get("mmproj_file") is not None:
            cfg["mmproj_file"] = str(root / PROJECTOR_1214)
    else:
        cfg["checkpoint"] = "1017"
    # the Engram tables: the one asked for, else the file's `engram:`, else the checkpoint's own
    engrams = added_engrams(cfg, resolve)
    if "engrams" in cfg:
        cfg["engrams"] = engrams
    preferred = OWN_ENGRAM if cfg["checkpoint"] == "1214" else cfg.get("engram", OWN_ENGRAM)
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
    if cfg["model_name"] != "ds41":
        raise ValueError("the supported served model name is ds41")
    pack = pack_dir(cfg)
    cfg.update(exe=str(ROOT / "build/mantic-engine"),
               args=["--glm-pack", str(pack), "--max-context", str(context),
                     *(["--dynamic-kv"] if dynamic_kv else []),
                     *(["--dynamic-pool"] if dynamic else ["--context-pool", str(pool)] if pool != context else []),
                     "--prefill", "auto"],
               tokenizer=str(pack / "tokenizer"), log=str(ROOT / "logs/engine.log"))
    # Pictures (serve/vision.py): mmproj_file names the checkpoint's own vision encoder, which build/mantic-vision
    # runs; one file serves every pack (base, --small, --coder), as the release says.  Without the key the
    # service reads text only.
    if cfg.get("mmproj_file") is not None:
        cfg["mmproj_file"] = resolve(cfg["mmproj_file"])
        cfg.update(vision_exe=str(ROOT / "build/mantic-vision"), vision_model=str(model_files(cfg)[0][0]),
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


def draft_path(cfg):
    return Path(cfg["draft_dir"]) / (DRAFT_1214 if cfg.get("checkpoint") == "1214" else DRAFT)


def verify_1214(cfg, sources, *, prepare=False, progress=None):
    """Check all release files against the bundle's own checksums before conversion."""
    from tools.source_integrity import file_hash, stamped_hash
    folder = Path(cfg["draft_dir"])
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
        if name not in expected:
            raise ValueError(f"Missing SHA256SUMS entry for {name}")
        if prepare:
            file_hash(path, expected[name], progress=progress)
        elif stamped_hash(path) != expected[name]:
            raise StalePack(f"{name} needs verification against SHA256SUMS")


def pinned_pack(cfg):
    """Whether the release pins every source of this configuration's pack (config/models.lock.yaml): a built-in
    model with the checkpoint's own Engram table. An added model or another Engram is held to its pack's own record."""
    return cfg.get('model', 'base') in MODELS and cfg.get('engram', OWN_ENGRAM) == OWN_ENGRAM


def validate_assets(cfg, *, binary=True):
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
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise ValueError("missing assets:\n" + "\n".join(missing))
    from tools.shard_manifest import read_manifest
    entries = read_manifest(pack)
    if any(p.is_symlink() or p.stat().st_nlink != 1 for p in required):
        raise ValueError('Model assets must be independent regular files, without links')
    sources = ([required[0], Path(cfg['overlay_file']), *required[1:count]] if cfg['variant'] == 'ablate'
               else required[:count])
    added = cfg.get('model', 'base') not in MODELS
    if [p for _, p in entries] != sources:
        raise StalePack('Shard manifest does not match the configured model')
    actual = {p.name for p in Path(cfg["draft_dir"]).glob("*.gguf")}
    if cfg.get("checkpoint") == "1214":
        verify_1214(cfg, [*sources, draft_path(cfg), *([Path(cfg["mmproj_file"])] if cfg.get("mmproj_file") else [])])
    elif actual != {DRAFT}:
        raise ValueError("draft_dir must contain exactly the pinned DSpark GGUF")
    pins = json.loads((ROOT / 'config/models.lock.yaml').read_text())
    if not pinned_pack(cfg):
        # No release pins an added model or another Engram's tables: the pin is the record the pack was built with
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
            pin = pins.get('overlay_sha256') if path == Path(cfg['overlay_file']) else pins['sha256'].get(path.name)
            if not added and pin is not None and digest != pin:
                raise ValueError(f'Source differs from the pinned checkpoint: {path}')
    else:
        source_pins = {}
        for alias, path in entries:
            expected_hash = pins['overlay_sha256'] if path == Path(cfg['overlay_file']) else pins['sha256'].get(path.name)
            source_pins[alias] = f'{expected_hash} {path.stat().st_size} {alias}'
        if (pack / 'sources.sha256').read_text().splitlines() != list(source_pins.values()):
            raise ValueError('Source manifest differs from the pinned checkpoint')
    served = {p.name: p for p in required}
    for name, expected in pins.get('file_sizes', {}).items():
        path = served.get(name)
        if path is not None and path.stat().st_size != expected:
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
        # the pinned projector: its size, and that it is DeepSeek V4.1's encoder for this width (its SHA-256 is
        # checked once, by hand: README "Images")
        mmproj = Path(cfg['mmproj_file'])
        if cfg.get('checkpoint') != '1214' and mmproj.stat().st_size != pins['mmproj_bytes']:
            raise ValueError(f'The vision projector differs from the pinned one ({pins["mmproj_filename"]}): {mmproj}')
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
