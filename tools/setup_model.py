"""What a model needs before it can be served, and making it: its pack and its prefill calibration.

`./mantic serve` starts what is ready and names what is not. This module is the other half, for ./mantic.sh's screen
(cli/tui.py): `pending` says which steps a model still needs, `pack_command` and `calibrate` do them, `inspect_folder`
and `register_model` add a folder of shards to mantic.yaml's `models:`.

The calibration is the measurement the deployments made by hand: the engine, as the service runs it, reads a
4,096-token and a 32,768-token agent prompt twice with its prefill statistics on (tools/bench_ds41_prefill.py), and
tools/calibrate_ds41_prefill.py turns what the Radeon lane measured into runtime/calibration/<variant>.json. It is
bound to the engine build, the Radeon library and the model's files; one made for others is not used by the service
(serve/engine.py), so `pending` asks for a new one.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

import mantic_config
from mantic_config import (ENGRAM, ENGRAM_TENSORS, MODELS, MODEL_NAME, OWN_ENGRAM, SHARD, StalePack, added_files,
                           engram_sources, model_files, pinned_pack, validate_assets)
from tools import flash1214
from tools.calibrate_ds41_prefill import build, hash_file, kernel_contract, model_identity

CASES = ((4096, "agent4096"), (32768, "agent32768"))
OUTPUT_TOKENS = 64
REPETITIONS = 2
IDLE_TIMEOUT_S = 3600   # the longest the engine may take over one prompt before the measurement gives up
CONTAINER = "mantic-calibrate"
# The pause between the measurement's engine and the service's: back-to-back loads of a model this size had
# systemd-oomd kill the second one (rounds 11 and 14), and 90 s between them never did.
SETTLE_S = 90
GEOMETRY = {"general.architecture": "deepseek41", "deepseek41.block_count": 40, "deepseek41.embedding_length": 5120,
            "deepseek41.expert_count": 384, "deepseek41.expert_used_count": 6}
CHECKPOINT = "DeepSeek-V4.1-Flash-1017-"
ENGRAM_LAYERS = (1, 14)   # the two layers that read an Engram table (deepseek41.ple.layers)
ENGRAM_WIDTH = 256        # a row's values
ENGRAM_ROWS = ("IQ4_NL", "Q5_K", "Q6_K")   # the row formats the engine reads (src/core/engram_rows.cuh)


def root():
    return Path(mantic_config.ROOT)


def setup_name(cfg):
    """What this model with this Engram is called where each has files of its own: `base`, `ud-iq1_m+q6_k`."""
    return cfg.get("setup", cfg["variant"])


def calibration_file(cfg):
    return root() / "runtime/calibration" / (setup_name(cfg) + ".json")


def unmeasurable_file(cfg):
    """Where a measurement that gave no usable figures says so, for the identity it was made on."""
    return root() / "runtime/calibration/none" / (setup_name(cfg) + ".json")


def host_identity(cfg):
    """The parts of a calibration's identity the host can tell without the engine's container: the installed engine
    and Radeon library, the model's files (the pack, its sources, the drafter) and the kernels the profile selects."""
    exe = Path(cfg["exe"])
    return {"engine_sha256": hash_file(exe), "hip_sha256": hash_file(exe.parent / "libmantic_igpu.so"),
            "model_id": model_identity(cfg, cfg["env"])[0], "kernel_contract": kernel_contract(cfg["env"])}


def calibration_state(cfg):
    """-> "current" (the service will use it), "missing", "stale" (made for another engine build or other files) or
    "none" (measured on this build and these files: nothing usable, see unmeasurable_file)."""
    try:
        now = host_identity(cfg)
    except (OSError, ValueError):
        return "missing"

    def made_for(path):
        try:
            recorded = json.loads(path.read_text())["identity"]
            return all(recorded.get(key) == value for key, value in now.items())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    path = calibration_file(cfg)
    if made_for(path):
        return "current"
    if made_for(unmeasurable_file(cfg)):
        return "none"
    return "stale" if path.is_file() else "missing"


def pending(cfg):
    """-> (the steps this model needs before a start: "pack", "calibration"; why it cannot be served at all, or None).
    A pack is built when there is none - and again, for an added model or another Engram than the checkpoint's own,
    when its files are no longer the ones it was built from. A calibration follows a new pack (it is bound to the
    pack's files) and is made when none fits."""
    try:
        if cfg.get("checkpoint") == "nemochonk":
            mantic_config.nemochonk.assets(cfg, verify=False)
            return [], None
        shards, engrams = model_files(cfg)
    except ValueError as e:
        return [], str(e)
    needed = [*shards, *engrams, Path(cfg["exe"]),
              Path(cfg["exe"]).parent / "libmantic_igpu.so"]
    if cfg.get("checkpoint") == "1214":
        needed.extend(flash1214.companions(cfg))
        if cfg.get("layout_1214") not in flash1214.LAYOUTS:
            needed.append(Path(cfg["draft_dir"]) / "SHA256SUMS")
    else:
        needed.append(mantic_config.draft_path(cfg))
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        return [], "missing: " + ", ".join(missing)
    pack = Path(cfg["args"][1])
    if not pack.exists():
        return ["pack", "calibration"], None
    try:
        validate_assets(cfg)
    except StalePack as e:
        if pinned_pack(cfg):   # (the release's own files: never repacked on its own)
            return [], str(e)
        return ["pack", "calibration"], None
    except (OSError, ValueError) as e:
        return [], str(e)
    return (["calibration"] if calibration_state(cfg) in ("missing", "stale") else []), None


def pack_command(cfg, config):
    """The pack's build, as a command (tools/prepare_assets.py; no GPU). A pack that is there is one `pending` found
    stale: it is moved aside first, never deleted (<pack>.stale-<time> beside it)."""
    if cfg.get("checkpoint") == "nemochonk":
        raise ValueError("NemoChonk loads its weights directly and has no pack")
    pack = Path(cfg["args"][1])
    if pack.exists():
        pack.rename(pack.with_name(f"{pack.name}.stale-{time.strftime('%Y%m%d-%H%M%S')}"))
    return [sys.executable, "-m", "tools.prepare_assets", "--config", str(config), "--model", cfg.get("model", "base"),
            *(["--engram", cfg["engram"]] if cfg.get("engram", OWN_ENGRAM) != OWN_ENGRAM else [])]


def calibration_prompts(cfg, out):
    """The two prompts the measurement reads: agent transcripts over this checkout's own sources, rendered by the
    pack's chat template and tokenizer (tools/make_ds41_long_fixtures.py) -> a prompt file for the benchmark."""
    from tools.make_ds41_long_fixtures import BOS, ChatTemplate, Tokenizer, build as transcript, ids_hash
    tokenizer = Tokenizer.from_dir(cfg["tokenizer"])
    template = ChatTemplate(Path(cfg["tokenizer"]) / "chat_template.jinja", bos_token=BOS, dsml41=True)
    cases = []
    for length, name in CASES:
        ids, _ = transcript(root(), tokenizer, template, length, "edit", 1017 + length)
        cases.append({"name": name, "workload": "agent", "ids_sha256": ids_hash(ids), "tokens": OUTPUT_TOKENS, "ids": ids})
    Path(out).write_text(json.dumps({"description": "prefill calibration prompts (token ids only)", "cases": cases}) + "\n")
    return [name for _, name in CASES]


@contextmanager
def gpu():
    """The shared GPU lock, held for a measurement; a busy card is refused, never taken (as tools/launch.py does)."""
    from tools.launch import GPU_LOCK, capture
    GPU_LOCK.touch(exist_ok=True)
    with GPU_LOCK.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another GPU operation or startup owns the lock") from None
        if capture(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
            raise RuntimeError("The GPU is in use by another process: the calibration needs it to itself")
        yield


def run_here(cmd):
    return subprocess.run(cmd, cwd=root()).returncode


def calibrate(cfg, run=run_here, note=print):
    """Measure and install this model's prefill calibration. `run(argv) -> exit code` runs the container (the
    screen shows its output); -> the calibration's file, or None when the measurement gave no usable figures or did
    not finish (said through `note`, and recorded so the next start does not measure again). A GPU that is in use
    is a RuntimeError: nothing was measured, and a start would be refused as well."""
    from tools.launch import ensure_image, tool_command
    work = root() / "runtime/calibration/work" / setup_name(cfg)
    if work.exists():
        shutil.rmtree(work)   # (this module's own scratch folder: the run before)
    work.mkdir(parents=True)
    names = calibration_prompts(cfg, work / "prompts.json")
    measured = dict(cfg, api_key="", env={k: v for k, v in cfg["env"].items()
                                          if k != "MANTIC_PREFILL_EXECUTOR_CALIBRATION"})
    measured["env"]["MANTIC_PREFILL_STATS"] = str(work / "profile.jsonl")
    (work / "config.json").write_text(json.dumps(measured, indent=2) + "\n")
    ensure_image()
    with gpu():
        code = run(tool_command(cfg, CONTAINER, [
            "python", "-m", "tools.bench_ds41_prefill", "--config", work / "config.json",
            "--prompts", work / "prompts.json", "--out", work / "run", "--cases", *names,
            "--output-tokens", OUTPUT_TOKENS, "--warmups", 0, "--repetitions", REPETITIONS,
            # (a quant with much of itself on the SSD reads the long prompt for minutes: 250 s for unsloth's IQ2_XXS)
            "--idle-timeout", IDLE_TIMEOUT_S, "--record-calibration-identity"]))
    result = work / "run/result.json"
    try:
        if code or not result.is_file():
            raise ValueError(f"the measurement did not finish (exit code {code}; the engine's output is in "
                             f"{work / 'run/engine.log'})")
        recorded = json.loads(result.read_text())
        if not recorded.get("calibration_identity"):
            raise ValueError((recorded.get("calibration") or {}).get("reason") or "the run recorded no identity")
        artifact = build(result, [work / "profile.jsonl"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        # Nothing usable: the Radeon lane measured too little (a quant whose layers it does not take), or the run
        # itself ended early. A calibration only seeds the prompt planner - the service plans from what it measures
        # as it runs - so the model is served without one, and this build and these files are not measured again
        # (deleting the record below is how to ask for another try).
        record = unmeasurable_file(cfg)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"identity": host_identity(cfg), "reason": str(e), "time": time.time()},
                                     indent=2) + "\n")
        note(f"no calibration for {cfg.get('model', 'base')}: {e}")
        return None
    path = calibration_file(cfg)
    if path.is_file():   # the one made for another build or other files: kept, out of the way
        old = path.parent / "old"
        old.mkdir(exist_ok=True)
        path.rename(old / f"{setup_name(cfg)}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    unmeasurable_file(cfg).unlink(missing_ok=True)
    note(f"calibration: {len(artifact['pairs'])} expert type pairs measured -> {path}")
    return path


def quant_label(prefix):
    """A shard set's name without the checkpoint's: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M" -> "UD-IQ1_M"."""
    if prefix == mantic_config.PREFIX_1214:
        return "1214-IQ2_XXS"
    if prefix.startswith(flash1214.BASE):
        return "1214-" + prefix[len(flash1214.BASE):]
    return prefix[len(CHECKPOINT):] if prefix.startswith(CHECKPOINT) and len(prefix) > len(CHECKPOINT) else prefix


def suggested_name(label, taken=()):
    """A `models:` name for a quant label: "UD-IQ1_M" -> "ud-iq1_m" (then -2, -3 ... while it is taken)."""
    name = re.sub(r"[^a-z0-9._-]+", "-", label.lower()).strip("-._")[:36] or "model"
    candidate, n = name, 1
    while candidate in taken or candidate in MODELS or candidate in mantic_config.RESERVED_MODELS:
        n += 1
        candidate = f"{name}-{n}"
    return candidate


def inspect_folder(folder, base_dir):
    """What adding this folder as a model would serve - its shards, where its Engram table comes from, its size and
    quant label - or a ValueError saying why it cannot be one."""
    from tools.gguf_reader import GGUFFile
    folder = Path(folder).expanduser().resolve()
    nemo = mantic_config.nemochonk
    if (folder / nemo.GGUF).is_file() or nemo.is_derisked(folder):
        shards = nemo.targets(folder)
        raw = nemo.is_derisked(folder)
        needed = [*shards, folder / nemo.INDEX, folder / "params.json", folder / "tekken.json"] if raw else shards
        missing = [p.name for p in needed if not p.is_file()]
        if missing:
            raise ValueError(f"Missing NemoChonk files in {folder}: {', '.join(missing)}")
        return dict(folder=folder, shards=shards, engrams=[], bytes=sum(p.stat().st_size for p in shards),
                    quant=nemo.DERISKED_LABEL if raw else nemo.PREVIEW_LABEL)
    if folder.is_dir() and not any(folder.glob("*-00001-of-*.gguf")):
        choices = sorted({p.parent for p in folder.glob("*/*-00001-of-*.gguf") if SHARD.fullmatch(p.name)})
        if len(choices) > 1:
            raise ValueError("Choose a quantization folder from " + ", ".join(p.name for p in choices))
        if choices:
            folder = choices[0].resolve()
    shards, tables = added_files(folder)
    missing = [p.name for p in shards if not p.is_file()]
    if missing:
        raise ValueError(f"{folder}: shards are missing (still downloading?): {', '.join(missing)}")
    linked = [p.name for p in shards if p.is_symlink() or p.stat().st_nlink != 1]
    if linked:
        raise ValueError(f"{folder}: Mantic reads independent regular files, and these are links (a Hugging Face "
                         f"cache folder? download with --local-dir): {', '.join(linked)}")
    try:
        metadata = GGUFFile(shards[0]).metadata
    except Exception as e:   # noqa: BLE001 - whatever the reader says of a file that is not a GGUF
        raise ValueError(f"{shards[0].name} is not a readable GGUF file ({e})") from None
    differs = [f"{key.split('.', 1)[1]} {metadata.get(key)!r} (needs {value!r})"
               for key, value in GEOMETRY.items() if metadata.get(key) != value]
    if differs:
        raise ValueError(f"{shards[0].name} is not a supported DeepSeek-V4.1 Flash checkpoint with its 384 experts: "
                         + ", ".join(differs))
    source = tables[0] if tables else Path(base_dir) / ENGRAM
    if not source.is_file():
        raise ValueError(f"no Engram table: {folder} has neither its last shard nor {ENGRAM}, and neither has "
                         f"model_dir ({base_dir})")
    table = [t for t in GGUFFile(source).tensors if t.name.endswith(ENGRAM_TENSORS)]
    if not table:
        raise ValueError(f"{source.name} does not hold the Engram table")
    if table[0].type_name not in ENGRAM_ROWS:   # (its own last shard in another format: without it model_dir's is used)
        raise ValueError(f"{source.name} holds the Engram table as {table[0].type_name} rows: the engine reads "
                         f"{', '.join(ENGRAM_ROWS[:-1])} and {ENGRAM_ROWS[-1]} tables" + (" (without that shard in the folder the installed "
                                                                   "table is used)" if tables else ""))
    prefix = SHARD.fullmatch(shards[0].name)["prefix"]
    return {"folder": folder, "shards": shards, "engram": source, "engrams": tables or [source], "own_engram": bool(tables),
            "bytes": sum(p.stat().st_size for p in shards), "quant": quant_label(prefix)}


def engram_label(files):
    """Read the actual row format from an Engram GGUF header."""
    from tools.gguf_reader import GGUFFile
    for path in files:
        try:
            for tensor in GGUFFile(path).tensors:
                if tensor.name.endswith(ENGRAM_TENSORS):
                    return tensor.type_name
        except Exception:   # noqa: BLE001 - not a GGUF, or not there: no label
            continue
    return ""


def inspect_engram(path):
    """What adding this folder (or file) as Engram tables would serve - its files, their size, how the rows are
    quantized - or a ValueError saying why it cannot be: the two tables as GGUF, both of them, in one row format."""
    from tools.gguf_reader import GGUFFile
    path = Path(path).expanduser().resolve()
    files = engram_sources(path)
    if not files:
        raise ValueError(f"{path} holds no GGUF file" if path.is_dir() else f"{path} is not a folder or a GGUF file")
    linked = [p.name for p in files if p.is_symlink() or p.stat().st_nlink != 1]
    if linked:
        raise ValueError(f"{path}: Mantic reads independent regular files, and these are links (a Hugging Face "
                         f"cache folder? download with --local-dir): {', '.join(linked)}")
    tables, other = {}, []
    for file in files:
        try:
            tensors = GGUFFile(file).tensors
        except Exception as e:   # noqa: BLE001 - whatever the reader says of a file that is not a GGUF
            raise ValueError(f"{file.name} is not a readable GGUF file ({e})") from None
        mine = [t for t in tensors if t.name.endswith(ENGRAM_TENSORS)]
        if len(mine) != len(tensors) or not mine:
            other.append(file.name)
        for tensor in mine:
            if tensor.name in tables:
                raise ValueError(f"{tensor.name} is in two files: {tables[tensor.name][0].name} and {file.name}")
            tables[tensor.name] = (file, tensor)
    if other:
        raise ValueError(f"{path} holds files that are not Engram tables only ({', '.join(other)}): name a folder "
                         "with nothing but the tables, or the one file")
    whole = "per_layer_token_embd.weight"
    layered = [f"blk.{layer}.engram_embd.weight" for layer in ENGRAM_LAYERS]
    if set(tables) not in ({whole}, set(layered)):
        raise ValueError(f"{path} does not hold the two Engram tables (one {whole}, or {' and '.join(layered)}): "
                         f"found {', '.join(sorted(tables)) or 'none'}")
    kinds = {t.type_name for _, t in tables.values()}
    if len(kinds) != 1 or any(int(t.shape[0]) != ENGRAM_WIDTH for _, t in tables.values()):
        raise ValueError(f"{path}: the Engram tables must be rows of {ENGRAM_WIDTH} values in one format (found "
                         + ", ".join(f"{t.type_name} {list(t.shape)}" for _, t in tables.values()) + ")")
    if not kinds <= set(ENGRAM_ROWS):
        raise ValueError(f"{path} holds the Engram tables as {kinds.pop()} rows: the engine reads "
                         f"{', '.join(ENGRAM_ROWS[:-1])} and {ENGRAM_ROWS[-1]} tables")
    return {"path": path, "files": files, "bytes": sum(p.stat().st_size for p in files), "quant": kinds.pop()}


def write_key(config, key, value, by_hand):
    """Set one top-level key of a mantic.yaml: a mapping (written as a block) or a plain value (a line). Only that
    key's lines are rewritten: every other line of the file, comments included, stays as it is (a file that is one
    JSON object is written again as one). by_hand: what to do instead, said when the file cannot be edited so."""
    config = Path(config)
    text = config.read_text()
    before = yaml.safe_load(text)
    if not isinstance(before, dict):
        raise ValueError("configuration must be a YAML mapping")
    wanted = dict(before, **{key: value})
    if text.lstrip().startswith("{"):
        new = json.dumps(wanted, indent=2) + "\n"
    else:
        lines = text.splitlines()
        block = yaml.safe_dump({key: value}, default_flow_style=False, sort_keys=False).splitlines()
        start = next((i for i, line in enumerate(lines) if re.match(re.escape(key) + r"\s*:", line)), None)
        if start is None:
            lines += ([""] if lines and lines[-1].strip() else []) + block
        else:
            end = start + 1   # the key's block: the lines that follow until the next key at the left margin
            while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t"):
                end += 1
            while end > start + 1 and not lines[end - 1].strip():
                end -= 1          # (blank lines before the next key stay where they are)
            lines[start:end] = block
        new = "\n".join(lines) + "\n"
    if yaml.safe_load(new) != wanted:
        raise ValueError(f"could not write {key} into {config.name} without changing the rest of it: {by_hand}")
    replace_config(config, text, new)


def replace_config(config, before, after):
    config = config.resolve()
    stream = tempfile.NamedTemporaryFile(mode="w", dir=config.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(after)
        shutil.copymode(config, temporary)
        if config.read_text() != before:
            raise ValueError(f"{config.name} changed while editing it. Reload the picker.")
        os.replace(temporary, config)
    finally:
        temporary.unlink(missing_ok=True)


def prune_missing_models(config, *, keep=()):
    """Forget deleted additions, except configured download destinations that may not exist yet."""
    config = Path(config).resolve()
    text = config.read_text()
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    models = mantic_config.added_models(raw, lambda path: path)
    missing = []
    for name, folder in models.items():
        if not isinstance(folder, str) or not folder:
            raise ValueError(f"Invalid folder for {name}")
        try:
            (config.parent / Path(folder).expanduser()).lstat()
        except FileNotFoundError:
            if name not in keep:
                missing.append(name)
        except OSError:
            continue
    if not missing:
        return []
    kept = {k: v for k, v in raw["models"].items() if k not in missing}
    wanted = dict(raw, models=kept)
    if raw.get("default_model") in missing:
        wanted["default_model"] = "base"
    if text.lstrip().startswith("{"):
        new = json.dumps(wanted, indent=2) + "\n"
    else:
        edits = []
        for key, value in yaml.compose(text).value:
            if key.value == "models":
                if value.flow_style:
                    replacement = yaml.safe_dump(kept, default_flow_style=True, sort_keys=False).strip()
                    edits.append((value.start_mark.index, value.end_mark.index, replacement))
                else:
                    for entry, path in value.value:
                        if entry.value in missing:
                            edits.append((entry.start_mark.index, path.end_mark.index, ""))
                    if not kept:
                        colon = text.index(":", key.end_mark.index) + 1
                        edits.append((colon, colon, " {}"))
            if key.value == "default_model" and raw.get("default_model") in missing:
                edits.append((value.start_mark.index, value.end_mark.index, "base"))
        new = text
        for start, end, replacement in sorted(edits, reverse=True):
            new = new[:start] + replacement + new[end:]
    if yaml.safe_load(new) != wanted:
        raise ValueError(f"Cannot safely remove missing models from {config.name}")
    replace_config(config, text, new)
    return missing


def configured(config):
    before = yaml.safe_load(Path(config).read_text())
    if not isinstance(before, dict):
        raise ValueError("configuration must be a YAML mapping")
    return before


def register_model(config, name, folder):
    """Add `name: folder` to the `models:` block of a mantic.yaml (write_key: nothing else of the file changes)."""
    models = dict(mantic_config.added_models(configured(config)))
    if not MODEL_NAME.fullmatch(name) or name in MODELS or name in mantic_config.RESERVED_MODELS:
        raise ValueError(f"{name!r} is not a usable name (lowercase letters, digits, '.', '_' and '-')")
    if name in models:
        raise ValueError(f"{name} is already a model of {Path(config).name}")
    models[name] = str(folder)
    write_key(config, "models", models, f"add `{name}: {folder}` under `models:` by hand")
    return models


def register_engram(config, name, path):
    """Add `name: path` to the `engrams:` block of a mantic.yaml (write_key: nothing else of the file changes)."""
    engrams = dict(mantic_config.added_engrams(configured(config)))
    if not MODEL_NAME.fullmatch(name) or name == OWN_ENGRAM:
        raise ValueError(f"{name!r} is not a usable name (lowercase letters, digits, '.', '_' and '-', and not "
                         f"{OWN_ENGRAM})")
    if name in engrams:
        raise ValueError(f"{name} is already an Engram of {Path(config).name}")
    engrams[name] = str(path)
    write_key(config, "engrams", engrams, f"add `{name}: {path}` under `engrams:` by hand")
    return engrams


def set_default_engram(config, name):
    """`engram: name` in a mantic.yaml: the tables a start reads unless --engram says another."""
    if name != OWN_ENGRAM and name not in mantic_config.added_engrams(configured(config)):
        raise ValueError(f"{name} is not an Engram of {Path(config).name}")
    write_key(config, "engram", name, f"write `engram: {name}` by hand")
