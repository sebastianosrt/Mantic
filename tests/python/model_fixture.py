"""A synthetic checkout with an added model, for the tests: tiny GGUF shards with the checkpoint's geometry, the pack
tools/prepare_assets.py would leave beside them, a base folder with the Engram file, the drafter, and a mantic.yaml
that names the model. Nothing here is read by an engine."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from mantic_config import DRAFT, ENGRAM
from tools.download_catalog import read_catalog
from tools.shard_manifest import write_manifest, write_source_hashes
from tools.synth_gguf import ALIGN, _s, kv_str, kv_u32, write_gguf

PREFIX = "DeepSeek-V4.1-Flash-1017-UD-IQ1_M"
# the row formats a table comes in: its ggml type and the bytes of one row of 256 values
ROWS = {"IQ4_NL": (20, 144), "Q5_K": (13, 176), "Q6_K": (14, 210), "Q8_0": (8, 272), "F32": (0, 1024)}


def write_table(path, name, kind="Q6_K", rows=2, width=256, metadata=()):
    """A GGUF with one Engram table tensor [width, rows] of `kind`, as a release stores one (its bytes are zeros)."""
    type_id, row_bytes = ROWS[kind]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(metadata)) + b"".join(_s(k) + v for k, v in metadata)
    info = _s(name) + struct.pack("<I", 2) + struct.pack("<QQ", width, rows) + struct.pack("<I", type_id) + \
        struct.pack("<Q", 0)
    pad = b"\0" * (-(len(head) + len(info)) % ALIGN)
    Path(path).write_bytes(head + info + pad + bytes(rows * row_bytes * width // 256))


def header(experts=384, architecture="deepseek41"):
    return [("general.architecture", kv_str(architecture)), ("deepseek41.block_count", kv_u32(40)),
            ("deepseek41.embedding_length", kv_u32(5120)), ("deepseek41.expert_count", kv_u32(experts)),
            ("deepseek41.expert_used_count", kv_u32(6))]


def shards(folder, total=5, present=None, experts=384, prefix=PREFIX, architecture="deepseek41"):
    """Shards 1..total-1 of a set (the last one is the Engram table's and stays away unless `present` names it)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in present or range(1, total):
        path = folder / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if i == total:   # the set's last shard: the Engram table alone
            write_table(path, "per_layer_token_embd.weight", "IQ4_NL")
        else:
            write_gguf(path, header(experts, architecture) if i == 1 else [], [(f"blk.{i}.weight", np.zeros(4, np.float32))])
        paths.append(path)
    return paths


def engram(folder, layout="split", prefix="Tables-Q6_K", kind="Q6_K"):
    """Engram tables as another release ships them: a file a table (`split`: blk.1 / blk.14 engram_embd, as Project
    Maya's Q6_K ones) or one file with both (`whole`: per_layer_token_embd). Rows of 256 values. -> the files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = {"split": ["blk.1.engram_embd.weight", "blk.14.engram_embd.weight"], "whole": ["per_layer_token_embd.weight"]}
    files = []
    for i, name in enumerate(names[layout], 1):
        path = folder / f"{prefix}-{i:05d}-of-{len(names[layout]):05d}.gguf"
        write_table(path, name, kind)
        files.append(path)
    return files


def pack(folder, sources, name="pack"):
    """The files a start requires of a pack, with the manifest and the source record of `sources`."""
    out = Path(folder) / name
    (out / "tokenizer").mkdir(parents=True)
    for name in ("index.txt", "native_experts.txt", "engram.txt", "dense.bin", "tokenizer/vocab.json",
                 "tokenizer/chat_template.jinja"):
        (out / name).write_text("")
    write_manifest(out, [(p.name, p) for p in sources])
    write_source_hashes(out)
    return out


def checkout(root, name="ud", total=5, with_pack=True, **kwargs):
    """-> (the mantic.yaml, the model's folder). The root doubles as mantic_config.ROOT for a test that patches it."""
    root = Path(root)
    base, draft, folder = root / "models/base", root / "models/draft", root / "models" / name
    for d in (base, draft, root / "config", root / "runtime/calibration", root / "build"):
        d.mkdir(parents=True, exist_ok=True)
    write_table(base / ENGRAM, "per_layer_token_embd.weight", "IQ4_NL")
    (draft / DRAFT).write_bytes(b"draft")
    catalog = read_catalog(Path(__file__).resolve().parents[2])
    for key, path in [('engram', base / ENGRAM), ('draft', draft / DRAFT)]:
        catalog['shared_1017'][key].update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root / "config/downloads.yaml").write_text(json.dumps(catalog))
    files = {}
    for binary in ("mantic-engine", "libmantic_igpu.so"):   # an installed build, as build/BUILD.json records one
        (root / "build" / binary).write_bytes(binary.encode())
        files[binary] = hashlib.sha256(binary.encode()).hexdigest()
    (root / "build/BUILD.json").write_text(json.dumps({"files": files}))
    paths = shards(folder, total, **kwargs)
    if with_pack:
        pack(folder, [*paths, base / ENGRAM])
    config = root / "mantic.yaml"
    config.write_text(json.dumps({"model_dir": "models/base", "draft_dir": "models/draft",
                                  "models": {name: f"models/{name}"}}))
    return config, folder
