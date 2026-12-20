"""Load Maya's 1214 binary tensor directories and cache equivalent DFlash and mtmd GGUFs."""
import fcntl
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from tools._paths import add_gguf_py
from tools.flash1214 import MAYA_CACHE, MAYA_DRAFT, MAYA_VISION
from tools.gguf_reader import BLOCK_GEOMETRY, GGUFFile
from tools.source_integrity import file_hash, stamped_hash

add_gguf_py()
from gguf import GGMLQuantizationType as Q, GGUFWriter  # noqa: E402

CACHE_VERSION = 1
VISION_CONFIG = {
    "vision.num_hidden_layers": 32, "vision.hidden_size": 1024, "vision.num_attention_heads": 16,
    "vision.intermediate_size": 2816, "vision.patch_size": 14, "vision.rope_theta": 10000,
    "vision.downsample_ratio": 3, "vision.max_image_tokens": 1024, "vision.min_pixels": 295936,
    "image_token_id": 129264,
}
DSPARK = {"block_size": 5, "noise_token_id": 128799, "markov_rank": 256, "expert_count": 128,
          "expert_used_count": 3, "target_layers": [37, 38, 39]}


class Directory:
    """Check all spans before mapping the blob. Each named tensor must be consumed exactly once."""

    def __init__(self, header, binary):
        self.info = json.loads(header.read_text())
        if not isinstance(self.info, dict) or not isinstance(self.info.get("tensors"), list):
            raise ValueError(f"{header}: missing tensor directory")
        size = binary.stat().st_size
        self.entries = {}
        spans = []
        for entry in self.info["tensors"]:
            if not isinstance(entry, list) or len(entry) != 5:
                raise ValueError(f"{header}: invalid tensor entry")
            name, kind, offset, length, shape = entry
            if (not isinstance(name, str) or not name or name in self.entries or
                    kind not in ("BF16", "F32", "Q8_0", "IQ2_XXS") or
                    not isinstance(shape, list) or not shape or any(type(n) != int or n <= 0 for n in shape) or
                    type(offset) != int or type(length) != int or offset < 0 or offset + length > size):
                raise ValueError(f"{header}: invalid or duplicate tensor {name}")
            block, width = BLOCK_GEOMETRY[kind]
            if shape[-1] % block or math.prod(shape) // block * width != length:
                raise ValueError(f"{name}: inconsistent tensor size")
            spans.append((offset, offset + length))
            self.entries[name] = kind, offset, length, tuple(shape)
        spans.sort()
        if not spans or spans[0][0] or spans[-1][1] != size or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"{binary}: overlapping tensors or incorrect file bounds")
        self.data = np.memmap(binary, mode="r", dtype=np.uint8)

    def take(self, name, kind, *shape, count=1):
        # Maya groups routed experts contiguously by stage and role. Check the ID order too.
        for i in range(count):
            key = name.format(i)
            entry = self.entries.pop(key, None)
            if not entry or entry[0] != kind or entry[3] != shape:
                raise ValueError(f"{key}: expected {kind} {shape}, got {entry}")
            _, offset, length, _ = entry
            if i == 0:
                start = offset
            if offset != start + i * length:
                raise ValueError(f"{key}: noncontiguous expert group")
        block, width = BLOCK_GEOMETRY[kind]
        raw = self.data[start:start + count * length]
        dims = ((count,) if count > 1 else ()) + shape
        if kind == "F32":
            return raw.view("<f4").reshape(dims)
        if kind == "BF16":
            return raw.view("<u2").reshape(dims)
        return raw.reshape(*dims[:-1], dims[-1] // block * width)

    def check_complete(self):
        if self.entries:
            raise ValueError(f"Unexpected companion tensor {next(iter(self.entries))}")


def widen(bf16):
    """Preserve every BF16 bit when the destination projection or norm requires F32."""
    return (bf16.astype("<u4") << 16).view("<f4")


def draft_tensors(w, src):
    if src.info.get("experts") != "IQ2_XXS" or src.info.get("dense") != "Q8_0":
        raise ValueError("Expected the Maya XS2 drafter")
    for stage in range(3):
        prefix, dest = f"mtp.{stage}.", f"blk.{stage}."
        for source, target, dims in (
            ("wkv", "kv", (512, 5120)), ("wo_a", "output_a", (8192, 4096)),
            ("wo_b", "output_b", (5120, 8192)), ("wq_a", "q_a", (1280, 5120)), ("wq_b", "q_b", (32768, 1280)),
        ):
            data = src.take(prefix + f"attn.{source}.weight", "Q8_0", *dims)
            w.add_tensor(dest + f"attn_{target}.weight", data, raw_dtype=Q.Q8_0)
        for source, target, dims in (
            ("attn.kv_norm", "attn_kv_a_norm", (512,)), ("attn.q_norm", "attn_q_a_norm", (1280,)),
            ("attn_norm", "attn_norm", (5120,)), ("ffn_norm", "ffn_norm", (5120,)),
            ("ffn.gate", "ffn_gate_inp", (128, 5120)),
        ):
            w.add_tensor(dest + target + ".weight", widen(src.take(prefix + source + ".weight", "BF16", *dims)))
        w.add_tensor(dest + "attn_sinks.weight", src.take(prefix + "attn.attn_sink", "F32", 64))
        w.add_tensor(dest + "exp_probs_b.bias", src.take(prefix + "ffn.gate.bias", "F32", 128))
        # Image prompts are processed by the trunk. Draft positions only use the text routing bias.
        src.take(prefix + "ffn.gate.bias_vl", "F32", 128)
        for side in ("attn", "ffn"):
            for key, dims in (("base", (24,)), ("fn", (24, 20480)), ("scale", (3,))):
                name = f"hc_{side}_{key}"
                w.add_tensor(dest + name + ".weight", src.take(prefix + name, "F32", *dims))
        for role, target in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            dims = (5120, 2304) if role == "w2" else (2304, 5120)
            shared = src.take(prefix + f"ffn.shared_experts.{role}.weight", "Q8_0", *dims)
            experts = src.take(prefix + f"ffn.experts.{{}}.{role}.weight", "IQ2_XXS", *dims, count=128)
            w.add_tensor(dest + f"ffn_{target}_shexp.weight", shared, raw_dtype=Q.Q8_0)
            w.add_tensor(dest + f"ffn_{target}_exps.weight", experts, raw_dtype=Q.IQ2_XXS)
    w.add_tensor("fc.weight", src.take("mtp.0.main_proj.weight", "Q8_0", 5120, 15360), raw_dtype=Q.Q8_0)
    w.add_tensor("enc.output_norm.weight", widen(src.take("mtp.0.main_norm.weight", "BF16", 5120)))
    w.add_tensor("output_norm.weight", widen(src.take("mtp.2.norm.weight", "BF16", 5120)))
    w.add_tensor("conf_proj.weight", widen(src.take("mtp.2.confidence_head.proj.weight", "BF16", 1, 5376)))
    for i, key in enumerate(("embed", "head"), 1):
        data = src.take(f"mtp.2.markov_head.{key}.weight", "BF16", 129280, 256)
        w.add_tensor(f"markov_w{i}.weight", data, raw_dtype=Q.BF16)
    src.check_complete()


def vision_tensors(w, src):
    if src.info.get("config") != VISION_CONFIG:
        raise ValueError("Incompatible Maya vision configuration")
    for i, width in ((1, 9216), (2, 5120)):
        w.add_tensor(f"mm.{i}.bias", widen(src.take(f"aligner.w{i}.bias", "BF16", 5120)))
        w.add_tensor(f"mm.{i}.weight", src.take(f"aligner.w{i}.weight", "BF16", 5120, width), raw_dtype=Q.BF16)
    for i in range(32):
        prefix, dest = f"vision.blocks.{i}.", f"v.blk.{i}."
        for name, target, width in (("wo", "attn_out", 1024), ("wqkv", "attn_qkv", 3072)):
            w.add_tensor(dest + target + ".bias", widen(src.take(prefix + f"attn.{name}.bias", "BF16", width)))
            data = src.take(prefix + f"attn.{name}.weight", "BF16", width, 1024)
            w.add_tensor(dest + target + ".weight", data, raw_dtype=Q.BF16)
        gate, up = np.split(src.take(prefix + "mlp.w1.weight", "BF16", 5632, 1024), 2)
        w.add_tensor(dest + "ffn_gate.weight", gate, raw_dtype=Q.BF16)
        w.add_tensor(dest + "ffn_up.weight", up, raw_dtype=Q.BF16)
        w.add_tensor(dest + "ffn_down.weight", src.take(prefix + "mlp.w2.weight", "BF16", 1024, 2816), raw_dtype=Q.BF16)
        for n in (1, 2):
            w.add_tensor(dest + f"ln{n}.weight", widen(src.take(prefix + f"norm{n}.weight", "BF16", 1024)))
    w.add_tensor("v.post_ln.weight", widen(src.take("vision.norm.weight", "BF16", 1024)))
    w.add_tensor("v.patch_embd.bias", widen(src.take("vision.patch_embed.proj.bias", "BF16", 1024)))
    patches = src.take("vision.patch_embed.proj.weight", "BF16", 1024, 588)
    w.add_tensor("v.patch_embd.weight", widen(patches.reshape(1024, 3, 14, 14)))
    for key, dest in (("image_start", "v.token_embd.img_start"), ("image_end", "v.token_embd.img_end"),
                      ("image_newline", "v.image_newline")):
        w.add_tensor(dest, widen(src.take(key, "BF16", 5120)))
    src.check_complete()


def draft_metadata(meta):
    if any(meta.get("deepseek41.dspark." + k) != v for k, v in DSPARK.items()):
        raise ValueError("Incompatible Maya DSpark geometry")
    # The binary directory carries tensor spans only. Fill in the 1214 DFlash contract.
    keys = {
        "block_count": 3, "context_length": 1048576, "embedding_length": 5120, "feed_forward_length": 2304,
        "attention.head_count": 64, "attention.head_count_kv": 1, "attention.key_length": 512,
        "attention.value_length": 512, "rope.dimension_count": 64, "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1e-20, "attention.q_lora_rank": 1280, "attention.sliding_window": 128,
        "expert_count": 128, "expert_used_count": 3, "expert_feed_forward_length": 2304, "expert_shared_count": 1,
        "expert_weights_scale": 1.5, "expert_weights_norm": True, "expert_gating_func": 4,
        "swiglu_clamp_exp": [10.0] * 3, "swiglu_clamp_shexp": [10.0] * 3,
        "attention.output_group_count": 8, "attention.output_lora_rank": 1024, "attention.compress_ratios": [0] * 3,
        "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 20, "hyper_connection.epsilon": 1e-6,
        "hyper_connection.single_pass": True, "block_size": DSPARK["block_size"], "target_layers": DSPARK["target_layers"],
        "sample_from_anchor": True, "has_confidence_head": True,
    }
    return {"dflash." + k: v for k, v in keys.items()} | {"tokenizer.ggml.mask_token_id": DSPARK["noise_token_id"]}


CLIP = {
    "clip.has_vision_encoder": True, "clip.vision.projection_dim": 5120, "clip.vision.image_size": 672,
    "clip.vision.patch_size": 14, "clip.vision.embedding_length": 1024, "clip.vision.feed_forward_length": 2816,
    "clip.vision.block_count": 32, "clip.vision.attention.head_count": 16, "clip.vision.image_mean": [0.5] * 3,
    "clip.vision.image_std": [0.5] * 3, "clip.projector_type": "deepseek41v", "clip.use_silu": True,
    "clip.vision.attention.layer_norm_epsilon": 1e-6, "clip.vision.projector.scale_factor": 3,
    "clip.vision.image_min_pixels": 295936,
}


def write_gguf(path, arch, metadata, tensors=None, source=None):
    writer = GGUFWriter(path, arch)
    try:
        writer.add_name("DeepSeek V4.1 Flash 1214 Maya")
        add = {bool: writer.add_bool, int: writer.add_uint32, float: writer.add_float32,
               str: writer.add_string, list: writer.add_array}
        for key, value in metadata.items():
            add[type(value)](key, value)
        if tensors:
            tensors(writer, source)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


# Both pinned Maya quants carry identical vocabulary and DSpark metadata.
# Keep the optional vision cache independent so enabling pictures leaves the drafter intact.
DRAFT_OUTPUTS = ("dspark.gguf",)
VISION_OUTPUTS = ("mmproj.gguf", "vocab.gguf")


def current(root, sources, outputs):
    cache = root / MAYA_CACHE
    try:
        record = json.loads((cache / (outputs[0] + ".json")).read_text())
        paths = [root / name for name in sources] + [cache / name for name in outputs]
        hashes = [stamped_hash(p) for p in paths]
        return (all(hashes) and all(not p.is_symlink() and p.stat().st_nlink == 1 for p in paths)
                and record == {"version": CACHE_VERSION, "hashes": hashes})
    except (OSError, ValueError):
        return False


def cache_current(root, vision):
    return current(root, MAYA_DRAFT, DRAFT_OUTPUTS) and (not vision or current(root, MAYA_VISION, VISION_OUTPUTS))


def cache_bytes(root, vision):
    # Includes the GGUF metadata, vocabulary and widened F32 parameters.
    needed = 0 if current(root, MAYA_DRAFT, DRAFT_OUTPUTS) else 4_270_000_000
    if vision and not current(root, MAYA_VISION, VISION_OUTPUTS):
        needed += 990_000_000
    return needed


def prepare_cache(root, first, vision):
    """Call after verifying the model and both files of each selected companion against the catalog."""
    cache = root / MAYA_CACHE
    cache.mkdir(exist_ok=True)
    metadata = GGUFFile(first).metadata
    vocab = {key: value for key, value in metadata.items() if key.startswith("tokenizer.ggml.")}
    if len(vocab.get("tokenizer.ggml.tokens", [])) != 129280 or vocab.get("tokenizer.ggml.pre") != "deepseek3":
        raise ValueError("Expected the Maya 1214 vocabulary")
    vocab["tokenizer.ggml.pre"] = "joyai-llm"
    groups = [(MAYA_DRAFT, DRAFT_OUTPUTS)]
    if vision:
        groups.append((MAYA_VISION, VISION_OUTPUTS))
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for sources, outputs in groups:
            if current(root, sources, outputs):
                continue
            paths = [root / name for name in sources]
            hashes = [stamped_hash(p) for p in paths]
            if not all(hashes):
                raise ValueError(f"{paths[0]} needs verification before conversion")
            print(f"Preparing Maya {outputs[0]} from {paths[1]}", flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp)
                src = Directory(*paths)
                if sources == MAYA_DRAFT:
                    write_gguf(stage / outputs[0], "dflash", vocab | draft_metadata(metadata), draft_tensors, src)
                else:
                    write_gguf(stage / outputs[0], "clip", CLIP, vision_tensors, src)
                    write_gguf(stage / outputs[1], "deepseek41", vocab)
                if hashes != [stamped_hash(p) for p in paths]:
                    raise ValueError("Maya sources changed during conversion")
                for name in outputs:
                    (stage / name).replace(cache / name)
                    hashes.append(file_hash(cache / name))
                record = outputs[0] + ".json"
                (stage / record).write_text(json.dumps({"version": CACHE_VERSION, "hashes": hashes}))
                (stage / record).replace(cache / record)
