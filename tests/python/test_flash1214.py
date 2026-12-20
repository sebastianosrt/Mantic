"""Offline checks for the pinned 1214 publisher layouts, downloads and binary companions."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import model_fixture as fixture
import mantic_config as config
from cli import tui
from test_tui import ScriptedUI
from tools import flash1214, maya_companions as maya, prepare_assets, restore_assets, setup_model
from tools.gguf_reader import GGUFFile
from tools.mantic_tokenizer import Tokenizer
from tools.source_integrity import file_hash
from tools.synth_gguf import arr_i32, arr_str, kv_str, kv_u32, write_gguf


def split_set(root, layout):
    folder = root / layout.folder
    folder.mkdir(parents=True)
    names = (["blk.1.engram_embd.weight", "blk.14.engram_embd.weight"] if layout.maya
             else ["per_layer_token_embd.weight"])
    tables = []
    for i in range(layout.count):
        path = folder / layout.shard(i + 1)
        meta = [("split.no", kv_u32(i)), ("split.count", kv_u32(layout.count)),
                ("split.tensors.count", kv_u32(layout.count))]
        if not i:
            key = "deepseek41.engram." if layout.maya else "deepseek41.ple."
            meta += fixture.header() + [(key + "layers", arr_i32([1, 14])),
                                        (key + ("primes" if layout.maya else "head_vocab_sizes"), arr_i32([1] * 48))]
        if i < layout.count - len(names):
            write_gguf(path, meta, [(f"blk.{i}.weight", np.zeros(4, np.float32))])
        else:
            name = names[len(tables)]
            fixture.write_table(path, name, layout.rows, rows=48 // len(names), metadata=meta)
            tables.append(path)
    return folder, tables


class Flash1214(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config, _ = fixture.checkout(self.root)
        for module in (config, prepare_assets, restore_assets):
            self.enterContext(patch.object(module, "ROOT", self.root))

    def test_inventory(self):
        sizes = {"1214-unsloth-iq1_m": 258910637373, "1214-unsloth-iq2_xxs": 308981757661,
                 "1214-maya-s": 314851992270, "1214-maya-xs": 282375321934}
        for images in (False, True):
            if images:
                self.config.write_text(json.dumps({"mmproj_file": "1017.gguf"}))
            for key, size in sizes.items():
                with self.subTest(key=key, images=images):
                    plan = restore_assets.inventory(self.config, key)
                    layout = flash1214.LAYOUTS[key]
                    self.assertEqual(plan.folder.name, layout.folder)
                    self.assertEqual({a.filename for a in plan.files},
                                     layout.files() - (set() if images else set(layout.vision)))
                    self.assertEqual(sum(a.size for a in plan.files if a.filename not in layout.vision), size)
                    self.assertTrue(all(a.path == plan.folder.parent / a.filename for a in plan.files))
                    self.assertFalse(plan.folder.exists())

    def test_maya_space_includes_shared_cache(self):
        ui = ScriptedUI(["Flash 1214 Maya-XS", "Back"])
        with patch("tools.hub_download.shutil.disk_usage") as usage:
            usage.return_value.free = 284_000_000_000
            self.assertIsNone(tui.download_model(ui, self.config))
        prompt = ui.did("ask")[0][0]
        self.assertIn("Insufficient disk space", prompt)
        self.assertIn("4.27 GB", prompt)
        self.assertIn("286.65 GB", prompt)

    def test_detect_unsloth_projector_and_verify_local_copy(self):
        key = "1214-unsloth-iq2_xxs"
        layout = flash1214.LAYOUTS[key]
        folder, _ = split_set(self.root / "manual", layout)
        settings = {"models": {"local": str(folder)}}
        self.config.write_text(json.dumps(settings))
        self.assertNotIn("mmproj_file", config.load(self.config, model="local"))
        local = folder / flash1214.UNSLOTH_VISION
        local.write_bytes(b"projector")
        cfg = config.load(self.config, model="local")
        self.assertEqual(cfg["mmproj_file"], str(local))
        self.assertIn(local, flash1214.companions(cfg))
        self.assertIn(local, [a.path for a in restore_assets.inventory(self.config, key).files])
        catalog = restore_assets.catalog()
        pin = catalog["models"][key]["files"][local.name]
        pin.update(bytes=local.stat().st_size, sha256=hashlib.sha256(local.read_bytes()).hexdigest())
        (self.root / "config/downloads.yaml").write_text(json.dumps(catalog))
        config.verify_1214(cfg, [local], prepare=True)
        config.verify_1214(cfg, [local])
        shared = folder.parent / local.name
        shared.touch()
        self.assertEqual(config.load(self.config, model="local")["mmproj_file"], str(shared))
        self.config.write_text(json.dumps(dict(settings, mmproj_file=None)))
        self.assertNotIn("vision_exe", config.load(self.config, model="local"))
        self.assertFalse(any(a.filename == local.name for a in restore_assets.inventory(self.config, key).files))

    def test_maya_vision_requires_both_sources(self):
        layout = flash1214.LAYOUTS["1214-maya-s"]
        folder, _ = split_set(self.root / "manual", layout)
        self.config.write_text(json.dumps({"models": {"local": str(folder)}}))
        manifest, data = [folder.parent / name for name in layout.vision]
        manifest.parent.mkdir()
        manifest.touch()
        self.assertNotIn("vision_exe", config.load(self.config, model="local"))
        data.touch()
        cfg = config.load(self.config, model="local")
        self.assertEqual(Path(cfg["mmproj_file"]), folder.parent / flash1214.MAYA_CACHE / "mmproj.gguf")
        self.assertEqual(flash1214.companions(cfg)[-2:], [manifest, data])

    def test_manual_alias_and_companion_paths(self):
        for key, layout in flash1214.LAYOUTS.items():
            with self.subTest(key=key):
                folder, tables = split_set(self.root / "external", layout)
                found = setup_model.inspect_folder(folder, self.root)
                self.assertEqual(found["engrams"], tables)
                self.assertEqual(found["quant"], layout.prefix.removeprefix("DeepSeek-V4.1-Flash-"))
                settings = {"models": {"local": str(folder)}, "mmproj_file": "1017.gguf",
                            "engram": "alt", "engrams": {"alt": "alternate"}}
                self.config.write_text(json.dumps(settings))
                cfg = config.load(self.config, model="local")
                self.assertEqual(cfg["layout_1214"], key)
                self.assertEqual(cfg["engram_format"], layout.rows)
                self.assertEqual(config.model_files(cfg), (found["shards"], tables))
                self.assertEqual(restore_assets.inventory(self.config, key).model, "local")
                with self.assertRaisesRegex(ValueError, "own Engram"):
                    config.load(self.config, model="local", engram="alt")
                self.assertEqual(cfg["engram"], config.OWN_ENGRAM)
                self.assertEqual(flash1214.companions(cfg), [folder.parent / n for n in layout.draft + layout.vision])
                if layout.maya:
                    cache = folder.parent / flash1214.MAYA_CACHE
                    self.assertEqual(Path(cfg["vision_model"]), cache / "vocab.gguf")
                    self.assertEqual(config.draft_path(cfg), cache / "dspark.gguf")
                    self.assertEqual(Path(cfg["mmproj_file"]), cache / "mmproj.gguf")
                else:
                    self.assertEqual(Path(cfg["vision_model"]), found["shards"][0])
                    self.assertEqual(config.draft_path(cfg), folder.parent / flash1214.UNSLOTH_DRAFT)
                    self.assertEqual(Path(cfg["mmproj_file"]), folder.parent / flash1214.UNSLOTH_VISION)
                self.assertIn(layout.draft[0], setup_model.pending(cfg)[1])
                self.assertEqual(tui.engram_rows(self.config, "local")[0]["quant"], layout.rows)

    def test_malformed_split(self):
        layout = flash1214.LAYOUTS["1214-maya-xs"]
        folder, tables = split_set(self.root, layout)
        weight = folder / layout.shard(2)
        original = weight.read_bytes()
        weight.write_bytes(original.replace(b"blk.1.weight", b"blk.0.weight"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            config.added_files(folder)
        weight.write_bytes(original)
        path = tables[-1]
        data = path.read_bytes()
        for bad, reason in [(data[:-1], "incomplete"), (data.replace(b"blk.14.", b"blk.11."), "layer order"),
                            (data.replace(b"split.count", b"split.wrong"), "split metadata")]:
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, reason):
                config.added_files(folder)
        meta = [("split.no", kv_u32(4)), ("split.count", kv_u32(5)), ("split.tensors.count", kv_u32(5))]
        for kind, reason in [("Q5_K", "Q6_K"), ("Q6_K", "Engram rows")]:
            fixture.write_table(path, "blk.14.engram_embd.weight", kind, rows=23, metadata=meta)
            with self.assertRaisesRegex(ValueError, reason):
                config.added_files(folder)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing shard"):
            config.added_files(folder)

    def test_download_resume_registration_and_preparation(self):
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.enterContext(patch("sys.stderr", io.StringIO()))
        for key in ("1214-unsloth-iq2_xxs", "1214-maya-s"):
            with self.subTest(key=key):
                layout = flash1214.LAYOUTS[key]
                folder, _ = split_set(self.root / "source", layout)
                data = {str(p.relative_to(folder.parent)): p.read_bytes() for p in folder.glob("*.gguf")}
                data.update({n: n.encode() for n in layout.draft})
                catalog = restore_assets.catalog()
                for n, b in data.items():
                    catalog["models"][key]["files"][n] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                (self.root / "config/downloads.yaml").write_text(json.dumps(catalog))
                before = self.config.read_bytes()
                first = restore_assets.inventory(self.config, key).files[0]
                first.partial.parent.mkdir(parents=True)
                first.partial.write_bytes(data[first.filename][:3])

                def fetch(asset, stream, progress):
                    self.assertEqual(stream.tell(), 3 if asset == first else 0)
                    stream.write(data[asset.filename][stream.tell():])

                with patch("tools.hub_download.transfer", side_effect=fetch) as transfer:
                    with self.assertRaises(ValueError):
                        restore_assets.restore(self.config, key, verify_only=True)
                    self.assertEqual(self.config.read_bytes(), before)
                    rows = restore_assets.restore(self.config, key)
                    self.assertEqual(restore_assets.restore(self.config, key, verify_only=True), rows)
                    self.assertEqual(transfer.call_count, len(data))
                cfg = config.load(self.config, model=key)
                shards, tables = config.model_files(cfg)
                self.assertEqual(setup_model.pending(cfg), (["pack", "calibration"], None))

                draft = flash1214.companions(cfg)[0]
                original = draft.read_bytes()
                draft.write_bytes(b"short")
                with patch("tools.source_integrity.file_hash") as digest:
                    with self.assertRaisesRegex(ValueError, f"5 bytes, expected {len(original)} bytes") as error:
                        prepare_assets.prepare(cfg)
                    self.assertIn(layout.draft[0], str(error.exception))
                    digest.assert_not_called()
                draft.write_bytes(original)

                def pack(args, check):
                    self.assertNotIn("--engram", args)
                    out = Path(args[args.index("--out") + 1])
                    fixture.pack(out.parent, shards + tables, out.name)

                def cache(root, first, vision):
                    self.assertFalse(vision)
                    dest = config.draft_path(cfg)
                    dest.parent.mkdir()
                    dest.write_bytes(b"cache")

                with patch.object(prepare_assets.subprocess, "run", side_effect=pack), \
                     patch.object(maya, "prepare_cache", side_effect=cache) as prepare, \
                     patch.object(maya, "cache_current", return_value=True):
                    self.assertTrue(prepare_assets.prepare(cfg).is_file())
                    self.assertEqual(prepare.called, layout.maya)
                    self.assertEqual(setup_model.pending(cfg), (["calibration"], None))
                    draft = flash1214.companions(cfg)[-1]
                    draft.write_bytes(bytes(draft.stat().st_size))
                    with self.assertRaisesRegex(config.StalePack, "verification"):
                        config.validate_assets(cfg)
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        prepare_assets.prepare(cfg)


class MayaBinary(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.header, self.blob = self.root / "meta.json", self.root / "data.bin"

    def directory(self, entries):
        self.header.write_text(json.dumps({"tensors": entries}))
        return maya.Directory(self.header, self.blob)

    def test_publisher_tensor_mapping(self):
        # Broadcasted rows let the real mapping run at full geometry without allocating the weights.
        class Source:
            info = {"config": maya.VISION_CONFIG, "experts": "IQ2_XXS", "dense": "Q8_0"}

            def take(self, name, kind, *dims, count=1):
                if name.endswith("mlp.w1.weight"):
                    return np.broadcast_to(np.arange(dims[0], dtype="<u2")[:, None], dims)
                if kind in ("BF16", "F32"):
                    return np.broadcast_to(np.uint16(0x3f80) if kind == "BF16" else np.float32(1), dims)
                block, width = maya.BLOCK_GEOMETRY[kind]
                shape = ((count,) if count > 1 else ()) + (*dims[:-1], dims[-1] // block * width)
                return np.broadcast_to(np.uint8({"w1": 1, "w2": 2, "w3": 3}.get(name.split(".")[-2], 4)), shape)

            def check_complete(self):
                pass

        class Writer:
            def __init__(self):
                self.outputs = {}

            def add_tensor(self, name, data, raw_dtype=None):
                self.outputs[name] = (data.shape, data.flat[0], raw_dtype)

        w = Writer()
        maya.draft_tensors(w, Source())
        self.assertEqual(len(w.outputs), 78)
        self.assertEqual(w.outputs["fc.weight"], ((5120, 15360 // 32 * 34), 4, maya.Q.Q8_0))
        for i in range(3):
            for role, value in (("gate", 1), ("up", 3), ("down", 2)):
                dims = (5120, 2304) if role == "down" else (2304, 5120)
                self.assertEqual(w.outputs[f"blk.{i}.ffn_{role}_exps.weight"],
                                 ((128, dims[0], dims[1] // 256 * 66), value, maya.Q.IQ2_XXS))
        w = Writer()
        maya.vision_tensors(w, Source())
        self.assertEqual(len(w.outputs), 298)
        self.assertEqual(w.outputs["v.patch_embd.weight"], ((1024, 3, 14, 14), 1.0, None))
        for i in range(32):
            for role, first in (("gate", 0), ("up", 2816)):
                self.assertEqual(w.outputs[f"v.blk.{i}.ffn_{role}.weight"], ((2816, 1024), first, maya.Q.BF16))

    def test_quantized_experts_and_bf16_roundtrip(self):
        raw = bytes(range(166))
        self.blob.write_bytes(raw + bytes.fromhex("803f00c0"))
        src = self.directory([["e0", "IQ2_XXS", 0, 66, [1, 256]], ["e1", "IQ2_XXS", 66, 66, [1, 256]],
                              ["fc", "Q8_0", 132, 34, [1, 32]], ["n", "BF16", 166, 4, [2]]])

        def emit(w, src):
            w.add_tensor("experts", src.take("e{}", "IQ2_XXS", 1, 256, count=2), raw_dtype=maya.Q.IQ2_XXS)
            w.add_tensor("fc", src.take("fc", "Q8_0", 1, 32), raw_dtype=maya.Q.Q8_0)
            w.add_tensor("norm", maya.widen(src.take("n", "BF16", 2)))
            src.check_complete()

        path = self.root / "out.gguf"
        maya.write_gguf(path, "dflash", {}, emit, src)
        g = GGUFFile(path)
        self.assertEqual([(t.type_name, t.shape) for t in g.tensors],
                         [("IQ2_XXS", [256, 1, 2]), ("Q8_0", [32, 1]), ("F32", [2])])
        data = path.read_bytes()[g.data_start:]
        self.assertEqual([data[t.offset:t.offset + t.expected_bytes()] for t in g.tensors],
                         [raw[:132], raw[132:], np.array([1., -2.], "<f4").tobytes()])

    def test_reject_bad_spans_and_types(self):
        self.blob.write_bytes(bytes(8))
        first = ["x", "BF16", 0, 4, [2]]
        for last in [first, ["y", "F32", 3, 4, [1]], ["y", "F32", 5, 4, [1]],
                     ["y", "Q8_0", 4, 4, [2]], ["y", "F16", 4, 4, [2]], ["y", "BF16", 4, 4, [1]]]:
            with self.subTest(last=last), self.assertRaises(ValueError):
                self.directory([first, last])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.directory([["x", "F32", 0, 8, [2]], ["y", "F32", 4, 4, [1]]])
        src = self.directory([["e0", "BF16", 4, 4, [2]], ["e1", "BF16", 0, 4, [2]]])
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            src.check_complete()
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            src.take("e{}", "BF16", 2, count=2)

    def test_cache_invalidated_by_source_output_or_version(self):
        cache = self.root / flash1214.MAYA_CACHE
        cache.mkdir()
        sources = [self.root / n for n in flash1214.MAYA_DRAFT]
        sources[0].parent.mkdir()
        output = cache / "dspark.gguf"
        for path in [*sources, output]:
            path.write_bytes(b"sample")
        hashes = [file_hash(p) for p in [*sources, output]]
        (cache / "dspark.gguf.json").write_text(json.dumps({"version": maya.CACHE_VERSION, "hashes": hashes}))
        self.assertEqual(maya.cache_bytes(self.root, False), 0)
        self.assertGreater(maya.cache_bytes(self.root, True), 0)
        with patch.object(maya, "CACHE_VERSION", -1):
            self.assertFalse(maya.cache_current(self.root, False))
        for path in [*sources, output]:
            self.assertTrue(maya.cache_current(self.root, False))
            path.write_bytes(b"sample")
            self.assertFalse(maya.cache_current(self.root, False))
            file_hash(path)

    def test_maya_tokenizer_alias_only_applies_to_deepseek41(self):
        path = self.root / "tokenizer.gguf"
        for arch in ("deepseek41", "other"):
            write_gguf(path, [("general.architecture", kv_str(arch)), ("tokenizer.ggml.pre", kv_str("deepseek3")),
                              ("tokenizer.ggml.model", kv_str("gpt2")), ("tokenizer.ggml.tokens", arr_str(["a"])),
                              ("tokenizer.ggml.merges", arr_str([]))], [])
            if arch == "deepseek41":
                self.assertEqual(Tokenizer.from_gguf(path).pre, "joyai-llm")
            else:
                with self.assertRaisesRegex(ValueError, "pre-tokenizer"):
                    Tokenizer.from_gguf(path)
