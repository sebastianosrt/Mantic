import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import calibrate_ds41_prefill as cal


def identity():
    result = {k: ("a" * 64 if k.endswith("sha256") or k == "model_id" else k) for k in cal.IDENTITY_FIELDS}
    result["kernel_contract"] = cal.kernel_contract({})
    result["hip_driver"] = cal.canonical({"kernel": "7.0.0-38-generic", "srcversion": "old-module",
                                           "rocm": "7.2.4"})
    return result


class CalibrationTests(unittest.TestCase):
    def test_linux_update_reuses_coefficients_without_rewriting_provenance(self):
        artifact = self.build()
        current = identity()
        current["hip_driver"] = cal.canonical({"kernel": "7.0.0-42-generic", "srcversion": "new-module",
                                               "version": "new-build", "rocm": "7.2.4"})
        original = copy.deepcopy(artifact)
        self.assertIs(cal.validate(artifact, current), artifact)
        self.assertEqual(artifact, original)
        self.assertNotEqual(cal.identity_id(current), artifact["identity_id"])
        path = self.root / "calibration.json"; path.write_text(json.dumps(artifact))
        env = {cal.CALIBRATION: str(path)}
        with patch.object(cal, "capture_identity", return_value=(current, [])):
            _, status = cal.prepare_environment({}, env, self.root)
        self.assertTrue(status["accepted"])
        self.assertEqual(status["identity_match"], "compatible")
        self.assertEqual(env[cal.IDENTITY_TOKEN], original["identity_id"])

    def test_runtime_and_device_updates_still_require_online_learning(self):
        artifact = self.build()
        for key, value in (("hip_driver", cal.canonical({"kernel": "next", "rocm": "8.0"})),
                           ("cuda_driver", "new-driver"), ("hip_device", "new-gpu")):
            current = identity(); current[key] = value
            with self.subTest(key=key), self.assertRaises(cal.CalibrationMismatch):
                cal.validate(artifact, current)

    def test_linux_metadata_change_does_not_exempt_forged_artifact_identity(self):
        artifact = self.build()
        artifact["identity"]["hip_driver"] = cal.canonical({"kernel": "forged", "rocm": "7.2.4"})
        with self.assertRaisesRegex(ValueError, "identity/schema mismatch"):
            cal.validate(artifact, identity())

    def test_kernel_contract_normalizes_native_selection_and_excludes_scheduling(self):
        automatic = cal.kernel_contract({})
        self.assertEqual(automatic, cal.kernel_contract({"MANTIC_IGPU_FUSED": "1", "MANTIC_IGPU_FUSED_GRID": "-7"}))
        self.assertEqual(automatic, cal.kernel_contract({"MANTIC_IGPU_FUSED": " 0", "MANTIC_IGPU_FUSED_GRID": "auto"}))
        self.assertNotEqual(automatic, cal.kernel_contract({"MANTIC_IGPU_FUSED": "0"}))
        self.assertEqual(cal.kernel_contract({"MANTIC_IGPU_FUSED": "0"}),
                         cal.kernel_contract({"MANTIC_IGPU_FUSED": "0trailing"}))
        self.assertNotEqual(automatic, cal.kernel_contract({"MANTIC_IGPU_FUSED_GRID": "3"}))
        self.assertEqual(cal.kernel_contract({"MANTIC_IGPU_FUSED_GRID": "3"}),
                         cal.kernel_contract({"MANTIC_IGPU_FUSED_GRID": " +3trailing"}))
        self.assertEqual(automatic, cal.kernel_contract({"MANTIC_DS41_PREFILL_JOIN_CUT": "1",
            "MANTIC_DS41_PREFILL_TRIM_TAIL": "1", "MANTIC_PREFILL_IGPU_WAIT_US": "2000",
            "MANTIC_IGPU_ROWS_REFUSAL_STATS": "1", "MANTIC_IGPU_FUSED_CHECK": "1"}))
        with self.assertRaisesRegex(ValueError, "native integer range"):
            cal.kernel_contract({"MANTIC_IGPU_FUSED_GRID": "2147483648"})

    def test_changed_kernel_selection_cannot_reuse_calibration(self):
        artifact = self.build()
        for env in ({"MANTIC_IGPU_FUSED": "0"}, {"MANTIC_IGPU_FUSED_GRID": "3"}):
            changed = identity(); changed["kernel_contract"] = cal.kernel_contract(env)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                cal.validate(artifact, changed)
        self.data["environment_overrides"]["MANTIC_IGPU_FUSED"] = "0"
        with self.assertRaisesRegex(ValueError, "kernel contract differs"):
            self.build()

    def test_file_identity_ignores_access_time_but_rejects_content_metadata_change(self):
        path = self.root / "weight"; path.write_bytes(b"weights")
        original = {"st_size": 7, "st_mtime_ns": 10, "st_ctime_ns": 20,
                    "st_dev": 1, "st_ino": 2, "st_atime": 0}
        for field in ("st_atime", "st_mtime_ns", "st_ctime_ns"):
            changed = dict(original); changed[field] += 1
            with patch.object(Path, "stat", side_effect=[SimpleNamespace(**original), SimpleNamespace(**changed)]):
                if field == "st_atime":
                    self.assertEqual(cal.file_identity(path, content=True)["size"], 7)
                else:
                    with self.assertRaisesRegex(ValueError, "changed"):
                        cal.file_identity(path, content=True)

    def test_model_identity_follows_the_packs_shard_aliases(self):
        # a pack built over a patch names its shards overlay-N-of-M: files of that name exist nowhere
        model = self.root / "model"; (model / "ablate/pack").mkdir(parents=True); (model / "pack").mkdir()
        shard = model / "weights-00001-of-00001.gguf"; shard.write_bytes(b"shard")
        patched = model / "patch.gguf"; patched.write_bytes(b"patch")
        for pack, rows in ((model / "pack", [(shard.name, shard)]),
                           (model / "ablate/pack", [("overlay-00001-of-00002.gguf", shard), ("overlay-00002-of-00002.gguf", patched)])):
            (pack / "shards.txt").write_text("MANTIC_SHARDS_V1\n" + "".join(f"{a}\t{p}\n" for a, p in rows))
            (pack / "index.txt").write_text("".join(f"tensor 0 0 {a}\n" for a, _ in rows))
            (pack / "native_experts.txt").write_text(rows[0][0] + "\n")
            (pack / "engram.txt").write_text("engram\n")
        def named(pack):
            return {Path(r["path"]).name for r in cal.model_identity({"args": ["--glm-pack", str(pack)]}, {})[1]}
        self.assertIn(shard.name, named(model / "pack"))                       # as before: the name beside the pack
        patched_pack = named(model / "ablate/pack")
        self.assertTrue({shard.name, patched.name} <= patched_pack)                # through the manifest
        (model / "ablate/pack/shards.txt").unlink()
        with self.assertRaises(OSError):                                       # no manifest: the alias is no file
            cal.model_identity({"args": ["--glm-pack", str(model / "ablate/pack")]}, {})

    def test_a_vision_projector_beside_the_shards_leaves_the_identity_alone(self):
        # the projector is the image encoder's file: moving it into the model folder kept every calibration from
        # being accepted (18 Nov 2026) - another weights file there still changes the identity
        model = self.root / "model"; (model / "pack").mkdir(parents=True)
        shard = model / "weights-00001-of-00001.gguf"; shard.write_bytes(b"shard")
        pack = model / "pack"
        (pack / "index.txt").write_text(f"tensor 0 0 {shard.name}\n")
        (pack / "native_experts.txt").write_text(shard.name + "\n")
        (pack / "engram.txt").write_text("engram\n")
        identity = lambda: cal.model_identity({"args": ["--glm-pack", str(pack)]}, {})[0]
        before = identity()
        (model / "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf").write_bytes(b"projector")
        self.assertEqual(identity(), before)
        (model / "extra-weights.gguf").write_bytes(b"weights")
        self.assertNotEqual(identity(), before)

    def test_provenance_failure_cannot_publish_native_calibration(self):
        artifact = self.build(); path = self.root / "calibration.json"
        path.write_text(json.dumps(artifact)); env = {cal.CALIBRATION: str(path), cal.IDENTITY_TOKEN: "forged"}
        with patch.object(cal, "capture_identity", return_value=(identity(), [])), \
                patch.object(cal, "hash_file", side_effect=OSError("hash failed")):
            _, status = cal.prepare_environment({}, env, self.root)
        self.assertFalse(status["accepted"])
        self.assertNotIn(cal.CALIBRATION, env)
        self.assertNotIn(cal.IDENTITY_TOKEN, env)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.profile = self.root / "profile.jsonl"
        self.result = self.root / "result.json"
        self.data = {"passed": True, "engine_exit_code": 0, "host_settings_stable": True,
                     "calibration_identity": identity(), "config": {"exe": "/bin/mantic"},
                     "binary_sha256": {"/bin/mantic": "a" * 64, "/bin/libmantic_igpu.so": "a" * 64},
                     "environment_overrides": {"MANTIC_PREFILL_STATS": str(self.profile)}}
        self.result.write_text(json.dumps(self.data))

    def observations(self):
        return [{"kind": "executor_observation", "request": 1, "device": 0, "layer": i,
                 "position": 0, "gu_type": 29, "down_type": 29, "rows": rows,
                 "success": True, "budget_miss": False, "severe_stall": False,
                 "job_ms": 10, "input_bytes": 1000, "input_dma_ms": 2,
                 "output_bytes": 2000, "output_dma_ms": 4} for i, rows in enumerate((512, 768, 8192))]

    def build(self, rows=None):
        rows = self.observations() if rows is None else rows
        self.profile.write_text("\n".join(json.dumps(r) for r in rows + [{"kind": "prefill", "request": 1, "ok": True}]))
        self.data["profile_artifacts"] = {str(self.profile): {"sha256": cal.hash_file(self.profile),
            "bytes": self.profile.stat().st_size, "new_before_launch": True}}
        self.result.write_text(json.dumps(self.data))
        return cal.build(self.result, [self.profile])

    def test_appended_profile_cannot_reuse_current_process_identity(self):
        self.build()
        with self.profile.open("a") as stream:
            stream.write('\n{"kind":"prefill","request":99,"ok":true}\n')
        with self.assertRaisesRegex(ValueError, "bound to the completed process"):
            cal.build(self.result, [self.profile])

    def test_two_samples_cover_ceiling_and_cost_is_conservative(self):
        artifact = self.build()
        pair = artifact["pairs"][0]
        self.assertEqual(pair["validated_rows"], 512)
        self.assertAlmostEqual(pair["hip_row_ms"], 10 / 512 * 1.1)
        self.assertAlmostEqual(pair["input_bytes_per_ms"], 500 / 1.1)
        self.assertIn("29 29 512", cal.native_table(artifact))

    def test_failed_or_incomplete_samples_cannot_calibrate(self):
        for field, value in (("success", False), ("budget_miss", True), ("severe_stall", True),
                             ("input_dma_ms", -1), ("job_ms", float("nan"))):
            rows = self.observations()
            for r in rows[:2]:
                r[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.build(rows)
        rows = self.observations()
        for r in rows:
            r["request"] = 2
        with self.assertRaises(ValueError):
            self.build(rows)

    def test_duplicate_identity_and_source_mismatch_rejected(self):
        rows = self.observations()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.build(rows + [rows[0]])
        self.data["environment_overrides"]["MANTIC_PREFILL_STATS"] = "/other"
        self.result.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "bound"):
            self.build()

    def test_all_identity_fields_are_binding(self):
        artifact = self.build()
        for field in cal.IDENTITY_FIELDS:
            changed = identity()
            changed[field] = "b" * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mismatch"):
                cal.validate(artifact, changed)

    def test_launch_discards_untrusted_token_and_falls_back(self):
        artifact = self.build()
        path = self.root / "calibration.json"
        path.write_text(json.dumps(artifact))
        env = {cal.CALIBRATION: str(path), cal.IDENTITY_TOKEN: "forged"}
        with patch.object(cal, "capture_identity", return_value=(identity(), [])):
            _, status = cal.prepare_environment({}, env, self.root)
        self.assertTrue(status["accepted"])
        self.assertEqual(env[cal.IDENTITY_TOKEN], artifact["identity_id"])
        bad = identity(); bad["model_id"] = "b" * 64
        env = {cal.CALIBRATION: str(path), cal.IDENTITY_TOKEN: "forged"}
        with patch.object(cal, "capture_identity", return_value=(bad, [])):
            _, status = cal.prepare_environment({}, env, self.root)
        self.assertFalse(status["accepted"])
        self.assertNotIn(cal.CALIBRATION, env)
        self.assertNotIn(cal.IDENTITY_TOKEN, env)

    def test_forged_pair_or_row_ceiling_rejected(self):
        good = self.build()
        # (down_type 10, Q2_K: a type the Radeon lane does not compute - no observation can be of it)
        for change in ({"validated_rows": 32768}, {"samples": 1}, {"hip_row_ms": 0}, {"down_type": 10}):
            bad = copy.deepcopy(good); bad["pairs"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                cal.validate(bad, identity())

    def test_every_pair_of_the_lanes_types_is_a_calibration_row(self):
        # the pinned builds' eight, and the ones other quants of the checkpoint bring (IQ1_S and IQ3_XXS sides)
        for pair in ((29, 29), (29, 16), (16, 29), (17, 29), (16, 16), (16, 17), (17, 16), (17, 17),
                     (19, 19), (19, 16), (19, 17), (16, 18), (29, 17)):
            good = self.build()
            good["pairs"][0].update(gu_type=pair[0], down_type=pair[1])
            with self.subTest(pair=pair):
                self.assertEqual(cal.validate(good, identity())["pairs"][0]["down_type"], pair[1])
        self.assertEqual(len(cal.PAIRS), 25)


if __name__ == "__main__":
    unittest.main()
