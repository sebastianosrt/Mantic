import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import score_ds41_batch as batch


class BatchQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_normalized_export_retains_full_vocabulary_and_nll(self):
        raw, output = self.root / "raw", self.root / "logp"
        logits = np.array([[10000, 10001, 9999], [-10000, -10001, -9999]], dtype="<f4")
        logits.tofile(raw)
        result = batch.normalize_dump(raw, output, [1, 0], 3)
        rows = np.fromfile(output, dtype="<f4").reshape(2, 3)
        np.testing.assert_allclose(np.exp(rows).sum(axis=1), 1, atol=1e-7)
        self.assertAlmostEqual(result["nll"], float(-rows[[0, 1], [1, 0]].mean()), places=6)
        self.assertEqual(result["dump_sha256"], batch.digest(output))
        with self.assertRaises(FileExistsError):
            batch.normalize_dump(raw, output, [1, 0], 3)

    def test_incomplete_nonfinite_and_invalid_targets_rejected(self):
        raw = self.root / "raw"
        np.array([1, 2], dtype="<f4").tofile(raw)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            batch.normalize_dump(raw, self.root / "short", [0], 3)
        np.array([1, np.nan, 2], dtype="<f4").tofile(raw)
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            batch.normalize_dump(raw, self.root / "nan", [0], 3)
        for targets in ([], [True], [-1], [3], [0] * 257):
            with self.assertRaises(RuntimeError):
                batch.validate_targets(targets, 3)

    def fixture(self):
        exe, library = self.root / "mantic", self.root / "libmantic_igpu.so"
        exe.write_bytes(b"test executable"); library.write_bytes(b"test library")
        config = {"exe": str(exe), "args": ["--max-context", "32"], "env": {}}
        config_file = self.root / "config.json"; config_file.write_text(json.dumps(config))
        prompts = self.root / "prompts.json"
        prompts.write_text(json.dumps({"cases": [
            {"name": "first", "ids": [0, 1, 2]}, {"name": "second", "ids": [1, 3, 4, 1]}]}))
        targets = self.root / "targets.json"; targets.write_text(json.dumps({"ids": [1, 2, 1]}))
        return SimpleNamespace(config=config_file, prompts=prompts, targets=targets, cases=None,
                               vocabulary=5, out=self.root / "baseline", reference=None, keep_going=False)

    def fake_engine(self):
        outer = self
        class FakeEngine:
            loads = 0
            requests = 0
            def __init__(self, config, env, directory, context, args, record):
                FakeEngine.loads += 1
                self.env = env
                self.context = context
                self.record = record
                directory.mkdir()
                self.stats = directory / "stats.jsonl"
                self.stats.touch()
                outer.assertEqual(env["MANTIC_NO_REUSE"], "1")
                record["environment_overrides"] = env.copy()
                record["binary_sha256"] = {str(p): batch.digest(p) for p in
                    (Path(config["exe"]), Path(config["exe"]).parent / "libmantic_igpu.so")}
            def ready(self):
                pass
            def generate(self, name, ids, maximum, expected_cached, fresh=False):
                assert fresh, "a scored case starts cold"
                FakeEngine.requests += 1
                outer.assertEqual((maximum, expected_cached), (1, 0))
                with self.stats.open("a") as stream:
                    stream.write(json.dumps({"kind": "prefill", "request": FakeEngine.requests, "device": 0,
                        "capacity": self.context, "chunk": 32768, "ok": True, "tokens": len(ids) - 1}) + "\n")
                np.tile(np.arange(5, dtype="<f4"), (3, 1)).tofile(self.env["MANTIC_DS41_CACHE_SCORE_LOGITS"])
                return {"name": name, "prompt_tokens": len(ids), "prompt_ids_sha256": batch.ids_hash(ids)}
            def quit(self):
                self.record["quit_ok"] = True
            def close(self):
                pass
        return FakeEngine

    def test_one_load_per_cohort_and_per_fixture_reference_checks(self):
        args = self.fixture()
        engine = self.fake_engine()
        with patch.object(batch, "Engine", engine):
            baseline = batch.run(args)
            candidate_args = copy.copy(args)
            candidate_args.reference, candidate_args.out = args.out, self.root / "candidate"
            candidate = batch.run(candidate_args)
        self.assertTrue(baseline["completed"] and candidate["passed"])
        self.assertEqual((engine.loads, engine.requests), (2, 4))
        for row in candidate["cases"]:
            self.assertAlmostEqual(row["comparison"]["kl"], 0)
            exported = json.loads((candidate_args.out / row["name"] / "result.json").read_text())
            self.assertEqual(exported["context"] + 1, row["prompt_tokens"])
            self.assertEqual(exported["scored_tokens"], 3)
        Path(baseline["cases"][0]["raw_logits"]).write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "reference logits changed"):
            batch.reference_case(baseline, {"name": "first", "ids": [0, 1, 2],
                "ids_sha256": batch.ids_hash([0, 1, 2])}, [1, 2, 1], 5)

    def test_failed_fixture_stops_batch_before_more_expensive_cases(self):
        args = self.fixture()
        engine = self.fake_engine()
        with patch.object(batch, "Engine", engine):
            batch.run(args)
            candidate_args = copy.copy(args)
            candidate_args.reference, candidate_args.out = args.out, self.root / "candidate"
            with patch.object(batch, "score_comparison", return_value={"kl": .002, "nll_delta": 0}):
                with self.assertRaisesRegex(RuntimeError, "numerical gate failed"):
                    batch.run(candidate_args)
        self.assertEqual(engine.requests, 3)
        result = json.loads((candidate_args.out / "result.json").read_text())
        self.assertFalse(result["passed"] or result["completed"])
        self.assertEqual(len(result["cases"]), 1)

    def test_cleanup_failure_cannot_publish_valid_cohort_exports(self):
        args = self.fixture()
        engine = self.fake_engine()
        with patch.object(batch, "Engine", engine), patch.object(engine, "close", side_effect=RuntimeError("identity changed")):
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                batch.run(args)
        result = json.loads((args.out / "result.json").read_text())
        self.assertFalse(result["passed"] or result["completed"])
        self.assertEqual(result["cleanup_error"], "identity changed")
        self.assertFalse((args.out / "first/result.json").exists())

    def test_requested_calibration_must_be_accepted_before_scoring(self):
        args = self.fixture()
        config = json.loads(args.config.read_text())
        config["env"]["MANTIC_PREFILL_EXECUTOR_CALIBRATION"] = "/requested-calibration.json"
        args.config.write_text(json.dumps(config))
        engine = self.fake_engine()
        with patch.object(batch, "Engine", engine):
            with self.assertRaisesRegex(RuntimeError, "requested calibration was not accepted"):
                batch.run(args)
        self.assertEqual(engine.requests, 0)
        result = json.loads((args.out / "result.json").read_text())
        self.assertFalse(result["passed"] or result["completed"])

        args.out = self.root / "python-accepted-native-missing"
        def python_only(self):
            self.record["calibration"] = {"accepted": True, "pairs": 8}
        with patch.object(batch, "Engine", engine), patch.object(engine, "ready", python_only):
            with self.assertRaisesRegex(RuntimeError, "native executor"):
                batch.run(args)
        self.assertEqual(engine.requests, 0)

    def test_requested_trim_requires_native_application(self):
        args = self.fixture()
        config = json.loads(args.config.read_text())
        config["args"] = ["--max-context", "8192"]
        config["env"]["MANTIC_DS41_PREFILL_TRIM_TAIL"] = "1"
        args.config.write_text(json.dumps(config))
        args.prompts.write_text(json.dumps({"cases": [{"name": "first", "ids": [0] * 4096}]}))
        engine = self.fake_engine()
        with patch.object(batch, "Engine", engine):
            with self.assertRaisesRegex(RuntimeError, "no actual native trim"):
                batch.run(args)
        self.assertEqual(engine.requests, 1)
        self.assertFalse((args.out / "first/result.json").exists())


if __name__ == "__main__":
    unittest.main()
