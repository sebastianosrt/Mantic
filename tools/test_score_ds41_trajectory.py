import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import score_ds41_trajectory as trajectory
from tools import bench_ds41_prefill
from tools.calibrate_ds41_prefill import canonical, kernel_contract
from tools.check_ds41_lifecycle import require_requested_calibration


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.exe, self.library = self.root / "mantic", self.root / "libmantic_igpu.so"
        self.exe.write_bytes(b"engine"); self.library.write_bytes(b"hip")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"exe": str(self.exe), "args": ["--max-context", "262144"],
            "env": {"MANTIC_IGPU": "1", "MANTIC_PREFILL_EXECUTOR": "balanced",
                    "MANTIC_DS4_DSPARK": "/unchanged-draft", "CUDA_VISIBLE_DEVICES": "0"}}))
        self.prompts = self.root / "prompts.json"
        self.prompts.write_text(json.dumps({"cases": [{"name": name, "ids": [i % 5 for i in range(length)]}
            for name, length in zip(trajectory.CASES, trajectory.LENGTHS)]}))
        self.targets = self.root / "targets.json"
        self.targets.write_text(json.dumps({"ids": [i % 5 for i in range(256)]}))
        self.args = SimpleNamespace(config=self.config, prompts=self.prompts, targets=self.targets,
                                    out=self.root / "baseline", reference=None, vocabulary=5, keep_going=False)
        self.model_files = [{"path": "/immutable/model", "size": 100, "mtime_ns": 2, "ctime_ns": 3}]
        self.driver = "driver1"
        self.engine = self.fake_engine()
        self.addCleanup(patch.stopall)
        patch.dict("os.environ", {}, clear=True).start()
        patch.object(trajectory, "Engine", self.engine).start()
        patch.object(trajectory, "host_settings", return_value={"compaction": "0"}).start()
        patch.object(trajectory, "capture_identity", side_effect=self.identity).start()

    def identity(self, config, environment):
        identity = {"engine_sha256": trajectory.digest(config["exe"]), "hip_sha256": trajectory.digest(self.library),
                    "model_id": hashlib.sha256(canonical(self.model_files).encode()).hexdigest(),
                    "cuda_device": "cuda0", "cuda_driver": self.driver, "hip_device": "hip0", "hip_driver": "hip-driver",
                    "kernel_contract": kernel_contract(environment)}
        return identity, copy.deepcopy(self.model_files)

    def fake_engine(self):
        outer = self
        class FakeEngine:
            loads = 0
            requests = []
            emit_trim = True
            corrupt_reset = False
            omit_dump_after = None
            mutate_runtime = False
            def __init__(self, config, environment, directory, capacity, args, record):
                FakeEngine.loads += 1
                self.config, self.environment, self.record = config, environment.copy(), record
                self.previous, self.request = [], 0
                directory.mkdir()
                self.stats = directory / "prefill.jsonl"; self.stats.touch()
                self.environment["MANTIC_PREFILL_STATS"] = str(self.stats)
                outer.assertEqual(args.spec, 0)
                outer.assertNotIn("MANTIC_NO_REUSE", environment)
                outer.assertEqual(environment["MANTIC_IGPU"], "1")
                outer.assertEqual(environment["MANTIC_DS4_DSPARK"], "/unchanged-draft")
                outer.assertEqual(capacity, 262144)
                record["binary_sha256"] = {str(p): trajectory.digest(p) for p in (outer.exe, outer.library)}
            def ready(self):
                self.record["ready"] = "READY 262144 stop"
            def generate(self, name, ids, maximum, expected_cached, fresh=False):
                assert fresh == name.startswith("reset_"), "a reset starts cold; the turns after it reuse"
                FakeEngine.requests.append(name)
                outer.assertEqual(maximum, 1)
                reused = len(self.previous) - 1 if self.previous and ids[:len(self.previous) - 1] == self.previous[:-1] else 0
                outer.assertEqual(expected_cached, reused)
                self.previous = ids[:]
                row = {"name": name, "prompt_tokens": len(ids), "prompt_ids_sha256": trajectory.ids_hash(ids),
                       "cached_tokens": reused, "processed_tokens": len(ids) - reused,
                       "cache": {"kind": "exact" if reused else "miss"}, "output_ids": [1], "finish": "length"}
                if name.startswith("reset_"):
                    outer.assertEqual(Path(self.environment["MANTIC_DS41_CACHE_SCORE_TARGETS"]).read_text(), "")
                    if FakeEngine.corrupt_reset:
                        row["cache"]["kind"] = "exact"
                    return row
                self.request += 1
                n = len(ids) - reused - 1
                trim = self.environment.get("MANTIC_DS41_PREFILL_TRIM_TAIL") == "1"
                capacity = min(32768, (n + 63) // 64 * 64)
                cut = n - 2668
                joined = (self.environment.get("MANTIC_DS41_PREFILL_JOIN_CUT") == "1" and cut >= 1024 and
                          cut % capacity != 0 and n - cut // capacity * capacity <= capacity)
                fallback = (trim and self.environment.get("MANTIC_DS41_PREFILL_JOIN_CUT") == "1"
                            and cut >= 1024 and not joined)
                if fallback:
                    trim = False
                events = [{"kind": "chunk", "request": self.request, "device": 0, "trim_tail": trim,
                           "join_cut": joined, "kv_only": False},
                          {"kind": "prefill", "request": self.request, "device": 0, "tokens": n,
                           "chunk": capacity, "capacity": 262144, "ok": True}]
                if fallback:
                    events.pop(0)
                    starts = list(range(0, cut, capacity)) + list(range(cut, n, capacity)) + [n]
                    for index, (start, end) in enumerate(zip(starts, starts[1:])):
                        events.append({"kind": "chunk", "request": self.request, "device": 0,
                                       "position": reused + start, "rows": end - start,
                                       "chunk_index": index, "chunk_count": len(starts) - 1,
                                       "skip_cut": cut, "skip_cut_position": reused + cut,
                                       "kv_only": end <= cut, "join_cut": False, "trim_tail": False})
                    events.append({"kind": "tail_trim_fallback", "request": self.request, "device": 0,
                                   "position": reused, "rows": n, "cut": cut, "capacity": capacity,
                                   "reason": "unjoined_prefix"})
                if trim and FakeEngine.emit_trim:
                    events.append({"kind": "tail_trim_applied", "request": self.request, "device": 0, "layer": 39,
                                   "position": len(ids) - 129, "rows": 128, "discarded_rows": n - 128,
                                   "physical_end": len(ids) - 1})
                if joined:
                    events.append({"kind": "join_cut_applied", "request": self.request, "device": 0, "layer": 20,
                                   "position": len(ids) - 2669, "rows": 2668, "discarded_prefix_rows": cut % capacity})
                with self.stats.open("a") as stream:
                    for event in events:
                        stream.write(json.dumps(event) + "\n")
                if FakeEngine.omit_dump_after is None or self.request <= FakeEngine.omit_dump_after:
                    np.tile(np.arange(5, dtype="<f4"), (256, 1)).tofile(self.environment["MANTIC_DS41_CACHE_SCORE_LOGITS"])
                return row
            def quit(self):
                self.record["quit_ok"] = True
                if FakeEngine.mutate_runtime:
                    outer.driver = "changed"
            def close(self):
                self.record.update(exit_code=0, binary_sha256_after={str(p): trajectory.digest(p) for p in (outer.exe, outer.library)})
        return FakeEngine

    def candidate(self, trim=True):
        args = copy.copy(self.args)
        args.out, args.reference = self.root / "candidate", self.args.out
        config = json.loads(self.config.read_text())
        config["env"].update(MANTIC_PREFILL_EXECUTOR="balanced-v2", MANTIC_DS41_PREFILL_JOIN_CUT="1",
                             MANTIC_DS41_PREFILL_TRIM_TAIL="1" if trim else "0")
        args.config = self.root / "candidate.json"; args.config.write_text(json.dumps(config))
        return args

    def test_one_process_trajectory_fresh_controls_and_activation(self):
        original_targets = self.targets.read_bytes()
        baseline = trajectory.run(self.args)
        candidate = trajectory.run(self.candidate())
        self.assertTrue(baseline["completed"] and candidate["passed"])
        self.assertEqual(self.engine.loads, 2)
        self.assertEqual(len(self.engine.requests), 24)
        self.assertEqual([r["cached_tokens"] for r in candidate["cases"][:4]], [0, 19875, 21412, 32827])
        self.assertEqual([r["evidence"]["prefill"]["tokens"] for r in candidate["cases"][:4]], [19875, 1537, 11415, 1290])
        for row in candidate["cases"]:
            fallback = row["phase"] == "fresh" and row["case"] in ("cached32828", "cached34118")
            self.assertEqual(bool(row["evidence"]["tail_trim_applied"]), not fallback)
            if fallback:
                self.assertFalse(row["evidence"]["join_cut_applied"])
                self.assertEqual(len(row["evidence"]["chunks"]), 2)
        self.assertTrue(candidate["cases"][0]["evidence"]["join_cut_applied"])
        self.assertTrue(all(r["comparison"]["kl"] == 0 for r in candidate["cases"]))
        self.assertEqual(len(candidate["cache_comparisons"]), 4)
        self.assertTrue(all(not r["acceptance_gate"] for r in candidate["cache_comparisons"]))
        self.assertEqual(self.targets.read_bytes(), original_targets)
        for row in candidate["cases"]:
            folder = Path(row["raw_logits"]).parent
            export = json.loads((folder / "result.json").read_text())
            self.assertEqual(export["case"], row["phase"] + "_" + row["case"])
            self.assertEqual(export["batch_sha256"], trajectory.digest(self.root / "candidate/result.json"))
            self.assertEqual(export["runs"][0]["dump_sha256"], trajectory.digest(folder / "reference.f32"))
        with patch.dict("sys.modules", {"bench_ds41_prefill": bench_ds41_prefill}):
            from tools import reduce_ds41_scores as reducer
        loaded = reducer.load_run(str(self.root / "candidate/cached/cached21413") + ":baseline", "candidate", 0)
        self.assertEqual(loaded.identity["case"], "cached_cached21413")
        self.assertEqual(loaded.identity["scored_tokens"], 256)
        np.testing.assert_array_equal(loaded.targets, [i % 5 for i in range(256)])
        loaded.verify_stable(); loaded.close()

    def test_missing_native_trim_stops_after_first_request(self):
        trajectory.run(self.args)
        before = len(self.engine.requests)
        self.engine.emit_trim = False
        with self.assertRaisesRegex(RuntimeError, "no actual native trim"):
            trajectory.run(self.candidate())
        self.assertEqual(len(self.engine.requests), before + 1)

    def test_numerical_failure_fail_closed_and_keep_going_retains_all(self):
        trajectory.run(self.args)
        args = self.candidate()
        with patch.object(trajectory, "score_comparison", return_value={"kl": .002, "nll_delta": 0}):
            with self.assertRaisesRegex(RuntimeError, "numerical gate failed"):
                trajectory.run(args)
            failed = json.loads((args.out / "result.json").read_text())
            self.assertEqual(len(failed["cases"]), 1)
            self.assertFalse(failed["completed"] or failed["passed"])
            args.out = self.root / "keep-going"; args.keep_going = True
            result = trajectory.run(args)
        self.assertTrue(result["completed"])
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["cases"]), 8)
        self.assertTrue(all((Path(r["raw_logits"]).parent / "result.json").is_file() for r in result["cases"]))

    def test_reference_dump_tamper_rejected_before_loading(self):
        baseline = trajectory.run(self.args)
        Path(baseline["cases"][0]["raw_logits"]).write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "reference logits changed"):
            trajectory.run(self.candidate())
        self.assertEqual(self.engine.loads, 1)

    def test_reference_runtime_and_configuration_contracts_fail_closed(self):
        trajectory.run(self.args)
        args = self.candidate()
        self.driver = "another-driver"
        with self.assertRaisesRegex(RuntimeError, "contract differs"):
            trajectory.run(args)
        self.driver = "driver1"
        config = json.loads(args.config.read_text()); config["env"]["MANTIC_RAM_GB"] = "1"
        args.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(RuntimeError, "contract differs"):
            trajectory.run(args)
        self.assertEqual(self.engine.loads, 1)

    def test_runtime_change_or_cleanup_error_cannot_complete_cohort(self):
        self.engine.mutate_runtime = True
        with self.assertRaisesRegex(RuntimeError, "runtime/model changed"):
            trajectory.run(self.args)
        result = json.loads((self.args.out / "result.json").read_text())
        self.assertFalse(result["completed"] or result["passed"])
        self.assertFalse((self.args.out / "cached/cached19876/result.json").exists())
        self.engine.mutate_runtime = False
        self.args.out = self.root / "cleanup"
        with patch.object(self.engine, "close", side_effect=RuntimeError("drain failed")):
            with self.assertRaisesRegex(RuntimeError, "drain failed"):
                trajectory.run(self.args)
        result = json.loads((self.args.out / "result.json").read_text())
        self.assertFalse(result["completed"] or result["passed"])

    def test_stale_score_dump_and_bad_reset_cannot_be_reused(self):
        self.engine.omit_dump_after = 1
        with self.assertRaises(FileNotFoundError):
            trajectory.run(self.args)
        self.engine.omit_dump_after = None; self.engine.corrupt_reset = True
        self.args.out = self.root / "bad-reset"
        with self.assertRaisesRegex(RuntimeError, "unrelated reset restored"):
            trajectory.run(self.args)

    def test_requested_calibration_rejected_before_fixture_calls(self):
        config = json.loads(self.config.read_text())
        config["env"]["MANTIC_PREFILL_EXECUTOR_CALIBRATION"] = "/requested.json"
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(RuntimeError, "requested calibration was not accepted"):
            trajectory.run(self.args)
        self.assertFalse(self.engine.requests)
        for observation in ({}, {"calibration": {"accepted": False}}, {"calibration": {"accepted": 1}}):
            with self.assertRaises(RuntimeError):
                require_requested_calibration(config["env"], observation)
        # Successful JSON preparation alone cannot qualify native fallback.
        with self.assertRaisesRegex(RuntimeError, "native executor"):
            require_requested_calibration(config["env"], {"calibration": {"accepted": True, "pairs": 8}})
        self.args.out = self.root / "python-accepted-native-missing"
        def python_only(engine):
            engine.record["calibration"] = {"accepted": True, "pairs": 8}
        with patch.object(self.engine, "ready", python_only):
            with self.assertRaisesRegex(RuntimeError, "native executor"):
                trajectory.run(self.args)
        self.assertFalse(self.engine.requests)

    def test_invalid_fixture_identity_and_nonfinite_comparison(self):
        manifest = json.loads(self.prompts.read_text())
        manifest["cases"][1]["ids"][3] = 4
        with self.assertRaisesRegex(RuntimeError, "exact extension"):
            trajectory.trajectory_cases(manifest, 262144, 5)
        manifest = json.loads(self.prompts.read_text())
        manifest["cases"].append(manifest["cases"][0])
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            trajectory.trajectory_cases(manifest, 262144, 5)
        for value in (float("nan"), float("inf"), True, None):
            with self.assertRaises(RuntimeError):
                trajectory.numerical_pass({"kl": value, "nll_delta": 0})
        self.assertTrue(trajectory.numerical_pass({"kl": .001, "nll_delta": .01}))
        self.assertFalse(trajectory.numerical_pass({"kl": .001001, "nll_delta": 0}))

    def test_trim_from_another_request_cannot_prove_activation(self):
        row = {"prompt_tokens": 21413, "cached_tokens": 19875, "processed_tokens": 1538, "cache": {"kind": "exact"}}
        events = [{"kind": "prefill", "request": 2, "device": 0, "tokens": 1537, "capacity": 262144, "ok": True},
                  {"kind": "tail_trim_applied", "request": 1, "device": 0}]
        with self.assertRaisesRegex(RuntimeError, "no actual native trim"):
            trajectory.prefill_evidence(events, row, 19875, 262144, {"MANTIC_DS41_PREFILL_TRIM_TAIL": "1"})


if __name__ == "__main__":
    unittest.main()
