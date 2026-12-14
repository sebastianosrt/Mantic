import argparse
import contextlib
import hashlib
import io
import json
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.bench_ds41_prefill import checked_cases, context_from_args, ids_hash, run, scenario_cases, request_schedule


class BenchmarkContracts(unittest.TestCase):
    def test_changed_library_invalidates_clean_completed_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / 'libmantic_igpu.so'
            library.write_bytes(b'original bytes')
            engine = root / 'fake.py'
            engine.write_text('''import os, sys
from pathlib import Path
print("READY 16 stop", flush=True)
for line in sys.stdin:
    if line.startswith("GEN "):
        print("T 4", flush=True)
        print("DONE 1 3 2.0 1.0 eos 0 0 0 0 0 0", flush=True)
    elif line.startswith("QUIT"):
        sys.stdin.read()
        Path(os.environ["MANTIC_IGPU_LIB"]).write_bytes(b"changed metadata")
        break
''')
            config = root / 'config.json'
            config.write_text(json.dumps({'exe': sys.executable, 'args': [str(engine), '--max-context', '16'],
                                          'env': {'MANTIC_IGPU_LIB': str(library)}}))
            prompts = root / 'prompts.json'
            prompts.write_text(json.dumps({'cases': [{'name': 'small', 'ids': [1, 2, 3], 'tokens': 1}]}))
            args = argparse.Namespace(config=config, prompts=prompts, out=root / 'out', cases=None,
                                      output_tokens=None, reuse=False, env=[], idle_timeout=5, warmups=0, repetitions=1)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'binary/library changed'):
                run(args)
            result = json.loads((args.out / 'result.json').read_text())
            self.assertFalse(result['passed'])
            self.assertEqual(result['engine_exit_code'], 0)
            self.assertEqual(len(result['runs']), 1)
            self.assertNotEqual(result['binary_sha256'], result['binary_sha256_after'])

    def test_requested_calibration_requires_native_acceptance_before_generation(self):
        good = 'glm executor setup: balanced-v2 rows=512 host=1.0 MiB hip=1.0 MiB 1.0 ms calibration=accepted pairs=2'
        cases = [(good, True, True), ('', True, False),
                 (good.replace('accepted', 'rejected'), True, False),
                 (good.replace('pairs=2', 'pairs=1'), True, False),
                 (good.replace('rows=512', 'rows=0'), True, False), (good, False, False)]
        for startup, python_accepted, valid in cases:
            with self.subTest(startup=startup, python_accepted=python_accepted), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                engine = root / 'fake.py'
                engine.write_text(f'''import sys
print({startup!r}, file=sys.stderr, flush=True)
print("READY 16 stop", flush=True)
for line in sys.stdin:
    if line.startswith("GEN "):
        print("T 4", flush=True)
        print("DONE 1 3 2.0 1.0 eos 0 0 0 0 0 0", flush=True)
    elif line.startswith("QUIT"):
        sys.stdin.read()
        break
''')
                config = root / 'config.json'
                config.write_text(json.dumps({'exe': sys.executable, 'args': [str(engine), '--max-context', '16'],
                    'env': {'MANTIC_PREFILL_EXECUTOR_CALIBRATION': '/configured/calibration.json'}}))
                prompts = root / 'prompts.json'
                prompts.write_text(json.dumps({'cases': [{'name': 'small', 'ids': [1, 2, 3], 'tokens': 1}]}))
                args = argparse.Namespace(config=config, prompts=prompts, out=root / 'out', cases=None,
                    output_tokens=None, reuse=False, env=[], idle_timeout=5, warmups=0, repetitions=1)
                status = {'accepted': python_accepted, 'pairs': 2}
                with patch('tools.calibrate_ds41_prefill.prepare_environment', return_value=(None, status)), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if valid:
                        run(args)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'calibration'):
                            run(args)
                result = json.loads((args.out / 'result.json').read_text())
                self.assertEqual(result['passed'], valid)
                self.assertEqual(len(result['runs']), int(valid))
                if valid:
                    self.assertTrue(result['calibration_native']['accepted'])
                    self.assertEqual(result['calibration_native']['expected_pairs'], 2)

    def test_budget_and_hash(self):
        case = {"name": "boundary", "ids": [1, 2, 3], "tokens": 5}
        self.assertEqual(len(checked_cases({"cases": [case]}, 16)), 1)
        with self.assertRaises(ValueError):
            checked_cases({"cases": [case]}, 15)
        case["ids_sha256"] = ids_hash([1, 2, 4])
        with self.assertRaises(ValueError):
            checked_cases({"cases": [case]}, 16)

    def test_context_is_unambiguous(self):
        self.assertEqual(context_from_args(["--max-context", "262144"]), 262144)
        for args in [[], ["--max-context"], ["--max-context", "8"],
                     ["--max-context", "16", "--max-context", "32"]]:
            with self.assertRaises(ValueError):
                context_from_args(args)

    def exercise(self, ready=16, cached=0, reuse=False, host_changes=False, profile=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "fake.py"
            engine.write_text(f'''import os, sys
print("READY {ready} stop", flush=True)
for line in sys.stdin:
    if line.startswith("GEN "):
        if os.environ.get("MANTIC_PREFILL_STATS"):
            with open(os.environ["MANTIC_PREFILL_STATS"], "a") as f: f.write("profile sample\\n")
        print("T 4", flush=True)
        print("DONE 1 3 2.0 1.0 eos 0 0 {cached} 0 0 0", flush=True)
    elif line.startswith("QUIT"):
        # Match the real engine's requirement that stdin reaches EOF.
        sys.stdin.read()
        break
''')
            config = root / "config.json"
            config.write_text(json.dumps({"exe": sys.executable,
                                         "args": [str(engine), "--max-context", "16"]}))
            prompts = root / "prompts.json"
            prompts.write_text(json.dumps({"cases": [{"name": "small", "ids": [1, 2, 3], "tokens": 5}]}))
            args = argparse.Namespace(config=config, prompts=prompts, out=root / "out", cases=None,
                                      output_tokens=None, reuse=reuse,
                                      env=[f"MANTIC_PREFILL_STATS={root / 'profile.jsonl'}"] if profile else [], idle_timeout=5,
                                      warmups=0, repetitions=1)
            try:
                readings = itertools.chain([{"kernel": "test", "compaction": "20"}],
                    itertools.repeat({"kernel": "test", "compaction": "0" if host_changes else "20"}))
                with patch("tools.bench_ds41_prefill.host_settings", side_effect=readings):
                    run(args)
            finally:
                result = json.loads((args.out / "result.json").read_text())
                self.assertEqual(result["passed"], not host_changes and ready == 16 and (reuse or cached == 0))
                if host_changes:
                    self.assertFalse(result["host_settings_stable"])
                if profile:
                    evidence = result["profile_artifacts"][str(root / "profile.jsonl")]
                    self.assertEqual(evidence, {"sha256": hashlib.sha256(b"profile sample\n").hexdigest(),
                                                "bytes": len(b"profile sample\n"), "new_before_launch": True})
            return result

    def test_protocol_and_eof_shutdown(self):
        result = self.exercise()
        self.assertEqual(result["engine_exit_code"], 0)
        self.assertEqual(result["runs"][0]["processed_tokens"], 3)

    def test_profile_is_bound_to_completed_process_bytes(self):
        self.exercise(profile=True)

    def test_preexisting_profile_is_rejected_before_spawning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile.jsonl"; profile.write_text("old sample\n")
            config = root / "config.json"
            config.write_text(json.dumps({"exe": sys.executable, "args": ["--max-context", "16"]}))
            prompts = root / "prompts.json"
            prompts.write_text(json.dumps({"cases": [{"name": "small", "ids": [1, 2, 3], "tokens": 1}]}))
            args = argparse.Namespace(config=config, prompts=prompts, out=root / "out", cases=None,
                                      output_tokens=None, reuse=False,
                                      env=[f"MANTIC_PREFILL_STATS={profile}"], idle_timeout=5,
                                      warmups=0, repetitions=1)
            with patch("tools.bench_ds41_prefill.subprocess.Popen") as spawn:
                with self.assertRaisesRegex(ValueError, "must not exist"):
                    run(args)
                spawn.assert_not_called()
            self.assertEqual(profile.read_text(), "old sample\n")
            self.assertFalse(json.loads((args.out / "result.json").read_text())["passed"])

    def test_reused_tokens_are_not_prefill_work(self):
        result = self.exercise(cached=2, reuse=True)
        self.assertEqual(result["runs"][0]["processed_tokens"], 1)
        self.assertEqual(result["runs"][0]["prefill_tps"], 500)

    def test_wrong_capacity_is_failure(self):
        with self.assertRaises(RuntimeError):
            self.exercise(ready=32)

    def test_unexpected_reuse_is_failure(self):
        with self.assertRaises(RuntimeError):
            self.exercise(cached=1)

    def test_host_tuning_change_invalidates_completed_samples(self):
        with self.assertRaisesRegex(RuntimeError, "host settings changed"):
            self.exercise(host_changes=True)

    def test_trajectory_repeats_chain_and_verifies_reset_prefixes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "fake.py"
            engine.write_text('''import sys
print("READY 262144 stop", flush=True)
previous = []
for line in sys.stdin:
    if line.startswith("GEN "):
        ids = list(map(int, line.split()[-1].split(',')))
        cached = max(0, len(previous)-1) if previous and ids[:len(previous)-1] == previous[:-1] else 0
        count = int(line.split()[1])
        for _ in range(count):
            print("T 9", flush=True)
        print(f"DONE {count} {len(ids)} 2.0 1.0 length 0 0 {cached} 0 0 0", flush=True)
        previous = ids
    elif line.startswith("QUIT"):
        sys.stdin.read()
        break
''')
            config = root / "config.json"
            config.write_text(json.dumps({"exe": sys.executable, "args": [str(engine), "--max-context", "262144"]}))
            prompts = root / "prompts.json"
            prompts.write_text(json.dumps({"cases": [{"name": str(n), "ids": [5] * n} for n in (4, 6, 8, 10)]}))
            args = argparse.Namespace(config=config, prompts=prompts, out=root / "out", cases=None,
                                      output_tokens=None, reuse=False, env=[], idle_timeout=5,
                                      warmups=1, repetitions=2, scenario="cached-trajectory")
            run(args)
            result = json.loads((args.out / "result.json").read_text())
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["resets"]), 3)
            self.assertEqual([r["cached_tokens"] for r in result["runs"]], [0, 3, 5, 7] * 3)
            self.assertEqual([r["name"] for r in result["runs"]], ["4", "6", "8", "10"] * 3)
            self.assertTrue(all(r["requested_output_tokens"] == 1 for r in result["runs"]))
            args.scenario = "cached-response"
            args.output_tokens = 64
            args.out = root / "responses"
            run(args)
            result = json.loads((args.out / "result.json").read_text())
            self.assertTrue(result["passed"])
            self.assertEqual([r["cached_tokens"] for r in result["runs"]], [0, 3, 5, 7] * 3)
            self.assertTrue(all(r["output_tokens"] == 64 for r in result["runs"]))
            engine.write_text(engine.read_text().replace('count = int(line.split()[1])', 'count = 1'))
            args.out = root / "early-stop"
            with self.assertRaisesRegex(RuntimeError, "complete fixed output budget"):
                run(args)
            result = json.loads((args.out / "result.json").read_text())
            self.assertFalse(result['passed'])
            self.assertEqual(len(result['runs']), 1)
            failed = result['runs'][0]
            self.assertEqual(failed['output_ids'], [9])
            self.assertEqual(failed['requested_output_tokens'], 64)
            self.assertEqual(failed['expected_cached_tokens'], 0)
            self.assertNotIn('medians', result)

    def test_prefill_scenario_cannot_override_output_or_change_fixed_prefix(self):
        manifest = {"cases": [{"name": "a", "ids": [1, 2]}, {"name": "b", "ids": [1, 2, 3]}]}
        with self.assertRaises(ValueError):
            scenario_cases(manifest, 20, None, 2, "prefill-only")
        cases = scenario_cases(manifest, 20, None, None, "cached-trajectory")
        self.assertEqual([r for _, r in request_schedule(cases, 1, 2, "cached-trajectory")], [0, 0, 1, 1, 2, 2])
        manifest["cases"][1]["ids"][0] = 4
        with self.assertRaisesRegex(ValueError, "append"):
            scenario_cases(manifest, 20, None, None, "cached-trajectory")


if __name__ == "__main__":
    unittest.main()
