import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools import assess_ds41_prefill25 as gate
from tools.bench_ds41_prefill import ids_hash
from tools.test_calibrate_ds41_prefill import identity
from tools.calibrate_ds41_prefill import identity_id
from tools.ds41_calibration_evidence import native_calibration_evidence


class Prefill25Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.clock = 0
        self.approved_identity = {"binary_sha256": {"mantic": "a" * 64, "libmantic_igpu.so": "c" * 64}}
        self.approved_config = {"args": ["--max-context", "262144"], "env": {
            "MANTIC_PREFILL_EXECUTOR": "balanced", "MANTIC_RAM_THP": "1", "MANTIC_RAM_GB": "92"}}

    def assess(self, block):
        return gate.assess_block(block, baseline_identity=self.approved_identity, baseline_config=self.approved_config)

    def cohort(self, phase, label, index, gain):
        self.clock += 10
        folder = self.root / f"{self.clock}-{phase}-{label}-{index}"; folder.mkdir()
        cached = phase == "cached"
        cases = [(f"{kind}{n}", n, 0, kind, None) for n in (4096, 32768, 130560) for kind in ("code", "prose")]
        if cached:
            cases = [(f"turn{i}", n, (0, 19875, 21412, 32827)[i], "code", i)
                     for i, n in enumerate((19876, 21413, 32828, 34118))]
        scale = gain if label == "candidate" else 1
        rows = []
        schedule = [(c, rep) for rep in range(4) for c in cases] if cached else [(c, rep) for c in cases for rep in range(4)]
        for (name, n, reuse, workload, turn), rep in schedule:
            row = {"name": name, "prompt_tokens": n, "cached_tokens": reuse, "processed_tokens": n - reuse,
                   "requested_output_tokens": 1, "output_tokens": 1, "output_ids": [42], "output_sha256": ids_hash([42]),
                   "prompt_ids_sha256": "f" * 64, "prefill_ms": 1000 / scale, "prefill_tps": (n - reuse) * scale,
                   "ttft_s": 1 / scale, "wall_s": 1.1 / scale, "finish": "length", "workload": workload,
                   "sampling": {"temperature": 1, "top_p": 1, "top_k": 64, "seed": 1017, "spec": 1},
                   "repetition": rep, "warmup": rep == 0}
            if cached:
                row.update(trajectory_turn=turn, expected_cached_tokens=reuse)
            rows.append(row)
        env = dict(self.approved_config["env"])
        if not cached: env["MANTIC_NO_REUSE"] = "1"
        if label == "candidate": env["MANTIC_PREFILL_EXECUTOR"] = "balanced-v2"
        binary = "a" * 64 if label == "baseline" else "b" * 64
        runtime = identity(); runtime.update(engine_sha256=binary, hip_sha256="c" * 64)
        data = {"passed": True, "engine_exit_code": 0, "context": 262144, "ready": "READY 262144 stop",
                "config": {"exe": "/bin/mantic", "args": ["--max-context", "262144"], "env": {}},
                "environment_overrides": env, "binary_sha256": {"/bin/mantic": binary, "/bin/libmantic_igpu.so": "c" * 64},
                "prompt_manifest_sha256": "d" * 64, "scenario": "cached-trajectory" if cached else "prefill-only",
                "reuse": cached, "warmups": 1, "repetitions": 3, "started_at": self.clock, "finished_at": self.clock + 1,
                "host_settings": {"compaction": "0"}, "host_settings_stable": True, "runs": rows,
                "trajectory_reset_ids": [0], "resets": [{"repetition": i, "cached_tokens": 0, "prompt_ids_sha256": ids_hash([0])} for i in range(4)]}
        data.update(calibration_identity=runtime, hugepages_ready_kb=50000000, hugepages_finished_kb=50000000)
        (folder / "result.json").write_text(json.dumps(data))
        return str(folder)

    def block(self, reverse=False, fresh=1.25, cached=1.25):
        block = {}
        for phase, gain in (("fresh", fresh), ("cached", cached)):
            block[phase] = {"baseline": [], "candidate": []}
            order = ["candidate", "baseline", "baseline", "candidate"] if reverse else ["baseline", "candidate", "candidate", "baseline"]
            for i, label in enumerate(order):
                block[phase][label].append(self.cohort(phase, label, i, gain))
        return block

    def edit(self, path, fn):
        p = Path(path) / "result.json"; data = json.loads(p.read_text()); fn(data); p.write_text(json.dumps(data))

    def test_both_objectives_and_independent_counterbalance_required(self):
        first = self.assess(self.block())
        second = self.assess(self.block(reverse=True))
        self.assertTrue(gate.confirmed(first, second)["passed"])
        self.assertFalse(self.assess(self.block(cached=1.24))["passed"])
        self.assertFalse(self.assess(self.block(fresh=1.24))["passed"])
        with self.assertRaisesRegex(ValueError, "independent"):
            gate.confirmed(first, first)
        with self.assertRaisesRegex(ValueError, "starting cohort"):
            gate.confirmed(first, self.assess(self.block()))

    def calibrated_block(self):
        block = self.block()
        startup = 'glm executor setup: balanced-v2 rows=512 host=1.0 MiB hip=1.0 MiB 1.0 ms calibration=accepted pairs=2\n'
        for phase in block.values():
            for folder in phase['candidate']:
                def calibrate(data):
                    token = identity_id(data['calibration_identity'])
                    artifact = {'schema': 1, 'identity': data['calibration_identity'], 'identity_id': token,
                                'pairs': [{'gu_type': kind, 'down_type': kind, 'validated_rows': 512,
                                           'samples': 2, 'hip_row_ms': .1, 'hip_expert_ms': 0,
                                           'input_bytes_per_ms': 1000, 'output_bytes_per_ms': 1000}
                                          for kind in (29, 16)]}
                    source = Path(folder) / 'calibration.json'
                    raw = json.dumps(artifact)
                    source.write_text(raw)
                    data['environment_overrides'].update(MANTIC_PREFILL_EXECUTOR_CALIBRATION='/private/native.table',
                                                        MANTIC_PREFILL_EXECUTOR_CALIBRATION_ID=token)
                    data['calibration'] = {'accepted': True, 'pairs': 2, 'identity_id': token,
                                           'source': str(source), 'source_sha256': hashlib.sha256(raw.encode()).hexdigest()}
                    data['calibration_native'] = native_calibration_evidence(data['calibration'], stderr=startup)
                self.edit(folder, calibrate)
                (Path(folder) / 'engine.log').write_text(startup)
        return block

    def test_calibrated_results_bind_native_acceptance_to_engine_log(self):
        block = self.calibrated_block()
        report = self.assess(block)
        self.assertTrue(report['passed'])
        for phase in block.values():
            for folder in phase['candidate']:
                self.assertIn(str(Path(folder) / 'engine.log'), report['input_sha256'])
        for mutate in (lambda d: d.pop('calibration_native'),
                       lambda d: d['calibration_native'].update(expected_pairs=1)):
            block = self.calibrated_block()
            self.edit(block['fresh']['candidate'][0], mutate)
            with self.assertRaisesRegex(ValueError, 'native calibration'):
                self.assess(block)
        block = self.calibrated_block()
        log = Path(block['fresh']['candidate'][0]) / 'engine.log'
        log.write_text(log.read_text().replace('pairs=2', 'pairs=1'))
        with self.assertRaisesRegex(ValueError, 'native calibration'):
            self.assess(block)
        log.unlink()
        with self.assertRaisesRegex(ValueError, 'native calibration'):
            self.assess(block)

    def test_aa_drift_above_five_percent_invalidates_whole_block(self):
        block = self.block(fresh=2, cached=2)
        self.edit(block["fresh"]["baseline"][1], lambda d: [r.update(ttft_s=r["ttft_s"] * 1.06, wall_s=r["wall_s"] * 1.06) for r in d["runs"]])
        report = self.assess(block)
        self.assertFalse(report["valid_comparison"])
        self.assertEqual(report["status"], "aa_drift_rejected")

    def test_repeated_two_percent_regression_rejects_large_geomean_win(self):
        blocks = [self.block(fresh=2, cached=2), self.block(reverse=True, fresh=2, cached=2)]
        for block in blocks:
            for folder in block["cached"]["candidate"]:
                def change(d):
                    for r in d["runs"]:
                        if r["name"] == "turn3":
                            r.update(ttft_s=1 / .97, wall_s=1.1 / .97)
                self.edit(folder, change)
        report = gate.confirmed(*(self.assess(b) for b in blocks))
        self.assertFalse(report["passed"])
        self.assertTrue(report["regressions"])

    def test_cache_trajectory_order_and_counts_cannot_be_forged(self):
        for mutation in (lambda d: d.update(resets=[]),
                         lambda d: d["runs"].sort(key=lambda r: r["name"]),
                         lambda d: d["runs"][1].update(cached_tokens=0)):
            block = self.block()
            self.edit(block["cached"]["candidate"][0], mutation)
            with self.assertRaises(ValueError):
                self.assess(block)

    def test_sampling_instrumentation_and_overlap_rejected(self):
        for mutation in (lambda d: d["environment_overrides"].update(MANTIC_PREFILL_STATS="0"),
                         lambda d: d["runs"][0]["sampling"].update(seed=7),
                         lambda d: d.update(started_at=0, finished_at=10000)):
            block = self.block()
            self.edit(block["fresh"]["candidate"][0], mutation)
            with self.assertRaises(ValueError):
                self.assess(block)

    def test_runtime_binding_cross_phase_and_huge_page_fallback(self):
        mutations = [lambda d: d.update(calibration_identity=None),
                     lambda d: d["calibration_identity"].update(model_id="e" * 64),
                     lambda d: d["calibration_identity"].update(cuda_driver="changed"),
                     lambda d: d["environment_overrides"].update(MANTIC_DS41_ENGRAM_IO="coordinated"),
                     lambda d: d.update(hugepages_ready_kb=100000, hugepages_finished_kb=100000)]
        for mutation in mutations:
            block = self.block()
            for path in block["cached"]["candidate"]:
                self.edit(path, mutation)
            with self.assertRaises(ValueError):
                self.assess(block)

    def test_approved_baseline_cannot_be_replaced(self):
        block = self.block()
        with self.assertRaisesRegex(ValueError, "approved baseline"):
            gate.assess_block(block)
        wrong = copy.deepcopy(self.approved_identity)
        wrong["binary_sha256"]["mantic"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "approved deployment binary"):
            gate.assess_block(block, baseline_identity=wrong, baseline_config=self.approved_config)

    def test_join_cut_is_allowed_but_must_match_across_candidate_phases(self):
        block = self.block()
        for phase in block.values():
            for path in phase["candidate"]:
                self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_DS41_PREFILL_JOIN_CUT="1"))
        self.assertTrue(self.assess(block)["passed"])
        for path in block["cached"]["candidate"]:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_DS41_PREFILL_JOIN_CUT="0"))
        with self.assertRaisesRegex(ValueError, "fresh/cached cohort"):
            self.assess(block)

    def test_trim_and_mutex_wait_are_one_candidate_configuration(self):
        for control, value in (("MANTIC_DS41_PREFILL_TRIM_TAIL", "1"),
                               ("MANTIC_PREFILL_IGPU_WAIT_US", "2000")):
            block = self.block()
            for phase in block.values():
                for path in phase["candidate"]:
                    self.edit(path, lambda d: d["environment_overrides"].update({control: value}))
            self.assertTrue(self.assess(block)["passed"])
            for path in block["cached"]["candidate"]:
                self.edit(path, lambda d: d["environment_overrides"].update({control: "0"}))
            with self.assertRaisesRegex(ValueError, "fresh/cached cohort"):
                self.assess(block)

    def test_matched_low_or_zero_huge_page_backing_is_valid(self):
        for backing in (0, 6 * 1024 * 1024):
            blocks = [self.block(), self.block(reverse=True)]
            for block in blocks:
                for phase in block.values():
                    for cohort in phase.values():
                        for path in cohort:
                            self.edit(path, lambda d: d.update(
                                hugepages_ready_kb=backing, hugepages_finished_kb=backing + 1024))
            self.assertTrue(gate.confirmed(*(self.assess(b) for b in blocks))["passed"])

    def test_extra_lengths_cannot_inflate_fresh_objective(self):
        block = self.block(fresh=1.20, cached=1.25)
        for label, paths in block["fresh"].items():
            for path in paths:
                def extra(d):
                    rows = copy.deepcopy([r for r in d["runs"] if r["name"] == "code4096"])
                    speed = 100 if label == "candidate" else 1
                    for r in rows:
                        r.update(name="code8192", prompt_tokens=8192, processed_tokens=8192,
                                 prefill_ms=1000 / speed, prefill_tps=8192 * speed,
                                 ttft_s=1 / speed, wall_s=1.1 / speed)
                    d["runs"].extend(rows)
                self.edit(path, extra)
        result = self.assess(block)
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["phases"]["fresh"]["speed_ratio"], 1.20)


if __name__ == "__main__":
    unittest.main()
