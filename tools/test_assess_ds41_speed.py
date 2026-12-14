import json
import shutil
from pathlib import Path
import tempfile
import unittest

from tools import assess_ds41_speed as gate
from tools import test_compare_ds41_prefill as fixtures


class SpeedGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.counter = 0

    def edit(self, folder, fn):
        fixtures.ComparisonContracts.edit(self, folder, fn)

    def cohorts(self, prefix="", prefill_ratio=1, decode_ratio=1):
        sides = [[], []]
        order = ((1, "c"), (0, "b")) if prefix else ((0, "b"), (1, "c"))
        for side, label in order:
            for length in sorted(gate.PRIMARY_LENGTHS):
                for workload in ("code", "prose"):
                    name = f"{label}{prefix}-{workload}{length}"
                    path = fixtures.ComparisonContracts.fixture(self, name, case=f"{workload}{length}",
                                                                prefill=1000 / (prefill_ratio if side else 1))
                    self.counter += 1
                    def change(d):
                        d["started_at"], d["finished_at"] = self.counter * 300, self.counter * 300 + 100
                        for r in d["runs"]:
                            r.update(prompt_tokens=length, processed_tokens=length,
                                     prefill_tps=1000 * length / r["prefill_ms"], workload=workload,
                                     sampling={"temperature": 1, "top_p": 1, "top_k": 64, "seed": 1017, "spec": 1})
                            if side:
                                r["decode_ms"] /= decode_ratio
                                r["decode_tps"] *= decode_ratio
                    self.edit(path, change)
                    sides[side].append(path)
        return sides

    def test_speed_is_throughput_not_time_reduction(self):
        report = gate.assess(*self.cohorts(prefill_ratio=1.15))
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["geometric_mean_speed_ratios"]["prefill_tps"], 1.15)

    def test_decode_can_satisfy_target(self):
        self.assertTrue(gate.assess(*self.cohorts(decode_ratio=1.16))["passed"])

    def test_both_phases_goal_cannot_pass_with_one_phase(self):
        self.assertFalse(gate.assess(*self.cohorts(decode_ratio=1.2), require_both=True)["passed"])
        self.assertTrue(gate.assess(*self.cohorts(prefix="both", prefill_ratio=1.2, decode_ratio=1.2), require_both=True)["passed"])

    def test_unknown_executor_rejected(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_EXECUTOR="typo"))
        with self.assertRaisesRegex(ValueError, "unknown executor"):
            gate.assess(b, c)

    def test_join_cut_is_an_explicit_boolean_experiment(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for value in ("0", "1"):
            for path in c:
                self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_DS41_PREFILL_JOIN_CUT=value))
            self.assertTrue(gate.assess(b, c)["passed"])
        for value in ("", "true", "2", 1, True, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid boolean control"):
                gate.validate_controls({"MANTIC_DS41_PREFILL_JOIN_CUT": value})

    def test_tail_trim_is_an_explicit_boolean_experiment(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for value in ("0", "1"):
            for path in c:
                self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_DS41_PREFILL_TRIM_TAIL=value))
            self.assertTrue(gate.assess(b, c)["passed"])
        for value in ("", "true", "2", 1, True, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid boolean control"):
                gate.validate_controls({"MANTIC_DS41_PREFILL_TRIM_TAIL": value})

    def test_hip_mutex_wait_is_bounded_and_declared(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_IGPU_WAIT_US="2000"))
        self.assertTrue(gate.assess(b, c)["passed"])
        for value in ("0", "1", "2000"):
            gate.validate_controls({"MANTIC_PREFILL_IGPU_WAIT_US": value})
        for value in ("-1", "2001", "1.5", "", "nan", "２０００", 2000, True, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid HIP mutex wait limit"):
                gate.validate_controls({"MANTIC_PREFILL_IGPU_WAIT_US": value})

    def test_refusal_diagnostics_cannot_qualify_speed(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for value in ("0", "1"):
            for path in c:
                self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_IGPU_ROWS_REFUSAL_STATS=value))
            with self.assertRaisesRegex(ValueError, "instrumented"):
                gate.assess(b, c)

    def test_regression_rejects_other_phase_win(self):
        report = gate.assess(*self.cohorts(prefill_ratio=1.5, decode_ratio=.94))
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["regressions"]), 6)

    def test_ram_allocation_policy_is_a_declared_control(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in b:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_RAM_THP="0"))
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_RAM_THP="1"))
        self.assertTrue(gate.assess(b, c)["passed"])

    def test_executor_token_limit_is_declared_and_validated(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_EXECUTOR_MAX_TOKENS="32768"))
        self.assertTrue(gate.assess(b, c)["passed"])
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_EXECUTOR_MAX_TOKENS="-1"))
        with self.assertRaisesRegex(ValueError, "invalid executor token limit"):
            gate.assess(b, c)

    def test_executor_cooldown_limit_is_declared_and_validated(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS="20000"))
        self.assertTrue(gate.assess(b, c)["passed"])
        for value in ("-1", "3600001", "nan", "", 20000):
            for path in c:
                self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS=value))
            with self.assertRaisesRegex(ValueError, "invalid executor cooldown time limit"):
                gate.assess(b, c)

    def test_fixed_output_and_sampling_required(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        self.edit(c[0], lambda d: [r["sampling"].update(temperature=0) for r in d["runs"]])
        with self.assertRaisesRegex(ValueError, "sampling changed"):
            gate.assess(b, c)

    def test_early_eos_cannot_qualify_as_fixed_length_decode(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        def shorten(d):
            for r in d["runs"]:
                r["output_ids"].pop()
                r.update(output_tokens=511, finish="stop", decode_tps=511000 / r["decode_ms"],
                         output_sha256=fixtures.ids_hash(r["output_ids"]))
        self.edit(c[0], shorten)
        with self.assertRaisesRegex(ValueError, "complete fixed output"):
            gate.assess(b, c)

    def test_missing_workload_and_length_rejected(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        with self.assertRaisesRegex(ValueError, "4K, 32K"):
            gate.assess(b[:-2], c[:-2])
        with self.assertRaisesRegex(ValueError, "code and prose"):
            gate.assess(b[::2], c[::2])

    def test_changed_model_setting_rejected(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_DEFER="1"))
        with self.assertRaisesRegex(ValueError, "contract changed"):
            gate.assess(b, c)

    def test_instrumentation_rejected(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_STATS="/tmp/stats"))
        with self.assertRaisesRegex(ValueError, "instrumented"):
            gate.assess(b, c)
        for path in c:
            self.edit(path, lambda d: d["environment_overrides"].update(MANTIC_PREFILL_STATS="0"))
        with self.assertRaisesRegex(ValueError, "instrumented"):
            gate.assess(b, c)

    def test_host_controls_must_match_and_remain_stable(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["host_settings"].update({gate.COMPACTION_CONTROL: "0"}))
        with self.assertRaisesRegex(ValueError, "host settings differ"):
            gate.assess(b, c)
        for path in c:
            self.edit(path, lambda d: d.update(host_settings_stable=False))
        with self.assertRaisesRegex(ValueError, "unstable host"):
            gate.assess(b, c)

    def test_qualification_requires_host_provenance(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        for path in b + c:
            self.edit(path, lambda d: d.pop("host_settings"))
        with self.assertRaisesRegex(ValueError, "explicit host settings"):
            gate.assess(b, c)

    def test_explicit_compaction_experiment_keeps_speed_gates(self):
        b, c = self.cohorts(prefill_ratio=1.2, decode_ratio=1.2)
        for path in c:
            self.edit(path, lambda d: d["host_settings"].update({gate.COMPACTION_CONTROL: "0"}))
        report = gate.assess(b, c, require_both=True, compaction_control=True)
        self.assertTrue(report["passed"])
        self.assertTrue(report["compaction_control"])
        self.assertIn("Combined engine", report["scope"])
        # A declared host optimization cannot excuse a regression or bypass
        # the requirement to improve both phases.
        for path in c:
            self.edit(path, lambda d: [r.update(decode_ms=r["decode_ms"] * 1.3,
                                              decode_tps=r["decode_tps"] / 1.3) for r in d["runs"]])
        self.assertFalse(gate.assess(b, c, require_both=True, compaction_control=True)["passed"])

    def test_declared_compaction_values_are_pinned(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        with self.assertRaisesRegex(ValueError, "baseline 20 and candidate 0"):
            gate.assess(b, c, compaction_control=True)
        for path in c:
            self.edit(path, lambda d: d["host_settings"].update({gate.COMPACTION_CONTROL: "0"}, kernel="different"))
        with self.assertRaisesRegex(ValueError, "host settings differ"):
            gate.assess(b, c, compaction_control=True)

    def test_equal_weight_per_workload_despite_extra_code_cases(self):
        b, c = self.cohorts(prefill_ratio=1.21)
        # Prose has no improvement, code improves by 21 percent. Duplicating a
        # code fixture must not turn this into a 15 percent overall claim.
        for path in c:
            if "prose" in path.name:
                self.edit(path, lambda d: [r.update(prefill_ms=1000, prefill_tps=r["prompt_tokens"])
                                          for r in d["runs"]])
        for paths in (b, c):
            copy = self.root / (paths[0].name + "-extra")
            shutil.copytree(paths[0], copy)
            self.counter += 1
            def change(d):
                d.update(started_at=self.counter * 300, finished_at=self.counter * 300 + 100)
                for r in d["runs"]:
                    r["name"] += "-extra"
            self.edit(copy, change)
            paths.append(copy)
        report = gate.assess(b, c)
        self.assertAlmostEqual(report["geometric_mean_speed_ratios"]["prefill_tps"], 1.1)
        self.assertFalse(report["passed"])

    def test_confirmation_cannot_reuse_initial_cohorts(self):
        first = gate.assess(*self.cohorts(prefill_ratio=1.2))
        with self.assertRaisesRegex(ValueError, "independent"):
            gate.confirmed(first, first)
        second = gate.assess(*self.cohorts(prefix="repeat", prefill_ratio=1.2))
        self.assertTrue(gate.confirmed(first, second)["passed"])

    def test_confirmation_must_improve_same_phase(self):
        first = gate.assess(*self.cohorts(prefill_ratio=1.2))
        second = gate.assess(*self.cohorts(prefix="repeat", decode_ratio=1.2))
        self.assertFalse(gate.confirmed(first, second)["passed"])

    def test_confirmation_cannot_change_host_tuning(self):
        first = gate.assess(*self.cohorts(prefill_ratio=1.2))
        b, c = self.cohorts(prefix="repeat", prefill_ratio=1.2)
        for path in b + c:
            self.edit(path, lambda d: d["host_settings"].update({gate.COMPACTION_CONTROL: "0"}))
        second = gate.assess(b, c)
        with self.assertRaisesRegex(ValueError, "confirmation changed host"):
            gate.confirmed(first, second)

    def test_overlapping_processes_rejected(self):
        b, c = self.cohorts(prefill_ratio=1.2)
        self.edit(c[0], lambda d: d.update(started_at=300, finished_at=400))
        with self.assertRaisesRegex(ValueError, "overlap"):
            gate.assess(b, c)


if __name__ == "__main__":
    unittest.main()
