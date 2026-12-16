import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tools import compare_ds41_prefill as compare
from tools.bench_ds41_prefill import ids_hash


class ComparisonContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, name, case="pp4096", prefill=1000, output=512, warmups=1, repetitions=5):
        folder = self.root / name
        folder.mkdir()
        exe = "/baseline/mantic" if name.startswith("b") else "/candidate/mantic"
        lib = str(Path(exe).parent / "libmantic_igpu.so")
        data = {"passed": True, "engine_exit_code": 0, "started_at": 100, "finished_at": 200,
                "host_settings": {"kernel": "fixture", "/proc/sys/vm/compaction_proactiveness": "20"},
                "host_settings_stable": True,
                "context": 262144, "config": {"exe": exe, "args": ["--max-context", "262144"], "env": {}},
                "ready": "READY 262144 stop", "reuse": False, "warmups": warmups, "repetitions": repetitions,
                "binary_sha256": {exe: ("a" if name.startswith("b") else "b") * 64, lib: "c" * 64},
                "prompt_manifest_sha256": "d" * 64, "environment_overrides": {"MANTIC_NO_REUSE": "1"},
                "runs": []}
        for i in range(warmups + repetitions):
            ms = prefill * (10 if i < warmups else 1 + (i - warmups - (repetitions - 1) / 2) / 100)
            ids = [10] * output
            data["runs"].append({"name": case, "repetition": i, "warmup": i < warmups,
                                 "prompt_tokens": 4096, "cached_tokens": 0, "processed_tokens": 4096,
                                 "requested_output_tokens": 512, "output_tokens": output, "output_ids": ids,
                                 "output_sha256": ids_hash(ids), "prompt_ids_sha256": "e" * 64,
                                 "prefill_ms": ms, "decode_ms": 12800, "prefill_tps": 4096000 / ms,
                                 "decode_tps": 1000 * output / 12800, "ttft_s": 1.1, "wall_s": 25,
                                 "finish": "length" if output == 512 else "stop",
                                 "drafts_accepted": 200, "drafts_offered": 300})
        (folder / "result.json").write_text(json.dumps(data))
        return folder

    def edit(self, folder, fn):
        path = folder / "result.json"
        data = json.loads(path.read_text())
        fn(data)
        path.write_text(json.dumps(data))

    def test_time_reduction_medians_ranges_and_separate_warmup(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        report = compare.compare([b], [c])
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["geometric_mean_prefill_time_reduction"], .06)
        case = report["cases"]["pp4096"]
        measured = case["baseline"]["measured"]
        self.assertEqual(measured["metrics"]["prefill_ms"], {"count": 5, "median": 1000., "min": 980., "max": 1020.})
        self.assertEqual(case["baseline"]["first_warmup_per_process"][0]["metrics"]["prefill_ms"]["median"], 10000)
        self.assertEqual(measured["draft_acceptance_weighted"], 2 / 3)
        self.assertIsNone(report["sources"]["baseline"][0]["telemetry"]["nvidia"])
        json.dumps(report, allow_nan=False)

    def test_geometric_mean_is_equal_weight_per_case(self):
        b1, c1 = self.fixture("b1"), self.fixture("c1", prefill=900)
        b2, c2 = self.fixture("b2", "pp32768", prefill=8000), self.fixture("c2", "pp32768", prefill=7600)
        result = compare.compare([b2, b1], [c1, c2])
        self.assertAlmostEqual(result["geometric_mean_prefill_time_reduction"], 1 - math.sqrt(.9 * .95))
        self.assertTrue(result["passed"])

    def test_time_reduction_gate_is_not_throughput_speedup(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=1000 / 1.05)
        r = compare.compare([b], [c])
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "prefill_speed_gate_failed")

    def test_explicit_prefill_first_tradeoff_does_not_weaken_default_gate(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=700)
        def slower_decode(d):
            for row in d["runs"]:
                row["decode_ms"] /= .975
                row["decode_tps"] *= .975
        self.edit(c, slower_decode)
        self.assertFalse(compare.compare([b], [c])["passed"])
        self.assertTrue(compare.compare([b], [c], minimum_prefill_reduction=.25,
                                        decode_regression_limit=.05)["passed"])
        self.assertFalse(compare.compare([b], [c], minimum_prefill_reduction=.35,
                                         decode_regression_limit=.05)["passed"])
        for bad in (-1, 1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compare.compare([b], [c], decode_regression_limit=bad)

    def test_regression_flags_require_repeat_not_reproducibility(self):
        b1, c1 = self.fixture("b1"), self.fixture("c1", prefill=800)
        b2, c2 = self.fixture("b2", "pp32768"), self.fixture("c2", "pp32768", prefill=1030)
        def slow(d):
            for row in d["runs"]:
                row.update(ttft_s=1.2, decode_ms=14000, decode_tps=512000 / 14000)
        self.edit(c2, slow)
        r = compare.compare([b1, b2], [c1, c2])
        self.assertTrue(r["prefill_speed_gate_passed"])
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "requires_repeat")
        self.assertEqual({x["metric"] for x in r["repeat_required"]}, {"decode_tps", "prefill_ms", "ttft_s"})
        self.assertTrue(all(x["status"] == "requires_independent_repeat" for x in r["repeat_required"]))

    def test_early_eos_and_no_drafts_are_reported(self):
        b, c = self.fixture("b", output=123), self.fixture("c", prefill=940, output=123)
        for folder in (b, c):
            self.edit(folder, lambda d: [r.update(drafts_accepted=0, drafts_offered=0) for r in d["runs"]])
        r = compare.compare([b], [c])
        m = r["cases"]["pp4096"]["candidate"]["measured"]
        self.assertTrue(r["passed"])
        self.assertEqual(m["output_counts"], [123] * 5)
        self.assertEqual(m["eos_runs"], 5)
        self.assertEqual(m["finish_counts"], {"stop": 5})
        self.assertIsNone(m["draft_acceptance_weighted"])

    def test_exact_256k_total_budget_and_repetition_balance(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        for folder in (b, c):
            self.edit(folder, lambda d: [r.update(prompt_tokens=261624, processed_tokens=261624,
                                                  prefill_tps=261624000 / r["prefill_ms"]) for r in d["runs"]])
        self.assertTrue(compare.compare([b], [c])["passed"])
        self.edit(c, lambda d: [r.update(prompt_tokens=261625, processed_tokens=261625,
                                        prefill_tps=261625000 / r["prefill_ms"]) for r in d["runs"]])
        with self.assertRaisesRegex(ValueError, "exceed capacity"):
            compare.compare([b], [c])
        b2, c2 = self.fixture("b2"), self.fixture("c2", repetitions=6)
        with self.assertRaisesRegex(ValueError, "repetition counts differ"):
            compare.compare([b2], [c2])

    def test_real_telemetry_formats_and_event_deltas(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        rows = [{"memory.current": str(1000 + i * 500), "process_memory": {"VmRSS": f"{5 + i} kB", "VmHWM": "8 kB"},
                 "memory.events": f"max {20 + i}\noom 0\noom_kill 0",
                 "/sys/class/drm/card0/device/gpu_busy_percent": i * 80} for i in range(2)]
        (c / "resources.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (c / "nvidia.csv").write_text("timestamp, index, utilization.gpu [%], memory.used [MiB], clocks.current.sm [MHz], pcie.link.gen.current, pcie.link.width.current\n"
                                      "date, 0, 20 %, 500 MiB, 1200 MHz, 4, 4\n"
                                      "date, 0, 80 %, 1000 MiB, 1800 MHz, 4, 4\n")
        r = compare.compare([b], [c])["sources"]["candidate"][0]["telemetry"]
        self.assertEqual(r["resources"]["peak_cgroup_bytes"], 1500)
        self.assertEqual(r["resources"]["peak_rss_bytes"], 6144)
        self.assertEqual(r["resources"]["memory_events_delta"], {"max": 1, "oom": 0, "oom_kill": 0})
        self.assertEqual(r["nvidia"]["0"]["sm_MHz"]["median"], 1500)
        self.assertEqual(r["nvidia"]["0"]["utilization_percent"]["median"], 50)

    def test_malformed_telemetry_fails_and_unsupported_fields_remain_missing(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        (c / "nvidia.csv").write_text("timestamp, index, clocks.current.sm [MHz]\ndate, 0, [N/A]\n")
        r = compare.compare([b], [c])
        self.assertEqual(r["sources"]["candidate"][0]["telemetry"]["nvidia"], {})
        (c / "resources.jsonl").write_text("\n".join(json.dumps({"memory.events": f"oom {n}"}) for n in [1, 0]))
        with self.assertRaisesRegex(ValueError, "counters reset"):
            compare.compare([b], [c])

    def test_decode_intervals_can_be_compared_with_legacy_reports(self):
        old, new = self.fixture("old"), self.fixture("new", prefill=930)

        def intervals(data):
            for row in data["runs"]:
                n = row["output_tokens"] - 1
                row.update(decoded_intervals=n, decode_tps=1000 * n / row["decode_ms"])

        self.edit(new, intervals)
        self.assertTrue(compare.compare([old], [new])["passed"])
        self.edit(new, lambda data: data["runs"][0].update(decoded_intervals=512))
        with self.assertRaisesRegex(ValueError, "interval accounting"):
            compare.compare([old], [new])

    def test_invalid_completion_counts_hashes_and_metrics_fail(self):
        mutations = [lambda d: d.update(passed=False), lambda d: d.update(error="error"),
                     lambda d: d.pop("finished_at"), lambda d: d.update(engine_exit_code=-9),
                     lambda d: d.update(warmups=0), lambda d: d.update(repetitions=4),
                     lambda d: d["runs"].pop(), lambda d: d["runs"].append(copy.deepcopy(d["runs"][0])),
                     lambda d: d["runs"][0].update(cached_tokens=1), lambda d: d.update(reuse=True),
                     lambda d: d["runs"][0].update(requested_output_tokens=32),
                     lambda d: d["runs"][0].update(output_sha256="f" * 64),
                     lambda d: d["runs"][0].update(finish="cancel"),
                     lambda d: d["runs"][0].update(prefill_tps=0),
                     lambda d: d["runs"][0].update(prefill_ms=float("nan")),
                     lambda d: d["runs"][0].update(decode_tps=12345),
                     lambda d: d.update(context=131072), lambda d: d.update(ready="READY 131072 stop"),
                     lambda d: d["runs"][0].update(drafts_accepted=301)]
        b = self.fixture("b")
        for i, change in enumerate(mutations):
            with self.subTest(i=i):
                c = self.fixture("c" + str(i), prefill=940)
                self.edit(c, change)
                with self.assertRaises((ValueError, KeyError)):
                    compare.compare([b], [c])

    def test_cohort_and_fixture_mismatch_fail(self):
        b1, b2, c = self.fixture("b1"), self.fixture("b2", "other"), self.fixture("c", prefill=940)
        with self.assertRaisesRegex(ValueError, "case matrices"):
            compare.compare([b1, b2], [c])
        self.edit(c, lambda d: [r.update(prompt_ids_sha256="f" * 64) for r in d["runs"]])
        with self.assertRaisesRegex(ValueError, "fixture differs"):
            compare.compare([b1], [c])
        with self.assertRaisesRegex(ValueError, "duplicate benchmark"):
            compare.compare([b1], [b1])

    def test_binary_library_and_configuration_changes_fail_within_cohort(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        for i, change in enumerate((lambda d: d["binary_sha256"].update({"/baseline/mantic": "f" * 64}),
                                    lambda d: d["binary_sha256"].update({"/baseline/libmantic_igpu.so": "f" * 64}),
                                    lambda d: d["environment_overrides"].update(MANTIC_CPU_LANE="0"))):
            with self.subTest(i=i):
                b2 = self.fixture("bextra" + str(i), "other")
                self.edit(b2, change)
                with self.assertRaisesRegex(ValueError, "within baseline cohort"):
                    compare.compare([b, b2], [c])

    def test_mutated_input_is_rejected(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        original = compare.summarize_runs
        changed = False
        def mutate(rows):
            nonlocal changed
            if not changed:
                path = b / "result.json"
                path.write_text(path.read_text() + " ")
                changed = True
            return original(rows)
        with mock.patch.object(compare, "summarize_runs", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "input changed"):
                compare.compare([b], [c])

    def frozen_reference(self, folder):
        manifest = self.root / "rollback/reference/manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"files": {"strata": "a" * 64, "libabyss_igpu.so": "c" * 64}}))
        def change(data):
            data["config"]["reference_namespace"] = "strata"
            exe = data["config"]["exe"]
            data["binary_sha256"] = {exe: "a" * 64, str(Path(exe).parent / "libabyss_igpu.so"): "c" * 64}
        self.edit(folder, change)
        return mock.patch.object(compare, "__file__", str(self.root / "tools/compare.py"))

    def test_frozen_reference_uses_original_library_identity(self):
        baseline, candidate = self.fixture("b"), self.fixture("c", prefill=940)
        with self.frozen_reference(baseline):
            self.assertTrue(compare.compare([baseline], [candidate])["passed"])
            def tamper(data):
                data["binary_sha256"]["/baseline/libabyss_igpu.so"] = "f" * 64
            self.edit(baseline, tamper)
            with self.assertRaisesRegex(ValueError, "not the frozen Abyss checkpoint"):
                compare.compare([baseline], [candidate])

    def test_frozen_reference_cannot_be_candidate(self):
        baseline, candidate = self.fixture("b"), self.fixture("c", prefill=940)
        with self.frozen_reference(candidate):
            with self.assertRaisesRegex(ValueError, "only the baseline"):
                compare.compare([baseline], [candidate])

    def test_rewrite_parity_has_no_gain_target_but_keeps_regression_gates(self):
        baseline, candidate = self.fixture("b"), self.fixture("c", prefill=1001)
        self.assertFalse(compare.compare([baseline], [candidate])["passed"])
        self.assertTrue(compare.compare([baseline], [candidate], parity_only=True)["passed"])
        self.edit(candidate, lambda data: [row.update(wall_s=26) for row in data["runs"]])
        result = compare.compare([baseline], [candidate], parity_only=True)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "requires_repeat")
        self.assertIn("wall_s", {row["metric"] for row in result["repeat_required"]})

    def test_rewrite_parity_rejects_shorter_generations(self):
        baseline, candidate = self.fixture("b"), self.fixture("c", output=32)
        with self.assertRaisesRegex(ValueError, "complete fixed output budget"):
            compare.compare([baseline], [candidate], parity_only=True)

    def test_rewrite_parity_rejects_unmatched_configuration(self):
        baseline, candidate = self.fixture("b"), self.fixture("c", prefill=1000)
        self.edit(candidate, lambda data: data["environment_overrides"].update(MANTIC_CPU_LANE="0"))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            compare.compare([baseline], [candidate], parity_only=True)

    def test_cli_reports_failure_and_preserves_existing_report(self):
        b, c = self.fixture("b"), self.fixture("c", prefill=940)
        out = self.root / "report.json"
        argv = ["compare", "--baseline", str(b), "--candidate", str(c), "--out", str(out)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare.main(), 0)
        saved = out.read_bytes()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                compare.main()
        self.assertEqual(saved, out.read_bytes())
        out.unlink()
        self.edit(c, lambda d: d.update(passed=False))
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare.main(), 1)
        self.assertEqual(json.loads(out.read_text())["status"], "invalid_inputs")


if __name__ == "__main__":
    unittest.main()
