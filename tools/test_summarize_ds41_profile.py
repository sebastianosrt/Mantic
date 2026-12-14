import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools import summarize_ds41_profile as summary


class ProfileContracts(unittest.TestCase):
    def test_cuda_costs_keep_kernel_residency_and_shape_separate(self):
        rows = self.rows()
        sample = {"kind": "executor_cuda_observation", "request": 1, "device": 0,
                  "layer": 1, "position": 0, "gu_type": 29, "down_type": 16,
                  "kernel": 1, "location": 1, "rows": 4, "experts": 1,
                  "shape": [1, 0, 0, 0, 0, 0, 0], "stream_ms": .2}
        rows.extend([sample, dict(sample), dict(sample, kernel=2), dict(sample, location=2),
                     dict(sample, rows=3), dict(sample, request=2, stream_ms=999)])
        report = summary.summarize(self.write(rows))
        costs = report["executor_cuda_costs"]
        self.assertEqual(len(costs), 4)
        self.assertEqual(sum(c["stream_ms"]["count"] for c in costs), 5)
        self.assertTrue(all(c["stream_ms"]["max"] == .2 for c in costs))
        for changes in ({"shape": [1]}, {"experts": 2}, {"rows": 5}, {"kernel": 99},
                        {"location": 3}, {"stream_ms": -1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summary.summarize(self.write(self.rows() + [dict(sample, **changes)]))

    def test_coordinated_engram_chunk_counters_are_not_double_counted(self):
        rows = self.rows()
        engram = next(r for r in rows if r["kind"] == "engram")
        engram.update(coordinated_io=True, io_counter_scope="chunk_cumulative")
        engram.update({field: 10 for field in summary.IO_COUNTERS})
        later = dict(engram, layer=14, table=1)
        later.update({field: 20 for field in summary.IO_COUNTERS})
        rows.append(later)
        report = summary.summarize(self.write(rows))
        self.assertEqual(report["coordinated_engram_io"][0]["io_read_bytes"], 20)
        self.assertTrue(all("io_read_bytes" not in r["counters"] for r in report["engram"]))
        later["io_completed_rows"] = 21
        with self.assertRaisesRegex(ValueError, "completions"):
            summary.summarize(self.write(rows))

    def test_executor_completed_events_and_setup_remain_separate(self):
        rows = self.rows()
        rows.extend([
            {"kind": "executor_setup", "request": 0, "device": 0, "layer": -1, "position": 0,
             "reserved_rows": 8192, "host_bytes": 1000, "hip_device_bytes": 2000, "calibration_pairs": 0, "setup_ms": 3},
            {"kind": "executor_copy", "request": 1, "device": 0, "layer": 1, "position": 0,
             "source": "ram_h2d", "enqueued_bytes": 1234, "copy_span_ms": 2, "bandwidth_sample": True},
            {"kind": "executor_transfers", "request": 1, "device": 0, "layer": -1, "position": 0,
             "enqueued_h2d_weight_bytes": 9999, "enqueued_d2d_weight_bytes": 0, "copy_bytes_per_ms": 1000, "ok": True}])
        report = summary.summarize(self.write(rows))
        self.assertEqual(report["executor_transfer_totals"][0]["enqueued_h2d_weight_bytes"], 9999)
        self.assertEqual(report["executor_copy_samples"][0]["sampled_enqueued_bytes"], 1234)
        self.assertEqual(report["executor_setup"][0]["setup_ms"], 3)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, request=1):
        ident = {"request": request, "device": 0, "layer": 1, "position": 0}
        pair = {"gu_type": 29, "down_type": 16}
        locations = []
        for name in summary.LOCATIONS:
            used = name in ("vram_main", "ram_host")
            locations.append({"location": name, "experts": int(used), "rows": 4 if used else 0,
                              "planned_weight_copy_bytes": 0, "row_bins": [0, 0, int(used)] + [0] * 9})
        return [
            {"kind": "placement", **ident, **pair, "route_rows": 8, "locations": locations},
            {"kind": "plan_cost", **ident, **pair, "hip_eligible": True,
             "host_row_ms": .2, "host_expert_ms": .1, "balance": 2., "copy_expert_ms": 1.},
            {"kind": "host_lane", **ident, **pair, "route_rows": 4, "input_rows": 2, "hip_rows": 4,
             "hip_attempted": True, "hip_status": 0, "hip_kernel": 1, "hip_ms": 1., "cpu_branch_host_ms": 0.,
             "join_host_ms": .4, "input_wait_host_ms": .6, "route_map_wait_host_ms": .1,
             "async_input_wait_host_ms": .2, "late_input_wait_host_ms": .3, "input_bytes": 40960, "output_bytes": 81920},
            {"kind": "experts", **ident, **pair, "expert_row_counts": [4, 4], "cpu_rows": 0, "hip_rows": 4},
            {"kind": "phase", **ident, "phase": "moe_staged", "stream_ms": 2.},
            {"kind": "engram", **ident, "table": 0, "rows": 2, "completed": True, "timing_valid": True,
             "foreground_read_bytes": 144, "projection_cache_bytes": 320, "host_total_ms": 7., "row_decode_stream_ms": 3.},
            {"kind": "prefill", "request": request, "device": 0, "tokens": 2, "wall_ms": 10., "ok": True},
        ]

    def write(self, rows, name="profile.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def native_rows(self, request=1, outcome="complete"):
        return [
            {"kind": "native_request_phase", "native_request": request, "phase": "conversation_restore_reset", "calls": 1, "wall_ms": 6.},
            {"kind": "native_request_phase", "native_request": request, "phase": "snapshot_restore", "calls": 1, "wall_ms": 2.},
            {"kind": "native_request_phase", "native_request": request, "phase": "post_done", "calls": 1, "wall_ms": 1.},
            {"kind": "native_request", "native_request": request, "tokens": 4, "capacity": 262144,
             "max_new": 2, "reused": 0, "generated": 2 if outcome == "complete" else 1,
             "outcome": outcome, "finish": "length" if outcome == "complete" else outcome,
             "wall_ms": 10., "done_ms": None if outcome == "error" else 9.},
        ]

    def test_hash_request_selection_overlap_and_resident_bytes(self):
        path = self.write(self.rows() + self.rows(2))
        report = summary.summarize(path)
        self.assertEqual(report["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["completed_successful_requests"], [1, 2])
        self.assertEqual(report["engram"][0]["projection_cache_bytes_max"], 320)
        self.assertEqual(report["engram"][0]["counters"]["foreground_read_bytes"], 288)
        self.assertNotIn("critical_path_ms", report)
        self.assertEqual(report["phases"][0]["stream_ms"]["sum"], 4.)
        self.assertEqual(report["calibration"][0]["metrics"]["scheduler_estimate_host_ms"]["median"], 1.8)
        self.assertAlmostEqual(report["calibration"][0]["unclamped_row_cost_sample_ms"]["median"], .225)
        self.assertEqual(summary.summarize(path, [2])["completed_successful_requests"], [2])
        with self.assertRaisesRegex(ValueError, "selected request absent"):
            summary.summarize(path, [3])
        json.dumps(report, allow_nan=False)

    def test_wall_completion_and_budget_are_separate_from_device_time(self):
        rows = self.rows()
        rows[2].update(completion_host_ms=100., host_budget_ms=2.)
        result = summary.summarize(self.write(rows))["calibration"][0]["metrics"]
        self.assertEqual(result["completion_host_ms"]["median"], 100.)
        self.assertEqual(result["host_budget_ms"]["median"], 2.)
        self.assertEqual(result["hip_ms"]["median"], 1.)
        del rows[2]["host_budget_ms"]
        with self.assertRaisesRegex(ValueError, "partial host completion-cost schema"):
            summary.summarize(self.write(rows))

    def test_fallback_not_used_to_calibrate_hip_estimate(self):
        rows = self.rows()
        host = rows[2]
        host.update(hip_rows=0, hip_status=1, hip_ms=0., cpu_branch_host_ms=2., join_host_ms=3.)
        rows[3].update(hip_rows=0, cpu_rows=4)
        result = summary.summarize(self.write(rows))["calibration"][0]
        self.assertEqual(result["outcome"], "cpu_fallback")
        self.assertFalse(result["cost_sample_eligible"])
        self.assertEqual(result["unclamped_row_cost_sample_ms"], {"count": 0})

    def test_executor_readiness_is_separate_from_late_join(self):
        rows = self.rows()
        event = {"kind": "executor", "request": 1, "device": 0, "layer": 1, "position": 0,
                 "gu_type": 29, "down_type": 16, "mode": "balanced", "rows": 4, "status": 0,
                 "input_ready_ms": 2., "submit_ms": .5, "output_ready_ms": 4., "upload_queued_ms": 5.,
                 "observed_join_ms": 100., "staging_backpressure_ms": 90., "predicted_layer_ms": 95.,
                 "baseline_layer_ms": 110., "saved_weight_bytes": 1000}
        rows.append(event)
        report = summary.summarize(self.write(rows))
        measured = report["executor"][0]["metrics"]
        self.assertEqual(measured["output_ready_ms"]["median"], 4.)
        self.assertEqual(measured["observed_join_ms"]["median"], 100.)
        event["mode"] = "balanced-v3"
        self.assertEqual(summary.summarize(self.write(rows))["executor"][0]["mode"], "balanced-v3")
        event["rows"] = 5
        with self.assertRaisesRegex(ValueError, "executor disagrees"):
            summary.summarize(self.write(rows))
        event["rows"] = 4
        event["upload_queued_ms"] = 3.
        with self.assertRaisesRegex(ValueError, "upload precedes"):
            summary.summarize(self.write(rows))

    def test_legacy_input_wait_and_sync_timing_stay_separate(self):
        first, second = self.rows(), self.rows(2)
        second[2]["hip_kernel"] = -1
        for field in summary.WAITS:
            del second[2][field]
        result = summary.summarize(self.write(first + second))
        groups = {r["timing_source"]: r for r in result["calibration"]}
        self.assertEqual(set(groups), {"hip_event", "synchronous_host"})
        legacy = groups["synchronous_host"]["metrics"]
        self.assertEqual(legacy["total_input_wait_host_ms"], {"count": 0})
        self.assertEqual(legacy["legacy_late_input_wait_host_ms"]["median"], .6)
        self.assertTrue(any("Legacy input wait" in w for w in result["warnings"]))

    def test_invalid_row_partitions_histograms_and_ownership_fail(self):
        for change, message in [
            (lambda r: r[0].update(route_rows=9), "partition"),
            (lambda r: r[0]["locations"][0]["row_bins"].__setitem__(2, 2), "histogram"),
            (lambda r: r[2].update(hip_status=1), "successful HIP"),
            (lambda r: r[3].update(cpu_rows=1), "actual ownership"),
            (lambda r: r[3].update(expert_row_counts=[-4, 12]), "expert rows"),
            (lambda r: r[2].update(input_wait_host_ms=5.), "components"),
        ]:
            with self.subTest(message=message):
                rows = self.rows(); change(rows)
                with self.assertRaisesRegex(ValueError, message):
                    summary.summarize(self.write(rows))

    def test_failed_incomplete_and_invalid_engram_excluded(self):
        rows = self.rows() + self.rows(2) + self.rows(3)[:-1]
        rows[6]["ok"] = False
        rows[12]["timing_valid"] = False
        result = summary.summarize(self.write(rows))
        self.assertEqual(result["completed_successful_requests"], [2])
        self.assertEqual(result["excluded_requests"], [1, 3])
        self.assertEqual(result["engram"], [])
        self.assertEqual(result["calibration"][0]["records"], 1)

    def test_restarted_file_duplicate_identity_and_malformed_input_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate prefill identity"):
            summary.summarize(self.write(self.rows() + self.rows()))
        path = self.write(self.rows())
        with path.open("a") as out:
            out.write('{"kind":')
        with self.assertRaises(ValueError):
            summary.summarize(path)
        rows = self.rows(); rows[2]["hip_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            summary.summarize(self.write(rows))

    def test_completed_plan_requires_dispatch_and_host_completion(self):
        for omitted, message in (("experts", "expert dispatch"), ("host_lane", "actual host completion")):
            with self.subTest(omitted=omitted):
                rows = [r for r in self.rows() if r["kind"] != omitted]
                with self.assertRaisesRegex(ValueError, message):
                    summary.summarize(self.write(rows))

    def test_device_quant_row_bucket_and_zero_timer_separation(self):
        first, second, third = self.rows(), self.rows(2), self.rows(3)
        for r in second:
            r["device"] = 1
            if "gu_type" in r:
                r["gu_type"] = 16
        third[2]["hip_ms"] = 0
        result = summary.summarize(self.write(first + second + third))
        self.assertEqual(len(result["calibration"]), 3)
        self.assertEqual({x["device"] for x in result["placement"]}, {0, 1})
        unavailable = next(x for x in result["calibration"] if x["timing_source"].endswith("unavailable"))
        self.assertFalse(unavailable["cost_sample_eligible"])
        self.assertEqual(summary.bucket(2049), 4096)

    def test_empty_profile_and_cli_overwrite_fail(self):
        with self.assertRaisesRegex(ValueError, "empty profile"):
            summary.summarize(self.write([]))
        path = self.write(self.rows())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(summary.main([str(path), "--output", str(path)]), 2)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_native_only_profile_and_nested_host_intervals(self):
        report = summary.summarize(self.write(self.native_rows() + self.native_rows(2, "cancel") + self.native_rows(3, "error")))
        self.assertEqual(report["selected_requests"], [])
        native = report["native"]
        self.assertEqual(native["completed_successful_native_requests"], [1])
        self.assertEqual(native["outcome_counts"], {"complete": 1, "cancel": 1, "error": 1})
        self.assertEqual(len(native["requests"]), 3)
        self.assertEqual(native["successful_host_metrics"]["wall_ms"]["sum"], 10.)
        phases = {r["phase"]: r for r in native["successful_phases"]}
        self.assertEqual(phases["conversation_restore_reset"]["wall_ms"]["sum"], 6.)
        self.assertEqual(phases["snapshot_restore"]["wall_ms"]["sum"], 2.)
        self.assertNotIn("total_phase_ms", native)

    def test_native_and_prefill_identical_ids_do_not_share_completion_or_filters(self):
        prefill = self.rows() + self.rows(2)
        prefill[6]["ok"] = False
        path = self.write(prefill + self.native_rows() + self.native_rows(2, "error"))
        report = summary.summarize(path)
        self.assertEqual(report["completed_successful_requests"], [2])
        self.assertEqual(report["native"]["completed_successful_native_requests"], [1])
        report = summary.summarize(path, [2], [1])
        self.assertEqual(report["selected_requests"], [2])
        self.assertEqual(report["native"]["selected_native_requests"], [1])
        report = summary.summarize(path, [2])
        self.assertEqual(report["native"]["selected_native_requests"], [1, 2])
        self.assertTrue(any("native observations remain unfiltered" in w for w in report["warnings"]))
        with self.assertRaisesRegex(ValueError, "selected native request absent"):
            summary.summarize(path, native_requests=[3])

    def test_native_missing_summary_duplicate_and_invalid_records(self):
        report = summary.summarize(self.write(self.native_rows()[:-1]))["native"]
        self.assertEqual(report["incomplete_native_requests"], [1])
        self.assertEqual(report["successful_phases"], [])
        self.assertTrue(report["warnings"])
        for change, message in [
            (lambda r: r.append(dict(r[-1])), "duplicate native request"),
            (lambda r: r.append(dict(r[0])), "duplicate native phase"),
            (lambda r: r[0].update(request=1), "alias"),
            (lambda r: r[0].update(calls=0), "phase calls"),
            (lambda r: r[-1].update(done_ms=11.), "DONE time"),
            (lambda r: r[-1].update(reused=5), "token accounting"),
        ]:
            with self.subTest(message=message):
                rows = self.native_rows(); change(rows)
                with self.assertRaisesRegex(ValueError, message):
                    summary.summarize(self.write(rows))

    def test_optional_chunk_pool_disk_and_nested_cuda_records(self):
        rows = self.rows()
        rows[6].update(pool_lend_host_ms=1., run_host_ms=7., pool_return_host_ms=1.5)
        rows[3]["disk_wait_host_ms"] = .25
        rows[4].update(phase="v41_index", stream_ms=12.)
        ident = {"request": 1, "device": 0, "layer": 1, "position": 0}
        rows.extend([
            {"kind": "phase", **ident, "phase": "v41_index_score", "stream_ms": 5., "nested": True,
             "parent_phase": "v41_index", "timing_valid": True},
            {"kind": "phase", **ident, "phase": "v41_index_select", "stream_ms": 99., "nested": True,
             "parent_phase": "v41_index", "timing_valid": False},
            {"kind": "chunk", **ident, "layer": -1, "rows": 2, "chunk_index": 0, "chunk_count": 1,
             "request_position": 0, "request_rows": 2, "skip_cut": 0, "skip_cut_position": 0, "skip_layer": -1,
             "kv_only": False, "mixer_sub": 2, "shared_sub": 2, "borrow_bytes": 4096, "planned": True},
        ])
        report = summary.summarize(self.write(rows))
        self.assertEqual(report["phases"][0]["stream_ms"]["sum"], 12.)
        self.assertEqual(len(report["nested_phases"]), 1)
        self.assertEqual(report["nested_phases"][0]["stream_ms"]["sum"], 5.)
        self.assertEqual(report["expert_disk_wait"][0]["disk_wait_host_ms"]["sum"], .25)
        self.assertEqual(report["prefill_host_metrics"][0]["metrics"]["run_host_ms"]["median"], 7.)
        self.assertEqual(len(report["planned_chunks"]), 1)
        self.assertTrue(any("invalid CUDA phase" in w for w in report["warnings"]))
        rows[6]["pool_return_host_ms"] = 3.
        with self.assertRaisesRegex(ValueError, "host scopes exceed"):
            summary.summarize(self.write(rows))

    def test_new_optional_fields_absent_in_legacy_profile(self):
        report = summary.summarize(self.write(self.rows()))
        self.assertEqual(report["planned_chunks"], [])
        self.assertEqual(report["nested_phases"], [])
        self.assertEqual(report["expert_disk_wait"], [])
        self.assertEqual(report["native"]["requests"], [])
        self.assertEqual(report["prefill_host_metrics"][0]["metrics"]["pool_lend_host_ms"], {"count": 0})

    def test_native_error_can_preserve_invalid_requested_budget(self):
        for budget in (0, -3):
            rows = self.native_rows(outcome="error")
            rows[-1].update(tokens=0, max_new=budget, generated=0)
            report = summary.summarize(self.write(rows))["native"]
            self.assertEqual(report["outcome_counts"], {"error": 1})
            self.assertEqual(report["requests"][0]["summary"]["max_new"], budget)
            self.assertEqual(report["successful_phases"], [])
        rows = self.native_rows()
        rows[-1].update(max_new=0, generated=0)
        with self.assertRaisesRegex(ValueError, "native token accounting"):
            summary.summarize(self.write(rows))

    def test_cli_native_filter_and_schema(self):
        path = self.write(self.rows() + self.native_rows() + self.native_rows(2, "cancel"))
        output = self.root / "summary.json"
        self.assertEqual(summary.main([str(path), "--request", "1", "--native-request", "2", "--output", str(output)]), 0)
        result = json.loads(output.read_text())
        self.assertEqual(result["schema"], 2)
        self.assertEqual(result["sources"][0]["selected_requests"], [1])
        self.assertEqual(result["sources"][0]["native"]["selected_native_requests"], [2])


if __name__ == "__main__":
    unittest.main()
