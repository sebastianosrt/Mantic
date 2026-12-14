import copy
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from tools import validate_ds41_timeline as validator


class TimelineValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "benchmark").mkdir()
        (self.root / "hip").mkdir()
        self.benchmark = {"passed": True, "engine_exit_code": 0, "finished_at": 10,
                          "config": {"exe": "/engine/mantic", "args": ["--max-context", "262144"]}}
        (self.root / "benchmark/result.json").write_text(json.dumps(self.benchmark))
        (self.root / "profiler-exit-code.txt").write_text("0\n")
        self.metadata = {"pid": 42, "command": ["/engine/mantic", "--max-context", "262144", "--serve"],
                         "config": {"kernel_trace": True, "hip_runtime_api_trace": True, "memory_copy_trace": True}}
        self.write_config()
        self.api = [["hipHostRegister", 42, 1, 10, 20],
                    ["hipHostGetDevicePointer", 42, 2, 21, 22],
                    ["hipLaunchKernel", 42, 3, 30, 31]]
        self.write_api()
        self.write_csv("kernel_trace", ["Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp"],
                       [["mapped_input_kernel", 3, 35, 40]])

    def tearDown(self):
        self.temp.cleanup()

    def write_config(self):
        (self.root / "hip/ds41_42_config.json").write_text(
            json.dumps({"rocprofiler-sdk-tool": [{"metadata": self.metadata}]}))

    def write_csv(self, suffix, header, rows):
        with (self.root / ("hip/ds41_42_" + suffix + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def write_api(self):
        self.write_csv("hip_api_trace", ["Function", "Process_Id", "Correlation_Id", "Start_Timestamp", "End_Timestamp"], self.api)

    def validate(self, backend="hip"):
        report = {"sources": {}, "limitations": [], "kernel_events": 0, "copy_events": 0}
        validator.validate(backend, self.root, report)
        return report

    def test_registered_host_does_not_fabricate_copy_events(self):
        report = self.validate()
        self.assertTrue(report["passed"])
        self.assertEqual(report["kernel_events"], 1)
        self.assertEqual(report["copy_events"], 0)
        self.assertEqual(report["copy_coverage"], "no_copy_api_calls_observed_with_registered_host_mapping")

    def test_copy_api_without_activity_remains_unresolved(self):
        for function in ("hipMemcpyAsync", "hipDrvMemcpy3DAsync", "hipMemsetAsync"):
            with self.subTest(function=function):
                self.api.append([function, 42, 4, 41, 42])
                self.write_api()
                with self.assertRaisesRegex(ValueError, "copy/memset APIs"):
                    self.validate()
                self.api.pop()

    def test_no_mapping_evidence_rejected(self):
        self.api = self.api[2:]
        self.write_api()
        with self.assertRaisesRegex(ValueError, "mapping evidence"):
            self.validate()

    def test_disabled_trace_domain_rejected(self):
        original = copy.deepcopy(self.metadata)
        for flag in self.metadata["config"]:
            with self.subTest(flag=flag):
                self.metadata = copy.deepcopy(original)
                self.metadata["config"][flag] = False
                self.write_config()
                with self.assertRaisesRegex(ValueError, "tracing disabled"):
                    self.validate()

    def test_harness_cannot_substitute_for_engine(self):
        self.metadata["command"][0] = "python3"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "one ROCProfiler config"):
            self.validate()

    def test_partial_collection_rejected(self):
        self.metadata["config"]["selected_regions"] = True
        self.write_config()
        with self.assertRaisesRegex(ValueError, "partial collection"):
            self.validate()

    def test_api_process_mismatch_rejected(self):
        self.api[0][1] = 99
        self.write_api()
        with self.assertRaisesRegex(ValueError, "process does not match"):
            self.validate()

    def test_missing_kernel_or_launch_rejected(self):
        self.api.append(["hipLaunchKernel", 42, 4, 41, 42])
        self.write_api()
        with self.assertRaisesRegex(ValueError, "correlation coverage"):
            self.validate()

    def test_real_copy_events_retained(self):
        self.api.append(["hipMemcpyAsync", 42, 4, 41, 42])
        self.write_api()
        self.write_csv("memory_copy_trace", ["Kind", "Start_Timestamp", "End_Timestamp"], [["MEMORY_COPY", 45, 50]])
        self.assertEqual(self.validate()["copy_events"], 1)

    def test_failed_benchmark_rejected(self):
        self.benchmark["passed"] = False
        (self.root / "benchmark/result.json").write_text(json.dumps(self.benchmark))
        with self.assertRaisesRegex(ValueError, "benchmark did not complete"):
            self.validate()

    def test_cuda_still_requires_copy_activity(self):
        with sqlite3.connect(self.root / "cuda.sqlite") as connection:
            connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (id INTEGER)")
            connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1)")
        with self.assertRaisesRegex(ValueError, "CUDA trace lacks"):
            self.validate("cuda")
        with sqlite3.connect(self.root / "cuda.sqlite") as connection:
            connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (id INTEGER)")
            connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1)")
        self.assertEqual(self.validate("cuda")["copy_events"], 1)


if __name__ == "__main__":
    unittest.main()
