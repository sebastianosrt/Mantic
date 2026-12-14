import copy
import unittest

from tools.ds41_calibration_evidence import native_calibration_evidence, require_native_calibration


class NativeCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {"accepted": True, "pairs": 8}
        self.event = {"kind": "executor_setup", "request": 0, "device": 0,
                      "reserved_rows": 16384, "calibration_pairs": 8, "calibration_status": "accepted"}
        self.line = "glm executor setup: balanced-v2 rows=16384 host=640.1 MiB hip=145.0 MiB 114.1 ms calibration=accepted pairs=8"

    def test_native_stats_and_uninstrumented_startup_log(self):
        for kwargs, source in (({"events": [self.event]}, "stats"), ({"stderr": self.line}, "stderr")):
            proof = native_calibration_evidence(self.calibration, **kwargs)
            self.assertEqual(proof["source"], source)
            self.assertEqual(proof["expected_pairs"], 8)
            require_native_calibration(self.calibration, proof)

    def test_python_acceptance_cannot_mask_native_fallback(self):
        bad = [dict(self.event, calibration_status="identity mismatch"),
               dict(self.event, calibration_pairs=0), dict(self.event, calibration_pairs=7),
               dict(self.event, calibration_pairs=True), dict(self.event, reserved_rows=0),
               dict(self.event, reserved_rows=True), dict(self.event, reserved_rows=-1)]
        for event in bad:
            with self.subTest(event=event), self.assertRaises(RuntimeError):
                native_calibration_evidence(self.calibration, events=[self.event, event])
        for kwargs in ({"events": []}, {"stderr": "READY 262144 stop"},
                       {"stderr": self.line.replace("pairs=8", "pairs=0")},
                       {"stderr": self.line.replace("rows=16384", "rows=0")},
                       {"stderr": "glm executor setup: malformed"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RuntimeError):
                native_calibration_evidence(self.calibration, **kwargs)

    def test_expected_pairs_and_persisted_proof_are_revalidated(self):
        for calibration in ({"accepted": 1, "pairs": 8}, {"accepted": False, "pairs": 8},
                            {"accepted": True}, {"accepted": True, "pairs": True},
                            {"accepted": True, "pairs": 0}, {"accepted": True, "pairs": 65}):
            with self.subTest(calibration=calibration), self.assertRaises(RuntimeError):
                native_calibration_evidence(calibration, events=[self.event])
        proof = native_calibration_evidence(self.calibration, events=[self.event])
        for key, value in (("accepted", 1), ("source", "unknown"), ("expected_pairs", 7), ("setups", [])):
            bad = copy.deepcopy(proof); bad[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                require_native_calibration(self.calibration, bad)
        for identity in ({"request": 1}, {"device": -1}, {"device": True}):
            with self.assertRaises(RuntimeError):
                native_calibration_evidence(self.calibration, events=[dict(self.event, **identity)])


if __name__ == "__main__":
    unittest.main()
