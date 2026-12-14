import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from serve.server import ManticEngine, calibrated_engine_environment
from tools import calibrate_ds41_prefill as cal
from tools.test_calibrate_ds41_prefill import identity


class CalibrationLaunchTests(unittest.TestCase):
    def test_no_artifact_preserves_environment_without_probing(self):
        env = {"MANTIC_PREFILL_EXECUTOR": "balanced-v2"}
        with patch.object(cal, "capture_identity", side_effect=AssertionError("unexpected probe")):
            actual, temp, status = calibrated_engine_environment("unused", [], None, env)
        self.assertIs(actual, env)
        self.assertIsNone(temp)
        self.assertIsNone(status)

    def test_every_restart_revalidates_json_and_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / "engine"
            child.write_text(f'''#!{sys.executable}
import json, os, sys
with open(os.environ['CAPTURE'], 'a') as f:
    p = os.environ.get('{cal.CALIBRATION}')
    f.write(json.dumps({{'path': p, 'table': open(p).read() if p else None, 'token': os.environ.get('{cal.IDENTITY_TOKEN}')}}) + '\\n')
print('READY 262144 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'): break
''')
            child.chmod(0o755)
            artifact = {"schema": 1, "identity": identity(), "identity_id": cal.identity_id(identity()),
                        "pairs": [{"gu_type": 29, "down_type": 29, "validated_rows": 512,
                                   "hip_row_ms": .01, "hip_expert_ms": 0, "input_bytes_per_ms": 1000,
                                   "output_bytes_per_ms": 1000, "samples": 2}]}
            source = root / "calibration.json"; source.write_text(json.dumps(artifact))
            capture = root / "captures.jsonl"
            env = dict(os.environ, **{cal.CALIBRATION: str(source), "CAPTURE": str(capture)})
            changed = identity(); changed["model_id"] = "b" * 64
            with patch.object(cal, "capture_identity", side_effect=[(identity(), []), (changed, [])]) as probe, \
                    patch("serve.server.wait_gpu_release"):
                engine = ManticEngine(str(child), [], env=env)
                try:
                    engine.restart()
                    self.assertEqual(probe.call_count, 2)
                    self.assertEqual(engine.spawn[-1][cal.CALIBRATION], str(source))
                finally:
                    engine.close()
            records = [json.loads(x) for x in capture.read_text().splitlines()]
            self.assertIn("MANTIC_PREFILL_CALIBRATION_V1", records[0]["table"])
            self.assertEqual(records[0]["token"], artifact["identity_id"])
            self.assertIsNone(records[1]["path"])
            self.assertIsNone(records[1]["token"])


if __name__ == "__main__":
    unittest.main()
