"""Host tests for the Preview-only drafter selection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import nemo_calibration as calibration, nemochonk


class Calibration(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(model_dir=str(self.root / "Preview"), draft_dir="DFlash2",
                        args=["--drafter", "DFlash2", "--quantize"], precision="s8_k")
        self.path = calibration.companion(self.cfg)
        self.path.parent.mkdir()

    def test_select_does_not_change_precision_or_mutate_source(self):
        cfg = calibration.select(self.cfg, "dmtp5")
        self.assertEqual(cfg["args"], ["--drafter", str(self.path), "--quantize"])
        self.assertEqual(Path(cfg["draft_dir"]), self.path.parent)
        self.assertEqual(self.cfg["args"][1], "DFlash2")
        pins = nemochonk.pins(cfg)
        self.assertIn(nemochonk.GGUF, pins)
        self.assertIn(nemochonk.DMTP, pins)
        self.assertNotIn("model.safetensors", pins)
        with self.assertRaises(ValueError):
            calibration.select(dict(self.cfg, nemochonk_derisked=True), "dmtp5")

    def test_optional_missing_wrong_or_derisked(self):
        for state in ("unavailable", "failed", "unavailable"):
            result = calibration.resolve(self.cfg, self.root, calibrate=True)
            self.assertEqual(result, dict(drafter="dflash2", calibration=state))
            if self.path.is_file():
                self.cfg["nemochonk_derisked"] = True
            self.path.write_bytes(b"bad")

    def test_median_throughput_and_capacity_guard(self):
        scores = dict(dflash2=dict(solo=[100, 100, 150], full=[140]*3),
                      dmtp5=dict(solo=[104]*3, full=[145]*3))
        self.assertEqual(calibration.winner(scores), "dmtp5")
        scores["dmtp5"]["full"] = [125]*3
        self.assertEqual(calibration.winner(scores), "dflash2")
        scores["dmtp5"]["full"] = [float("nan")]*3
        with self.assertRaises(ValueError):
            calibration.winner(scores)

    @patch.object(calibration, "file_hash")
    @patch.object(calibration, "identity", return_value={"sessions": 1})
    @patch.object(calibration, "measure")
    def test_startup_writes_only_matching_results_and_reuses_them(self, measure, identity, digest):
        self.path.touch()
        self.assertEqual(calibration.resolve(self.cfg, self.root)["calibration"], "pending")
        measure.assert_not_called()
        base = dict(solo=[90]*3)
        fast = dict(solo=[105]*3)
        measure.side_effect = [(base, "a"), (fast, "b"), (base, "c"), (fast, "c")]
        result = calibration.resolve(self.cfg, self.root, calibrate=True)
        self.assertEqual(result["drafter"], "dflash2")
        self.assertFalse(list(self.root.rglob("result.json")))
        result = calibration.resolve(self.cfg, self.root, calibrate=True)
        self.assertEqual(result, dict(drafter="dmtp5", calibration="measured"))
        result = calibration.resolve(self.cfg, self.root, calibrate=True)
        self.assertEqual(result, dict(drafter="dmtp5", calibration="cached"))
        self.assertEqual(measure.call_count, 4)
        path, = self.root.rglob("result.json")
        identity.return_value = {"sessions": 4}
        self.assertEqual(calibration.resolve(self.cfg, self.root)["calibration"], "pending")
        identity.return_value = {"sessions": 1}
        tampered = json.loads(path.read_text())
        tampered["drafter"] = "dflash2"
        path.write_text(json.dumps(tampered))
        self.assertEqual(calibration.resolve(self.cfg, self.root)["calibration"], "pending")
        path.write_text("invalid")
        self.assertEqual(calibration.resolve(self.cfg, self.root)["calibration"], "pending")


if __name__ == "__main__":
    unittest.main()
