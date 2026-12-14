import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import assess_ds41_prepared as tool
except ImportError:
    import assess_ds41_prepared as tool

VOCABULARY = 11


class FakeEngine:
    """Writes the dump the engine would: one logits row a target, shifted by the config's 'noise'."""
    def __init__(self, config, environment, directory, context, args, record):
        self.environment, self.noise = environment, config.get("noise", 0.0)
        directory.mkdir()
        record.update(directory=str(directory))
        self.requests = []

    def ready(self):
        pass

    def generate(self, name, ids, maximum, expected_cached=None, fresh=False):
        assert fresh, "a scored case starts cold"
        targets = list(map(int, Path(self.environment["MANTIC_DS41_CACHE_SCORE_TARGETS"]).read_text().split()))
        rng = np.random.default_rng(sum(ids) + len(targets))
        rows = rng.standard_normal((len(targets), VOCABULARY)).astype("<f4")
        rows[:, 0] += np.float32(self.noise)   # the candidate leans toward token 0
        rows.tofile(self.environment["MANTIC_DS41_CACHE_SCORE_LOGITS"])
        self.requests.append((name, len(ids), maximum, expected_cached))
        return {"prefill_ms": 1.0, "wall_s": 0.01}

    def quit(self):
        pass

    def close(self):
        pass


def arguments(**values):
    base = dict(cases=None, targets=4, vocabulary=VOCABULARY, reference=None, keep_logits=False, max_kl=.03, max_nll_delta=.03)
    return argparse.Namespace(**{**base, **values})


class Assess(unittest.TestCase):
    def files(self, root, noise=0.0):
        root = Path(root)
        config = root / f"config-{noise}.json"
        config.write_text(json.dumps({"exe": "/nowhere/engine", "args": ["--glm-pack", "/nowhere", "--max-context", "4096"], "noise": noise}))
        prompts = root / "prompts.json"
        prompts.write_text(json.dumps({"cases": [
            {"name": "code/a", "slice": "code", "ids": [1, 2, 3, 4, 5, 6, 7, 8], "prefix_tokens": 5},
            {"name": "prose-b", "slice": "english", "ids": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]}]}))
        return config, prompts

    def test_cases_split_into_prefix_and_own_continuation(self):
        self.assertEqual(tool.split_case({"name": "a", "ids": [1, 2, 3, 4, 5], "prefix_tokens": 2}, 4, 10), ([1, 2], [3, 4, 5]))
        self.assertEqual(tool.split_case({"name": "a", "ids": [1, 2, 3, 4, 5]}, 2, 10), ([1, 2, 3], [4, 5]))
        long = {"name": "a", "ids": list(range(1, 9)) * 50, "prefix_tokens": 100}
        self.assertEqual(len(tool.split_case(long, 4, 10)[1]), tool.MAX_TARGETS)
        for bad in ({"ids": [1, 2], "prefix_tokens": 2}, {"ids": [1, 2], "prefix_tokens": 0}, {"ids": [1, 99]}, {"ids": [1, True, 2]}):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                tool.split_case(dict(bad, name="bad"), 1, 10)
        self.assertEqual(tool.safe_name("HumanEval/12"), "HumanEval_12")

    def test_summary_weights_positions_and_gates_every_slice(self):
        row = lambda name, kind, n, kl, nll=0.0: {"name": name, "slice": kind, "scored_tokens": n,
                                                  "comparison": {"kl": kl, "nll_delta": nll, "same_top1_fraction": 1.0}}
        summary = tool.summarize([row("a", "code", 100, .01), row("b", "code", 300, .02), row("c", "english", 100, .05)], .03, .03)
        self.assertAlmostEqual(summary["slices"]["code"]["kl"], .0175)
        self.assertAlmostEqual(summary["overall"]["kl"], (1 + 6 + 5) / 500)
        self.assertTrue(summary["overall"]["passed"] and summary["slices"]["code"]["passed"])
        self.assertFalse(summary["slices"]["english"]["passed"])
        self.assertFalse(summary["passed"])   # the average hides a slice that is over the bar
        self.assertEqual(summary["slices"]["english"]["worst_case"], "c")
        self.assertTrue(tool.summarize([row("a", "code", 10, .02, .01)], .03, .03)["passed"])
        self.assertFalse(tool.summarize([row("a", "code", 10, .02, .04)], .03, .03)["passed"])

    def test_reference_then_candidate_are_scored_and_compared(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, "Engine", FakeEngine), \
                patch.object(tool, "require_requested_calibration", lambda *a: None):
            config, prompts = self.files(d)
            reference = tool.score(arguments(config=config, prompts=prompts, out=Path(d) / "ref"))
            self.assertTrue(reference["completed"] and reference["passed"])
            self.assertEqual([c["scored_tokens"] for c in reference["cases"]], [3, 4])
            self.assertEqual([c["prompt_tokens"] for c in reference["cases"]], [5, 6])
            self.assertTrue(all(Path(c["logits"]).stat().st_size == c["scored_tokens"] * VOCABULARY * 4 for c in reference["cases"]))
            self.assertTrue((Path(d) / "ref/code_a/logits.f32").is_file())
            # the same engine again: no difference, and the candidate's dumps are not kept
            same = tool.score(arguments(config=config, prompts=prompts, out=Path(d) / "same", reference=Path(d) / "ref"))
            self.assertTrue(same["passed"])
            self.assertEqual(same["summary"]["overall"]["kl"], 0.0)
            self.assertEqual(same["summary"]["overall"]["same_top1_fraction"], 1.0)
            self.assertTrue(all(c["logits"] is None for c in same["cases"]))
            self.assertFalse((Path(d) / "same/code_a/logits.f32").exists())
            # a shifted candidate is measured and fails the gate; its kept dumps compare the same afterwards
            shifted, _ = self.files(d, noise=3.0)
            run = tool.score(arguments(config=shifted, prompts=prompts, out=Path(d) / "shifted", reference=Path(d) / "ref", keep_logits=True))
            self.assertFalse(run["passed"])
            self.assertGreater(run["summary"]["overall"]["kl"], .03)
            self.assertEqual(set(run["summary"]["slices"]), {"code", "english"})
            report = tool.compare(arguments(prompts=prompts, reference=Path(d) / "ref", candidate=Path(d) / "shifted", out=Path(d) / "report.json"))
            self.assertAlmostEqual(report["summary"]["overall"]["kl"], run["summary"]["overall"]["kl"])
            self.assertEqual(json.loads((Path(d) / "report.json").read_text())["passed"], False)
            with self.assertRaises(Exception):   # a run whose dumps were dropped cannot be compared later
                tool.compare(arguments(prompts=prompts, reference=Path(d) / "ref", candidate=Path(d) / "same", out=None))
            with self.assertRaises(FileExistsError):   # never over an earlier run
                tool.score(arguments(config=config, prompts=prompts, out=Path(d) / "ref"))

    def test_a_changed_reference_dump_is_refused(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, "Engine", FakeEngine), \
                patch.object(tool, "require_requested_calibration", lambda *a: None):
            config, prompts = self.files(d)
            tool.score(arguments(config=config, prompts=prompts, out=Path(d) / "ref"))
            dump = Path(d) / "ref/code_a/logits.f32"
            data = bytearray(dump.read_bytes()); data[0] ^= 1; dump.write_bytes(data)
            with self.assertRaises(Exception):
                tool.score(arguments(config=config, prompts=prompts, out=Path(d) / "again", reference=Path(d) / "ref"))

    def test_fixture_windows_are_deterministic_and_keep_no_text(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_text("x = 1\n" * 40)
            (root / "b.py").write_text("y = 2\n" * 3)       # too short: skipped
            (root / "c.md").write_text("word " * 60)
            (root / "bin.md").write_bytes(b"\xff\xfe\x00")    # not text: skipped
            encode = lambda text: [ord(ch) % 7 + 1 for ch in text]
            slices = {"code": [root / "a.py", root / "b.py"], "english": [root / "c.md", root / "bin.md"]}
            manifest = tool.build_fixture(encode, slices, 20, 8, 4)
            self.assertEqual([(c["name"], c["slice"], len(c["ids"])) for c in manifest["cases"]],
                             [("code-000", "code", 28), ("english-000", "english", 28)])
            self.assertEqual(manifest, tool.build_fixture(encode, slices, 20, 8, 4))
            self.assertTrue(all(set(c) == {"name", "slice", "source", "source_sha256", "prefix_tokens", "scored_tokens", "ids_sha256", "ids"}
                                for c in manifest["cases"]))
            self.assertEqual(tool.split_case(manifest["cases"][0], 99, 10)[1], manifest["cases"][0]["ids"][20:])
            with self.assertRaises(Exception):
                tool.build_fixture(encode, {"code": [root / "b.py"]}, 20, 8, 4)


if __name__ == "__main__":
    unittest.main()
