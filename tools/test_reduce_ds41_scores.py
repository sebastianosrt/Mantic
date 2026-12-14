import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest import mock

import numpy as np

import reduce_ds41_scores as reducer
from bench_ds41_prefill import ids_hash


class Fixture:
    def __init__(self, root, baseline=None, candidate=None):
        baseline = baseline or [[.6, .3, .1]] * 3
        candidate = candidate or baseline
        self.root, self.baseline, self.candidate = root, [], []
        for cohort, probabilities in (("baseline", baseline), ("candidate", candidate)):
            for i, prob in enumerate(probabilities):
                folder = root / f"{cohort}{i}"
                folder.mkdir()
                v, rows, context = len(prob), 3, 2
                ids = [j % v for j in range(context + rows + 1)]
                lp = np.tile(np.log(np.array(prob, dtype=np.float64)), (rows, 1)).astype("<f4")
                dump = folder / ("reference.f32" if cohort == "baseline" else "candidate.f32")
                lp.tofile(dump)
                targets = ids[context + 1:]
                nll = float(-np.mean(lp[np.arange(rows), targets]))
                row = {"name": cohort, "tokens": rows, "nll": round(nll, 5),
                       "binary_sha256": ("a" if cohort == "baseline" else "b") * 64,
                       "library_sha256": ("c" if cohort == "baseline" else "d") * 64,
                       "dump_file": dump.name, "dump_sha256": reducer.sha256(dump)}
                config = {"args": ["--glm-pack", "/model", "--max-context", "128"],
                          "env": {"MANTIC_PCIE_SHARE": "1", "MANTIC_PCIE_SHARE_LATE": "1",
                                  "MANTIC_PREFILL_STATS": str(folder / "profile.jsonl")}}
                result = {"case": "fixture", "ids_sha256": ids_hash(ids), "context": context,
                          "capacity": 128, "scored_tokens": rows, "vocabulary": v,
                          "runs": [row], "configs": [config, config], "passed": False,
                          "reference_sha256": row["dump_sha256"]}
                (folder / "result.json").write_text(json.dumps(result))
                (folder / "tokens.txt").write_text(",".join(map(str, ids)))
                getattr(self, cohort).append(str(folder))

    def edit(self, cohort, index, change):
        folder = Path(getattr(self, cohort)[index])
        path = folder / "result.json"
        result = json.loads(path.read_text())
        change(result)
        path.write_text(json.dumps(result))

    def replace_dump(self, cohort, index, values):
        folder = Path(getattr(self, cohort)[index])
        result = json.loads((folder / "result.json").read_text())
        path = folder / result["runs"][0]["dump_file"]
        np.asarray(values, dtype="<f4").tofile(path)
        self.edit(cohort, index, lambda d: d["runs"][0].update(dump_sha256=reducer.sha256(path)))

    def reduce(self, **kwargs):
        return reducer.reduce_ensemble(self.baseline, self.candidate, **kwargs)


class EnsembleContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical_and_legacy_baseline(self):
        f = Fixture(self.root)
        f.edit("baseline", 0, lambda d: (d["runs"][0].pop("dump_file"), d["runs"][0].pop("dump_sha256")))
        result = f.reduce(chunk_rows=1)
        self.assertTrue(result["passed"])
        self.assertTrue(result["stable_under_leave_one_out"])
        self.assertAlmostEqual(result["ensemble"]["kl"]["mean"], 0, places=12)
        self.assertEqual(len(result["cross_pairs"]), 9)
        self.assertEqual(len(result["baseline_pairs"]), 6)
        self.assertEqual(len(result["leave_one_out_cross"]), 9)
        self.assertTrue(result["duplicate_content_hashes"])
        expected = -sum(map(math.log, [.6, .3, .1])) / 3
        self.assertAlmostEqual(result["ensemble"]["baseline_nll"], expected, places=6)
        json.dumps(result, allow_nan=False)

    def test_logmean_probability_not_mean_log_probability(self):
        f = Fixture(self.root, [[.9, .1], [.1, .9], [.5, .5]], [[.5, .5]] * 3)
        r = f.reduce()
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["ensemble"]["baseline_nll"], math.log(2), places=6)
        self.assertGreater(r["mean_run_nll"]["baseline"], math.log(2) + .2)
        self.assertGreater(max(p["kl"]["mean"] for p in r["cross_pairs"]), .1)
        self.assertFalse(r["stable_under_leave_one_out"])

    def test_canceling_candidate_errors_do_not_hide_mean_run_nll_regression(self):
        f = Fixture(self.root, [[.5, .5]] * 3, [[.9, .1], [.1, .9], [.5, .5]])
        r = f.reduce()
        self.assertLess(abs(r["ensemble"]["kl"]["mean"]), 1e-12)
        self.assertGreater(r["mean_run_nll"]["delta"], .2)
        self.assertFalse(r["passed"])

    def test_systematic_shift_fails_without_subtracting_variability(self):
        f = Fixture(self.root, [[.8, .2]] * 3, [[.6, .4]] * 3)
        r = f.reduce()
        expected = .8 * math.log(.8 / .6) + .2 * math.log(.2 / .4)
        self.assertAlmostEqual(r["ensemble"]["kl"]["mean"], expected, places=7)
        self.assertFalse(r["passed"])

    def test_stable_extreme_log_probabilities_and_chunking(self):
        f = Fixture(self.root)
        values = np.tile([0., -10000., -20000.], (3, 1))
        for cohort in ("baseline", "candidate"):
            for i in range(3):
                f.replace_dump(cohort, i, values)
                f.edit(cohort, i, lambda d: d["runs"][0].update(nll=10000.))
        a, b = f.reduce(chunk_rows=1), f.reduce(chunk_rows=3)
        self.assertTrue(a["passed"])
        self.assertEqual(a["ensemble"], b["ensemble"])
        self.assertAlmostEqual(a["ensemble"]["baseline_nll"], 10000.)

    def test_explicit_slot_selection(self):
        f = Fixture(self.root)
        f.edit("baseline", 0, lambda d: d["runs"][0].update(name="candidate"))
        f.baseline[0] += ":candidate"
        self.assertTrue(f.reduce()["passed"])

    def test_reused_reference_and_duplicate_input_are_not_fresh_samples(self):
        f = Fixture(self.root)
        f.edit("baseline", 0, lambda d: d.update(reused_reference="old-result"))
        with self.assertRaisesRegex(ValueError, "not an independent"):
            f.reduce()
        f.edit("baseline", 0, lambda d: d.pop("reused_reference"))
        f.baseline[1] = f.baseline[0]
        with self.assertRaisesRegex(ValueError, "same dump"):
            f.reduce()

    def test_hardlinked_dump_is_not_an_independent_run(self):
        f = Fixture(self.root)
        source = Path(f.baseline[0]) / "reference.f32"
        target = Path(f.baseline[1]) / "reference.f32"
        target.unlink()
        os.link(source, target)
        with self.assertRaisesRegex(ValueError, "same dump inode"):
            f.reduce()

    def test_minimum_balanced_cohort(self):
        f = Fixture(self.root)
        for b, c in ((f.baseline[:2], f.candidate[:2]), (f.baseline, f.candidate[:2])):
            with self.assertRaisesRegex(ValueError, "equal baseline/candidate"):
                reducer.reduce_ensemble(b, c)

    def test_cohort_identity_mismatch(self):
        mutations = [lambda d: d["runs"][0].update(binary_sha256="e" * 64),
                     lambda d: d["runs"][0].update(library_sha256="e" * 64),
                     lambda d: d["configs"][1]["env"].update(MANTIC_PCIE_SHARE="0")]
        for i, change in enumerate(mutations):
            with self.subTest(i=i):
                folder = self.root / str(i)
                folder.mkdir()
                f = Fixture(folder)
                f.edit("candidate", 1, change)
                with self.assertRaisesRegex(ValueError, "within a cohort"):
                    f.reduce()

    def test_wrong_tokens_hash_size_and_missing_candidate_dump_fail_closed(self):
        mutations = [lambda f: (Path(f.baseline[0]) / "tokens.txt").write_text("0,0,0,0,0,0"),
                     lambda f: f.edit("baseline", 0, lambda d: d["runs"][0].update(dump_sha256="0" * 64)),
                     lambda f: (Path(f.baseline[0]) / "reference.f32").write_bytes(b"x"),
                     lambda f: f.edit("candidate", 0, lambda d: d["runs"][0].pop("dump_file")),
                     lambda f: f.edit("baseline", 0, lambda d: d["runs"][0].pop("dump_file"))]
        for i, change in enumerate(mutations):
            with self.subTest(i=i):
                folder = self.root / str(i)
                folder.mkdir()
                f = Fixture(folder)
                change(f)
                with self.assertRaises(ValueError):
                    f.reduce()

    def test_invalid_distribution_or_reported_nll_fails(self):
        for i, values in enumerate((np.full((3, 3), np.nan), np.zeros((3, 3)))):
            folder = self.root / str(i)
            folder.mkdir()
            f = Fixture(folder)
            f.replace_dump("candidate", 0, values)
            with self.assertRaises(ValueError):
                f.reduce()
        folder = self.root / "nll"
        folder.mkdir()
        f = Fixture(folder)
        f.edit("candidate", 0, lambda d: d["runs"][0].update(nll=100))
        with self.assertRaisesRegex(ValueError, "NLL does not match"):
            f.reduce()

    def test_input_mutation_during_reduction_fails(self):
        f = Fixture(self.root)
        original = reducer.logmean
        changed = False

        def mutate_once(logs):
            nonlocal changed
            if not changed:
                path = Path(f.baseline[0]) / "result.json"
                path.write_text(path.read_text() + " ")
                changed = True
            return original(logs)

        with mock.patch.object(reducer, "logmean", side_effect=mutate_once):
            with self.assertRaisesRegex(ValueError, "input changed"):
                f.reduce()

    def test_cli_success_failure_json_and_no_overwrite(self):
        f = Fixture(self.root)
        output = self.root / "nested" / "ensemble.json"
        argv = ["reduce_ds41_scores.py", "--out", str(output)]
        for flag, paths in (("--baseline", f.baseline), ("--candidate", f.candidate)):
            for path in paths:
                argv.extend([flag, path])
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(reducer.main(), 0)
        self.assertTrue(json.loads(output.read_text())["passed"])
        original = output.read_bytes()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reducer.main()
        self.assertEqual(output.read_bytes(), original)
        output.unlink()
        (Path(f.candidate[0]) / "tokens.txt").write_text("invalid")
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(reducer.main(), 1)
        result = json.loads(output.read_text())
        self.assertFalse(result["passed"])
        self.assertIn("invalid token IDs", result["error"])


if __name__ == "__main__":
    unittest.main()
