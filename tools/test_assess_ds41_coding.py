import unittest
import hashlib
import json
from pathlib import Path
import tempfile

from tools import assess_ds41_coding as coding


def result(base=150, plus=140):
    return {"hash": "fixed-dataset", "sanitizer": "official evalplus.sanitize.sanitize",
            "pass_at_k": {"base": {"pass@1": base / 164}, "plus": {"pass@1": plus / 164}},
            "eval": {f"HumanEval/{i}": [{"task_id": f"HumanEval/{i}", "base_status": "pass" if i < base else "fail",
                       "plus_status": "pass" if i < plus else "fail"}] for i in range(164)}}


class CodingQualityGate(unittest.TestCase):
    def rewrite_manifest(self, legacy):
        exe = "/reference/strata" if legacy else "/mantic/mantic-engine"
        library = "/reference/libabyss_igpu.so" if legacy else "/mantic/libmantic_igpu.so"
        prefix = "STRATA_" if legacy else "MANTIC_"
        expert = "STRATA_GLM_" if legacy else "MANTIC_"
        return {"config": {"exe": exe, "args": ["--glm-pack", "/owned/pack"],
                           "reference_namespace": "strata" if legacy else "mantic", "env": {}},
                "environment_overrides": {expert + "IGPU_LIB": library,
                                          expert + "IGPU": "1", prefix + "DS41_CACHE_GENERATED": "1"},
                "binary_sha256": {exe: "a" * 64, library: "b" * 64}}

    def test_frozen_rewrite_normalizes_namespace_and_library_path_only(self):
        frozen = {"strata": "a" * 64, "libabyss_igpu.so": "b" * 64}
        baseline, candidate = (self.rewrite_manifest(value) for value in (True, False))
        expected = coding.rewrite_contract(baseline, "baseline", frozen)
        self.assertEqual(expected, coding.rewrite_contract(candidate, "candidate", frozen))
        candidate["environment_overrides"]["MANTIC_DS41_CACHE_GENERATED"] = "0"
        self.assertNotEqual(expected, coding.rewrite_contract(candidate, "candidate", frozen))

    def test_frozen_rewrite_refuses_foreign_binary_or_library(self):
        frozen = {"strata": "a" * 64, "libabyss_igpu.so": "b" * 64}
        for key in ("/reference/strata", "/reference/libabyss_igpu.so"):
            manifest = self.rewrite_manifest(True)
            manifest["binary_sha256"][key] = "c" * 64
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "frozen Abyss"):
                coding.rewrite_contract(manifest, "baseline", frozen)

    def test_rewrite_candidate_cannot_use_legacy_namespace(self):
        with self.assertRaisesRegex(ValueError, "only the baseline"):
            coding.rewrite_contract(self.rewrite_manifest(True), "candidate", {})

    def test_conflicting_namespaces_cannot_hide_changed_controls(self):
        manifest = self.rewrite_manifest(True)
        manifest["environment_overrides"]["MANTIC_DS41_CACHE_GENERATED"] = "0"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            coding.rewrite_contract(manifest, "baseline", {"strata": "a" * 64, "libabyss_igpu.so": "b" * 64})

    def test_stricter_threshold_applies_to_both_scores(self):
        report = coding.compare(result(156, 144), result(149, 137), .95)
        self.assertTrue(report["passed"])
        self.assertEqual(report["minimum_retained_fraction"], .95)
        self.assertEqual(report["metrics"]["base"]["minimum_passed"], 149)
        self.assertEqual(report["metrics"]["plus"]["minimum_passed"], 137)
        self.assertFalse(coding.compare(result(156, 144), result(148, 137), .95)["passed"])
        self.assertFalse(coding.compare(result(156, 144), result(149, 136), .95)["passed"])
        self.assertTrue(coding.compare(result(140, 140), result(133, 133), .95)["passed"])

    def test_invalid_retention_threshold_is_rejected(self):
        for threshold in (0, -.1, 1.01, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                coding.compare(result(), result(), threshold)

    def test_ratio_uses_current_baseline_and_rounds_up(self):
        report = coding.compare(result(156, 144), result(141, 130))
        self.assertTrue(report["passed"])
        self.assertEqual(report["metrics"]["plus"]["minimum_passed"], 130)
        self.assertFalse(coding.compare(result(156, 144), result(141, 129))["passed"])
        self.assertFalse(coding.compare(result(156, 144), result(140, 130))["passed"])

    def test_incomplete_or_inconsistent_grading_rejected(self):
        for mutate in (lambda r: r["eval"].pop("HumanEval/0"),
                       lambda r: r["eval"]["HumanEval/0"].append(r["eval"]["HumanEval/0"][0]),
                       lambda r: r["pass_at_k"]["plus"].update({"pass@1": 1.}),
                       lambda r: r["eval"]["HumanEval/0"][0].update(base_status="fail"),
                       lambda r: r.update(hash="other")):
            candidate = result()
            mutate(candidate)
            with self.assertRaises(ValueError):
                coding.compare(result(), candidate)

    def test_score_is_bound_to_completed_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            sides = [Path(temp) / label for label in ("baseline", "candidate")]
            for folder in sides:
                folder.mkdir()
                samples = "".join(json.dumps({"task_id": task, "solution": "pass"}) + "\n"
                                  for task in sorted(coding.TASKS)).encode()
                sample_hash = hashlib.sha256(samples).hexdigest()
                (folder / "samples.jsonl").write_bytes(samples)
                generation = {"passed": True, "engine_exit_code": 0, "binary_sha256": {},
                              "config": {"args": [], "env": {}}, "environment_overrides": {},
                              "prompt_manifest_sha256": "fixed-prompts"}
                raw = json.dumps(generation).encode()
                (folder / "result.json").write_bytes(raw)
                manifest = {"sampling": coding.SAMPLING, "max_tokens": 2048, "reasoning_effort": "none",
                            "samples_sha256": sample_hash, "generation_sha256": hashlib.sha256(raw).hexdigest(),
                            "dataset_sha256": "fixed-data", "manifest_sha256": "fixed-prompts",
                            **{key: generation[key] for key in ("binary_sha256", "config", "environment_overrides")}}
                (folder / "samples.manifest.json").write_text(json.dumps(manifest))
                graded = result()
                graded["samples_sha256"] = sample_hash
                (folder / "eval_results.json").write_text(json.dumps(graded))
            self.assertTrue(coding.assess(*sides)["passed"])
            self.assertEqual(coding.assess(*sides, minimum_retained_fraction=.95)["minimum_retained_fraction"], .95)
            (sides[1] / "samples.jsonl").write_bytes(b'{"task_id":"HumanEval/0","solution":"pass"}\n')
            with self.assertRaisesRegex(ValueError, "missing or duplicated"):
                coding.assess(*sides)
            (sides[1] / "samples.jsonl").write_bytes(samples)
            generation["passed"] = False
            (sides[1] / "result.json").write_text(json.dumps(generation))
            with self.assertRaisesRegex(ValueError, "changed after sample export"):
                coding.assess(*sides)
            raw = (sides[1] / "result.json").read_bytes()
            manifest["generation_sha256"] = hashlib.sha256(raw).hexdigest()
            (sides[1] / "samples.manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "did not finish"):
                coding.assess(*sides)


if __name__ == "__main__":
    unittest.main()
