import copy
import unittest

from tools import ds41_coding as coding


class CodingContracts(unittest.TestCase):
    def fixture(self):
        manifest = {"cases": [{"name": name, "ids": [1, 2]} for name in sorted(coding.TASKS)]}
        result = {"passed": True, "engine_exit_code": 0, "warmups": 0, "repetitions": 1, "reuse": False,
                  "runs": [{"name": name, "warmup": False, "repetition": 0, "sampling": dict(coding.SAMPLING),
                            "cached_tokens": 0, "prompt_tokens": 2, "prompt_ids_sha256": coding.ids_hash([1, 2]),
                            "requested_output_tokens": 2048, "finish": "stop", "output_tokens": 1,
                            "output_ids": [3], "output_sha256": coding.ids_hash([3])} for name in sorted(coding.TASKS)]}
        return manifest, result

    def test_complete_suite_and_short_natural_answers(self):
        self.assertEqual(len(coding.checked_runs(*self.fixture())), 164)

    def test_missing_duplicate_retry_or_changed_budget_rejected(self):
        manifest, result = self.fixture()
        for mutate in (lambda d: d["runs"].pop(), lambda d: d["runs"].append(d["runs"][0]),
                       lambda d: d.update(repetitions=2), lambda d: d.update(reuse=True),
                       lambda d: d["runs"][0].update(requested_output_tokens=128),
                       lambda d: d["runs"][0].update(finish="cancel"),
                       lambda d: d["runs"][0].update(sampling=dict(coding.SAMPLING, temperature=1)),
                       lambda d: d["runs"][0].update(prompt_ids_sha256="changed"),
                       lambda d: d["runs"][0].update(output_ids=[4])):
            changed = copy.deepcopy(result)
            mutate(changed)
            with self.assertRaises(ValueError):
                coding.checked_runs(manifest, changed)


if __name__ == "__main__":
    unittest.main()
