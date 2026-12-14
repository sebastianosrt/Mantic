import unittest

from score_ds41_prefill import parse_score, score_environment


class ScoreContract(unittest.TestCase):
    def test_frozen_reference_uses_original_control_names(self):
        env, prefix = score_environment({'reference_namespace': 'strata'}, 0, 4096, 'ref', 'dump')
        self.assertEqual(prefix, 'STRATA_')
        self.assertEqual(env['STRATA_GLM_SCORE_DUMP'], 'dump')
        self.assertEqual(env['STRATA_GLM_SCORE_PREFILL'], 'required')
        self.assertNotIn('MANTIC_SCORE_DUMP', env)
        with self.assertRaises(ValueError):
            score_environment({'reference_namespace': 'strata'}, 1, 4096, 'ref', 'dump')

    line = "SCORE 64 tokens: nll 2.12345 ppl 8.36 top1 25%"
    timing = " | 1.0 ms/token (token path 1) | cpu lane 1 experts\n"

    def test_baseline(self):
        self.assertEqual(parse_score(self.line + self.timing, 64), {"tokens": 64, "nll": 2.12345})

    def test_candidate(self):
        row = parse_score(self.line + " | vs ref: KL 0.000123 (max 0.0010), same top token 99%" + self.timing,
                          64, reference=True)
        self.assertEqual(row["kl"], 0.000123)
        self.assertEqual(row["kl_max"], 0.001)

    def test_fail_closed(self):
        for text, count, ref in [(self.line + self.timing, 63, False),
                                 (self.line + self.timing, 64, True),
                                 ((self.line + self.timing) * 2, 64, False),
                                 (self.line.replace("2.12345", "nan") + self.timing, 64, False),
                                 ("ERR prefill\n", 64, False)]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_score(text, count, reference=ref)


if __name__ == "__main__":
    unittest.main()
