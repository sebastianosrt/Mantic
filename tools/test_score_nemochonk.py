import unittest

import numpy as np

from tools.score_nemochonk import VOCAB, scores


class TeacherForcing(unittest.TestCase):
    def test_next_token_and_direction(self):
        ref = np.full((2, VOCAB), -100, dtype=np.float32)
        ref[:, :2] = [0, 0]
        trial = ref.copy()
        trial[1, 1] = np.log(3)
        exact, drift = scores(ref, trial, [0, 1])
        self.assertEqual(exact, (True, 0, 0))
        self.assertFalse(drift[0])
        self.assertAlmostEqual(drift[1], np.log(4/3)/2)
        self.assertAlmostEqual(drift[2], np.log(2/3))

    def test_reject_incomplete_or_nonfinite(self):
        row = np.zeros((1, VOCAB), dtype=np.float32)
        with self.assertRaises(ValueError):
            list(scores(row, row, []))
        for token in (-1, VOCAB):
            with self.assertRaises(ValueError):
                list(scores(row, row, [token]))
        row[0, -1] = np.nan
        with self.assertRaises(ValueError):
            list(scores(row, row, [2]))
