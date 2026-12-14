import tempfile
from pathlib import Path
import unittest

try:
    import numpy as np
    from tools.check_ds41_prefix_reuse import score_comparison
except ModuleNotFoundError as error:
    if error.name != 'numpy': raise
    np = None


@unittest.skipUnless(np is not None, 'NumPy is available in the inference/build container')
class PrefixScores(unittest.TestCase):
    def compare(self, a, b, targets):
        with tempfile.TemporaryDirectory() as directory:
            left, right = Path(directory) / 'a.f32', Path(directory) / 'b.f32'
            np.asarray(a, dtype='<f4').tofile(left); np.asarray(b, dtype='<f4').tofile(right)
            return score_comparison(left, right, targets, vocabulary=4)

    def test_identical_distributions(self):
        result = self.compare([[2, 1, 0, -1]] * 256, [[2, 1, 0, -1]] * 256, [3] * 256)
        self.assertEqual((result['kl'], result['nll_delta']), (0, 0))
        self.assertEqual(len(result['per_position_kl']), 256)

    def test_changed_nonwinning_logits_are_detected_and_targets_are_not_argmax(self):
        result = self.compare([[2, 1, 0, -1]] * 256, [[2, 1, 0, -3]] * 256, [3] * 256)
        self.assertEqual(result['same_top1_fraction'], 1)
        self.assertGreater(result['kl'], .001)
        self.assertGreater(result['nll_delta'], 1)

    def test_incomplete_and_nonfinite_dumps_fail_closed(self):
        for bad in ([[2, 1, 0]], [[2, 1, 0, float('nan')]]):
            with self.assertRaisesRegex(RuntimeError, 'Incomplete or non-finite'):
                self.compare([[2, 1, 0, -1]], bad, [0])

    def test_streamed_blocks_match_full_reference(self):
        rng = np.random.default_rng(101)
        a, b = rng.normal(size=(2, 19, 4)).astype('<f4').astype(np.float64)
        targets = [i % 4 for i in range(19)]
        result = self.compare(a, b, targets)
        for x in (a, b):
            x -= x.max(axis=1, keepdims=True)
            x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
        np.testing.assert_array_equal(result['per_position_kl'], np.sum(np.exp(a) * (a - b), axis=1))
        np.testing.assert_array_equal(result['per_position_nll_delta'], (a - b)[np.arange(19), targets])

    def test_invalid_targets_fail_closed(self):
        for targets in ([], [-1], [4]):
            with self.assertRaisesRegex(RuntimeError, 'Invalid score targets'):
                self.compare([[2, 1, 0, -1]], [[2, 1, 0, -1]], targets)


if __name__ == '__main__':
    unittest.main()
