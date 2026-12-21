"""Both engines must report the same unit of decode time."""
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.bench_nemo_solo import measure


class SoloTiming(unittest.TestCase):
    def test_only_intervals_between_emitted_tokens_are_timed(self):
        for suffix in ("", " 5 10 2 0.3 0.4 0 1 32 0 0"):
            with self.subTest(suffix=suffix), patch("tools.bench_nemo_solo.time.monotonic",
                                                    side_effect=[2, 5, 6, 6.5]):
                lines = f"PP 2 2 0 0\nT 32\nT 7\nT 8\nDONE 3 2 3000 1550 length 1 3 0{suffix}\n"
                proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(lines))
                record = measure(proc, dict(name="example", ids=[1, 42]), "fresh=1", 3)
                self.assertEqual(proc.stdin.getvalue(), "GEN 3 temperature=0 fresh=1 1,42\n")
                self.assertEqual(record["n"], 2)
                self.assertEqual(record["seconds"], 1.5)
                self.assertEqual(record["first_ms"], 3000)

    def test_partial_or_mismatched_completions_are_rejected(self):
        for reply in ("T 1\n", "ERR prompt_exceeds_ctx\n",
                      "T 1\nDONE 2 2 1 1 length 0 0 0\n", "T 1\nDONE 1 3 1 1 length 0 0 0\n"):
            with self.subTest(reply=reply), self.assertRaises(RuntimeError):
                proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(reply))
                measure(proc, dict(name="example", ids=[1, 42]), "", 2)
