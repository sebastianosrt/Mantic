"""NemoChonk's use of the shared closed-loop measurement protocol."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from tools import bench_nemochonk_agent as bench


class RecordingEngine:
    def __init__(self):
        self.calls = []

    def generate(self, ids, limit, options, **kwargs):
        now = len(self.calls) * 10
        self.calls.append((ids.copy(), options))
        # The native engine consumes EOS without emitting it. Token 1 is
        # Tekken's BOS and must not be interpreted as DeepSeek's EOS here.
        return dict(ids=[5, 1], times=[now + 1, now + 2], sent=now, done=now + 3,
                    finish="stop", cached=0 if "fresh=1" in options else 32, prompt_tokens=len(ids),
                    prefill_ms=1000, decode_ms=1000, waited=False, expert_hits=0, expert_routes=0,
                    drafted=0, accepted=0)


class AgentReplay(unittest.TestCase):
    def setUp(self):
        self.case = dict(name="test", ids=[1] + [10] * 1199, tool_results=[[9, i, 8] for i in range(10)])

    def test_only_the_initial_request_bypasses_cache_and_tekken_eos_separates_answers(self):
        engine = RecordingEngine()
        level = bench.run_closed_loop(engine, [self.case], 1, bench.MAX_NEW, bench.OPTIONS,
                                      say=lambda line: None, decode_rounds=3, eos=bench.EOS, fresh_first=True)
        warmup, first, *rest = engine.calls
        self.assertIn("fresh=1", warmup[1])
        self.assertIn("fresh=1", first[1])
        self.assertEqual(len(rest), 13)
        self.assertTrue(all(opts == bench.OPTIONS for _, opts in rest))
        self.assertEqual(rest[0][0], first[0] + [5, 1, 2, 9, 0, 8])
        self.assertEqual(rest[10][0], rest[9][0] + [5, 1] + [10] * 48)
        self.assertEqual(level["summary"]["cache_misses"], 0)
        self.assertEqual(level["summary"]["aggregate_decode_tok_s"], 1)
        self.assertAlmostEqual(level["summary"]["turns_per_min"], 660 / 103)
        bench.check_history(level)
        last = level["decode_rounds"][-1]["requests"][0]
        last["cached"] = last["prompt_tokens"]
        with self.assertRaisesRegex(ValueError, "synchronized"):
            bench.check_history(level)
        level["requests"][1]["cached"] = 1201
        with self.assertRaisesRegex(ValueError, "timed"):
            bench.check_history(level)

    def test_reset_requires_four_distinct_resident_prompts(self):
        engine = Mock()
        engine.generate.return_value = {"cached": 64}
        bench.reset_histories(engine)
        calls = engine.generate.call_args_list
        self.assertEqual(len(calls), 8)
        warm = {tuple(call.args[0]) for call in calls[:4]}
        self.assertEqual(len(warm), 4)
        self.assertEqual(warm, {tuple(call.args[0]) for call in calls[4:]})
        self.assertTrue(all("fresh=1" in call.args[2] for call in calls[:4]))
        self.assertTrue(all("fresh" not in call.args[2] for call in calls[4:]))
        engine.generate.return_value = {"cached": 0}
        with self.assertRaisesRegex(RuntimeError, "replace all four"):
            bench.reset_histories(engine)

    def test_longest_replay_reserves_every_answer_tool_result_and_decode_round(self):
        required = 1200 + 14 * 192 + 10 * (1 + 3) + 3 * 48
        self.assertEqual(bench.context_needed(self.case), required)
        with tempfile.TemporaryDirectory() as d:
            for slots, context in [(4, required - 1), (3, required)]:
                with self.assertRaisesRegex(ValueError, "four sessions"):
                    bench.measure(dict(nemochonk_sessions=slots, max_context=context), [self.case] * 4, Path(d))


if __name__ == "__main__":
    unittest.main()
