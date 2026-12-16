import copy
import unittest

from tools.assess_ds41_sessions import compare, session_table


def replay():
    rows = [dict(session=0, turn=t, finish="length", generated=5, cached=100 * t, prompt_tokens=1100,
                 waited=False, sent_s=t * 2, done_s=t * 2 + 1, longest_gap_ms=20) for t in range(11)]
    return dict(mode="closed-loop", manifest_sha256="cases", options="seed=17", max_new=5, ask=0, rounds=10,
                engine_sessions=4, run_id="a", binary_sha256={"engine": "version"}, config_sha256="control",
                levels=[dict(sessions=1, cases=["write"], requests=rows)])


class Screening(unittest.TestCase):
    def test_table_measures_last_fresh_start_and_weights_common_intervals(self):
        run = replay()
        level = run["levels"][0]
        level.update(sessions=2, cases=["write", "edit"])
        for r in level["requests"]:
            r.update(first_token_s=.5)
        level["requests"] += [dict(r, session=1, sent_s=r["sent_s"] + .4, first_token_s=.4)
                              for r in level["requests"]]
        level["decode_rounds"] = [
            dict(sessions_with_intervals=2, requests=[dict(cached=100, finish="length")]*2,
                 together=dict(each_tok_s=[5 / time]*2, tokens=10, span_s=time))
            for time in (1, 3)]
        self.assertIn("| 2 | 0.80 s | 2750.0 | 5.00 |", session_table([run]))
        with self.assertRaises(ValueError):
            session_table([run, run])
        level["decode_rounds"][0]["together"] = None
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            session_table([run])

    def test_power_limits_stable_across_levels_and_both_sides(self):
        a = dict(replay(), power_limits_w=[[350], [350]])
        b = dict(a, run_id="b")
        self.assertEqual(compare([(a, b)])[1]["median_change"], 0)
        for samples in ([], [[350]], [[250], [350]], [[250], [250]], [[0], [0]]):
            with self.assertRaisesRegex(ValueError, "power limit"):
                compare([(a, dict(b, power_limits_w=samples))])
        del b["power_limits_w"]
        with self.assertRaisesRegex(ValueError, "power limit"):
            compare([(a, b)])

    def test_includes_queue_and_misses(self):
        a = replay()
        b = copy.deepcopy(a)
        b["run_id"] = "b"
        b["levels"][0]["requests"][-1].update(done_s=25, cached=0, waited=True)
        result = compare([(a, b)])[1]
        self.assertAlmostEqual(result["median_change"], 21/25 - 1)
        self.assertTrue(result["regression"])
        self.assertFalse(result["enough_pairs"])
        self.assertEqual(result["pairs"][0]["candidate"]["misses"], 1)

    def test_unmatched_and_incomplete_replays(self):
        a = replay()
        for changed in (dict(), dict(run_id="b", options="seed=18"), dict(run_id="b", levels=[]),
                        dict(run_id="b", calibration={"accepted": False})):
            with self.assertRaises(ValueError):
                compare([(a, dict(a, **changed))])
        b = copy.deepcopy(a)
        b["run_id"] = "b"
        b["levels"][0]["requests"].pop()
        with self.assertRaises(ValueError):
            compare([(a, b)])

    def test_decode_uses_common_intervals(self):
        a = replay()
        a.update(mode="synchronized", rounds=2)
        a["levels"][0]["turns"] = [dict(sessions_with_intervals=1, requests=[{}],
            together=dict(each_tok_s=[5 / time], tokens=5, span_s=time)) for time in (1, 3)]
        b = copy.deepcopy(a)
        b["run_id"] = "b"
        b["levels"][0]["turns"][1]["together"]["span_s"] = 2
        report = compare([(a, b)])[1]
        self.assertAlmostEqual(report["median_change"], 4/3 - 1)
        self.assertTrue(report["decode_target_observed"])
        b["levels"][0]["turns"][1]["together"] = None
        with self.assertRaises(ValueError):
            compare([(a, b)])
