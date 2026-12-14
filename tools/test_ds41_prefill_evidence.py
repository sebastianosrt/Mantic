import copy
import unittest

from tools.ds41_prefill_evidence import optimization_evidence


class PrefillEvidenceTests(unittest.TestCase):
    def fixture(self):
        prefill = {"kind": "prefill", "request": 4, "device": 0, "tokens": 130559, "chunk": 32768}
        events = [{"kind": "chunk", "request": 4, "device": 0, "kv_only": True,
                   "join_cut": False, "trim_tail": False} for _ in range(3)]
        events += [{"kind": "chunk", "request": 4, "device": 0, "kv_only": False, "join_cut": True, "trim_tail": True},
                   {"kind": "join_cut_applied", "request": 4, "device": 0, "layer": 20,
                    "position": 127891, "rows": 2668, "discarded_prefix_rows": 29587},
                   {"kind": "tail_trim_applied", "request": 4, "device": 0, "layer": 39,
                    "position": 130431, "rows": 128, "discarded_rows": 127, "physical_end": 130559}]
        env = {"MANTIC_DS41_PREFILL_JOIN_CUT": "1", "MANTIC_DS41_PREFILL_TRIM_TAIL": "1"}
        return prefill, events, env

    def test_long_prefill_requires_only_eligible_tail_not_canonical_chunks(self):
        prefill, events, env = self.fixture()
        result = optimization_evidence(events, prefill, 130560, 0, env)
        self.assertEqual(len(result["join_cut_applied"]), 1)
        self.assertEqual(len(result["tail_trim_applied"]), 1)
        self.assertEqual(len(result["chunks"]), 4)

    def test_planned_join_without_actual_application_is_rejected(self):
        prefill, events, env = self.fixture()
        events = [r for r in events if r["kind"] != "join_cut_applied"]
        with self.assertRaisesRegex(RuntimeError, "no actual eligible native join"):
            optimization_evidence(events, prefill, 130560, 0, env)

    def test_shifted_end_and_ineligible_join_are_rejected(self):
        prefill, events, env = self.fixture()
        changed = copy.deepcopy(events)
        changed[-1]["physical_end"] += 1
        with self.assertRaisesRegex(RuntimeError, "trim interval"):
            optimization_evidence(changed, prefill, 130560, 0, env)
        env["MANTIC_PROMPT_SKIP"] = "0"
        with self.assertRaisesRegex(RuntimeError, "ineligible geometry"):
            optimization_evidence(events, prefill, 130560, 0, env)

    def fallback_fixture(self, rows=32827, cached=0):
        cut = rows - 2668
        prefill = {"kind": "prefill", "request": 5, "device": 0, "tokens": rows, "chunk": 32768}
        events = [{"kind": "tail_trim_fallback", "request": 5, "device": 0, "position": cached,
                   "rows": rows, "cut": cut, "capacity": 32768, "reason": "unjoined_prefix"}]
        starts = list(range(0, cut, 32768)) + list(range(cut, rows, 32768)) + [rows]
        for index, (start, end) in enumerate(zip(starts, starts[1:])):
            events.append({"kind": "chunk", "request": 5, "device": 0, "position": cached + start,
                           "rows": end - start, "chunk_index": index, "chunk_count": len(starts) - 1,
                           "skip_cut": cut, "skip_cut_position": cached + cut, "kv_only": end <= cut,
                           "join_cut": False, "trim_tail": False})
        env = {"MANTIC_DS41_PREFILL_JOIN_CUT": "1", "MANTIC_DS41_PREFILL_TRIM_TAIL": "1"}
        return prefill, events, env

    def test_fallback_for_capacity_and_canonical_cut(self):
        for rows in (32827, 34117, 35436, 65537):
            for cached in (0, 8192):
                prefill, events, env = self.fallback_fixture(rows, cached)
                result = optimization_evidence(events, prefill, cached + rows + 1, cached, env)
                self.assertFalse(result["tail_trim_applied"])
                self.assertFalse(result["join_cut_applied"])

    def test_fallback_cannot_hide_missing_or_unexpected_work(self):
        prefill, events, env = self.fallback_fixture()
        mutations = [events[1:], events + [copy.deepcopy(events[0])], events[:-1]]
        for key, value in (("cut", 30158), ("capacity", 65536), ("reason", "unknown")):
            changed = copy.deepcopy(events)
            changed[0][key] = value
            mutations.append(changed)
        for key, value in (("position", 1), ("rows", 30158), ("trim_tail", True), ("kv_only", False)):
            changed = copy.deepcopy(events)
            changed[1][key] = value
            mutations.append(changed)
        for changed in mutations:
            with self.subTest(events=changed), self.assertRaises(RuntimeError):
                optimization_evidence(changed, prefill, 32828, 0, env)
        # A fallback marker must never excuse losing an otherwise eligible JOIN.
        prefill, events, env = self.fallback_fixture(32767)
        with self.assertRaisesRegex(RuntimeError, "unexpected trim fallback"):
            optimization_evidence(events, prefill, 32768, 0, env)
        prefill, events, env = self.fallback_fixture()
        env["MANTIC_DS41_PREFILL_JOIN_CUT"] = "0"
        with self.assertRaisesRegex(RuntimeError, "unexpected trim fallback"):
            optimization_evidence(events, prefill, 32828, 0, env)


if __name__ == "__main__":
    unittest.main()
