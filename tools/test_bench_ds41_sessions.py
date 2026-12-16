"""bench_ds41_sessions.py against a fake engine that speaks the multiplexed protocol, and its arithmetic by hand."""
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_ds41_sessions as B  # noqa: E402

# READY ... mux=4; a request emits max_new tokens a FAKE step apart (its own rid in every token), reports the whole
# prompt but its last SUFFIX as cached, and ends with the end-of-sentence token so the next prompt drops it.
FAKE = r"""#!/usr/bin/env python3
import sys, threading, time
out = threading.Lock()
def say(line):
    with out:
        sys.stdout.write(line + "\n"); sys.stdout.flush()
import os
say("READY 65536 stop mux=4")
# FAKE_RESERVE=whole: a request holds prompt + what it asked for of the 65,536 positions and waits while the others
# leave no room (the engine before round 16); unset: what it asks for costs nothing.
room = threading.Condition(); held = [0]; stops = {}
def run(rid, n, prompt):
    need = prompt + n if os.environ.get("FAKE_RESERVE") == "whole" else 0
    with room:
        told = False
        while held[0] + need > 65536:
            if not told:
                say(f"@{rid} NOTE a request waits for room in the context pool ({held[0]} of 65536 positions are reserved by the requests in flight)")
                told = True
            room.wait(.01)
        held[0] += need
    say(f"@{rid} CACHE kind=exact reason=none matched={prompt - 48} reused={max(0, prompt - 48)} fresh=48 restore_ms=0.1")
    made = 0
    for i in range(n - 1):
        if stops[rid].is_set():
            break
        time.sleep(0.004)
        say(f"@{rid} T {1000 + int(rid)}")
        made += 1
    if not stops[rid].is_set():
        say(f"@{rid} T 1")
        made += 1
    say(f"@{rid} DONE {made} {prompt} 2.0 {4.0 * made} {'cancel' if stops[rid].is_set() else 'stop'} 0 0 {max(0, prompt - 48)} 0 0 0")
    with room:
        held[0] -= need
        room.notify_all()
for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    if f[0] == "STOP" and len(f) > 1 and f[1] in stops:
        stops[f[1]].set()
    if f[0] == "GEN":
        rid = next(x[4:] for x in f if x.startswith("rid="))
        stops[rid] = threading.Event()
        threading.Thread(target=run, args=(rid, int(f[1]), len(f[-1].split(","))), daemon=True).start()
"""


class Arithmetic(unittest.TestCase):
    def test_together_counts_the_span_every_answer_was_generating(self):
        a = {"times": [1.0, 2.0, 3.0, 4.0, 5.0]}
        b = {"times": [2.5, 3.5, 4.5, 5.5, 6.5]}
        both = B.together([a, b])
        self.assertAlmostEqual(both["span_s"], 2.5)                 # from b's first token to a's last
        self.assertEqual(both["tokens"], 3 + 2)                     # a: 3.0 4.0 5.0; b: 3.5 4.5
        self.assertAlmostEqual(both["tok_s"], 2.0)
        self.assertEqual([round(v, 2) for v in both["each_tok_s"]], [1.2, 0.8])
        self.assertIsNone(B.together([a, {"times": [9.0, 10.0]}]))  # one after the other: no such span
        self.assertIsNone(B.together([{"times": [1.0]}]))
        self.assertIsNone(B.together([a, {"times": [4.0]}]))
        self.assertIsNone(B.together([a, {"times": []}]))

    def test_the_next_prompt_goes_on_with_the_answer_and_a_stretch_of_the_case(self):
        case = list(range(5000))
        prompt = B.next_prompt(case, [7, 8, 9], [20, 21, B.EOS], 0)
        self.assertEqual(prompt[:5], [7, 8, 9, 20, 21])
        self.assertEqual(prompt[5:], case[1024:1024 + B.SUFFIX_TOKENS])
        self.assertNotEqual(B.next_prompt(case, [7], [20], 1)[2:], prompt[5:])    # another stretch every round
        self.assertEqual(B.next_prompt(case, [7], [], 0)[:1], [7])

    def test_the_longest_gap(self):
        self.assertAlmostEqual(B.longest_gap([1.0, 1.5, 3.0, 3.2]), 1.5)
        self.assertEqual(B.longest_gap([1.0]), 0.0)


class FakeRun(unittest.TestCase):
    def test_closed_loop_runs_eleven_turns_with_tool_outputs_per_session(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "fake").write_text(FAKE)
            (root / "config").write_text(json.dumps({"exe": sys.executable, "args": [str(root / "fake")]}))
            cases = [{"name": str(i), "ids": [100+i] * 1200, "tool_results": [[29]*48]*10} for i in range(2)]
            (root / "prompts").write_text(json.dumps({"cases": cases}))
            with mock.patch.object(B.subprocess, "check_output", side_effect=["350.0\n", "250.0\n"]):
                B.main(["--config", str(root / "config"), "--prompts", str(root / "prompts"),
                        "--out", d, "--sessions", "2", "--max-new", "3", "--closed-loop",
                        "--record-power-limit", "--decode-rounds", "2"])
            record = json.loads((root / "sessions.json").read_text())
            self.assertEqual(record["power_limits_w"], [[350.0], [250.0]])
            self.assertEqual(record["mode"], "closed-loop")
            self.assertNotIn("experiment", record)
            self.assertNotIn("overrides", record)
            self.assertNotIn("env", json.loads((root / "config").read_text()))
            level = record["levels"][0]
            rows = level["requests"]
            self.assertEqual(len(rows), 22)
            for i, row in enumerate(rows):
                self.assertEqual(row["session"], i // 11)
                self.assertEqual(row["prompt_tokens"], 1200 + (i % 11)*51)
                if i % 11:
                    self.assertGreaterEqual(row["sent_s"], rows[i-1]["done_s"])
            summary = level["summary"]
            self.assertEqual(len(level["decode_rounds"]), 2)
            self.assertEqual(level["decode_rounds"][0]["requests"][0]["prompt_tokens"], 1200 + 10*51 + 50)
            last_first = max(r["sent_s"] + r["first_token_s"] for r in rows if r["turn"] == 0)
            self.assertAlmostEqual(summary["all_first_tokens_s"], last_first)
            self.assertAlmostEqual(summary["effective_prefill_tok_s"], 96 / last_first)
            self.assertEqual(summary["unexpected_initial_hits"], 2)
            self.assertEqual(summary["cache_misses"], 0)
            self.assertAlmostEqual(summary["turns_per_min"], 22*60/max(r["done_s"] for r in rows))
            self.assertAlmostEqual(summary["output_tok_s"], 66/summary["elapsed_s"])

    def test_reject_incomplete_tool_replay_and_forcing(self):
        case = {"ids": [1], "tool_results": [[1]] * 9}
        with self.assertRaises(ValueError):
            B.run_closed_loop(None, [case], 1, 2, "")
        case["tool_results"].append([2])
        with self.assertRaises(ValueError):
            B.run_closed_loop(None, [case], 1, 2, "fresh=1")

    def test_levels_run_and_the_table_is_written(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            exe = d / "fake"
            exe.write_text(FAKE)
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
            (d / "config.json").write_text(json.dumps({"exe": sys.executable, "args": [str(exe)], "cwd": str(d)}))
            cases = [{"name": "case-%d" % i, "ids": [100 + i] + list(range(2, 2000))} for i in range(3)]
            (d / "prompts.json").write_text(json.dumps({"cases": cases}))
            rc = B.main(["--config", str(d / "config.json"), "--prompts", str(d / "prompts.json"), "--out", str(d / "out"),
                         "--sessions", "1,3", "--rounds", "2", "--max-new", "40", "--options", "temperature=0"])
            self.assertEqual(rc, 0)
            record = json.loads((d / "out/sessions.json").read_text())
            self.assertEqual([lv["sessions"] for lv in record["levels"]], [1, 3])
            self.assertEqual(record["engine_sessions"], 4)
            three = record["levels"][1]
            self.assertEqual(len(three["turns"]), 2)
            for turn in three["turns"]:
                self.assertEqual([q["generated"] for q in turn["requests"]], [40, 40, 40])
                self.assertEqual(turn["expected_sessions"], 3)
                self.assertEqual(turn["sessions_with_intervals"], 3)
                self.assertIsNotNone(turn["together"])
                self.assertEqual(len(turn["together"]["each_tok_s"]), 3)
            # the second round's prompts went on with the first round's answers (their last token dropped)
            first, second = (t["requests"][0]["prompt_tokens"] for t in three["turns"])
            self.assertEqual(second - first, 39 + B.SUFFIX_TOKENS)
            self.assertGreater(three["summary"]["together_tok_s"], record["levels"][0]["summary"]["together_tok_s"])
            self.assertIn("together tok/s", (d / "out/sessions.txt").read_text())

    def test_more_sessions_than_cases_or_than_the_engine_runs_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "config.json").write_text(json.dumps({"exe": "none", "args": []}))
            (d / "prompts.json").write_text(json.dumps({"cases": [{"name": "a", "ids": list(range(2000))}]}))
            with self.assertRaises(SystemExit):
                B.main(["--config", str(d / "config.json"), "--prompts", str(d / "prompts.json"), "--out", str(d / "o"),
                        "--sessions", "2"])


    def ask(self, reserve):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            exe = d / "fake"
            exe.write_text(FAKE)
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
            (d / "config.json").write_text(json.dumps({"exe": sys.executable, "args": [str(exe)], "cwd": str(d),
                                                       "env": {"FAKE_RESERVE": reserve}}))
            cases = [{"name": "case-%d" % i, "ids": [100 + i] + list(range(2, 2000))} for i in range(3)]
            (d / "prompts.json").write_text(json.dumps({"cases": cases}))
            rc = B.main(["--config", str(d / "config.json"), "--prompts", str(d / "prompts.json"), "--out", str(d / "out"),
                         "--sessions", "3", "--rounds", "2", "--max-new", "30", "--ask", "30000",
                         "--options", "temperature=0"])
            self.assertEqual(rc, 0)
            return json.loads((d / "out/sessions.json").read_text()), (d / "out/sessions.txt").read_text()

    def test_requests_that_ask_for_more_than_they_write_are_stopped_and_their_waits_counted(self):
        record, text = self.ask("")
        level = record["levels"][0]
        self.assertEqual(record["ask"], 30000)
        for turn in level["turns"]:
            self.assertEqual([(q["finish"], q["waited"]) for q in turn["requests"]], [("cancel", False)] * 3)
            for q in turn["requests"]:               # (stopped at 30: a token or two more were on their way)
                self.assertTrue(30 <= q["generated"] <= 34, q["generated"])
            self.assertIsNotNone(turn["together"])
        self.assertEqual((level["summary"]["waited"], level["summary"]["requests"]), (0, 6))
        self.assertIn("0/6", text)
        # an engine that reserves what was asked: two of the three fit (2 x 32K of 65,536), the third waits
        record, text = self.ask("whole")
        level = record["levels"][0]
        self.assertEqual(level["summary"]["waited"], 2)
        self.assertEqual(sorted(q["waited"] for q in level["turns"][0]["requests"]), [False, False, True])
        self.assertIn("2/6", text)


if __name__ == "__main__":
    unittest.main()
