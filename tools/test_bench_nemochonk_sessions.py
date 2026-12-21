"""Deterministic clock and transport checks for the overlap and turn metrics."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.bench_nemochonk import draft_modes
from tools.bench_nemochonk_sessions import Bench


class Replay(Bench):
    def __init__(self, directory, events):
        self.body = [21, 22, 23]
        self.serial = 0
        self.directory = directory
        self.events = iter(events)

    def send(self, group):
        for a in group:
            a["sent"] = 2 if a["rid"] == "2" else 0
            del a["line"]

    def receive(self):
        return next(self.events)


class TestSessionRates(unittest.TestCase):
    def test_paired_modes_match_the_drafter(self):
        for boundary in (None, 2048):
            modes = draft_modes("dmtp5", boundary)
            self.assertEqual((modes[0], modes[-1]), ("off", "auto"))
            self.assertEqual(modes[-2], "linear depth=6")
            self.assertTrue(all(mode.startswith("linear ") for mode in modes[1:-1]))
            self.assertIn("tree depth=7", draft_modes("dflash2", boundary))

    def test_default_sampler_applies_to_controls_and_joint_requests(self):
        bench = Replay(None, [])
        bench.sampling = "default"
        for sampled in (False, True):
            req = bench.request(2, 128, 16, sampled=sampled)
            self.assertTrue(req["sampled"])
            self.assertIn("temperature=1 top_p=1 top_k=0 min_p=0.005 seed=44", req["line"])

    def test_arrival_counts_through_last_completion(self):
        events = [(i / 4, "@1 T 42") for i in range(1, 9)]
        events.extend([(2.5, "@2 BLOCK 0 1"), (3, "@1 T 42"),
                       (4, "@1 DONE 9 512 250 3750 length 0 0 512 0 0 8 0 0 0 1 0 0 0"),
                       (9, "@2 T 42"),
                       (10, "@2 DONE 1 4096 7000 0 length 0 0 0 0 0 0 0 0 0 0 0 0 0")])
        with tempfile.TemporaryDirectory() as folder, patch("time.monotonic", return_value=0):
            b = Replay(Path(folder), events)
            b.run("arrival", [b.request(0, 512, 9)], b.request(1, 4096, 1))
            result = json.loads((b.directory / "results.jsonl").read_text())
        self.assertEqual(result["turns_min"], 12)
        self.assertEqual(result["overlap"]["tokens"], 8)
        self.assertEqual(result["prompt_slices"], 1)
        self.assertEqual(result["streams"][1]["ttft_ms"], 7000)

    def test_arrival_measures_completed_prompt_blocks_during_overlap(self):
        from tools.assess_nemochonk import metrics
        first = dict(times=[0, 1, 2, 3, 4], ttft_ms=10, p95_ms=1, max_ms=2)
        second = dict(first, times=[1, 2, 3, 5])
        incoming = dict(sent=2, times=[6], ttft_ms=4000, blocks=[(3.9, 512, 3)],
                        progress=[(3.5, 512), (4.1, 1024)])
        item = dict(case="arrival", count=2, streams=[first, second, incoming],
                    overlap=None, turns_min=10, prompt_slices=2)
        values = metrics(item)
        self.assertAlmostEqual(values["arrival_1024_ms"], 2100)
        self.assertEqual(values["arrival_1024_during_overlap"], 0)
        self.assertEqual(values["overlap_p95_gap_ms"], 2000)
        self.assertEqual(values["overlap_max_gap_ms"], 2000)
        self.assertEqual(values["overlap_prompt_tokens"], 512)
        self.assertEqual(values["overlap_prompt_tok_s"], 256)
        self.assertEqual(values["overlap_output_tok_s"], 1.5)
        self.assertEqual(values["overlap_client_1_tok_s"], 1)
        self.assertEqual(values["overlap_client_2_tok_s"], 0.5)
        incoming["times"] = [3]
        values = metrics(item)
        self.assertEqual(values["overlap_prompt_tokens"], 0)
        incoming["times"] = [2]
        with self.assertRaisesRegex(ValueError, "No generation"):
            metrics(item)

    def test_sustained_requires_every_decoder_to_outlast_arrival(self):
        class Fixture(Replay):
            last = 3

            def run(self, case, group, arrival=None, **meta):
                if case == "fresh":
                    return group
                for item in group:
                    item.update(times=[1, 3], reused=meta["size"], peak=len(group))
                group[0]["times"][-1] = self.last
                arrival.update(times=[2], reused=0)
                return group + [arrival]

        fixture = Fixture(None, [])
        with patch("tools.bench_nemochonk_sessions.agent_tail", return_value=[4, 34, 35]):
            fixture.sustained(None, None, [4096], 1, 512)
            fixture.last = 1.5
            with self.assertRaisesRegex(RuntimeError, "outlasted"):
                fixture.sustained(None, None, [4096], 1, 512)

    def test_stop_sent_only_to_arrival(self):
        events = [(i / 4, "@1 T 42") for i in range(1, 9)]
        events.extend([(2.5, "@2 BLOCK 512 1"), (2.6, "@2 BLOCK 512 2"),
                       (2.7, "@2 DONE 0 4096 700 0 cancel 0 0 0 0 0 0 0 0 0 0 0 0 0"),
                       (3, "@1 T 42"),
                       (4, "@1 DONE 9 512 250 3750 length 0 0 512 0 0 8 0 0 0 1 0 0 0")])
        with tempfile.TemporaryDirectory() as folder, patch("time.monotonic", return_value=0):
            b = Replay(Path(folder), events)
            b.process = SimpleNamespace(stdin=io.StringIO())
            group = b.run("cancel", [b.request(0, 512, 9)], b.request(1, 4096, 8), cancel_arrival=True)
        self.assertEqual(b.process.stdin.getvalue(), "STOP 2\n")
        self.assertEqual([a["finish"] for a in group], ["length", "cancel"])

    def test_capacity_carries_forward_each_generated_answer(self):
        class Fixture(Replay):
            def run(self, case, group, **meta):
                for stream in group:
                    agent = stream["agent"]
                    ids = list(map(int, stream["line"].split()[-1].split(",")))
                    self.assertions.assertEqual(len(ids), meta["size"])
                    self.assertions.assertEqual(ids[-3:], [4, 34, 35])
                    reused = len(ids)
                    if case == "warm":
                        prior = self.history.get(agent, [])
                        reused = max(0, len(prior)-2)
                        if prior:
                            self.assertions.assertEqual(ids[:reused], prior[:-2])
                            self.assertions.assertEqual(ids[reused:reused+4], [101+agent, 42, 2, 3])
                        self.history[agent] = ids
                    else:
                        self.assertions.assertEqual(self.history[agent], ids)
                    stream.update(reused=reused, times=[1, 2], tokens=[101+agent, 42], peak=len(group))
                return group

        fixture = Fixture(None, [])
        fixture.assertions = self
        fixture.history = {}
        with patch("tools.bench_nemochonk_sessions.agent_tail", return_value=[4, 34, 35]):
            fixture.capacity(None, None, [512, 1024], 1, 2)
        self.assertEqual(len(fixture.history), 4)

    def test_capacity_repeats_the_last_32_tokens(self):
        windows = []

        class Fixture(Replay):
            def request(self, agent, length, tokens, **kwargs):
                return dict(length=length, tokens=[42] * tokens)

            def run(self, case, group, **meta):
                reused = {"warm": 0, "fill": 261118}.get(case, meta["size"])
                for stream in group:
                    stream.update(reused=reused, times=[1, 2], peak=len(group))
                if case == "full":
                    windows.append([s["length"] + len(s["tokens"]) for s in group])
                return group

        with patch("tools.bench_nemochonk_sessions.agent_tail", return_value=[4, 34, 35]):
            Fixture(None, []).capacity(None, None, [261120], 3, 96)
        self.assertEqual(windows, [[262144] * 4] * 3)

    def test_matrix(self):
        from tools.assess_nemochonk import case_matrix
        plan = dict(suite="throughput", lengths=[4096, 32768], sessions=4, repeats=3, arrivals=True)
        self.assertEqual(len(list(case_matrix(plan))), 63)
        plan.update(suite="sustained", repeats=1, lengths=[4096])
        self.assertEqual(len(list(case_matrix(plan))), 6)
        plan.update(suite="capacity", lengths=[65536, 131072, 261120])
        self.assertEqual(len(list(case_matrix(plan))), 29)

    def test_drafter_comparison_keeps_precision_and_asset_checks(self):
        from tools.assess_nemochonk import target_plan
        from tools.nemochonk import DMTP, pins
        base = dict(native=["--drafter", "DFlash2"], assets=pins({}))
        mtp = dict(native=["--drafter", DMTP], assets=pins({"nemo_drafter": "dmtp5"}))
        self.assertEqual(target_plan(base), target_plan(mtp))
        mtp["native"].append("--quantize")
        self.assertNotEqual(target_plan(base), target_plan(mtp))
        mtp["assets"][DMTP] = "corrupt"
        with self.assertRaises(ValueError):
            target_plan(mtp)
        with self.assertRaises(ValueError):
            target_plan(None)

    def test_manifest(self):
        from tools.assess_nemochonk import case_matrix, compare, run_manifest
        plan = dict(suite="throughput", lengths=[512], tokens=16, sessions=1, repeats=1, arrivals=False)
        with tempfile.TemporaryDirectory() as folder:
            pair = [Path(folder) / name for name in ("base", "stage")]
            for index, directory in enumerate(pair):
                directory.mkdir()
                (directory / "build.json").write_text(json.dumps({"test": index}))
                stream = dict(agent=0, length=512, sampled=False, ids_sha256="fixture", reused=0,
                              tokens=[42], finish="length", ttft_ms=10, p95_ms=0, max_ms=0,
                              sampler="temperature=0", limit=16, options="")
                rows = [dict(case=case, size=size, count=n, rep=rep, streams=[stream], turns_min=6,
                             fresh_tok_s=100, overlap=dict(tok_s=42, each_tok_s=[42]))
                        for size, n, case, rep in case_matrix(plan)]
                results = directory / "results.jsonl"
                results.write_text("\n".join(map(json.dumps, rows)))
                (directory / "run.json").write_text(json.dumps(run_manifest(directory, plan)))
            self.assertTrue(list(compare([pair])))
            manifest = pair[1] / "run.json"
            manifest.write_text(json.dumps(run_manifest(pair[1], {**plan, "tokens": 32})))
            with self.assertRaisesRegex(ValueError, "settings mismatch"):
                list(compare([pair]))
            manifest.write_text(json.dumps(run_manifest(pair[1], plan)))
            results.write_text(results.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                list(compare([pair]))
            for directory in pair:
                (directory / "results.jsonl").write_text(json.dumps(rows[1]))
            with self.assertRaisesRegex(ValueError, "case matrix"):
                list(compare([pair]))

    def test_compare_paired_runs(self):
        from tools.assess_nemochonk import compare
        with tempfile.TemporaryDirectory() as folder:
            pair = [Path(folder) / name for name in ("base", "stage")]
            for index, directory in enumerate(pair):
                directory.mkdir()
                (directory / "build.json").write_text(json.dumps({"test": index}))
                stream = dict(agent=0, length=512, sampled=False, ids_sha256="fixture", reused=0, tokens=[42],
                              finish="length", ttft_ms=10, p95_ms=0, max_ms=0)
                data = dict(case="fresh", size=512, count=1, streams=[stream], turns_min=6,
                            fresh_tok_s=100 + index * 25, overlap=None)
                (directory / "results.jsonl").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Missing completed run"):
                list(compare([pair]))
            results = {r["metric"]: r for r in compare([pair], legacy=True)}
            self.assertEqual(results["prefill_tok_s"]["paired_pct"], 25)
            for key, value in (("tokens", [41]), ("reused", 32), ("ids_sha256", "different"),
                               ("sampler", "temperature=1"), ("limit", 20), ("options", "slice=60")):
                with self.subTest(key=key):
                    data["streams"] = [{**stream, key: value}]
                    (pair[1] / "results.jsonl").write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        list(compare([pair], legacy=True))
