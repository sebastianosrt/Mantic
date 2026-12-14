import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import record_ds41_usage as tool
    from .record_ds41_usage import read_usage
except ImportError:
    import record_ds41_usage as tool
    from record_ds41_usage import read_usage

LAYERS, EXPERTS = 3, 8


def encode(text):
    return [ord(c) % 97 for c in text]


class FakeEngine:
    """Counts one route a prompt token in every layer, on expert (token % EXPERTS), and saves after each request."""
    def __init__(self, config, environment, directory, context, args, record):
        self.live = Path(environment["MANTIC_USAGE"])
        self.environment = environment
        self.counts = np.zeros((LAYERS, EXPERTS))
        directory.mkdir()
        self.requests = []

    def ready(self):
        pass

    def generate(self, name, ids, maximum, expected_cached=None):
        produced = [(ids[-1] + k + 1) % 97 for k in range(maximum)]
        for token in ids + produced:
            self.counts[:, token % EXPERTS] += 1
        tool.write_usage(self.live, self.counts)
        self.requests.append(name)
        return {"output_tokens": maximum, "output_ids": produced, "finish": "length", "prefill_ms": 1.0, "decode_ms": 1.0}

    def quit(self):
        pass

    def close(self):
        pass


def arguments(directory, cases, **extra):
    config = directory / "config.json"
    config.write_text(json.dumps({"args": ["--max-context", "4096"], "env": {"MANTIC_USAGE": "0"}}))
    base = dict(config=config, cases=cases, slices=None, out=directory / "out", layers=LAYERS, experts=EXPERTS, spec=1,
                fixture=None, min_targets=4, request_timeout=5)
    base.update(extra)
    return argparse.Namespace(**base)


class RecordUsageTest(unittest.TestCase):
    def test_corpus_packs_whole_files_and_leaves_scoring_sources_out(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            texts = {f"f{i}.py": f"def f{i}():\n    return {i}\n" * 6 for i in range(8)}
            for name, text in texts.items():
                (root / name).write_text(text)
            (root / "copy.py").write_text(texts["f0.py"])            # the same content twice: once
            (root / "binary.py").write_bytes(b"\xff\xfe\x00")       # not text: skipped
            held = hashlib.sha256(texts["f3.py"].encode()).hexdigest()
            manifest = tool.build_corpus(encode, {"code": list(root.glob("*.py"))}, 300, 100000, excluded={held})
            cases = manifest["cases"]
            used = [h for c in cases for h in c["source_sha256"]]
            self.assertEqual(len(used), 7)
            self.assertEqual(len(set(used)), 7)
            self.assertNotIn(held, used)
            self.assertTrue(all(len(c["ids"]) <= 300 and c["tokens"] == 1 and c["slice"] == "code" for c in cases))
            self.assertGreater(len(cases), 1)
            # a budget stops the slice early, and a file longer than a prompt gives its head
            small = tool.build_corpus(encode, {"code": list(root.glob("*.py"))}, 64, 64)
            self.assertEqual(len(small["cases"]), 1)
            self.assertEqual(len(small["cases"][0]["ids"]), 64)
            with self.assertRaisesRegex(RuntimeError, "no usable file"):
                tool.build_corpus(encode, {"code": [root / "binary.py"]}, 300, 1000)

    def test_chat_renders_every_conversation_with_its_options(self):
        seen = []

        def render(messages, tools=None, **options):
            seen.append((tools, options))
            return "|".join(m["content"] for m in messages)

        talks = [{"name": "a", "slice": "chat", "messages": [{"role": "user", "content": "hello"}]},
                 {"name": "b", "slice": "tools", "messages": [{"role": "user", "content": "list files"}],
                  "tools": [{"name": "ls"}], "template": {"enable_thinking": False}, "tokens": 9}]
        manifest = tool.build_chat(render, encode, talks, 32)
        self.assertEqual([c["tokens"] for c in manifest["cases"]], [32, 9])
        self.assertEqual(manifest["cases"][0]["ids"], encode("hello"))
        self.assertEqual(seen[1], ([{"name": "ls"}], {"enable_thinking": False}))
        with self.assertRaisesRegex(RuntimeError, "repeat"):
            tool.build_chat(render, encode, talks + [talks[0]], 32)

    def test_run_keeps_the_routes_each_slice_added(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cases = root / "cases.json"
            cases.write_text(json.dumps({"cases": [
                {"name": "p0", "slice": "code", "ids": [0, 1, 2, 3], "tokens": 1},
                {"name": "c0", "slice": "chat", "ids": [8, 9], "tokens": 6},
                {"name": "p1", "slice": "code", "ids": [4, 5], "tokens": 1}]}))
            args = arguments(root, [cases], fixture=root / "generated.json")
            with patch.object(tool, "Engine", FakeEngine):
                result = tool.run(args)
            self.assertTrue(result["completed"])
            # a slice runs as one block of requests, in the order the slices first appear
            self.assertEqual([r["name"] for r in result["requests"]], ["p0", "p1", "c0"])
            code = read_usage(root / "out/code.txt", LAYERS, EXPERTS)
            chat = read_usage(root / "out/chat.txt", LAYERS, EXPERTS)
            self.assertEqual(code.sum(axis=1).tolist(), [8.0] * LAYERS)      # 4 + 1 and 2 + 1 tokens
            self.assertEqual(chat.sum(axis=1).tolist(), [8.0] * LAYERS)      # 2 + 6 tokens
            total = read_usage(root / "out/live-usage.txt", LAYERS, EXPERTS)
            np.testing.assert_array_equal(code + chat, total)
            self.assertEqual(result["slices"]["chat"]["output_tokens"], 6)
            # only the request that generated becomes a scoring case: its prompt, then the engine's tokens
            fixture = json.loads((root / "generated.json").read_text())["cases"]
            self.assertEqual([c["name"] for c in fixture], ["c0"])
            self.assertEqual((fixture[0]["prefix_tokens"], fixture[0]["scored_tokens"]), (2, 6))
            self.assertEqual(fixture[0]["ids"][:2], [8, 9])

    def test_run_refuses_an_existing_directory_and_an_oversized_case(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cases = root / "cases.json"
            cases.write_text(json.dumps({"cases": [{"name": "big", "slice": "code", "ids": [1] * 5000, "tokens": 1}]}))
            with patch.object(tool, "Engine", FakeEngine):
                with self.assertRaisesRegex(RuntimeError, "exceeds the context"):
                    tool.run(arguments(root, [cases]))
                cases.write_text(json.dumps({"cases": [{"name": "ok", "slice": "code", "ids": [1, 2], "tokens": 1}]}))
                (root / "out").mkdir()
                with self.assertRaises(FileExistsError):
                    tool.run(arguments(root, [cases]))

    def test_profile_blends_the_slices_shares_by_weight(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            a, b = np.zeros((LAYERS, EXPERTS)), np.zeros((LAYERS, EXPERTS))
            a[:, 0], a[:, 1] = 900, 100          # a large slice that wants expert 0
            b[:, 2] = 10                          # a small one that wants expert 2 only
            b[2, :] = 0                           # ... and never reaches the last layer
            tool.write_usage(root / "a.txt", a)
            tool.write_usage(root / "b.txt", b)
            args = argparse.Namespace(usage=[("a", (root / "a.txt", 1.0)), ("b", (root / "b.txt", 3.0))], out=root / "prior.txt",
                                      layers=LAYERS, experts=EXPERTS, report=[1, 2])
            report = tool.profile(args)
            rows = [list(map(float, line.split())) for line in (root / "prior.txt").read_text().splitlines()]
            self.assertEqual([int(r[0]) for r in rows], list(range(LAYERS)))
            # a slice counts by its shares, not by its size: weight 3 on expert 2 beats 0.9 on expert 0
            self.assertEqual([round(v / 1e6, 3) for v in rows[0][1:4]], [0.225, 0.025, 0.75])
            self.assertEqual([round(v / 1e6, 3) for v in rows[2][1:4]], [0.9, 0.1, 0.0])
            self.assertEqual(report["share_of_the_best"]["1"], round((0.75 + 0.75 + 0.9) / 3, 4))
            with self.assertRaisesRegex(ValueError, "never overwritten"):
                tool.profile(args)

    def test_usage_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as raw:
            counts = np.zeros((LAYERS, EXPERTS))
            counts[0, 3], counts[2, 7] = 5, 12
            tool.write_usage(Path(raw) / "u.txt", counts)
            np.testing.assert_array_equal(read_usage(Path(raw) / "u.txt", LAYERS, EXPERTS), counts)

    def test_usage_profiles_are_validated(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good.txt"
            good.write_text("# mantic expert usage\n" + "".join(f"{layer} 0:3 2:2\n" for layer in range(LAYERS)))
            counts = read_usage(good, LAYERS, EXPERTS)
            self.assertEqual(counts.shape, (LAYERS, EXPERTS))
            self.assertEqual(counts[1, 2], 2)
            for body in ("0 99:1\n", "7 0:1\n", "0 0:1\n0 1:1\n", "0 0:-1\n", "# nothing\n"):
                path = Path(d) / "bad.txt"
                path.write_text(body)
                with self.subTest(body=body), self.assertRaises(ValueError):
                    read_usage(path, LAYERS, EXPERTS)
            self.assertEqual(tool.usage_argument("code=/data/code.txt:2.5"), ("code", (Path("/data/code.txt"), 2.5)))
            self.assertEqual(tool.usage_argument("chat=/data/chat.txt"), ("chat", (Path("/data/chat.txt"), 1.0)))
            with self.assertRaises(argparse.ArgumentTypeError):
                tool.usage_argument("=/data/x.txt")


if __name__ == "__main__":
    unittest.main()
