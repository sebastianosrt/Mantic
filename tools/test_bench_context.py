import io
import json
import unittest
from unittest.mock import patch

from tools.bench_context import authorization, main, measure, validate


class BenchmarkCLI(unittest.TestCase):
    def test_api_keys(self):
        self.assertEqual(authorization(""), {})
        self.assertEqual(authorization("first,second"), {"Authorization": "Bearer first"})
        self.assertEqual(authorization(["one,two", "three"]), {"Authorization": "Bearer one,two"})

    def test_runtime_capacity_and_modes(self):
        def result(n):
            return {"usage": {"prompt_tokens": n, "completion_tokens": 256},
                    "timings": {"cache_n": 0, "decoded_intervals": 255}}
        health = {"model": "ds41", "max_context": 1048576, "status": "ok"}
        metrics = {"live": {"in_flight": 0},
                   "engine": {"dynamic_kv": "1", "dynamic_pool": "0", "context_pool": "1048576"}}
        cfg = {"port": 18030, "model_name": "ds41", "max_context": 262144}
        with patch("tools.bench_context.load", return_value=cfg), \
                patch("tools.bench_context.urlopen", side_effect=[io.BytesIO(json.dumps(body).encode())
                                                                for body in (health, metrics)]), \
                patch("tools.bench_context.requests", return_value=[(512, {}), (1048312, {})]), \
                patch("tools.bench_context.measure", side_effect=[result(512), result(1048312)]), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.argv", ["bench_context", "--lengths", "1048312"]):
            main()
            warm, measured = map(json.loads, out.getvalue().splitlines())
        self.assertTrue(warm["warmup"])
        self.assertFalse(measured["warmup"])
        self.assertEqual((measured["target"], measured["max_context"]), (1048312, 1048576))
        self.assertEqual((measured["dynamic_kv"], measured["dynamic_pool"]), (1, 0))


class StreamTiming(unittest.TestCase):
    def measure_stream(self, data):
        with patch("tools.bench_context.urlopen", return_value=io.BytesIO(data)), \
                patch("tools.bench_context.time.perf_counter", side_effect=[10, 11.25, 14]):
            return measure("http://127.0.0.1", {})

    def test_only_visible_content_stops_the_timer(self):
        result = self.measure_stream(b''': keep-alive
data: {"choices":[{"delta":{"role":"assistant"}}]}
data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}
data: {"choices":[{"delta":{"content":" "}}]}
data: {"choices":[{"delta":{"content":"First"}}]}
data: {"choices":[{"delta":{"content":" text"}}]}
data: {"choices":[{"delta":{}}],"usage":{"completion_tokens":2},"timings":{"predicted_per_second":12.3}}
data: [DONE]
''')
        self.assertEqual(result["first_text_s"], 1.25)
        self.assertEqual(result["elapsed_s"], 4)
        self.assertEqual(result["timings"]["predicted_per_second"], 12.3)

    def test_truncated_stream(self):
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.measure_stream(b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n')

    def test_incomplete_stream_after_usage(self):
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.measure_stream(b'data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"completion_tokens":2},'
                                b'"timings":{"predicted_per_second":12.3}}\n')

    def test_no_reuse_and_complete_decode(self):
        usage = {"prompt_tokens": 262144, "completion_tokens": 256}
        timing = {"cache_n": 0, "decoded_intervals": 255}
        validate({"usage": usage, "timings": timing}, 262144)
        for override in ({"cache_n": 1}, {"decoded_intervals": 256}):
            with self.assertRaises(RuntimeError):
                validate({"usage": usage, "timings": {**timing, **override}}, 262144)
        with self.assertRaises(RuntimeError):
            validate({"usage": usage, "timings": timing}, 245760)

    def test_engine_error(self):
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.measure_stream(b'data: {"error":{"message":"failed"}}\n')
