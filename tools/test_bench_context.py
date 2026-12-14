import io
import unittest
from unittest.mock import patch

from tools.bench_context import measure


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

    def test_engine_error(self):
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.measure_stream(b'data: {"error":{"message":"failed"}}\n')
