"""Prefill start/completion logging with scripted engines; no GPU or model files."""
import contextlib
import io
import threading
import unittest
from unittest import mock

from serve.server import ByteTokenizer, MockEngine, Service


class PrefillCompletionLogging(unittest.TestCase):
    def setUp(self):
        self.clock = [100.0]
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=32768)
        self.service = Service(self.engine, self.tok, None)
        self.output = io.StringIO()

    def scripted(self, tokens=None, reused=0, cache_only=False, finish="stop", fail=False):
        tokens = [ord("o"), ord("k")] if tokens is None else tokens

        def generate(ids, max_new, sampling, cancel):
            completed_before = len(self.completion_lines())
            # Native generate clears these lazily on entry, after Service logs
            # the start. No PP/heartbeat is needed for these short requests.
            self.engine.progress = None
            self.engine.prompt_reused = None if cache_only else reused
            self.engine.cache_info = {} if reused is None else {"reused": reused}
            self.clock[0] += 2.0
            if fail:
                raise ValueError("scripted prefill error")
            if finish == "cancel":
                cancel.set()
            generated = 0
            try:
                if finish != "cancel":
                    for token in tokens:
                        generated += 1
                        yield token
                        if generated == 1:
                            self.assertEqual(len(self.completion_lines()), completed_before + 1,
                                             "Prefill completion must be logged before decoding continues")
            finally:
                self.engine.last = {"generated": generated, "prompt_tokens": len(ids),
                                    "prompt_ms": 2000.0, "decode_ms": 100.0,
                                    "reused": reused, "finish": finish}
        self.engine.generate = generate

    def run_request(self, prompt_tokens=12000):
        with mock.patch("serve.server.time.monotonic", side_effect=lambda: self.clock[0]), \
                mock.patch("serve.server.time.time", side_effect=lambda: self.clock[0] + 1000), \
                contextlib.redirect_stdout(self.output):
            return list(self.service.run([1] * prompt_tokens, False, [], 8, {}, threading.Event()))

    def completion_lines(self):
        return [line for line in self.output.getvalue().splitlines() if "prefill complete:" in line]

    def test_short_prefill_logs_start_and_completion_without_heartbeat(self):
        self.scripted()
        self.run_request()
        lines = self.output.getvalue().splitlines()
        self.assertEqual(lines[0], "[mantic] reading the prompt: 12,000 tokens, prefill starting")
        self.assertEqual(self.completion_lines(), [
            "[mantic] prefill complete: 12,000 tokens, 0 cached, 12,000 newly read, "
            "prefill avg 6,000.0 tok/s, 2.00 s"])
        self.assertLess(lines.index(self.completion_lines()[0]),
                        next(i for i, line in enumerate(lines) if line.startswith("[mantic] done:")))

    def test_cache_metadata_without_pp_excludes_reused_tokens(self):
        self.scripted(reused=8000, cache_only=True)
        self.run_request()
        self.assertEqual(self.completion_lines(), [
            "[mantic] prefill complete: 12,000 tokens, 8,000 cached, 4,000 newly read, "
            "prefill avg 2,000.0 tok/s, 2.00 s"])

    def test_first_stop_token_and_successful_empty_output_log_once(self):
        end = next(iter(self.service.stop_ids))
        for tokens in ([end], []):
            with self.subTest(tokens=tokens):
                self.output.seek(0)
                self.output.truncate()
                self.scripted(tokens=tokens, reused=8000)
                self.run_request()
                self.assertEqual(len(self.completion_lines()), 1)
                self.assertIn("8,000 cached, 4,000 newly read, prefill avg 2,000.0 tok/s", self.completion_lines()[0])

    def test_repeated_requests_do_not_reuse_old_counts_or_clock(self):
        self.scripted(reused=8000)
        self.run_request()
        self.clock[0] += 100.0
        self.scripted(reused=0)
        self.run_request(prompt_tokens=100)
        lines = self.completion_lines()
        self.assertEqual(len(lines), 2)
        self.assertIn("8,000 cached, 4,000 newly read", lines[0])
        self.assertEqual(lines[1], "[mantic] prefill complete: 100 tokens, 0 cached, 100 newly read, "
                         "prefill avg 50.0 tok/s, 2.00 s")
        self.assertEqual(self.output.getvalue().count("prefill starting"), 2)

    def test_cancelled_or_failed_prefill_does_not_claim_completion(self):
        for ending in ("cancel", "error"):
            with self.subTest(ending=ending):
                self.output.seek(0)
                self.output.truncate()
                # Seed a successful previous DONE to catch stale fallback data.
                self.engine.last = {"generated": 1, "prompt_tokens": 12000, "prompt_ms": 1.0,
                                    "decode_ms": 1.0, "finish": "stop", "reused": 10000}
                self.scripted(finish="cancel" if ending == "cancel" else "stop", fail=ending == "error")
                if ending == "error":
                    with self.assertRaisesRegex(ValueError, "scripted prefill error"):
                        self.run_request()
                else:
                    self.run_request()
                self.assertEqual(self.completion_lines(), [])
                self.assertEqual(self.output.getvalue().count("prefill starting"), 1)


if __name__ == "__main__":
    unittest.main()
