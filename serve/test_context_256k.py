"""256K through 1M HTTP admission, using real handlers and a CPU-only engine."""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, CTX_SLACK, MockEngine, Service, serve


class CountingEngine(MockEngine):
    calls = 0

    def generate(self, ids, max_new, sampling, cancel):
        self.calls += 1
        self.last_budget = max_new
        yield from super().generate(ids, max_new, sampling, cancel)


class Context256K(unittest.TestCase):
    capacity = 262144

    @classmethod
    def setUpClass(cls):
        cls.engine = CountingEngine(ByteTokenizer(), 'x' * 512, max_context=cls.capacity)
        cls.svc = Service(cls.engine, cls.engine.tok,
                          ChatTemplate(Path(__file__).parent / 'chat_template.jinja'))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f'http://127.0.0.1:{cls.httpd.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, text, output):
        payload = {'model': 'ds41-mixed', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': output}
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def test_exact_fit_then_overflow_then_valid_for_both_apis(self):
        for path, usage_key in [('/v1/chat/completions', 'prompt_tokens'), ('/v1/messages', 'input_tokens')]:
            with self.subTest(path=path):
                status, data = self.post(path, 'hi', 1)
                self.assertEqual(status, 200, data)
                overhead = data['usage'][usage_key] - 2
                text = 'p' * (self.capacity - CTX_SLACK - 512 - overhead)
                status, data = self.post(path, text, 512)
                self.assertEqual(status, 200, data)
                self.assertEqual(data['usage'][usage_key], self.capacity - CTX_SLACK - 512)
                self.assertEqual(self.engine.last_budget, 512)
                before = self.engine.calls
                status, data = self.post(path, text + 'p', 512)
                self.assertEqual(status, 400, data)
                self.assertIn('exceeds the context', data['error']['message'])
                self.assertEqual(self.engine.calls, before)
                status, data = self.post(path, 'still works', 1)
                self.assertEqual(status, 200, data)
                self.assertEqual(self.engine.calls, before + 1)

    def test_32768_output_budget_reduces_prompt_room(self):
        status, data = self.post('/v1/chat/completions', 'hi', 1)
        self.assertEqual(status, 200, data)
        overhead = data['usage']['prompt_tokens'] - 2
        text = 'p' * (self.capacity - CTX_SLACK - 32768 - overhead)
        status, data = self.post('/v1/chat/completions', text, 32768)
        self.assertEqual(status, 200, data)
        self.assertEqual(data['usage']['prompt_tokens'], self.capacity - CTX_SLACK - 32768)
        self.assertEqual(self.engine.last_budget, 32768)
        status, data = self.post('/v1/chat/completions', text + 'p', 32768)
        self.assertEqual(status, 400, data)

    def test_metadata_advertises_selected_capacity(self):
        for path, field in (('/health', ('max_context',)),
                            ('/v1/models', ('data', 0, 'meta', 'n_ctx')),
                            ('/models', ('data', 0, 'meta', 'n_ctx')),
                            ('/props', ('default_generation_settings', 'n_ctx'))):
            with self.subTest(path=path):
                with urllib.request.urlopen(self.base + path, timeout=5) as response:
                    data = json.load(response)
                for key in field:
                    data = data[key]
                self.assertEqual(data, self.capacity)


class Context512K(Context256K):
    capacity = 524288


class Context1M(Context256K):
    capacity = 1048576


if __name__ == '__main__':
    unittest.main()
