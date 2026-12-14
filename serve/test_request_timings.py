"""Per-request queue timing and HTTP lifecycle tests with a serialized CPU engine."""
from collections import deque
import contextlib
import io
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, serve
from tools.check_ds41_http import Client, PATHS, payload, run_checks, server_measurement


class TimedEngine:
    max_context = 262144
    def __init__(self):
        self.tok = ByteTokenizer()
        self.last = None
        self.cancelled = 0

    def generate(self, ids, max_new, sampling, cancel):
        prompt = self.tok.decode(ids)
        if 'force-fixture-error' in prompt:
            raise ValueError('fixture failure')
        answer = '42'
        for number in ('17', '29'):
            if 'Remember the code ' + number in prompt:
                answer = str(int(number) + 1) if 'Add 1 to the code' in prompt else number
        if 'Count upward from 1 to 1000' in prompt:
            answer = '\n'.join(str(n) for n in range(1, 1001))
        tokens = (self.tok.encode(answer) + [257])[:max_new]
        generated = 0
        try:
            for token in tokens:
                if cancel.is_set():
                    break
                time.sleep(0.003)
                generated += 1
                yield token
        finally:
            if cancel.is_set():
                self.cancelled += 1
            self.last = {'generated': generated, 'prompt_ms': 1.0, 'decode_ms': generated * 3.0, 'reused': 0}


class LockedHistory(deque):
    """Recording engine.last outside the FIFO used to race the next request."""
    def __init__(self, owner):
        super().__init__(maxlen=500)
        self.owner = owner

    def append(self, value):
        if not self.owner.fifo.locked():
            raise AssertionError('request finalization escaped the FIFO lock')
        return super().append(value)


class RequestTimingTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.engine = TimedEngine()
        self.svc = Service(self.engine, self.engine.tok,
                           ChatTemplate(Path(__file__).parent / 'chat_template.jinja'), model_name='ds41-fixture')
        self.svc.history = LockedHistory(self.svc)
        self.svc.telemetry = SimpleNamespace(snapshot=lambda: {"now": {}, "history": {}, "static": {}})
        self.httpd = serve(self.svc, port=0)
        self.base = 'http://127.0.0.1:' + str(self.httpd.server_address[1])

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.redirect.__exit__(None, None, None)

    def test_streamed_concurrency_interleaving_cancel_and_recovery(self):
        self.check_streamed_lifecycle('both')

    def test_openai_only_keeps_fifo_followups_cancellation_and_strict_timings(self):
        self.check_streamed_lifecycle('openai')

    def check_streamed_lifecycle(self, api):
        client = Client(self.base, timeout=5, server_timings=True)
        with patch.object(client, 'request', wraps=client.request) as requests:
            report = run_checks(client, 'ds41-fixture', stream=True, lifecycle=True, api=api)
        paths = [call.args[0] for call in requests.call_args_list]
        self.assertEqual('/v1/messages' in paths, api == 'both')
        self.assertEqual(paths.count('/v1/chat/completions'), 14 if api == 'openai' else 10)
        self.assertEqual(paths.count('/metrics'), 1)
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['api_selection'], api)
        concurrent = [row for row in report['checks'] if row['name'].startswith('concurrent_')]
        self.assertEqual(len(concurrent), 4)
        self.assertGreater(max(row['server_timing']['queue_ms'] for row in concurrent), 1)
        for row in concurrent:
            self.assertTrue(row['server_timing']['available'])
            self.assertGreater(row['server_timing']['service_ms'], 0)
            self.assertGreater(row['ttft_content_s'], 0)
            self.assertLessEqual(row['server_timing']['queue_ms'], row['ttft_content_s'] * 1000)
        cancel = next(row for row in report['checks'] if row['name'] == 'stream_cancel')
        self.assertTrue(cancel['server_cancel_confirmed'], cancel)
        self.assertGreater(self.engine.cancelled, 0)
        self.assertFalse(self.svc.status['busy'])
        self.assertEqual(self.svc.status['queued'], 0)
        self.assertFalse(self.svc.fifo.locked())
        followups = [row for row in report['checks'] if row['name'].endswith('_followup')]
        self.assertEqual(len(followups), 2)
        self.assertTrue(all(row['answer_matches'] for row in followups))

    def test_response_diagnostics_are_opt_in_and_reserved_body_fields_are_ignored(self):
        for api in ('openai', 'anthropic'):
            request = payload('ds41-fixture', api, 64)
            request.update(_mantic_timings=True, _mantic_request_id={'untrusted': 'not echoed'})
            reply = Client(self.base, timeout=5).request(PATHS[api], request)
            self.assertEqual(reply.status, 200)
            self.assertNotIn('server', reply.body.get('timings', {}))

    def test_engine_error_does_not_leave_slot_locked_or_reuse_old_timing(self):
        client = Client(self.base, timeout=5, server_timings=True)
        request = payload('ds41-fixture', 'openai', 64)
        self.assertEqual(client.request(PATHS['openai'], request).status, 200)
        request['messages'][0]['content'] = 'force-fixture-error'
        self.assertEqual(client.request(PATHS['openai'], request).status, 400)
        failed = self.svc.history[-1]
        self.assertIsNone(failed['prompt_ms'])
        self.assertIsNone(failed['server_timings']['first_token_ms'])
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(client.request(PATHS['openai'], payload('ds41-fixture', 'openai', 64)).status, 200)

    def test_malformed_or_cross_request_timing_is_rejected(self):
        body = {'timings': {'server': {'request_id': 'right', 'queue_ms': 1.0, 'service_ms': 2.0, 'first_token_ms': 2.0}}}
        self.assertTrue(server_measurement(body, 'right')['available'])
        self.assertTrue(server_measurement(body, 'wrong')['invalid'])
        body['timings']['server']['queue_ms'] = float('nan')
        self.assertTrue(server_measurement(body, 'right')['invalid'])


if __name__ == '__main__':
    unittest.main()
