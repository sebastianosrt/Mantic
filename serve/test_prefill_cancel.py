"""Cancellation ownership and queue regression tests, without a model/GPU."""
import subprocess
import http.client
import json
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, ManticEngine, serve


class QueueCancellation(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok", max_context=4096)
        self.engine.generate = Mock(wraps=self.engine.generate)
        self.service = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))

    def request(self, cancel):
        return self.service.run([1, 2], False, [], 2, {}, cancel)

    def test_queued_abort_does_not_start_or_release_other_request(self):
        svc = self.service
        svc.fifo.acquire()
        svc.status.update(busy=True, phase="answering", generated=17)
        try:
            cancel = threading.Event()
            gen = self.request(cancel)
            self.assertEqual(next(gen), ("ping", None))
            self.assertEqual(svc.status["queued"], 1)
            cancel.set()
            self.assertEqual(list(gen), [])
            self.assertTrue(svc.fifo.locked())
            self.assertTrue(svc.status["busy"])
            self.assertEqual(svc.status["phase"], "answering")
            self.assertEqual(svc.status["queued"], 0)
            self.engine.generate.assert_not_called()
        finally:
            svc.fifo.release()

    def test_disconnected_waiter_cleans_up_without_cancel_event(self):
        svc = self.service
        svc.fifo.acquire()
        try:
            gen = self.request(threading.Event())
            self.assertEqual(next(gen), ("ping", None))
            gen.close()
            self.assertTrue(svc.fifo.locked())
            self.assertEqual(svc.status["queued"], 0)
            self.engine.generate.assert_not_called()
        finally:
            svc.fifo.release()

    def test_abort_racing_with_lock_acquisition_never_starts(self):
        cancel = threading.Event()
        lock = Mock()
        lock.acquire.side_effect = lambda **kw: (cancel.set() or True)
        self.service.fifo = lock
        self.assertEqual(list(self.request(cancel)), [])
        self.engine.generate.assert_not_called()
        lock.release.assert_called_once()
        self.assertEqual(self.service.status["queued"], 0)

    def test_completed_request_clears_reading_phase(self):
        list(self.request(threading.Event()))
        self.assertFalse(self.service.status["busy"])
        self.assertEqual(self.service.status["phase"], "idle")
        self.assertFalse(self.service.fifo.locked())

    def test_termination_waits_for_confirmed_exit(self):
        engine = ManticEngine.__new__(ManticEngine)
        engine.proc = Mock()
        engine.proc.wait.side_effect = [subprocess.TimeoutExpired("fake", 20), -9]
        engine._end("test cancellation")
        self.assertEqual(engine.proc.wait.call_count, 2)
        self.assertEqual(engine.proc.wait.call_args.args, ())
        self.assertEqual(engine.proc.wait.call_args.kwargs, {})


class HTTPQueueCancellation(unittest.TestCase):
    def test_four_clients_abort_waiter_then_owner(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "42", max_context=4096)
        original = engine.generate
        entered, drained = threading.Event(), threading.Event()
        calls = []

        def generate(ids, maximum, sampling, cancel):
            calls.append(list(ids))
            if len(calls) == 1:
                entered.set()
                try:
                    while not cancel.wait(.1):
                        yield None
                finally:
                    drained.set()
            else:
                yield from original(ids, maximum, sampling, cancel)

        engine.generate = generate
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        connections = []

        def wait_for(predicate):
            deadline = time.monotonic() + 5
            while not predicate():
                self.assertLess(time.monotonic(), deadline, "HTTP cancellation timed out")
                time.sleep(.02)

        def connect():
            conn = http.client.HTTPConnection(*httpd.server_address, timeout=10)
            conn.request("POST", "/v1/chat/completions", json.dumps({
                "model": svc.model, "messages": [{"role": "user", "content": "Reply 42"}],
                "stream": True, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}),
                {"Content-Type": "application/json"})
            response = conn.getresponse()
            connections.append((conn, response))
            self.assertEqual(response.status, 200)
            return conn, response

        def disconnect(pair):
            conn, response = pair
            if response.fp is not None:
                try:
                    response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                response.close()
            conn.close()

        try:
            owner = connect()
            self.assertTrue(entered.wait(5))
            waiters = [connect() for _ in range(3)]
            wait_for(lambda: svc.status["queued"] == 3)
            disconnect(waiters[1])
            wait_for(lambda: svc.status["queued"] == 2)
            self.assertEqual(len(calls), 1)
            self.assertTrue(svc.status["busy"])
            self.assertFalse(drained.is_set())
            disconnect(owner)
            self.assertTrue(drained.wait(5))
            for _, response in (waiters[0], waiters[2]):
                body = response.read().decode()
                self.assertIn("data: [DONE]", body)
                content = "".join(item["choices"][0]["delta"].get("content", "") for item in
                    (json.loads(line[6:]) for line in body.splitlines()
                     if line.startswith("data: ") and line != "data: [DONE]"))
                self.assertEqual(content, "42")
            wait_for(lambda: not svc.status["busy"] and svc.status["queued"] == 0)
            self.assertEqual(len(calls), 3)
            self.assertEqual(svc.status["phase"], "idle")
        finally:
            for pair in connections:
                disconnect(pair)
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
