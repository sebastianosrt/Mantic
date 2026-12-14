"""serve/test_stop.py - stopping the server ends the requests in flight at once: no model, no GPU.

A stop (`podman stop`, Ctrl+C, the screen's Stop) used to let a request close its thinking and answer first, for up
to 40 s. Now the answer is cut at its next step, the requests still queued are refused, and only then the engine ends.

    python -m unittest serve.test_stop -v
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve, shutdown_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP_S = 0.02
THINKING = "still thinking about it, " * 400     # ~10,000 steps of reasoning that never closes: 200 s at STEP_S


class StoppableEngine(MockEngine):
    """The mock with the real engine's ways to end a request: STOP (the answer is cut at the next step), being ended
    (killed), QUIT - and, as the real one had until now, a way to wrap a request up, which a stop must never use."""

    def __init__(self, *args, deaf=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.deaf, self.calls, self.cut, self.started = deaf, [], threading.Event(), threading.Event()
        self.steps = self.requests = 0

    def generate(self, ids, max_new, sampling, cancel):
        self.requests += 1
        for t in super().generate(ids, max_new, sampling, cancel):
            if self.cut.is_set():
                return
            self.steps += 1
            self.started.set()
            yield t

    def stop(self):
        self.calls.append("stop")
        if not self.deaf:
            self.cut.set()

    def wrap(self):
        self.calls.append("wrap")

    def _end(self, why):
        self.calls.append("end")
        self.cut.set()

    def close(self):
        self.calls.append("close")


class Stop(unittest.TestCase):
    def service(self, **engine):
        tok = ByteTokenizer()
        self.engine = StoppableEngine(tok, THINKING, max_context=32768, delay_s=STEP_S, **engine)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.closed = False
        self.addCleanup(self.stop_quietly)

    def stop_quietly(self):
        if not self.closed:
            self.engine.cut.set()
            self.httpd.shutdown()
            self.httpd.server_close()

    def stop(self):
        """The server's own stop, timed. -> seconds."""
        started = time.monotonic()
        with mock.patch("builtins.print") as said:
            shutdown_server(self.httpd, self.engine, self.svc)
        self.closed = True
        self.said = " ".join(str(c.args[0]) for c in said.call_args_list)
        return time.monotonic() - started

    def stream(self, out, max_tokens=20000):
        """One streaming chat request on a thread; `out` gets its chunks' finish reasons, [DONE], or the error."""
        def run():
            body = {"model": "ds41", "stream": True, "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": "hi"}]}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    for line in r:
                        line = line.decode().strip()
                        if line == "data: [DONE]":
                            out.append("[DONE]")
                        elif line.startswith("data: "):
                            event = json.loads(line[6:])
                            if "error" in event:                   # (after the stream began: an event, not a status)
                                out.append(("error", event["error"]["message"]))
                            for choice in event.get("choices", []):
                                if choice.get("finish_reason"):
                                    out.append(choice["finish_reason"])
            except urllib.error.HTTPError as e:
                with e:
                    out.append((e.code, json.loads(e.read())["error"]["message"]))
            except OSError as e:
                out.append(("gone", type(e).__name__))
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def test_a_stop_cuts_the_request_that_is_thinking(self):
        self.service()
        out = []
        client = self.stream(out)
        self.assertTrue(self.engine.started.wait(10))
        time.sleep(10 * STEP_S)
        took = self.stop()
        client.join(10)
        self.assertFalse(client.is_alive())
        # at once: one step of the engine, not the 200 s the reasoning had left - and not a wrap-up's 40
        self.assertLess(took, 2.0)
        self.assertLess(self.engine.steps, 400)
        # STOP, then - the request has let go - QUIT; the reasoning was never asked to close and answer
        self.assertEqual(self.engine.calls, ["stop", "close"])
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(out, ["length", "[DONE]"])                # the client's stream ends as a stream does, cut short
        self.assertIn("the request in progress was cut", self.said)

    def test_a_request_still_queued_is_refused_and_never_starts(self):
        self.service()                                             # (one request at a time: the second one queues)
        first, second = [], []
        a = self.stream(first)
        self.assertTrue(self.engine.started.wait(10))
        b = self.stream(second)
        deadline = time.monotonic() + 10
        while self.svc.status["queued"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.svc.status["queued"], 1)
        took = self.stop()
        a.join(10)
        b.join(10)
        self.assertLess(took, 2.0)
        self.assertEqual(first, ["length", "[DONE]"])
        self.assertEqual(second, [("error", "the server is stopping: send the request again once the model is back"),
                                  "[DONE]"])
        self.assertEqual((self.engine.requests, self.engine.calls), (1, ["stop", "close"]))

    def test_every_request_in_flight_is_cut(self):
        self.service(parallel=3)
        outs = [[] for _ in range(3)]
        clients = [self.stream(out) for out in outs]
        deadline = time.monotonic() + 10
        while len(self.svc.flights) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(self.svc.flights), 3)
        took = self.stop()
        for client in clients:
            client.join(10)
        self.assertLess(took, 2.0)
        self.assertEqual(outs, [["length", "[DONE]"]] * 3)
        self.assertEqual(self.engine.calls, ["stop", "close"])    # (one bare STOP ends every request of the engine)

    def test_an_engine_deaf_to_stop_is_ended_after_the_wait(self):
        self.service(deaf=True)
        out = []
        client = self.stream(out)
        self.assertTrue(self.engine.started.wait(10))
        with mock.patch.dict(os.environ, {"MANTIC_SHUTDOWN_WAIT_S": "0.3"}):
            took = self.stop()
        client.join(10)
        self.assertGreaterEqual(took, 0.3)
        self.assertLess(took, 3.0)
        self.assertEqual(self.engine.calls, ["stop", "end", "close"])
        self.assertIn("did not stop the request in 0 s", self.said)
        self.assertIn("ended with the engine", self.said)

    def test_an_idle_server_just_ends(self):
        self.service()
        took = self.stop()
        self.assertLess(took, 2.0)
        self.assertEqual(self.engine.calls, ["close"])
        self.assertEqual(self.said, "")
        with self.assertRaises(OSError):                           # the listener is closed
            urllib.request.urlopen(self.base + "/health", timeout=2)

    def test_the_wrap_up_and_its_setting_are_gone(self):
        self.assertNotIn("MANTIC_ENGINE_WRAP_S", S.SERVER_ENV + S.SERVER_ENV_LATE)
        self.assertFalse(hasattr(S.ManticEngine, "wrap"))
        self.assertTrue(hasattr(S.ManticEngine, "stop") and hasattr(S.ManticEngine, "close"))


if __name__ == "__main__":
    unittest.main()
