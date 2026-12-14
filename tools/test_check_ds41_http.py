"""Local HTTP fixtures for the standalone checker; no model or GPU required."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

from tools.check_ds41_http import Client, main, normalize_base, recorded_finish, run_checks

MODEL = "ds41-fixture"
SECRET = "test-secret-never-written-to-report"


def prompt_words(data):
    """The fixture's token count of a request's prompt: its words."""
    return sum(len(m["content"].split()) for m in data["messages"] if isinstance(m.get("content"), str))


class Fixture:
    def __init__(self, **settings):
        self.capacity = 262144
        self.health_context = True
        self.models_context = True
        self.health_capacity = self.capacity
        self.model_capacity = self.capacity
        self.max_output = None
        self.ready = "ok"
        self.model = MODEL
        self.overflow_status = 400
        self.poison_after_overflow = False
        self.poisoned = False
        self.bad_usage = False
        self.bad_answer = False
        self.cached_anthropic = True
        self.stream_done = True
        self.stream_finish = True
        self.redirect = False
        self.wave_start = 7
        self.gets, self.posts, self.keys = [], [], []
        self.health_headers = []
        self.mutex = threading.Lock()
        self.engine = threading.Lock()
        self.wave = threading.Barrier(4)
        self.active = self.peak = 0
        self.__dict__.update(settings)

    def answer(self, api):
        answer = "43" if self.bad_answer else "42"
        if api == "openai":
            usage = {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12,
                     "prompt_tokens_details": {"cached_tokens": 8}}
            if self.bad_usage:
                usage["total_tokens"] = 13
            return {"model": MODEL, "choices": [{"message": {"role": "assistant", "content": answer},
                                                   "finish_reason": "stop"}], "usage": usage}
        usage = {"input_tokens": 0 if self.cached_anthropic else 11, "output_tokens": 1}
        if self.cached_anthropic:
            usage["cache_read_input_tokens"] = 11
        return {"model": MODEL, "type": "message", "role": "assistant", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": answer}], "usage": usage}


@contextmanager
def server(**settings):
    state = Fixture(**settings)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            with state.mutex:
                state.gets.append(self.path)
                state.keys.append(self.headers.get("Authorization"))
                if self.path.startswith("/health"):
                    state.health_headers.append({name: self.headers.get(name) for name in
                                                 ("Authorization", "x-api-key", "X-Abyss-Timings")})
            if state.redirect and self.path == "/health":
                self.send_response(302)
                self.send_header("Location", "/credential-collector")
                self.end_headers()
                return
            if self.path == "/health":
                body = {"status": state.ready, "model": state.model, "config": SECRET,
                        "defaults": {"max_tokens": 1024}}
                if state.health_context:
                    body["max_context"] = state.health_capacity
                if state.max_output is not None:
                    body["max_output_tokens"] = state.max_output
            elif self.path == "/health/readiness":
                body = {"status": "healthy", "db": "connected"}
            elif self.path == "/v1/models":
                model = {"id": state.model, "object": "model", "trained_context": 1048576}
                if state.models_context:
                    model["meta"] = {"n_ctx": state.model_capacity}
                body = {"object": "list", "data": [model]}
            else:
                return self.send_json(404, {"error": SECRET})
            self.send_json(200, body)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with state.mutex:
                state.posts.append((self.path, data))
                state.keys.append(self.headers.get("Authorization"))
                ordinal = len(state.posts)
                state.active += 1
                state.peak = max(state.peak, state.active)
            try:
                # The engine is serialized below, but all four clients must submit
                # before the first can finish. This catches accidental sequential tests.
                if state.wave_start <= ordinal < state.wave_start + 4:
                    state.wave.wait(timeout=3)
                with state.engine:
                    self.serve_post(data)
            finally:
                with state.mutex:
                    state.active -= 1

        def serve_post(self, data):
            if self.path not in {"/v1/chat/completions", "/v1/messages"}:
                return self.send_json(404, {"error": SECRET})
            api = "openai" if self.path.endswith("completions") else "anthropic"
            if prompt_words(data) >= state.capacity and state.overflow_status != 200:
                state.poisoned = state.poison_after_overflow
                return self.send_json(state.overflow_status, {"error": {"message": SECRET}})
            if state.poisoned:
                state.poisoned = False
                return self.send_json(503, {"error": SECRET})
            if not data.get("stream"):
                return self.send_json(200, state.answer(api))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            def event(body):
                self.wfile.write(("data: " + json.dumps(body) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b": keepalive\n\n")
            if api == "anthropic":
                event({"type": "message_start", "message": {"model": MODEL, "usage": state.answer(api)["usage"]}})
                for token in ("4", "2"):
                    time.sleep(0.002)
                    event({"type": "content_block_delta", "delta": {"type": "text_delta", "text": token}})
                event({"type": "message_delta", "delta": {"stop_reason": "end_turn" if state.stream_finish else None},
                       "usage": state.answer(api)["usage"]})
                if state.stream_done:
                    event({"type": "message_stop"})
                return
            event({"model": MODEL, "choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
            for token in ("4", "2"):
                time.sleep(0.002)
                event({"model": MODEL, "choices": [{"delta": {"content": token}, "finish_reason": None}]})
            event({"model": MODEL, "choices": [{"delta": {}, "finish_reason": "stop" if state.stream_finish else None}],
                   "usage": state.answer("openai")["usage"]})
            if state.stream_done:
                self.wfile.write(b"data: [DONE]\n\n")

    class Server(ThreadingHTTPServer):
        request_queue_size = 16
        daemon_threads = True

    httpd = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield state, "http://127.0.0.1:" + str(httpd.server_port)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)


class HTTPContractTests(unittest.TestCase):
    def run_fixture(self, stream=False, **settings):
        with server(**settings) as (state, base):
            report = run_checks(Client(base + "/v1", SECRET, timeout=5), MODEL, stream=stream)
        self.assertNotIn(SECRET, json.dumps(report))
        return state, report

    def test_actual_metadata_routes_both_apis_recovery_and_queued_concurrency(self):
        state, report = self.run_fixture()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["api_selection"], "both")
        self.assertEqual(report["selected_apis"], ["openai", "anthropic"])
        self.assertEqual(report["skipped_apis"], [])
        self.assertEqual(len(report["checks"]), 12)
        self.assertTrue(report["context_metadata_verified"])
        self.assertFalse(report["max_output_metadata_verified"])
        self.assertEqual(state.gets, ["/health", "/v1/models"])
        self.assertEqual(state.peak, 4)
        self.assertEqual(len(state.posts), 10)
        self.assertTrue(all(key == "Bearer " + SECRET for key in state.keys))
        self.assertEqual([data["max_tokens"] for _, data in state.posts[:6]], [64] * 6)
        # the overflow requests: a prompt longer than the context, refused by a service that rejects an oversized
        # output cap and by one that fits it alike
        self.assertEqual([prompt_words(data) > 262144 for _, data in state.posts[:6]],
                         [False, True, False, False, True, False])
        self.assertEqual([path for path, _ in state.posts[:6]], ["/v1/chat/completions"] * 3 + ["/v1/messages"] * 3)
        for k, (path, data) in enumerate(state.posts):
            self.assertEqual(data["model"], MODEL)
            if k not in (1, 4):
                self.assertLess(len(data["messages"][0]["content"]), 100)
            self.assertEqual(data["temperature"], 0)
            if path.endswith("messages"):
                self.assertEqual(data["thinking"], {"type": "disabled"})
            else:
                self.assertEqual(data["chat_template_kwargs"], {"enable_thinking": False})
        anthropic = next(item for item in report["checks"] if item["name"] == "anthropic_short")
        self.assertEqual(anthropic["usage"]["input_tokens"], 0)
        self.assertEqual(anthropic["usage"]["total_input_tokens"], 11)

    def test_optional_metadata_absence_is_explicit_not_failure(self):
        _, report = self.run_fixture(health_context=False, models_context=False)
        self.assertTrue(report["ok"])
        self.assertFalse(report["context_metadata_verified"])
        self.assertFalse(report["max_output_metadata_verified"])

    def test_openai_only_preserves_overflow_recovery_four_clients_and_stream(self):
        with server(wave_start=4) as (state, base):
            report = run_checks(Client(base, SECRET, timeout=5), MODEL, api="openai", stream=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(report["checks"]), 10)
        self.assertEqual(report["selected_apis"], ["openai"])
        self.assertEqual([entry["api"] for entry in report["skipped_apis"]], ["anthropic"])
        self.assertEqual(state.peak, 4)
        self.assertEqual(len(state.posts), 8)
        self.assertEqual({path for path, _ in state.posts}, {"/v1/chat/completions"})
        self.assertEqual([data["max_tokens"] for _, data in state.posts[:3]], [64, 64, 64])
        self.assertEqual([prompt_words(data) > 262144 for _, data in state.posts[:3]], [False, True, False])
        self.assertTrue(all(data["stream"] for _, data in state.posts[3:]))
        self.assertEqual(report["checks"][-1]["name"], "openai_stream")

    def test_separate_readiness_is_health_only_and_never_receives_credentials(self):
        with server(wave_start=4, models_context=False) as (api, api_base), server() as (health, health_base):
            report = run_checks(Client(api_base, SECRET, timeout=5), MODEL, api="openai",
                                health_path="/health/readiness", health_base_url=health_base)
        self.assertTrue(report["ok"], report)
        self.assertEqual(api.gets, ["/v1/models"])
        self.assertEqual(health.gets, ["/health/readiness"])
        self.assertEqual(health.posts, [])
        self.assertTrue(all(key == "Bearer " + SECRET for key in api.keys))
        self.assertTrue(all(value is None for fields in health.health_headers for value in fields.values()))
        self.assertEqual(report["health_base_url"], health_base)
        self.assertFalse(report["health_credential_used"])
        self.assertFalse(report["context_metadata_verified"])
        self.assertFalse(report["max_output_metadata_verified"])
        self.assertEqual(report["metadata_verification"]["health"]["base_url"], health_base)
        self.assertEqual(report["metadata_verification"]["models"]["base_url"], api_base)
        self.assertFalse(report["metadata_verification"]["models"]["context_verified"])
        self.assertNotIn(SECRET, json.dumps(report))

    def test_backend_metadata_does_not_claim_public_model_metadata_verified(self):
        with server(wave_start=4, models_context=False) as (_, api_base), server() as (_, health_base):
            report = run_checks(Client(api_base, SECRET, timeout=5), MODEL, api="openai", health_base_url=health_base)
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["context_metadata_verified"])
        self.assertTrue(report["metadata_verification"]["health"]["context_verified"])
        self.assertFalse(report["metadata_verification"]["models"]["context_verified"])

    def test_a_service_expected_to_run_four_at_once_must_admit_the_four_on_arrival(self):
        state, report = self.run_fixture()
        self.assertNotIn("concurrent_admission", [check["name"] for check in report["checks"]])   # (not asked for)
        self.assertIsNone(report["four_request_queue_ms"])
        with server() as (state, base):
            report = run_checks(Client(base + "/v1", SECRET, timeout=5), MODEL, expect_concurrent=4)
        admission = next(check for check in report["checks"] if check["name"] == "concurrent_admission")
        # this fixture reports no queue time of its own: the expectation cannot be shown, so it is not met
        self.assertFalse(admission["ok"])
        self.assertEqual(admission["error"], "server queue timings unavailable")
        self.assertIn("expected to run 4 at once", report["concurrency_semantics"])
        self.assertEqual(state.gets, ["/health", "/v1/models"])                                   # no new endpoint

    def test_a_disconnected_requests_record_is_waited_for(self):
        # a service that runs requests side by side files the cancelled request's record after it has answered the
        # next one: /metrics holds it only from the third look on
        looks = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                looks.append(self.path)
                rows = [{"finish": "stop", "server_timings": {"request_id": "other"}}]
                if len(looks) >= 3:
                    rows.append({"finish": "disconnect", "server_timings": {"request_id": "gone"}})
                data = json.dumps({"requests": rows}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            client = Client("http://127.0.0.1:" + str(httpd.server_port), timeout=5)
            self.assertEqual(recorded_finish(client, "gone", wait_s=5), "disconnect")
            self.assertEqual(looks, ["/metrics"] * 3)                       # no other endpoint, no look too many
            self.assertEqual(recorded_finish(client, "other", wait_s=5), "stop")
            self.assertIsNone(recorded_finish(client, "never", wait_s=0.25))   # no record: given up, not invented
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_openai_only_does_not_relax_required_server_timings(self):
        with server(wave_start=4) as (_, base):
            report = run_checks(Client(base, timeout=5, server_timings=True), MODEL, api="openai", stream=True)
        self.assertFalse(report["ok"])
        self.assertTrue(report["server_timings_required"])
        for check in report["checks"]:
            if "server_timing" in check:
                self.assertFalse(check["server_timing"]["available"])
                self.assertFalse(check["ok"])

    def test_proxy_uses_passive_readiness_and_never_active_model_health(self):
        with server(models_context=False) as (state, base):
            report = run_checks(Client(base, SECRET, timeout=5), MODEL, health_path="/health/readiness")
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["health_path"], "/health/readiness")
        self.assertEqual(state.gets, ["/health/readiness", "/v1/models"])
        self.assertFalse(report["context_metadata_verified"])
        self.assertFalse(report["max_output_metadata_verified"])
        self.assertNotIn(SECRET, json.dumps(report))
        with self.assertRaises(ValueError):
            run_checks(Client(base), MODEL, health_path="/health/drain")

    def test_optional_output_metadata_is_checked(self):
        _, report = self.run_fixture(max_output=32768)
        self.assertTrue(report["ok"])
        self.assertTrue(report["max_output_metadata_verified"])

    def test_wrong_or_malformed_metadata_prevents_generation(self):
        cases = [{"health_capacity": 32768}, {"model_capacity": 131072}, {"model_capacity": True},
                 {"max_output": 4096}, {"max_output": {"secret": SECRET}}, {"ready": {"secret": SECRET}},
                 {"model": "wrong-model"}]
        for settings in cases:
            with self.subTest(settings=settings):
                state, report = self.run_fixture(**settings)
                self.assertFalse(report["ok"])
                self.assertEqual(state.posts, [])
                self.assertEqual(report["generation_skipped"], "metadata_or_health_failed")

    def test_overflow_must_be_400_and_must_not_poison_recovery(self):
        for settings in [{"overflow_status": 200}, {"overflow_status": 500}, {"poison_after_overflow": True}]:
            with self.subTest(settings=settings):
                state, report = self.run_fixture(**settings)
                self.assertFalse(report["ok"])
                self.assertEqual(len(state.posts), 10)
                expected = "recovery" if "poison_after_overflow" in settings else "overflow"
                failures = [item["name"] for item in report["checks"] if not item["ok"]]
                self.assertEqual(failures, ["openai_" + expected, "anthropic_" + expected])

    def test_bad_usage_or_wrong_answer_fails(self):
        for settings in [{"bad_usage": True}, {"bad_answer": True}]:
            with self.subTest(settings=settings):
                _, report = self.run_fixture(**settings)
                self.assertFalse(report["ok"])
                first = report["checks"][2]
                self.assertFalse(first["usage_ok"] if "bad_usage" in settings else first["answer_is_42"])

    def test_stream_requires_done_finish_usage_and_measures_content_ttft(self):
        state, report = self.run_fixture(stream=True)
        self.assertTrue(report["ok"], report)
        stream = report["checks"][-1]
        self.assertEqual(stream["name"], "openai_stream")
        self.assertTrue(stream["stream_done"])
        self.assertTrue(stream["stream_finish_received"])
        self.assertGreater(stream["ttft_content_s"], 0)
        self.assertLessEqual(stream["ttft_content_s"], stream["elapsed_s"])
        self.assertEqual(state.posts[-1][1]["stream_options"], {"include_usage": True})
        for settings in [{"stream_done": False}, {"stream_finish": False}, {"bad_usage": True}]:
            with self.subTest(settings=settings):
                _, report = self.run_fixture(stream=True, **settings)
                self.assertFalse(report["ok"])
                self.assertFalse(report["checks"][-1]["ok"])

    def test_redirect_not_followed_or_forwarded_credentials(self):
        state, report = self.run_fixture(redirect=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["checks"][0]["status"], 302)
        self.assertNotIn("/credential-collector", state.gets)
        self.assertEqual(state.posts, [])

    def test_cli_persists_sanitized_report(self):
        with server() as (_, base), tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "report.json"
            out = io.StringIO()
            with patch.dict(os.environ, {"FIXTURE_KEY": SECRET}), redirect_stdout(out):
                code = main(["--base-url", base, "--model", MODEL, "--api-key-env", "FIXTURE_KEY",
                             "--timeout", "5", "--report", str(destination)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(destination.read_text())["ok"])
            self.assertTrue(json.loads(out.getvalue())["ok"])
            self.assertNotIn(SECRET, destination.read_text() + out.getvalue())

    def test_cli_routes_selected_api_and_separate_health(self):
        with server(wave_start=4) as (api, base), server() as (health, health_base), tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "report.json"
            with patch.dict(os.environ, {"FIXTURE_KEY": SECRET}), redirect_stdout(io.StringIO()):
                code = main(["--base-url", base, "--model", MODEL, "--api", "openai",
                             "--health-base-url", health_base, "--health-path", "/health/readiness",
                             "--api-key-env", "FIXTURE_KEY", "--timeout", "5", "--report", str(destination)])
            self.assertEqual(code, 0)
            report = json.loads(destination.read_text())
            self.assertEqual(report["api_selection"], "openai")
            self.assertEqual(report["health_base_url"], health_base)
            self.assertEqual(api.gets, ["/v1/models"])
            self.assertEqual(health.gets, ["/health/readiness"])
            self.assertEqual(health.keys, [None])

    def test_invalid_api_or_health_url_is_rejected_before_network(self):
        with patch.object(Client, "request") as request, redirect_stderr(io.StringIO()):
            for extra in (["--api", "anthropic"], ["--health-base-url", "file:///secret"],
                          ["--health-base-url", "http://user:secret@localhost"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit) as failure:
                    main(["--base-url", "http://127.0.0.1:1", "--model", MODEL,
                          "--report", "/unused-report.json", *extra])
                self.assertEqual(failure.exception.code, 2)
            request.assert_not_called()
        with self.assertRaises(ValueError):
            run_checks(Client("http://127.0.0.1:1"), MODEL, api="anthropic")

    def test_network_failure_is_sanitized_and_fails_without_generation(self):
        with patch("urllib.request.OpenerDirector.open", side_effect=urllib.error.URLError(SECRET)):
            report = run_checks(Client("http://127.0.0.1:1", SECRET, timeout=0.1), MODEL)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["checks"]), 2)
        self.assertEqual(report["checks"][0]["error"], "URLError")
        self.assertNotIn(SECRET, json.dumps(report))

    def test_base_url_validation(self):
        self.assertEqual(normalize_base("http://localhost:18030/v1/"), "http://localhost:18030")
        self.assertEqual(normalize_base("http://localhost/proxy/v1"), "http://localhost/proxy")
        for value in ["file:///secret", "http://user:secret@localhost", "http://localhost?key=secret",
                      "http://localhost#secret", "http://localhost:999999", "http://local\nhost", " http://localhost"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_base(value)


if __name__ == "__main__":
    unittest.main()
