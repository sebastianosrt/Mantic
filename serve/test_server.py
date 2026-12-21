"""serve/test_server.py - the max tokens budget over both APIs, against the mock engine (no GPU, no pack).

    python -m unittest serve.test_server -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import CTX_SLACK, ByteTokenizer, EngineDied, MockEngine, engine_model_path, Service, ManticEngine, request_timings, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
ANSWER = "x" * 2000                              # longer than the old 1024 fallback: one token per byte


class RecordingEngine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel):
        self.last_max_new = max_new
        yield from super().generate(ids, max_new, sampling, cancel)


class MaxTokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = RecordingEngine(tok, "</think>\n\n" + ANSWER, max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def call(self, api, text="hi", **budget):
        """-> (status, body, prompt tokens, completion tokens); `budget` is merged into the request as given."""
        msgs = [{"role": "user", "content": text}]
        if api == "openai":
            s, b = self.post("/v1/chat/completions", {"model": "m", "messages": msgs, **budget})
            u = b.get("usage", {})
            return s, b, u.get("prompt_tokens"), u.get("completion_tokens")
        s, b = self.post("/v1/messages", {"model": "m", "messages": msgs, **budget})
        u = b.get("usage", {})
        return s, b, u.get("input_tokens"), u.get("output_tokens")

    def test_unset_budget_is_the_rest_of_the_context(self):
        cases = {"openai": [{"max_tokens": -1}, {"max_tokens": 0}, {}, {"max_tokens": None},
                            {"max_completion_tokens": -1}, {"max_completion_tokens": None, "max_tokens": None}],
                 "anthropic": [{"max_tokens": -1}, {"max_tokens": 0}, {}, {"max_tokens": None}]}
        for api, budgets in cases.items():
            for budget in budgets:
                with self.subTest(api=api, budget=budget):
                    s, b, pt, ct = self.call(api, **budget)
                    self.assertEqual(s, 200, b)
                    self.assertEqual(self.engine.last_max_new, CTX - CTX_SLACK - pt)
                    self.assertGreater(ct, 1024)          # the whole answer, not cut at the old 1024 fallback

    def test_explicit_budget_is_honoured(self):
        for api, budget in [("openai", {"max_tokens": 50}), ("openai", {"max_completion_tokens": 50}),
                            ("openai", {"max_completion_tokens": 50, "max_tokens": 9}),
                            ("anthropic", {"max_tokens": 50}), ("openai", {"max_tokens": 1500}),
                            ("anthropic", {"max_tokens": 1500})]:
            with self.subTest(api=api, budget=budget):
                want = budget.get("max_completion_tokens") or budget["max_tokens"]
                s, b, _, ct = self.call(api, **budget)
                self.assertEqual(s, 200, b)
                self.assertEqual(self.engine.last_max_new, want)
                self.assertEqual(ct, want)

    def test_config_output_limit_and_request_precedence(self):
        from serve.server import sampling_defaults_from_config
        defaults = sampling_defaults_from_config({"sampling": {"max_tokens": 80}})
        with mock.patch.dict(self.svc.sampling_defaults, defaults):
            for api in ("openai", "anthropic"):
                for budget in ({}, {"max_tokens": None}, {"max_tokens": 25}, {"max_tokens": 0},
                               {"max_tokens": -1}, *([{"max_completion_tokens": 35}] if api == "openai" else [])):
                    with self.subTest(api=api, budget=budget):
                        status, body, pt, _ = self.call(api, **budget)
                        self.assertEqual(status, 200, body)
                        expected = budget.get("max_completion_tokens", budget.get("max_tokens"))
                        expected = 80 if expected is None else expected
                        self.assertEqual(self.engine.last_max_new,
                                         expected if expected > 0 else CTX - CTX_SLACK - pt)
                with mock.patch.object(self.svc, "shared", {"max_tokens": 60}):
                    status, body, _, _ = self.call(api)
                    self.assertEqual(status, 200, body)
                    self.assertEqual(self.engine.last_max_new, 60)

    def test_explicit_budget_over_the_context_is_rejected(self):
        for api in ("openai", "anthropic"):
            with self.subTest(api=api):
                s, b, _, _ = self.call(api, max_tokens=CTX)
                self.assertEqual(s, 400)
                self.assertIn("exceeds the context", b["error"]["message"])

    def test_unset_budget_with_a_near_full_prompt(self):
        _, _, pt0, _ = self.call("openai", max_tokens=1)
        overhead = pt0 - len("hi")                  # the template's tokens around the user text
        for api in ("openai", "anthropic"):
            _, _, pa, _ = self.call(api, max_tokens=1)
            over = pa - pt0                          # the Anthropic template may differ slightly
            with self.subTest(api=api, room=5):     # a few tokens left: the budget is exactly those
                text = "y" * (CTX - CTX_SLACK - overhead - over - 5)
                s, b, pt, ct = self.call(api, text=text, max_tokens=-1)
                self.assertEqual(s, 200, b)
                self.assertEqual(self.engine.last_max_new, 5)
                self.assertEqual(ct, 5)
            with self.subTest(api=api, room=0):     # nothing left: rejected, not truncated
                text = "y" * (CTX - CTX_SLACK - overhead - over)
                s, b, _, _ = self.call(api, text=text)
                self.assertEqual(s, 400, b)
                self.assertIn("no room to answer", b["error"]["message"])

    def test_debug_log_shows_the_resolved_budget(self):
        import contextlib
        import io
        os.environ["MANTIC_DEBUG"] = "1"
        try:
            for api in ("openai", "anthropic"):
                with self.subTest(api=api):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        _, _, pt, _ = self.call(api, max_tokens=-1)
                    self.assertIn(f"max_new={CTX - CTX_SLACK - pt} ", out.getvalue())
        finally:
            del os.environ["MANTIC_DEBUG"]


class FitMaxTokens(unittest.TestCase):
    """PR #24: --fit-max-tokens clamps an explicit budget that overshoots the context instead of a 400."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = RecordingEngine(tok, "</think>\n\n" + ANSWER, max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=True)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    post = MaxTokens.post
    call = MaxTokens.call

    def test_overshoot_is_clamped_to_the_room(self):
        for api in ("openai", "anthropic"):
            with self.subTest(api=api):
                s, b, pt, ct = self.call(api, max_tokens=CTX)
                self.assertEqual(s, 200, b)
                self.assertEqual(self.engine.last_max_new, CTX - CTX_SLACK - pt)

    def test_a_budget_that_fits_is_unchanged(self):
        s, b, _, ct = self.call("openai", max_tokens=50)
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.last_max_new, 50)

    def test_no_room_is_still_a_400(self):
        _, _, pt0, _ = self.call("openai", max_tokens=1)
        overhead = pt0 - len("hi")
        s, b, _, _ = self.call("openai", text="y" * (CTX - CTX_SLACK - overhead), max_tokens=100)
        self.assertEqual(s, 400, b)
        self.assertIn("no room to answer", b["error"]["message"])


class FakeVision:
    """The encoder's stand-in: the real ids and sizes (serve/vision.py), no helper process."""

    def __init__(self, directory):
        self.dir, self.seen = Path(directory), []

    def encode(self, data):
        import hashlib
        from serve.vision import block_rows, image_ids, picture_size
        self.seen.append(data)
        digest = hashlib.sha256(data).digest()
        return str(self.dir / f"{digest.hex()}.rows"), image_ids(digest, block_rows(*picture_size(data)))


def picture(width=640, height=488, shade=0) -> str:
    """A PNG of that size as an OpenAI / Anthropic data: URL source."""
    import base64
    from serve.test_vision import png
    data = png(width, height)
    if shade:   # (another picture of the same size: a different file)
        data = data + bytes([shade])
    return "data:image/png;base64," + base64.b64encode(data).decode()


class ImageInput(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def service(self, vision=True, context=CTX):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=context), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        if vision:
            svc.vision = FakeVision(self.tmp.name)
        return svc

    @staticmethod
    def blocks(ids):
        """The runs of negative ids: [(start, length)]."""
        runs, start = [], None
        for i, t in enumerate(ids + [0]):
            if t < 0 and start is None:
                start = i
            elif t >= 0 and start is not None:
                runs.append((start, i - start))
                start = None
        return runs

    def user(self, *parts):
        return [{"role": "user", "content": [
            {"type": "text", "text": p} if not p.startswith("data:") else {"type": "image", "source": p}
            for p in parts]}]

    def test_without_the_encoder_a_picture_is_refused(self):
        svc = self.service(vision=False)
        with self.assertRaisesRegex(ValueError, "reads no images"):
            svc.prepare(self.user("describe", picture()), None, {})

    def test_preflight_checks_before_encoding_and_verifies_actual_rows(self):
        from serve.vision import EncoderError
        svc = self.service(context=64)
        with self.assertRaisesRegex(ValueError, "no room"):
            svc.prepare(self.user("describe", picture()), None, {})
        self.assertEqual(svc.vision.seen, [])
        svc = self.service()
        svc.vision.encode = lambda data: ("wrong.rows", [-3])
        with self.assertRaisesRegex(EncoderError, "expected 206"):
            svc.prepare(self.user("describe", picture()), None, {})

    def test_a_picture_becomes_its_block(self):
        svc, kw = self.service(), {}
        ids, _, _ = svc.prepare(self.user("describe this", picture()), None, kw)
        (start, length), = self.blocks(ids)
        self.assertEqual(length, 206)                         # a 640 x 488 picture's block
        self.assertEqual(len(kw["_images"]), 1)
        self.assertEqual(Path(kw["_images"][0]).parent, Path(self.tmp.name))
        before, after = svc.tok.decode(ids[:start]), svc.tok.decode(ids[start + length:])
        self.assertTrue(before.endswith("describe this\n\n"), before[-40:])   # (parts joined by a blank line)
        self.assertTrue(after.startswith("<|im_end|>"), after[:40])
        self.assertNotIn("image", before[-20:] + after[:20])

    def test_two_pictures_in_order_and_the_same_one_again(self):
        svc, kw = self.service(), {}
        a, b = picture(), picture(1920, 1080)
        ids, _, _ = svc.prepare(self.user(a, "and", b, "then", a), None, kw)
        runs = self.blocks(ids)
        self.assertEqual([n for _, n in runs], [206, 968, 206])
        self.assertEqual(ids[runs[0][0]:runs[0][0] + 206], ids[runs[2][0]:runs[2][0] + 206])   # the same picture
        self.assertEqual(len(kw["_images"]), 3)
        self.assertEqual(kw["_images"][0], kw["_images"][2])

    def test_another_picture_of_the_same_size_has_other_ids(self):
        svc = self.service()
        one, _, _ = svc.prepare(self.user("x", picture()), None, {})
        two, _, _ = svc.prepare(self.user("x", picture(shade=7)), None, {})
        self.assertEqual(len(one), len(two))
        first = next(i for i, t in enumerate(one) if t < 0)
        self.assertEqual(one[:first], two[:first])
        self.assertNotEqual(one[first], two[first])          # the prompts part at the picture's first row

    def test_a_text_only_request_is_unchanged(self):
        svc, kw = self.service(), {}
        ids, _, _ = svc.prepare([{"role": "user", "content": "hello"}], None, kw)
        plain, _, _ = self.service(vision=False).prepare([{"role": "user", "content": "hello"}], None, {})
        self.assertEqual(ids, plain)
        self.assertEqual(kw["_images"], [])

    def test_the_token_count_is_exact(self):
        svc = self.service()
        for content in ("plain text", [{"type": "text", "text": "two"}, {"type": "image_url", "image_url": {"url": picture()}},
                                       {"type": "image_url", "image_url": {"url": picture(300, 5000)}}]):
            req = {"messages": [{"role": "user", "content": content}]}
            from serve.frontend import openai_to_messages
            messages, tools, kw = openai_to_messages(req)
            ids, _, _ = svc.prepare(messages, tools, kw)
            count = svc.count_tokens(req)
            self.assertEqual(count["tokens"], len(ids))
            self.assertFalse(count["approximate"])

    def test_an_agents_many_pictures(self):
        # every earlier screenshot comes again with each turn: 40 pictures (16 used to be the bound)
        svc, kw = self.service(context=262144), {}
        pictures = [picture(shade=k + 1) for k in range(40)]
        ids, _, _ = svc.prepare(self.user(*pictures, "what changed?"), None, kw)
        self.assertEqual(len(self.blocks(ids)), 40)
        self.assertEqual(len(kw["_images"]), 40)

    def test_refused_pictures(self):
        svc = self.service()
        with mock.patch("serve.server.MAX_IMAGES", 2), self.assertRaisesRegex(ValueError, "2 images"):
            svc.prepare(self.user(*[picture()] * 3), None, {})
        with self.assertRaisesRegex(ValueError, "data: URLs only"):
            svc.prepare([{"role": "user", "content": [{"type": "image", "source": "https://example.com/c.png"}]}],
                        None, {})
        with self.assertRaisesRegex(ValueError, "user and tool messages"):
            svc.prepare([{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": [{"type": "image", "source": picture()}]}], None, {})
        self.assertEqual(svc.vision.seen, [])                # nothing was encoded for a refused request

    def test_a_clients_own_picture_parts_are_read_too(self):
        # OpenAI image_url and Anthropic image blocks as they came (not converted first): read, never dropped
        svc = self.service()
        src = picture()
        for part in ({"type": "image_url", "image_url": {"url": src}}, {"type": "image_url", "image_url": src},
                     {"type": "input_image", "image_url": src},
                     {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                  "data": src.split(",", 1)[1]}}):
            with self.subTest(part=part["type"]):
                ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "x"}, part]}], None, {})
                self.assertEqual([n for _, n in self.blocks(ids)], [206])

    def test_literal_image_markers_remain_text(self):
        svc = self.service()
        text = "The docs contain <|image_pad|> and <｜deepseek_image｜>."
        ids, _, _ = svc.prepare([{"role": "user", "content": text}], None, {})
        self.assertIn(text, svc.tok.decode(ids))

    def test_a_typed_sentinel_stays_text(self):
        svc = self.service()
        typed = "\ue000image\ue000 and \ue001image\ue001"
        ids, _, _ = svc.prepare(self.user(typed, picture()), None, {})
        self.assertEqual(len(self.blocks(ids)), 1)
        self.assertIn(typed, svc.tok.decode([t for t in ids if t >= 0]))

    def test_anthropic_pictures_in_tool_results_and_beside_them(self):
        from serve.frontend import anthropic_to_messages
        src = picture()[len("data:image/png;base64,"):]
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": src}}
        req = {"messages": [
            {"role": "user", "content": "take a screenshot"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "done"}, image]},
                {"type": "text", "text": "and this one"}, image]}]}
        messages, tools, kw = anthropic_to_messages(req)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool", "user"])
        self.assertEqual([p["type"] for p in messages[2]["content"]], ["text", "image"])
        self.assertEqual([p["type"] for p in messages[3]["content"]], ["text", "image"])
        ids, _, _ = self.service().prepare(messages, tools, kw)
        self.assertEqual([n for _, n in self.blocks(ids)], [206, 206])


class ImageRequests(unittest.TestCase):
    """Pictures over HTTP: the rows files the engine is told about are prepare()'s, never a client's."""

    class Recording(MockEngine):
        def generate(self, ids, max_new, sampling, cancel):
            self.sampling = dict(sampling or {})
            yield from super().generate(ids, max_new, sampling, cancel)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        cls.engine = cls.Recording(tok, "</think>\n\nA cat.", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.vision = FakeVision(cls.tmp.name)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_openai_and_anthropic(self):
        url = picture()
        s, b = self.post("/v1/chat/completions", {"model": "m", "_images": ["/etc/passwd"], "messages": [
            {"role": "user", "content": [{"type": "text", "text": "what is it?"},
                                         {"type": "image_url", "image_url": {"url": url}}]}]})
        self.assertEqual(s, 200, b)
        files = self.engine.sampling["_images"]
        self.assertEqual(len(files), 1)
        self.assertEqual(Path(files[0]).parent, Path(self.tmp.name))
        self.assertEqual(b["usage"]["prompt_tokens"], len(self.engine.last_prompt))
        data = url.split(",", 1)[1]
        s, b = self.post("/v1/messages", {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
            {"type": "text", "text": "what is it?"}]}]})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.sampling["_images"], files)          # the same picture, the same file
        # a text request after it: no file, whatever the client sends
        s, b = self.post("/v1/chat/completions", {"model": "m", "_images": files, "messages": [
            {"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.sampling["_images"], [])

    def test_an_encoder_that_cannot_work_is_a_503(self):
        # (its projector deleted under the running service: the service's fault, so a client may try another)
        from unittest import mock
        from serve.vision import EncoderError
        gone = EncoderError("the vision encoder cannot start: its projector /m/p.gguf no longer exists")
        with mock.patch.object(self.svc.vision, "encode", side_effect=gone):
            for path, body in (("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": picture()}}]}]}),
                               ("/v1/messages", {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": picture().split(",", 1)[1]}}]}]})):
                with self.subTest(path=path):
                    s, b = self.post(path, body)
                    self.assertEqual((s, b["error"]["type"]), (503, "server_error"), b)
                    self.assertIn("no longer exists", b["error"]["message"])
        s, b = self.post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200, b)                                          # text is not affected

    def test_a_bad_picture_is_a_400(self):
        s, b = self.post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}]})
        self.assertEqual(s, 400, b)
        self.assertIn("data: URLs only", b["error"]["message"])

    def test_the_service_says_it_reads_images(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=10) as r:
            self.assertTrue(json.loads(r.read())["vision"]["available"])
        with urllib.request.urlopen(self.base + "/props", timeout=10) as r:
            self.assertTrue(json.loads(r.read())["modalities"]["vision"])

    def test_the_engine_names_only_the_encoders_files(self):
        from types import SimpleNamespace
        key = ManticEngine.image_key
        mine = SimpleNamespace(image_dir=Path(self.tmp.name))
        f = str(Path(self.tmp.name) / "ab.rows")
        self.assertEqual(key(mine, {}), "")
        self.assertEqual(key(mine, {"_images": [f, f]}), f" img={f},{f}")
        for files in (["/etc/passwd"], [f + ",x"], [str(Path(self.tmp.name) / "sub" / "a.rows")], [3]):
            with self.subTest(files=files), self.assertRaises(ValueError):
                key(mine, {"_images": files})
        with self.assertRaises(ValueError):
            key(SimpleNamespace(image_dir=None), {"_images": [f]})


def pack_tokenizer():
    """A real pack's tokenizer directory (MANTIC_TOKENIZER, or the checkout's), None without one."""
    for c in (os.environ.get("MANTIC_TOKENIZER", ""), str(ROOT / "models/ds41/pack/tokenizer")):
        if c and (Path(c) / "vocab.json").exists():
            return Path(c)
    return None


class PackRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.mantic_tokenizer import Tokenizer
        directory = pack_tokenizer()
        if not directory or not (directory / "chat_template.jinja").exists():
            raise unittest.SkipTest("requires the DS4.1 tokenizer and template")
        cls.tok = Tokenizer.from_dir(directory)
        cls.template = ChatTemplate(directory / "chat_template.jinja", cls.tok.tokens[0], True)

    def test_long_pieces_and_parallel_initial_encodes(self):
        from concurrent.futures import ThreadPoolExecutor
        import random
        rng = random.Random(231)
        for word in ["b" * 512, "ab" * 161, "aba" * 87] + [
                "".join(rng.choices("ab_cde012()BBB", k=225)) for _ in range(24)]:
            self.assertEqual(self.tok._bpe(word), self.tok._bpe_simple(word))
        fresh = type(self.tok).from_dir(pack_tokenizer())
        texts = ["<｜User｜>" + "a" * 4096 + "😀 text" * 1200 + str(i) for i in range(8)]
        def encode(text):
            return fresh.encode(text, parse_special=True)
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(encode, texts)),
                             [self.tok.encode(x, parse_special=True) for x in texts])

    def test_tiny_answers_start_outside_thinking(self):
        svc = Service(MockEngine(self.tok, "Hi"), self.tok, self.template)
        svc.think_budget = None
        for limit in (1, 2):
            req = dict(messages=[dict(role="user", content="hello")], max_tokens=limit)
            ids, thinking, n = svc.prepare(req["messages"], None, {}, limit)
            self.assertFalse(thinking)
            self.assertEqual(n, limit)
            self.assertEqual(svc.count_tokens(req)["tokens"], len(ids))

    def test_mock_uses_pack_end_of_turn(self):
        svc = Service(MockEngine(self.tok, "Hi"), self.tok, self.template)
        result = list(svc.run([0], False, None, 20, {}, threading.Event()))
        self.assertEqual(svc.history[-1]["finish"], "stop")
        self.assertTrue(result)
        self.assertEqual(self.tok.decode(svc.engine.script[:-1]), "Hi")

    def test_forced_dsml_prefix_and_arguments(self):
        from serve.server import (openai_to_messages, anthropic_to_messages, openai_collect,
                                  openai_chunks, anthropic_collect, anthropic_events)
        messages = [{"role": "user", "content": "call f"}]
        schema = {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}
        call = '<｜DSML｜ invoke name="f">\n'
        params = ('<｜DSML｜ parameter name="q" string="true">blue</｜DSML｜ parameter>\n'
                  '<｜DSML｜ parameter name="n" string="false">3</｜DSML｜ parameter>\n'
                  '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        for named in (True, False):
            for api in ("openai", "anthropic"):
                with self.subTest(api=api, named=named):
                    script = ("" if named else call) + params
                    svc = Service(MockEngine(self.tok, script), self.tok, self.template)
                    if api == "openai":
                        fn = dict(name="f", description="fetch", parameters=schema)
                        choice = dict(type="function", function={"name": "f"}) if named else "required"
                        req = dict(messages=messages, tools=[dict(type="function", function=fn)], tool_choice=choice)
                        msgs, tools, kw = openai_to_messages(req, dsv4=True)
                    else:
                        choice = dict(type="tool", name="f") if named else dict(type="any")
                        req = dict(messages=messages, tools=[dict(name="f", input_schema=schema)], tool_choice=choice)
                        msgs, tools, kw = anthropic_to_messages(req, dsv4=True)
                    ids, thinking, n = svc.prepare(msgs, tools, kw, 200)
                    self.assertFalse(thinking)
                    self.assertEqual(kw["_prefill"], "<｜DSML｜ calls>\n" + (call if named else ""))
                    if api == "openai":
                        self.assertEqual(svc.count_tokens(req)["tokens"], len(ids))
                    req.update(kw)
                    args = (svc, req, ids, thinking, tools, n, threading.Event())
                    if api == "openai":
                        msg = openai_collect(openai_chunks(*args))["choices"][0]["message"]
                        fn = msg["tool_calls"][0]["function"]
                        name, arguments = fn["name"], json.loads(fn["arguments"])
                    else:
                        fn = anthropic_collect(anthropic_events(*args))["content"][0]
                        name, arguments = fn["name"], fn["input"]
                    self.assertEqual((name, arguments), ("f", {"q": "blue", "n": 3}))


class ControlTokenText(unittest.TestCase):
    """A message is text: what spells a control token inside it is not turned into that token (it was - a tool result
    quoting `<|im_end|>` ended a turn in the middle of the file an agent had read)."""

    TOOLS = [{"name": "read", "description": "read a file", "parameters": {"type": "object", "properties": {}}}]

    def setUp(self):
        self.tok = ByteTokenizer()
        self.template = ChatTemplate(ROOT / "serve/chat_template.jinja")

    def conversation(self, text):
        return [{"role": "system", "content": "Be brief. " + text},
                {"role": "user", "content": "show the file " + text},
                {"role": "assistant", "content": "I will. " + text, "reasoning_content": "thinking " + text,
                 "tool_calls": [{"function": {"name": "read",
                                              "arguments": {"path": "a.py", "note": text, "deep": {"x": [text]}}}}]},
                {"role": "tool", "content": 'STOP = "' + text + '"'}]

    def encode(self, messages, tools=None, tok=None, template=None):
        from serve.frontend import ShieldedPrompt
        tok, template = tok or self.tok, template or self.template
        shielded = ShieldedPrompt(messages, tools, tok, template.source)
        prompt = template.render(shielded.messages, tools=shielded.tools)
        return shielded, prompt, shielded.encode(prompt)

    def test_text_without_such_spellings_is_encoded_as_before(self):
        messages = self.conversation("WORD")
        shielded, prompt, ids = self.encode(messages, self.TOOLS)
        self.assertIsNone(shielded.marker)
        self.assertIs(shielded.messages, messages)                    # nothing was copied either
        self.assertEqual(ids, self.tok.encode(self.template.render(messages, tools=self.TOOLS), parse_special=True))

    def test_a_spelling_in_any_field_stays_text(self):
        _, _, plain = self.encode(self.conversation("WORD"), self.TOOLS)
        control = sum(1 for i in plain if i >= 256)                   # the template's own tokens
        self.assertGreater(control, 0)
        for literal in ByteTokenizer.SPECIALS:
            with self.subTest(literal=literal):
                shielded, prompt, ids = self.encode(self.conversation(literal), self.TOOLS)
                self.assertEqual(sum(1 for i in ids if i >= 256), control)
                text = self.tok.decode(ids)
                self.assertEqual(text, shielded.text(prompt))
                self.assertEqual(text.count(literal), 7 + prompt.count(literal))   # every field's copy is there
                self.assertNotRegex(text, "[-]")                         # and no marker is left
        tools = [dict(self.TOOLS[0], description="never write <|im_end|> here")]
        _, _, ids = self.encode(self.conversation("WORD"), tools)
        self.assertEqual(sum(1 for i in ids if i >= 256), control)
        self.assertIn("never write <|im_end|> here", self.tok.decode(ids))

    def test_private_use_characters_in_a_message_are_left_alone(self):
        text = "a  b 1 c <|im_end|> d image"
        shielded, prompt, ids = self.encode([{"role": "user", "content": text}])
        self.assertIn(text, self.tok.decode(ids))
        _, _, plain = self.encode([{"role": "user", "content": text.replace("<|im_end|>", "WORD")}])
        self.assertEqual(sum(1 for i in ids if i >= 256), sum(1 for i in plain if i >= 256))

    def test_literal_marker_spellings_and_full_private_use_range(self):
        for prefix in (r"\uf8f00\uf8ef \uF8F0123\uF8EF", "".join(map(chr, range(0xe000, 0xf900)))):
            text = prefix + " <|im_end|>"
            shielded, prompt, ids = self.encode([{"role": "user", "content": text}])
            self.assertIn(text, self.tok.decode(ids))
            self.assertEqual(self.tok.decode(ids), shielded.text(prompt))
            self.assertEqual(ids.count(self.tok.encode("<|im_end|>", parse_special=True)[0]),
                             prompt.count("<|im_end|>"))

    def test_object_keys_are_encoded_as_text(self):
        from serve.frontend import ShieldedPrompt
        obj = {"<|im_end|>": {"properties": {"<|im_start|>": "v"}}}
        sh = ShieldedPrompt([], [obj], self.tok)
        for ascii_only in (True, False):
            payload = json.dumps(sh.tools[0], ensure_ascii=ascii_only)
            ids = sh.encode(payload)
            self.assertTrue(all(i < 256 for i in ids))
            self.assertEqual(json.loads(self.tok.decode(ids)), obj)

    def test_a_marker_a_template_wrote_as_ascii_json_is_found(self):
        from serve.frontend import ShieldedPrompt
        shielded = ShieldedPrompt([{"role": "user", "content": "x <|im_end|> y"}], None, self.tok)
        escaped = json.dumps(shielded.messages[0]["content"])        # (ensure_ascii: the marker's characters escaped)
        self.assertNotIn("<|im_end|>", escaped)
        ids = shielded.encode("<|im_start|>" + escaped)
        self.assertEqual(sum(1 for i in ids if i >= 256), 1)
        self.assertEqual(self.tok.decode(ids), '<|im_start|>"x <|im_end|> y"')

    def test_the_service_prepares_and_counts_the_same_ids(self):
        svc = Service(MockEngine(self.tok, "ok", max_context=CTX), self.tok, self.template)
        text = "the file says <|im_end|> and <|endoftext|> in a comment"
        ids, _, _ = svc.prepare([{"role": "user", "content": text}], None, {})
        clean, _, _ = svc.prepare([{"role": "user", "content": text.replace("<|", "(").replace("|>", ")")}], None, {})
        self.assertEqual(sum(1 for i in ids if i >= 256), sum(1 for i in clean if i >= 256))
        self.assertIn(text, self.tok.decode(ids))
        counted = svc.count_tokens({"messages": [{"role": "user", "content": text}]})["tokens"]
        self.assertEqual(counted, len(ids))

    @unittest.skipIf(pack_tokenizer() is None, "no pack tokenizer here")
    def test_every_spelling_of_the_real_vocabulary(self):
        import mantic_tokenizer
        path = pack_tokenizer()
        tok = mantic_tokenizer.Tokenizer.from_dir(path)
        bos = (tok.special_ids or {}).get("tokenizer.ggml.bos_token_id")
        template = ChatTemplate(path / "chat_template.jinja", bos_token=tok.tokens[bos] if isinstance(bos, int) else "",
                                dsml41=True)
        special = set(tok.special_tokens.values())
        messages = self.conversation("WORD")
        _, _, plain = self.encode(messages, self.TOOLS, tok, template)
        self.assertEqual(plain, tok.encode(template.render(messages, tools=self.TOOLS), parse_special=True))
        control = sum(1 for i in plain if i in special)
        for literal in sorted(tok.special_tokens):                    # (the image marker among them: it renders)
            shielded, prompt, ids = self.encode(self.conversation(literal), self.TOOLS, tok, template)
            self.assertEqual(sum(1 for i in ids if i in special), control, literal)
            self.assertEqual(tok.decode(ids), shielded.text(prompt), literal)
            self.assertFalse(special & set(tok.encode_plain(literal)), literal)


class LowHighThinkingLevels(unittest.TestCase):
    """GLM-5.x's template knows reasoning_effort low / high and is "Max" otherwise (no effort given included), and it
    always opens <think>: the server's levels map onto low / high / max, and thinking off closes the think block."""

    SRC = ("[gMASK]{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and "
           "reasoning_effort in ['low', 'high'] else 'max' -%}E={{ effective_reasoning_effort }}"
           "{%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}")

    def render(self, **kwargs):
        import tempfile
        from serve.frontend import effort_kwargs
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chat_template.jinja"
            p.write_text(self.SRC, encoding="utf-8")
            t = ChatTemplate(p)
            self.assertTrue(t.low_high_effort)
            return t.render([{"role": "user", "content": "hi"}], **effort_kwargs(kwargs.get("effort")))

    def test_levels(self):
        # GLM's own names: Off, Low, High, Max (no effort given: the template's Max)
        self.assertEqual(self.render(), "[gMASK]E=max<|assistant|><think>")
        self.assertEqual(self.render(effort="none"), "[gMASK]E=low<|assistant|><think></think>")
        self.assertEqual(self.render(effort="low"), "[gMASK]E=low<|assistant|><think>")
        self.assertEqual(self.render(effort="high"), "[gMASK]E=high<|assistant|><think>")
        self.assertEqual(self.render(effort="max"), "[gMASK]E=max<|assistant|><think>")

    def test_other_spellings(self):
        # OpenAI's medium (GLM has none) is High; xhigh / maximum are Max; minimal is off
        self.assertEqual(self.render(effort="medium"), "[gMASK]E=high<|assistant|><think>")
        self.assertEqual(self.render(effort="xhigh"), "[gMASK]E=max<|assistant|><think>")
        self.assertEqual(self.render(effort="minimal"), "[gMASK]E=low<|assistant|><think></think>")

    def test_level_names_and_budgets(self):
        from serve.frontend import budget_effort, effort_level
        self.assertEqual([effort_level(v) for v in ("none", "low", "medium", "high", "max", "xhigh", False, "?")],
                         ["none", "low", "high", "high", "max", "max", "none", None])
        self.assertEqual([budget_effort(n)["reasoning_effort"] for n in (1024, 4096, 16384)], ["low", "high", "max"])


class SpelledStopMarker(unittest.TestCase):
    """GLM-5.3 sometimes writes its turn's end, <|user|>, out of ordinary pieces: the answer must end there, and a
    '<|' that is not a marker must still reach the client."""

    class UserMarkerTok(ByteTokenizer):
        SPECIALS = ByteTokenizer.SPECIALS + ["<|user|>"]

    class Spelled(MockEngine):
        def __init__(self, tok, text):
            super().__init__(tok, "", max_context=CTX)
            self.script = list(text.encode("utf-8"))          # byte pieces only: no special id ever arrives

    def answer(self, text):
        tok = self.UserMarkerTok()
        svc = Service(self.Spelled(tok, text), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        out, done = "", None
        for kind, v in svc.run(tok.encode("hi"), False, None, 200, {}, threading.Event()):
            if kind == "event":
                out += v.text
            elif kind == "done":
                done = v
        return out, done["finish"]

    def test_marker_ends_the_answer(self):
        self.assertEqual(self.answer("71 is the largest.<|user|>The user asked"), ("71 is the largest.", "stop"))

    def test_lookalikes_pass(self):
        self.assertEqual(self.answer("a <|b|> and x<|use"), ("a <|b|> and x<|use", "length"))


class ClientShapes(unittest.TestCase):
    """What real clients send: Claude Code posts /v1/messages?beta=true (issue #55) and puts hook context into the
    conversation as a mid-conversation system message (issue #56); some OpenAI clients send a late developer message."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = RecordingPrompt(tok, "</think>\n\n2", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt_text(self):
        return bytes(i for i in self.engine.last_ids if i < 256).decode("utf-8", "replace")

    def test_query_string(self):
        body = {"model": "x", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}
        for path in ("/v1/messages?beta=true", "/v1/chat/completions?api-version=1", "/v1/messages/?beta=true"):
            status, b = self.post(path, body)
            self.assertEqual(status, 200, (path, b))
        status, _ = self.post("/v1/nothing?beta=true", body)
        self.assertEqual(status, 404)

    def test_anthropic_mid_conversation_system(self):
        status, b = self.post("/v1/messages?beta=true", {
            "model": "x", "max_tokens": 50,
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "1+1? digits only"}]},
                {"role": "system", "content": [{"type": "text", "text": "<system-reminder>answer in digits</system-reminder>"}]}]})
        self.assertEqual(status, 200, b)
        text = self.prompt_text()
        self.assertIn("You are terse.", text)
        self.assertIn("<system-reminder>answer in digits</system-reminder>", text)
        self.assertLess(text.index("You are terse."), text.index("1+1?"))          # the first system stays first
        self.assertLess(text.index("1+1?"), text.index("answer in digits"))        # the late one stays in place

    def test_openai_late_developer_and_system(self):
        status, b = self.post("/v1/chat/completions", {
            "model": "x", "max_tokens": 50,
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"},
                         {"role": "assistant", "content": "hi"}, {"role": "developer", "content": "Now use digits."},
                         {"role": "system", "content": "Also this."}, {"role": "user", "content": "1+1?"}]})
        self.assertEqual(status, 200, b)
        text = self.prompt_text()
        for part in ("Be brief.", "Now use digits.", "Also this.", "1+1?"):
            self.assertIn(part, text)

    def test_leading_system_unchanged(self):
        from serve.frontend import anthropic_to_messages, openai_to_messages
        msgs, _, _ = openai_to_messages({"messages": [{"role": "developer", "content": "D"}, {"role": "user", "content": "u"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        msgs, _, _ = anthropic_to_messages({"system": "S", "messages": [{"role": "user", "content": "u"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])


class HttpEdges(unittest.TestCase):
    def serve(self, engine, template=None):
        tok = ByteTokenizer()
        svc = Service(engine(tok), tok, template or ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, httpd.server_address[1]

    def test_a_request_the_template_refuses_is_answered(self):
        # The template raises for what it does not take (a role, a tool name). That is no ValueError: the handler
        # let it through, the connection closed without a response, and the client saw a network failure.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text("{%- for m in messages -%}{%- if m.role == 'tool' -%}"
                            "{{ raise_exception('Unknown role: ' ~ m.role) }}{%- endif -%}"
                            "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n")
            _, port = self.serve(lambda tok: MockEngine(tok, "ok", max_context=CTX), ChatTemplate(path))
        body = json.dumps({"model": "m", "max_tokens": 8, "messages": [
            {"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}]}).encode()
        for stream in (False, True):
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=body[:-1] + (b', "stream": true}' if stream else b"}"),
                                             headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=30)
            with caught.exception as e:
                self.assertEqual(e.code, 400)
                error = json.loads(e.read())["error"]
            self.assertEqual(error["type"], "invalid_request_error")
            self.assertIn("Unknown role: tool", error["message"])

    def test_props_say_how_many_requests_run_at_once(self):
        for parallel in (1, 4):
            _, port = self.serve(lambda tok: MockEngine(tok, "ok", max_context=CTX, parallel=parallel))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=30) as r:
                self.assertEqual(json.loads(r.read())["total_slots"], parallel)

    def test_a_whole_response_nobody_waits_for_is_stopped(self):
        # A response that is sent whole at the end learns nothing from writing: its client timed out and left, and
        # the request ran to its token limit. The socket is looked at while it generates.
        import socket
        svc, port = self.serve(lambda tok: MockEngine(tok, "</think>\n\n" + "word " * 400, max_context=CTX, delay_s=0.02))
        body = json.dumps({"model": "m", "max_tokens": 2000, "messages": [{"role": "user", "content": "hi"}]}).encode()
        client = socket.create_connection(("127.0.0.1", port))
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                       b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        end = time.monotonic() + 10
        while not svc.flights and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(svc.flights)
        client.close()
        while svc.flights and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(svc.flights, ())
        record = svc.metrics()["requests"][0]
        self.assertEqual(record["finish"], "disconnect")
        self.assertLess(record["output_tokens"], 400)         # (the whole answer is 2,000 tokens, 40 s of it)


class SamplingConfig(unittest.TestCase):
    def test_the_request_record_says_the_sampler_settings_and_who_set_them(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      sampling_defaults={"temperature": 1.0, "top_p": 1.0, "top_k": 0})
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def record(**fields):
            body = json.dumps({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                               **fields}).encode()
            with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=body,
                                                               headers={"Content-Type": "application/json"}),
                                        timeout=30) as r:
                r.read()
            return svc.metrics()["requests"][0]["sampling"]

        try:
            # nothing sent: the config's defaults - DeepSeek's recommended sampling, served as configured (no
            # nucleus, no top-k) - and the record says the client set none of them
            first = record()
            seed = first.pop("seed")           # (the seed the server drew for it: the next test)
            self.assertEqual(first, {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "from_request": []})
            self.assertTrue(type(seed) is int and seed > 0)
            self.assertEqual(svc.sampling_defaults["top_p"], 1.0)
            # a client that asks for greedy decoding
            self.assertEqual(record(temperature=0), {"temperature": 0, "top_p": 1.0, "top_k": 0,
                                                     "from_request": ["temperature"]})
            sent = record(temperature=0.7, top_p=0.9)
            self.assertEqual((sent["temperature"], sent["top_p"], sent["top_k"]), (0.7, 0.9, 0))
            self.assertEqual(sent["from_request"], ["temperature", "top_p"])
            # a client's own values are served as they are, and the record says the client asked
            sent = record(temperature=1.0, top_p=1.0, top_k=40)
            self.assertEqual((sent["top_p"], sent["top_k"], sent["from_request"]),
                             (1.0, 40, ["temperature", "top_k", "top_p"]))
            self.assertEqual(record(top_p=0.97)["top_p"], 0.97)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_request_without_a_seed_draws_its_own(self):
        # The engine samples a request that names no seed with seed 0 from draw 0: every answer with the same random
        # numbers, a retry the same answer again.  The server gives each such request a seed of its own.
        class Seen(MockEngine):
            seeds = []

            def generate(self, ids, max_new, sampling, cancel):
                self.seeds.append((sampling or {}).get("seed"))
                yield from super().generate(ids, max_new, sampling, cancel)

        tok = ByteTokenizer()
        engine = Seen(tok, "</think>\n\nok", max_context=CTX)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      sampling_defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 64})

        def run(**sampling):
            list(svc.run(tok.encode("hi"), False, None, 8, sampling, threading.Event()))
            return engine.seeds[-1], svc.metrics()["requests"][0]["sampling"]

        (a, record_a), (b, _) = run(), run()
        self.assertTrue(type(a) is int and type(b) is int and a > 0 and b > 0)
        self.assertNotEqual(a, b)
        self.assertEqual((record_a["seed"], record_a["from_request"]), (a, []))   # the record says which it ran with
        for given in (7, 0):                               # a request's own seed is kept: it asked to be reproducible
            seed, record = run(seed=given)
            self.assertEqual((seed, record["seed"], record["from_request"]), (given, given, ["seed"]))
        for bad in (-1, None, True, "7", 1.5):             # (not a seed: as if none was sent)
            self.assertTrue(type(run(seed=bad)[0]) is int and run(seed=bad)[0] > 0, bad)
        seed, record = run(temperature=0)                  # greedy: nothing is drawn, no seed
        self.assertIsNone(seed)
        self.assertNotIn("seed", record)
        # ... and on the engine's line: a sampled request carries its seed, a greedy one none
        self.assertIn(f"seed={a}", ManticEngine.sampling_keys({"temperature": 1.0, "seed": a}).split())
        self.assertEqual(ManticEngine.sampling_keys({"temperature": 0, "seed": a}).split(), ["temperature=0"])

    def test_the_thinking_budget_leaves_the_answer_its_quarter_and_no_fixed_cap_by_default(self):
        # DeepSeek's reasoning runs as long as the output allows: with no `thinking_budget` configured (None) it is
        # closed only where the last quarter of max_tokens - kept for the answer - begins; a configured budget caps
        # it below that; 0 never closes it
        class Seen(MockEngine):
            budgets = []

            def generate(self, ids, max_new, sampling, cancel):
                self.budgets.append((sampling or {}).get("_think_budget"))
                yield from super().generate(ids, max_new, sampling, cancel)

        tok = ByteTokenizer()
        engine = Seen(tok, "</think>\n\nok", max_context=1 << 20)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.think_end_id = 7                                # (the byte tokenizer has no single </think> token)
        for budget, max_new, want in ((None, 262144, 196608), (None, 2048, 1024), (32768, 262144, 32768),
                                      (None, 128, 64), (None, 1024, 512), (None, 3, 1),
                                      (0, 262144, None)):
            svc.think_budget = budget
            list(svc.run(tok.encode("hi"), True, None, max_new, {"temperature": 1.0}, threading.Event()))
            self.assertEqual(engine.budgets[-1], want, (budget, max_new))

    def test_a_close_at_or_after_the_budget_is_reported_and_a_late_one_says_so(self):
        # the engine closes the reasoning at token budget + 1; a close it had to ask for again comes later, and the
        # server's line says by how much (an early close - the model's own, or the loop guard's - says nothing)
        tok = ByteTokenizer()
        for script, want in (("abcd\x07\n\nok", "closed, answering"), ("abcdef\x07\n\nok", "closed, 2 token(s) late"),
                             ("ab\x07\n\nok", None)):
            svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            svc.think_end_id = 7                            # (byte 7 stands for </think>)
            svc.think_budget = 4
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                list(svc.run(tok.encode("hi"), True, None, 8192, {"temperature": 1.0}, threading.Event()))
            lines = [line for line in output.getvalue().splitlines() if "reached its budget" in line]
            if want is None:
                self.assertEqual(lines, [], script)
            else:
                self.assertEqual(len(lines), 1, script)
                self.assertIn(f"(4 tokens): {want}", lines[0])

    def test_penalties_the_engine_does_not_apply_are_said_once(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            for sampling in ({"temperature": 0.7}, {"repetition_penalty": 1.0, "presence_penalty": 0},
                             {"frequency_penalty": 0.5}, {"repetition_penalty": 1.1}):
                list(svc.run(tok.encode("hi"), False, None, 8, sampling, threading.Event()))
        self.assertEqual(output.getvalue().count("this engine applies none"), 1)

    def test_invalid_output_limits_refuse_startup(self):
        from serve.server import sampling_defaults_from_config
        for value in (True, False, 0, -1, 1.5, 80.0, "80", float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "sampling.max_tokens"):
                sampling_defaults_from_config({"sampling": {"max_tokens": value}})

    def test_startup_logs_context_and_all_sampling_values_before_loading(self):
        from serve import server
        from mantic_config import load
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            yaml_path = root / "mantic.yaml"
            yaml_path.write_text(json.dumps({"max_context": 524288, "sampling": {
                "temperature": 1.0, "top_p": 1.0, "top_k": 64, "max_tokens": 32768, "min_p": 0.05}}))
            cfg = load(yaml_path)
            cfg["tokenizer"] = str(root)
            (root / "vocab.json").write_text("{}")
            config = root / "config.json"
            config.write_text(json.dumps(cfg))
            tokenizer_module = mock.Mock()
            tokenizer_module.Tokenizer.from_dir.return_value = ByteTokenizer()
            output = io.StringIO()
            with mock.patch.object(sys, "argv", ["server", "--engine", "mantic", "--config", str(config)]), \
                 mock.patch.dict(sys.modules, {"mantic_tokenizer": tokenizer_module}), \
                 mock.patch.object(server, "bind_early"), \
                 mock.patch.object(server, "ManticEngine", side_effect=KeyboardInterrupt), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(server.main(), 130)
            text = output.getvalue()
            config_line = next(line for line in text.splitlines() if line.startswith("[mantic] config:"))
            self.assertIn("max_context=524288", config_line)
            for key, value in cfg["sampling"].items():   # (every value as configured: a top_p of 1.0 is no nucleus)
                self.assertIn(f"sampling.{key}={value}", config_line)
            self.assertNotIn("no nucleus is served as", text)
            self.assertNotIn("unknown key", text)
            self.assertLess(text.index(config_line), text.index("loading the model"))


class SamplingKeys(unittest.TestCase):
    """The GEN line's sampling keys: top_p and top_k always go (the engine's own defaults - a 0.95 nucleus, 20
    candidates - are not DeepSeek's); top_k 0 is no top-k, a list wider than the engine's 64 is those 64; a penalty
    always carries its window."""

    def keys(self, **sampling):
        return ManticEngine.sampling_keys(sampling).split()

    def test_top_k(self):
        self.assertIn("top_k=10", self.keys(temperature=0.7, top_k=10))
        self.assertIn("top_k=64", self.keys(temperature=0.7, top_k=64))
        self.assertIn("top_k=0", self.keys(temperature=0.7, top_k=0))       # no top-k: the whole vocabulary
        self.assertIn("top_k=64", self.keys(temperature=0.7, top_k=100))
        for bad in (-1, True, 2.5, "20", None):                               # (none given: no top-k)
            self.assertEqual([k for k in self.keys(temperature=0.7, top_k=bad) if k.startswith("top_k=")],
                             ["top_k=0"], bad)

    def test_top_p(self):
        # the engine's line carries the top_p it is given, 1.0 included (no nucleus)
        self.assertIn("top_p=1.0", self.keys(temperature=1.0, top_p=1.0, top_k=64))
        self.assertIn("top_p=0.9", self.keys(temperature=0.7, top_p=0.9))
        for bad in (0, -0.5, 1.5, True, "1.0", None):                         # (none given: no nucleus)
            self.assertEqual([k for k in self.keys(temperature=0.7, top_p=bad) if k.startswith("top_p=")],
                             ["top_p=1.0"], bad)
        self.assertEqual(self.keys(temperature=0, top_p=1.0), ["temperature=0"])   # greedy: no other sampler key

    def test_deepseek_recommended_sampling_reaches_the_engine_as_it_is(self):
        # temperature 1.0, top_p 1.0, no top-k: the engine's whole-vocabulary draw (src/kernels/cuda/sampler.cu)
        k = self.keys(temperature=1.0, top_p=1.0, top_k=0, seed=5)
        self.assertEqual([x for x in k if x.split("=")[0] in ("temperature", "top_p", "top_k", "min_p")],
                         ["temperature=1.0", "top_p=1.0", "top_k=0"])

    def test_tune_keys(self):
        k = self.keys(temperature=0, mantic_tune={"pcie_frac": 0.2, "spec_min_p": 0.7})
        self.assertIn("pcie_frac=0.2", k)
        self.assertIn("spec_min_p=0.7", k)
        bad = self.keys(mantic_tune={"pcie_frac": 3, "spec_min_p": True, "pool_workers": 2})
        self.assertFalse([x for x in bad if x.split("=")[0] in ("pcie_frac", "spec_min_p", "pool_workers")])

    def test_uncensor_key(self):
        # the refusal-direction edit's per-request switch: a bool only, greedy and sampled lines alike
        self.assertIn("abl=0", self.keys(temperature=0, uncensor=False))
        self.assertIn("abl=1", self.keys(temperature=0.7, uncensor=True))
        for bad in (None, 1, "true"):
            self.assertFalse([k for k in self.keys(temperature=0.7, uncensor=bad) if k.startswith("abl=")], bad)

    def test_uncensor_arg(self):
        from serve.server import engine_args
        self.assertEqual(engine_args({"args": ["--glm-pack", "p"], "uncensor": "m.abl"})[-2:], ["--uncensor", "m.abl"])
        self.assertNotIn("--uncensor", engine_args({"args": ["--glm-pack", "p"]}))

    def test_penalty_window(self):
        self.assertIn("penalty_last_n=64", self.keys(presence_penalty=1.5))
        self.assertIn("penalty_last_n=4096", self.keys(repetition_penalty=1.1, penalty_last_n=4096))
        self.assertFalse([k for k in self.keys(temperature=0.7) if k.startswith("penalty")])




class GpuChoice(unittest.TestCase):
    """Issue #51: the config's \"gpu\" reaches the engine as CUDA_VISIBLE_DEVICES, numbered like nvidia-smi."""

    def test_env(self):
        from serve.server import child_env
        env = child_env({"gpu": 1})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        plain = child_env({})                     # no choice: the environment as it was (existing installs)
        self.assertEqual(plain.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.assertEqual(plain.get("CUDA_DEVICE_ORDER"), os.environ.get("CUDA_DEVICE_ORDER"))

    def test_hip_igpu_lane(self):
        """A HIP engine on one discrete Radeon of an APU: the iGPU is listed after it, for the iGPU lane."""
        from unittest import mock
        from serve import server
        with mock.patch.object(server, "amd_igpu_index", return_value=1):
            self.assertEqual(server.child_env({"gpu": [0], "backend": "hip"})["HIP_VISIBLE_DEVICES"], "0,1")
            self.assertEqual(server.child_env({"gpu": [1], "backend": "hip"})["HIP_VISIBLE_DEVICES"], "1")
            off = {"gpu": [0], "backend": "hip", "env": {"MANTIC_IGPU": "0"}}
            self.assertEqual(server.child_env(off)["HIP_VISIBLE_DEVICES"], "0")
            split = {"gpu": [0, 2], "backend": "hip"}   # a layer split numbers its later GPUs itself
            self.assertEqual(server.child_env(split)["HIP_VISIBLE_DEVICES"], "0,2")
        with mock.patch.object(server, "amd_igpu_index", return_value=None):
            self.assertEqual(server.child_env({"gpu": [0], "backend": "hip"})["HIP_VISIBLE_DEVICES"], "0")

    def test_hip_hw_queues(self):
        """HIP engines get two hardware queues unless the shell or the config sets them (R9700 prompts +33-48%)."""
        from unittest import mock
        from serve import server
        with mock.patch.object(server, "amd_igpu_index", return_value=None):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GPU_MAX_HW_QUEUES", None)
                self.assertEqual(server.child_env({"gpu": [0], "backend": "hip"})["GPU_MAX_HW_QUEUES"], "2")
                own = {"gpu": [0], "backend": "hip", "env": {"GPU_MAX_HW_QUEUES": "4"}}
                self.assertEqual(server.child_env(own)["GPU_MAX_HW_QUEUES"], "4")   # the config's wins
                self.assertNotIn("GPU_MAX_HW_QUEUES", server.child_env({"gpu": [0]}))   # CUDA: untouched
            with mock.patch.dict(os.environ, {"GPU_MAX_HW_QUEUES": "1"}):
                self.assertEqual(server.child_env({"gpu": [0], "backend": "hip"})["GPU_MAX_HW_QUEUES"], "1")   # the shell's

    def test_amd_igpu_index(self):
        import tempfile
        from serve.server import amd_igpu_index
        with tempfile.TemporaryDirectory() as d:
            for n, props in {"0": "simd_count 0\ngfx_target_version 0", "1": "simd_count 128\ngfx_target_version 120001",
                             "2": "simd_count 80\ngfx_target_version 110501"}.items():
                os.makedirs(os.path.join(d, n))
                with open(os.path.join(d, n, "properties"), "w") as f:
                    f.write(props + "\n")
            self.assertEqual(amd_igpu_index(d), 1)
            self.assertIsNone(amd_igpu_index(os.path.join(d, "missing")))

    def fake_kfd(self, d, nodes):
        for n, props in nodes.items():
            os.makedirs(os.path.join(d, n))
            with open(os.path.join(d, n, "properties"), "w") as f:
                f.write(props + "\n")

    def test_amd_gpu_nodes(self):
        import tempfile
        from serve.server import amd_gpu_nodes
        with tempfile.TemporaryDirectory() as d:
            self.fake_kfd(d, {"0": "simd_count 0\ngfx_target_version 0",
                              "1": "simd_count 128\ngfx_target_version 120001\nlocation_id 50944\ndomain 0",
                              "2": "simd_count 80\ngfx_target_version 110501\nlocation_id 51200\ndomain 0"})
            self.assertEqual(amd_gpu_nodes(d), [
                {"index": 0, "arch": "gfx1201", "igpu": False, "pci": "0000:c7:00.0"},
                {"index": 1, "arch": "gfx1151", "igpu": True, "pci": "0000:c8:00.0"}])

    def test_hip_gpu_pci(self):
        """The config's PCI addresses name the cards when HIP numbers them otherwise (an eGPU found after the iGPU)."""
        import contextlib
        import io
        from unittest import mock
        from serve import server
        swapped = [{"index": 0, "arch": "gfx1151", "igpu": True, "pci": "0000:c8:00.0"},
                   {"index": 1, "arch": "gfx1201", "igpu": False, "pci": "0000:c7:00.0"}]
        cfg = {"gpu": [0], "gpu_pci": ["0000:c7:00.0"], "backend": "hip"}
        with mock.patch.object(server, "amd_gpu_nodes", return_value=swapped), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(server.hip_gpu_list(cfg), [1])
            self.assertEqual(server.child_env(cfg)["HIP_VISIBLE_DEVICES"], "1,0")   # the iGPU lane after it
            self.assertIn("HIP number 1 now", out.getvalue())
            gone = dict(cfg, gpu_pci=["0000:03:00.0"])                           # card not there: the numbers
            self.assertEqual(server.hip_gpu_list(gone), [0])
            self.assertIn("WARNING: no AMD GPU at 0000:03:00.0", out.getvalue())
        with mock.patch.object(server, "amd_gpu_nodes", return_value=[]):        # KFD metadata unavailable: keep configured indices
            self.assertEqual(server.hip_gpu_list(cfg), [0])
        self.assertEqual(server.hip_gpu_list({"gpu": [0, 2]}), [0, 2])           # older configs: as before


class RecordingPrompt(MockEngine):
    def generate(self, ids, max_new, sampling, cancel):
        self.last_ids = list(ids)
        yield from super().generate(ids, max_new, sampling, cancel)


class DyingEngine(MockEngine):
    """Issue #27: an engine that dies after a few tokens of its first answer, and comes back when restarted."""

    def __init__(self, tok, script, max_context):
        super().__init__(tok, script, max_context=max_context)
        self.dead, self.restarts, self.die_after = False, 0, 5

    def alive(self):
        return not self.dead

    def restart(self):
        self.dead, self.die_after = False, None
        self.restarts += 1

    def generate(self, ids, max_new, sampling, cancel):
        for i, t in enumerate(super().generate(ids, max_new, sampling, cancel)):
            if self.die_after is not None and i == self.die_after:
                self.dead = True
                raise EngineDied("the engine stopped unexpectedly (exit code -9)")
            yield t


class CudaContextLost(unittest.TestCase):
    """An ERR naming a sticky CUDA error ends the engine (2026-10-19: V4.1 past 16K tokens, then 125 empty answers)."""

    def test_classification(self):
        from serve.server import cuda_context_lost
        self.assertTrue(cuda_context_lost("glm token completion: an illegal memory access was encountered"))
        self.assertTrue(cuda_context_lost("glm lending copies: unspecified launch failure"))
        self.assertFalse(cuda_context_lost("the prompt (70000 tokens) is longer than the context"))
        self.assertFalse(cuda_context_lost("an image must be a data: URL"))


class EngineDeath(unittest.TestCase):
    """Issue #27: a dead engine is an error (not "length"), and the next request starts it again."""

    def test_error_then_restart(self):
        tok = ByteTokenizer()
        eng = DyingEngine(tok, "</think>\n\n" + ANSWER, max_context=CTX)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(body):
                req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, r.read().decode()
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, e.read().decode()
            msgs = [{"role": "user", "content": "hi"}]
            code, text = post({"model": "m", "messages": msgs, "max_tokens": 50, "stream": True})
            self.assertEqual(code, 200)
            self.assertIn('"error"', text)
            self.assertIn("stopped unexpectedly", text)
            self.assertTrue(text.rstrip().endswith("data: [DONE]"))
            self.assertEqual(svc.metrics()["requests"][0]["finish"], "error")
            code, text = post({"model": "m", "messages": msgs, "max_tokens": 50})
            self.assertEqual(code, 200, text)
            self.assertEqual(eng.restarts, 1)
            self.assertEqual(json.loads(text)["usage"]["completion_tokens"], 50)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_engine_err_mid_stream(self):
        """The engine's ERR line after the stream started reaches the client as an error event (it used to be a
        400 written into the open stream, which clients read as an empty answer)."""
        class ErrEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel):
                yield None                                  # a prompt-progress heartbeat: the stream has started
                raise ValueError("verify: layer 31 never rang (an illegal memory access was encountered)")

        tok = ByteTokenizer()
        svc = Service(ErrEngine(tok, ANSWER, max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for path, body in [("/v1/chat/completions", {"model": "m", "stream": True, "max_tokens": 20,
                                                          "messages": [{"role": "user", "content": "hi"}]}),
                               ("/v1/messages", {"model": "m", "stream": True, "max_tokens": 20,
                                                 "messages": [{"role": "user", "content": "hi"}]})]:
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    text = r.read().decode()
                self.assertIn("illegal memory access", text, path)
                self.assertNotIn("HTTP/1", text, path)
                self.assertEqual(svc.metrics()["requests"][0]["finish"], "error")
        finally:
            httpd.shutdown()
            httpd.server_close()


class LiveRate(unittest.TestCase):
    """The Monitor's Speed readout: live.tok_s is a rate, and a request that never got a DONE keeps no counters.

    It used to be `generated / (now - first_token)` - the mean since the first token, whose first sample is
    1/elapsed.  Against a paced engine that reads five-digit numbers for the first instant of every answer and
    undershoots for the first second after that.  It is now the rate over the last RATE_WINDOW_S, with the mean
    still available as `live.tok_s_mean` for anyone who wants it."""

    PACE_S = 0.02                    # 50 tokens/s: a 30-token answer takes about 0.6 s
    TOKENS = 30

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x" * self.TOKENS, max_context=CTX, delay_s=self.PACE_S)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.loads(r.read())

    def test_prefill_rate_excludes_cached_tokens(self):
        import io
        import queue
        from types import SimpleNamespace
        engine = ManticEngine.__new__(ManticEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO())
        engine.lines = queue.Queue()
        engine.can_stop = False
        engine.max_context = 262144
        engine.prefill_tok_s_mean = 9999.0
        engine.lines.put("PP 10000 12000 2000 1000.0")  # 8000 cached, 2000 newly read in two seconds
        engine.lines.put("DONE 1 12000 4000 10 stop 0 0 8000")
        gen = engine.generate([1], 1, {}, threading.Event())
        self.assertIsNone(next(gen))
        self.assertEqual(engine.progress, (10000, 12000))
        self.assertEqual(engine.prefill_tok_s_mean, 1000.0)
        self.svc.engine = engine
        self.svc.status.update(busy=True, first_token=None)
        self.assertEqual(self.metrics()["live"]["prefill_tok_s_mean"], 1000.0)
        self.assertNotIn("prefill_tok_s", self.metrics()["live"])
        self.assertEqual(self.svc._prefill_tok_s_mean(), 1000.0)
        self.svc.status.update(first_token=time.time(), generated=1)
        self.assertEqual(self.svc._prefill_tok_s_mean(), 0.0)
        self.assertEqual(list(gen), [])
        timings = request_timings(12000, 1, engine.last)
        self.assertEqual(timings["prompt_per_second"], 1000.0)
        engine.lines.put("PP 8000 12000")
        engine.lines.put("DONE 0 12000 0 0 stop 0 0 12000")
        gen = engine.generate([1], 1, {}, threading.Event())
        next(gen)
        self.assertIsNone(engine.prefill_tok_s_mean)
        list(gen)
        self.svc.status["busy"] = False
        self.assertIsNone(self.metrics()["live"]["prefill_tok_s_mean"])

    def test_the_live_number_is_a_rate(self):
        live_samples, stop = [], threading.Event()

        def poll():                                   # what the Monitor polls, at 10 ms
            while not stop.is_set():
                live = self.metrics()["live"]
                if live["state"] == "generating" and live["tok_s"] is not None:
                    live_samples.append((live["generated"], live["tok_s"], live["tok_s_mean"]))
                time.sleep(0.01)

        body = json.dumps({"model": "m", "max_tokens": self.TOKENS, "temperature": 0,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                                               headers={"Content-Type": "application/json"}),
                                        timeout=30) as r:
                usage = json.loads(r.read())["usage"]
        finally:
            stop.set()
            watcher.join(2)
        true_rate = usage["completion_tokens"] / (time.time() - t0)
        self.assertGreaterEqual(len(live_samples), 3, "too few live readings to judge the readout")
        self.assertLess(max(s for _g, s, _m in live_samples), 4 * true_rate,
                        f"live.tok_s peaked at {max(s for _g, s, _m in live_samples):.1f} tok/s "
                        f"for a {true_rate:.1f} tok/s engine")
        self.assertEqual(self.metrics()["live"]["state"], "idle")
        self.assertIsNone(self.metrics()["live"]["tok_s"])

    def test_a_request_without_a_done_keeps_no_engine_counters(self):
        """An engine that dies mid-answer: the previous request's `last` must not become this row's decode rate."""
        class HalfDead(MockEngine):
            last = {"generated": 99, "prompt_tokens": 9, "prompt_ms": 10.0, "decode_ms": 100.0, "finish": "stop"}

            def generate(self, ids, max_new, sampling, cancel):
                for i, t in enumerate(super().generate(ids, max_new, sampling, cancel)):
                    if i == 3:
                        raise EngineDied("the engine stopped unexpectedly (exit code -9)")
                    yield t

        tok = ByteTokenizer()
        svc = Service(HalfDead(tok, "x" * self.TOKENS, max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps({"model": "m", "max_tokens": self.TOKENS, "stream": True,
                               "messages": [{"role": "user", "content": "hi"}]}).encode()
            with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=body,
                                                               headers={"Content-Type": "application/json"}),
                                        timeout=30) as r:
                text = r.read().decode()
            self.assertIn('"error"', text)
            row = svc.metrics()["requests"][0]
            self.assertEqual(row["finish"], "error")
            self.assertEqual(row["output_tokens"], 3)
            self.assertIsNone(row["decode_tok_s"], "the previous request's counters were recorded as this one's")
            self.assertIsNone(row["engine_generated"])
        finally:
            httpd.shutdown()
            httpd.server_close()






class ClockedEngine(MockEngine):
    """The mock engine with ManticEngine's clock: `last` as the engine's DONE line gives it, the conversation cache
    holding the first REUSED tokens of every prompt."""
    REUSED = 5

    def generate(self, ids, max_new, sampling, cancel):
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel):
                n += 1
                yield t
        finally:          # as ManticEngine reads its DONE line: also when the server closes the request at a stop token
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 40.0, "decode_ms": 20.0 * max(0, n - 1),
                         "finish": "stop", "reused": min(self.REUSED, len(ids)), "hits": 9, "lookups": 10}


class UsageAndStatus(unittest.TestCase):
    """What clients read besides the text: the part of the prompt the conversation cache held (OpenAI's
    prompt_tokens_details.cached_tokens, Anthropic's cache_read_input_tokens), llama.cpp's timings, GET /v1/status."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = ClockedEngine(tok, "</think>\n\nok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()

    def chat(self, path, stream=False):
        body = {"model": "x", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}], "stream": stream}
        status, raw = self.request(path, body)
        self.assertEqual(status, 200)
        if not stream:
            return json.loads(raw)
        return [json.loads(line[6:]) for line in raw.decode().splitlines()
                if line.startswith("data: {")]

    def test_openai(self):
        b = self.chat("/v1/chat/completions")
        u, t = b["usage"], b["timings"]
        self.assertEqual(u["prompt_tokens_details"]["cached_tokens"], ClockedEngine.REUSED)
        self.assertEqual(t["cache_n"], ClockedEngine.REUSED)
        self.assertEqual(t["prompt_n"] + t["cache_n"], u["prompt_tokens"])
        self.assertEqual(t["predicted_n"], u["completion_tokens"])
        self.assertAlmostEqual(t["prompt_per_second"], t["prompt_n"] / 0.040, delta=0.1)
        self.assertAlmostEqual(t["predicted_per_second"], 50.0, delta=0.1)            # 20 ms a token

    def test_openai_stream(self):
        last = self.chat("/v1/chat/completions", stream=True)[-1]
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], ClockedEngine.REUSED)
        self.assertEqual(last["timings"]["cache_n"], ClockedEngine.REUSED)

    def test_anthropic(self):
        u = self.chat("/v1/messages")["usage"]
        self.assertEqual(u["cache_read_input_tokens"], ClockedEngine.REUSED)
        self.assertEqual(u["input_tokens"] + u["cache_read_input_tokens"], len(self.engine.last_prompt))
        self.assertGreater(u["output_tokens"], 0)

    def test_v1_status(self):
        self.chat("/v1/chat/completions")
        status, raw = self.request("/v1/status")
        self.assertEqual(status, 200)
        s = json.loads(raw)
        self.assertEqual(s["model"], self.svc.model)
        self.assertEqual(s["context"]["max_positions"], CTX)
        self.assertEqual(s["concurrency"]["serving"], 1)
        self.assertFalse(s["vision"]["available"])
        self.assertEqual(s["activity"]["in_flight"], 0)
        self.assertGreaterEqual(s["activity"]["requests"], 1)
        self.assertEqual(s["last_timings"]["cache_n"], ClockedEngine.REUSED)
        self.assertIn("at", s["last_timings"])

    def test_no_clock(self):
        """An engine without a clock (MockEngine): no timings, nothing cached."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            data = json.dumps({"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                b = json.loads(r.read())
            self.assertNotIn("timings", b)
            self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertIsNone(svc.v1_status()["last_timings"])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TimingsDrafts(unittest.TestCase):
    def test_decode_intervals_use_engine_count_and_exclude_first_token(self):
        for count in (0, 1, 2, 4):
            t = request_timings(5, 1, dict(generated=count, decode_ms=20, prompt_ms=10))
            self.assertEqual(t["predicted_n"], 1)
            self.assertEqual(t["engine_generated"], count)
            self.assertEqual(t["decoded_intervals"], max(0, count - 1))
            self.assertEqual(t["predicted_per_second"], 50 * (count - 1) if count > 1 else None)


    """`timings` carries the speculative draft counts (PR #83's fields) only when the engine reported them."""

    def test_draft_fields(self):
        base = {"prompt_ms": 100.0, "decode_ms": 200.0, "generated": 20, "reused": 4}
        t = request_timings(24, 20, dict(base, drafts_offered=15, drafts_accepted=11))
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (15, 11))
        self.assertEqual((t["prompt_n"], t["cache_n"]), (20, 4))
        self.assertNotIn("draft_n", request_timings(24, 20, base))
        self.assertIsNone(request_timings(24, 20, {}))


class PrefixCacheDiagnostics(unittest.TestCase):
    def test_cache_protocol_and_done_preserve_separate_cache_counters(self):
        engine = ManticEngine.__new__(ManticEngine)
        engine._parse_cache("CACHE kind=prefix reason=none matched=197085 reused=196608 fresh=12641 restore_ms=0.42")
        engine._parse_done("DONE 32 209249 1000 2000 length 4 8 196608 100 200 4")
        self.assertEqual(engine.last["cache"], {"kind": "prefix", "reason": "none", "matched": 197085,
                         "reused": 196608, "fresh": 12641, "restore_ms": .42})
        self.assertEqual((engine.last["reused"], engine.last["hits"], engine.last["lookups"]), (196608, 100, 200))

    def test_invalid_optional_diagnostics_do_not_break_generation(self):
        engine = ManticEngine.__new__(ManticEngine)
        engine._parse_cache("CACHE fresh=bad restore_ms=nan unexpected=ignored")
        self.assertEqual(engine.cache_info, {})

    def test_first_token_has_no_measurable_generation_rate(self):
        import collections
        import contextlib
        import io
        service = Service.__new__(Service)
        service.status_lock = threading.Lock()
        service.status = {"busy": True, "first_token": time.time(), "started": time.time() - 100,
                          "generated": 1, "phase": "thinking", "max_tokens": 32768}
        service.rate = collections.deque([(time.time(), 1)])
        self.assertEqual(service._tok_s(), 0.0)
        self.assertEqual(service._tok_s_mean(), 0.0)
        output = io.StringIO()
        with contextlib.redirect_stdout(output): service._progress(0)
        self.assertIn("0.0 tok/s", output.getvalue())


class PrefillProgressLogging(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=CTX)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.status.update(busy=True, first_token=None, started=1000.0, prompt_tokens=96213)
        self.svc._prefill_log_started = 100.0
        self.engine.progress = (32768, 96213)
        self.engine.prompt_reused = 0
        self.engine.prefill_tok_s_mean = 1296.7
        self.engine.prefill_phase = "compute"

    def progress(self, elapsed, wall_time=None, last_print=0):
        output = io.StringIO()
        with mock.patch("serve.server.time.monotonic", return_value=100 + elapsed), \
                mock.patch("serve.server.time.time", return_value=1000 + elapsed if wall_time is None else wall_time), \
                contextlib.redirect_stdout(output):
            self.svc._progress(last_print, every=10.0)
        return output.getvalue()

    def test_live_average_recomputes_unchanged_chunk_and_pool_return(self):
        samples = [(32768, 30, "1,092.3"), (32768, 40, "819.2"), (65536, 51, "1,285.0"),
                   (93544, 62, "1,508.8"), (96213, 72, "1,336.3"), (96213, 82, "1,173.3")]
        for read, elapsed, rate in samples:
            with self.subTest(read=read, elapsed=elapsed):
                self.engine.progress = (read, 96213)
                phase = self.engine.prefill_phase = "pool_return" if read == 96213 else "compute"
                self.assertEqual(self.progress(elapsed),
                                 f"[mantic] reading the prompt: {read:,} of 96,213 tokens, "
                                 f"prefill avg {rate} tok/s, phase={phase}, {elapsed} s so far\n")
                self.assertEqual(self.svc._prefill_tok_s_mean(), 1296.7)
                self.assertEqual(self.engine.prefill_tok_s_mean, 1296.7)

    def test_cached_prefix_is_excluded(self):
        self.engine.progress = (10000, 12000)
        self.engine.prompt_reused = 8000
        line = self.progress(2)
        self.assertIn("8,000 cached, 2,000 newly read, prefill avg 1,000.0 tok/s", line)
        self.assertIn("prefill avg 500.0 tok/s", self.progress(4))
        self.engine.progress = (8000, 12000)
        self.assertIn("8,000 cached, 0 newly read, prefill avg 0.0 tok/s", self.progress(4))
        self.engine.progress, self.engine.prompt_reused = (0, 12000), 0
        self.assertIn("prefill avg 0.0 tok/s", self.progress(4))

    def test_missing_or_invalid_counters_are_unavailable(self):
        for progress, cached in [(None, 0), ((1,), 0), ((None, 12), 0), ((-1, 12), 0),
                                 ((13, 12), 0), ((0, 0), 0), ((float("nan"), 12), 0),
                                 ((10, 12), None), ((10, 12), -1), ((10, 12), 11),
                                 ((10, 12), float("inf")), ((10, 12), "8")]:
            with self.subTest(progress=progress, cached=cached):
                self.engine.progress, self.engine.prompt_reused = progress, cached
                self.assertIn("prefill avg n/a tok/s", self.progress(10))

    def test_monotonic_elapsed_and_existing_heartbeat_cadence(self):
        self.assertEqual(self.progress(30), self.progress(30, wall_time=99999))
        self.assertEqual(self.progress(30, last_print=1025), "")
        for elapsed in (0, -1, float("inf"), float("nan")):
            with self.subTest(elapsed=elapsed):
                self.assertIn("prefill avg n/a tok/s", self.progress(elapsed, wall_time=1030))
        self.svc._prefill_log_started = None
        self.assertIn("prefill avg n/a tok/s", self.progress(30))

    def test_decode_log_is_unchanged(self):
        self.svc.status.update(first_token=1020.0, phase="answering", generated=21, max_tokens=100)
        self.assertEqual(self.progress(30), "[mantic] answering: 21 of max 100 tokens, 2.0 tok/s, 30 s\n")

    def test_clock_resets_after_restart_and_clears_on_completion_disconnect_and_error(self):
        clock = [100.0]
        def restart():
            clock[0] += 60.0
        def generate(ids, max_new, sampling, cancel):
            yield None
            if sampling.get("fail"):
                raise ValueError("test engine failure")
        self.engine.alive = lambda: False
        self.engine.restart = restart
        self.engine.generate = generate
        with mock.patch("serve.server.time.monotonic", side_effect=lambda: clock[0]), \
                contextlib.redirect_stdout(io.StringIO()):
            for ending in ("complete", "cancel", "disconnect", "error"):
                with self.subTest(ending=ending):
                    clock[0] += 100.0  # previous request time must not carry over
                    cancel = threading.Event()
                    gen = self.svc.run([1], False, [], 2, {"fail": ending == "error"}, cancel)
                    self.assertEqual(next(gen), ("ping", None))
                    self.assertEqual(self.svc._prefill_log_started, clock[0])
                    self.assertNotIn("_prefill_log_started", self.svc.status)
                    if ending == "disconnect":
                        gen.close()
                    elif ending == "error":
                        with self.assertRaisesRegex(ValueError, "test engine failure"):
                            list(gen)
                    else:
                        if ending == "cancel":
                            cancel.set()
                        list(gen)
                    self.assertIsNone(self.svc._prefill_log_started)

    def test_queue_wait_does_not_count_toward_prompt_time(self):
        self.svc._prefill_log_started = None
        self.svc.fifo = mock.Mock()
        self.svc.fifo.acquire.side_effect = [False, True]
        def generate(*args):
            yield None
        self.engine.generate = generate
        with mock.patch("serve.server.time.monotonic", return_value=100.0) as clock, \
                contextlib.redirect_stdout(io.StringIO()):
            gen = self.svc.run([1], False, [], 2, {}, threading.Event())
            self.assertEqual(next(gen), ("ping", None))  # queued heartbeat
            self.assertIsNone(self.svc._prefill_log_started)
            clock.return_value = 200.0
            self.assertEqual(next(gen), ("ping", None))  # prompt heartbeat
            self.assertEqual(self.svc._prefill_log_started, 200.0)
            gen.close()
            self.assertIsNone(self.svc._prefill_log_started)

    def test_cancelled_waiter_preserves_active_request_clock(self):
        cancel = threading.Event()
        cancel.set()
        with self.svc.fifo:
            self.assertEqual(list(self.svc.run([1], False, [], 2, {}, cancel)), [])
        self.assertEqual(self.svc._prefill_log_started, 100.0)
        self.assertEqual(self.svc.status["queued"], 0)


class StallWatchdog(unittest.TestCase):
    """A silent engine is ended only when it also used no CPU, disk or GPU in the window (from Strata #1317)."""

    def check(self, first, second, gpu=False):
        e = ManticEngine.__new__(ManticEngine)            # no process: its activity samples are given
        samples = iter([first, second])
        e._activity = lambda: next(samples)
        e.gpu_busy = lambda: gpu
        state = {}
        self.assertIsNone(e._stall_check(time.monotonic(), state))           # the baseline, soon after a line
        return e._stall_check(time.monotonic() - 1000.0, state), state       # long silent since then

    def test_stuck(self):
        why, _ = self.check((10.0, 1000), (10.2, 1000 + 4096))
        self.assertIn("stuck", why)

    def test_working(self):
        for second in ((30.0, 0), (10.0, 50 << 20)):                        # CPU time, disk bytes
            why, state = self.check((10.0, 0), second)
            self.assertIsNone(why, second)
            self.assertEqual(state["base"], second)                          # the next window starts here
        self.assertIsNone(self.check((10.0, 0), (10.0, 0), gpu=True)[0])

    def test_without_psutil_nothing_is_ended(self):
        self.assertIsNone(self.check(None, None)[0])

    def test_the_config_env_reaches_the_server(self):
        import serve.server as S
        saved = {k: os.environ.get(k) for k in S.SERVER_ENV}
        try:
            S.apply_server_env({"env": {"MANTIC_ENGINE_STALL_S": "0", "MANTIC_HTTP_BACKLOG": "64"}})
            self.assertEqual((S.ENGINE_STALL_S, S.Server.request_queue_size), (0.0, 64))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            S.apply_server_env({})


class RequestBodies(unittest.TestCase):
    """Bodies refused before they are read, a chunked body, a malformed one, several API keys and the listen backlog
    (from Strata 0.1.41)."""

    MSG = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(RecordingEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def raw(self, headers: str, body: bytes = b"") -> tuple[int, dict]:
        """One POST written by hand (headers urllib would not send) -> (status, JSON answer)."""
        import socket
        head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" + headers +
                "\r\n").encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
            s.sendall(head + body)
            data = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        status, _, rest = data.partition(b"\r\n\r\n")
        return int(status.split()[1]), json.loads(rest or b"{}")

    def test_a_body_over_the_limit_is_refused_unread(self):
        code, b = self.raw(f"Content-Length: {300 << 20}\r\n")
        self.assertEqual(code, 413)
        self.assertIn("MiB", b["error"]["message"])

    def test_a_bad_content_length(self):
        self.assertEqual(self.raw("Content-Length: abc\r\n")[0], 400)
        self.assertEqual(self.raw("Content-Length: -5\r\n")[0], 400)

    def test_a_chunked_body(self):
        body = b"%x\r\n%s\r\n0\r\n\r\n" % (len(self.MSG), self.MSG)
        code, b = self.raw("Transfer-Encoding: chunked\r\n", body)
        self.assertEqual(code, 200, b)
        self.assertIn("hello", json.dumps(b))
        self.assertEqual(self.raw("Transfer-Encoding: chunked\r\n", b"zz\r\nab\r\n0\r\n\r\n")[0], 400)

    def test_a_malformed_body_is_a_400(self):
        self.assertEqual(self.raw("Content-Length: 2\r\n", b"[]")[0], 400)
        bad = json.dumps({"model": "m", "messages": [{"role": "user", "content": {"no": "list"}}, 7]}).encode()
        code, b = self.raw(f"Content-Length: {len(bad)}\r\n", bad)
        self.assertEqual(code, 400, b)
        self.assertIn("each message must be an object", b["error"]["message"])

    def test_several_api_keys(self):
        self.svc.api_key = "k1, k2"
        try:
            for key, want in (("k1", 200), ("k2", 200), ("k3", 401), ("k1, k2", 401)):
                code, _ = self.raw(f"Authorization: Bearer {key}\r\nContent-Length: {len(self.MSG)}\r\n", self.MSG)
                self.assertEqual(code, want, key)
            self.svc.api_key = ["a,b"]                     # a list in the config: a key with a comma in it
            code, _ = self.raw(f"Authorization: Bearer a,b\r\nContent-Length: {len(self.MSG)}\r\n", self.MSG)
            self.assertEqual(code, 200)
        finally:
            self.svc.api_key = ""

    def test_the_listen_backlog(self):
        self.assertGreaterEqual(self.httpd.request_queue_size, 256)


class LoadingHealth(unittest.TestCase):
    """While the model is still loading the port already answers: GET /health is a 503 that says "loading" and names
    the model and the configuration the service was started with."""

    def test_health_names_the_service_while_loading(self):
        from serve.server import bind_early
        httpd = bind_early("127.0.0.1", 0, {"model": "ds41", "config": "mantic.yaml"})
        try:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/health", timeout=10) as r:
                    code, health = r.status, json.load(r)
            except urllib.error.HTTPError as e:
                with e:
                    code, health = e.code, json.load(e)
            self.assertEqual((code, health["status"], health["model"], health["config"], health["service"]),
                             (503, "loading", "ds41", "mantic.yaml", "mantic"))
        finally:
            httpd.shutdown()
            httpd.server_close()


class SegmentCache(unittest.TestCase):
    """A re-sent conversation's messages come from the tokenizer's segment cache with the ids a fresh encoding gives
    (tools/mantic_tokenizer.py _encode_segment): every message of 256 characters or more, not only the long ones."""

    def stub(self):
        from tools import mantic_tokenizer as MT

        class Counting(MT.Tokenizer):
            def __init__(self):                      # (no vocabulary: the cache's own behaviour)
                super().__init__([], [])
                self.calls = []

            def _encode_plain(self, text):
                self.calls.append(text)
                return [ord(c) for c in text]
        return Counting()

    def test_a_message_is_encoded_once_and_short_text_every_time(self):
        tok = self.stub()
        message, short = "m" * 256 + "tail", "s" * 255
        first = tok._encode_segment(message)
        again = tok._encode_segment(message)
        self.assertEqual(first, again)
        self.assertEqual(first, [ord(c) for c in message])
        self.assertEqual(tok.calls, [message])
        again.append(-1)                             # (the caller's list is its own)
        self.assertEqual(tok._encode_segment(message), first)
        tok._encode_segment(short)
        tok._encode_segment(short)
        self.assertEqual(tok.calls, [message, short, short])

    def test_the_cache_keeps_the_most_recently_used_segments_within_its_bound(self):
        tok = self.stub()
        tok.SEGMENT_CACHE_TOKENS = 1000
        texts = [chr(ord("a") + k) * 300 for k in range(5)]
        for text in texts[:3]:
            tok._encode_segment(text)                # 900 tokens kept
        tok._encode_segment(texts[0])                # (used again: the oldest is now the second)
        tok._encode_segment(texts[3])                # 1,200: the second goes
        self.assertEqual(list(tok._seg_cache), [texts[2], texts[0], texts[3]])
        self.assertEqual(tok._seg_tokens, 900)
        tok.calls.clear()
        tok._encode_segment(texts[1])
        self.assertEqual(tok.calls, [texts[1]])      # (it had to be encoded again)

    def test_cached_ids_equal_a_fresh_encoding_on_the_real_vocabulary(self):
        folder = pack_tokenizer()
        if folder is None:
            self.skipTest("no pack tokenizer (set MANTIC_TOKENIZER)")
        from tools import mantic_tokenizer as MT
        cached, plain = MT.Tokenizer.from_dir(folder), MT.Tokenizer.from_dir(folder)
        plain.SEGMENT_MIN_CHARS = 1 << 60            # (never kept: every segment encoded each time)
        marks = sorted(cached.special_tokens, key=len)[-4:]
        sources = [(ROOT / name).read_text(errors="replace") for name in ("README.md", "serve/frontend.py")]
        pieces, at = [], 0
        for k, size in enumerate((90, 255, 256, 300, 700, 1500, 2047, 2048, 6000, 40, 900, 12000)):
            text = sources[k % 2][at:at + size]
            for mark in cached.special_tokens:       # (the pieces are text between control tokens: none inside)
                text = text.replace(mark, "")
            pieces.append(text + marks[k % len(marks)])
            at += size
        conversation = "".join(pieces)
        want = plain.encode(conversation, parse_special=True)
        self.assertEqual(cached.encode(conversation, parse_special=True), want)
        self.assertGreater(len(cached._seg_cache), 6)
        self.assertEqual(cached.encode(conversation, parse_special=True), want)                     # from the cache
        self.assertEqual(cached.encode(conversation + "one more turn", parse_special=True),
                         plain.encode(conversation + "one more turn", parse_special=True))
        self.assertEqual(cached.encode_plain(pieces[5]), plain.encode_plain(pieces[5]))


class PromptPrefix(unittest.TestCase):
    """A long prompt that goes on from one encoded before takes the shared part's ids from that one and searches only
    what is new for control tokens (tools/mantic_tokenizer.py _encode_onward): the same ids as encoding it whole."""

    def test_the_common_prefix_is_found_at_any_length(self):
        from tools import mantic_tokenizer as MT
        common = MT.Tokenizer._common
        base = "".join(chr(33 + (k * 7) % 90) for k in range(200000))
        for cut in (0, 1, 2, 65535, 65536, 65537, 131072, 199999, 200000):
            other = base[:cut] + "\x00" + base[cut + 1:]
            self.assertEqual(common(base, other), cut if cut < len(base) else len(base))
            self.assertEqual(common(other, base), cut if cut < len(base) else len(base))
        self.assertEqual(common(base, base), len(base))
        self.assertEqual(common(base, base + "more"), len(base))
        self.assertEqual(common(base[:70000], base), 70000)
        self.assertEqual(common("", base), 0)

    def pair(self):
        folder = pack_tokenizer()
        if folder is None:
            self.skipTest("no pack tokenizer (set MANTIC_TOKENIZER)")
        from tools import mantic_tokenizer as MT
        cached, plain = MT.Tokenizer.from_dir(folder), MT.Tokenizer.from_dir(folder)
        plain.SEGMENT_MIN_CHARS = plain.PREFIX_MIN_CHARS = 1 << 60     # (every prompt searched and encoded whole)
        starts = []                                                   # where each of `cached`'s searches began
        scan = cached._scan

        def watched(text, pat, pos, out, marks):
            starts.append(pos)
            return scan(text, pat, pos, out, marks)
        cached._scan = watched
        return cached, plain, starts

    def text(self, cached):
        source = (ROOT / "README.md").read_text(errors="replace") + (ROOT / "serve/frontend.py").read_text(errors="replace")
        for mark in cached.special_tokens:
            source = source.replace(mark, "")
        # Keep every conversation slice populated even with the short release README.
        return source * (1 + 100000 // len(source))

    def test_a_conversation_that_goes_on_is_encoded_from_where_it_was(self):
        cached, plain, starts = self.pair()
        source = self.text(cached)
        marks = sorted(cached.special_tokens, key=len)
        user, assistant, think, end = marks[-1], marks[-2], marks[-3], marks[-4]
        prompt, at = "", 0
        for turn in range(16):
            size = (2000, 6000, 800, 12000)[turn % 4]
            prompt += user + source[at:at + size] + assistant + think
            at += size
            for parse in (True, False):
                self.assertEqual(cached.encode(prompt, parse_special=parse), plain.encode(prompt, parse_special=parse))
            prompt += source[at:at + 400] + end
            at += 400
        self.assertGreater(len(prompt), 4 * cached.PREFIX_MIN_CHARS)
        self.assertGreater(max(starts), len(prompt) // 2)             # (the last turns were searched from far in)
        # the turn before's last message replaced (the shared part ends inside it), then a branch from the middle
        changed = prompt[:-300] + "another ending" + user + "next" + assistant
        self.assertEqual(cached.encode(changed, parse_special=True), plain.encode(changed, parse_special=True))
        middle = prompt[:len(prompt) // 2] + assistant + source[:5000] + end + user + source[5000:6000]
        self.assertEqual(cached.encode(middle, parse_special=True), plain.encode(middle, parse_special=True))
        self.assertEqual(cached.encode(prompt, parse_special=True), plain.encode(prompt, parse_special=True))

    def test_control_tokens_at_the_end_of_the_shared_part_are_read_again(self):
        cached, plain, starts = self.pair()
        source = self.text(cached)
        literals = sorted(cached.special_tokens, key=len)
        body = "".join(source[k * 500:(k + 1) * 500] + literals[-1 - k % 5] for k in range(60))
        self.assertGreater(len(body), cached.PREFIX_MIN_CHARS)
        cached.encode(body, parse_special=True)
        # every literal that goes on from another one's spelling, and every spelling cut short: the prompt before
        # ended in the shorter text, this one has the longer (or another) literal at the same place
        longer = [(a, b) for a in literals for b in literals if a != b and b.startswith(a)][:40]
        cases = [body + b for a, b in longer] + [body + lit for lit in literals[-12:]]
        cases += [body + lit[:len(lit) // 2] for lit in literals[-12:]]
        for a, b in longer:
            cached.encode(body + a, parse_special=True)               # (kept: ends in the shorter literal)
            cases.append(body + b + "tail")
        for case in cases:
            self.assertEqual(cached.encode(case, parse_special=True), plain.encode(case, parse_special=True))
        for lit in literals[-12:]:                                    # the literal spelled across the shared part's end
            half = len(lit) // 2
            cached.encode(body + lit[:half], parse_special=True)
            whole = body + lit + " after"
            self.assertEqual(cached.encode(whole, parse_special=True), plain.encode(whole, parse_special=True))

    def test_several_conversations_keep_their_own_prefixes(self):
        cached, plain, starts = self.pair()
        source = self.text(cached)
        mark = sorted(cached.special_tokens, key=len)[-1]
        talks = ["", "", ""]
        for turn in range(5):
            for k in range(3):
                talks[k] += mark + source[(k * 37 + turn) * 900:(k * 37 + turn) * 900 + 6000]
                self.assertEqual(cached.encode(talks[k], parse_special=True), plain.encode(talks[k], parse_special=True))
        self.assertLessEqual(len(cached._onward["kept"][id(cached._special_re)]), cached.PREFIX_ENTRIES)
        self.assertGreaterEqual(sum(1 for at in starts if at > 0), 6)   # (each one's fourth and fifth turn)


if __name__ == "__main__":
    unittest.main()
