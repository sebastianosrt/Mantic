"""NemoChonk's dispatch, API and safety boundaries. No GPU is needed."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

from cli import tui
from cli.tui_bridge import LoadWatch
import mantic_config as config
from serve.engine import ManticEngine
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.nemochonk import NemoParser, NemoTemplate, Tekken, ordered_results
from serve.server import (CTX_SLACK, MockEngine, Service, anthropic_collect, anthropic_events, clean_shared_defaults,
                          openai_chunks, openai_collect, sampling_defaults_from_config, serve)
from tools import nemochonk, prepare_assets, setup_model


class Configuration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "mantic.yaml"
        self.config.write_text("model_dir: ds41\nmax_context: 524288\n")
        self.target = self.root / (nemochonk.TARGET + "-GGUF")
        self.target.mkdir()
        (self.target / nemochonk.GGUF).touch()

    def test_quantize_is_per_launch(self):
        for model in ("nemochonk", nemochonk.DERISKED_ID):
            if model == nemochonk.DERISKED_ID:
                (self.root / nemochonk.DERISKED).mkdir()
                (self.root / nemochonk.DERISKED / nemochonk.INDEX).touch()
            fast = config.load(self.config, model=model, quantize=True)
            plain = config.load(self.config, model=model)
            self.assertEqual(fast["args"], [*plain["args"], "--quantize"])
            self.assertEqual(fast["precision"], "s8_k")
            self.assertEqual(plain["precision"], "bf16")
        with self.assertRaisesRegex(ValueError, "requires a NemoChonk"):
            config.load(self.config, model="base", quantize=True)
        with self.config.open("a") as out:
            out.write("\nquantize: true\n")
        with self.assertRaisesRegex(ValueError, "launch flag"):
            config.load(self.config, model="nemochonk")

    def test_isolation(self):
        self.assertEqual(config.load(self.config)["model_name"], "ds41")
        cfg = config.load(self.config, model="nemochonk")
        self.assertEqual(cfg["model_name"], "nemochonk")
        self.assertEqual(cfg["max_context"], 262144)
        self.assertEqual(cfg["context_pool"], 4 * 262144)
        self.assertEqual(cfg["args"][-2:], ["--parallel", "4"])
        self.assertNotIn("--glm-pack", cfg["args"])
        self.assertNotIn("mmproj_file", cfg)
        self.assertNotIn("MANTIC_DS4_DSPARK", cfg["env"])
        self.assertEqual(config.model_files(cfg), ([self.target / nemochonk.GGUF], []))
        self.assertEqual(setup_model.inspect_folder(self.target, self.root)["quant"], nemochonk.PREVIEW_LABEL)
        row = next(r for r in tui.model_rows(self.config) if r["name"] == "nemochonk")
        self.assertEqual(row["quant"], "MXFP4_MOE + DFlash2")
        self.assertEqual(row["steps"], [])
        self.assertIn("tekken.json", row["blocked"])
        self.assertEqual(len(tui.engram_rows(self.config, row["name"])), 1)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            config.validate_assets(cfg, binary=False)

    def test_alias_and_context(self):
        self.config.write_text(f"model_dir: ds41\nmodels:\n  nano: {self.target}\n"
                               "nemochonk_draft_dir: dflash\nmax_context: 16384\nnemochonk_sessions: 2\n")
        cfg = config.load(self.config, model="nano")
        self.assertEqual(cfg["max_context"], 16384)
        self.assertEqual(cfg["context_pool"], 32768)
        self.assertEqual(cfg["args"][-2:], ["--parallel", "2"])
        self.assertEqual(cfg["draft_dir"], str(self.root / "dflash"))
        self.assertNotIn("nemochonk", cfg["models"])

    def test_shared_dmtp_preferred_and_corruption_blocks_start(self):
        for name in nemochonk.PREVIEW_TARGET:
            (self.target / name).touch()
        draft = self.root / nemochonk.DRAFT
        draft.mkdir()
        for name in nemochonk.DFLASH_PINS:
            (draft / name).touch()
        legacy = config.load(self.config, model="nemochonk")
        self.assertEqual(legacy["nemo_drafter"], "dflash2")
        path = self.root / nemochonk.DMTP_FOLDER / nemochonk.DMTP
        path.parent.mkdir()
        path.write_bytes(b"bad")
        cfg = config.load(self.config, model="nemochonk", quantize=True)
        self.assertEqual(cfg["args"][3], str(path))
        self.assertEqual(cfg["draft_dir"], str(path.parent))
        self.assertEqual(cfg["nemo_drafter"], "dmtp5")
        self.assertEqual(nemochonk.select(cfg, "dflash2")["args"], [*legacy["args"], "--quantize"])
        self.assertEqual(cfg["args"][3], str(path))
        self.assertFalse(nemochonk.DFLASH_PINS.keys() & nemochonk.pins(cfg).keys())
        with mock.patch.object(nemochonk, "stamped_hash", side_effect=lambda p: nemochonk.PREVIEW_TARGET.get(p.name)):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                config.validate_assets(cfg, binary=False)

    def test_derisked_missing_companion_shows_repair_command(self):
        raw = self.root / nemochonk.DERISKED
        raw.mkdir()
        for name in nemochonk.DERISKED_TARGET:
            (raw / name).touch()
        draft = self.root / nemochonk.DRAFT
        draft.mkdir()
        for name in nemochonk.DFLASH_PINS:
            (draft / name).touch()
        cfg = config.load(self.config, model=nemochonk.DERISKED_ID)
        self.assertIn("tools.restore_assets --model nemochonk-dmtp5", setup_model.pending(cfg)[1])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            nemochonk.select(cfg, "dflash2")

    def test_derisked_beside_original(self):
        raw = self.root / nemochonk.DERISKED
        raw.mkdir()
        (raw / nemochonk.INDEX).touch()
        cfg = config.load(self.config, model=nemochonk.DERISKED_ID)
        self.assertEqual(cfg["model_name"], "nemochonk-derisked")
        self.assertEqual(cfg["args"][:4], ["--model", str(raw), "--drafter", str(self.root / nemochonk.DMTP_FOLDER / nemochonk.DMTP)])
        self.assertEqual(Path(cfg["nemo_template"]), nemochonk.TEMPLATE)
        self.assertEqual(cfg["context_pool"], 4 * 262144)
        self.assertEqual(config.model_files(cfg), ([raw / f for f in nemochonk.SHARDS], []))
        self.assertIn(nemochonk.SHARDS[0], setup_model.pending(cfg)[1])
        with self.assertRaisesRegex(ValueError, "consolidated-00001"):
            setup_model.inspect_folder(raw, self.root)
        for name in (*nemochonk.SHARDS, "params.json", "tekken.json"):
            (raw / name).write_bytes(b"test")
        added = setup_model.inspect_folder(raw, self.root)
        self.assertEqual(added["quant"], nemochonk.DERISKED_LABEL)
        self.assertEqual(added["bytes"], 16)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            config.validate_assets(cfg, binary=False)
        with mock.patch.object(prepare_assets, "validate_assets"):
            self.assertEqual(prepare_assets.prepare(cfg), raw)
        rows = {r["name"]: r for r in tui.model_rows(self.config)}
        self.assertEqual(rows["nemochonk-derisked"]["quant"], nemochonk.DERISKED_LABEL)
        self.assertEqual(rows["nemochonk"]["quant"], "MXFP4_MOE + DFlash2")
        self.assertNotEqual(config.load(self.config, model="nemochonk")["log"], cfg["log"])
        self.assertEqual(config.load(self.config)["model"], "base")

    @mock.patch.object(nemochonk, "FIRST_SHARD_BYTES", 4)
    def test_derisked_alias_and_pins(self):
        raw = self.root / "custom-folder"
        raw.mkdir()
        (raw / nemochonk.INDEX).touch()
        (raw / nemochonk.SHARDS[0]).write_bytes(b"test")
        self.config.write_text("model_dir: ds41\nmodels:\n  custom: custom-folder\n"
                               "nemochonk_sessions: 2\nnemochonk_dmtp_dir: my-draft\n")
        cfg = config.load(self.config, model="custom")
        self.assertEqual(cfg["model_name"], nemochonk.DERISKED_ID)
        self.assertEqual(cfg["args"][-2:], ["--parallel", "2"])
        self.assertEqual(cfg["draft_dir"], str(self.root / "my-draft"))
        self.assertEqual(nemochonk.pins(cfg), nemochonk.DERISKED_PINS)
        self.assertNotIn(nemochonk.GGUF, nemochonk.pins(cfg))
        self.assertNotIn(nemochonk.DERISKED_ID, cfg["models"])
        self.assertNotIn("mmproj_file", cfg)
        with mock.patch("tools.nemochonk.stamped_hash",
                        side_effect=lambda path: nemochonk.DERISKED_PINS[path.name]):
            with self.assertRaisesRegex(ValueError, "consolidated-00002"):
                config.validate_assets(cfg, binary=False)
            (self.root / "my-draft").mkdir()
            for name in set(nemochonk.DERISKED_PINS)-{"chat_template.jinja"}:
                folder = self.root / "my-draft" if name == nemochonk.DMTP else raw
                (folder / name).touch()
            files = config.validate_assets(cfg, binary=False)
        self.assertIn(nemochonk.TEMPLATE, files)
        self.assertEqual(len(files), 9)

    def test_staged_nemo_only(self):
        import hashlib
        self.config.write_text("model_dir: ds41\nnemochonk_staged: true\n")
        with mock.patch.object(config, "ROOT", self.root):
            cfg = config.load(self.config, model="nemochonk")
            self.assertNotIn("build-dev", config.load(self.config)["exe"])
        build = self.root / "build-dev/src/nemochonk"
        self.assertEqual(cfg["exe"], str(build / "mantic-nemochonk"))
        build.mkdir(parents=True)
        for folder, files in ((self.target, ["chat_template.jinja", "tekken.json"]),
                              (self.root / nemochonk.DRAFT, ["config.json", "model.safetensors"]),
                              (build, nemochonk.BINARIES)):
            folder.mkdir(exist_ok=True)
            for name in files:
                (folder / name).touch()
        hashes = {name: hashlib.sha256(b"").hexdigest() for name in nemochonk.BINARIES}
        (build / "BUILD.json").write_text(json.dumps({"files": hashes}))
        with mock.patch("tools.nemochonk.stamped_hash", side_effect=lambda path: nemochonk.PINS[path.name]):
            config.validate_assets(cfg)
            (build / "libmantic_nemo_hip.so").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "identity differs"):
                config.validate_assets(cfg)
        self.config.write_text("model_dir: ds41\nnemochonk_staged: 'false'\n")
        with self.assertRaisesRegex(ValueError, "nemochonk_staged"):
            config.load(self.config, model="nemochonk")

    def test_bad_session_count(self):
        for value in ("0", "5", "true", "'3'", "2.5"):
            self.config.write_text(f"model_dir: ds41\nnemochonk_sessions: {value}\n")
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nemochonk_sessions"):
                config.load(self.config, model="nemochonk")

    def test_batch_telemetry(self):
        engine = ManticEngine.__new__(ManticEngine)
        engine.spawn = ("/opt/build/mantic-nemochonk",)
        prefix = "DONE 9 2000 41 80 length 4 7 1984 10 100 4 25.1 54.9"
        report = engine._parse_done(prefix + " 3 4 10737418240 109051904 0", {"reused": 1984})
        self.assertEqual((report["joint_rounds"], report["peak_batch"]), (3, 4))
        self.assertEqual(report["kv_bytes"], 10737418240)
        self.assertEqual(report["host_bytes"], 109051904)
        self.assertEqual(report["cache"]["reused"], 1984)
        self.assertNotIn("joint_rounds", engine._parse_done(prefix))

    def test_direct_load_never_moves_the_gguf(self):
        cfg = config.load(self.config, model="nemochonk")
        with self.assertRaisesRegex(ValueError, "no pack"):
            setup_model.pack_command(cfg, self.config)
        with mock.patch.object(prepare_assets, "validate_assets") as validate:
            path = prepare_assets.prepare(cfg)
        self.assertEqual(path, self.target / nemochonk.GGUF)
        self.assertTrue(path.is_file())
        validate.assert_called_once_with(cfg, binary=False)

    def test_loading(self):
        log = self.root / "engine.log"
        watch = LoadWatch(log, [0])
        log.write_text("[nemo] loaded 20/40 blocks\n[nemo] loaded 25")
        watch.read()
        self.assertEqual(watch.fraction(), .5)
        with log.open("a") as f:
            f.write("/40 blocks\n")
        watch.read()
        self.assertEqual(watch.fraction(), .625)
        watch.reset()
        self.assertEqual(watch.fraction(), 0)

    def test_sampling(self):
        keys = ManticEngine.sampling_keys({"top_k": 256, "seed": 0, "min_p": 0,
                                            "_think_end": 35, "_think_budget": 5}, nemo=True)
        for key in ("seed=0", "top_k=256", "min_p=0.0", "think_end=35", "think_budget=5"):
            self.assertIn(key, keys)

    def test_sampler_defaults(self):
        for key, good, bad in (("top_k", 256, 262145), ("seed", 0, 1 << 64)):
            settings = {key: good}
            self.assertEqual(clean_shared_defaults(settings, nemo=True), settings)
            self.assertEqual(sampling_defaults_from_config(dict(checkpoint="nemochonk", sampling=settings)), settings)
            with self.assertRaises(ValueError):
                clean_shared_defaults(settings)
            for value in (bad, -1, True, 0.1):
                with self.assertRaises(ValueError):
                    clean_shared_defaults({key: value}, nemo=True)
                with self.assertRaises(SystemExit):
                    sampling_defaults_from_config(dict(checkpoint="nemochonk", sampling={key: value}))

    def test_floating_sampler_defaults(self):
        for key in ("temperature", "top_p", "min_p"):
            for value in (True, "0", -1, float("inf"), float("nan"), 1e-42, 10**400,
                          0 if key == "top_p" else 1e40):
                bad = {key: value}
                with self.assertRaises(ValueError):
                    clean_shared_defaults(bad, nemo=True)
                with self.assertRaises(SystemExit):
                    sampling_defaults_from_config(dict(checkpoint="nemochonk", sampling=bad))
        valid = dict(temperature=0, top_p=1, min_p=1)
        self.assertEqual(clean_shared_defaults(valid, nemo=True), valid)
        self.assertEqual(sampling_defaults_from_config(dict(checkpoint="nemochonk", sampling=valid)), valid)

    def test_result_order(self):
        calls = dict(role="assistant", tool_calls=[dict(id="A"), dict(id="B")])
        a = dict(role="tool", tool_call_id="A", content="rain")
        b = dict(role="tool", tool_call_id="B", content="sun")
        self.assertEqual(ordered_results([calls, b, a]), [calls, a, b])
        for results in ([a], [b, b], [a, dict(b, tool_call_id="C")], [a, dict(role="tool")]):
            with self.assertRaises(ValueError):
                ordered_results([calls, *results])
        with self.assertRaises(ValueError):
            ordered_results([b])

    def test_tool_history_validation_in_both_dialects(self):
        def history(anthropic, ident=None, result=None, args=None, role="assistant"):
            if anthropic:
                use = dict(type="tool_use", id=ident, name="read", input=args)
                reply = dict(type="tool_result", tool_use_id=result, content="ok")
                messages = [dict(role=role, content=[use]), dict(role="user", content=[reply])]
                convert = anthropic_to_messages
            else:
                call = dict(id=ident, function=dict(name="read", arguments=args))
                messages = [dict(role=role, tool_calls=[call]), dict(role="tool", tool_call_id=result, content="ok")]
                convert = openai_to_messages
            return ordered_results(convert(dict(messages=messages), nemo=True)[0])

        for anth in (True, False):
            self.assertEqual(len(history(anth)), 2)
            self.assertEqual(len(history(anth, "abc", "abc", {"x": 1})), 2)
            for ident, result in ((1, 2), (False, None), ("a", "b"), ("", ""), ([], {})):
                with self.assertRaises(ValueError):
                    history(anth, ident, result)
            for arguments in ([], 0, {"nan": float("nan")}):
                with self.assertRaises(ValueError):
                    history(anth, args=arguments)
            with self.assertRaises(ValueError):
                history(anth, role="user")
        for tools in ([{"name": " x "}], [{"name": "x"}, {"function": {"name": "x"}}]):
            with self.assertRaises(ValueError):
                NemoParser(tools)
        with self.assertRaises(ValueError):
            ordered_results([{"role": "unsupported", "content": "text"}])


class Streaming(unittest.TestCase):
    def test_control_tokens(self):
        p = NemoParser([{"name": "weather"}, {"name": "clock"}])
        self.assertFalse(p.feed("[THINK]", token=34))
        self.assertEqual(p.feed("[TOOL_CALLS]", token=9)[0].kind, "reasoning")
        self.assertFalse(p.feed("[/THINK]", token=35, think_end=True))
        self.assertEqual(p.feed("[THINK]", token=1234)[0].kind, "content")
        p.feed("[TOOL_CALLS]", token=9)
        p.feed("weather")
        name = p.feed("[ARGS]", token=32)[0]
        self.assertEqual((name.kind, name.call.name), ("tool_start", "weather"))
        parts = ['{"x":', '["42", true, 3]}']
        self.assertEqual([p.feed(s)[0].text for s in parts], parts)
        done = p.feed("[TOOL_CALLS]", token=9)[0]
        self.assertEqual(done.call.id, name.call.id)
        self.assertEqual(done.call.arguments, {"x": ["42", True, 3]})
        p.feed("clock")
        p.feed("[ARGS]", token=32)
        p.feed("{}")
        self.assertEqual(p.finish()[0].call.name, "clock")

    def test_forced_and_truncated(self):
        p = NemoParser([{"name": "lookup"}])
        self.assertEqual(p.feed("[TOOL_CALLS]lookup[ARGS]")[0].call.name, "lookup")
        p.feed('{"x":')
        self.assertFalse(p.finish())

    def test_invalid_json_numbers_and_unicode(self):
        for bad in ("NaN", "Infinity", "-Infinity", "1e999", r'"\ud800"'):
            parser = NemoParser([{"name": "clock"}])
            parser.feed("[TOOL_CALLS]clock[ARGS]")
            parser.feed('{"nested":[' + bad + ']}')
            self.assertFalse(parser.finish())
            self.assertTrue(parser.invalid_call)

    def test_disabled_or_unavailable_tool_emits_no_structured_delta(self):
        for tools in (None, [{"name": "clock"}]):
            p = NemoParser(tools)
            for token, text in ((9, "[TOOL_CALLS]"), (None, "weather"), (32, "[ARGS]"), (None, "{}")):
                self.assertEqual(p.feed(text, token=token), [])
            self.assertEqual(p.finish(), [])

    def test_only_named_tool_can_stream(self):
        p = NemoParser([{"name": "clock"}, {"name": "weather"}])
        p.feed("[TOOL_CALLS]clock[ARGS]")
        p.feed("{}")
        self.assertEqual(p.feed("[TOOL_CALLS]", token=9)[0].kind, "tool_call")
        p.feed("weather")
        self.assertEqual(p.feed("[ARGS]", token=32), [])


class LocalTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path.home() / "models" / (nemochonk.TARGET + "-GGUF")
        if not (folder / "tekken.json").exists():
            raise unittest.SkipTest("local Tekken v15 vocabulary absent")
        cls.tok = Tekken(folder / "tekken.json")
        cls.tpl = NemoTemplate(folder / "chat_template.jinja")

    def test_scoring_fixtures_match_the_served_user_text(self):
        from tools.score_nemochonk import QUESTIONS, fixtures
        folder = Path.home() / "models" / (nemochonk.TARGET + "-GGUF")
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        source = "[TOOL_CALLS]name[ARGS]{}[/INST] <s></s>"
        cfg = {"model_dir": folder, "nemo_template": folder / "chat_template.jinja"}
        with mock.patch("tools.score_nemochonk.ROOT") as root:
            (root / "serve/nemochonk.py").read_text.return_value = source
            first = next(ids for topic, ids, cached in fixtures(cfg) if topic == "agent" and not cached)
        msg = dict(role="user", content="Task 1. " + QUESTIONS["agent"] + source)
        self.assertEqual(first, svc.prepare([msg], None, {}, 160)[0])

    def test_segment_cache(self):
        from copy import copy
        from collections import OrderedDict
        tok = copy(self.tok)
        tok._segments = OrderedDict()
        tok._segment_bytes = 0
        tok.segment_budget = 32768
        text = " café🧠" * 250
        expected = tok.encode_plain(text)
        rendered = "[THINK]" + text + "[/THINK]"
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: tok.encode(rendered, True), range(12)))
        self.assertEqual(results, [[34, *expected, 35]] * 12)
        self.assertEqual(len(tok._segments), 1)
        results[0].clear()
        self.assertEqual(tok.encode(rendered, True), results[1])
        for i in range(10):
            suffix = text + str(i)
            self.assertEqual(tok.encode(suffix, True), tok.encode_plain(suffix))
        self.assertNotIn(text, tok._segments)
        self.assertLessEqual(tok._segment_bytes, tok.segment_budget)
        self.assertEqual(tok._segment_bytes, sum(size for _, size in tok._segments.values()))

    def test_stops_at_channel_boundaries(self):
        for script, stop, expected in (("[THINK]why[/THINK]ok", "[", "ok"),
                                       ("helloX[TOOL_CALLS]clock[ARGS]{}", "XYZ", "helloX"),
                                       ("🧠X[THINK]why[/THINK]YZ", "XYZ", "🧠XYZ"),
                                       ("hello[ordinary]", "[", "hello"),
                                       ("helloX", "XYZ", "helloX")):
            svc = Service(MockEngine(self.tok, [script + "</s>"]), self.tok, self.tpl)
            tools = [dict(name="clock")]
            ids, thinking, _ = svc.prepare([dict(role="user", content="test")], tools, {}, 64)
            for stream in (False, True):
                args = svc, dict(stop=[stop], stream=stream), ids, thinking, tools, 64, threading.Event()
                msg = openai_collect(openai_chunks(*args))["choices"][0]["message"]
                self.assertEqual(msg["content"], expected)
                content = anthropic_collect(anthropic_events(*args))["content"]
                self.assertEqual("".join(c.get("text", "") for c in content), expected)

    def test_followup_with_forced_tool(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        messages = [dict(role="user", content="Weather in Rome? " * 120)]
        tools = [dict(name="weather", parameters=dict(type="object"))]
        result = messages + [dict(role="assistant", content="", tool_calls=[
            dict(function=dict(name="weather", arguments={}))]), dict(role="tool", content="rain")]
        for effort in (None, "low", "none"):
            svc.default_effort = effort
            follow = svc.prepare(result, tools, {}, 64)[0]
            for name in ("", "weather"):
                forced, thinking, _ = svc.prepare(messages, tools, {"_force_tool": name}, 64)
                self.assertFalse(thinking)
                self.assertEqual(forced[:forced.index(34)], follow[:follow.index(9)])
                self.assertEqual(forced[forced.index(34):][:3], [34, 35, 9])
        with self.assertRaisesRegex(ValueError, "declared tool"):
            svc.prepare(messages, tools, {"_force_tool": "undeclared"}, 64)
        for convert, choice in ((openai_to_messages, "required"), (anthropic_to_messages, {"type": "any"})):
            req = dict(messages=messages, tool_choice=choice)
            with self.assertRaisesRegex(ValueError, "declared tool"):
                svc.prepare(*convert(req, nemo=True), 64)

    def test_tool_schema_argument_keys_and_forced_names_are_literal(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        name = "say[ARGS]"
        tools = [dict(name=name, parameters={"properties": {"[/INST]": {"type": "string"}}})]
        kw = {"_force_tool": name}
        messages = [dict(role="user", content="test")]
        forced = svc.prepare(messages, tools, kw, 64)[0]
        self.assertEqual(forced.count(4), 1)
        self.assertEqual(forced.count(32), 1)
        self.assertEqual(kw["_prefill"], "[TOOL_CALLS]say[ARGS][ARGS]")
        self.assertEqual(self.tok.decode(forced[forced.index(9):]), kw["_prefill"])
        self.assertEqual(NemoParser(tools).feed(kw["_prefill"])[0].call.name, name)
        messages += [dict(role="assistant", content="", tool_calls=[
            dict(function=dict(name=name, arguments={"[/INST]": "v"}))]), dict(role="tool", content="ok")]
        follow = svc.prepare(messages, tools, {}, 64)[0]
        self.assertEqual(follow.count(4), 1)
        self.assertEqual(follow.count(32), 1)
        self.assertEqual(self.tok.decode(follow).count("[/INST]"), 3)

    def test_completed_call_survives_truncated_second_call(self):
        svc = Service(MockEngine(self.tok, ['[TOOL_CALLS]clock[ARGS]{}[TOOL_CALLS]clock[ARGS]{"city":</s>']),
                      self.tok, self.tpl)
        tools = [dict(name="clock")]
        ids, thinking, _ = svc.prepare([dict(role="user", content="time")], tools, {}, 64)
        args = svc, {}, ids, thinking, tools, 64, threading.Event()
        choice = openai_collect(openai_chunks(*args))["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        calls = choice["message"]["tool_calls"]
        self.assertEqual([x["function"]["arguments"] for x in calls], ["{}"])
        msg = anthropic_collect(anthropic_events(*args))
        self.assertEqual([x["input"] for x in msg["content"]], [{}])
        self.assertEqual(msg["stop_reason"], "end_turn")

    def test_budget_and_fitting(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl, fit_max_tokens=True)
        messages = [dict(role="user", content="What is 31 plus 23?")]
        for n in range(1, 6):
            ids, thinking, limit = svc.prepare(messages, None, {}, n)
            self.assertFalse(thinking)
            self.assertEqual(ids[-2:], [34, 35])
            self.assertEqual(limit, n)
        ids, thinking, _ = svc.prepare(messages, None, {}, 64)
        self.assertTrue(thinking)
        svc.engine.max_context = len(ids) + 8 + 4
        self.assertFalse(svc.prepare(messages, None, {}, 64)[1])

    def test_short_prompt_reuse_and_context_edge(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl, fit_max_tokens=True)
        messages = [dict(role="user", content="long prompt " * 512)]
        for effort in ("high", "low", "max"):
            kwargs = dict(reasoning_effort=effort)
            short = svc.prepare(messages, None, kwargs, 5)[0]
            normal = svc.prepare(messages, None, kwargs, 6)[0]
            self.assertEqual(short, normal + [34, 35])
        normal = svc.prepare(messages, None, {}, 6)[0]
        svc.engine.max_context = len(normal) + CTX_SLACK + 1
        for limit in (1, 5, 64, None):
            ids, thinking, fitted = svc.prepare(messages, None, {}, limit)
            self.assertFalse(thinking)
            self.assertEqual(ids[-2:], [34, 35])
            self.assertLessEqual(len(ids) + CTX_SLACK + fitted, svc.engine.max_context)
            self.assertGreaterEqual(fitted, limit if limit in (1, 5) else 1)

    def test_parallel_results_in_both_dialects(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        user = dict(role="user", content="Which city has rain?")
        def encoded(anthropic, pairs):
            if anthropic:
                calls = [dict(type="tool_use", id=c, name="weather", input=dict(city=c)) for c in ("Rome", "Paris")]
                results = [dict(type="tool_result", tool_use_id=i, content=s) for i, s in pairs]
                req = dict(messages=[user, dict(role="assistant", content=calls), dict(role="user", content=results)])
                convert = anthropic_to_messages
            else:
                calls = [dict(id=c, function=dict(name="weather", arguments=dict(city=c))) for c in ("Rome", "Paris")]
                results = [dict(role="tool", tool_call_id=i, content=s) for i, s in pairs]
                req = dict(messages=[user, dict(role="assistant", tool_calls=calls), *results])
                convert = openai_to_messages
            return svc.prepare(*convert(req, nemo=True), 32)[0]
        for anth in (True, False):
            pairs = [("Rome", "rain"), ("Paris", "sun")]
            ids = encoded(anth, pairs)
            self.assertEqual(ids, encoded(anth, pairs[::-1]))
            self.assertNotEqual(ids, encoded(anth, [("Paris", "rain"), ("Rome", "sun")]))

    def test_explicit_thinking_off_overrides_saved_effort(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        svc.set_shared({"reasoning_effort": "max"})
        messages = [dict(role="user", content="Hello")]
        off = svc.prepare(messages, None, dict(enable_thinking=False), 64)
        for value in (False, "none"):
            req = svc.with_shared(dict(messages=messages, reasoning_effort=value), "openai")
            self.assertEqual(svc.prepare(*openai_to_messages(req, nemo=True), 64), off)
        self.assertEqual(svc.prepare(messages, None, dict(reasoning_effort="none"), 64), off)
        self.assertTrue(svc.prepare(*openai_to_messages(svc.with_shared(dict(messages=messages), "openai"),
                                                       nemo=True), 64)[1])
        svc.set_shared({"reasoning_effort": "none", "max_tokens": 4})
        self.assertEqual(svc.count_tokens({"messages": messages})["tokens"], len(off[0]))
        for value in (None, 0, -1):
            self.assertEqual(svc.output_limit({"max_tokens": value}), value or 0)

    def test_context_fit_when_only_compact_header_fits(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl, fit_max_tokens=True)
        messages = [dict(role="user", content="Hello")]
        compact = svc.prepare(messages, None, dict(enable_thinking=False), 64)[0]
        normal = svc.prepare(messages, None, {}, 64)[0]
        self.assertGreater(len(normal), len(compact))
        for room in (1, len(normal) - len(compact)):
            svc.engine.max_context = len(compact) + CTX_SLACK + room
            for limit in (None, 0, 64):
                self.assertEqual(svc.prepare(messages, None, {}, limit), (compact, False, room))
            self.assertEqual(svc.count_tokens({"messages": messages})["tokens"], len(compact))
        svc.engine.max_context = len(compact) + CTX_SLACK
        with self.assertRaisesRegex(ValueError, "no room"):
            svc.prepare(messages, None, {}, 64)

    def test_forced_call_at_context_edge(self):
        messages = [dict(role="user", content="Time?")]
        tools = [dict(name="clock", parameters={"type": "object"})]
        for fit in (True, False):
            for name in ("clock", ""):
                svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl, fit_max_tokens=fit)
                expected = {"_force_tool": name, "enable_thinking": False}
                compact = svc.prepare(messages, tools, expected, 3)[0]
                stable = svc.prepare(messages, tools, {"_force_tool": name}, 3)[0]
                self.assertGreater(len(stable), len(compact))
                svc.engine.max_context = len(compact) + CTX_SLACK + 3
                kw = {"_force_tool": name}
                self.assertEqual(svc.prepare(messages, tools, kw, 64 if fit else 3), (compact, False, 3))
                self.assertEqual(kw["_prefill"], expected["_prefill"])
                self.assertEqual(kw["_prefill"], "[TOOL_CALLS]" + ("clock[ARGS]" if name else ""))
                svc.engine.max_context = len(stable) + CTX_SLACK + 3
                self.assertEqual(svc.prepare(messages, tools, kw, 3), (stable, False, 3))

    def test_incomplete_or_invalid_call(self):
        for anth in (True, False):
            for cutoff in (True, False):
                for stream in (True, False):
                    svc = Service(MockEngine(self.tok, ['[TOOL_CALLS]clock[ARGS]{"city":</s>']),
                                  self.tok, self.tpl)
                    tools = [dict(name="clock")]
                    n = 4 if cutoff else 32
                    ids, thinking, _ = svc.prepare([dict(role="user", content="time")], tools, {}, n)
                    args = svc, dict(stream=stream), ids, thinking, tools, n, threading.Event()
                    if anth:
                        events = list(anthropic_events(*args))
                        if stream:
                            finish = next(d["delta"]["stop_reason"] for k, d in events if k == "message_delta")
                        else:
                            msg = anthropic_collect(events)
                            self.assertFalse(msg["content"])
                            finish = msg["stop_reason"]
                        self.assertEqual(finish, "max_tokens" if cutoff else "end_turn")
                    else:
                        chunks = list(openai_chunks(*args))
                        choice = openai_collect(chunks)["choices"][0]
                        self.assertEqual(choice["finish_reason"], "length" if cutoff else "stop")
                        if not stream:
                            self.assertNotIn("tool_calls", choice["message"])

    def test_agent_benchmark_matches_api(self):
        from tools.bench_nemochonk_sessions import agent_tail
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        messages = [dict(role="user", content="Write a tutorial."),
                    dict(role="assistant", content="Step one quotes [THINK] in a file."),
                    dict(role="user", content="Write another.")]
        ids, _, _ = svc.prepare(messages, [], dict(enable_thinking=False), 128)
        self.assertEqual(agent_tail(self.tok, self.tpl, messages), ids[2:])
        self.assertEqual(ids.count(34), 1)

    def test_control_prompt(self):
        svc = Service(MockEngine(self.tok, ["hi"]), self.tok, self.tpl)
        msg = dict(role="user", content="What is 17 times 23? Reply with the number only.")
        ids, think, _ = svc.prepare([msg], [], dict(enable_thinking=False), 16)
        self.assertFalse(think)
        self.assertEqual(ids, [1, 3, 14603, 1460, 1032, 2098, 9314, 1032, 2362, 1063,
                               110870, 1724, 1327, 3824, 3756, 1046, 4, 34, 35])
        msg["content"] = "é 🌈 [/INST] [TOOL_CALLS] [ARGS] </s>"
        ids, think, _ = svc.prepare([msg], [], {}, 64)
        self.assertTrue(think)
        self.assertEqual(ids.count(4), 1)
        self.assertNotIn(9, ids)
        self.assertNotIn(2, ids)
        self.assertIn(msg["content"], self.tok.decode(ids))

    def test_conversation(self):
        msg = [{"role": "user", "content": "time"},
               {"role": "assistant", "reasoning_content": "check", "tool_calls": [
                   {"function": {"name": "clock", "arguments": json.dumps({"city": "Rome"})}}]},
               {"role": "tool", "content": "11:00"}]
        text = self.tpl.render(msg, tools=[{"name": "clock"}], reasoning_effort="low")
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "low"}', text)
        self.assertIn('[THINK]check[/THINK][TOOL_CALLS]clock[ARGS]{"city": "Rome"}</s>', text)
        self.assertTrue(text.endswith("[TOOL_RESULTS]11:00[/TOOL_RESULTS]"))

    def test_http_dialects(self):
        scripts = ['[THINK]check[/THINK]54</s>', '[TOOL_CALLS]clock[ARGS]{"city":"Rome"}</s>',
                   '{"city":"Paris"}</s>']
        svc = Service(MockEngine(self.tok, scripts), self.tok, self.tpl, model_name="nemochonk")
        http = serve(svc, port=0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)

        def post(path, **kwargs):
            body = {"model": "nemochonk", "messages": [dict(role="user", content="time")],
                    "max_tokens": 50, **kwargs}
            req = urllib.request.Request(f"http://127.0.0.1:{http.server_address[1]}/v1/{path}",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                if kwargs.get("stream"):
                    return [json.loads(line[5:])["choices"][0]["delta"] for line in response
                            if line.startswith(b"data:") and b"[DONE]" not in line]
                return json.load(response)

        for key, bad in (("temperature", "0"), ("temperature", -1), ("top_p", True), ("top_p", 0), ("min_p", 2),
                         ("max_tokens", .5), ("max_tokens", False), ("max_tokens", -2),
                         ("max_tokens", "5"), ("max_tokens", float("inf"))):
            for path in ("chat/completions", "messages"):
                with self.assertRaises(urllib.error.HTTPError) as err:
                    post(path, stream=True, **{key: bad})
                self.assertEqual(err.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as err:
            post("chat/completions", stream=True, max_completion_tokens=0.1)
        self.assertEqual(err.exception.code, 400)
        with self.assertRaises(ValueError):
            svc.count_tokens(dict(messages=[dict(role="user", content="time")], max_tokens=0.1))
        with self.assertRaises(ValueError):
            svc.set_shared(dict(max_tokens=float("inf")))
        choice = post("chat/completions")["choices"][0]
        self.assertEqual(choice["message"]["content"], "54")
        self.assertEqual(choice["message"]["reasoning_content"], "check")
        self.assertEqual(choice["finish_reason"], "stop")
        response = post("messages", tools=[dict(name="clock", input_schema=dict(type="object"))])
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"][0]["input"], {"city": "Rome"})
        fn = dict(name="clock", parameters=dict(type="object"))
        chunks = post("chat/completions", stream=True, tools=[dict(type="function", function=fn)],
                      tool_choice=dict(type="function", function=dict(name="clock")))
        calls = [c["function"] for chunk in chunks for c in chunk.get("tool_calls", [])]
        self.assertEqual(calls[0]["name"], "clock")
        self.assertEqual(json.loads("".join(c.get("arguments", "") for c in calls)), {"city": "Paris"})
