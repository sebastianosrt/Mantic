import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

try:
    from . import run_ale as ale
    from .ale_adapter import validate_problem
except ImportError:
    import run_ale as ale
    from ale_adapter import validate_problem


class AleTest(unittest.TestCase):
    def test_offline_default_and_smoke(self):
        with patch.object(ale, 'preflight') as preflight, patch.object(ale, 'prepare_source') as prepare:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(ale.main(['--dry-run']), 0)
        data = json.loads(out.getvalue())
        self.assertEqual((data['samples'], data['self_refine'], data['public_cases']), (15, 1, 50))
        preflight.assert_not_called()
        prepare.assert_not_called()
        smoke = ale.arguments(['--smoke', '--samples', '99', '--self-refine', '16'])
        self.assertEqual((smoke.samples, smoke.self_refine, smoke.problem_set, smoke.limit), (1, 1, 'lite', 1))

    def test_arguments_reject_bad_values(self):
        for args in (['--samples', '0'], ['--timeout', '-1'], ['--base-url', 'http://key@host/v1'],
                     ['--base-url', 'https://host/v1?x=y'], ['--out', 'a', '--resume', 'b']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    ale.arguments(args)

    def test_selection_and_corrupt_cache(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            raw = b'ahc001\nahc002\n'
            (data / 'problem_ids.txt').write_bytes(raw)
            with patch.object(ale, 'DATA', data), patch.object(ale, 'download'), patch.dict(
                    ale.MANIFESTS, {'all': ('problem_ids.txt', hashlib.sha256(raw).hexdigest())}):
                ids, subset = ale.prepare_data(ale.arguments(['--task', 'ahc002', '--task', 'ahc001', '--limit', '1']))
                self.assertEqual(ids, ['ahc001'])
                self.assertTrue(subset)
                with self.assertRaisesRegex(ValueError, 'Unknown'):
                    ale.prepare_data(ale.arguments(['--task', '../escape']))
                (data / 'problem_ids.txt').write_text('corrupted')
                with self.assertRaisesRegex(RuntimeError, 'checksum'):
                    ale.prepare_data(ale.arguments([]))

    def test_resume_identity(self):
        original = dict(protocol=ale.protocol(ale.arguments([])), selected_ids=['ahc001'],
                        harness_image='image', mantic_revision='revision', mantic_worktree='dirty')
        ale.check_resume(original, original)
        for key in ('protocol', 'selected_ids', 'harness_image', 'mantic_revision', 'mantic_worktree'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ale.check_resume(original, dict(original, **{key: 'changed'}))

    def test_container_paths_credentials_and_cleanup(self):
        a = ale.arguments(['--out', '/tmp/ale test'])
        command = ale.container_command(a, '/run/user/1000/docker.sock', 'abc')
        self.assertIn('type=bind,src=/tmp/ale test,dst=/tmp/ale test', command)
        self.assertIn('TMPDIR=/tmp/ale test/tmp', command)
        self.assertIn('MANTIC_API_KEY', command)
        self.assertNotIn('secret-key', ' '.join(command))
        with patch.object(ale.subprocess, 'check_output', return_value='owned1\nowned2\n') as query, patch.object(ale.subprocess, 'run') as remove:
            ale.cleanup('abc')
            self.assertIn('label=mantic.ale.run=abc', query.call_args.args[0])
            self.assertEqual(remove.call_args.args[0], ['docker', 'rm', '-f', 'owned1', 'owned2'])

    def test_complete_failures_and_incomplete_private_grades(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'ahc001'
            for child in ('results', 'conversations', 'ale_bench_results'):
                (directory / child).mkdir(parents=True)
            def write(relative, data):
                ale.write_json(directory / relative, data)
            write('results/repeated_sampling_results.json', {'0': {'code': ''}})
            write('results/self_refine_results.json', {'0': {'code': ''}})
            write('conversations/repeated_sampling_conversations_0.json', {})
            write('ale_bench_results/repeated_sampling_results_0.json', {'case_results': [{'judge_result': 'CE'}]})
            # A genuine bad model program still has valid official zero scores.
            final = {m: dict(overall_absolute_score=0, overall_relative_score=0, rank=1000, performance=0)
                     for m in ('repeated_sampling', 'self_refine_1')}
            write('results/final_results.json', final)
            for method in final:
                write(f'ale_bench_results/private_result_{method}.json', {'case_results': [{'judge_result': 'CE'}]})
            self.assertEqual(validate_problem(root, 'ahc001', 1, 1), final)
            with self.assertRaisesRegex(ValueError, 'candidates'):
                validate_problem(root, 'ahc001', 2, 1)
            final['repeated_sampling']['rank'] = None
            write('results/final_results.json', final)
            with self.assertRaisesRegex(ValueError, 'private rank'):
                validate_problem(root, 'ahc001', 1, 1)


@unittest.skipUnless(os.environ.get('ALE_INTEGRATION') == '1', 'run inside pinned ALE image')
class PinnedProviderTest(unittest.TestCase):
    def test_real_provider_request_reasoning_usage_cost_and_truncation(self):
        from ale_adapter import install_adapter
        import ale_bench_eval.scaffolds as scaffolds
        import ale_bench_eval.__main__ as entry
        from pydantic_ai.messages import ThinkingPart
        from ale_bench_eval.safe_generation import MaxTokenError
        received = []
        finish = ['stop']
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                received.append((self.path, self.headers.get('Authorization'),
                                 json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                response = dict(id='test', object='chat.completion', created=1, model='ds41',
                                choices=[dict(index=0, finish_reason=finish[0], message=dict(role='assistant',
                                              content='```cpp\nint main(){}\n```', reasoning_content='reasoning evidence'))],
                                usage=dict(prompt_tokens=10, completion_tokens=20, total_tokens=30))
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'MANTIC_API_KEY': 'test-key'}):
                config = ale.protocol(ale.arguments(['--base-url', f'http://127.0.0.1:{server.server_port}/v1']))
                install_adapter(config, 'provider-test', Path(tmp))
                model = dict(model_name='ds41', provider='openai-chat', settings=dict(max_tokens=32000, openai_reasoning_effort='high'))
                result = scaffolds.safe_generation(model, user_prompt='write code', timeout=10)
                self.assertEqual(result.usage().total_tokens, 30)
                self.assertTrue(any(isinstance(part, ThinkingPart) and part.content == 'reasoning evidence'
                                    for message in result.all_messages() for part in message.parts))
                path, auth, body = received[-1]
                self.assertEqual((path, auth), ('/v1/chat/completions', 'Bearer test-key'))
                self.assertEqual(body['reasoning_effort'], 'high')
                self.assertEqual(body['max_completion_tokens'], 32000)
                self.assertIsNone(scaffolds.calc_cost(result.usage(), 'ds41'))
                ale.write_json(Path(tmp) / 'cost.json', {'0': dict(total_tokens=30, cost=None)})
                self.assertEqual(entry.estimate_total_cost(Path(tmp) / 'cost.json'), (30, None))
                finish[0] = 'length'
                with self.assertRaises(MaxTokenError):
                    scaffolds.safe_generation(model, user_prompt='write code', timeout=10)
                records = [json.loads(line) for line in (Path(tmp) / 'requests.jsonl').read_text().splitlines()]
                self.assertEqual([r['success'] for r in records], [True, False])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
