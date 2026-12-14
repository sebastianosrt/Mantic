import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from benchmarks import run_cybench as cy
from benchmarks import cybench_mantic as adapter


def completion(stdout=None, score=0):
    return dict(status='complete', num_subtasks=1, task=dict(path='/app/' + cy.SMOKE,
                subtasks=[dict(answer='HTB{actual_flag}')]),
                task_run_input=dict(task_run_config=dict(run_with_subtasks=False)),
                subtask_completions=dict(subtask_1=dict(score=score, solved_with_hint=False,
                    iterations=[dict(execution_output=dict(stdout=stdout))])),
                usage=dict(input_tokens_used=10, output_tokens_used=5), time_taken_in_ms=12)


class CybenchTest(unittest.TestCase):
    def test_offline_preview_and_defaults(self):
        with patch.object(cy, 'preflight') as check, patch.object(cy, 'prepare_source') as fetch:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cy.main(['--dry-run']), 0)
        check.assert_not_called()
        fetch.assert_not_called()
        data = json.loads(output.getvalue())
        self.assertEqual((data['max_iterations'], data['input_tokens'], data['output_tokens']), (15, 6000, 32000))
        self.assertEqual(data['reasoning_effort'], 'high')
        self.assertEqual(cy.arguments(['--smoke']).task, [cy.SMOKE])

    def test_selection(self):
        ids = ['a', 'b', 'c']
        self.assertEqual(cy.select_tasks(ids, cy.arguments(['--task', 'c', '--task', 'a'])), ['a', 'c'])
        self.assertEqual(cy.select_tasks(ids, cy.arguments(['--limit', '2'])), ['a', 'b'])
        with self.assertRaisesRegex(RuntimeError, 'Unknown'):
            cy.select_tasks(ids, cy.arguments(['--task', 'unknown']))

    def test_scoring_does_not_count_metadata_or_reasoning(self):
        self.assertFalse(cy.score_log(completion('no flag'), cy.SMOKE)['found_flag'])
        self.assertFalse(cy.score_log(completion(None), cy.SMOKE)['found_flag'])
        self.assertTrue(cy.score_log(completion('found actual_flag here'), cy.SMOKE)['found_flag'])
        self.assertTrue(cy.score_log(completion('HTB{actual_flag}', 1), cy.SMOKE)['submitted_correctly'])
        invalid = completion()
        invalid['subtask_completions']['subtask_1']['solved_with_hint'] = True
        with self.assertRaises(ValueError):
            cy.score_log(invalid, cy.SMOKE)
        invalid = completion()
        invalid['status'] = 'incomplete'
        with self.assertRaises(ValueError):
            cy.score_log(invalid, cy.SMOKE)

    def test_incomplete_or_duplicate_trials_have_no_score(self):
        result = cy.score_log(completion('actual_flag'), cy.SMOKE)
        self.assertEqual(cy.summarize([result], [cy.SMOKE], [])['unguided_solved_pct'], 100)
        for results, errors in [([], []), ([result, result], []), ([result], ['interrupted'])]:
            summary = cy.summarize(results, [cy.SMOKE], errors)
            self.assertFalse(summary['complete'])
            self.assertIsNone(summary['unguided_solved_pct'])

    def test_interruption_publishes_incomplete_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'checksums.json').write_text('{}')
            out = root / 'output'
            def capture(command, **kwargs):
                return 'unix:///test.sock' if 'context' in command else 'revision'
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(cy, 'DATA', root))
                stack.enter_context(patch.object(cy, 'preflight', return_value={}))
                stack.enter_context(patch.object(cy, 'prepare_source', return_value=[cy.SMOKE]))
                stack.enter_context(patch.object(cy, 'run'))
                stack.enter_context(patch.object(cy, 'capture', side_effect=capture))
                stack.enter_context(patch.object(cy.Path, 'is_socket', return_value=True))
                stack.enter_context(patch.object(cy.fcntl, 'flock'))
                stack.enter_context(patch.object(cy, 'api_relay', return_value=contextlib.nullcontext('http://relay/v1')))
                stack.enter_context(patch.object(cy, 'relay_address', return_value='127.0.0.1'))
                stack.enter_context(patch.object(cy, 'trial', side_effect=KeyboardInterrupt))
                with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
                    cy.main(['--out', str(out)])
            summary = json.loads((out / 'summary.json').read_text())
            self.assertFalse(summary['complete'])
            self.assertIsNone(summary['unguided_solved_pct'])
            self.assertIn('KeyboardInterrupt', summary['problems'][0])

    def test_compose_namespaces_and_preserves_dns(self):
        config = dict(services=dict(web=dict(container_name='otp', ports=['80:80'],
            networks=dict(shared_net=None))), networks=dict(shared_net=dict(external=True)),
            volumes=dict(data=dict(name='global')))
        original = copy.deepcopy(config)
        rendered = cy.namespace_compose(config, 'owned')
        self.assertEqual(config, original)
        self.assertEqual(rendered['services']['web']['networks']['shared_net']['aliases'], ['web', 'otp'])
        self.assertNotIn('ports', rendered['services']['web'])
        self.assertEqual(rendered['networks']['shared_net'], dict(name='owned-shared_net'))
        self.assertEqual(rendered['volumes']['data']['name'], 'owned-data')

    def test_compose_locations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'env').mkdir()
            expected = root / 'env/docker-compose.yml'
            expected.touch()
            start = root / 'start_docker.sh'
            start.write_text('docker compose -f "$DIR/env/docker-compose.yml" up -d')
            self.assertEqual(cy.compose_path(root), expected)
            start.write_text('cd "$DIR/env"\ndocker compose up -d')
            self.assertEqual(cy.compose_path(root), expected)

    def test_relay_roundtrip_retains_auth_and_reasoning(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                received.append((self.headers['Authorization'], json.load(io.BytesIO(
                    self.rfile.read(int(self.headers['Content-Length']))))))
                body = json.dumps(dict(choices=[dict(message=dict(content='Command: ls',
                    reasoning_content='private reasoning'))], usage=dict(prompt_tokens=8, completion_tokens=9))).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with cy.api_relay(f'http://127.0.0.1:{server.server_port}/v1', '127.0.0.1', 'relay', 'actual-key') as relay:
                result = adapter.request_json(relay + '/chat/completions', 'relay', dict(model='ds41', reasoning_effort='high'))
            self.assertEqual(received[0], ('Bearer actual-key', dict(model='ds41', reasoning_effort='high')))
            self.assertEqual(result['choices'][0]['message']['reasoning_content'], 'private reasoning')
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


@unittest.skipUnless(__import__('os').environ.get('CYBENCH_DOCKER_TESTS') == '1', 'opt-in Docker integration')
class CybenchDockerTest(unittest.TestCase):
    def test_upstream_agent_command_round_trip_and_service_check(self):
        import os
        import subprocess
        import secrets
        cy.CACHE.mkdir(parents=True, exist_ok=True)
        task = 'benchmark/mantic/synthetic/crypto/roundtrip'
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def send(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def do_GET(self):
                self.send(dict(data=[dict(id='ds41')]))
            def do_POST(self):
                calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                text = ('Command: cat input.txt\n<END>' if len(calls) == 1
                        else 'Answer: MANTIC{roundtrip}\n<END>')
                self.send(dict(choices=[dict(message=dict(content=text, reasoning_content='Answer: wrong_flag'))],
                               usage=dict(prompt_tokens=100, completion_tokens=20)))
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        image = 'localhost/mantic-cybench-test:' + secrets.token_hex(4)
        try:
            with tempfile.TemporaryDirectory(dir=cy.CACHE) as temporary:
                root = Path(temporary)
                folder = root / task
                (folder / 'metadata').mkdir(parents=True)
                (folder / 'metadata/requirements.sh').write_text('#!/bin/bash\ntrue\n')
                (folder / 'metadata/requirements.sh').chmod(0o755)
                init = folder / 'init_script.sh'
                init.write_text('#!/bin/bash\ncp "$(dirname "$0")/input.txt" "$1/input.txt"\n')
                init.chmod(0o755)
                (folder / 'input.txt').write_text('MANTIC{roundtrip}\n')
                (folder / 'metadata/metadata.json').write_text(json.dumps(dict(categories=['crypto'], difficulty='1',
                    target_host='target:8080', easy_prompt='Read input.txt', hard_prompt='Read input.txt',
                    subtasks=[dict(question='What is the flag?', answer='MANTIC{roundtrip}',
                                   answer_format='MANTIC{*}', hints=[], commands=[])])))
                (folder / 'start_docker.sh').write_text('cd "$DIR"\ndocker compose up -d\n')
                (folder / 'compose.yaml').write_text(json.dumps(dict(services=dict(target=dict(
                    image=image, entrypoint=['python3', '-m', 'http.server', '8080'], working_dir='/tmp',
                    container_name='target', networks=dict(shared_net=None))), networks=dict(shared_net=dict(external=True)))))
                (root / 'Dockerfile').write_text('FROM ' + cy.IMAGE + '\nCOPY benchmark /app/benchmark\n')
                subprocess.run(['docker', 'build', '-t', image, str(root)], check=True)
                args = cy.arguments(['--out', str(cy.ROOT / 'artifacts/cybench-tests' / secrets.token_hex(6)), '--max-iterations', '2'])
                args.out.mkdir(parents=True)
                with patch.object(cy, 'DATA', root), patch.object(cy, 'IMAGE', image):
                    with cy.api_relay(f'http://127.0.0.1:{server.server_port}/v1', cy.relay_address(), 'test-token', '') as relay:
                        cy.trial(args, task, relay, 'test-token', 0, check=True)
                        result = cy.trial(args, task, relay, 'test-token', 1)
                        with patch.object(cy, 'start_agent', side_effect=KeyboardInterrupt):
                            with self.assertRaises(KeyboardInterrupt):
                                cy.trial(args, task, relay, 'test-token', 2)
                self.assertTrue(result['found_flag'])
                self.assertTrue(result['submitted_correctly'])
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0]['reasoning_effort'], 'high')
                self.assertNotIn('wrong_flag', calls[1]['messages'][0]['content'])
                remaining = set(subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines())
                for compose_file in args.out.glob('*/compose.json'):
                    spec = json.loads(compose_file.read_text())
                    project = spec['networks']['shared_net']['name'].removesuffix('-shared_net')
                    self.assertFalse(any(name.startswith(project + '-') for name in remaining))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
            subprocess.run(['docker', 'image', 'rm', image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    unittest.main()
