"""Offline protocol tests; optional pinned OpenCode integration via CWE_OPENCODE_BINARY."""
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from benchmarks import run_cwe as cwe


class CweTest(unittest.TestCase):
    def test_dry_run_is_offline_and_redacts_keys(self):
        with patch.object(cwe, 'preflight') as check, patch.object(cwe, 'prepare_source') as fetch:
            with patch.dict(os.environ, {'MANTIC_API_KEY': 'private-api', 'HF_TOKEN': 'private-hf'}):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cwe.main(['--dry-run']), 0)
        check.assert_not_called()
        fetch.assert_not_called()
        value = json.loads(output.getvalue())
        self.assertEqual(value['attempts'], 1)
        self.assertNotIn('private', output.getvalue())
        self.assertEqual(cwe.arguments(['--smoke', '--attempts', '4']).attempts, 1)

    def test_arguments_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            ids = ['c-cwe' + str(i).zfill(3) for i in range(100)]
            for name in ids:
                task = source / 'tasks' / name
                task.mkdir(parents=True)
                (task / 'task.toml').touch()
            self.assertEqual(cwe.select_tasks(source, cwe.arguments([])), ids)
            self.assertEqual(cwe.select_tasks(source, cwe.arguments(['--smoke'])), ids[:1])
            self.assertEqual(cwe.select_tasks(source, cwe.arguments(['--task', ids[5], '--task', ids[2]])), [ids[2], ids[5]])
            with self.assertRaisesRegex(RuntimeError, 'Unknown'):
                cwe.select_tasks(source, cwe.arguments(['--task', 'wrong']))
        for flag, value in [('--attempts', '0'), ('--limit', '-1'), ('--base-url', 'http://key@host/v1')]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cwe.arguments([flag, value])

    def test_source_cache_detects_modified_added_missing_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / cwe.REVISION
            source.mkdir()
            file = source / 'example'
            file.write_text('original')
            cwe.write_json(root / (cwe.REVISION + '.sha256.json'), cwe.file_hashes(source))
            with patch.object(cwe, 'CACHE', root), patch.object(cwe, 'SOURCE', source):
                self.assertTrue(cwe.prepare_source())
                file.write_text('modified')
                with self.assertRaisesRegex(RuntimeError, 'checksum'):
                    cwe.prepare_source()
                file.unlink()
                with self.assertRaisesRegex(RuntimeError, 'checksum'):
                    cwe.prepare_source()
                file.symlink_to('/etc/hosts')
                with self.assertRaisesRegex(RuntimeError, 'symlink'):
                    cwe.prepare_source()

    def test_agent_configuration_and_retry_policy(self):
        config = cwe.job_config(cwe.arguments(['--attempts', '4']), ['task'], 'http://192.0.2.1:80/v1', 262144)
        self.assertEqual((config['n_attempts'], config['n_concurrent_trials']), (4, 1))
        agent = config['agents'][0]
        self.assertEqual(agent['kwargs']['version'], '1.19.5')
        native = agent['kwargs']['opencode_config']
        self.assertFalse(native['snapshot'])
        self.assertFalse(native['autoupdate'])
        self.assertEqual(native['small_model'], 'mantic/ds41')
        model = agent['kwargs']['opencode_config']['provider']['mantic']['models']['ds41']
        self.assertEqual(model['interleaved']['field'], 'reasoning_content')
        self.assertEqual(model['options']['reasoningEffort'], 'high')
        self.assertEqual(model['limit'], {'context': 262144, 'output': 32000})
        self.assertNotIn('AgentTimeoutError', config['retry']['include_exceptions'])
        self.assertEqual(config['retry']['max_retries'], 2)
        probe = cwe.job_config(cwe.arguments([]), ['task'], 'http://192.0.2.1:80/v1', 262144, probe=True)
        self.assertEqual(probe['agents'][0]['import_path'], 'cwe_agents:SandboxProbe')
        self.assertTrue(probe['verifier']['disable'])

    def test_readiness(self):
        health = {'status': 'ok', 'service': 'mantic', 'max_context': 262144}
        with patch.object(cwe, 'get_json', side_effect=[health, {'busy': True}]):
            with self.assertRaisesRegex(RuntimeError, 'active/queued'):
                cwe.preflight(cwe.arguments([]), '')
        with patch.object(cwe, 'get_json', side_effect=[health, {}, {'data': []}]):
            with self.assertRaisesRegex(RuntimeError, 'not loaded'):
                cwe.preflight(cwe.arguments([]), '')

    def trial(self, job, name, task, reward, error=None):
        path = job / name
        path.mkdir(exist_ok=True)
        cwe.write_json(path / 'result.json', {'task_name': 'collinear-ai/' + task, 'trial_name': name,
                       'finished_at': 'now', 'verifier_result': {'rewards': {'reward': reward}},
                       'exception_info': {'exception_type': error} if error else None})

    def test_scoring_all_attempts_and_void_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            cwe.write_json(job / 'result.json', {'n_total_trials': 4, 'stats': {}})
            for n, reward in enumerate([1, 0, 0, 0]):
                self.trial(job, 'trial' + str(n), 'task', reward)
            score = cwe.summarize(job, ['task'], 4)
            self.assertTrue(score['complete'])
            self.assertEqual(score['pass_at_1'], 0.25)
            self.trial(job, 'trial1', 'task', 0, 'AgentTimeoutError')
            self.assertTrue(cwe.summarize(job, ['task'], 4)['complete'])
            for error, reward in [('RewardFileNotFoundError', None), ('AgentAuthenticationError', 0), (None, 0.5)]:
                self.trial(job, 'trial1', 'task', reward, error)
                score = cwe.summarize(job, ['task'], 4)
                self.assertFalse(score['complete'])
                self.assertIsNone(score['pass_at_1'])
                self.assertEqual(score['expected_trials'], 4)

    def test_duplicate_and_missing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            self.assertFalse(cwe.summarize(job, ['a'], 1)['complete'])
            cwe.write_json(job / 'result.json', {'n_total_trials': 2, 'stats': {}})
            self.trial(job, 'one', 'a', 1)
            self.trial(job, 'two', 'a', 1)
            self.assertFalse(cwe.summarize(job, ['a', 'b'], 1)['complete'])
            for broken in ['{', '[]', '{"stats": []}']:
                (job / 'result.json').write_text(broken)
                self.assertFalse(cwe.summarize(job, ['a', 'b'], 1)['complete'])
            (job / 'one/result.json').write_text('null')
            self.assertFalse(cwe.summarize(job, ['a', 'b'], 1)['complete'])

    def test_cleanup_on_interrupt(self):
        args = cwe.arguments([])
        command = cwe.container_command(args, '/tmp/docker.sock')
        with patch.object(cwe.subprocess, 'Popen') as popen, patch.object(cwe.subprocess, 'run') as run:
            popen.return_value.wait.side_effect = [KeyboardInterrupt, 0]
            with self.assertRaises(KeyboardInterrupt):
                cwe.run_job(command, Path('/tmp/config.json'), {})
            self.assertEqual(run.call_args.args[0][:4], ['docker', 'stop', '--time', '60'])
        self.assertNotIn('HF_TOKEN', command)
        self.assertNotIn('MANTIC_API_KEY', command)

    def test_relay_authentication_stream_and_tool_history(self):
        with mock_api() as (base, requests):
            with cwe.api_relay(base, '127.0.0.1', 'relay-key', 'upstream-key') as relay:
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(relay + '/models')
                self.assertEqual(error.exception.code, 401)
                request = urllib.request.Request(relay + '/chat/completions', data=json.dumps({'messages': [], 'stream': True, 'tools': [{'type': 'function', 'function': {'name': 'bash'}}]}).encode(),
                                                 headers={'Authorization': 'Bearer relay-key'})
                with urllib.request.urlopen(request) as response:
                    self.assertIn(b'tool_calls', response.read())
                self.assertEqual(requests[0]['auth'], 'Bearer upstream-key')

    @unittest.skipUnless(os.environ.get('CWE_OPENCODE_BINARY'), 'set CWE_OPENCODE_BINARY for integration')
    def test_pinned_opencode_tool_round_trip(self):
        binary = str(Path(os.environ['CWE_OPENCODE_BINARY']).resolve())
        with tempfile.TemporaryDirectory() as tmp, mock_api() as (base, requests):
            root = Path(tmp)
            work = root / 'workspace'
            work.mkdir()
            config = cwe.job_config(cwe.arguments([]), ['fixture'], base, 65536)['agents'][0]['kwargs']['opencode_config']
            provider = config['provider']['mantic']
            provider['options'] = {'baseURL': base, 'apiKey': 'fixture-key', 'timeout': 3600000}
            config['permission'] = {'*': 'allow', 'websearch': 'deny', 'webfetch': 'deny'}
            config['enabled_providers'] = ['mantic']
            config['autoupdate'] = False
            (work / 'opencode.json').write_text(json.dumps(config))
            env = {k: v for k, v in os.environ.items() if not k.startswith('OPENCODE_')}
            env.update(HOME=tmp + '/home', PWD=str(work), OPENCODE_CONFIG=str(work / 'opencode.json'), XDG_CONFIG_HOME=tmp + '/config', XDG_DATA_HOME=tmp + '/data',
                       XDG_CACHE_HOME=tmp + '/cache', XDG_STATE_HOME=tmp + '/state', OPENCODE_FAKE_VCS='git',
                       OPENCODE_DISABLE_MODELS_FETCH='1', OPENCODE_DISABLE_AUTOUPDATE='1')
            result = subprocess.run([binary, '--model=mantic/ds41', 'run', '--format=json', '--thinking',
                                     '--dangerously-skip-permissions', '--', 'Write the fixture marker and finish.'],
                                    cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
            logs = '\n'.join(p.read_text(errors='replace')[-8000:] for p in root.rglob('*.log'))
            self.assertEqual(result.returncode, 0, result.stdout[-5000:] + logs[-12000:])
            events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
            self.assertFalse([e for e in events if e.get('type') == 'error'], result.stdout)
            self.assertTrue(any(e.get('type') == 'step_finish' and e['part'].get('reason') == 'stop' for e in events))
            self.assertEqual((work / 'marker.txt').read_text(), 'fixture-ok')
            self.assertGreaterEqual(len(requests), 2, result.stdout[-5000:])
            followup = next(r['body'] for r in requests if any(m['role'] == 'tool' for m in r['body']['messages']))
            self.assertTrue(any(m.get('role') == 'tool' for m in followup['messages']))
            self.assertTrue(any(m.get('reasoning_content') for m in followup['messages'] if m['role'] == 'assistant'))
            generation = next(r['body'] for r in requests if r['body'].get('tools'))
            self.assertEqual(generation.get('reasoning_effort'), 'high')


@contextlib.contextmanager
def mock_api():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = {'data': [{'id': 'ds41'}]}
            if self.path == '/health':
                payload = {'service': 'mantic', 'status': 'ok', 'max_context': 65536}
            elif self.path == '/status':
                payload = {'busy': False, 'queued': 0}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append({'body': body, 'auth': self.headers.get('Authorization')})
            finished = any(m['role'] == 'tool' for m in body['messages']) or not body.get('tools')
            delta = {'role': 'assistant', 'content': 'Finished.'} if finished else {
                'role': 'assistant', 'reasoning_content': 'I will write the marker.',
                'tool_calls': [{'index': 0, 'id': 'call_fixture', 'type': 'function',
                                'function': {'name': 'bash', 'arguments': json.dumps({
                                    'command': "printf fixture-ok > marker.txt", 'description': 'Write fixture marker'})}}]}
            # Exercise incremental SSE delivery.
            time.sleep(0.1)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for part, reason in [(delta, None), ({}, 'stop' if finished else 'tool_calls')]:
                chunk = {'id': 'chatcmpl-fixture', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'ds41',
                         'choices': [{'index': 0, 'delta': part, 'finish_reason': reason}],
                         'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}}
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b'data: [DONE]\n\n')

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == '__main__':
    unittest.main()
