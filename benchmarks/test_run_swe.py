import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from benchmarks import run_swe as swe


class SweTest(unittest.TestCase):
    def test_dry_run_is_offline(self):
        with patch.object(swe, 'preflight') as check, patch.object(swe, 'prepare_source') as fetch:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(swe.main(['--dry-run']), 0)
        check.assert_not_called()
        fetch.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())['attempts'], 1)

    def test_selection_checks_integrity_and_never_selects_nonhard(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            manifest = source / 'v2/hard51_ids.txt'
            manifest.parent.mkdir()
            ids = ['instance_' + str(n) for n in range(51)]
            data = ('\n'.join(ids) + '\n').encode()
            manifest.write_bytes(data)
            for task in ids:
                task_dir = source / 'v2/tasks' / task
                task_dir.mkdir(parents=True)
                (task_dir / 'task.toml').touch()
            with patch.object(swe, 'IDS_SHA256', swe.hashlib.sha256(data).hexdigest()):
                self.assertEqual(swe.select_tasks(source, swe.arguments([])), ids)
                self.assertEqual(swe.select_tasks(source, swe.arguments(['--smoke'])), ids[:1])
                self.assertEqual(swe.select_tasks(source, swe.arguments(['--task', ids[4], '--task', ids[2]])), [ids[2], ids[4]])
                with self.assertRaisesRegex(RuntimeError, 'Not HARD'):
                    swe.select_tasks(source, swe.arguments(['--task', 'v1-task']))
            with self.assertRaisesRegex(RuntimeError, 'checksum'):
                swe.select_tasks(source, swe.arguments([]))

    def test_reference_config_and_fresh_regrade(self):
        args = swe.arguments([])
        config = swe.job_config(args, ['hard-task'], 'http://192.0.2.1:123/v1', 'generation')
        self.assertEqual((config['n_attempts'], config['n_concurrent_trials']), (1, 1))
        agent = config['agents'][0]
        self.assertEqual(agent['kwargs']['version'], '2.4.6')
        self.assertEqual(agent['kwargs']['reasoning_effort'], 'high')
        self.assertEqual(agent['model_name'], 'openai/ds41')
        self.assertEqual(agent['extra_allowed_hosts'], ['192.0.2.1'])
        replay = swe.job_config(args, ['hard-task'], 'http://192.0.2.1:123/v1', 'regrade')
        self.assertEqual(replay['agents'][0]['import_path'], 'swe_agents:StrictPatchReplay')
        self.assertNotIn('base_url', replay['agents'][0])

    def test_readiness_failures(self):
        health = {'service': 'mantic', 'status': 'ok', 'max_context': 262144}
        for status in ({'busy': True}, {'queued': 1}):
            with patch.object(swe, 'get_json', side_effect=[health, status]):
                with self.assertRaisesRegex(RuntimeError, 'active/queued'):
                    swe.preflight(swe.arguments([]), '')
        with patch.object(swe, 'get_json', side_effect=[health, {}, {'data': []}]):
            with self.assertRaisesRegex(RuntimeError, 'not loaded'):
                swe.preflight(swe.arguments([]), '')

    def test_complete_scores_empty_capture_and_missing_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            trial = job / 'trial'
            (trial / 'agent').mkdir(parents=True)
            (trial / 'agent/model.patch').touch()
            swe.write_json(job / 'result.json', {'n_total_trials': 1, 'stats': {}})
            record = {'task_name': 'swebench-pro/instance_a', 'trial_name': 'trial', 'finished_at': 'now',
                      'verifier_result': {'rewards': {'reward': 0}}}
            swe.write_json(trial / 'result.json', record)
            self.assertEqual(swe.validate_results(job, ['instance_a'], capture=True)['pass_at_1'], 0)
            record['exception_info'] = {'exception_type': 'AgentTimeoutError'}
            swe.write_json(trial / 'result.json', record)
            self.assertEqual(swe.validate_results(job, ['instance_a'], capture=True)['resolved'], 0)
            with self.assertRaisesRegex(RuntimeError, 'Infrastructure'):
                swe.validate_results(job, ['instance_a'])
            record.pop('exception_info')
            record['verifier_result'] = {'rewards': None}
            swe.write_json(trial / 'result.json', record)
            with self.assertRaisesRegex(RuntimeError, 'invalid verifier reward'):
                swe.validate_results(job, ['instance_a'], capture=True)
            record['verifier_result'] = {'rewards': {'reward': 0}}
            swe.write_json(trial / 'result.json', record)
            (trial / 'agent/model.patch').unlink()
            with self.assertRaisesRegex(RuntimeError, 'Missing patch'):
                swe.validate_results(job, ['instance_a'], capture=True)
            record['exception_info'] = {'exception_type': 'EnvironmentStartTimeoutError'}
            swe.write_json(trial / 'result.json', record)
            with self.assertRaisesRegex(RuntimeError, 'Infrastructure'):
                swe.validate_results(job, ['instance_a'])
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                swe.validate_results(job, ['instance_a', 'instance_b'])

    def test_orchestration_publishes_only_clean_regrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'result'
            args = swe.arguments(['--out', str(out)])
            phases = []

            def job(command, config, env):
                phase = config.stem
                phases.append(phase)
                directory = out / phase
                trial = directory / 'trial'
                (trial / 'agent').mkdir(parents=True)
                if phase == 'probe':
                    (trial / 'agent/network-ok.json').write_text('{}')
                else:
                    (trial / 'agent/model.patch').touch()
                swe.write_json(directory / 'result.json', {'n_total_trials': 1, 'stats': {}})
                swe.write_json(trial / 'result.json', {
                    'task_name': 'instance_a', 'trial_name': 'trial', 'finished_at': 'now',
                    'verifier_result': {'rewards': {'reward': int(phase == 'generation')}}})

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(swe, 'arguments', return_value=args))
                stack.enter_context(patch.object(swe.fcntl, 'flock'))
                stack.enter_context(patch.object(swe, 'preflight', return_value={'health': {'max_context': 262144}}))
                stack.enter_context(patch.object(swe, 'prepare_source'))
                stack.enter_context(patch.object(swe, 'select_tasks', return_value=['instance_a']))
                stack.enter_context(patch.object(swe, 'relay_address', return_value='127.0.0.1'))
                stack.enter_context(patch.object(Path, 'is_socket', return_value=True))
                stack.enter_context(patch.object(swe.subprocess, 'check_output', return_value='unix:///tmp/test.sock'))
                stack.enter_context(patch.object(swe.subprocess, 'run'))
                stack.enter_context(patch.object(swe, 'run_job', side_effect=job))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                self.assertEqual(swe.main([]), 0)
            self.assertEqual(phases, ['probe', 'generation', 'regrade'])
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['resolved'], 0)
            self.assertTrue(summary['authoritative'])
            self.assertTrue(summary['subset'])
            self.assertEqual(json.loads((out / 'generation-score.json').read_text())['resolved'], 1)

    def test_interrupt_stops_only_owned_container(self):
        command = ['docker', 'run', '--name', 'mantic-swe-test', swe.IMAGE]
        with patch.object(swe.subprocess, 'Popen') as popen, patch.object(swe.subprocess, 'run') as run:
            popen.return_value.wait.side_effect = [KeyboardInterrupt, 0]
            with self.assertRaises(KeyboardInterrupt):
                swe.run_job(command, Path('/tmp/config.json'), {})
            self.assertEqual(run.call_args.args[0], ['docker', 'stop', '--time', '60', 'mantic-swe-test'])

    def test_container_mounts_and_secret_handling(self):
        command = swe.container_command(swe.arguments([]), Path('/run/user/1000/docker.sock'))
        self.assertIn('SWE_API_KEY', command)
        self.assertIn(f'type=bind,src={swe.SOURCE},dst={swe.SOURCE},readonly', command)
        self.assertNotIn('MANTIC_API_KEY', command)
        self.assertNotIn('--privileged', command)

    def test_relay_auth_path_and_streamed_payload(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                requests.append((body, self.headers.get('Authorization')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\ndata: [DONE]\n\n')

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with swe.api_relay(f'http://127.0.0.1:{server.server_port}/v1', '127.0.0.1', 'relay-key', 'upstream-key') as relay:
                for path, key, code in (('/models', 'bad', 401), ('/status', 'relay-key', 404)):
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        swe.get_json(relay + path, key)
                    self.assertEqual(error.exception.code, code)
                body = b'{"model":"ds41","stream":true,"tools":[]}'
                req = urllib.request.Request(relay + '/chat/completions', data=body,
                                             headers={'Authorization': 'Bearer relay-key'})
                with urllib.request.urlopen(req) as response:
                    self.assertIn(b'reasoning_content', response.readline())
                    self.assertIn(b'[DONE]', response.read())
                self.assertEqual(requests, [(body, 'Bearer upstream-key')])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
