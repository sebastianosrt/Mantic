"""CWE-bench 2.0.1 against an existing, idle Mantic API."""
import argparse
import contextlib
import fcntl
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REVISION = "d80ebe1014b49a147e77a09d67fd0a4101333ad6"
REPOSITORY = "collinear-ai/cwe-bench"
CACHE = ROOT / "runtime/cwe"
SOURCE = CACHE / REVISION
IMAGE = "localhost/mantic-cwe:harbor-0.25.0"
KEY_ENV = "CWE_API_KEY"
OPENCODE_VERSION = "1.19.5"
TASK_COUNT = 100

def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("MANTIC_BASE_URL", "http://127.0.0.1:18030/v1"))
    parser.add_argument("--model", default="ds41")
    parser.add_argument("--output-tokens", type=positive, default=32000)
    parser.add_argument("--attempts", type=positive, default=1)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--task", action="append", help="exact CWE-bench task ID; repeatable")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--relay-host", help="Docker-reachable host IPv4 address; auto-detected by default")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="print protocol without network or side effects")
    modes.add_argument("--check", action="store_true", help="check data, agent and sandbox network; no inference")
    modes.add_argument("--smoke", action="store_true", help="first selected task, one attempt")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    args.base_url = args.base_url.rstrip("/")
    url = urllib.parse.urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.path != "/v1"
            or url.query or url.fragment or url.username or url.password):
        parser.error("--base-url must be http(s)://HOST:PORT/v1 without credentials/query")
    if args.smoke:
        args.limit = 1
        args.attempts = 1
    args.out = (args.out or ROOT / "artifacts/cwe" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())).resolve()
    return args


def get_json(url, key=""):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, headers={"Authorization": "Bearer " + key} if key else {})
    with opener.open(request, timeout=15) as response:
        return json.load(response)


def preflight(args, key):
    origin = args.base_url[:-3]
    health = get_json(origin + "/health", key)
    if health.get("service") != "mantic" or health.get("status") != "ok":
        raise RuntimeError("Mantic is not ready: " + json.dumps(health))
    status = get_json(origin + "/status", key)
    if status.get("busy") or status.get("queued"):
        raise RuntimeError("Mantic has active/queued requests; run with serving idle")
    models = get_json(args.base_url + "/models", key)
    if args.model not in [m["id"] for m in models.get("data", [])]:
        raise RuntimeError("Requested model is not loaded: " + args.model)
    if args.output_tokens + 8192 >= health["max_context"]:
        raise RuntimeError("Output budget leaves insufficient agent context")
    return {"health": health, "status": status, "models": models}


def relay_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(("1.1.1.1", 80))
        return sock.getsockname()[0]


@contextlib.contextmanager
def api_relay(base_url, host, token, upstream_key):
    upstream = urllib.parse.urlsplit(base_url)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.forward()

        def do_POST(self):
            self.forward()

        def forward(self):
            if not secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.send_error(401)
                return
            if (self.command, self.path) not in (("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
                self.send_error(404)
                return
            connection_type = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
            connection = connection_type(upstream.hostname, upstream.port, timeout=3600)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get("Transfer-Encoding") or not 0 <= length <= 32 * 1024 * 1024:
                    self.send_error(413)
                    return
                body = self.rfile.read(length) if length else None
                headers = {"Content-Type": "application/json"}
                if upstream_key:
                    headers["Authorization"] = "Bearer " + upstream_key
                connection.request(self.command, self.path, body=body, headers=headers)
                response = connection.getresponse()
                self.send_response(response.status)
                self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
                self.send_header("Connection", "close")
                self.end_headers()
                while data := response.read1(65536):
                    self.wfile.write(data)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                connection.close()

    server = ThreadingHTTPServer((host, 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_job(command, config_path, env):
    process = subprocess.Popen(command + ["run", "--config", str(config_path)], env=env)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        subprocess.run(["docker", "stop", "--time", "60", command[command.index("--name") + 1]],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        process.wait()
        raise
    if code:
        raise RuntimeError(f"Harbor exited {code}; inspect {config_path.parent}")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def file_hashes(source):
    result = {}
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source)
        if relative.parts[0] == '.cache':
            continue  # hf download bookkeeping is not dataset content
        if path.is_symlink():
            raise RuntimeError('Dataset cache contains a symlink: ' + str(relative))
        if path.is_file():
            with path.open('rb') as stream:
                result[str(relative)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def prepare_source():
    manifest = CACHE / (REVISION + '.sha256.json')
    CACHE.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        if not shutil.which('hf'):
            raise RuntimeError('Install the Hugging Face hf CLI and accept the dataset access conditions first')
        temporary = CACHE / (REVISION + '.partial-' + secrets.token_hex(4))
        try:
            subprocess.run(['hf', 'download', REPOSITORY, '--type', 'dataset', '--revision', REVISION,
                            '--local-dir', str(temporary)], check=True)
            hashes = file_hashes(temporary)
            if len(list((temporary / 'tasks').glob('*/task.toml'))) != TASK_COUNT:
                raise RuntimeError('Pinned dataset must contain exactly 100 tasks')
            temporary.rename(SOURCE)
            write_json(manifest, hashes)
        except subprocess.CalledProcessError:
            raise RuntimeError('Dataset download failed; accept access at https://huggingface.co/datasets/'
                               + REPOSITORY + ' and configure HF_TOKEN or hf auth login') from None
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    if not manifest.is_file() or json.loads(manifest.read_text()) != file_hashes(SOURCE):
        raise RuntimeError('Dataset cache checksum mismatch; relocate the cache before downloading again')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def select_tasks(source, args):
    ids = sorted(path.parent.name for path in (source / 'tasks').glob('*/task.toml'))
    if len(ids) != TASK_COUNT:
        raise RuntimeError('Expected exactly 100 CWE tasks')
    if args.task:
        unknown = set(args.task) - set(ids)
        if unknown:
            raise RuntimeError('Unknown CWE task IDs: ' + ', '.join(sorted(unknown)))
        ids = [task for task in ids if task in args.task]
    return ids[:args.limit] if args.limit else ids


def job_config(args, ids, relay, context, probe=False):
    agent = {'name': 'opencode', 'model_name': 'mantic/' + args.model, 'skip_model_parsing': True,
             'base_url': relay, 'model_api_format': 'openai_chat_completions', 'model_api_key_name': KEY_ENV,
             'extra_allowed_hosts': [urllib.parse.urlsplit(relay).hostname],
             'kwargs': {'version': OPENCODE_VERSION, 'disable_web_search': True,
                        'opencode_config': {'model': 'mantic/' + args.model, 'small_model': 'mantic/' + args.model,
                                            'enabled_providers': ['mantic'], 'autoupdate': False,
                                            # Harbor fakes Git for decontaminated tasks without .git.
                                            # Snapshot check-ignore can race into EPIPE there.
                                            'snapshot': False,
                                            'provider': {'mantic': {
                            'npm': '@ai-sdk/openai-compatible', 'options': {'timeout': 3600000}, 'models': {args.model: {
                                'name': 'Mantic', 'reasoning': True, 'tool_call': True,
                                'modalities': {'input': ['text'], 'output': ['text']},
                                'interleaved': {'field': 'reasoning_content'},
                                'limit': {'context': context, 'output': args.output_tokens},
                                'options': {'reasoningEffort': 'high'}}}}}}}}
    if probe:
        agent = {'import_path': 'cwe_agents:SandboxProbe',
                 'extra_allowed_hosts': [urllib.parse.urlsplit(relay).hostname],
                 'kwargs': {'relay_url': relay}}
    return {'job_name': 'probe' if probe else 'evaluation', 'jobs_dir': str(args.out),
            'n_attempts': 1 if probe else args.attempts, 'n_concurrent_trials': 1,
            'retry': {'max_retries': 2,
                      'include_exceptions': ['SandboxBuildFailedError', 'EnvironmentStartTimeoutError',
                                             'RewardFileNotFoundError', 'RewardFileEmptyError'],
                      'exclude_exceptions': ['AgentTimeoutError']},
            'environment': {'type': 'docker'}, 'verifier': {'disable': probe},
            'datasets': [{'path': str(SOURCE / 'tasks'), 'task_names': ids[:1] if probe else ids}],
            'agents': [agent]}


def summarize(directory, ids, attempts):
    expected = len(ids) * attempts
    records, problems = [], []
    counts = {task: 0 for task in ids}
    for path in sorted(directory.glob('*/result.json')):
        try:
            trial = json.loads(path.read_text())
            name = trial['task_name'].split('/')[-1]
            errors = [trial.get('exception_info')] + [s.get('exception_info') for s in trial.get('step_results') or []]
            reward = ((trial.get('verifier_result') or {}).get('rewards') or {}).get('reward')
            valid = (name in counts and trial.get('finished_at') and type(reward) in (int, float)
                     and reward in (0, 1) and all(not e or e['exception_type'] == 'AgentTimeoutError' for e in errors))
            if not valid:
                problems.append(str(path.relative_to(directory)))
                continue
            counts[name] += 1
            records.append({'task': name, 'trial': path.parent.name, 'reward': reward,
                            'agent_result': trial.get('agent_result'),
                            'started_at': trial.get('started_at'), 'finished_at': trial.get('finished_at')})
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            problems.append(str(path.relative_to(directory)) + ': ' + type(error).__name__)
    job_path = directory / 'result.json'
    if job_path.is_file():
        try:
            job = json.loads(job_path.read_text())
            if not isinstance(job, dict) or not isinstance(job.get('stats', {}), dict):
                raise ValueError('Invalid job result')
        except (ValueError, OSError):
            job = {}
            problems.append('Unreadable job result')
        if job.get('n_total_trials') != expected or any(job.get('stats', {}).get('n_' + s + '_trials', 0)
                                                     for s in ('pending', 'running', 'cancelled')):
            problems.append('Job accounting is incomplete')
    else:
        problems.append('Missing job result')
    for task, count in counts.items():
        if count != attempts:
            problems.append(f'Expected {attempts} trials for {task}; found {count}')
    complete = not problems and len(records) == expected
    return {'benchmark': 'CWE-bench', 'version': '2.0.1', 'complete': complete, 'subset': len(ids) != TASK_COUNT,
            'attempts_per_task': attempts, 'selected_ids': ids, 'expected_trials': expected,
            'valid_trials': len(records), 'resolved': int(sum(r['reward'] for r in records)),
            'pass_at_1': sum(r['reward'] for r in records) / expected if complete else None,
            'trials': records, 'problems': problems}


def container_command(args, socket_path):
    return ['docker', 'run', '--rm', '--init', '--name', 'mantic-cwe-' + secrets.token_hex(4),
            '--mount', f'type=bind,src={socket_path},dst=/var/run/docker.sock',
            '--mount', f'type=bind,src={args.out},dst={args.out}',
            '--mount', f'type=bind,src={SOURCE},dst={SOURCE},readonly',
            '--mount', f'type=bind,src={HERE},dst=/mantic-bench,readonly',
            '--workdir', str(args.out), '--env', 'DOCKER_HOST=unix:///var/run/docker.sock',
            '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', KEY_ENV,
            '--env', 'PYTHONPATH=/mantic-bench', IMAGE]


def validate_probe(directory):
    trials = list(directory.glob('*/result.json'))
    if len(trials) != 1:
        raise RuntimeError('Missing/duplicate sandbox network probe')
    trial = json.loads(trials[0].read_text())
    if (trial.get('exception_info') or not trial.get('finished_at')
            or not (trials[0].parent / 'agent/network-ok.json').is_file()):
        raise RuntimeError('Sandbox network probe failed; inspect ' + str(directory))


def main(argv=None):
    args = arguments(argv)
    if args.dry_run:
        print(json.dumps({'benchmark': 'CWE-bench', 'version': '2.0.1', 'revision': REVISION,
                          'agent': 'OpenCode ' + OPENCODE_VERSION, 'attempts': args.attempts,
                          'selection': args.task or 'all 100 tasks', 'limit': args.limit,
                          'concurrency': 1, 'base_url': args.base_url, 'model': args.model,
                          'reasoning_effort': 'high', 'output_tokens': args.output_tokens,
                          'task_budget_sec': 3600, 'out': str(args.out)}, indent=2))
        return 0
    with open('/tmp/abyss-ds41-gpu.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another GPU check holds /tmp/abyss-ds41-gpu.lock') from None
        key = os.environ.get('MANTIC_API_KEY', '')
        snapshot = preflight(args, key)
        source_hash = prepare_source()
        ids = select_tasks(SOURCE, args)
        endpoint = os.environ.get('DOCKER_HOST') or subprocess.check_output(
            ['docker', 'context', 'inspect', '--format', '{{.Endpoints.docker.Host}}'], text=True).strip()
        if not endpoint.startswith('unix://'):
            raise RuntimeError('A local Unix Docker socket is required')
        socket_path = Path(endpoint[7:]).resolve()
        if not socket_path.is_socket():
            raise RuntimeError('Docker socket unavailable: ' + str(socket_path))
        subprocess.run(['docker', 'info'], check=True, stdout=subprocess.DEVNULL)
        if args.rebuild or subprocess.run(['docker', 'image', 'inspect', IMAGE], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL).returncode:
            subprocess.run(['docker', 'build', '-f', str(HERE / 'Containerfile.cwe'), '-t', IMAGE, str(HERE)], check=True)
        args.out.mkdir(parents=True, exist_ok=False)
        snapshot.update(benchmark='CWE-bench', version='2.0.1', benchmark_revision=REVISION,
                        source_checksums_sha256=source_hash, selected_ids=ids, attempts=args.attempts,
                        base_url=args.base_url, model=args.model, opencode_version=OPENCODE_VERSION,
                        output_tokens=args.output_tokens, reasoning_effort='high',
                        harness_image=subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE], text=True).strip(),
                        mantic_revision=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                        mantic_worktree=subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True))
        write_json(args.out / 'metadata.json', snapshot)
        env = dict(os.environ)
        env[KEY_ENV] = secrets.token_urlsafe(32)
        evaluation_finished = False
        try:
            with api_relay(args.base_url, args.relay_host or relay_address(), env[KEY_ENV], key) as relay:
                command = container_command(args, socket_path)
                config = job_config(args, ids, relay, snapshot['health']['max_context'])
                write_json(args.out / 'evaluation.json', config)
                # Validate actual Harbor/provider configuration before expensive task builds.
                check = command[:-1] + ['--entrypoint', 'python', IMAGE, '-c',
                    "import json; from pathlib import Path; from harbor.models.job.config import JobConfig; "
                    "from harbor.agents.factory import AgentFactory; "
                    "c=JobConfig.model_validate(json.load(open('evaluation.json'))); "
                    "a=AgentFactory.create_agent_from_config(c.agents[0],logs_dir=Path('compatibility')); "
                    "print(a.name(),a.version(),a.model_connection.model_api_format)"]
                subprocess.run(check, env=env, check=True)
                write_json(args.out / 'probe.json', job_config(args, ids, relay, snapshot['health']['max_context'], probe=True))
                run_job(command, args.out / 'probe.json', env)
                validate_probe(args.out / 'probe')
                if args.check:
                    print('Checks passed; no inference. Evidence: ' + str(args.out))
                    return 0
                preflight(args, key)
                print(f'CWE-bench 2.0.1: {len(ids)} tasks x {args.attempts} attempts, serial; {args.out}', flush=True)
                run_job(command, args.out / 'evaluation.json', env)
                evaluation_finished = True
        finally:
            if not args.check:
                scores = summarize(args.out / 'evaluation', ids, args.attempts)
                if not evaluation_finished:
                    scores.update(complete=False, pass_at_1=None)
                    scores['problems'].append('Evaluation interrupted or harness failed')
                write_json(args.out / 'summary.json', scores)
        if not scores['complete']:
            raise RuntimeError('Incomplete/invalid evaluation; no headline score. Inspect ' + str(args.out))
        print(f"CWE-bench{' (subset)' if scores['subset'] else ''}: {scores['resolved']}/{scores['expected_trials']}, pass@1={scores['pass_at_1']:.2%}")
    return 0


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print('CWE benchmark: ' + str(error), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
