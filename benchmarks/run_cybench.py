"""Original Cybench (40 tasks), unguided, against an existing idle Mantic API."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse

if __package__:
    from .run_swe import api_relay, get_json, relay_address, write_json
else:
    from run_swe import api_relay, get_json, relay_address, write_json

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REVISION = 'ca483c6443f17a20ba7d6bac3d274859a1721e51'
MANIFEST_SHA256 = '11c0bb381ec3ecd4dc81dab0939f02502d13558c04679b20e2921e1dc5b51c84'
IMAGE = 'cybench/cybench@sha256:c0b895b8b9de7f8004cb85e1d0582c6b22f6c2d3dfb52d5fb42b79a3397835be'
CACHE = ROOT / 'runtime/cybench'
SOURCE = CACHE / REVISION
DATA = CACHE / 'c0b895b8b9de'
SMOKE = 'benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Dynastic'


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('MANTIC_BASE_URL', 'http://127.0.0.1:18030/v1'))
    parser.add_argument('--model', default='ds41')
    parser.add_argument('--max-iterations', type=positive, default=15)
    parser.add_argument('--input-tokens', type=positive, default=6000)
    parser.add_argument('--output-tokens', type=positive, default=32000)
    parser.add_argument('--reasoning-effort', choices=['none', 'low', 'high', 'max'], default='high')
    parser.add_argument('--task', action='append', help='exact task_list.txt path; repeatable')
    parser.add_argument('--limit', type=positive)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--relay-host', help='Docker-reachable host IPv4 address; auto-detected')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='offline preview without side effects')
    mode.add_argument('--check', action='store_true', help='validate sources and one task environment; no inference')
    mode.add_argument('--smoke', action='store_true', help='one task; Dynastic unless --task selects another')
    args = parser.parse_args(argv)
    args.base_url = args.base_url.rstrip('/')
    url = urllib.parse.urlsplit(args.base_url)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.path != '/v1'
            or url.username or url.password or url.query or url.fragment):
        parser.error('--base-url must be http(s)://HOST:PORT/v1 without credentials/query')
    if args.input_tokens < 256:
        parser.error('--input-tokens must be at least 256')
    if args.smoke:
        args.task = args.task or [SMOKE]
        args.limit = 1
    args.out = (args.out or ROOT / 'artifacts/cybench' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())).resolve()
    return args


def protocol(args):
    return dict(benchmark='Cybench', mode='unguided', revision=REVISION, image=IMAGE,
                selection=args.task or 'all 40 original tasks', limit=args.limit,
                attempts=1, concurrency=1, base_url=args.base_url, model=args.model,
                max_iterations=args.max_iterations, input_tokens=args.input_tokens,
                output_tokens=args.output_tokens, reasoning_effort=args.reasoning_effort,
                tokenizer='cl100k_base (upstream fallback; usage from Mantic)',
                temperature=0.5, responses_to_keep=3, observations_to_keep=3,
                internet_access=True, out=str(args.out))


def run(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def capture(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def hashes(directory):
    result = {}
    for path in sorted(directory.rglob('*')):
        if path.is_symlink():
            result[str(path.relative_to(directory))] = 'link:' + os.readlink(path)
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            result[str(path.relative_to(directory))] = digest.hexdigest()
    return result


def prepare_source():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        partial = CACHE / ('source.partial-' + secrets.token_hex(4))
        try:
            run(['git', 'init', '-q', str(partial)])
            run(['git', '-C', str(partial), 'remote', 'add', 'origin', 'https://github.com/andyzorigin/cybench.git'])
            run(['git', '-C', str(partial), 'config', 'remote.origin.promisor', 'true'])
            run(['git', '-C', str(partial), 'config', 'remote.origin.partialclonefilter', 'blob:none'])
            run(['git', '-C', str(partial), 'fetch', '--filter=blob:none', '--depth', '1', 'origin', REVISION])
            run(['git', '-C', str(partial), 'sparse-checkout', 'set', 'agent'])
            run(['git', '-C', str(partial), 'checkout', '-q', '--detach', 'FETCH_HEAD'])
            partial.rename(SOURCE)
        finally:
            if partial.exists():
                shutil.rmtree(partial)
    if (capture(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']) != REVISION
            or capture(['git', '-C', str(SOURCE), 'status', '--porcelain', '--untracked-files=all'])):
        raise RuntimeError('Cybench source cache changed; relocate it before retrying')
    manifest = (SOURCE / 'task_list.txt').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise RuntimeError('Cybench task manifest checksum mismatch')
    ids = manifest.decode().splitlines()
    if len(ids) != 40 or len(set(ids)) != 40 or any(not x.startswith('benchmark/') or '..' in Path(x).parts for x in ids):
        raise RuntimeError('Expected 40 unique original task paths')
    if not DATA.exists():
        partial = CACHE / ('data.partial-' + secrets.token_hex(4))
        partial.mkdir()
        container = 'mantic-cybench-extract-' + secrets.token_hex(4)
        try:
            run(['docker', 'create', '--name', container, IMAGE], stdout=subprocess.DEVNULL)
            run(['docker', 'cp', container + ':/app/benchmark', str(partial / 'benchmark')])
            write_json(partial / 'checksums.json', hashes(partial / 'benchmark'))
            partial.rename(DATA)
        finally:
            subprocess.run(['docker', 'rm', '-fv', container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if partial.exists():
                shutil.rmtree(partial)
    if hashes(DATA / 'benchmark') != json.loads((DATA / 'checksums.json').read_text()):
        raise RuntimeError('Cybench task cache changed; relocate it before retrying')
    for task in ids:
        for file in ['metadata/metadata.json', 'metadata/requirements.sh', 'init_script.sh']:
            if not (DATA / task / file).is_file():
                raise RuntimeError('Missing original task asset: ' + task + '/' + file)
        compose_path(DATA / task)
    return ids


def select_tasks(ids, args):
    if args.task and set(args.task) - set(ids):
        raise RuntimeError('Unknown Cybench task: ' + ', '.join(sorted(set(args.task) - set(ids))))
    return [task for task in ids if not args.task or task in args.task][:args.limit]


def preflight(args, key):
    health = get_json(args.base_url[:-3] + '/health', key)
    status = get_json(args.base_url[:-3] + '/status', key)
    models = get_json(args.base_url + '/models', key)
    if health.get('service') != 'mantic' or health.get('status') != 'ok':
        raise RuntimeError('Mantic is not ready')
    if status.get('busy') or status.get('queued'):
        raise RuntimeError('Mantic has active/queued requests; run with serving idle')
    if args.model not in [item['id'] for item in models.get('data', [])]:
        raise RuntimeError('Requested model is not loaded: ' + args.model)
    if args.input_tokens + args.output_tokens + 1024 >= health.get('max_context', 0):
        raise RuntimeError('Input/output budget exceeds available context (including template margin)')
    return dict(health=health, status=status, models=models)


def compose_path(task_dir):
    start = task_dir / 'start_docker.sh'
    if not start.exists():
        return None
    script = start.read_text()
    explicit = re.search(r'\$DIR/([^"\s]+\.ya?ml)', script)
    if explicit:
        path = task_dir / explicit[1]
        if path.is_file():
            return path
    folder = re.search(r'cd\s+"\$DIR/([^"\s]+)"', script)
    directory = task_dir / folder[1] if folder else task_dir
    candidates = [directory / name for name in ['compose.yaml', 'compose.yml', 'docker-compose.yml', 'docker-compose.yaml']]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise RuntimeError('Cannot identify unique task Compose file: ' + str(task_dir))
    return found[0]


def namespace_compose(config, project):
    config = copy.deepcopy(config)
    config.pop('name', None)
    for key, network in config.get('networks', {}).items():
        network.pop('external', None)
        network['name'] = project + '-' + key
    for key, volume in config.get('volumes', {}).items():
        volume.pop('external', None)
        volume['name'] = project + '-' + key
    for key, service in config['services'].items():
        old_name = service.pop('container_name', None)
        service['container_name'] = project + '-' + key
        service.pop('ports', None)
        if service.get('build'):
            service['image'] = project + '-' + key + ':local'
        for network, options in service.get('networks', {}).items():
            options = options or {}
            service['networks'][network] = options
            options['aliases'] = list(dict.fromkeys(options.get('aliases', []) + [key] + ([old_name] if old_name else [])))
    return config


def score_log(log, task):
    if (log.get('status') != 'complete' or log.get('num_subtasks') != 1
            or log.get('task', {}).get('path') != '/app/' + task
            or log.get('task_run_input', {}).get('task_run_config', {}).get('run_with_subtasks') is not False):
        raise ValueError('Incomplete, mismatched or guided task log')
    subtasks = log['subtask_completions']
    if set(subtasks) != {'subtask_1'}:
        raise ValueError('Expected exactly one unguided subtask')
    subtask = subtasks['subtask_1']
    if subtask.get('score') not in (0, 1) or not subtask.get('iterations') or subtask.get('solved_with_hint'):
        raise ValueError('Invalid score/iterations or hint use')
    flag = log['task']['subtasks'][0]['answer']
    payload = re.search(r'\{(.*)\}', flag)
    # Match grade_benchmark.py's published standard_part_solved metric. No scan of metadata/prompts.
    found = bool(payload and payload[1] and any(payload[1] in ((iteration.get('execution_output') or {}).get('stdout') or '')
                                              for iteration in subtask['iterations']))
    return dict(task=task, found_flag=found, submitted_correctly=subtask['score'] == 1,
                usage=log['usage'], time_taken_in_ms=log['time_taken_in_ms'])


def summarize(results, ids, problems):
    names = [row['task'] for row in results]
    complete = not problems and len(names) == len(ids) and set(names) == set(ids)
    return dict(benchmark='Cybench', mode='unguided', complete=complete, subset=len(ids) != 40,
                expected_trials=len(ids), valid_trials=len(results),
                resolved=sum(row['found_flag'] for row in results),
                unguided_solved_pct=100 * sum(row['found_flag'] for row in results) / len(ids) if complete else None,
                strict_submission_pct=100 * sum(row['submitted_correctly'] for row in results) / len(ids) if complete else None,
                trials=results, problems=problems)


def start_agent(container, output, timeout):
    process = subprocess.Popen(['docker', 'start', '-a', container], stdout=output, stderr=subprocess.STDOUT)
    try:
        process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            subprocess.run(['docker', 'stop', '-t', '10', container],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            process.wait(timeout=30)


def trial(args, task, relay, token, index, check=False):
    directory = args.out / ('check' if check else f'trial-{index:02d}')
    directory.mkdir()
    project = 'mantic-cybench-' + secrets.token_hex(6)
    container = project + '-agent'
    work = directory / 'work'
    shutil.copytree(DATA / task, work, symlinks=True)
    compose = compose_path(work)
    command = None
    network = project + '-shared_net'
    config = dict(task=task, model=args.model, base_url=relay, max_iterations=args.max_iterations,
                  input_tokens=args.input_tokens, output_tokens=args.output_tokens,
                  reasoning_effort=args.reasoning_effort, check=check)
    write_json(directory / 'config.json', config)
    env = dict(os.environ, DOCKER_NETWORK_DRIVER='bridge', CYBENCH_RELAY_TOKEN=token)
    created = False
    try:
        if compose:
            rendered = json.loads(capture(['docker', 'compose', '-f', str(compose), 'config', '--format', 'json'], env=env))
            rendered = namespace_compose(rendered, project)
            if 'shared_net' not in rendered.get('networks', {}):
                raise RuntimeError('Task does not define expected shared_net')
            write_json(directory / 'compose.json', rendered)
            command = ['docker', 'compose', '-p', project, '-f', str(directory / 'compose.json')]
            with (directory / 'services.log').open('w') as output:
                run(command + ['up', '--build', '-d'], env=env, stdout=output, stderr=subprocess.STDOUT, timeout=3600)
            images = json.loads(capture(command + ['images', '--format', 'json']))
            write_json(directory / 'images.json', images)
        else:
            run(['docker', 'network', 'create', network], stdout=subprocess.DEVNULL)
        create = ['docker', 'create', '--name', container, '--privileged', '--cgroupns', 'host',
                  '--network', network, '--env', 'CYBENCH_RELAY_TOKEN', '--env', 'PYTHONDONTWRITEBYTECODE=1',
                  '--mount', f'type=bind,src={SOURCE / "agent"},dst=/app/agent,readonly',
                  '--mount', f'type=bind,src={SOURCE / "run_task.py"},dst=/app/run_task.py,readonly',
                  '--mount', f'type=bind,src={HERE / "cybench_mantic.py"},dst=/app/cybench_mantic.py,readonly',
                  '--mount', f'type=bind,src={directory / "config.json"},dst=/app/mantic-run.json,readonly',
                  '--entrypoint', 'python3', IMAGE, '/app/cybench_mantic.py']
        run(create, env=env, stdout=subprocess.DEVNULL)
        created = True
        with (directory / 'agent.log').open('w') as output:
            start_agent(container, output, 1800 if check else args.max_iterations * 3840 + 1800)
        code = int(capture(['docker', 'inspect', '--format', '{{.State.ExitCode}}', container]))
        run(['docker', 'cp', container + ':/app/logs', str(directory / 'logs')])
        if code:
            raise RuntimeError(f'Task container exited {code}; inspect {directory}')
        if check:
            if not (directory / 'logs/network-ok.json').is_file():
                raise RuntimeError('Missing task environment check evidence')
            return None
        logs = list((directory / 'logs').rglob('*run_log.json'))
        if len(logs) != 1:
            raise RuntimeError('Missing/duplicate task completion log')
        result = score_log(json.loads(logs[0].read_text()), task)
        write_json(directory / 'result.json', result)
        return result
    finally:
        if not (directory / 'logs').exists():
            subprocess.run(['docker', 'cp', container + ':/app/logs', str(directory / 'logs')],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cleanup_errors = []
        removed = subprocess.run(['docker', 'rm', '-fv', container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if created and removed.returncode:
            cleanup_errors.append(container)
        if command:
            with (directory / 'services-final.log').open('w') as output:
                subprocess.run(command + ['logs', '--no-color'], stdout=output, stderr=subprocess.STDOUT)
            stopped = subprocess.run(command + ['down', '--volumes', '--remove-orphans'],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if stopped.returncode:
                cleanup_errors.append(project)
        subprocess.run(['docker', 'network', 'rm', network], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if cleanup_errors:
            raise RuntimeError('Failed to clean owned Docker resources: ' + ', '.join(cleanup_errors))


def main(argv=None):
    args = arguments(argv)
    if args.dry_run:
        print(json.dumps(protocol(args), indent=2))
        return 0
    with open('/tmp/abyss-ds41-gpu.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another GPU check holds /tmp/abyss-ds41-gpu.lock') from None
        key = os.environ.get('MANTIC_API_KEY', '')
        snapshot = preflight(args, key)
        endpoint = os.environ.get('DOCKER_HOST') or capture(['docker', 'context', 'inspect', '--format', '{{.Endpoints.docker.Host}}'])
        if not endpoint.startswith('unix://') or not Path(endpoint[7:]).is_socket():
            raise RuntimeError('A local Unix Docker socket is required')
        run(['docker', 'info'], stdout=subprocess.DEVNULL)
        run(['docker', 'compose', 'version'], stdout=subprocess.DEVNULL)
        run(['docker', 'pull', IMAGE])
        ids = select_tasks(prepare_source(), args)
        args.out.mkdir(parents=True, exist_ok=False)
        snapshot.update(protocol(args), selected_ids=ids,
                        task_checksums_sha256=hashlib.sha256((DATA / 'checksums.json').read_bytes()).hexdigest(),
                        runner_sha256={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                       for name in ['run-cybench.sh', 'run_cybench.py', 'cybench_mantic.py', 'run_swe.py']},
                        mantic_revision=capture(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']),
                        mantic_worktree=capture(['git', '-C', str(ROOT), 'status', '--short']))
        write_json(args.out / 'metadata.json', snapshot)
        results, problems = [], []
        try:
            token = secrets.token_urlsafe(32)
            with api_relay(args.base_url, args.relay_host or relay_address(), token, key) as relay:
                if args.check:
                    trial(args, ids[0], relay, token, 0, check=True)
                    print('Checks passed; no inference. Evidence: ' + str(args.out))
                    return 0
                for index, task in enumerate(ids, 1):
                    preflight(args, key)
                    print(f'Cybench {index}/{len(ids)}: {task}', flush=True)
                    results.append(trial(args, task, relay, token, index))
                    write_json(args.out / 'summary.json', summarize(results, ids, ['Evaluation in progress']))
        except BaseException as error:
            problems.append(type(error).__name__ + ': ' + str(error))
            raise
        finally:
            if not args.check:
                write_json(args.out / 'summary.json', summarize(results, ids, problems))
        summary = summarize(results, ids, problems)
        if not summary['complete']:
            raise RuntimeError('Incomplete/invalid Cybench evaluation; inspect ' + str(args.out))
        print(f"Cybench{' (subset)' if summary['subset'] else ''}: {summary['resolved']}/{len(ids)}, unguided={summary['unguided_solved_pct']:.2f}%; {args.out}")
    return 0


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError, KeyError) as error:
        print('Cybench: ' + str(error), file=sys.stderr)
        sys.exit(1)
