"""Pinned ALE-Bench against an existing idle Mantic API (Linux/local Docker)."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import urllib.parse

# The sibling runner's stdlib readiness checks have the same endpoint contract.
try:
    from .run_swe import preflight, positive, get_json
except ImportError:
    from run_swe import preflight, positive, get_json

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / 'runtime/ale'
REVISION = '343c94bc17a5edc827c03dc7674941d6afcecf79'
DATA_REVISION = '0f426173b4e4e73b09b2b3631ae0490f66b75f99'
SOURCE = CACHE / 'source' / REVISION
DATA = CACHE / 'data' / DATA_REVISION
IMAGE = 'localhost/mantic-ale:v1.2.1'
CPP = 'yimjk/ale-bench:cpp20-202301@sha256:946af1b209a84160594e43262b5157aec933938c99e2585b53042cac9bc3f43c'
RUST = 'rust:1.79.0-buster@sha256:201bf72882b259b5aefda3d24a3f2971f2ff093f6f0a392ce8f47f102819a239'
MANIFESTS = {
    'all': ('problem_ids.txt', 'e63e9b821c8afbbb9980fe0804aa73725f66874aed6c2d9810666bcf16846ba3'),
    'lite': ('problem_ids_lite.txt', 'd848504dbb2ce55a2d763bd7f29bc989946132e0279d0e40e1e78db163d58055'),
}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', default=os.environ.get('MANTIC_BASE_URL', 'http://127.0.0.1:18030/v1'))
    p.add_argument('--model', default='ds41')
    p.add_argument('--output-tokens', type=positive, default=32000)
    p.add_argument('--timeout', type=positive, default=7200)
    p.add_argument('--samples', type=positive, default=15)
    p.add_argument('--self-refine', type=positive, default=1, help='includes initial selection; 1 means no refinement')
    p.add_argument('--workers', type=positive, help='CPU case workers; default min(8, physical cores)')
    p.add_argument('--problem-set', choices=MANIFESTS, default='all')
    p.add_argument('--task', action='append', help='exact problem ID; repeatable')
    p.add_argument('--limit', type=positive)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument('--out', type=Path)
    dest.add_argument('--resume', type=Path)
    modes = p.add_mutually_exclusive_group()
    p.add_argument('--dry-run', action='store_true', help='offline preview, no side effects')
    modes.add_argument('--check', action='store_true', help='prepare harness and probe Docker; no inference')
    modes.add_argument('--smoke', action='store_true', help='one Lite problem, one candidate')
    p.add_argument('--rebuild', action='store_true')
    a = p.parse_args(argv)
    a.base_url = a.base_url.rstrip('/')
    url = urllib.parse.urlsplit(a.base_url)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.path != '/v1'
            or url.username or url.password or url.query or url.fragment):
        p.error('--base-url must be http(s)://HOST:PORT/v1 without credentials/query')
    if a.smoke:
        a.problem_set, a.limit, a.samples, a.self_refine = 'lite', 1, 1, 1
    a.out = (a.resume or a.out or ROOT / 'artifacts/ale' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())).resolve()
    return a


def protocol(a):
    return dict(benchmark='ALE-Bench v1.2.1', revision=REVISION, data_revision=DATA_REVISION,
                base_url=a.base_url, model=a.model, output_tokens=a.output_tokens, timeout=a.timeout,
                samples=a.samples, self_refine=a.self_refine, workers=a.workers,
                problem_set=a.problem_set, public_cases=50 if a.problem_set == 'all' else 5,
                code_language='cpp20', prompt_language='en', images=False, selection='median',
                concurrency=1, reasoning_effort='high', api_cost=None,
                cpp_image=CPP, rust_image=RUST)


def prepare_source():
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        temp = SOURCE.with_name(REVISION + '.partial-' + secrets.token_hex(4))
        subprocess.run(['git', 'init', '-q', str(temp)], check=True)
        subprocess.run(['git', '-C', str(temp), 'fetch', '--depth', '1',
                        'https://github.com/SakanaAI/ALE-Bench.git', REVISION], check=True)
        subprocess.run(['git', '-C', str(temp), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
        temp.rename(SOURCE)
    head = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain'], text=True)
    if head != REVISION or dirty:
        raise RuntimeError('ALE source cache differs from its pinned revision')


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.iterdir()
            if p.is_file() and p.name != 'checksums.json'}


def download(names):
    subprocess.run(['hf', 'download', 'SakanaAI/ALE-Bench', '--type', 'dataset',
                    '--revision', DATA_REVISION, '--local-dir', str(DATA), *names], check=True)


def prepare_data(a):
    DATA.mkdir(parents=True, exist_ok=True)
    seal = DATA / 'checksums.json'
    previous = json.loads(seal.read_text()) if seal.exists() else {}
    current = hashes()
    if any(current.get(name) != digest for name, digest in previous.items()):
        raise RuntimeError('ALE dataset cache checksum mismatch')
    download([v[0] for v in MANIFESTS.values()])
    filename, expected = MANIFESTS[a.problem_set]
    raw = (DATA / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError('ALE problem manifest checksum mismatch')
    all_ids = raw.decode().splitlines()
    if a.task and set(a.task) - set(all_ids):
        raise ValueError('Unknown problem IDs for selected set: ' + ', '.join(sorted(set(a.task) - set(all_ids))))
    ids = [i for i in all_ids if not a.task or i in a.task]
    if a.limit:
        ids = ids[:a.limit]
    names = ['schedule.csv', 'ranking.csv', *[i + '.zip' for i in ids]]
    download(names)
    current = hashes()
    if any(current.get(name) != digest for name, digest in previous.items()):
        raise RuntimeError('ALE dataset cache changed during download')
    write_json(seal, current)
    return ids, len(ids) != len(all_ids)


def image_id(name):
    return subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', name], text=True).strip()


def prepare_images(rebuild):
    for image in (CPP, RUST):
        if subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode:
            subprocess.run(['docker', 'pull', image], check=True)
    if rebuild or subprocess.run(['docker', 'image', 'inspect', IMAGE], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL).returncode:
        subprocess.run(['docker', 'build', '-f', str(HERE / 'Containerfile.ale'), '-t', IMAGE, str(HERE)], check=True)


def check_resume(old, new):
    if old['protocol'] != new['protocol'] or old['selected_ids'] != new['selected_ids']:
        raise ValueError('Resume configuration differs from the original run')
    if old.get('readiness', {}).get('props') != new.get('readiness', {}).get('props'):
        raise ValueError('Resume model properties/sampling defaults differ')
    for key in ('harness_image', 'mantic_revision', 'mantic_worktree'):
        if old[key] != new[key]:
            raise ValueError('Resume identity differs: ' + key)


def container_command(a, socket_path, run_id):
    command = ['docker', 'run', '--rm', '--init', '--network', 'host', '--name', 'mantic-ale-' + run_id,
               '--mount', f'type=bind,src={socket_path},dst=/var/run/docker.sock',
               '--mount', f'type=bind,src={HERE},dst=/mantic-bench,readonly',
               '--mount', f'type=bind,src={DATA},dst={DATA},readonly',
               '--mount', f'type=bind,src={a.out},dst={a.out}',
               '--env', 'DOCKER_HOST=unix:///var/run/docker.sock', '--env', 'MANTIC_API_KEY',
               '--env', f'ALE_BENCH_DATA={DATA}', '--env', f'ALE_BENCH_CACHE={a.out}/cache',
               '--env', f'TMPDIR={a.out}/tmp', '--env', 'PYTHONPATH=/mantic-bench',
               IMAGE, str(a.out / 'metadata.json'), run_id]
    if a.check:
        command.append('--check')
    return command


def cleanup(run_id):
    ids = subprocess.check_output(['docker', 'ps', '-aq', '--filter', 'label=mantic.ale.run=' + run_id], text=True).split()
    if ids:
        subprocess.run(['docker', 'rm', '-f', *ids], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(argv=None):
    a = arguments(argv)
    if a.dry_run:
        print(json.dumps(dict(protocol(a), selected=a.task or 'official manifest', limit=a.limit,
                              out=str(a.out), resume=bool(a.resume)), indent=2))
        return 0
    with open('/tmp/abyss-ds41-gpu.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another GPU check holds /tmp/abyss-ds41-gpu.lock') from None
        snapshot = preflight(a, os.environ.get('MANTIC_API_KEY', ''))
        snapshot['props'] = get_json(a.base_url[:-3] + '/props', os.environ.get('MANTIC_API_KEY', ''))
        endpoint = os.environ.get('DOCKER_HOST') or subprocess.check_output(
            ['docker', 'context', 'inspect', '--format', '{{.Endpoints.docker.Host}}'], text=True).strip()
        if not endpoint.startswith('unix://') or not Path(endpoint[7:]).is_socket():
            raise RuntimeError('A local Unix Docker socket is required')
        prepare_source()
        ids, subset = prepare_data(a)
        prepare_images(a.rebuild)
        # Resolve case parallelism inside the pinned environment before recording the protocol.
        cores = int(subprocess.check_output(['docker', 'run', '--rm', '--entrypoint', 'python', IMAGE,
                    '-c', 'import psutil; print(psutil.cpu_count(logical=False) or 1)'], text=True))
        a.workers = a.workers or min(8, cores)
        if a.workers > cores:
            raise ValueError('--workers exceeds physical CPU cores')
        metadata = dict(protocol=protocol(a), selected_ids=ids, subset=subset, readiness=snapshot,
                        harness_image=image_id(IMAGE), dataset_checksums=json.loads((DATA / 'checksums.json').read_text()),
                        hardware=subprocess.check_output(['lscpu'], text=True),
                        mantic_revision=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                        mantic_worktree=subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True))
        if a.resume:
            check_resume(json.loads((a.out / 'metadata.json').read_text()), metadata)
        else:
            a.out.mkdir(parents=True, exist_ok=False)
            write_json(a.out / 'metadata.json', metadata)
        for child in ('tmp', 'cache'):
            (a.out / child).mkdir(exist_ok=True)
        run_id = secrets.token_hex(8)
        command = container_command(a, Path(endpoint[7:]).resolve(), run_id)
        print(f'ALE-Bench: {len(ids)} problems, {a.samples} candidates each; results: {a.out}', flush=True)
        preflight(a, os.environ.get('MANTIC_API_KEY', ''))
        process = None
        try:
            process = subprocess.Popen(command)
            return process.wait()
        except KeyboardInterrupt:
            if process:
                subprocess.run(['docker', 'stop', '--time', '30', 'mantic-ale-' + run_id],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                process.wait()
            return 130
        finally:
            cleanup(run_id)


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print('ALE benchmark: ' + str(error), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
