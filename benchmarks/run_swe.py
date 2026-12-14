"""SWE-bench Pro V2 HARD-51 against an existing, idle Mantic API."""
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
REVISION = "66f92766bba642462d4bbe5479e83f91f9211862"
IDS_SHA256 = "6e35e84708a26443e1746ae928940555a3188654c90f3a2eb691f4f699482bd1"
REPOSITORY = "https://github.com/scaleapi/SWE-bench_Pro-os.git"
CACHE = ROOT / "runtime/swe"
SOURCE = CACHE / REVISION
IMAGE = "localhost/mantic-swe:harbor-0.25.0"
KEY_ENV = "SWE_API_KEY"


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
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--task", action="append", help="exact HARD-51 ID; repeatable")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--relay-host", help="Docker-reachable host IPv4 address; auto-detected by default")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="print protocol without network or side effects")
    modes.add_argument("--check", action="store_true", help="check data, agent and sandbox network; no inference")
    modes.add_argument("--smoke", action="store_true", help="first selected hard task, one attempt")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    args.base_url = args.base_url.rstrip("/")
    url = urllib.parse.urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.path != "/v1"
            or url.query or url.fragment or url.username or url.password):
        parser.error("--base-url must be http(s)://HOST:PORT/v1 without credentials/query")
    if args.smoke:
        args.limit = 1
    args.out = (args.out or ROOT / "artifacts/swe" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())).resolve()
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


def select_tasks(source, args):
    data = (source / "v2/hard51_ids.txt").read_bytes()
    if hashlib.sha256(data).hexdigest() != IDS_SHA256:
        raise RuntimeError("HARD-51 manifest checksum mismatch")
    ids = data.decode().splitlines()
    if len(ids) != 51 or len(set(ids)) != 51:
        raise RuntimeError("HARD-51 manifest must contain 51 unique IDs")
    if args.task:
        unknown = set(args.task) - set(ids)
        if unknown:
            raise RuntimeError("Not HARD-51 task IDs: " + ", ".join(sorted(unknown)))
        ids = [task for task in ids if task in args.task]
    if args.limit:
        ids = ids[:args.limit]
    for task in ids:
        if not (source / "v2/tasks" / task / "task.toml").is_file():
            raise RuntimeError("Missing hard task: " + task)
    return ids


def prepare_source():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        temporary = CACHE / (REVISION + ".partial-" + secrets.token_hex(4))
        try:
            subprocess.run(["git", "init", "-q", str(temporary)], check=True)
            subprocess.run(["git", "-C", str(temporary), "fetch", "--depth", "1", REPOSITORY, REVISION], check=True)
            subprocess.run(["git", "-C", str(temporary), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
            temporary.rename(SOURCE)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True):
        raise RuntimeError("Benchmark source cache has changed; remove or relocate it before retrying")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=SOURCE / "v2", check=True)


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


def job_config(args, ids, relay, phase):
    agent = {"import_path": "swe_agents:ReferenceMiniSwe", "model_name": "openai/" + args.model,
             "base_url": relay, "model_api_format": "openai_chat_completions",
             "model_api_key_name": KEY_ENV,
             "extra_allowed_hosts": [urllib.parse.urlsplit(relay).hostname],
             "kwargs": {"version": "2.4.6", "reasoning_effort": "high", "max_tokens": args.output_tokens,
                        "cost_limit": "0", "config_file": str(SOURCE / "v2/tooling/configs/mini_toolcall.yaml")}}
    if phase == "probe":
        agent = {"import_path": "swe_agents:SandboxProbe", "extra_allowed_hosts": [urllib.parse.urlsplit(relay).hostname],
                 "kwargs": {"relay_url": relay}}
    elif phase == "regrade":
        agent = {"import_path": "swe_agents:StrictPatchReplay", "model_name": "replay",
                 "kwargs": {"source_job": str(args.out / "generation")}}
    return {"job_name": phase, "jobs_dir": str(args.out), "n_attempts": 1, "n_concurrent_trials": 1,
            "retry": {"max_retries": 2}, "environment": {"type": "docker"},
            "verifier": {"disable": phase == "probe"},
            "datasets": [{"path": str(SOURCE / "v2/tasks"), "task_names": ids[:1] if phase == "probe" else ids}],
            "agents": [agent]}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def validate_results(directory, ids, capture=False, probe=False):
    # Rewards alone do not establish a valid trial: infrastructure failures can have rewards too.
    job = json.loads((directory / "result.json").read_text())
    trials = [json.loads(p.read_text()) for p in directory.glob("*/result.json")]
    names = [t["task_name"].split("/")[-1] for t in trials]
    if len(names) != len(ids) or set(names) != set(ids) or job["n_total_trials"] != len(ids):
        raise RuntimeError("Incomplete/duplicate/unexpected trials in " + str(directory))
    rewards = []
    for trial in trials:
        if not trial.get("finished_at"):
            raise RuntimeError("Unfinished trial: " + trial["trial_name"])
        errors = [trial.get("exception_info")] + [s.get("exception_info") for s in trial.get("step_results") or []]
        # Agent timeouts are legitimate outcomes if a patch was captured. All other errors fail closed.
        if any(e and (not capture or e["exception_type"] != "AgentTimeoutError") for e in errors):
            raise RuntimeError("Infrastructure/agent error in " + trial["trial_name"])
        trial_dir = directory / trial["trial_name"]
        if probe:
            if not (trial_dir / "agent/network-ok.json").exists() or any(errors):
                raise RuntimeError("Sandbox network probe failed")
            continue
        if capture and not (trial_dir / "agent/model.patch").is_file():
            raise RuntimeError("Missing patch capture: " + trial["trial_name"])
        reward = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if reward not in (0, 1):
            raise RuntimeError("Missing/invalid verifier reward: " + trial["trial_name"])
        rewards.append(reward)
    stats = job["stats"]
    if any(stats.get("n_" + state + "_trials", 0) for state in ("pending", "running", "cancelled")):
        raise RuntimeError("Job has incomplete trials")
    return {"resolved": int(sum(rewards)), "total": len(ids), "pass_at_1": sum(rewards) / len(ids)}


def container_command(args, socket_path):
    return ["docker", "run", "--rm", "--init", "--name", "mantic-swe-" + secrets.token_hex(4),
            "--mount", f"type=bind,src={socket_path},dst=/var/run/docker.sock",
            "--mount", f"type=bind,src={args.out},dst={args.out}",
            "--mount", f"type=bind,src={SOURCE},dst={SOURCE},readonly",
            "--mount", f"type=bind,src={HERE},dst=/mantic-bench,readonly",
            "--workdir", str(args.out), "--env", "DOCKER_HOST=unix:///var/run/docker.sock",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", KEY_ENV,
            "--env", "PYTHONPATH=/mantic-bench:" + str(SOURCE / "v2/tooling"), IMAGE]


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


def main(argv=None):
    args = arguments(argv)
    if args.dry_run:
        print(json.dumps({"benchmark": "SWE-bench Pro V2 HARD-51", "revision": REVISION,
                          "selection": args.task or "official hard51_ids.txt (51 tasks)", "limit": args.limit,
                          "attempts": 1, "concurrency": 1, "agent": "LockedMiniSwe / mini-swe-agent 2.4.6",
                          "base_url": args.base_url, "model": args.model, "reasoning_effort": "high",
                          "output_tokens": args.output_tokens, "task_budget_sec": 3000,
                          "phases": ["probe", "generation", "regrade"], "out": str(args.out)}, indent=2))
        return 0
    with open("/tmp/abyss-ds41-gpu.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another GPU check holds /tmp/abyss-ds41-gpu.lock") from None
        key = os.environ.get("MANTIC_API_KEY", "")
        snapshot = preflight(args, key)
        prepare_source()
        ids = select_tasks(SOURCE, args)
        endpoint = os.environ.get("DOCKER_HOST") or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True).strip()
        if not endpoint.startswith("unix://"):
            raise RuntimeError("A local Unix Docker socket is required")
        socket_path = Path(endpoint[7:]).resolve()
        if not socket_path.is_socket():
            raise RuntimeError("Docker socket unavailable: " + str(socket_path))
        subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL)
        if args.rebuild or subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            subprocess.run(["docker", "build", "-f", str(HERE / "Containerfile.swe"), "-t", IMAGE, str(HERE)], check=True)
        args.out.mkdir(parents=True, exist_ok=False)
        snapshot.update(base_url=args.base_url, benchmark_revision=REVISION, selected_ids=ids,
                        model=args.model, mini_swe_version="2.4.6", subset=len(ids) != 51,
                        harness_image=subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], text=True).strip(),
                        mantic_revision=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                        mantic_worktree=subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True))
        write_json(args.out / "metadata.json", snapshot)
        token = secrets.token_urlsafe(32)
        env = dict(os.environ, SWE_API_KEY=token)
        with api_relay(args.base_url, args.relay_host or relay_address(), token, key) as relay:
            command = container_command(args, socket_path)
            for phase in ("probe", "generation", "regrade"):
                if phase == "generation":
                    preflight(args, key)
                config_path = args.out / (phase + ".json")
                write_json(config_path, job_config(args, ids, relay, phase))
                count = 1 if phase == "probe" else len(ids)
                print(f"SWE-bench Pro V2 HARD: {phase}, {count} task(s), serial; results: {args.out}", flush=True)
                run_job(command, config_path, env)
                scores = validate_results(args.out / phase, ids[:1] if phase == "probe" else ids,
                                          capture=phase == "generation", probe=phase == "probe")
                if phase == "probe" and args.check:
                    # Resolve the actual reference agent's config and model connection without inference.
                    config_path = args.out / "generation.json"
                    write_json(config_path, job_config(args, ids, relay, "generation"))
                    check = command[:-1] + ["--entrypoint", "python", IMAGE, "-c",
                        "import json; from harbor.models.job.config import JobConfig; "
                        "from harbor.agents.factory import AgentFactory; "
                        "from pathlib import Path; c=JobConfig.model_validate(json.load(open('generation.json'))); "
                        "a=AgentFactory.create_agent_from_config(c.agents[0],logs_dir=Path('compatibility')); "
                        "print(a.name(),a.model_connection.model_api_format)"]
                    subprocess.run(check, env=env, check=True)
                    print("Checks passed; no model generation. Evidence: " + str(args.out))
                    return 0
                if phase != "probe":
                    write_json(args.out / (phase + "-score.json"), scores)
                    snapshot["task_images"] = {
                        task: subprocess.check_output([
                            "docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}",
                            "ghcr.io/scaleapi/swe-bench_pro-v2:" + task], text=True).strip()
                        for task in ids}
                    write_json(args.out / "metadata.json", snapshot)
            scores.update(benchmark="SWE-bench Pro V2 HARD-51", subset=len(ids) != 51,
                          authoritative=True, selected_ids=ids)
            write_json(args.out / "summary.json", scores)
            print(f"Clean regrade{' (subset)' if len(ids) != 51 else ''}: {scores['resolved']}/{scores['total']}, pass@1={scores['pass_at_1']:.2%}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print("SWE benchmark: " + str(error), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
