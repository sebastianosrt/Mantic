"""Podman deployment with a shared GPU lock and no implicit service interruption."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

from mantic_config import ROOT, validate_assets, write_effective

GPU_LOCK = Path("/tmp/abyss-ds41-gpu.lock")


def capture(argv):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip() or result.stdout.strip() or f"{argv[0]} failed"
        )
    return result.stdout


def runtime_lock():
    return json.loads((ROOT / "config/runtime.lock.yaml").read_text())


def recipe_id():
    digest = hashlib.sha256((ROOT / "config/runtime.lock.yaml").read_bytes())
    digest.update((ROOT / "containers/Containerfile").read_bytes())
    return digest.hexdigest()


def image():
    # A local rebuild is valid only for this exact recipe and release pin.
    try:
        local = json.loads((ROOT / "runtime/image.json").read_text())
        ref = local["image"]
        if local["recipe"] == recipe_id() and isinstance(ref, str) and ref.startswith("sha256:") and len(ref) == 71:
            bytes.fromhex(ref[7:])
            return ref
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return runtime_lock()["image"]


def image_exists(ref):
    # `podman image exists` answers 1, silently, for a missing image; anything else is a Podman failure.
    result = subprocess.run(
        ["podman", "image", "exists", ref], text=True, capture_output=True, timeout=20
    )
    if result.returncode in (0, 1):
        return result.returncode == 0
    raise RuntimeError(
        result.stderr.strip() or f"podman image exists failed (exit {result.returncode})"
    )


def ensure_image():
    """Reuse the pinned image or a local rebuild without editing the release lock."""
    (ROOT / "runtime").mkdir(exist_ok=True)
    with (ROOT / "runtime/image.lock").open("a") as lock:
        # A second start waits here for the first one's build, then finds the image.
        fcntl.flock(lock, fcntl.LOCK_EX)
        pinned = runtime_lock()
        ref = image()
        if image_exists(ref):
            return ref
        identity = recipe_id()
        recipe = ROOT / "containers/Containerfile"
        print(
            f"mantic: runtime image {ref} is not in local storage; "
            f"building {recipe.relative_to(ROOT)} as {pinned['tag']}",
            file=sys.stderr,
            flush=True,
        )
        with tempfile.TemporaryDirectory() as scratch:
            context = Path(scratch) / "context"
            context.mkdir()
            iidfile = Path(scratch) / "iid"
            # The recipe copies nothing in, so an empty context keeps models/ and the build trees out of it.
            result = subprocess.run(
                ["podman", "build", "--file", str(recipe), "--tag", pinned["tag"],
                 "--iidfile", str(iidfile), str(context)],
                stdout=sys.stderr,
            )
            if result.returncode:
                raise RuntimeError(
                    f"podman build of {recipe.relative_to(ROOT)} failed (exit {result.returncode})"
                )
            built = iidfile.read_text().strip()
        record = ROOT / "runtime/image.json"
        temporary = record.with_suffix(".tmp")
        temporary.write_text(json.dumps({"image": built, "recipe": identity}) + "\n")
        temporary.replace(record)
        print(f"mantic: built {built}, recorded in runtime/image.json", file=sys.stderr, flush=True)
        return built


def check(cfg, *, need_image=True):
    errors = []
    try:
        validate_assets(cfg)
    except (OSError, ValueError) as e:
        errors.append(str(e))
    try:
        gpu = capture(
            ["nvidia-smi", "--query-gpu=name,pci.bus_id", "--format=csv,noheader"]
        ).strip()
        if "RTX 3090" not in gpu:
            errors.append("The configured RTX 3090 is unavailable")
    except (OSError, RuntimeError) as e:
        gpu = None
        errors.append(str(e))
    if not Path("/dev/kfd").exists():
        errors.append("HIP /dev/kfd is unavailable")
    from serve.server import amd_gpu_nodes, sampling_defaults_from_config

    if cfg.get("checkpoint") == "nemochonk":
        try:
            sampling_defaults_from_config(cfg)
        except SystemExit as exc:
            errors.append(str(exc))

    draft = {}
    if not errors and cfg.get("checkpoint") == "nemochonk":
        from tools.nemo_calibration import resolve
        draft = resolve(cfg, ROOT)
    nodes = amd_gpu_nodes()
    if not any(node.get("arch") == "gfx1151" for node in nodes):
        errors.append("The required gfx1151 Radeon 8060S is unavailable")
    if need_image:
        try:
            if not image_exists(image()):
                errors.append(
                    f"Runtime image {image()} is not in local storage; "
                    "`mantic serve` builds it from containers/Containerfile"
                )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            errors.append(str(e))
    return {
        "ready": not errors,
        **draft,
        "variant": cfg["variant"],
        "checkpoint": cfg.get("model", "base"),
        "engram": None if cfg.get("checkpoint") == "nemochonk" else cfg.get("engram", "iq4_nl"),
        **({"engram_format": cfg["engram_format"]} if cfg.get("layout_1214") else {}),
        "model": cfg["model_name"],
        "context": cfg["max_context"],
        **({"sessions": cfg["nemochonk_sessions"], "precision": cfg.get("precision", "bf16")} if cfg.get("checkpoint") == "nemochonk" else {}),
        "context_pool": cfg.get("context_pool", cfg["max_context"]),
        "dynamic_pool": cfg.get("dynamic_pool", True),
        "dynamic_kv": cfg.get("dynamic_kv", True),
        "images": bool(cfg.get("mmproj_file")),
        "gpu": gpu,
        "errors": errors,
    }


def command(cfg, config):
    spec = json.loads(capture(["nvidia-ctk", "cdi", "generate", "--format=json"]))
    memory = f"{cfg.get('container_memory_gb', 114)}g"   # (mantic.yaml: container_memory_gb)
    cmd = [
        "podman",
        "run",
        "--rm",
        "--name",
        "mantic",
        "--label",
        "local.ds41.engine=mantic",
        "--label",
        f"local.ds41.variant={cfg['variant']}",
        "--label",
        f"local.ds41.checkpoint={cfg.get('model', 'base')}",
        "--label",
        f"local.ds41.engram={cfg.get('engram', 'iq4_nl')}",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--group-add",
        "keep-groups",
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri",
        "--security-opt",
        "seccomp=unconfined",
        "--security-opt",
        "label=disable",
        "--ipc",
        "host",
        "--network",
        "host",
        "-v",
        f"{ROOT}:{ROOT}",
        "-w",
        str(ROOT),
        "-e",
        "LD_LIBRARY_PATH=/mantic-driver:/opt/rocm/lib:/usr/local/cuda/lib64",
    ]
    # Custom directories configured outside the checkout also need to be visible.
    external = {Path(cfg[k]).resolve() for k in ("model_dir", "draft_dir")}
    # every folder the pack reads a shard from (--small: the Engram file in the base model's folder)
    from tools.shard_manifest import read_manifest
    if cfg.get("checkpoint") != "nemochonk":
        external |= {source.resolve().parent for _, source in read_manifest(cfg["args"][1])}
    if cfg["variant"] == "ablate":
        external.add(Path(cfg["overlay_file"]).resolve().parent)
    if cfg.get("mmproj_file"):   # (the vision encoder's projector: serve/vision.py)
        external.add(Path(cfg["mmproj_file"]).resolve().parent)
    if cfg.get('env', {}).get('MANTIC_EXECUTION_PACK'):
        external.add(Path(cfg['env']['MANTIC_EXECUTION_PACK']).resolve().parent)
    for p in sorted(external):
        if not p.is_relative_to(ROOT) and not any(p != q and p.is_relative_to(q) for q in external):
            cmd += ["-v", f"{p}:{p}:ro"]
    edits = [
        spec.get("containerEdits", {}),
        next(d["containerEdits"] for d in spec["devices"] if d["name"] == "all"),
    ]
    for edit in edits:
        for dev in edit.get("deviceNodes", []):
            if dev["path"].startswith("/dev/nvidia"):
                cmd += ["--device", dev["path"]]
        for mount in edit.get("mounts", []):
            name = Path(mount["containerPath"]).name
            if (
                name.startswith(("libcuda.", "libnvidia-", "libcudadebugger."))
                and ".so" in name
            ):
                cmd += ["-v", f"{mount['hostPath']}:/mantic-driver/{name}:ro"]
            elif name == "nvidia-smi":
                cmd += ["-v", f"{mount['hostPath']}:/usr/bin/nvidia-smi:ro"]
    cmd += [
        "--entrypoint",
        "bash",
        image(),
        "-c",
        'ldconfig -n /mantic-driver; exec "$@"',
        "--",
        "python",
        "-m",
        "serve.server",
        "--engine",
        "mantic",
        "--config",
        str(config),
        "--host",
        cfg["host"],
        "--port",
        str(cfg["port"]),
    ]
    return cmd


def tool_command(cfg, name, argv):
    """The service's container - the same image, devices, mounts and memory limit - under another name and running
    another program: a measurement that has to see the engine as the service runs it (tools/setup_model.py)."""
    cmd = command(cfg, "")
    cmd[cmd.index("--name") + 1] = name
    return cmd[: cmd.index("--") + 1] + [str(x) for x in argv]


def wait_ready(cfg, name="mantic", service="mantic"):
    deadline = time.monotonic() + cfg.get("engine_ready_s", 900)
    while time.monotonic() < deadline:
        if subprocess.run(
            ["podman", "container", "exists", name], capture_output=True
        ).returncode:
            raise RuntimeError(f"{name} exited during startup; inspect its engine log")
        try:
            with urllib.request.urlopen(
                f"http://{cfg['host']}:{cfg['port']}/health", timeout=3
            ) as response:
                health = json.load(response)
            if health.get("status") == "ok":
                expected = {
                    "model": cfg["model_name"],
                    "service": service,
                    "max_context": cfg["max_context"],
                }
                if any(health.get(k) != v for k, v in expected.items()):
                    raise RuntimeError(
                        f"Unexpected service identity on port {cfg['port']}"
                    )
                print(json.dumps({"ready": True, **expected}), flush=True)
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError(f"{name} did not become ready before the startup deadline")


def run_foreground(cmd, *, cwd=None):
    """Forward one stop signal and wait for cleanup before releasing the GPU lock."""
    proc = None
    interrupted = None

    def forward(signum, frame):
        nonlocal interrupted
        if interrupted is not None:
            return
        interrupted = signum
        if proc is not None:
            proc.send_signal(signum)

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        # The terminal signals this launcher; it forwards to the server or Podman's
        # signal proxy. A second Ctrl+C must not kill the proxy during engine cleanup.
        proc = subprocess.Popen(cmd, cwd=cwd, start_new_session=True)
        if interrupted is not None:
            proc.send_signal(interrupted)
        result = proc.wait()
        return 128 + interrupted if interrupted is not None else (128 - result if result < 0 else result)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def launch(cfg, *, mock=False, detach=False, dry_run=False, wait=True):
    if mock:
        cmd = [
            sys.executable,
            "-m",
            "serve.server",
            "--engine",
            "mock",
            "--port",
            str(cfg["port"]),
            "--host",
            cfg["host"],
        ]
        if dry_run:
            print(json.dumps(cmd))
            return 0
        if cfg.get("checkpoint") == "nemochonk":
            # Use the selected Tekken model without touching a running
            # worker's effective configuration or allocating a GPU.
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as config:
                json.dump(cfg, config)
                config.flush()
                return run_foreground([*cmd, "--config", config.name], cwd=ROOT)
        return run_foreground(cmd, cwd=ROOT)
    if dry_run:
        shown = dict(cfg, api_key="[set]" if cfg.get("api_key") else "")
        print(json.dumps({"config": shown, "image": image()}, indent=2))
        return 0
    # Everything but the image first, so a missing model or GPU is reported before a long build.
    report = check(cfg, need_image=False)
    if not report["ready"]:
        raise RuntimeError("\n".join(report["errors"]))
    ensure_image()
    (ROOT / "runtime").mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    GPU_LOCK.touch(exist_ok=True)
    with (
        GPU_LOCK.open("r") as gpu_lock,
        (ROOT / "runtime/start.lock").open("a") as lock,
    ):
        for f in (gpu_lock, lock):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another GPU operation or startup owns the lock"
                ) from None
        # Do not stop a working service or steal its VRAM. Cutover is explicit qualification work.
        pids = capture(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        ).strip()
        if pids:
            raise RuntimeError(
                "GPU is owned by an existing compute process; existing service was left running"
            )
        if cfg.get("checkpoint") == "nemochonk":
            from tools.nemo_calibration import resolve, select
            result = resolve(cfg, ROOT, calibrate=True)
            cfg = select(cfg, result["drafter"])
            validate_assets(cfg)
        effective = write_effective(cfg)
        cmd = command(cfg, effective)
        if detach:
            cmd.insert(2, "--detach")
            subprocess.run(cmd, check=True)
            if wait:   # (--no-wait: the caller watches the load itself - ./mantic.sh's screen, GET /health)
                wait_ready(cfg)
            return 0
        return run_foreground(cmd)
