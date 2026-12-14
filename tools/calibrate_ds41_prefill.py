#!/usr/bin/env python3
"""Build and validate identity-bound HIP row calibration; never run inference."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

CALIBRATION = "MANTIC_PREFILL_EXECUTOR_CALIBRATION"
IDENTITY_TOKEN = CALIBRATION + "_ID"
IDENTITY_FIELDS = {"engine_sha256", "hip_sha256", "model_id", "cuda_device", "cuda_driver", "hip_device", "hip_driver",
                   "kernel_contract"}
PAIR_FIELDS = {"gu_type", "down_type", "validated_rows", "hip_row_ms", "hip_expert_ms",
               "input_bytes_per_ms", "output_bytes_per_ms"}
# The (gate/up, down) expert types the Radeon lane computes (src/core/prefill.cu igpu_lane: IQ2_XXS 16, IQ2_XS 17,
# IQ3_XXS 18, IQ1_S 19, IQ1_M 29 on either side) - the only layers an observation can come from. The pinned
# GSQ-RCO builds use eight of them; other quants of the checkpoint (mantic.yaml `models:`) mix in the rest.
LANE_TYPES = (16, 17, 18, 19, 29)
PAIRS = {(gu, down) for gu in LANE_TYPES for down in LANE_TYPES}


class CalibrationMismatch(ValueError):
    """Valid calibration belongs to a different executable, device or runtime."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def kernel_contract(environment):
    """Effective environment-selected kernels in HIP rows_submit, not scheduling.

    igpu_fused::available disables fusion only for a leading '0'. Its grid
    override uses atoi and accepts positive values; all others select automatic
    geometry. The fallback rows_experts kernels have no environment switches.
    """
    fused = environment.get("MANTIC_IGPU_FUSED", "1")
    grid = environment.get("MANTIC_IGPU_FUSED_GRID", "0")
    if not isinstance(fused, str) or not isinstance(grid, str):
        raise ValueError("kernel selection environment must contain strings")
    match = re.match(r"[ \t\n\r\v\f]*([+-]?[0-9]+)", grid)
    parsed = int(match.group(1)) if match else 0
    if not -(1 << 31) <= parsed < (1 << 31):
        raise ValueError("kernel grid override exceeds native integer range")
    return canonical({"MANTIC_IGPU_FUSED": int(not fused.startswith("0")),
                      "MANTIC_IGPU_FUSED_GRID": max(0, parsed)})


def identity_id(identity):
    if set(identity) != IDENTITY_FIELDS or any(not isinstance(v, str) or not v for v in identity.values()):
        raise ValueError("incomplete calibration identity")
    for key in ("engine_sha256", "hip_sha256", "model_id"):
        if re.fullmatch("[0-9a-f]{64}", identity[key]) is None:
            raise ValueError("invalid calibration identity hash")
    contract = json.loads(identity["kernel_contract"])
    if (not isinstance(contract, dict) or set(contract) != {"MANTIC_IGPU_FUSED", "MANTIC_IGPU_FUSED_GRID"} or
            type(contract["MANTIC_IGPU_FUSED"]) is not int or contract["MANTIC_IGPU_FUSED"] not in (0, 1) or
            type(contract["MANTIC_IGPU_FUSED_GRID"]) is not int or not 0 <= contract["MANTIC_IGPU_FUSED_GRID"] < (1 << 31) or
            canonical(contract) != identity["kernel_contract"]):
        raise ValueError("invalid calibration kernel contract")
    return hashlib.sha256(canonical(identity).encode()).hexdigest()


def compatible_identity(identity):
    """Keep full measurement provenance while ignoring Linux module build IDs.

    The executable, HIP library, model, GPUs, CUDA driver, ROCm runtime and
    selected compute kernels remain binding. Linux release and amdgpu module
    versions describe the host where costs were measured, not an execution ABI.
    Unknown legacy driver formats retain exact matching.
    """
    identity_id(identity)
    result = dict(identity)
    try:
        driver = json.loads(identity["hip_driver"])
    except (ValueError, TypeError):
        return result
    if isinstance(driver, dict) and isinstance(driver.get("rocm"), str) and driver["rocm"]:
        result["hip_driver"] = canonical({k: v for k, v in driver.items()
                                          if k not in ("kernel", "srcversion", "version")})
    return result


def file_identity(path, content=False):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    result = {"path": str(path), "size": before.st_size, "mtime_ns": before.st_mtime_ns,
              "ctime_ns": before.st_ctime_ns, "device": before.st_dev, "inode": before.st_ino}
    if content:
        result["sha256"] = hash_file(path)
    after = path.stat()
    if any(getattr(after, field) != getattr(before, field)
           for field in ("st_size", "st_mtime_ns", "st_ctime_ns", "st_dev", "st_ino")):
        raise ValueError("model file changed during identity capture")
    return result


def model_identity(config, environment):
    args = config["args"]
    if args.count("--glm-pack") != 1:
        raise ValueError("calibration requires exactly one --glm-pack")
    pack = Path(args[args.index("--glm-pack") + 1]).resolve(strict=True)
    controls = [pack / name for name in ("index.txt", "native_experts.txt", "engram.txt")]
    files = {p.resolve() for p in pack.rglob("*") if p.is_file()}
    # (the vision projector beside the shards is the image encoder's, read by mantic-vision and never by the engine's
    #  prefill: putting it there must not throw the calibration away - 18 Nov 2026, the projector moved into the
    #  model folder and every start after it ran uncalibrated)
    files.update(p for p in pack.parent.glob("*.gguf") if not p.name.startswith("mmproj-"))
    # The control files name a shard by its alias in the pack's manifest (shards.txt). In a pack as converted the
    # alias is the file's own name beside the pack; in a pack built over a patch (--ablate) it is
    # overlay-N-of-M and no file of that name exists - the manifest says which file it is.
    aliases = {}
    if (pack / "shards.txt").is_file():
        try:
            from tools.shard_manifest import read_manifest
        except ImportError:
            from shard_manifest import read_manifest
        aliases = dict(read_manifest(pack))
        files.update(path.resolve() for path in aliases.values())   # every source the pack reads, the patch too
    for path in controls:
        for word in path.read_text().split():
            if word.endswith(".gguf"):
                candidate = aliases.get(word) or Path(word)
                files.add((candidate if candidate.is_absolute() else pack.parent / candidate).resolve(strict=True))
    draft = environment.get("MANTIC_DS4_DSPARK")
    if draft:
        files.add(Path(draft).resolve(strict=True))
    if not files or any(not p.is_file() for p in controls):
        raise ValueError("incomplete model pack identity")
    # Small metadata is content-hashed. Multi-hundred-GB weights use immutable
    # file identity, including ctime; never reread the model merely to launch.
    records = [file_identity(p, p.stat().st_size <= 16 * 1024 * 1024) for p in sorted(files)]
    return hashlib.sha256(canonical(records).encode()).hexdigest(), records


def probe_devices(environment):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,driver_version",
                                   "--format=csv,noheader"], text=True, env=environment, timeout=10)
    rows = list(csv.reader(io.StringIO(raw), skipinitialspace=True))
    selected = environment.get("CUDA_VISIBLE_DEVICES", "0")
    cuda = [r for r in rows if len(r) == 5 and selected in (r[0], r[1])]
    if len(cuda) != 1:
        raise ValueError("calibration requires one unambiguous CUDA device")
    amd = []
    for path in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        try:
            if (path / "vendor").read_text().strip() != "0x1002":
                continue
            fields = {k: (path / k).read_text().strip() for k in ("vendor", "device", "revision")}
            fields["pci"] = path.resolve().name
            if fields not in amd:
                amd.append(fields)
        except OSError:
            continue
    selected_hip = environment.get("HIP_VISIBLE_DEVICES", environment.get("ROCR_VISIBLE_DEVICES", "0"))
    if len(amd) != 1 or selected_hip != "0":
        raise ValueError("calibration requires one unambiguous HIP device")
    driver = {"kernel": platform.release()}
    for name in ("version", "srcversion"):
        path = Path("/sys/module/amdgpu") / name
        if path.is_file():
            driver[name] = path.read_text().strip()
    info = Path(os.environ.get("ROCM_PATH") or "/opt/rocm") / ".info"
    for path in (info / "version", info / "version-dev"):
        if path.is_file():
            driver["rocm"] = path.read_text().strip()
            break
    if not Path("/sys/module/amdgpu").exists():
        raise ValueError("HIP kernel driver identity unavailable")
    return {"cuda_device": canonical(cuda[0][:4]), "cuda_driver": cuda[0][4],
            "hip_device": canonical(amd[0]), "hip_driver": canonical(driver)}


def capture_identity(config, environment):
    exe = Path(config["exe"])
    model_id, model_files = model_identity(config, environment)
    library = Path(environment.get("MANTIC_IGPU_LIB", exe.parent / "libmantic_igpu.so"))
    if not library.is_absolute():
        library = Path(config.get("cwd", exe.parent)) / library
    identity = {"engine_sha256": hash_file(exe), "hip_sha256": hash_file(library),
                "model_id": model_id, "kernel_contract": kernel_contract(environment), **probe_devices(environment)}
    identity_id(identity)
    return identity, model_files


def positive(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("invalid calibration " + name)
    return value


def validate(artifact, identity):
    recorded = artifact.get("identity")
    if artifact.get("schema") != 1 or not isinstance(recorded, dict) or artifact.get("identity_id") != identity_id(recorded):
        raise ValueError("calibration identity/schema mismatch")
    try:
        matched = compatible_identity(recorded) == compatible_identity(identity)
    except (ValueError, TypeError):
        matched = False
    if not matched:
        raise CalibrationMismatch("calibration identity/schema mismatch")
    pairs = artifact.get("pairs")
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 64:
        raise ValueError("calibration must contain one to 64 pairs")
    seen = set()
    for row in pairs:
        if not isinstance(row, dict) or not PAIR_FIELDS <= row.keys():
            raise ValueError("incomplete calibration pair")
        pair = row["gu_type"], row["down_type"]
        if any(type(x) is not int for x in pair) or pair not in PAIRS or pair in seen:
            raise ValueError("unsupported or duplicated calibration pair")
        seen.add(pair)
        count = row["validated_rows"]
        if type(count) is not int or not 256 <= count <= 16384 or count & (count - 1):
            raise ValueError("invalid calibrated row ceiling")
        if type(row.get("samples")) is not int or row["samples"] < 2:
            raise ValueError("calibration requires independent successful observations")
        for key in ("hip_row_ms", "hip_expert_ms", "input_bytes_per_ms", "output_bytes_per_ms"):
            positive(row[key], key, zero=key == "hip_expert_ms")
    return artifact


def native_table(artifact):
    lines = ["MANTIC_PREFILL_CALIBRATION_V1 " + artifact["identity_id"]]
    for r in artifact["pairs"]:
        lines.append(" ".join(str(r[k]) for k in ("gu_type", "down_type", "validated_rows", "hip_row_ms",
                                                  "hip_expert_ms", "input_bytes_per_ms", "output_bytes_per_ms")))
    return "\n".join(lines) + "\n"


def prepare_environment(config, environment, out):
    """Only a verified JSON artifact grants a native identity token; fail closed."""
    source = environment.pop(CALIBRATION, None)
    environment.pop(IDENTITY_TOKEN, None)  # never trust a caller-supplied token
    try:
        identity, files = capture_identity(config, environment)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, {"accepted": False, "reason": str(exc), "source": source}
    observation = {"accepted": False, "reason": "no artifact supplied", "model_files": files}
    if not source:
        return identity, observation
    try:
        raw = Path(source).read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        artifact = validate(json.loads(raw), identity)
        destination = Path(out) / "executor-calibration.table"
        with destination.open("x") as stream:
            stream.write(native_table(artifact))
        table_hash = hash_file(destination)
        if hash_file(source) != source_hash:
            raise ValueError("calibration artifact changed during validation")
        exact = artifact["identity"] == identity
        observation.update(accepted=True, reason="identity matched" if exact else "compatible runtime matched (Linux version is informational)",
                           identity_match="exact" if exact else "compatible", current_identity_id=identity_id(identity),
                           source=str(Path(source).resolve()),
                           source_sha256=source_hash, identity_id=artifact["identity_id"],
                           native_table_sha256=table_hash, pairs=len(artifact["pairs"]))
        # Publish the native capability only after every validation/provenance
        # operation succeeded; failure cannot leave an enabled partial result.
        environment[CALIBRATION] = str(destination.resolve())
        environment[IDENTITY_TOKEN] = artifact["identity_id"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        environment.pop(CALIBRATION, None)
        environment.pop(IDENTITY_TOKEN, None)
        observation.update(accepted=False, reason=str(exc), source=source)
    return identity, observation


def build(result_path, profiles):
    result = json.loads(Path(result_path).read_text())
    if result.get("passed") is not True or result.get("engine_exit_code") != 0 or result.get("error"):
        raise ValueError("calibration requires a completed benchmark")
    identity = result.get("calibration_identity")
    token = identity_id(identity or {})
    environment = dict(result["config"].get("env", {}), **result["environment_overrides"])
    if identity["kernel_contract"] != kernel_contract(environment):
        raise ValueError("calibration kernel contract differs from benchmark environment")
    if not result.get("host_settings_stable"):
        raise ValueError("calibration host settings changed")
    identities = result["binary_sha256"]
    exe = result["config"]["exe"]
    library = result.get("hip_library_path", str(Path(exe).parent / "libmantic_igpu.so"))
    if identities.get(exe) != identity["engine_sha256"] or identities.get(library) != identity["hip_sha256"]:
        raise ValueError("calibration binary provenance differs")
    declared = result["environment_overrides"].get("MANTIC_PREFILL_STATS")
    if len(profiles) != 1 or not declared or Path(declared).resolve() != Path(profiles[0]).resolve():
        raise ValueError("profile is not bound to the benchmark configuration")
    path = Path(profiles[0]).resolve()
    raw = path.read_bytes()
    binding = result.get("profile_artifacts", {}).get(str(path), {})
    if (binding.get("new_before_launch") is not True or binding.get("bytes") != len(raw) or
            binding.get("sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("profile content is not bound to the completed process")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    completed = {x["request"] for x in records if x.get("kind") == "prefill" and x.get("ok") is True}
    grouped = defaultdict(list)
    seen = set()
    for row in records:
        if row.get("kind") != "executor_observation" or row.get("request") not in completed:
            continue
        key = tuple(row.get(k) for k in ("request", "device", "layer", "position"))
        if key in seen:
            raise ValueError("duplicate calibration observation")
        seen.add(key)
        pair = row.get("gu_type"), row.get("down_type")
        if pair not in PAIRS or row.get("success") is not True or row.get("budget_miss") is not False or row.get("severe_stall") is not False:
            continue
        count = row.get("rows")
        if type(count) is not int or not 256 <= count <= 16384:
            continue
        try:
            job = positive(row.get("job_ms"), "job_ms")
            input_rate = positive(row.get("input_bytes"), "input bytes") / positive(row.get("input_dma_ms"), "input DMA time")
            output_rate = positive(row.get("output_bytes"), "output bytes") / positive(row.get("output_dma_ms"), "output DMA time")
        except ValueError:
            continue
        grouped[pair].append((count, job / count, input_rate, output_rate, key))
    pairs = []
    for pair, rows in sorted(grouped.items()):
        if len(rows) < 2:
            continue
        # Two observations must actually cover the admitted size. A large
        # isolated sample cannot qualify a ceiling reached only once.
        second = sorted((r[0] for r in rows), reverse=True)[1]
        ceiling = 1 << (second.bit_length() - 1)
        qualifying = [r for r in rows if r[0] >= ceiling]
        pairs.append({"gu_type": pair[0], "down_type": pair[1], "validated_rows": ceiling,
                      "hip_row_ms": max(r[1] for r in qualifying) * 1.10, "hip_expert_ms": 0.0,
                      "input_bytes_per_ms": min(r[2] for r in qualifying) / 1.10,
                      "output_bytes_per_ms": min(r[3] for r in qualifying) / 1.10,
                      "samples": len(qualifying), "observations": [list(r[4]) for r in qualifying]})
    artifact = {"schema": 1, "identity": identity, "identity_id": token, "pairs": pairs,
                "provenance": {"result": str(Path(result_path).resolve()), "result_sha256": hash_file(result_path),
                               "profiles": {str(Path(p).resolve()): hash_file(p) for p in profiles}},
                "cost_method": "upper observed worker wall time per row plus 10%; lower DMA rates minus 10%; no setup subtraction from request timing"}
    return validate(artifact, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        artifact = build(args.result, args.profile)
        with args.out.open("x") as stream:
            stream.write(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"pairs": len(artifact["pairs"]), "identity_id": artifact["identity_id"]}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("calibration failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
