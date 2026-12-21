"""NemoChonk's direct GGUF and consolidated shard loaders and the matching draft companions."""
import hashlib
import json
import os
from pathlib import Path

from tools.source_integrity import file_hash, stamped_hash

TARGET = "NemoChonk-Nano-95B-A7B-Preview"
GGUF = TARGET + "-MXFP4_MOE.gguf"
DERISKED = TARGET + "-Derisked"
DERISKED_ID = "nemochonk-derisked"
DERISKED_LABEL = "Derisked MXFP4 + DMTP-5"
INDEX = "consolidated.safetensors.index.json"
SHARDS = tuple(f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5))
FIRST_SHARD_BYTES = 19_998_636_866
TEMPLATE = Path(__file__).resolve().parents[1] / "serve/nemochonk-chat_template.jinja"
DRAFT = "NemoChonk-Nano-95B-A7B-DFlash2"
DMTP = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
DMTP_ID = "nemochonk-dmtp5"
DMTP_FOLDER = TARGET + "-Strata"
DMTP_HASH = "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"
PREVIEW_LABEL = "MXFP4_MOE"
PREVIEW_TARGET = {
    GGUF: "1bd2b0e999e25293e6b724345244d6582c5276fdc8893984203432349475ef2e",
    "tekken.json": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
    "chat_template.jinja": "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093",
}
DFLASH_PINS = {
    "config.json": "2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045",
    "model.safetensors": "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1",
}
DERISKED_TARGET = {
    SHARDS[0]: "2cdd02a14459a1b427e886fc635aec8c9e69fcd55b5ee6d911cd4db37ec35c06",
    SHARDS[1]: "188702b2526cc519b4fde186a3670981a93ac819475f285de4adf925faf52cc4",
    SHARDS[2]: "e5730c437df733ee15e025b5a0f4edfa4c066044b5dcb37469dc212f9aa38c34",
    SHARDS[3]: "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    INDEX: "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    "params.json": "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
    **{key: pin for key, pin in PREVIEW_TARGET.items() if key != GGUF},
}
PINS = {**PREVIEW_TARGET, **DFLASH_PINS}
DERISKED_PINS = {**DERISKED_TARGET, DMTP: DMTP_HASH}
BINARIES = ("mantic-nemochonk", "libmantic_nemo_hip.so")


def is_derisked(folder):
    # The unmodified upstream release shares the index, params and tokenizer.
    # A renamed folder needs the Derisked shard layout. Startup pins all bytes.
    if folder.name == DERISKED:
        return True
    first = folder / SHARDS[0]
    return (folder / INDEX).is_file() and first.is_file() and first.stat().st_size == FIRST_SHARD_BYTES


def targets(folder):
    return [folder / name for name in (SHARDS if is_derisked(folder) else (GGUF,))]


def dmtp_folder(cfg):
    """Use one location for both models, including custom target registrations."""
    if "nemochonk_dmtp_dir" in cfg:
        return Path(cfg["nemochonk_dmtp_dir"])
    default = Path(cfg.get("base_model_dir", cfg["model_dir"])).parent / DMTP_FOLDER
    if not (default / DMTP).is_file():
        # Honor an existing companion beside an externally registered target.
        for value in cfg.get("models", {}).values():
            target = Path(value)
            sibling = target.parent / DMTP_FOLDER
            if (sibling / DMTP).is_file() and ((target / GGUF).is_file() or is_derisked(target)):
                return sibling
    return default


def pins(cfg):
    if cfg.get("nemochonk_derisked"):
        return DERISKED_PINS
    if cfg.get("nemo_drafter") == "dmtp5":
        return {**PREVIEW_TARGET, DMTP: DMTP_HASH}
    return PINS


def label(cfg):
    if cfg.get("nemochonk_derisked"):
        return DERISKED_LABEL
    draft = "DMTP-5" if cfg["nemo_drafter"] == "dmtp5" else "DFlash2"
    return f"{PREVIEW_LABEL} + {draft}"


def select(cfg, draft):
    """Set the native argument and the Podman mount together."""
    if draft not in ("dmtp5", "dflash2") or (draft == "dflash2" and cfg.get("nemochonk_derisked")):
        raise ValueError("Unsupported NemoChonk drafter")
    args = list(cfg["args"])
    if draft == "dmtp5":
        folder = dmtp_folder(cfg)
        path = folder / DMTP
    else:
        folder = path = Path(cfg["nemochonk_draft_dir"])
    args[args.index("--drafter") + 1] = str(path)
    return dict(cfg, draft_dir=str(folder), args=args, nemo_drafter=draft)


def benchmark_drafters(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dmtp", dest="drafter", action="store_const", const="dmtp5",
                       help="require the pinned DMTP-5 drafter")
    group.add_argument("--dflash2", dest="drafter", action="store_const", const="dflash2",
                       help="use the legacy Preview DFlash2 drafter")


def configure(cfg, root, resolve, *, quantize=False):
    folder = Path(cfg["model_dir"])
    draft = resolve(cfg.get("nemochonk_draft_dir", str(folder.parent / DRAFT)))
    context = min(262144, cfg["max_context"])
    sessions = cfg.get("nemochonk_sessions", 4)
    if type(sessions) is not int or not 1 <= sessions <= 4:
        raise ValueError("nemochonk_sessions must be an integer from 1 to 4")
    staged = cfg.get("nemochonk_staged", False)
    if type(staged) is not bool:
        raise ValueError("nemochonk_staged must be true or false")
    build = root / ("build-dev/src/nemochonk" if staged else "build")
    cfg.pop("mmproj_file", None)
    raw = is_derisked(folder)
    name = DERISKED_ID if raw else "nemochonk"
    cfg.update(checkpoint="nemochonk", model_name=name, nemochonk_draft_dir=draft, tokenizer=str(folder),
               nemochonk_derisked=raw, nemo_template=str(TEMPLATE if raw else folder / "chat_template.jinja"),
               max_context=context, nemochonk_sessions=sessions,
               dynamic_kv=True, dynamic_pool=True, context_pool=context * sessions,
               exe=str(build / BINARIES[0]), log=str(root / "logs" / f"{name}.log"),
               args=["--model", str(folder if raw else folder / GGUF), "--drafter", draft, "--max-context", str(context),
                     "--parallel", str(sessions)],
               env=dict(CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0", OMP_PROC_BIND="close",
                        OMP_PLACES="cores", OMP_WAIT_POLICY="PASSIVE"),
               allow_shutdown=False, fit_max_tokens=True)
    cfg["precision"] = "s8_k" if quantize else "bf16"
    if quantize:
        cfg["args"].append("--quantize")
    cfg.setdefault("api_key", os.environ.get("MANTIC_API_KEY", ""))
    cfg["sampling"] = {**dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, max_tokens=context),
                       **(cfg.get("sampling") or {})}
    use_dmtp = raw or (dmtp_folder(cfg) / DMTP).is_file()
    return select(cfg, "dmtp5" if use_dmtp else "dflash2")


def verify_template():
    if hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() != DERISKED_TARGET["chat_template.jinja"]:
        raise ValueError(f"Unexpected NemoChonk template SHA-256 for {TEMPLATE}")


def assets(cfg, *, binary=True, verify=True):
    paths = []
    for name, pin in pins(cfg).items():
        key = "draft_dir" if name in ("config.json", "model.safetensors", DMTP) else "model_dir"
        bundled = name == "chat_template.jinja" and cfg.get("nemochonk_derisked")
        path = TEMPLATE if bundled else Path(cfg[key]) / name
        if not path.is_file():
            hint = ""
            if name in (*DFLASH_PINS, DMTP):
                hint = f". Download DMTP-5 with .venv/bin/python -m tools.restore_assets --model {DMTP_ID}"
            raise ValueError(f"Missing NemoChonk asset {path}{hint}")
        if verify and bundled:
            verify_template()
        elif verify and stamped_hash(path) != pin:
            file_hash(path, expected=pin)
        paths.append(path)
    if binary:
        folder = Path(cfg["exe"]).parent
        for name in BINARIES:
            path = folder / name
            if not path.is_file():
                if cfg.get("nemochonk_staged"):
                    raise ValueError(f"Missing staged {name}. Build the mantic-nemochonk target first")
                raise ValueError(f"Build and install {name} first")
            if verify:
                manifest = json.loads((folder / "BUILD.json").read_text())
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != manifest.get("files", {}).get(name):
                        raise ValueError(f"NemoChonk build identity differs for {name}")
            paths.append(path)
    return paths
