"""NemoChonk's direct GGUF loader and the matching DFlash2 companions."""
import hashlib
import json
import os
from pathlib import Path

from tools.source_integrity import file_hash, stamped_hash

TARGET = "NemoChonk-Nano-95B-A7B-Preview"
GGUF = TARGET + "-MXFP4_MOE.gguf"
DRAFT = "NemoChonk-Nano-95B-A7B-DFlash2"
LABEL = "MXFP4_MOE + DFlash2"
PINS = {
    GGUF: "1bd2b0e999e25293e6b724345244d6582c5276fdc8893984203432349475ef2e",
    "tekken.json": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
    "chat_template.jinja": "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093",
    "config.json": "2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045",
    "model.safetensors": "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1",
}
BINARIES = ("mantic-nemochonk", "libmantic_nemo_hip.so")


def configure(cfg, root, resolve):
    folder = Path(cfg["model_dir"])
    draft = resolve(cfg.get("nemochonk_draft_dir", str(folder.parent / DRAFT)))
    context = min(262144, cfg["max_context"])
    sessions = cfg.get("nemochonk_sessions", 4)
    if type(sessions) is not int or not 1 <= sessions <= 4:
        raise ValueError("nemochonk_sessions must be an integer from 1 to 4")
    cfg.pop("mmproj_file", None)
    cfg.update(checkpoint="nemochonk", model_name="nemochonk", draft_dir=draft, tokenizer=str(folder),
               max_context=context, nemochonk_sessions=sessions,
               dynamic_kv=True, dynamic_pool=True, context_pool=context * sessions,
               exe=str(root / "build" / BINARIES[0]), log=str(root / "logs/nemochonk.log"),
               args=["--model", str(folder / GGUF), "--drafter", draft, "--max-context", str(context),
                     "--parallel", str(sessions)],
               env=dict(CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0", OMP_PROC_BIND="close",
                        OMP_PLACES="cores", OMP_WAIT_POLICY="PASSIVE"),
               allow_shutdown=False, fit_max_tokens=True)
    cfg.setdefault("api_key", os.environ.get("MANTIC_API_KEY", ""))
    cfg["sampling"] = {**dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, max_tokens=context),
                       **(cfg.get("sampling") or {})}
    return cfg


def assets(cfg, *, binary=True, verify=True):
    paths = []
    for name, pin in PINS.items():
        key = "draft_dir" if name in ("config.json", "model.safetensors") else "model_dir"
        path = Path(cfg[key]) / name
        if not path.is_file():
            raise ValueError(f"Missing NemoChonk asset {path}")
        if verify and stamped_hash(path) != pin:
            file_hash(path, expected=pin)
        paths.append(path)
    if binary:
        folder = Path(cfg["exe"]).parent
        for name in BINARIES:
            path = folder / name
            if not path.is_file():
                raise ValueError(f"Build and install {name} first")
            if verify:
                manifest = json.loads((folder / "BUILD.json").read_text())
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != manifest.get("files", {}).get(name):
                        raise ValueError(f"Installed build identity differs for {name}")
            paths.append(path)
    return paths
