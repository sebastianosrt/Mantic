"""Use only the GGUF module from Mantic's owned, pinned llama.cpp checkout."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def gguf_py() -> str:
    cands = [ENGINE / "third_party" / "llama.cpp" / "gguf-py"]
    for c in cands:
        if c and (Path(c) / "gguf").is_dir():
            return str(c)
    sys.exit("Missing third_party/llama.cpp/gguf-py; run git submodule update --init")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)
