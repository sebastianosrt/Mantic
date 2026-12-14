#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
for dependency in third_party/llama.cpp third_party/llama.cpp-mtmd; do
  if [[ ! -f "$dependency/CMakeLists.txt" ]]; then
    echo "Missing $dependency. Run git submodule update --init --depth 1" >&2
    exit 1
  fi
done
.venv/bin/python tools/check_hip_compat.py
.venv/bin/python -m unittest discover -s serve -p 'test_*.py' -t .
.venv/bin/python -m unittest discover -s tools -p 'test_*.py'
.venv/bin/python -m unittest discover -s tests/python -p 'test_*.py'
image=$(.venv/bin/python -c 'from tools.launch import ensure_image; print(ensure_image())')
exec podman run --rm --name mantic-host-checks --cpus 4 --memory 12g \
  -v "$PWD:$PWD" -w "$PWD" --entrypoint python "$image" -m tools.test_host
