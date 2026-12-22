#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tools/build_mounts.sh
.venv/bin/python tools/check_hip_compat.py
.venv/bin/python -m unittest discover -s serve -p 'test_*.py' -t .
.venv/bin/python -m unittest discover -s tools -p 'test_*.py'
.venv/bin/python -m unittest discover -s tests/python -p 'test_*.py'
image=$(.venv/bin/python -c 'from tools.launch import ensure_image; print(ensure_image())')
exec podman run --rm --name mantic-host-checks --cpus 4 --memory 12g \
  "${build_mounts[@]}" -w "$PWD" --entrypoint python "$image" -m tools.test_host
