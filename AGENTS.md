# Repository Guidelines

## Project Structure & Module Organization

Mantic targets DS4.1 inference on RTX 3090 (`sm_86`) and Radeon 8060S (`gfx1151`). Native C++20/CUDA/HIP code lives in `src/`, with headers in `include/`. The CPU image encoder in `src/vision/` builds as `build/mantic-vision`. Python API code is in `serve/`, CLI code in `cli/`, and build and validation utilities in `tools/`. Tests live beside modules and under `tests/`. `config/` holds deployment pins; `third_party/` contains dependencies. Local weights, runtime state, and evidence belong in ignored `models/`, `runtime/`, and `artifacts/` directories. Consult `docs/IMPLEMENTATION.md` for current qualification status.

## Build, Test, and Development Commands

Run commands from the repository root:

- `git submodule update --init`: initialize both pinned llama.cpp trees in Git checkouts. The source archive includes them.
- `python3.12 -m venv .venv` then `.venv/bin/pip install -r requirements.lock`: prepare Python dependencies.
- `cp mantic.example.yaml mantic.yaml`: create local configuration when absent.
- `./tools/build.sh`: build the Release engine, HIP library and image encoder in `build-dev/` using the pinned Podman image.
- `./tools/test.sh`: run Python, HIP compatibility, and native host checks without GPU access.
- `./mantic serve --mock --port 18031`: run a mock API for development.
- `./mantic check`: inspect configured assets and runtime readiness.
- `./mantic.sh`: the model picker on a terminal screen (`cli/tui*.py`): add a folder of shards, build a new model's pack and prefill calibration (`tools/setup_model.py`), start it detached and watch its dashboard.

Install a completed build with `.venv/bin/python -m tools.install_build` only while Mantic is stopped; `build/` contains installed binaries.

## Coding Style & Naming Conventions

Match neighboring code: four-space indentation in Python and native code; two spaces in CMake. Use `snake_case` for Python functions and modules, descriptive native filenames, and existing `mantic` namespaces. Preserve local naming conventions in inherited code. No repository formatter or linter is configured; avoid broad formatting changes. Keep dependency revisions pinned.

## Testing Guidelines

Python tests use `unittest` and `test_*.py`; run focused checks with `.venv/bin/python -m unittest serve.test_server`. Native checks use CTest and typically `*_test.cpp` or `*_test.cu`; the host allowlist is `config/host-tests.json`. Cover changed behavior and failure paths; no percentage coverage threshold is configured.

Run GPU checks serially under `/tmp/abyss-ds41-gpu.lock` with serving idle. Follow `docs/QUALIFICATION.md` and current implementation notes; builds and mocks do not establish model qualification.

## Commit & Pull Request Guidelines

Use the history's imperative Conventional Commit style: `fix(validation): verify rollback binaries` or `refactor(serve): remove unused imports`. Keep changes focused. PRs should describe behavior, affected configuration, validation commands and results, and unresolved qualification limits. Link relevant issues and evidence; exclude weights, private configuration, logs, and generated artifacts.
