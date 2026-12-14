#!/usr/bin/env bash
# Pick the model Mantic serves (or add a folder of shards as one), set up what it still needs - its pack, its prefill
# calibration - start it, and watch its dashboard. ./mantic.sh --help lists the options; ./mantic is the plain launcher.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if ! .venv/bin/python -c 'import textual' 2>/dev/null; then
  echo "mantic.sh: the screen's packages are missing; install them with: .venv/bin/pip install -r requirements.lock" >&2
  exit 1
fi
exec .venv/bin/python -m cli.tui "$@"
