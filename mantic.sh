#!/usr/bin/env bash
# Pick, download or add a local model, prepare it and watch its dashboard.
# ./mantic.sh --help lists the options. ./mantic is the plain launcher.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if ! .venv/bin/python -c 'import textual' 2>/dev/null; then
  echo "mantic.sh: the screen's packages are missing; install them with: .venv/bin/pip install -r requirements.lock" >&2
  exit 1
fi
exec .venv/bin/python -m cli.tui "$@"
