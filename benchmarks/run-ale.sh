#!/usr/bin/env bash
set -euo pipefail
exec python3 "$(dirname -- "$(readlink -f -- "$0")")/run_ale.py" "$@"
