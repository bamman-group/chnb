#!/usr/bin/env bash
# Run one benchmark question through the end-to-end model runners.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/scripts/proc_one.py" "$@"
