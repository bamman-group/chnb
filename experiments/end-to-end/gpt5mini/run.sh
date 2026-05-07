#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"
python run.py --frame-budgets 0 64 128 256 "$@"
