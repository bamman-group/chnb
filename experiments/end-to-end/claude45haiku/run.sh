#!/usr/bin/env bash
# Claude Haiku 4.5 end-to-end MCQ. Needs ANTHROPIC_API_KEY

set -euo pipefail
cd "$(dirname "$0")"

# Anthropic caps a single message at 100 images, so the sweep is just
# 0 (text-only baseline) and 64 (matched cell with the open-weight VL family).
python run.py --frame-budgets 0 64 "$@"
