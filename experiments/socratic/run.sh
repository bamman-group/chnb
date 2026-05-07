#!/usr/bin/env bash
# Socratic paradigm MCQ evaluation. Sweeps captioner x QA backbone.

set -euo pipefail
cd "$(dirname "$0")"

# Default: every captioner present x gemini. Override both via positional flags.
python run.py "$@"
