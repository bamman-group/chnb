#!/usr/bin/env bash
# Gemini 3 Flash end-to-end MCQ. Requires:
#   gcloud auth application-default login
#   $GOOGLE_CLOUD_PROJECT exported (or pass --project)

set -euo pipefail
cd "$(dirname "$0")"

python run.py --frame-budgets 0 64 128 256 "$@"
