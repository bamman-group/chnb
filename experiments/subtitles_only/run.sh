#!/usr/bin/env bash
# Subtitles-only paradigm: text-only MCQ over Whisper-transcribed dialog.

set -euo pipefail
cd "$(dirname "$0")"

python run.py "$@"
