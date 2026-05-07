#!/usr/bin/env bash
# VideoAgent-style agentic frame retrieval MCQ eval.
# Backbone handles both captioning and QA.

set -euo pipefail
cd "$(dirname "$0")"

# Default: Gemini. Override via `bash run.sh --backbone {gpt,claude,qwen3vl,glm4v}`.
python run.py "$@"
