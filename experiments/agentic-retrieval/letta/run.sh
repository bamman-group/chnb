#!/usr/bin/env bash
# Letta text-retrieval MCQ evaluation.
#
# Prereqs (one-time, on the server running this):
#   pip install letta letta-client
#   letta server &                      # or run in a second tmux pane
#   # For local backbones, serve the LLM via vLLM first:
#   #   vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8001
#   # and export LETTA_LOCAL_LLM_URL=http://localhost:8001/v1
#
# Env:
#   OPENAI_API_KEY       —- used for embeddings (always)
#   ANTHROPIC_API_KEY    -- only if --backbone claude
#   GOOGLE_CLOUD_PROJECT —- Gemini only

set -euo pipefail
cd "$(dirname "$0")"

python run.py "$@"
