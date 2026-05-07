#!/usr/bin/env bash
# GCP preprocessing. Enumerates GCS bucket, extracts frames/clips,
# captions with Gemini in both frames-mode and video-clip-mode.
#
# Assumes:
#   gcloud auth application-default login  (Vertex access)
#   $GOOGLE_CLOUD_PROJECT set

set -euo pipefail
cd "$(dirname "$0")"

python run_gemini.py --step all "$@"
