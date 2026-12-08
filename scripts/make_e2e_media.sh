#!/usr/bin/env bash
# Create the browser end-to-end test's performance clip: dancer 5 cropped from the public-domain Hiplet
# sample (same crop as backend/tests/test_e2e_pipeline.py), starting 0.6 s later, 960x720.
# Needs data/samples/hiplet_voa.webm (make samples) and ffmpeg. Never overwrites an existing clip.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/data/samples/hiplet_voa.webm"
DST="$ROOT/data/benchmarks/e2e/performance_dancer5.mp4"
if [ -f "$DST" ]; then
  echo "exists: $DST"
  exit 0
fi
[ -f "$SRC" ] || { echo "missing $SRC (run: make samples)"; exit 1; }
mkdir -p "$(dirname "$DST")"
ffmpeg -v error -ss 0.6 -i "$SRC" -t 10.4 -vf "crop=720:540:1200:380,scale=960:720" \
  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -c:a aac "$DST"
echo "created: $DST"
