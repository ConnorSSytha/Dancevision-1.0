#!/usr/bin/env bash
# DanceVision one-time setup: Python venv + dependencies, frontend packages, default model weights.
#   ./scripts/setup.sh                 # everything this release needs (MediaPipe pipeline)
#   ./scripts/setup.sh --with-advanced # also PyTorch/Transformers/ONNX Runtime for planned backends
#   ./scripts/setup.sh --no-models     # skip model downloads
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADVANCED=0
MODELS=1
for arg in "$@"; do
  case "$arg" in
    --with-advanced) ADVANCED=1 ;;
    --core-only) ADVANCED=0 ;;
    --no-models) MODELS=0 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

say() { printf "\n\033[1;35m==> %s\033[0m\n" "$*"; }

# ---------------------------------------------------------------- prerequisites
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
      PY="$(command -v "$c")"; break
    fi
  done
fi
[ -n "$PY" ] || { echo "Python >= 3.11 is required (set PYTHON=/path/to/python3.11)"; exit 1; }
command -v ffmpeg >/dev/null || { echo "FFmpeg is required (macOS: brew install ffmpeg)"; exit 1; }
command -v ffprobe >/dev/null || { echo "ffprobe is required (ships with FFmpeg)"; exit 1; }
command -v node >/dev/null || { echo "Node.js >= 22 is required"; exit 1; }
"$PY" -c 'import sqlite3' 2>/dev/null || {
  echo "This Python cannot import sqlite3 (its SQLite library is missing)."
  echo "Homebrew Python: run 'brew install sqlite' (a declared dependency of python@3.x)."
  exit 1
}
say "Using $("$PY" --version) at $PY, $(ffmpeg -version | head -1 | cut -d' ' -f1-3), node $(node --version)"

# ---------------------------------------------------------------- backend
cd "$ROOT/backend"
if [ ! -x .venv/bin/python ]; then
  say "Creating backend/.venv"
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip wheel >/dev/null
say "Installing core Python requirements"
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
if [ "$ADVANCED" = 1 ]; then
  say "Installing advanced requirements (ONNX Runtime/RTMPose, PyTorch + Transformers for SAM 2)"
  .venv/bin/python -m pip install -r requirements-advanced.txt
  # rtmlib declares both opencv-python and opencv-contrib-python; install without deps to avoid
  # two conflicting cv2 packages (its real deps are already installed above).
  .venv/bin/python -m pip install --no-deps rtmlib
fi

# ---------------------------------------------------------------- frontend
say "Installing frontend packages"
cd "$ROOT/frontend"
npm install --no-audit --no-fund

# ---------------------------------------------------------------- models
if [ "$MODELS" = 1 ]; then
  say "Downloading the MediaPipe pose models (the only network access DanceVision needs)"
  cd "$ROOT"
  backend/.venv/bin/python scripts/download_models.py
fi

say "Setup complete. Start DanceVision with:  ./start.sh   (then open http://127.0.0.1:8000)"
