#!/usr/bin/env bash
# Set up GVHMR for DanceVision's Precision 3D in an ISOLATED environment (never backend/.venv).
#
#   scripts/setup_gvhmr.sh            # clone + environment + checkpoint links, then report what is missing
#
# Layout (all under data/, which git ignores):
#   data/engines/gvhmr/GVHMR          upstream checkout (pinned commit below), unmodified
#   data/engines/gvhmr/.venv          Python 3.10 environment (uv)
#   data/models/gvhmr/{gvhmr,hmr2,vitpose,yolo}/...   checkpoints (GVHMR's Google Drive folder; YOLOv8x from Ultralytics)
#   data/models/body_models/{smplx/SMPLX_NEUTRAL.npz,smpl/SMPL_NEUTRAL.pkl}   licence-gated body models (download yourself)
#
# macOS / Apple Silicon (no CUDA): the official requirements pin CUDA-only wheels, so torch 2.3.0 /
# torchvision 0.18.0 come from PyPI (CPU + MPS) and pytorch3d 0.7.6 is built from source; upstream code
# runs unmodified through backend/engines/gvhmr/mac_shim.py (ViT stages on MPS, the GVHMR network on the
# CPU because of an MPS assertion in torch 2.3). Linux + NVIDIA: the official CUDA 12.1 wheels are used
# and the shim does nothing.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="$ROOT/data/engines/gvhmr"
MODELS="$ROOT/data/models"
COMMIT="ee960bb6e2ea2d381aa97f08e9b71ef320b624b1"
command -v uv >/dev/null || { echo "Install uv first (macOS: brew install uv)"; exit 1; }
mkdir -p "$ENGINE" "$MODELS"/gvhmr/{gvhmr,hmr2,vitpose,yolo} "$MODELS"/body_models/{smpl,smplx}

if [ ! -d "$ENGINE/GVHMR/.git" ]; then
  git clone https://github.com/zju3dv/GVHMR "$ENGINE/GVHMR"
fi
git -C "$ENGINE/GVHMR" fetch -q --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$ENGINE/GVHMR" checkout -q "$COMMIT"

[ -x "$ENGINE/.venv/bin/python" ] || uv venv --python 3.10 "$ENGINE/.venv"
PY="$ENGINE/.venv/bin/python"
if [ "$(uname -s)" = "Darwin" ]; then
  uv pip install --python "$PY" "torch==2.3.0" "torchvision==0.18.0" "numpy==1.23.5"
  grep -v -E "^--extra-index-url|^torch==|^torchvision==|^pytorch3d @" "$ENGINE/GVHMR/requirements.txt" > "$ENGINE/requirements-macos.txt"
  uv pip install --python "$PY" pip "setuptools>=68,<81" wheel Cython
  uv pip install --python "$PY" --no-build-isolation chumpy cython_bbox   # old setup.py files import pip / numpy
  uv pip install --python "$PY" -r "$ENGINE/requirements-macos.txt"
  "$PY" -c "import pytorch3d" 2>/dev/null || MACOSX_DEPLOYMENT_TARGET=11.0 CC=clang CXX=clang++ FORCE_CUDA=0 \
    uv pip install --python "$PY" --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.6" iopath fvcore
else
  uv pip install --python "$PY" -r "$ENGINE/GVHMR/requirements.txt"   # official: torch 2.3.0+cu121, pytorch3d wheel
fi
uv pip install --python "$PY" --no-build-isolation -e "$ENGINE/GVHMR"

# GVHMR reads inputs/checkpoints/... relative to its checkout: link them to data/models
mkdir -p "$ENGINE/GVHMR/inputs/checkpoints"
for d in gvhmr hmr2 vitpose yolo; do ln -sfn "../../../../../models/gvhmr/$d" "$ENGINE/GVHMR/inputs/checkpoints/$d"; done
ln -sfn "../../../../../models/body_models" "$ENGINE/GVHMR/inputs/checkpoints/body_models"
ln -sfn "../../../backend/engines/gvhmr/mac_shim.py" "$ENGINE/mac_shim.py"
[ -f "$MODELS/gvhmr/yolo/yolov8x.pt" ] || curl -fL -o "$MODELS/gvhmr/yolo/yolov8x.pt" \
  "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt"

echo "Missing files (download them yourself; see README 'Precision 3D with GVHMR'):"
missing=0
for f in gvhmr/gvhmr/gvhmr_siga24_release.ckpt "gvhmr/hmr2/epoch=10-step=25000.ckpt" gvhmr/vitpose/vitpose-h-multi-coco.pth \
         body_models/smplx/SMPLX_NEUTRAL.npz body_models/smpl/SMPL_NEUTRAL.pkl; do
  [ -f "$MODELS/$f" ] || { echo "  data/models/$f"; missing=1; }
done
[ $missing = 1 ] || echo "  none — GVHMR is ready for Precision 3D"
