#!/usr/bin/env bash
# Meta SAM 3 (official) in its own environment, for DanceVision's opt-in Thorough dancer tracker.
#
# Supported runtime (upstream README): Linux + an NVIDIA GPU with CUDA 12.6+, Python 3.12, PyTorch 2.7+
# (upstream installs torch 2.10.0 from the CUDA 12.8 wheel index). The app never imports SAM 3: the
# worker backend/engines/sam3/worker.py runs under data/engines/sam3/.venv as a subprocess.
#
#   scripts/setup_sam3.sh            install or update the environment, verify the checkpoint, probe
#   scripts/setup_sam3.sh --check    report the prerequisites only (installs nothing)
#   scripts/setup_sam3.sh --smoke    setup, then a real SAM 3 run on a sample clip (scripts/sam3_smoke.py)
#
# The checkpoint is gated. Request access at https://huggingface.co/facebook/sam3, log in with
# `hf auth login` (your token stays in your own Hugging Face config, never in this repository), then:
#   hf download facebook/sam3 sam3.pt config.json --revision 3c879f39826c281e95690f02c7821c4de09afae7 \
#       --local-dir data/models/sam3
# data/ is gitignored: the environment, the code checkout and the weights never enter Git.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${DANCEVISION_DATA_DIR:-$ROOT/data}"
ENGINE="$DATA/engines/sam3"
VENV="$ENGINE/.venv"
CHECKOUT="$ENGINE/sam3"
CKPT="$DATA/models/sam3/sam3.pt"
# Keep these pins in sync with backend/app/vision/sam3_engine.py.
SAM3_REPO="https://github.com/facebookresearch/sam3"
SAM3_COMMIT="31cb7e624e4fe95301b1be1d4e809111593d2e45"
HF_REVISION="3c879f39826c281e95690f02c7821c4de09afae7"
CKPT_BYTES=3450062241
CKPT_SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
TORCH_VERSION="2.10.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

MODE="install"
case "${1:-}" in
  --check) MODE="check" ;;
  --smoke) MODE="smoke" ;;
  "") ;;
  *) echo "usage: $0 [--check|--smoke]" >&2; exit 64 ;;
esac

ok=1
say() { printf '%s\n' "$*"; }
need() { say "  ✗ $*"; ok=0; }

say "SAM 3 prerequisites (pinned: code $SAM3_COMMIT, facebook/sam3@$HF_REVISION sam3.pt)"
OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  need "Linux with an NVIDIA GPU: this computer runs $OS. SAM 3's supported runtime needs CUDA 12.6+, which macOS does not have."
elif ! command -v nvidia-smi >/dev/null 2>&1; then
  need "an NVIDIA driver (nvidia-smi not found)"
else
  CUDA_DRV="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
  if [[ -z "$CUDA_DRV" ]] || ! awk -v v="$CUDA_DRV" 'BEGIN { split(v, a, "."); exit !(a[1] > 12 || (a[1] == 12 && a[2] >= 6)) }'; then
    need "a driver for CUDA 12.6+ (nvidia-smi reports CUDA ${CUDA_DRV:-unknown})"
  else
    say "  ✓ GPU: $GPU (driver CUDA $CUDA_DRV)"
  fi
fi
if command -v uv >/dev/null 2>&1; then say "  ✓ uv $(uv --version | awk '{print $2}')"; else need "uv (https://docs.astral.sh/uv/) to create the Python 3.12 environment"; fi
command -v git >/dev/null 2>&1 && say "  ✓ git" || need "git"
FREE_GB="$(df -Pk "$DATA" | awk 'NR==2 { printf "%d", $4 / 1048576 }')"
if [[ -d "$VENV" ]] || (( FREE_GB >= 12 )); then say "  ✓ disk: ${FREE_GB} GB free"; else need "about 12 GB of free disk (environment ~5 GB + checkpoint 3.5 GB); ${FREE_GB} GB free"; fi
if [[ -f "$CKPT" ]]; then
  SIZE="$(wc -c < "$CKPT" | tr -d ' ')"
  [[ "$SIZE" == "$CKPT_BYTES" ]] && say "  ✓ checkpoint present ($SIZE bytes)" || need "the pinned sam3.pt ($CKPT_BYTES bytes); found $SIZE bytes at $CKPT"
else
  need "the gated checkpoint at $CKPT (see the download command at the top of this script)"
fi

if [[ "$MODE" == "check" ]]; then
  if (( ok )); then say "Ready: run scripts/setup_sam3.sh"; exit 0; fi
  say "SAM 3 cannot run here yet. SAM 2.1 remains DanceVision's default tracker."
  exit 2
fi
if [[ "$OS" != "Linux" ]] || ! command -v nvidia-smi >/dev/null 2>&1 || ! command -v uv >/dev/null 2>&1; then
  say "Nothing installed: SAM 3's supported runtime is Linux + an NVIDIA GPU with CUDA 12.6+."
  say "SAM 2.1 remains DanceVision's default tracker on this computer."
  exit 2
fi

mkdir -p "$ENGINE"
if [[ ! -x "$VENV/bin/python" ]]; then
  say "Creating $VENV (Python 3.12)"
  uv venv --python 3.12 "$VENV"
fi
PY="$VENV/bin/python"
say "Installing torch $TORCH_VERSION + torchvision (CUDA 12.8 wheels, as upstream documents)"
uv pip install --python "$PY" "torch==$TORCH_VERSION" torchvision --index-url "$TORCH_INDEX"
if [[ ! -d "$CHECKOUT/.git" ]]; then
  git init -q "$CHECKOUT"
  git -C "$CHECKOUT" remote add origin "$SAM3_REPO"
fi
git -C "$CHECKOUT" fetch -q --depth 1 origin "$SAM3_COMMIT"
git -C "$CHECKOUT" checkout -q --detach "$SAM3_COMMIT"
say "Installing sam3 at $(git -C "$CHECKOUT" rev-parse --short HEAD)"
# Upstream's package plus modules its tracker path imports without declaring them (psutil, setuptools'
# pkg_resources, einops, scipy) and the lazily imported cv2 / scikit-image used for mask post-processing.
uv pip install --python "$PY" -e "$CHECKOUT" psutil "setuptools<81" einops scipy opencv-python-headless scikit-image

CKPT_JSON="null"
if [[ -f "$CKPT" ]]; then
  say "Verifying the checkpoint sha256 (one-time, ~30 s)"
  DIGEST="$(sha256sum "$CKPT" | awk '{print $1}')"
  if [[ "$DIGEST" != "$CKPT_SHA256" ]]; then
    say "  ✗ sha256 $DIGEST does not match the pinned $CKPT_SHA256 — download facebook/sam3 sam3.pt at revision $HF_REVISION again."
  else
    CKPT_JSON="$("$PY" - "$CKPT" "$DIGEST" <<'EOF'
import json, os, sys
st = os.stat(sys.argv[1])
print(json.dumps({"sha256": sys.argv[2], "size": st.st_size, "mtime": st.st_mtime}))
EOF
)"
    say "  ✓ sha256 matches the pin"
  fi
fi

say "Probing the environment"
"$PY" - "$ENGINE/runtime.json" "$CHECKOUT" "$CKPT_JSON" <<'EOF'
import json, subprocess, sys
from datetime import datetime, timezone
out, checkout, ckpt = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
import torch
import sam3
from sam3.model_builder import build_sam3_video_model  # noqa: F401 — the import itself is the check
cuda = torch.cuda.is_available()
rec = {
    "commit": subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "package_version": getattr(sam3, "__version__", None),
    "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
    "cuda_available": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
    "checkpoint": ckpt, "smoke_test_passed": False,
    "probed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
try:  # keep an earlier smoke-test result when nothing it depends on changed
    old = json.load(open(out))
    if all(old.get(k) == rec[k] for k in ("commit", "torch", "checkpoint", "gpu")):
        rec["smoke_test_passed"], rec["smoke_test"] = old.get("smoke_test_passed", False), old.get("smoke_test")
except (OSError, ValueError):
    pass
json.dump(rec, open(out, "w"), indent=2)
print(json.dumps(rec, indent=2))
EOF

if [[ "$CKPT_JSON" == "null" ]]; then
  say "Environment ready; the checkpoint is still missing or unverified (see the top of this script)."
  exit 3
fi
if [[ "$MODE" == "smoke" ]]; then
  "$ROOT/backend/.venv/bin/python" "$ROOT/scripts/sam3_smoke.py"
fi
say "SAM 3 is set up. Choose it under Analyze & compare → Thorough analysis → Dancer tracker."
