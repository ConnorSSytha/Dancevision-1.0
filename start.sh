#!/usr/bin/env bash
# DanceVision launcher (macOS / Linux).
#
#   ./start.sh            Production mode: builds the UI if needed, serves UI + API on one port.
#                         Open http://127.0.0.1:8000
#   ./start.sh --dev      Development mode: API with auto-reload (:8000) + Vite dev server (:5173).
#                         Open http://127.0.0.1:5173
#   ./start.sh --open     Also open the app in your browser once it is ready.
#
# Ctrl-C stops everything this script started.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/backend/.venv/bin/python"
API_PORT="${DANCEVISION_PORT:-8000}"
UI_PORT=5173
MODE="prod"
OPEN=0
for arg in "$@"; do
  case "$arg" in
    --dev) MODE="dev" ;;
    --open) OPEN=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)"; exit 2 ;;
  esac
done

bold() { printf "\033[1m%s\033[0m\n" "$*"; }
info() { printf "  %s\n" "$*"; }
fail() { printf "\033[31mError:\033[0m %s\n" "$1"; [ -n "${2:-}" ] && printf "  %s\n" "$2"; exit 1; }
warn() { printf "\033[33mWarning:\033[0m %s\n" "$*"; }

# ------------------------------------------------------------------ prerequisite checks
bold "DanceVision — checking prerequisites"
[ -x "$PY" ] || fail "Python environment not found (backend/.venv)." "Run ./scripts/setup.sh first."
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || fail "backend/.venv uses Python < 3.11." "Recreate it with Python 3.11+: ./scripts/setup.sh"
"$PY" -c 'import sqlite3' 2>/dev/null \
  || fail "Python cannot load its SQLite library." "Homebrew Python: run 'brew install sqlite', then retry."
"$PY" -c 'import fastapi, uvicorn, sqlalchemy, numpy, cv2' 2>/dev/null \
  || fail "Backend Python packages are missing." "Run ./scripts/setup.sh (or: backend/.venv/bin/pip install -r backend/requirements.txt)."
"$PY" -c 'import mediapipe' 2>/dev/null \
  || warn "MediaPipe is not installed — pose analysis will be unavailable (pip install -r backend/requirements.txt)."
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null \
  || fail "FFmpeg/ffprobe not found on PATH." "Install it: brew install ffmpeg"
command -v node >/dev/null || fail "Node.js not found." "Install Node.js 22+ (e.g. from nodejs.org or 'brew install node')."
[ -d "$ROOT/frontend/node_modules" ] || fail "Frontend packages are not installed." "Run: (cd frontend && npm install)"
if ! "$PY" - "$ROOT" <<'EOF' 2>/dev/null
import sys
sys.path.insert(0, sys.argv[1] + "/backend")
from app.vision.assets import asset_for, is_downloaded
sys.exit(0 if is_downloaded(asset_for("mediapipe_pose", "full")) else 1)
EOF
then
  warn "The MediaPipe pose model is not downloaded — run 'make models' (needs internet once)."
fi
info "Python $("$PY" -c 'import platform; print(platform.python_version())') · $(ffmpeg -version | head -1 | cut -d' ' -f1-3) · node $(node --version)"

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
check_port() {
  if port_busy "$1"; then
    if curl -fsS "http://127.0.0.1:$API_PORT/api/health" 2>/dev/null | grep -q '"ok"' && [ "$1" = "$API_PORT" ]; then
      fail "DanceVision already seems to be running on port $1." "Open http://127.0.0.1:$1 or stop the other instance first."
    fi
    fail "Port $1 is already in use by another program." "$(lsof -nP -iTCP:"$1" -sTCP:LISTEN | tail -n +2 | awk '{print "In use by: " $1 " (pid " $2 ")"}' | head -1)"
  fi
}
check_port "$API_PORT"
[ "$MODE" = "dev" ] && check_port "$UI_PORT"

# ------------------------------------------------------------------ process management
# Each service runs in its own process group so cleanup can stop whole process trees. Job control
# (set -m) is enabled only while a service is launched: with it left on, every foreground command
# (curl, sleep) would also get its own process group and own the terminal, so Ctrl-C would hit
# that command instead of this script (macOS /bin/bash 3.2 then never runs the INT trap).
PIDS=()
launched() {  # record the service just started in the background, then turn job control off again
  PIDS+=("$1")
  set +m
  disown "$1" 2>/dev/null || true
}
cleanup() {
  trap - EXIT INT TERM
  if [ "${#PIDS[@]}" -gt 0 ]; then
    echo ""
    bold "Stopping DanceVision…"
    for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; done
    for _ in $(seq 1 50); do
      alive=0
      for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
      [ "$alive" = 0 ] && break
      sleep 0.2
    done
    for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
    info "Stopped."
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_for() {  # url, label, timeout_s
  local url="$1" label="$2" timeout="$3" i=0
  while [ "$i" -lt $((timeout * 5)) ]; do
    curl -fsS -o /dev/null "$url" 2>/dev/null && return 0
    for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null || fail "$label exited during startup (see the log above)."; done
    sleep 0.2
    i=$((i + 1))
  done
  fail "$label did not become ready within ${timeout}s ($url)."
}

# ------------------------------------------------------------------ start
if [ "$MODE" = "prod" ]; then
  DIST="$ROOT/frontend/dist/index.html"
  if [ ! -f "$DIST" ] || [ -n "$(find "$ROOT/frontend/src" "$ROOT/frontend/index.html" "$ROOT/frontend/package.json" -newer "$DIST" -print -quit 2>/dev/null)" ]; then
    bold "Building the web interface…"
    (cd "$ROOT/frontend" && npm run build --silent) || fail "Frontend build failed." "Fix the errors above, or run './start.sh --dev'."
  fi
  bold "Starting DanceVision on http://127.0.0.1:$API_PORT"
  set -m
  (cd "$ROOT/backend" && exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --log-level warning --timeout-graceful-shutdown 5) &
  launched "$!"
  wait_for "http://127.0.0.1:$API_PORT/api/health" "The API server" 60
  wait_for "http://127.0.0.1:$API_PORT/" "The web interface" 10
  URL="http://127.0.0.1:$API_PORT"
else
  bold "Starting DanceVision (development mode)"
  set -m
  (cd "$ROOT/backend" && exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --reload --reload-dir app --log-level warning --timeout-graceful-shutdown 5) &
  launched "$!"
  set -m
  (cd "$ROOT/frontend" && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port "$UI_PORT" --strictPort --clearScreen false) &
  launched "$!"
  wait_for "http://127.0.0.1:$API_PORT/api/health" "The API server" 60
  wait_for "http://127.0.0.1:$UI_PORT/" "The Vite dev server" 60
  wait_for "http://127.0.0.1:$UI_PORT/api/health" "The Vite → API proxy" 10
  URL="http://127.0.0.1:$UI_PORT"
fi

echo ""
bold "DanceVision is running:  $URL"
info "API docs: http://127.0.0.1:$API_PORT/docs · data folder: ${DANCEVISION_DATA_DIR:-$ROOT/data}"
info "Press Ctrl-C to stop."
[ "$OPEN" = 1 ] && command -v open >/dev/null && open "$URL"

# Exit (and clean up) as soon as any service stops.
while :; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      warn "A DanceVision process exited unexpectedly; shutting down."
      exit 1
    fi
  done
  sleep 1
done
