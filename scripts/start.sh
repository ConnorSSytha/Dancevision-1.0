#!/usr/bin/env bash
# Kept for compatibility: production mode (UI + API on :8000).
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/start.sh" "$@"
