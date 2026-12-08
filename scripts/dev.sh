#!/usr/bin/env bash
# Kept for compatibility: development mode (API :8000 with reload + Vite :5173).
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/start.sh" --dev "$@"
