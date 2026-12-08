#!/usr/bin/env bash
# Regenerate frontend TypeScript types from the backend's Pydantic/OpenAPI schema.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/backend/.venv/bin/python" "$ROOT/scripts/export_openapi.py" "$ROOT/backend/openapi.json"
cd "$ROOT/frontend"
npx openapi-typescript ../backend/openapi.json --default-non-nullable false -o src/types/api.gen.ts
echo "Generated frontend/src/types/api.gen.ts"
