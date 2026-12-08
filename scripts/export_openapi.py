#!/usr/bin/env python3
"""Export the backend OpenAPI schema (used to generate frontend/src/types/api.gen.ts).

Usage: backend/.venv/bin/python scripts/export_openapi.py [output.json]
Default output: backend/openapi.json. Does not start the server or touch the data directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import create_app  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "backend" / "openapi.json"
    spec = create_app().openapi()
    out.write_text(json.dumps(spec, indent=2, sort_keys=False) + "\n")
    print(f"wrote {out} ({len(spec['paths'])} paths, {len(spec['components']['schemas'])} schemas)")


if __name__ == "__main__":
    main()
