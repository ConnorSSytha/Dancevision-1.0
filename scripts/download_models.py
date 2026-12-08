#!/usr/bin/env python3
"""Download DanceVision model weights into the data directory.

Usage (from the repo root):
    backend/.venv/bin/python scripts/download_models.py            # default (auto_download) assets
    backend/.venv/bin/python scripts/download_models.py --list
    backend/.venv/bin/python scripts/download_models.py sam2_1_hiera_small yolox_m_humanart
    backend/.venv/bin/python scripts/download_models.py --verify   # print sha256 of present files

This is the only part of DanceVision that uses the network. Gated models (SAM 3D Body) must be
obtained manually; see docs/MODELS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.assets import (  # noqa: E402
    MODEL_ASSETS,
    asset_local_path,
    asset_root,
    download_asset,
    get_asset,
    is_downloaded,
)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", nargs="*", help="asset ids (default: all auto-download assets)")
    ap.add_argument("--list", action="store_true", help="list assets and their status")
    ap.add_argument("--verify", action="store_true", help="print sha256 of downloaded files")
    args = ap.parse_args()

    if args.list or args.verify:
        for a in MODEL_ASSETS:
            state = "present" if is_downloaded(a) else ("manual" if a.kind == "manual" else "missing")
            line = f"{a.id:24s} {state:8s} {a.name}"
            if args.verify and is_downloaded(a):
                p = asset_local_path(a)
                if p.is_file():
                    line += f"\n{'':33s}sha256 {_sha(p)}"
            print(line)
        return 0

    targets = [get_asset(i) for i in args.assets] if args.assets else [a for a in MODEL_ASSETS if a.auto_download]
    failures = 0
    for a in targets:
        if is_downloaded(a):
            print(f"[ok]   {a.id} already present at {asset_root(a)}")
            continue
        print(f"[get]  {a.id}: {a.name}")
        last = [-1]

        def progress(frac: float, msg: str, _last=last) -> None:
            pct = int(frac * 100)
            if pct >= _last[0] + 10:
                _last[0] = pct
                print(f"       {pct:3d}% {msg}", flush=True)

        try:
            path = download_asset(a, progress)
            print(f"[done] {a.id} -> {path}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            hint = getattr(e, "hint", None)
            print(f"[fail] {a.id}: {e}" + (f" ({hint})" if hint else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
