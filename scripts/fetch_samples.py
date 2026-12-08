#!/usr/bin/env python3
"""Fetch openly licensed dance clips from Wikimedia Commons for testing and benchmarking.

Usage: backend/.venv/bin/python scripts/fetch_samples.py
Saves into data/samples/ (git-ignored) and writes data/samples/ATTRIBUTION.md.
These clips are only test fixtures; they are not bundled with DanceVision.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"
UA = "DanceVision-dev/0.1 (test fixture download)"

SAMPLES = [
    {
        "file": "hiplet_voa.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/f5/Hiplet-_When_Ballet_Meets_Hip-Hop.webm",
        "page": "https://commons.wikimedia.org/wiki/File:Hiplet-_When_Ballet_Meets_Hip-Hop.webm",
        "license": "Public domain (VOA News)",
        "author": "VOA News",
        "notes": "1920x1080 29.97 fps, 121 s. 0:00-0:11 and 1:43-2:01: six dancers performing the "
        "same choreography in sync (used as reference vs performance).",
        "size": 33414797,
    },
    {
        "file": "kathak_solo.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/31/Vishvadeep_performing_Kathak_at_Khajuraho_Dance_Festival_2026_001.webm",
        "page": "https://commons.wikimedia.org/wiki/File:Vishvadeep_performing_Kathak_at_Khajuraho_Dance_Festival_2026_001.webm",
        "license": "CC BY-SA 4.0",
        "author": "Suyash Dwivedi",
        "notes": "1920x1080, 68 s; solo dancer on stage (small in frame).",
        "size": 67210707,
    },
    {
        "file": "stanky_leg_tutorial.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/9/9a/Stanky_Leg_-_Tutorial.webm",
        "page": "https://commons.wikimedia.org/wiki/File:Stanky_Leg_-_Tutorial.webm",
        "license": "CC BY 3.0",
        "author": "El Martial",
        "notes": "1080x1920 portrait phone video, 8 s; lower body only (tests missing joints).",
        "size": 1665029,
    },
    {
        "file": "whine_up_choreography.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/19/Choreography_to_Kat_DeLuna_-_Whine_Up.webm",
        "page": "https://commons.wikimedia.org/wiki/File:Choreography_to_Kat_DeLuna_-_Whine_Up.webm",
        "license": "CC BY-SA 4.0",
        "author": "H3lla3x (Wikimedia Commons user)",
        "notes": "512x384 @ 15 fps, 165 s; group with occlusions (low-resolution edge case).",
        "size": 7755252,
    },
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    for s in SAMPLES:
        dest = OUT / s["file"]
        if dest.exists() and dest.stat().st_size == s["size"]:
            print(f"[ok]   {s['file']}")
            continue
        print(f"[get]  {s['file']} ({s['size'] / 1e6:.1f} MB)")
        try:
            req = urllib.request.Request(s["url"], headers={"User-Agent": UA})
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"[fail] {s['file']}: {e}")
    lines = ["# Sample clip attribution", "", "Test fixtures downloaded from Wikimedia Commons.", ""]
    for s in SAMPLES:
        lines += [f"## {s['file']}", f"- Source: {s['page']}", f"- Author: {s['author']}",
                  f"- License: {s['license']}", f"- Notes: {s['notes']}", ""]
    (OUT / "ATTRIBUTION.md").write_text("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
