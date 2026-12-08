#!/usr/bin/env python3
"""Benchmark data preparation (ground truth for pose accuracy).

COCO val2017 person keypoints (human-annotated) are extracted from the official annotations
archive with HTTP range requests (only the ~3 MB compressed member is transferred, not the
250 MB zip), then a set of single-person, mostly fully visible images is selected and
downloaded. Data goes to data/benchmarks/coco/ (git-ignored). COCO images carry their own
Flickr licenses (listed in the annotation file); they are used locally for evaluation only.

Usage: backend/.venv/bin/python scripts/bench_data.py [--max-images 100]
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "benchmarks" / "coco"
ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/person_keypoints_val2017.json"
IMG_URL = "http://images.cocodataset.org/val2017/{file_name}"
UA = {"User-Agent": "DanceVision-bench/0.1"}


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (1 MB block cache)."""

    BLOCK = 1 << 20

    def __init__(self, url: str) -> None:
        self.url = url
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60)
        if head.headers.get("Accept-Ranges") != "bytes":
            raise RuntimeError(f"{url} does not support range requests")
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.cache: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            a = i * self.BLOCK
            b = min(self.size, a + self.BLOCK) - 1
            req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={a}-{b}"})
            self.cache[i] = urllib.request.urlopen(req, timeout=120).read()
        return self.cache[i]

    def readinto(self, buf) -> int:  # noqa: ANN001
        if self.pos >= self.size:
            return 0
        i, off = divmod(self.pos, self.BLOCK)
        data = self._block(i)[off : off + len(buf)]
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_annotations() -> Path:
    dest = OUT / "person_keypoints_val2017.json"
    if dest.exists():
        return dest
    OUT.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(ANN_ZIP), buffer_size=1 << 20))
    dest.write_bytes(zf.read(ANN_MEMBER))
    return dest


def select_images(ann_path: Path, max_images: int) -> list[dict]:
    """Single annotated person per image, >= 15 labelled keypoints, person >= 12% of image."""
    d = json.loads(ann_path.read_text())
    images = {i["id"]: i for i in d["images"]}
    per_image = Counter(a["image_id"] for a in d["annotations"] if not a.get("iscrowd"))
    chosen = []
    for a in sorted(d["annotations"], key=lambda a: a["image_id"]):
        if a.get("iscrowd") or per_image[a["image_id"]] != 1:
            continue
        im = images[a["image_id"]]
        if a["num_keypoints"] >= 15 and a["area"] / (im["width"] * im["height"]) >= 0.12:
            chosen.append({"image": im, "annotation": a})
    return chosen[:max_images]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=100)
    args = ap.parse_args()
    ann = fetch_annotations()
    items = select_images(ann, args.max_images)
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        name = it["image"]["file_name"]
        dest = img_dir / name
        if not dest.exists():
            req = urllib.request.Request(IMG_URL.format(file_name=name), headers=UA)
            dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    licenses = {lic["id"]: lic["name"] for lic in json.loads(ann.read_text())["licenses"]}
    subset = {
        "source": "COCO 2017 val person keypoints (https://cocodataset.org)",
        "selection": "single annotated person, >= 15 labelled keypoints, person area >= 12% of image",
        "licenses": licenses,
        "items": [
            {
                "file": it["image"]["file_name"],
                "width": it["image"]["width"],
                "height": it["image"]["height"],
                "license": it["image"]["license"],
                "bbox_xywh": it["annotation"]["bbox"],
                "keypoints": it["annotation"]["keypoints"],  # 17 x (x, y, v)
                "area": it["annotation"]["area"],
            }
            for it in items
        ],
    }
    (OUT / "subset.json").write_text(json.dumps(subset, indent=1))
    print(f"{len(items)} images ready in {img_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
