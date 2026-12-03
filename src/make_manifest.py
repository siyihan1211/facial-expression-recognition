"""Write a split manifest and check for duplicate images across splits.

The validation split was made by moving files out of data/train, so the
exact split only exists on this machine. This script records it, so the
split can be checked or rebuilt later.

Outputs (in splits/):
  manifest.csv    one row per image: split, class, file name, pixel hash
  duplicates.csv  every image whose pixels appear more than once,
                  with a group id (empty if no duplicates)

The pixel hash is SHA-1 of the 48x48 grayscale pixels, so two files with
identical pixels count as duplicates even if their file bytes differ.
This script only reads images. It never moves, edits or deletes them.

Run from the repo root (.venv312 active):
    python src/make_manifest.py
"""

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import sys

from PIL import Image

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def pixel_hash(path):
    img = Image.open(path).convert("L").resize((48, 48))
    return hashlib.sha1(img.tobytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent.parent
    rows = []
    for split in SPLITS:
        for expression in CLASSES:
            folder = root / "data" / split / expression
            if not folder.is_dir():
                print(f"Missing folder: {folder}")
                return 1
            files = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
            )
            for p in files:
                rows.append({"split": split, "class": expression,
                             "file": p.name, "pixel_sha1": pixel_hash(p)})
        print(f"{split}: {sum(1 for r in rows if r['split'] == split)} images")

    out_dir = root / "splits"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "class", "file", "pixel_sha1"])
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["pixel_sha1"]].append(r)
    dup_groups = [g for g in groups.values() if len(g) > 1]

    within = cross = conflicting = 0
    for g in dup_groups:
        if len({r["split"] for r in g}) > 1:
            cross += 1
        else:
            within += 1
        if len({r["class"] for r in g}) > 1:
            conflicting += 1

    with open(out_dir / "duplicates.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "split", "class", "file", "pixel_sha1"])
        for gid, g in enumerate(dup_groups, start=1):
            for r in g:
                writer.writerow([gid, r["split"], r["class"], r["file"], r["pixel_sha1"]])

    print(f"\nTotal images: {len(rows)}")
    print(f"Duplicate groups (same pixels, 2+ files): {len(dup_groups)}")
    print(f"  within one split only:      {within}")
    print(f"  across splits (leakage):    {cross}")
    print(f"  with different labels:      {conflicting}")
    print(f"Saved: {out_dir / 'manifest.csv'}")
    print(f"Saved: {out_dir / 'duplicates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
