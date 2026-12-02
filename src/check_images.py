"""Check every image under data/ opens cleanly (read-only).

Run from the repo root:
    python src/check_images.py

Prints per-split, per-class file counts and any file that fails to open.
"""

from pathlib import Path

from PIL import Image

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}

root = Path(__file__).resolve().parent.parent
for split in ["train", "val", "test"]:
    print(f"== {split} ==")
    for expression in CLASSES:
        folder = root / "data" / split / expression
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
        )
        bad = []
        for p in files:
            try:
                with Image.open(p) as img:
                    img.load()
            except Exception:
                bad.append(p.name)
        print(f"  {expression}: {len(files)} files, {len(bad)} unreadable")
        for name in bad:
            print(f"    BAD: {name}")
print("Done.")
