"""Count FER2013 images per expression in train, validation and test.

The Kaggle download is image folders, not fer2013.csv:
data/<split>/<expression>/*.jpg. Validation (data/val) was carved out
of train by src/split_validation.py. This script only counts what is
actually on disk, and reports any missing folders.

Expected after the split: train 25,120, val 3,589, test 7,178.

Run from the repo root:
    python src/load_data.py
"""

from pathlib import Path

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}


def count_split(split_dir):
    """Return {expression: image count} for one split folder."""
    counts = {}
    for expression in CLASSES:
        folder = split_dir / expression
        if not folder.is_dir():
            counts[expression] = None
            continue
        counts[expression] = sum(
            1 for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
        )
    return counts


def main():
    root = Path(__file__).resolve().parent.parent
    expected = {"train": 25120, "val": 3589, "test": 7178}
    problems = 0
    for split in ("train", "val", "test"):
        split_dir = root / "data" / split
        counts = count_split(split_dir)
        print(f"{split}: {split_dir}")
        total = 0
        for expression in CLASSES:
            n = counts[expression]
            if n is None:
                print(f"  {expression:10s} folder missing")
                problems += 1
            else:
                print(f"  {expression:10s} {n}")
                total += n
        flag = "" if total == expected[split] else f"  (expected {expected[split]})"
        if flag:
            problems += 1
        print(f"  {'total':10s} {total}{flag}\n")
    print("All splits match." if problems == 0
          else f"{problems} problem(s) found; check the lines above.")


if __name__ == "__main__":
    main()