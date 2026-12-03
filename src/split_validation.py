"""Carve a stratified validation split out of data/train, by moving files.

The Kaggle download is image folders, not fer2013.csv:
data/train/<expression>/*.jpg and data/test/<expression>/*.jpg.
There is no pre-made validation split, so this script creates one:
data/val/<expression>/, moved out of data/train, stratified by class.

Size: 3,589 images, the same size as the PublicTest split named in the
project brief (3,589). That is 12.5% of train (28,709), leaving
train at 25,120. Per-class counts use the largest-remainder method
with seed 42, so the run is reproducible and the split is recorded.

Expected result, from the 2026-11-17 counts (train 28,709):

    expression   train_before   val   train_after
    angry              3,995     499       3,496
    disgust              436      55         381
    fear               4,097     512       3,585
    happy              7,215     902       6,313
    neutral            4,965     621       4,344
    sad                4,830     604       4,226
    surprise           3,171     396       2,775
    total             28,709   3,589      25,120

Safety: if data/val already exists and is not empty, the script stops
without moving anything. It only moves files with the same image
endings load_data.py counts (.jpg/.jpeg/.png), prints the counts
before and after, and checks moved + remaining == original per class.
Nothing is deleted. Moving back is just moving the files from
data/val/<expression>/ back into data/train/<expression>/.

Do NOT run this before data_card.md is confirmed: the data card is
the record of the counts above, and this step changes train.

Run from the repo root:
    python src/split_validation.py
"""

from pathlib import Path
import random
import sys

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}
VAL_TOTAL = 3589
SEED = 42


def list_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
    )


def val_counts(counts):
    """Largest-remainder allocation of VAL_TOTAL across classes."""
    total = sum(counts.values())
    raw = {c: counts[c] * VAL_TOTAL / total for c in CLASSES}
    take = {c: int(raw[c]) for c in CLASSES}
    remainder = VAL_TOTAL - sum(take.values())
    order = sorted(CLASSES, key=lambda c: raw[c] - take[c], reverse=True)
    for c in order[:remainder]:
        take[c] += 1
    return take


def main():
    root = Path(__file__).resolve().parent.parent
    train_dir = root / "data" / "train"
    val_dir = root / "data" / "val"

    if val_dir.exists() and any(val_dir.iterdir()):
        print("data/val already exists and is not empty. Stopping, nothing moved.")
        print("If this split was already done, re-run src/load_data.py to check counts.")
        return 1

    before = {}
    for expression in CLASSES:
        folder = train_dir / expression
        if not folder.is_dir():
            print(f"Missing folder: {folder}")
            return 1
        before[expression] = list_images(folder)

    take = val_counts({c: len(v) for c, v in before.items()})
    print("Planned validation split (seed 42):")
    for expression in CLASSES:
        print(f"  {expression:10s} train {len(before[expression]):5d} -> val {take[expression]:4d}, train left {len(before[expression]) - take[expression]:5d}")
    print(f"  {'total':10s} train {sum(len(v) for v in before.values()):5d} -> val {sum(take.values()):4d}, train left {sum(len(v) for v in before.values()) - sum(take.values()):5d}\n")

    rng = random.Random(SEED)
    for expression in CLASSES:
        files = list(before[expression])
        rng.shuffle(files)
        dest = val_dir / expression
        dest.mkdir(parents=True, exist_ok=True)
        for p in files[: take[expression]]:
            p.rename(dest / p.name)

    print("After the move (re-counted from disk):")
    ok = True
    for expression in CLASSES:
        left = len(list_images(train_dir / expression))
        moved = len(list_images(val_dir / expression))
        expected_left = len(before[expression]) - take[expression]
        status = "OK" if (left == expected_left and moved == take[expression]) else "MISMATCH"
        if status != "OK":
            ok = False
        print(f"  {expression:10s} train {left:5d}  val {moved:4d}  {status}")
    if not ok:
        print("Counts do not match the plan. Do not train yet; save this output and check the split before training.")
        return 1
    print("\nDone. Next: re-run 'python src/load_data.py' will still count train/test only;")
    print("update data_card.md with the new train/val/test numbers, then build the baseline CNN.")
    return 0


if __name__ == "__main__":
    sys.exit(main())