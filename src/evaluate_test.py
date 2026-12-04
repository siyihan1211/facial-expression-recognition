"""One-time test-set evaluation for FER2013.

Run this ONLY after the final model is chosen. The test set
(data/test, 7,178 images) has been untouched through all training
and model selection, and it must stay that way: do not use the
test accuracy to pick another model, change epochs, or retrain.
If more training is planned, do not run this yet.

This file reuses the baseline's model, data listing and evaluation
code, so it differs from training only in that it loads a saved
checkpoint and evaluates it once on test data. Do not edit
train_baseline.py for this run.

Default checkpoint is the no-class-weights run, the best on
validation so far (0.5177 at epoch 10). Point --checkpoint at a
different *_best.pt file to evaluate another saved run instead.

Outputs (in results/):
  test_<tag>_metrics.json, test_<tag>_confusion.csv
If the metrics file already exists, this script refuses to run
again unless --overwrite is given, to protect the one-time use
of the test set.

Usage (from the repo root, .venv312 active):
  python src/evaluate_test.py
  python src/evaluate_test.py --checkpoint results/baseline_best.pt --tag baseline
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_baseline import CLASSES, SEED, SmallCNN, evaluate, list_files


class FERDataset(Dataset):
    """Same preprocessing as the baseline; never augmented."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("L").resize((48, 48))
        x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).clone()
        x = x.float().view(1, 48, 48) / 255.0
        x = (x - 0.5) / 0.5
        return x, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                        default="results/noweights_best.pt",
                        help="saved *_best.pt checkpoint to evaluate")
    parser.add_argument("--tag", type=str, default="noweights",
                        help="output name prefix in results/ (default: noweights)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow re-evaluating after a test run already exists")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    print(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    root = Path(__file__).resolve().parent.parent
    checkpoint_path = root / args.checkpoint
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        print("Check the filename in results/ and pass it with --checkpoint.")
        return 1

    test_files = list_files(root / "data" / "test")
    if test_files is None:
        return 1
    test_items = []
    for idx, expression in enumerate(CLASSES):
        test_items.extend((p, idx) for p in test_files[expression])
    print(f"test total: {len(test_items)}")
    print("Test set: used once only. Do not use this result to "
          "pick another model or retrain.")

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    metrics_path = results_dir / f"test_{args.tag}_metrics.json"
    confusion_path = results_dir / f"test_{args.tag}_confusion.csv"
    if metrics_path.exists() and not args.overwrite:
        print(f"Already evaluated: {metrics_path} exists.")
        print("Refusing to run again. Test results are final; "
              "re-running after more tuning would not be a fair test.")
        return 2

    test_loader = DataLoader(
        FERDataset(test_items),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, confusion = evaluate(model, test_loader, device)

    per_class = []
    for i, expression in enumerate(CLASSES):
        row = int(confusion[i].sum())
        per_class.append({
            "class": expression,
            "correct": int(confusion[i, i]),
            "total": row,
            "accuracy": int(confusion[i, i]) / row if row else 0.0,
        })
    metrics = {
        "experiment": args.tag, "seed": SEED,
        "checkpoint": args.checkpoint,
        "test_total": len(test_items),
        "test_loss": test_loss, "test_accuracy": test_acc,
        "per_class": per_class,
        "confusion": confusion.tolist(),
        "confusion_rows_true_cols_pred": CLASSES,
        "note": "One-time test evaluation. Test data was not used "
                "for training or model selection.",
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(confusion_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ pred"] + CLASSES)
        for i, expression in enumerate(CLASSES):
            writer.writerow([expression] + confusion[i].tolist())
    print(f"\nTest accuracy: {test_acc:.4f} (loss {test_loss:.4f})")
    print("Per-class test accuracy:")
    for row in per_class:
        print(f"  {row['class']:10s} {row['correct']:4d}/{row['total']:4d} "
              f"= {row['accuracy']:.4f}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {confusion_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
