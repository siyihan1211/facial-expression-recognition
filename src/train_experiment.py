"""Comparison experiments for FER2013: augmentation on/off, class weighting on/off.

Companion to src/train_baseline.py. This file imports the baseline's
model, data listing and evaluation code, so a comparison run differs
from the baseline in ONLY the flagged change. Do not edit
train_baseline.py for these runs.

What changes, and only that:
  --augment           Training images get a random horizontal flip,
                      a rotation up to 10 degrees, and a shift up to
                      4 pixels (PIL only, no new dependency).
                      Validation images are never augmented.
  --no-class-weights  CrossEntropyLoss without inverse-frequency
                      class weights. The baseline run used weights.

Everything else is identical to the baseline: same model, same seed
(42), same data order, same optimizer, same 10 epochs, same split
files. Test data (data/test) is never used here.

Outputs (in results/, named by --tag):
  <tag>_best.pt, <tag>_metrics.json, <tag>_confusion.csv
  The metrics JSON has the same fields as baseline_metrics.json,
  plus "experiment", "augment" and "class_weights", so each run is
  self-describing.

Runs (from the repo root, .venv312 active):
  Smoke test first (1 epoch, small subset):
    python src/train_experiment.py --augment --smoke
    python src/train_experiment.py --no-class-weights --smoke
  Full runs (10 epochs each, about 45 minutes on this Mac):
    python src/train_experiment.py --augment
    python src/train_experiment.py --no-class-weights

After each full run, copy its best validation accuracy and per-class
accuracies into experiments.csv (one row per run). This script does
not write experiments.csv itself.
"""

from pathlib import Path
import argparse
import csv
import json
import random
import sys
import time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_baseline import CLASSES, SEED, SmallCNN, evaluate, list_files


def augment_image(img):
    """Random flip / rotation / shift on one 48x48 grayscale PIL image."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    angle = random.uniform(-10.0, 10.0)
    if angle:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=128)
    dx = random.randint(-4, 4)
    dy = random.randint(-4, 4)
    if dx or dy:
        img = img.transform(
            (48, 48), Image.AFFINE, (1, 0, -dx, 0, 1, -dy),
            resample=Image.BILINEAR, fillcolor=128,
        )
    return img


class AugFERDataset(Dataset):
    """Same preprocessing as the baseline; augmentation is train-only."""

    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("L").resize((48, 48))
        if self.augment:
            img = augment_image(img)
        x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).clone()
        x = x.float().view(1, 48, 48) / 255.0
        x = (x - 0.5) / 0.5
        return x, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--augment", action="store_true",
                        help="random flip/rotation/shift on train images only")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="CrossEntropyLoss without inverse-frequency weights")
    parser.add_argument("--tag", type=str, default=None,
                        help="output name prefix in results/ (default: from flags)")
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch on a small subset, to check the pipeline")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="random seed (default 42)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing existing full-run results")
    args = parser.parse_args()

    if args.tag is None:
        if args.augment and args.no_class_weights:
            args.tag = "aug_noweights"
        elif args.augment:
            args.tag = "aug"
        elif args.no_class_weights:
            args.tag = "noweights"
        else:
            print("Nothing changed: this would just rerun the baseline.")
            print("Use --augment and/or --no-class-weights, "
                  "or run src/train_baseline.py.")
            return 2

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")
    print(f"experiment: {args.tag}  augment={args.augment}  "
          f"class_weights={not args.no_class_weights}")

    root = Path(__file__).resolve().parent.parent
    train_files = list_files(root / "data" / "train")
    val_files = list_files(root / "data" / "val")
    if train_files is None or val_files is None:
        return 1

    train_items = []
    for idx, expression in enumerate(CLASSES):
        train_items.extend((p, idx) for p in train_files[expression])
    val_items = []
    for idx, expression in enumerate(CLASSES):
        val_items.extend((p, idx) for p in val_files[expression])

    if args.smoke:
        args.epochs = 1
        train_items = [it for label in range(len(CLASSES))
                       for it in [x for x in train_items if x[1] == label][:70]]
        val_items = [it for label in range(len(CLASSES))
                     for it in [x for x in val_items if x[1] == label][:20]]
        print("SMOKE TEST: 1 epoch, small stratified subset only")

    counts = {c: len(train_files[c]) for c in CLASSES}
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (7 * counts[c]) for c in CLASSES], dtype=torch.float32
    )
    print(f"train counts: {counts} total {total}")
    print(f"val total: {len(val_items)}")
    if args.no_class_weights:
        print("class weights: none (unweighted loss)")
    else:
        print(f"class weights: {[round(float(w), 3) for w in weights]}")

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        AugFERDataset(train_items, augment=args.augment),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        generator=gen,
    )
    val_loader = DataLoader(
        AugFERDataset(val_items, augment=False),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )

    model = SmallCNN().to(device)
    if args.no_class_weights:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=1e-4)

    run_name = args.tag if args.seed == SEED else f"{args.tag}_seed{args.seed}"
    results_dir = root / "results"
    if args.smoke:
        results_dir = results_dir / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"{run_name}_metrics.json"
    if metrics_path.exists() and not args.smoke and not args.overwrite:
        print(f"Refusing to overwrite existing results: {metrics_path}")
        print("Use a different --seed or --tag, or pass --overwrite.")
        return 3
    best_path = results_dir / f"{run_name}_best.pt"
    best_acc = -1.0
    best_epoch = -1
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            n += len(y)
        val_loss, val_acc, _ = evaluate(model, val_loader, device)
        print(f"epoch {epoch}: train loss {loss_sum / n:.4f} "
              f"train acc {correct / n:.4f} | val loss {val_loss:.4f} "
              f"val acc {val_acc:.4f} ({time.time() - start:.0f}s)")
        history.append({
            "epoch": epoch, "train_loss": loss_sum / n,
            "train_acc": correct / n, "val_loss": val_loss,
            "val_acc": val_acc,
        })
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    _, best_val_acc, confusion = evaluate(model, val_loader, device)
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
        "experiment": run_name, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "augment": args.augment,
        "class_weights": None if args.no_class_weights
        else [float(w) for w in weights],
        "smoke": args.smoke, "device": str(device),
        "train_counts": counts, "val_total": len(val_items),
        "best_epoch": best_epoch, "best_val_acc": best_val_acc,
        "history": history, "per_class": per_class,
        "confusion": confusion.tolist(),
        "confusion_rows_true_cols_pred": CLASSES,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(results_dir / f"{run_name}_confusion.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ pred"] + CLASSES)
        for i, expression in enumerate(CLASSES):
            writer.writerow([expression] + confusion[i].tolist())
    print(f"\nBest epoch {best_epoch}, val acc {best_val_acc:.4f}")
    print("Per-class val accuracy:")
    for row in per_class:
        print(f"  {row['class']:10s} {row['correct']:4d}/{row['total']:4d} "
              f"= {row['accuracy']:.4f}")
    print(f"Saved: {best_path}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {results_dir / (run_name + '_confusion.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
