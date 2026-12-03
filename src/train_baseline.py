"""Baseline CNN for FER2013: train on train, select on val, never test.

Splits (after src/split_validation.py, seed 42):
  train 25,120, validation 3,589, test 7,178 (test is NOT used here).

Model: small CNN, 48x48 grayscale input, 7 classes.
Preprocessing (v1, no augmentation): grayscale, resize to 48x48,
scale to [0, 1], normalize with mean 0.5 / std 0.5.
Class imbalance: CrossEntropyLoss with inverse-frequency class weights
computed from the actual train files at runtime.

Outputs (in results/):
  baseline_best.pt       best model by validation accuracy
  baseline_metrics.json  counts, weights, per-epoch history,
                         best-epoch validation accuracy, per-class
                         accuracy and confusion matrix

Run a smoke test first (1 epoch, small subset) before the full run:
    python src/train_baseline.py --smoke
Full run (10 epochs by default):
    python src/train_baseline.py
Run from the repo root. Needs torch and Pillow installed.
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

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png"}
SEED = 42


def list_files(split_dir):
    """Return {class: [paths]} for one split folder."""
    out = {}
    for idx, expression in enumerate(CLASSES):
        folder = split_dir / expression
        if not folder.is_dir():
            print(f"Missing folder: {folder}")
            return None
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_ENDINGS
        )
        out[expression] = files
    return out


class FERDataset(Dataset):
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


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 7),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    confusion = torch.zeros(7, 7, dtype=torch.long)
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
            for t, p in zip(y.tolist(), pred.tolist()):
                confusion[t, p] += 1
    return loss_sum / total, correct / total, confusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch on a small subset, to check the pipeline")

    parser.add_argument("--seed", type=int, default=SEED,
                        help="random seed (default 42)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing existing full-run results")

    args = parser.parse_args()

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
    print(f"class weights: {[round(float(w), 3) for w in weights]}")

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        FERDataset(train_items), batch_size=args.batch_size,
        shuffle=True, num_workers=0, generator=gen,
    )
    val_loader = DataLoader(
        FERDataset(val_items), batch_size=args.batch_size,
        shuffle=False, num_workers=0,
    )

    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=1e-4)

    run_name = "baseline" if args.seed == SEED else f"baseline_seed{args.seed}"
    results_dir = root / "results"
    if args.smoke:
        results_dir = results_dir / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"{run_name}_metrics.json"
    if metrics_path.exists() and not args.smoke and not args.overwrite:
        print(f"Refusing to overwrite existing results: {metrics_path}")
        print("Use a different --seed, or pass --overwrite.")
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
        "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "smoke": args.smoke, "device": str(device),
        "train_counts": counts, "val_total": len(val_items),
        "class_weights": [float(w) for w in weights],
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
    return 0


if __name__ == "__main__":
    sys.exit(main())