"""Validation accuracy with and without images that also appear in train.

splits/duplicates.csv (from src/make_manifest.py) shows that some
validation images have a pixel-identical copy in the training set.
A model can get those right by memory, so plain validation accuracy
is slightly optimistic. This script re-scores saved checkpoints on:
  all    every validation image (the usual number)
  clean  only validation images with NO identical copy in train
  copied only validation images that DO have a copy in train

It uses validation data only. The test set is never touched.

Outputs: results/val_clean_summary.csv, one row per checkpoint.

Run from the repo root (.venv312 active), after training:
    python src/evaluate_val.py                      # every results/*_best.pt
    python src/evaluate_val.py --checkpoint results/noweights_best.pt
"""

from pathlib import Path
import argparse
import csv
import sys

import torch
from torch.utils.data import DataLoader

from fer_common import CLASSES, FERDataset, build_model, list_files, model_name_for_run


def copied_val_files(dup_path):
    """Return {(class, file name)} of val images with an identical copy in train."""
    groups = {}
    with open(dup_path, newline="") as f:
        for r in csv.DictReader(f):
            groups.setdefault(r["group"], []).append(r)
    copied = set()
    for rows in groups.values():
        if any(r["split"] == "train" for r in rows):
            copied |= {(r["class"], r["file"]) for r in rows if r["split"] == "val"}
    return copied


def macro_f1(pairs):
    f1s = []
    for c in range(len(CLASSES)):
        tp = sum(1 for t, p in pairs if t == c and p == c)
        n_true = sum(1 for t, _ in pairs if t == c)
        n_pred = sum(1 for _, p in pairs if p == c)
        rec = tp / n_true if n_true else 0.0
        prec = tp / n_pred if n_pred else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def score(pairs):
    acc = sum(1 for t, p in pairs if t == p) / len(pairs) if pairs else 0.0
    return acc, macro_f1(pairs) if pairs else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", nargs="*", default=None,
                        help="checkpoint(s) to score (default: every results/*_best.pt)")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    dup_path = root / "splits" / "duplicates.csv"
    if not dup_path.exists():
        print("splits/duplicates.csv not found. Run src/make_manifest.py first.")
        return 1
    copied = copied_val_files(dup_path)

    if args.checkpoint:
        ckpts = [root / c for c in args.checkpoint]
    else:
        ckpts = sorted((root / "results").glob("*_best.pt"))
    if not ckpts:
        print("No checkpoints found in results/.")
        return 1

    val_files = list_files(root / "data" / "val")
    if val_files is None:
        return 1
    items, is_copied = [], []
    for idx, expression in enumerate(CLASSES):
        for p in val_files[expression]:
            items.append((p, idx))
            is_copied.append((expression, p.name) in copied)
    print(f"val images: {len(items)}  with a copy in train: {sum(is_copied)}  "
          f"clean: {len(items) - sum(is_copied)}")

    device = torch.device("cpu")
    loader = DataLoader(FERDataset(items), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    rows = []
    for ckpt in ckpts:
        if not ckpt.exists():
            print(f"Not found: {ckpt}")
            continue
        run = ckpt.name[: -len("_best.pt")]
        model = build_model(model_name_for_run(run), pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in loader:
                preds.extend(model(x.to(device)).argmax(dim=1).tolist())
        pairs = [(lab, p) for (_, lab), p in zip(items, preds)]
        clean = [pr for pr, c in zip(pairs, is_copied) if not c]
        dup = [pr for pr, c in zip(pairs, is_copied) if c]
        acc_all, f1_all = score(pairs)
        acc_clean, f1_clean = score(clean)
        acc_dup, _ = score(dup)
        rows.append({"run": run, "val_acc_all": round(acc_all, 4),
                     "val_acc_clean": round(acc_clean, 4),
                     "val_acc_copied": round(acc_dup, 4),
                     "macro_f1_all": round(f1_all, 4),
                     "macro_f1_clean": round(f1_clean, 4),
                     "n_all": len(pairs), "n_clean": len(clean),
                     "n_copied": len(dup)})
        print(f"{run:24s} all {acc_all:.4f}  clean {acc_clean:.4f}  "
              f"copied {acc_dup:.4f}")

    if not rows:
        return 1
    out = root / "results" / "val_clean_summary.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
