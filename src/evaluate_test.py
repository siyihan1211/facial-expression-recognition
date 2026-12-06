"""Final test-set evaluation for FER2013 (V2).

Run this ONLY after the final settings are chosen on the validation
set. Test data must never be used to pick a model, change epochs or
retrain. Note for the write-up: the test set was used once before, in
V1 (test_noweights_*), so V2 test results come after one earlier look
at the test set; all V2 choices were made on validation data only.

Which runs: the settings chosen on validation, every seed of each, so
the test result is a mean +/- sd and no single "lucky" seed is picked:
  noweights_e30_plateau                     best SmallCNN (val 0.581)
  resnet18_noweights_e15_plateau_lr0.0001   ResNet18      (val 0.669)

For each run it reports accuracy and macro-F1 on:
  all    every test image (7,178)
  clean  only test images with NO pixel-identical copy in train or val
         (from splits/duplicates.csv)

Outputs (in results/):
  test_<run>_metrics.json, test_<run>_confusion.csv   one per run
  test_summary.csv                                    every run + mean/sd
A run whose test_<run>_metrics.json already exists is skipped, to
protect the one-time use of the test set (--overwrite to force).

Usage (from the repo root, .venv312 active):
  python src/evaluate_test.py
  python src/evaluate_test.py --runs noweights_e30_plateau
"""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fer_common import (CLASSES, FERDataset, build_model, list_files,
                        model_name_for_run)

FINAL_SETTINGS = ["noweights_e30_plateau",
                  "resnet18_noweights_e15_plateau_lr0.0001"]
SEEDS = ["", "_seed1", "_seed2"]


def copied_test_files(dup_path):
    """{(class, file)} of test images with an identical copy in train or val."""
    groups = {}
    with open(dup_path, newline="") as f:
        for r in csv.DictReader(f):
            groups.setdefault(r["group"], []).append(r)
    copied = set()
    for rows in groups.values():
        if any(r["split"] in ("train", "val") for r in rows):
            copied |= {(r["class"], r["file"]) for r in rows if r["split"] == "test"}
    return copied


def confusion_of(pairs):
    m = [[0] * len(CLASSES) for _ in CLASSES]
    for t, p in pairs:
        m[t][p] += 1
    return m


def acc_f1(m):
    total = sum(map(sum, m))
    acc = sum(m[i][i] for i in range(len(m))) / total if total else 0.0
    f1s = []
    for c in range(len(m)):
        tp = m[c][c]
        rec = tp / sum(m[c]) if sum(m[c]) else 0.0
        col = sum(row[c] for row in m)
        prec = tp / col if col else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return acc, sum(f1s) / len(f1s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=None,
                        help="run names to evaluate (default: every seed of "
                             "the two final settings)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true",
                        help="re-evaluate runs that already have test results")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    runs = args.runs or [s + seed for s in FINAL_SETTINGS for seed in SEEDS]
    missing = [r for r in runs if not (results_dir / f"{r}_best.pt").exists()]
    if missing:
        print("Checkpoints not found:", ", ".join(missing))
        return 1
    dup_path = root / "splits" / "duplicates.csv"
    if not dup_path.exists():
        print("splits/duplicates.csv not found. Run src/make_manifest.py first.")
        return 1
    copied = copied_test_files(dup_path)

    test_files = list_files(root / "data" / "test")
    if test_files is None:
        return 1
    items, is_copied = [], []
    for idx, expression in enumerate(CLASSES):
        for p in test_files[expression]:
            items.append((p, idx))
            is_copied.append((expression, p.name) in copied)
    print(f"test images: {len(items)}  with a copy in train/val: "
          f"{sum(is_copied)}  clean: {len(items) - sum(is_copied)}")
    print("Test set: final evaluation. Do not use these results to pick "
          "another model or retrain.\n")

    device = torch.device("cpu")
    loader = DataLoader(FERDataset(items), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    for run in runs:
        out_json = results_dir / f"test_{run}_metrics.json"
        if out_json.exists() and not args.overwrite:
            print(f"{run}: already evaluated, skipped ({out_json.name} exists).")
            continue
        model = build_model(model_name_for_run(run), pretrained=False).to(device)
        model.load_state_dict(torch.load(results_dir / f"{run}_best.pt",
                                         map_location=device))
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in loader:
                preds.extend(model(x.to(device)).argmax(dim=1).tolist())
        pairs = [(lab, p) for (_, lab), p in zip(items, preds)]
        conf = confusion_of(pairs)
        conf_clean = confusion_of([pr for pr, c in zip(pairs, is_copied) if not c])
        acc, f1 = acc_f1(conf)
        acc_c, f1_c = acc_f1(conf_clean)
        metrics = {
            "experiment": run, "model": model_name_for_run(run),
            "checkpoint": f"results/{run}_best.pt",
            "test_total": len(items), "test_clean_total": sum(map(sum, conf_clean)),
            "test_accuracy": acc, "test_macro_f1": f1,
            "test_accuracy_clean": acc_c, "test_macro_f1_clean": f1_c,
            "per_class_recall": {c: conf[i][i] / sum(conf[i])
                                 for i, c in enumerate(CLASSES)},
            "confusion": conf, "confusion_clean": conf_clean,
            "confusion_rows_true_cols_pred": CLASSES,
            "note": "Final V2 test evaluation; settings chosen on validation only. "
                    "The test set was used once before, in V1.",
        }
        out_json.write_text(json.dumps(metrics, indent=2))
        with open(results_dir / f"test_{run}_confusion.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["true \\ pred"] + CLASSES)
            for i, c in enumerate(CLASSES):
                writer.writerow([c] + conf[i])
        print(f"{run:45s} acc {acc:.4f} (clean {acc_c:.4f})  "
              f"macro-F1 {f1:.4f} (clean {f1_c:.4f})")

    # Summary over every run that has test results, grouped by setting.
    rows = []
    for p in sorted(results_dir.glob("test_*_metrics.json")):
        m = json.loads(p.read_text())
        if "test_accuracy_clean" not in m:
            continue  # V1 file, different format
        rows.append(m)
    if not rows:
        return 0
    groups = {}
    for m in rows:
        groups.setdefault(re.sub(r"_seed\d+$", "", m["experiment"]), []).append(m)
    out = results_dir / "test_summary.csv"
    keys = ["test_accuracy", "test_accuracy_clean", "test_macro_f1",
            "test_macro_f1_clean"]
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "n_seeds"] + [f"{k}_{s}" for k in keys
                                                  for s in ("mean", "sd")])
        print("\nBy setting (mean +/- sd across seeds):")
        for setting, ms in groups.items():
            stats = []
            for k in keys:
                vals = [m[k] for m in ms]
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                stats += [round(statistics.mean(vals), 4), round(sd, 4)]
            writer.writerow([setting, len(ms)] + stats)
            print(f"  {setting:42s} n={len(ms)}  acc {stats[0]:.4f} +/- {stats[1]:.4f}"
                  f"  clean {stats[2]:.4f}  macro-F1 {stats[4]:.4f} +/- {stats[5]:.4f}")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
