"""Build one summary table from every training run's metrics JSON.

Reads results/*_metrics.json (full runs only; results/smoke/ is
skipped) and writes results/summary.csv, one row per run, so numbers
never have to be copied by hand. Macro-F1 and per-class recall are
computed from each run's validation confusion matrix. If a matching
test_<run>_metrics.json exists, its test accuracy is added.

experiments.csv is left as it is: it keeps the dated, hand-written
notes for each run. summary.csv is the source for the numbers.

Run from the repo root (any Python 3, no torch needed):
    python src/summarize_experiments.py
"""

from pathlib import Path
import csv
import json
import sys

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def scores(confusion):
    """Return (macro-F1, per-class recall list) from a 7x7 confusion matrix."""
    f1s, recalls = [], []
    for i in range(len(CLASSES)):
        tp = confusion[i][i]
        true_total = sum(confusion[i])
        pred_total = sum(row[i] for row in confusion)
        recall = tp / true_total if true_total else 0.0
        precision = tp / pred_total if pred_total else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1s.append(f1)
        recalls.append(recall)
    return sum(f1s) / len(f1s), recalls


def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    paths = sorted(p for p in results_dir.glob("*_metrics.json")
                   if not p.name.startswith("test_"))
    if not paths:
        print(f"No metrics files found in {results_dir}")
        return 1

    rows = []
    for path in paths:
        m = json.loads(path.read_text())
        if m.get("smoke"):
            continue
        run = path.name[: -len("_metrics.json")]
        macro_f1, recalls = scores(m["confusion"])
        test_path = results_dir / f"test_{run}_metrics.json"
        test_acc = ""
        if test_path.exists():
            test_acc = round(json.loads(test_path.read_text())["test_accuracy"], 4)
        row = {
            "run": run,
            "seed": m.get("seed", ""),
            "epochs": m.get("epochs", ""),
            "lr": m.get("lr", ""),
            "batch_size": m.get("batch_size", ""),
            "augment": m.get("augment", False),
            "weights": m.get("weight_mode")
            or ("inverse" if m.get("class_weights") is not None else "none"),
            "scheduler": m.get("scheduler", "none"),
            "best_epoch": m.get("best_epoch", ""),
            "val_acc": round(m["best_val_acc"], 4),
            "val_macro_f1": round(macro_f1, 4),
            "test_acc": test_acc,
        }
        for c, r in zip(CLASSES, recalls):
            row[f"recall_{c}"] = round(r, 2)
        rows.append(row)

    out = results_dir / "summary.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        test = f"  test {r['test_acc']}" if r["test_acc"] != "" else ""
        print(f"{r['run']:20s} val acc {r['val_acc']:.4f}  "
              f"macro-F1 {r['val_macro_f1']:.4f}{test}")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
