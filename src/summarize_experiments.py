"""Build one summary table from every training run's metrics JSON.

Reads results/*_metrics.json (full runs only; results/smoke/ is
skipped) and writes results/summary.csv, one row per run, so numbers
never have to be copied by hand. Macro-F1 and per-class recall are
computed from each run's validation confusion matrix. If a matching
test_<run>_metrics.json exists, its test accuracy is added.

Runs that differ only in seed (e.g. noweights_e30, noweights_e30_seed1,
noweights_e30_seed2) are also grouped into results/summary_by_setting.csv
with the mean and standard deviation across seeds. If
results/val_clean_summary.csv exists (from src/evaluate_val.py), the
clean validation accuracy is averaged too.

experiments.csv is left as it is: it keeps the dated, hand-written
notes for each run. summary.csv is the source for the numbers.

Run from the repo root (any Python 3, no torch needed):
    python src/summarize_experiments.py
"""

from pathlib import Path
import csv
import json
import re
import statistics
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


def mean_sd(values):
    if not values:
        return "", ""
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(statistics.mean(values), 4), round(sd, 4)


def write_groups(rows, results_dir):
    """Average runs that differ only in seed; write summary_by_setting.csv."""
    clean = {}
    clean_path = results_dir / "val_clean_summary.csv"
    if clean_path.exists():
        with open(clean_path, newline="") as f:
            for r in csv.DictReader(f):
                clean[r["run"]] = float(r["val_acc_clean"])

    groups = {}
    for r in rows:
        setting = re.sub(r"_seed\d+$", "", r["run"])
        groups.setdefault(setting, []).append(r)

    out_rows = []
    for setting, runs in groups.items():
        acc_m, acc_sd = mean_sd([r["val_acc"] for r in runs])
        f1_m, f1_sd = mean_sd([r["val_macro_f1"] for r in runs])
        cl = [clean[r["run"]] for r in runs if r["run"] in clean]
        cl_m, cl_sd = mean_sd(cl)
        out_rows.append({
            "setting": setting, "n_seeds": len(runs),
            "seeds": " ".join(str(r["seed"]) for r in runs),
            "val_acc_mean": acc_m, "val_acc_sd": acc_sd,
            "val_macro_f1_mean": f1_m, "val_macro_f1_sd": f1_sd,
            "val_acc_clean_mean": cl_m, "val_acc_clean_sd": cl_sd,
            "n_clean_scored": len(cl),
        })

    out = results_dir / "summary_by_setting.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print("By setting (mean +/- sd across seeds):")
    for r in out_rows:
        if r["n_seeds"] > 1:
            print(f"  {r['setting']:24s} n={r['n_seeds']}  "
                  f"val acc {r['val_acc_mean']:.4f} +/- {r['val_acc_sd']:.4f}  "
                  f"macro-F1 {r['val_macro_f1_mean']:.4f} +/- "
                  f"{r['val_macro_f1_sd']:.4f}")
    print(f"Saved: {out}\n")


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
            "model": m.get("model", "smallcnn"),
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

    write_groups(rows, results_dir)

    for r in rows:
        test = f"  test {r['test_acc']}" if r["test_acc"] != "" else ""
        print(f"{r['run']:20s} val acc {r['val_acc']:.4f}  "
              f"macro-F1 {r['val_macro_f1']:.4f}{test}")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
