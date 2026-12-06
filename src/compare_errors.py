"""Compare the error patterns of SmallCNN and ResNet18 (RQ3).

Question: does the stronger model reduce SmallCNN's typical errors
(angry -> sad, fear -> sad, disgust never predicted), and does a
human-like anger <-> disgust confusion appear once disgust is predicted?

Uses the validation confusion matrices already saved in each run's
metrics JSON (no torch, no test data). Each matrix is row-normalized
(share of the true class), then averaged over seeds.

Outputs:
  results/error_comparison_recall.csv  per-class recall, mean and sd
  results/error_comparison_pairs.csv   every true -> predicted pair
  printed summary of the largest SmallCNN errors and pairs of interest

Run from the repo root (any Python 3):
    python src/compare_errors.py
    python src/compare_errors.py --a noweights_e30_plateau --b resnet18_noweights_e15_plateau_lr0.0001
"""

from pathlib import Path
import argparse
import csv
import json
import re
import statistics
import sys

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
PAIRS_OF_INTEREST = [
    ("angry", "sad"), ("fear", "sad"), ("disgust", "sad"), ("sad", "neutral"),
    ("fear", "surprise"), ("surprise", "fear"),
    ("angry", "disgust"), ("disgust", "angry"),
]


def load_setting(results_dir, setting):
    """Row-normalized validation confusion matrices for every seed of a setting."""
    pattern = re.compile(re.escape(setting) + r"(_seed\d+)?_metrics\.json$")
    mats = []
    for p in sorted(results_dir.glob(f"{setting}*_metrics.json")):
        if not pattern.fullmatch(p.name):
            continue
        m = json.loads(p.read_text())
        if m.get("smoke"):
            continue
        conf = m["confusion"]
        mats.append([[v / (sum(row) or 1) for v in row] for row in conf])
    return mats


def mean_sd(values):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), sd


def cell(mats, i, j):
    return mean_sd([m[i][j] for m in mats])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="noweights_e30_plateau",
                        help="first setting (default: best SmallCNN)")
    parser.add_argument("--b", default="resnet18_noweights_e15_plateau_lr0.0001",
                        help="second setting (default: ResNet18)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    a, b = load_setting(results_dir, args.a), load_setting(results_dir, args.b)
    if not a or not b:
        print(f"Missing runs: {args.a} ({len(a)} found), {args.b} ({len(b)} found)")
        return 1
    print(f"A = {args.a} ({len(a)} seeds)")
    print(f"B = {args.b} ({len(b)} seeds)")
    print("Validation set. Shares are of the true class, averaged over seeds.\n")

    rec_rows = []
    print(f"{'class':10s} {'A recall':>16s} {'B recall':>16s} {'change':>8s}")
    for i, c in enumerate(CLASSES):
        am, asd = cell(a, i, i)
        bm, bsd = cell(b, i, i)
        rec_rows.append({"class": c, "a_mean": round(am, 4), "a_sd": round(asd, 4),
                         "b_mean": round(bm, 4), "b_sd": round(bsd, 4),
                         "change": round(bm - am, 4)})
        print(f"{c:10s} {am:7.3f} +/- {asd:.3f} {bm:7.3f} +/- {bsd:.3f} "
              f"{bm - am:+8.3f}")

    pair_rows = []
    for i, t in enumerate(CLASSES):
        for j, p in enumerate(CLASSES):
            if i == j:
                continue
            am, asd = cell(a, i, j)
            bm, bsd = cell(b, i, j)
            pair_rows.append({"true": t, "pred": p,
                              "a_mean": round(am, 4), "a_sd": round(asd, 4),
                              "b_mean": round(bm, 4), "b_sd": round(bsd, 4),
                              "change": round(bm - am, 4)})

    def show(rows, title):
        print(f"\n{title}")
        print(f"{'true -> predicted':22s} {'A':>7s} {'B':>7s} {'change':>8s}")
        for r in rows:
            print(f"{r['true'] + ' -> ' + r['pred']:22s} {r['a_mean']:7.3f} "
                  f"{r['b_mean']:7.3f} {r['change']:+8.3f}")

    show(sorted(pair_rows, key=lambda r: r["a_mean"], reverse=True)[:8],
         "Largest errors of A, and the same pairs in B:")
    lookup = {(r["true"], r["pred"]): r for r in pair_rows}
    show([lookup[k] for k in PAIRS_OF_INTEREST],
         "Pairs of interest (typical SmallCNN errors and human-reported pairs):")

    for name, rows in (("recall", rec_rows), ("pairs", pair_rows)):
        out = results_dir / f"error_comparison_{name}.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {out}" if name == "recall" else f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
