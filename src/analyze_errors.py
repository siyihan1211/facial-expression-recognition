"""Error analysis for one FER confusion-matrix CSV.

Reads a CSV written by src/train_baseline.py or src/train_experiment.py:
first column is the true class, remaining columns are predicted classes,
in CLASSES order. Prints per-class recall, which classes the model
actually predicts, and the most common confusions (true -> predicted).

The comparison with reported human confusion patterns is NOT computed
here: it needs a cited human study, and this script invents none. Use
the printed top confusions as the input to that write-up, and keep
"expression visible in an image" separate from "real inner state".

Usage (from the repo root, no torch needed):
  python src/analyze_errors.py
  python src/analyze_errors.py --csv results/aug_confusion.csv
  python src/analyze_errors.py --csv results/aug_confusion.csv --out results/aug_analysis.txt
"""

import argparse
import csv
from pathlib import Path

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--csv", type=str,
                        default=str(root / "results" / "baseline_confusion.csv"),
                        help="confusion-matrix CSV to analyze")
    parser.add_argument("--out", type=str, default=None,
                        help="also write the report to this text file")
    args = parser.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0][1:]
    if header != CLASSES:
        raise SystemExit(f"Unexpected header {header}, expected {CLASSES}")
    labels = [r[0] for r in rows[1:]]
    if labels != CLASSES:
        raise SystemExit(f"Unexpected row labels {labels}, expected {CLASSES}")
    matrix = [[int(v) for v in r[1:]] for r in rows[1:]]

    total = sum(sum(r) for r in matrix)
    correct = sum(matrix[i][i] for i in range(7))
    lines = []
    lines.append(f"Confusion matrix: {args.csv} (rows = true, columns = predicted)")
    lines.append(f"Total: {total} images. Correct: {correct}. "
                 f"Accuracy: {correct / total:.4f}.")
    lines.append("")
    lines.append("Per-class recall (correct / total):")
    for i, expression in enumerate(CLASSES):
        row_total = sum(matrix[i])
        lines.append(f"  {expression:10s} {matrix[i][i]:4d}/{row_total:4d} "
                     f"= {matrix[i][i] / row_total:.4f}")
    lines.append("")
    lines.append("Predicted totals (what the model actually outputs):")
    col_totals = [sum(matrix[i][j] for i in range(7)) for j in range(7)]
    for j, expression in enumerate(CLASSES):
        lines.append(f"  {expression:10s} {col_totals[j]:4d} "
                     f"({col_totals[j] / total * 100:.1f}%)")
    lines.append("")
    lines.append("Most common confusions (true -> predicted, off-diagonal):")
    pairs = []
    for i in range(7):
        for j in range(7):
            if i != j and matrix[i][j]:
                pairs.append((matrix[i][j], CLASSES[i], CLASSES[j],
                              matrix[i][j] / sum(matrix[i])))
    pairs.sort(reverse=True)
    for count, true, pred, share in pairs:
        lines.append(f"  {true} -> {pred}: {count} "
                     f"({share * 100:.1f}% of {true})")
    lines.append("")
    lines.append("Each true class's most common mistake:")
    for i, expression in enumerate(CLASSES):
        mistakes = [(matrix[i][j], CLASSES[j]) for j in range(7) if j != i]
        count, pred = max(mistakes)
        lines.append(f"  {expression} -> {pred} "
                     f"({count}, {count / sum(matrix[i]) * 100:.1f}% of {expression})")
    lines.append("")
    lines.append("For the write-up: compare the pairs above with the human "
                 "confusion patterns in your cited source.")
    lines.append("Do not claim the model feels anything, and do not use "
                 "this for decisions about people.")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n")
        print(f"\nWrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
