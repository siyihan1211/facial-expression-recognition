"""Draw report figures from the metrics JSON files, as SVG (no extra packages).

For every full run in results/ (smoke runs are skipped) this writes:
  figures/<run>_curves.svg      train and validation accuracy per epoch
  figures/<run>_confusion.svg   validation confusion matrix, each row
                                normalized to 100% (row = true class)
and one comparison figure:
  figures/val_accuracy_all_runs.svg  validation accuracy per epoch, all runs

SVG files open in any browser and can be placed in a README, a report
or a poster without losing sharpness.

Run from the repo root (any Python 3, no torch needed):
    python src/make_figures.py
"""

from pathlib import Path
import json
import sys

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Categorical colors in fixed order (light mode); text and grid in neutral grays.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
# Sequential blue ramp, light -> dark, for the confusion matrix.
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
        "#2370cd", "#1757ac", "#0e3d7e"]
FONT = "font-family='Helvetica, Arial, sans-serif'"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def line_chart(title, series, path, y_max=None):
    """series: list of (name, color, [values per epoch])."""
    longest = max(len(name) for name, _, _ in series)
    left, right, top, bottom = 60, 110 + 7 * longest, 50, 50
    w, h = 520 + right, 420
    pw, ph = w - left - right, h - top - bottom
    n = max(len(v) for _, _, v in series)
    top_val = y_max or max(max(v) for _, _, v in series)
    y_hi = min(1.0, (int(top_val * 10) + 1) / 10)
    x = lambda i: left + (pw * i / (n - 1) if n > 1 else pw / 2)
    y = lambda v: top + ph * (1 - v / y_hi)

    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
           f"viewBox='0 0 {w} {h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='#ffffff'/>",
           f"<text x='{left}' y='28' font-size='16' font-weight='600' "
           f"fill='{TEXT}'>{esc(title)}</text>"]
    steps = int(round(y_hi * 10))
    for k in range(steps + 1):
        v = k / 10
        out.append(f"<line x1='{left}' x2='{left + pw}' y1='{y(v):.1f}' "
                   f"y2='{y(v):.1f}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{left - 8}' y='{y(v) + 4:.1f}' font-size='11' "
                   f"text-anchor='end' fill='{TEXT_2}'>{v:.1f}</text>")
    tick = 1 if n <= 10 else 5
    for i in range(n):
        ep = i + 1
        if ep == 1 or ep % tick == 0:
            out.append(f"<text x='{x(i):.1f}' y='{top + ph + 18}' font-size='11' "
                       f"text-anchor='middle' fill='{TEXT_2}'>{ep}</text>")
    out.append(f"<text x='{left + pw / 2}' y='{h - 10}' font-size='12' "
               f"text-anchor='middle' fill='{TEXT_2}'>Epoch</text>")
    out.append(f"<text x='16' y='{top + ph / 2}' font-size='12' fill='{TEXT_2}' "
               f"text-anchor='middle' transform='rotate(-90 16 {top + ph / 2})'>"
               f"Accuracy</text>")

    for name, color, vals in series:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' "
                   f"stroke-width='2' stroke-linejoin='round' stroke-linecap='round'/>")
        best = max(range(len(vals)), key=lambda i: vals[i])
        out.append(f"<circle cx='{x(best):.1f}' cy='{y(vals[best]):.1f}' r='4' "
                   f"fill='{color}' stroke='#ffffff' stroke-width='2'/>")

    # Legend on the right: color key + name + best value (text in text color).
    for k, (name, color, vals) in enumerate(series):
        ly = top + 10 + k * 22
        out.append(f"<line x1='{left + pw + 16}' x2='{left + pw + 34}' y1='{ly}' "
                   f"y2='{ly}' stroke='{color}' stroke-width='3' stroke-linecap='round'/>")
        out.append(f"<text x='{left + pw + 40}' y='{ly + 4}' font-size='12' "
                   f"fill='{TEXT}'>{esc(name)} "
                   f"<tspan fill='{TEXT_2}'>max {max(vals):.3f}</tspan></text>")
    out.append("</svg>")
    path.write_text("\n".join(out))


def confusion_chart(title, confusion, path):
    w, h = 560, 520
    left, top, cell = 110, 80, 56
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
           f"viewBox='0 0 {w} {h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='#ffffff'/>",
           f"<text x='20' y='28' font-size='16' font-weight='600' fill='{TEXT}'>"
           f"{esc(title)}</text>",
           f"<text x='20' y='48' font-size='12' fill='{TEXT_2}'>Rows: true class. "
           f"Columns: predicted class. Each row sums to 100%.</text>"]
    for j, c in enumerate(CLASSES):
        cx = left + j * cell + cell / 2
        out.append(f"<text x='{cx}' y='{top - 8}' font-size='11' fill='{TEXT_2}' "
                   f"text-anchor='middle'>{c}</text>")
    for i, c in enumerate(CLASSES):
        row = confusion[i]
        total = sum(row) or 1
        cy = top + i * cell
        out.append(f"<text x='{left - 8}' y='{cy + cell / 2 + 4}' font-size='11' "
                   f"fill='{TEXT_2}' text-anchor='end'>{c}</text>")
        for j, v in enumerate(row):
            share = v / total
            step = min(len(RAMP) - 1, int(round(share * (len(RAMP) - 1) / 0.8)))
            fill = RAMP[step]
            ink = "#ffffff" if step >= 4 else TEXT
            cx = left + j * cell
            out.append(f"<rect x='{cx + 1}' y='{cy + 1}' width='{cell - 2}' "
                       f"height='{cell - 2}' rx='4' fill='{fill}' "
                       f"stroke='{GRID if step == 0 else fill}'/>")
            out.append(f"<text x='{cx + cell / 2}' y='{cy + cell / 2 + 4}' "
                       f"font-size='11' text-anchor='middle' fill='{ink}'>"
                       f"{share * 100:.0f}%</text>")
    out.append(f"<text x='{left + 3.5 * cell}' y='{top + 7 * cell + 28}' "
               f"font-size='12' text-anchor='middle' fill='{TEXT_2}'>"
               f"Predicted class</text>")
    out.append("</svg>")
    path.write_text("\n".join(out))


def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    out_dir = root / "figures"
    out_dir.mkdir(exist_ok=True)
    runs = []
    for p in sorted(results_dir.glob("*_metrics.json")):
        if p.name.startswith("test_"):
            continue
        m = json.loads(p.read_text())
        if m.get("smoke"):
            continue
        run = p.name[: -len("_metrics.json")]
        runs.append((run, m))
        hist = m["history"]
        line_chart(f"{run}: accuracy per epoch",
                   [("validation", SERIES[0], [e["val_acc"] for e in hist]),
                    ("train", SERIES[1], [e["train_acc"] for e in hist])],
                   out_dir / f"{run}_curves.svg")
        confusion_chart(f"{run}: validation confusion (best epoch "
                        f"{m['best_epoch']})", m["confusion"],
                        out_dir / f"{run}_confusion.svg")
        print(f"Saved: figures/{run}_curves.svg, figures/{run}_confusion.svg")

    if not runs:
        print(f"No metrics files found in {results_dir}")
        return 1
    # The comparison figure shows one run per setting (the seed-42 run),
    # so extra seeds do not crowd it.
    main_runs = [(run, m) for run, m in runs if "_seed" not in run]
    if len(main_runs) > len(SERIES):
        print(f"{len(main_runs)} settings: comparison figure shows the first "
              f"{len(SERIES)}.")
    line_chart("Validation accuracy per epoch, all settings (seed 42)",
               [(run, SERIES[k], [e["val_acc"] for e in m["history"]])
                for k, (run, m) in enumerate(main_runs[: len(SERIES)])],
               out_dir / "val_accuracy_all_runs.svg")
    print("Saved: figures/val_accuracy_all_runs.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
