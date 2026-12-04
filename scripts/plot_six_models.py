#!/usr/bin/env python
"""Figure for the six-model comparison: each row's test-block difference from Baseline*.

Usage:
    python scripts/plot_six_models.py

Reads docs/results/six_models/paired_differences.csv (written by analyze_six_models.py)
and draws nothing that is not in it: for every model, the paired difference of each
selected learner row and of Baseline from Baseline*, with its 95% interval, for log-loss
(left) and AUC (right). No result file is read and nothing is rescored.

Writes docs/figures/six_models_h1.png. Design: spec 2026-11-20-six-model-comparison.md §4.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE = REPO_ROOT / "docs" / "results" / "six_models" / "paired_differences.csv"
OUT = REPO_ROOT / "docs" / "figures" / "six_models_h1.png"

# colours shared with analyze_bar.py, so a family keeps its colour across figures
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

MODELS = {"olmo2-7b": "OLMo-2 7B", "olmo1-7b": "OLMo-1 7B", "pythia-7b": "Pythia 6.9B",
          "pythia-3b": "Pythia 2.8B", "amber-7b": "Amber 7B", "k2-65b": "K2 65B"}

# row -> (contrast in the table, sign applied to it, colour, marker face filled, legend label).
# A variant of a family keeps the family's colour and gets an open marker: the
# learned-discrimination row of T-SKIRT, and BKT restricted to its settings without recency.
ROWS = {
    "DriftIRT": ("DriftIRT minus Baseline*", 1, "#eb6834", True, "DriftIRT"),
    "BKT": ("BKT minus Baseline*", 1, "#1baf7a", True, "BKT"),
    "BKT without recency": ("BKT without recency minus Baseline*", 1, "#1baf7a", False, "BKT without recency"),
    "T-SKIRT": ("T-SKIRT minus Baseline*", 1, "#2a78d6", True, "T-SKIRT (discrimination fixed)"),
    "T-SKIRT, learned discrimination": ("T-SKIRT, learned discrimination minus Baseline*", 1, "#2a78d6", False,
                                        "T-SKIRT, learned discrimination"),
    "Baseline": ("Baseline* minus Baseline", -1, MUTED, True, "Baseline (item average, equal weights)"),
}
PANELS = (
    ("log_loss", "Test-block log-loss: row minus Baseline*", "difference in log-loss", "better than Baseline*",
     "worse than Baseline*"),
    ("auc", "Test-block AUC: row minus Baseline*", "difference in AUC", "worse than Baseline*",
     "better than Baseline*"),
)
NO_DIFFERENCE = "no demonstrated difference"


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def points(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One row per (model, figure row): difference from Baseline* and its interval."""
    out = []
    for name, (kind, sign, *_rest) in ROWS.items():
        t = table[(table["kind"] == kind) & (table["metric"] == metric)]
        for r in t.itertuples():
            low, high = sorted((sign * r.ci_low, sign * r.ci_high))
            out.append({"model": r.model, "row": name, "diff": sign * r.diff, "low": low, "high": high,
                        "reading": r.reading})
    return pd.DataFrame(out)


def main() -> None:
    table = pd.read_csv(TABLE)
    present = [name for name, (kind, *_rest) in ROWS.items() if (table["kind"] == kind).any()]
    missing = [m for m in MODELS if m not in set(table["model"])]
    if missing:
        raise SystemExit(f"Models missing from {TABLE.name}: {missing}")
    step = 0.8 / max(len(present), 4)   # the rows of one model share a band of height 1
    offsets = {name: (i - (len(present) - 1) / 2) * step for i, name in enumerate(present)}
    ypos = {m: i for i, m in enumerate(MODELS)}

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6 + 0.45 * max(len(present) - 4, 0)), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, title, xlabel, left_note, right_note) in zip(axes, PANELS, strict=True):
        pts = points(table, metric)
        style_axes(ax)
        for i in range(len(MODELS)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=INK_SECONDARY, alpha=0.035, linewidth=0)
        ax.axvline(0, color=INK, lw=1.5, ls="--")
        for name in present:
            _kind, _sign, color, filled, _label = ROWS[name]
            g = pts[pts["row"] == name]
            y = [ypos[m] + offsets[name] for m in g["model"]]
            ax.errorbar(g["diff"], y, xerr=[g["diff"] - g["low"], g["high"] - g["diff"]], color=color, lw=0,
                        elinewidth=2.0, marker="o", ms=6.5, mew=1.6, mec=color,
                        mfc=color if filled else SURFACE, capsize=0, zorder=3)
            for r, yy in zip(g.itertuples(), y, strict=True):
                if r.reading == NO_DIFFERENCE:
                    ax.annotate("n.d.", (r.high, yy), xytext=(5, 0), textcoords="offset points", va="center",
                                ha="left", fontsize=7, color=INK_SECONDARY)
        span = max(abs(pts["low"].min()), abs(pts["high"].max()))
        ax.set_xlim(pts["low"].min() - 0.08 * span, pts["high"].max() + 0.10 * span)
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels(list(MODELS.values()), fontsize=9, color=INK)
        ax.set_xlabel(xlabel, fontsize=8, color=INK_SECONDARY)
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=18)
        ax.text(0.0, 1.012, f"← {left_note}", transform=ax.transAxes, fontsize=7.5, color=INK_SECONDARY,
                ha="left", va="bottom")
        ax.text(1.0, 1.012, f"{right_note} →", transform=ax.transAxes, fontsize=7.5, color=INK_SECONDARY,
                ha="right", va="bottom")

    handles = [Line2D([0], [0], color=ROWS[n][2], lw=2.0, marker="o", ms=6.5, mew=1.6, mec=ROWS[n][2],
                      mfc=ROWS[n][2] if ROWS[n][3] else SURFACE, label=ROWS[n][4]) for n in present]
    handles.append(Line2D([0], [0], color=INK, lw=1.5, ls="--",
                          label="Baseline* (item average, recency-weighted, half-life 8)"))
    fig.legend(handles=handles, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.005),
               ncol=3, handlelength=2.2, columnspacing=2.0, labelcolor=INK_SECONDARY)
    fig.suptitle("Six models, MMLU, one checkpoint ahead: each row against Baseline* on the test block",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.94, "Points: paired difference; lines: 95% interval over the 57 subjects (bootstrap), exploratory and "
             "unadjusted; n.d. = interval includes zero.\nLog-loss is weighted by item count; AUC is the mean over "
             "(checkpoint, subject) slices. Both baselines use alpha = 1 (one pseudo-observation of smoothing).\n"
             "One setting per model and learner row, chosen on the validation block; every chosen setting is at an end "
             "of its grid.",
             fontsize=8, color=INK_SECONDARY, va="top")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.775, bottom=0.185, wspace=0.06)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
