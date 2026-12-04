#!/usr/bin/env python
"""Score the test block with the settings re-chosen on targets 36 to 54.

Usage:
    python scripts/reselect.py                 # writes docs/results/reselection/chosen.csv
    python scripts/analyze_reselection.py

Design: docs/superpowers/specs/2026-11-16-reselection.md. Reads chosen.csv, and at h = 1, 5
and 20 scores every family's re-chosen setting against the re-chosen bar on identical
slices, the same way scripts/analyze_bar.py does (subject-bootstrap SEs, paired differences
with 95% intervals). A family whose setting did not change reads the files analyze_bar.py
reads. DriftIRT's re-chosen setting comes from models_reselect_drift_ext_h1 (h = 1) and
models_reselect_drift_best_h{5,20}, and the Fluid-anchored BKT's from
models_reselect_bktF_ext_h1 and models_reselect_bktF_best_h{5,20}; the earlier setting of
each changed family is kept in every table so the two can be compared directly.

Writes h{1,5,20}_scores.csv, h{1,5,20}_paired_differences.csv and analysis.txt to
docs/results/reselection/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bar as ab

from llm_kt.evaluate import align_slices

OUT = ab.REPO_ROOT / "docs" / "results" / "reselection"
PRIMARY = "chosen, primary 36-54"
SCOPES = ("test",)
CLEAN = ("Earlier-cutoff robustness check: selected on targets 36 to 54 from grids shaped on targets 56 to 74; "
         "test block previously examined. Rows for an earlier setting keep their selection on targets 56 to 74.")


def new_file(family: str, h: int) -> Path:
    if family == "DriftIRT":
        return ab.PROC / ("models_reselect_drift_ext_h1.parquet" if h == 1 else f"models_reselect_drift_best_h{h}.parquet")
    if family == "BKT, Fluid anchor":
        return ab.PROC / ("models_reselect_bktF_ext_h1.parquet" if h == 1 else f"models_reselect_bktF_best_h{h}.parquet")
    raise SystemExit(f"{family} changed but no re-fitted files are wired up for it")


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 50)
    sys.stdout = ab._Tee(OUT / "analysis.txt")
    chosen = pd.read_csv(OUT / "chosen.csv").set_index("family")
    current = {"bar": None, "T-SKIRT": ab.TSKIRT, "DriftIRT": ab.DRIFT,
               "BKT, skill anchor": ab.BKT_SKILL, "BKT, Fluid anchor": ab.BKT_FLUID}
    bar = chosen.loc["bar", PRIMARY]
    print("Re-selection on targets 36 to 54, horizon 1 (docs/superpowers/specs/2026-11-16-reselection.md)")
    print(chosen[["current", PRIMARY, "changed", "edge"]].to_string())
    if chosen.loc["bar", "changed"]:
        raise SystemExit("the bar changed; its h = 5 and 20 files need refitting first")
    changed = {f: chosen.loc[f, PRIMARY] for f in current if f != "bar" and chosen.loc[f, "changed"]}

    for h in ab.HORIZONS:
        files = ab.sources(h, bar) + [(new_file(f, h), [name]) for f, name in changed.items()]
        raw = ab.load(files)
        skills = set(raw.loc[raw["predictor"] == bar, "skill"])
        df, dropped = align_slices(raw[raw["skill"].isin(skills)])
        if dropped["n_dropped"].sum():
            raise SystemExit(f"h={h}: predictors are not scored on identical slices\n{dropped}")
        order = [ab.COPY_LAST, ab.ITEM_MEAN, bar, ab.TSKIRT, ab.DRIFT, *changed.values(), ab.BKT_SKILL, ab.BKT_FLUID]
        present = [p for p in order if p in set(df["predictor"])]
        origins = sorted(set(df.loc[df["block"] == "test", "origin_idx"]))
        print(f"\n{'=' * 100}\nHorizon {h}. Test forecast origins {origins[0]} to {origins[-1]}. {CLEAN}\n{'=' * 100}")
        scores = ab.score_table(df, present, scopes=SCOPES)
        scores.to_csv(OUT / f"h{h}_scores.csv", index=False)
        print(scores.set_index(["scope", "predictor"])[["n", "log_loss", "log_loss_se", "auc", "auc_se"]].round(4).to_string())
        pairs = [(p, bar) for p in present if p != bar] + [(new, current[f]) for f, new in changed.items()]
        diffs = ab.paired_table(df, pairs, scopes=SCOPES)
        diffs["reading"] = [ab.verdict(lo, hi, m) for lo, hi, m in zip(diffs["ci_low"], diffs["ci_high"], diffs["metric"])]
        diffs.to_csv(OUT / f"h{h}_paired_differences.csv", index=False)
        print(f"\nh={h} test block, paired differences a minus b (95% interval; negative log-loss / positive AUC favour a)")
        print(diffs.set_index(["a", "b", "metric"])[["diff", "se", "ci_low", "ci_high", "n_slices", "reading"]].round(4).to_string())
    print(f"\nWrote the tables and analysis.txt to {OUT}")


if __name__ == "__main__":
    main()
