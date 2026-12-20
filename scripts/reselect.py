#!/usr/bin/env python
"""Re-choose every hyperparameter on targets up to 54 (an earlier-cutoff robustness check).

Usage:
    python scripts/reselect.py [--out-dir docs/results/reselection]

Design: docs/superpowers/specs/2026-11-16-reselection.md. Reads the stored horizon-1 grids
(every target 2 to 93 is scored in them), and for each family picks the setting with the
lowest log-loss on the selection window, targets 36 to 54. The same table is computed on
targets 2 to 54 as a sensitivity check and on the old validation block 56 to 74 for
reference. Nothing is refitted here and the test block is not read.

Grid-edge extensions (the design's edge rule) are picked up when present:
models_reselect_drift_ext_h1.parquet and models_reselect_bktF_ext_h1.parquet, from
run_models.py --tag reselect_drift_ext / reselect_bktF_ext. An edge is reported only for
parameters tuned on a numeric scale (q_theta, q_delta, prior variance, nu, tau, tau_a, kappa,
rho); the binary forecast switch and the Fluid ability pair are categorical.

Writes selection.csv (one row per family, window and candidate) and chosen.csv (one row per
family: current setting, re-chosen setting on each window, whether it sits on a grid edge).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from llm_kt.evaluate import summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC = REPO_ROOT / "data" / "processed"
BKT_DIR = REPO_ROOT / "docs" / "results" / "bkt"
RESULTS_DIR = REPO_ROOT / "docs" / "results" / "reselection"
FOCUS_MODEL = "olmo2-7b"
KAPPA_LIMIT = 1e5
WINDOWS = {"primary 36-54": (36, 54), "sensitivity 2-54": (2, 54), "old validation 56-74": (56, 74)}
PRIMARY = "primary 36-54"
CURRENT = {
    "bar": "item_mean_ewma_r0.9",
    "DriftIRT": "drift_irt_qt0.01_qd0.01_pv1_fv0_zres",
    "T-SKIRT": "tskirt_nu1_checkpoint_idx_recal_tau2_taua0.5",
    "BKT, skill anchor": "bkt_k0.1_r0.9_skill",
    "BKT, Fluid anchor": "bkt_k1_r0.9_fluid_lo-2_hi1",
}
TSKIRT_FILES = ["models_mmlu_h1", "models_mmlu_wide_h1", "models_mmlu_recal_h1", "models_mmlu_recal_a_h1",
                "models_sweep_taua0.25_h1", "models_sweep_taua0.5_h1", "models_sweep_taua1_h1"]
NUM = r"([0-9.e+-]+)"
BKT_RE = re.compile(rf"^bkt_k{NUM}_r{NUM}_(skill|fluid)")
KEYS = ["predictor", "model", "origin_idx", "target_idx", "skill"]


EXTENSIONS = {"DriftIRT": "models_reselect_drift_ext_h1.parquet", "BKT": "models_reselect_bktF_ext_h1.parquet"}
SCALE_PARAMS = ("qt", "qd", "pv", "nu", "taua", "tau", "k", "r")


def read(paths: list[Path]) -> pd.DataFrame:
    paths = [p for p in paths if p.exists()]
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    df = df[df["model"] == FOCUS_MODEL]
    if "horizon" in df:
        df = df[df["horizon"] == 1]
    return df.drop_duplicates(KEYS)


def families() -> dict[str, pd.DataFrame]:
    """{family: horizon-1 rows of its candidate settings}, per the design's candidate sets."""
    ewma = read([PROC / "models_ewma_grid_h1.parquet"])
    drift = read([PROC / "models_drift_grid_h1.parquet", PROC / EXTENSIONS["DriftIRT"]])
    tskirt = read([PROC / f"{f}.parquet" for f in TSKIRT_FILES])
    bkt = read([BKT_DIR / "models_bkt_grid_h1.parquet", PROC / EXTENSIONS["BKT"]])
    parsed = bkt["predictor"].map(lambda n: BKT_RE.match(n))
    bkt = bkt[parsed.notna()].copy()
    bkt["kappa"] = [float(BKT_RE.match(n).group(1)) for n in bkt["predictor"]]
    bkt["anchor"] = [BKT_RE.match(n).group(3) for n in bkt["predictor"]]
    free = bkt[bkt["kappa"] < KAPPA_LIMIT]
    return {
        "bar": ewma[ewma["predictor"].str.startswith("item_mean_ewma_r")],
        "DriftIRT": drift[drift["predictor"].str.startswith("drift_irt")],
        "T-SKIRT": tskirt[tskirt["predictor"].str.startswith("tskirt_") & ~tskirt["predictor"].str.contains("_cal_")],
        "BKT, skill anchor": free[free["anchor"] == "skill"],
        "BKT, Fluid anchor": free[free["anchor"] == "fluid"],
    }


def window_table(df: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    w = df[df["target_idx"].between(lo, hi)]
    return summarize(w, by=["predictor"]).sort_values("log_loss")[["predictor", "n", "log_loss", "auc"]]


def choose(table: pd.DataFrame, current: str) -> str:
    """Lowest window log-loss; an exact tie goes to the current setting."""
    best = table["log_loss"].min()
    tied = set(table.loc[table["log_loss"] == best, "predictor"])
    return current if current in tied else table.iloc[0]["predictor"]


def numbers(name: str) -> dict[str, float]:
    """Tuned numeric parameters in a predictor name, e.g. {'qt': 0.01, 'qd': 0.01, 'pv': 1}."""
    out = {}
    for key, val in re.findall(r"(?:^|_)(qt|qd|pv|fv|nu|taua|tau|k|r|lo|hi)(-?[0-9.]+(?:e[+-]?[0-9]+)?)", name):
        out[key] = float(val)
    return out


def edges(chosen: str, candidates: list[str]) -> str:
    """Parameters in which the chosen setting is the smallest or largest value in its grid."""
    grid = pd.DataFrame([numbers(c) for c in candidates])
    mine = numbers(chosen)
    hits = []
    for k, v in mine.items():
        if k not in SCALE_PARAMS:
            continue
        vals = grid[k].dropna()
        if vals.nunique() < 2:
            continue
        if v == vals.min():
            hits.append(f"{k} at lower edge ({v:g})")
        elif v == vals.max():
            hits.append(f"{k} at upper edge ({v:g})")
    return "; ".join(hits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)

    rows, chosen = [], []
    for fam, df in families().items():
        cur = CURRENT[fam]
        cands = sorted(df["predictor"].unique())
        if cur not in cands:
            raise SystemExit(f"{fam}: current setting {cur} is not in its candidate set")
        counts = df.groupby("predictor").size()
        if counts.nunique() != 1:
            raise SystemExit(f"{fam}: candidates are scored on different numbers of slices")
        rec = {"family": fam, "n_candidates": len(cands), "current": cur}
        for wname, (lo, hi) in WINDOWS.items():
            t = window_table(df, lo, hi)
            t.insert(0, "window", wname)
            t.insert(0, "family", fam)
            rows.append(t)
            pick = choose(t, cur)
            ll = t.set_index("predictor")["log_loss"]
            rec[f"chosen, {wname}"] = pick
            rec[f"log-loss chosen, {wname}"] = ll[pick]
            rec[f"log-loss current, {wname}"] = ll[cur]
        rec["changed"] = rec[f"chosen, {PRIMARY}"] != cur
        rec["edge"] = edges(rec[f"chosen, {PRIMARY}"], cands)
        chosen.append(rec)

    sel = pd.concat(rows, ignore_index=True)
    ch = pd.DataFrame(chosen)
    sel.to_csv(args.out_dir / "selection.csv", index=False)
    ch.to_csv(args.out_dir / "chosen.csv", index=False)
    for rec in chosen:
        print(f"\n{rec['family']} ({rec['n_candidates']} candidates)")
        print(f"  current:                {rec['current']}")
        for wname in WINDOWS:
            print(f"  chosen, {wname:22s} {rec[f'chosen, {wname}']}  "
                  f"(log-loss {rec[f'log-loss chosen, {wname}']:.4f}; current {rec[f'log-loss current, {wname}']:.4f})")
        print(f"  changed on the primary window: {rec['changed']}" + (f"; {rec['edge']}" if rec["edge"] else ""))
    print(f"\nWrote selection.csv and chosen.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
