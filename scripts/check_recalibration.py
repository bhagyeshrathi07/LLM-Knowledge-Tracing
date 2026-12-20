#!/usr/bin/env python
"""Numerical checks of the recalibration fit on real histories, at the T-SKIRT grid's settings.

Usage:
    OMP_NUM_THREADS=1 python scripts/check_recalibration.py --model olmo2-7b [--learned] [--walk]

Train and validation blocks only: every origin used here has its target in one of those
blocks, and no test-block row is scored. For one model it writes
docs/results/six_models/numerical_checks/recalibration_<model>.csv with one row per
(origin, setting, check):

  tolerance   final T-SKIRT forecasts with the acceptance tolerance at 1e-4 against 1e-5
              (both from a zero start): largest forecast difference and the log-loss of each.
              The 1e-5 reference is allowed 20,000 steps; the working fit keeps its own limit.
  warm        fixed discrimination only: forecasts when the fit starts from the previous
              origin's solution against a zero start
  walk        (--walk) fixed discrimination only: validation-block slice scores from a run
              over the validation block alone against a run over train and validation

Forecasts are T-SKIRT's own predictions for the next checkpoint (nu 0.5), not the fitted
probabilities of the recalibration model. Design: spec 2026-11-20-six-model-comparison.md §7.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import llm_kt.recalibrate as recal
from llm_kt.evaluate import assign_blocks, evaluate
from llm_kt.metrics import log_loss
from llm_kt.static_irt import load_item_params
from llm_kt.tskirt import TSKIRT

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "docs" / "results" / "six_models" / "numerical_checks"
NU = 0.5
FIXED = [(4.0, None), (8.0, None), (16.0, None)]
LEARNED = [(2.0, 0.5), (4.0, 0.5)]
WORKING_MAX_STEPS = recal.MAX_STEPS


def forecast(params, history, target, tau, tau_a, tol, before=None):
    """T-SKIRT forecast for `target` with the acceptance tolerance set to `tol`.

    `before`: an earlier history to fit first, so that the fit on `history` starts from that
    solution (fixed discrimination only). Returns (p, diagnostics of the fit on `history`, seconds).
    """
    recal.STEP_TOL = tol
    # the tighter reference fit may take far more steps than the working limit allows
    recal.MAX_STEPS = WORKING_MAX_STEPS if tol >= 1e-4 else 20000
    recal._CACHE.clear()
    model = TSKIRT(params, nu=NU, recalibrate=True, tau=tau, tau_a=tau_a)
    if before is not None:
        model.predict(before, history[history["checkpoint_idx"] == history["checkpoint_idx"].max()])
    t0 = time.time()
    p = model.predict(history, target)
    return p, model.diagnostics[-1], time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--learned", action="store_true", help="also check the learned-discrimination settings")
    parser.add_argument("--walk", action="store_true", help="also compare validation-only and full-walk runs")
    args = parser.parse_args()

    r = pd.read_parquet(REPO_ROOT / "data" / "processed" / "fluid_responses.parquet",
                        filters=[("model", "==", args.model), ("benchmark", "==", "mmlu")])
    params = load_item_params()
    n_ckpt = int(r["checkpoint_idx"].max()) + 1
    blocks = assign_blocks(n_ckpt)
    # targets: the middle of the train block, the first validation target, the last validation target
    targets = [blocks["train"][1] // 2, blocks["val"][0], blocks["val"][1]]
    rows = []
    for target_idx in targets:
        origin = target_idx - 1
        history = r[r["checkpoint_idx"] <= origin]
        target_rows = r[r["checkpoint_idx"] == target_idx]
        target = target_rows.drop(columns=["correct"]).reset_index(drop=True)
        y = target_rows["correct"].to_numpy()
        for tau, tau_a in FIXED + (LEARNED if args.learned else []):
            base = {"model": args.model, "origin_idx": origin, "target_idx": target_idx, "tau": tau, "tau_a": tau_a}
            p4, d4, s4 = forecast(params, history, target, tau, tau_a, 1e-4)
            p5, d5, s5 = forecast(params, history, target, tau, tau_a, 1e-5)
            rows.append({**base, "check": "tolerance", "max_abs_dp": float(np.abs(p4 - p5).max()),
                         "log_loss_a": log_loss(y, p4), "log_loss_b": log_loss(y, p5), "seconds_a": s4, "seconds_b": s5,
                         "steps_a": d4["steps"], "steps_b": d5["steps"],
                         "residual_diag_a": d4["residual_diag"], "residual_joint_a": d4["residual_joint"],
                         "rejections_a": d4["rejections"], "objective_a": d4["objective"],
                         "objective_b": d5["objective"], "n_at_bound_a": d4["n_at_bound"],
                         "max_abs_delta_a": d4["max_abs_delta"]})
            print(f"{args.model} origin {origin} tau {tau:g} tau_a {tau_a}: tolerance 1e-4 vs 1e-5 max|dp| "
                  f"{rows[-1]['max_abs_dp']:.2e}, log-loss {rows[-1]['log_loss_a']:.6f} vs {rows[-1]['log_loss_b']:.6f}; "
                  f"{s4:.1f}s / {s5:.1f}s, {d4['steps']} / {d5['steps']} steps, joint residual "
                  f"{d4['residual_joint']:.1e}, at bound {d4['n_at_bound']}", flush=True)
            if tau_a is None:
                before = r[r["checkpoint_idx"] <= origin - 1]
                pw, dw, sw = forecast(params, history, target, tau, tau_a, 1e-4, before=before)
                assert dw["start"] == "previous origin", dw
                rows.append({**base, "check": "warm", "max_abs_dp": float(np.abs(pw - p4).max()),
                             "log_loss_a": log_loss(y, pw), "log_loss_b": log_loss(y, p4), "seconds_a": sw,
                             "seconds_b": s4, "steps_a": dw["steps"], "steps_b": d4["steps"],
                             "residual_diag_a": dw["residual_diag"], "residual_joint_a": dw["residual_joint"],
                             "rejections_a": dw["rejections"], "objective_a": dw["objective"],
                             "objective_b": d4["objective"]})
                print(f"    warm vs zero start: max|dp| {rows[-1]['max_abs_dp']:.2e}, log-loss {rows[-1]['log_loss_a']:.6f} "
                      f"vs {rows[-1]['log_loss_b']:.6f}; {sw:.1f}s, {dw['steps']} steps", flush=True)

    if args.walk:
        recal.STEP_TOL, recal.MAX_STEPS = 1e-4, WORKING_MAX_STEPS
        for tau in (4.0, 16.0):
            scores = {}
            for name, blocks_arg in (("val only", ["val"]), ("train and val", ["train", "val"])):
                recal._CACHE.clear()
                model = TSKIRT(params, nu=NU, recalibrate=True, tau=tau)
                res = evaluate(r, [model], min_history=2, horizon=1, blocks=blocks_arg)
                scores[name] = res[res["block"] == "val"].set_index(["target_idx", "skill"])["log_loss"].sort_index()
            diff = (scores["val only"] - scores["train and val"]).abs()
            rows.append({"model": args.model, "tau": tau, "tau_a": None, "check": "walk",
                         "max_abs_dp": np.nan, "max_abs_slice_log_loss_diff": float(diff.max()),
                         "log_loss_a": float(scores["val only"].mean()), "log_loss_b": float(scores["train and val"].mean())})
            print(f"{args.model} tau {tau:g}: validation-only vs full walk, largest slice log-loss difference "
                  f"{diff.max():.2e} over {len(diff)} slices", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"recalibration_{args.model}.csv"
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print(f"Wrote {OUT / name}")


if __name__ == "__main__":
    main()
