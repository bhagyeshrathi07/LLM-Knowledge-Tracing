#!/usr/bin/env python
"""Is DriftIRT's fixed-count update numerically adequate? All nine grid settings of one model.

Usage:
    OMP_NUM_THREADS=1 python scripts/check_driftirt.py --model olmo2-7b

DriftIRT's update at each checkpoint runs a fixed number of block-wise Newton steps
(3 rounds of 5). This compares it with `filter_update_exact`, the same update solved to
convergence (strictly concave problem, joint Newton steps, largest step below 1e-8), on
the train and validation blocks. No test-block target is forecast or scored. For every
grid setting it records:

  validation log-loss under each update, and so whether the validation ranking changes
  the largest difference between the two sets of forecasts over every train and validation
      target, and how many forecasts differ by more than 0.001
  the largest difference in any (target, subject) slice log-loss
  the largest difference in the filter state (ability and residual means) after the last
      validation origin
  the size of the exact joint Newton step at the point where the fixed-count update stopped,
      its largest value over all filtered checkpoints (how far from its optimum it stopped)

For the setting the fixed-count update selects, the last quantity is also recorded over the
whole history (filtering only; nothing is forecast), because the reported test-block rows
are produced by filtering through it.

Writes docs/results/six_models/numerical_checks/driftirt_<model>.csv.
Design: spec 2026-11-20-six-model-comparison.md §9.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_kt.drift_irt import DriftIRT
from llm_kt.evaluate import assign_blocks, evaluate, summarize
from llm_kt.static_irt import load_item_params

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "docs" / "results" / "six_models" / "numerical_checks"
GRID = [(qt, qd) for qt in (0.003, 0.01, 0.03) for qd in (0.003, 0.01, 0.03)]


class Recorder:
    """Passes calls through to a predictor and keeps every forecast, keyed by origin."""

    def __init__(self, model, label: str):
        self.model = model
        self.name = f"{model.name}|{label}"
        self.forecasts: dict[int, np.ndarray] = {}

    def predict(self, history, target, horizon=1):
        p = self.model.predict(history, target, horizon=horizon)
        self.forecasts[int(history["checkpoint_idx"].max())] = np.asarray(p, dtype=float)
        return p


def make(params, qt, qd, **kwargs) -> DriftIRT:
    return DriftIRT(params, q_theta=qt, q_delta=qd, delta_prior_var=1.0, forecast_var_scale=0.0,
                    residual_scale="probit", **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    r = pd.read_parquet(REPO_ROOT / "data" / "processed" / "fluid_responses.parquet",
                        filters=[("model", "==", args.model), ("benchmark", "==", "mmlu")])
    params = load_item_params()
    blocks = assign_blocks(int(r["checkpoint_idx"].max()) + 1)
    rows = []
    for qt, qd in GRID:
        fixed = Recorder(make(params, qt, qd, record_diagnostics=True), "fixed")
        exact = Recorder(make(params, qt, qd, exact_update=True), "exact")
        res = evaluate(r, [fixed, exact], min_history=2, horizon=1, blocks=["train", "val"])
        assert set(res["block"]) == {"train", "val"}
        val = summarize(res[res["block"] == "val"], by=["predictor"]).set_index("predictor")["log_loss"]
        wide = res.pivot(index=["target_idx", "skill"], columns="predictor", values="log_loss")
        dp = np.concatenate([np.abs(fixed.forecasts[o] - exact.forecasts[o]) for o in sorted(fixed.forecasts)])
        diag = pd.DataFrame(fixed.model.update_diagnostics)
        upto = diag[diag["checkpoint_idx"] <= blocks["val"][1] - 1]
        rows.append({
            "model": args.model, "q_theta": qt, "q_delta": qd, "setting": fixed.model.name,
            "val_log_loss_fixed": float(val[fixed.name]), "val_log_loss_exact": float(val[exact.name]),
            "max_abs_forecast_diff": float(dp.max()), "forecasts_differing_by_more_than_0.001": int((dp > 1e-3).sum()),
            "n_forecasts": len(dp),
            "max_abs_slice_log_loss_diff": float((wide[fixed.name] - wide[exact.name]).abs().max()),
            "max_abs_theta_state_diff": float(np.abs(fixed.model._theta_m - exact.model._theta_m).max()),
            "max_abs_delta_state_diff": float(np.abs(fixed.model._delta_m - exact.model._delta_m).max()),
            "max_joint_step_theta_at_fixed_stop": float(upto["max_joint_step_theta"].max()),
            "max_joint_step_delta_at_fixed_stop": float(upto["max_joint_step_delta"].max()),
        })
        print(f"{args.model} qt {qt:g} qd {qd:g}: val {rows[-1]['val_log_loss_fixed']:.6f} fixed / "
              f"{rows[-1]['val_log_loss_exact']:.6f} exact; max forecast diff {dp.max():.2e} "
              f"({rows[-1]['forecasts_differing_by_more_than_0.001']} of {len(dp)} above 0.001); max slice diff "
              f"{rows[-1]['max_abs_slice_log_loss_diff']:.2e}; state diff theta {rows[-1]['max_abs_theta_state_diff']:.2e} "
              f"delta {rows[-1]['max_abs_delta_state_diff']:.2e}; joint step at stop theta "
              f"{rows[-1]['max_joint_step_theta_at_fixed_stop']:.2e} delta {rows[-1]['max_joint_step_delta_at_fixed_stop']:.2e}",
              flush=True)
    t = pd.DataFrame(rows)
    t["rank_fixed"] = t["val_log_loss_fixed"].rank(method="first").astype(int)
    t["rank_exact"] = t["val_log_loss_exact"].rank(method="first").astype(int)
    best_fixed = t.sort_values(["val_log_loss_fixed", "setting"]).iloc[0]
    best_exact = t.sort_values(["val_log_loss_exact", "setting"]).iloc[0]
    margin = np.sort(t["val_log_loss_fixed"].to_numpy())
    # the selected setting, filtered through the whole history (nothing forecast or scored)
    full = make(params, best_fixed["q_theta"], best_fixed["q_delta"], record_diagnostics=True)
    full.fit(r)
    d = pd.DataFrame(full.update_diagnostics)
    t["selected_by_fixed"] = t["setting"] == best_fixed["setting"]
    t["selected_by_exact"] = t["setting"] == best_exact["setting"]
    t["full_history_max_joint_step_theta"] = np.where(t["selected_by_fixed"], d["max_joint_step_theta"].max(), np.nan)
    t["full_history_max_joint_step_delta"] = np.where(t["selected_by_fixed"], d["max_joint_step_delta"].max(), np.nan)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"driftirt_{args.model}.csv", index=False)
    print(f"{args.model}: selected by fixed {best_fixed['setting']}, by exact {best_exact['setting']}; ranking "
          f"{'unchanged' if (t['rank_fixed'] == t['rank_exact']).all() else 'CHANGED'}; margin between the two best "
          f"settings {margin[1] - margin[0]:.6f}; largest validation log-loss change {(t['val_log_loss_fixed'] - t['val_log_loss_exact']).abs().max():.2e}; "
          f"selected setting over the whole history: max joint step theta {d['max_joint_step_theta'].max():.2e}, "
          f"delta {d['max_joint_step_delta'].max():.2e}")
    print(f"Wrote {OUT / f'driftirt_{args.model}.csv'}")


if __name__ == "__main__":
    main()
