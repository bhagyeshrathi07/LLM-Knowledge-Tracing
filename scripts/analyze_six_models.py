#!/usr/bin/env python
"""Six-model comparison at horizon 1: select on validation, then report the test block.

Usage:
    python scripts/analyze_six_models.py

Design: docs/superpowers/specs/2026-11-20-six-model-comparison.md. Reads, for each model,
data/processed/models_six_base_<model>_h1.parquet and, for every family whose part of the
spec is frozen (FAMILIES), models_six_<tag>_<model>_h1.parquet with its run record and
solver diagnostics (written by the commands in §8, §11 and §13 of the spec).

Order of work, per the spec:
  1. Completeness gate per model (§4): the expected roster on the expected slices, with
     the right block labels and finite scores, or stop.
  2. Procedure gate per model: each family's files must come from the procedure the spec
     names (the run record's arguments are compared with the frozen ones, and all files
     of one procedure must come from the same source files), and its solver diagnostics
     must cover every fit and show every one accepted (§7, §11), or stop. BKT writes no
     solver diagnostics (§13), so its files pass on their run records alone.
  3. Selection from validation rows only (§3.3), written to selection.csv. The files are
     loaded whole, so this is a guarantee about what selection uses, not about what has
     been read.
  4. Test-block scores and paired differences for the baselines, the sensitivity rows and
     the selected setting of each family.

Writes selection.csv, scores.csv, paired_differences.csv and analysis.txt to
docs/results/six_models/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bar as ab

from llm_kt.evaluate import assign_blocks, paired_difference, summarize

OUT = ab.REPO_ROOT / "docs" / "results" / "six_models"
N_BOOT = 2000
SEED = 0
N_SUBJECTS = 57
FIRST_TARGET = 2  # minimum history 2, horizon 1
KEYS = ["origin_idx", "target_idx", "skill"]

# checkpoints per model (§2 of the spec); the gate checks the files against these
CHECKPOINTS = {"olmo2-7b": 94, "olmo1-7b": 83, "pythia-7b": 78, "pythia-3b": 78, "amber-7b": 73, "k2-65b": 46}

BASELINE = "item_mean"
BASELINE_STAR = "item_mean_ewma_r0.917004"
BASELINE_A0 = "item_mean_a0"
BASELINE_STAR_A0 = "item_mean_ewma_r0.917004_a0"
BASE_ROSTER = [BASELINE, BASELINE_STAR, BASELINE_A0, BASELINE_STAR_A0]

DRIFT_Q = (0.003, 0.01, 0.03)
TSKIRT_NU = (0.25, 0.5, 1.0)
BKT_KAPPA = (0.1, 1.0)
BKT_RHO = (0.9, 1.0)      # 1.0 is no recency
BKT_ANCHORS = ("skill", "fluid")
BKT_THETA = (-2.0, 1.0)   # Fluid anchor: abilities that give a question's guess and 1 - slip
RECAL_TOL = 1e-4     # acceptance tolerance of the recalibration fit (recalibrate.STEP_TOL)
EXACT_STEP_TOL = 1e-6  # a DriftIRT update solved to convergence leaves a joint Newton step far below this

# files a procedure writes next to its results and its gate reads; BKT writes none
SIDECAR = {"drift exact": "_update_diag.parquet", "recalibration": "_diag.parquet"}


def bkt_name(kappa: float, rho: float, anchor: str) -> str:
    thetas = f"_lo{BKT_THETA[0]:g}_hi{BKT_THETA[1]:g}" if anchor == "fluid" else ""
    return f"bkt_k{kappa:g}_r{rho:g}_{anchor}{thetas}"


# arguments every learner run must have been made with (§2 of the spec), whatever its family
COMMON_ARGS = {"benchmarks": ["mmlu"], "horizon": 1, "min_history": 2, "blocks": None,
               "time_col": "checkpoint_idx"}

# family -> tags of its result files with the run_models.py arguments each tag's file must
# have been made with, {predictor name: {dial: value}}, the procedure its files must come
# from, and whether its part of the spec is frozen. Only frozen families are read; the
# others are listed so that enabling one is a one-word change made when the spec is.
# A family without tags has no files of its own: its row is chosen from another family's.
FAMILIES: dict[str, dict] = {
    "DriftIRT": {
        "tags": {"driftx": {"predictors": ["drift_irt"], "q_theta": list(DRIFT_Q), "q_delta": list(DRIFT_Q),
                            "delta_prior_var": [1.0], "forecast_var_scale": [0.0], "residual_scale": ["probit"],
                            "drift_exact": True}},
        "procedure": "drift exact", "frozen": True,
        "grid": {f"drift_irt_qt{qt:g}_qd{qd:g}_pv1_fv0_zres": {"q_theta": qt, "q_delta": qd}
                 for qt in DRIFT_Q for qd in DRIFT_Q}},
    "T-SKIRT": {
        "tags": {"tskirt_fixed": {"predictors": ["tskirt"], "recalibrate": True, "nu": list(TSKIRT_NU),
                                  "tau": [4.0, 8.0, 16.0], "tau_a": None}},
        "procedure": "recalibration", "frozen": True,   # frozen 2026-12-03 (primary row)
        "grid": {f"tskirt_nu{nu:g}_checkpoint_idx_recal_tau{tau:g}": {"nu": nu, "tau": tau}
                 for nu in TSKIRT_NU for tau in (4.0, 8.0, 16.0)}},
    "T-SKIRT, learned discrimination": {
        "tags": {f"tskirt_learned_tau{tau:g}": {"predictors": ["tskirt"], "recalibrate": True, "nu": list(TSKIRT_NU),
                                                "tau": [tau], "tau_a": 0.5} for tau in (2.0, 4.0)},
        "procedure": "recalibration", "frozen": True,  # supplementary
        "grid": {f"tskirt_nu{nu:g}_checkpoint_idx_recal_tau{tau:g}_taua0.5": {"nu": nu, "tau": tau}
                 for nu in TSKIRT_NU for tau in (2.0, 4.0)}},
    "BKT": {
        "tags": {f"bkt_{anchor}_k{kappa:g}": {"predictors": ["bkt"], "kappa": [kappa], "rho": list(BKT_RHO),
                                              "anchor": [anchor], "theta_lo": [BKT_THETA[0]],
                                              "theta_hi": [BKT_THETA[1]]}
                 for anchor in BKT_ANCHORS for kappa in BKT_KAPPA},
        "procedure": "bkt", "frozen": True,   # frozen 2026-12-04 (spec §13)
        "grid": {bkt_name(kappa, rho, anchor): {"kappa": kappa, "rho": rho}
                 for anchor in BKT_ANCHORS for kappa in BKT_KAPPA for rho in BKT_RHO}},
    "BKT without recency": {   # the rho = 1 settings of the BKT files, reported whether or not one wins
        "tags": {}, "procedure": "bkt", "frozen": True,
        "grid": {bkt_name(kappa, 1.0, anchor): {"kappa": kappa} for anchor in BKT_ANCHORS for kappa in BKT_KAPPA}},
}


def families() -> dict[str, dict]:
    return {name: f for name, f in FAMILIES.items() if f["frozen"]}


def pending() -> str:
    waiting = [name for name, f in FAMILIES.items() if not f["frozen"]] + ["DAS3H"]
    return f"Not in this table yet (spec §3.2): {', '.join(waiting)}."


def result_file(tag: str, model: str, suffix: str = ".parquet") -> Path:
    return ab.PROC / f"models_six_{tag}_{model}_h1{suffix}"


def files(model: str) -> list[Path]:
    return [result_file("base", model)] + [result_file(tag, model) for f in families().values() for tag in f["tags"]]


def roster() -> list[str]:
    return list(dict.fromkeys(BASE_ROSTER + [name for f in families().values() for name in f["grid"]]))


def drift_exact_problems(record: dict, updates: pd.DataFrame, model: str, predictors: list[str],
                         n_checkpoints: int) -> list[str]:
    """Why a DriftIRT file may not be used as "update solved to convergence" (§11); empty if it may.

    The run record must name the exact update, and the update diagnostics must hold, for
    every predictor, exactly one row for each filtered checkpoint (0 to the last origin),
    marked exact, with a finite joint Newton step below EXACT_STEP_TOL.
    """
    problems = []
    if record.get("procedure", {}).get("drift_irt_update") != "exact":
        problems.append(f"{model}: run record does not say the DriftIRT update was exact")
    want = set(range(n_checkpoints - 1))
    for name in predictors:
        g = updates[(updates["predictor"] == name) & (updates["model"] == model)]
        got = g["checkpoint_idx"].tolist()
        if sorted(got) != sorted(want):
            problems.append(f"{model}: {name} has update diagnostics for {len(got)} checkpoints, expected {len(want)}")
            continue
        steps = g[["max_joint_step_theta", "max_joint_step_delta"]].to_numpy(dtype=float)
        if not (g["update"] == "exact").all():
            problems.append(f"{model}: {name} has updates not marked exact")
        if not (np.isfinite(steps).all() and (steps <= EXACT_STEP_TOL).all()):
            problems.append(f"{model}: {name} has an update that stopped {np.nanmax(steps):.3g} from its optimum")
    return problems


def recalibration_problems(diag: pd.DataFrame, model: str, predictors: list[str], n_checkpoints: int,
                           tol: float = RECAL_TOL) -> list[str]:
    """Why a T-SKIRT file's recalibration fits may not be relied on (§7); empty if they may.

    For every predictor there must be exactly one diagnostics row for each origin (1 to the
    last), every row must be an accepted fit with finite residuals within `tol`, and a row
    that reused a fit must point (by fit_key) at an accepted fit that was actually run.
    """
    problems = []
    diag = diag[diag["model"] == model]
    want = list(range(1, n_checkpoints - 1))
    run = diag[~diag["cache_hit"].astype(bool)]
    accepted = set(run.loc[run["converged"].astype(bool), "fit_key"])
    for name in predictors:
        g = diag[diag["predictor"] == name]
        if sorted(g["origin_idx"].tolist()) != want:
            problems.append(f"{model}: {name} has recalibration diagnostics for {len(g)} origins, expected {len(want)}")
            continue
        residuals = g[["residual_diag", "residual_joint"]].to_numpy(dtype=float)
        if not g["converged"].astype(bool).all():
            problems.append(f"{model}: {name} has a fit that was not accepted")
        if not (np.isfinite(residuals).all() and (residuals <= tol).all()):
            problems.append(f"{model}: {name} has a residual above {tol:g} or not finite")
        orphans = g[g["cache_hit"].astype(bool) & ~g["fit_key"].isin(accepted)]
        if len(orphans):
            problems.append(f"{model}: {name} reuses {len(orphans)} fits that are not among the accepted fits run")
    return problems


def run_record_problems(record: dict, model: str, tag: str, expected: dict) -> list[str]:
    """Why a run record does not describe the frozen run for this tag and model; empty if it does.

    The recorded arguments must equal COMMON_ARGS, the tag's own arguments, this model and
    this tag, and the record must carry the digests of the source files it ran from.
    """
    args = record.get("args") or {}
    want = {**COMMON_ARGS, **expected, "models": [model], "tag": f"six_{tag}_{model}"}
    wrong = {k: args.get(k) for k, v in want.items() if args.get(k) != v}
    problems = [f"{model}: run record of {tag} has {k} = {got!r}, expected {want[k]!r}" for k, got in wrong.items()]
    if not record.get("source_sha256"):
        problems.append(f"{model}: run record of {tag} has no source digests")
    return problems


def source_identity_problems(records: dict[str, dict[str, dict]]) -> list[str]:
    """Why the files of one procedure do not come from one state of the source; empty if they do.

    `records`: procedure -> {file name: run record}. Every record of a procedure must
    carry the same source digests, so results from two versions of the code cannot be
    mixed in one family's rows. Procedures are run on different days and may differ.
    """
    problems = []
    for procedure, by_file in records.items():
        groups: dict[str, list[str]] = {}
        for name, record in by_file.items():
            groups.setdefault(json.dumps(record.get("source_sha256"), sort_keys=True), []).append(name)
        if len(groups) > 1:
            sizes = sorted((len(v) for v in groups.values()), reverse=True)
            odd = sorted(min(groups.values(), key=len))
            problems.append(f"{procedure}: run records come from {len(groups)} different source states "
                            f"(files per state {sizes}); for example {odd[:3]}")
    return problems


def procedure_problems(model: str, n_checkpoints: int, records: dict[str, dict[str, dict]] | None = None) -> list[str]:
    """Run the procedure gate of every frozen family on this model's files.

    `records`, if given, collects every run record read, by procedure, for
    `source_identity_problems`.
    """
    problems = []
    for name, family in families().items():
        predictors = list(family["grid"])
        for tag, expected_args in family["tags"].items():
            here = [p for p in predictors
                    if p in set(pd.read_parquet(result_file(tag, model), columns=["predictor"])["predictor"])]
            sidecar = SIDECAR.get(family["procedure"])
            needed = [result_file(tag, model, "_run.json")] + ([result_file(tag, model, sidecar)] if sidecar else [])
            missing = [f.name for f in needed if not f.exists()]
            if missing:
                problems.append(f"{model}: {name} is missing {missing}")
                continue
            record = json.loads(needed[0].read_text())
            problems += run_record_problems(record, model, tag, expected_args)
            if records is not None:
                records.setdefault(family["procedure"], {})[needed[0].name] = record
            if not sidecar:
                continue
            table = pd.read_parquet(needed[1])
            if family["procedure"] == "drift exact":
                problems += drift_exact_problems(record, table, model, here, n_checkpoints)
            else:
                problems += recalibration_problems(table, model, here, n_checkpoints)
    return problems


def completeness_problems(df: pd.DataFrame, model: str, expected: list[str], n_checkpoints: int,
                          n_subjects: int = N_SUBJECTS) -> list[str]:
    """Everything that makes `df` unfit for the comparison; empty when it is complete.

    Complete means: only this model, horizon 1; every expected predictor present and no
    other; each predictor has exactly one row per (target, subject) for targets
    FIRST_TARGET to the last checkpoint and the same `n_subjects` subjects; origin is
    target - 1; item counts agree across predictors on every slice; every `block` label
    equals the block `assign_blocks` gives that target; log-loss, Brier score and accuracy
    are finite and item counts are positive whole numbers (AUC may be undefined for a slice).
    """
    problems = []
    ranges = assign_blocks(n_checkpoints)
    expected_block = df["target_idx"].map(
        lambda t: next((name for name, (lo, hi) in ranges.items() if lo <= t <= hi), None))
    wrong = df[expected_block != df["block"]]
    if len(wrong):
        problems.append(f"{model}: {len(wrong)} rows carry the wrong block label "
                        f"(for example target {int(wrong['target_idx'].iloc[0])} labelled {wrong['block'].iloc[0]!r})")
    for col in ("log_loss", "brier", "accuracy"):
        bad = int((~np.isfinite(df[col].to_numpy(dtype=float))).sum())
        if bad:
            problems.append(f"{model}: {bad} rows have a non-finite {col}")
    counts_col = df["n"].to_numpy(dtype=float)
    if not (np.isfinite(counts_col).all() and (counts_col > 0).all() and (counts_col == np.round(counts_col)).all()):
        problems.append(f"{model}: item counts must be positive whole numbers")
    if set(df["model"]) != {model}:
        problems.append(f"{model}: rows for other models {sorted(set(df['model']) - {model})}")
    if "horizon" in df and set(df["horizon"]) != {1}:
        problems.append(f"{model}: horizons {sorted(set(df['horizon']))}, expected only 1")
    present = set(df["predictor"])
    for name in sorted(set(expected) - present):
        problems.append(f"{model}: predictor {name} is missing")
    for name in sorted(present - set(expected)):
        problems.append(f"{model}: unexpected predictor {name}")
    if (df["origin_idx"] != df["target_idx"] - 1).any():
        problems.append(f"{model}: some rows have origin != target - 1")
    targets = set(range(FIRST_TARGET, n_checkpoints))
    subjects = set(df["skill"])
    if len(subjects) != n_subjects:
        problems.append(f"{model}: {len(subjects)} subjects, expected {n_subjects}")
    want = len(targets) * n_subjects
    reference = None
    for name in [p for p in expected if p in present]:
        g = df[df["predictor"] == name]
        if g.duplicated(KEYS).any():
            problems.append(f"{model}: {name} has duplicate slices")
            continue
        missing = targets - set(g["target_idx"])
        extra = set(g["target_idx"]) - targets
        if missing or extra or len(g) != want:
            problems.append(f"{model}: {name} has {len(g)} slices, expected {want}"
                            f" (missing targets {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]})")
            continue
        counts = g.set_index(KEYS)["n"].sort_index()
        if reference is None:
            reference = counts
        elif not counts.equals(reference):
            problems.append(f"{model}: {name} item counts differ from {expected[0]}")
    return problems


def select(val: pd.DataFrame, grid: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Validation log-loss of every grid setting; `chosen` marks the lowest (ties: name order).

    `val` must hold validation rows only. `edge` names the dials on which the chosen
    setting sits at the end of the grid.
    """
    if set(val["block"]) != {"val"}:
        raise ValueError("selection must be given validation rows only")
    s = summarize(val[val["predictor"].isin(list(grid))], by=["predictor"])
    s = s.sort_values(["log_loss", "predictor"], kind="mergesort").reset_index(drop=True)
    s["chosen"] = s.index == 0
    dials = sorted({d for v in grid.values() for d in v})
    edges = []
    for name in s["predictor"]:
        on = [d for d in dials if grid[name][d] in (min(v[d] for v in grid.values()), max(v[d] for v in grid.values()))]
        edges.append(", ".join(on))
    s["edge"] = edges
    return s[["predictor", "n", "log_loss", "auc", "chosen", "edge"]]


def score(df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Validation and test scores of the predictors in `order`, with bootstrap standard errors.

    One call per predictor, each from the same seed: a predictor's standard errors then
    do not depend on which other predictors are scored with it (in one call they share a
    random stream, and adding a family moved every other row's standard errors).
    """
    tables = []
    for block in ("val", "test"):
        for name in order:
            s = summarize(df[(df["block"] == block) & (df["predictor"] == name)], by=["predictor"],
                          n_boot=N_BOOT, seed=SEED)
            s.insert(0, "block", block)
            tables.append(s)
    return pd.concat(tables, ignore_index=True)


def contrasts(chosen: dict[str, str]) -> list[tuple[str, str, str]]:
    """(kind, a, b) for every reported paired difference a minus b (§4)."""
    out = []
    for family, name in chosen.items():
        out += [(f"{family} minus Baseline*", name, BASELINE_STAR), (f"{family} minus Baseline", name, BASELINE)]
    out += [("Baseline* minus Baseline", BASELINE_STAR, BASELINE),
            ("Baseline alpha=0 minus Baseline", BASELINE_A0, BASELINE),
            ("Baseline* alpha=0 minus Baseline*", BASELINE_STAR_A0, BASELINE_STAR)]
    for family, name in chosen.items():
        out += [(f"sensitivity: {family} minus Baseline* alpha=0", name, BASELINE_STAR_A0),
                (f"sensitivity: {family} minus Baseline alpha=0", name, BASELINE_A0)]
    return out


def paired(test: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for kind, a, b in pairs:
        for metric in ("log_loss", "auc"):
            d = paired_difference(test, a, b, by=[], metric=metric, n_boot=N_BOOT, seed=SEED)
            d.insert(0, "metric", metric)
            d.insert(0, "b", b)
            d.insert(0, "a", a)
            d.insert(0, "kind", kind)
            rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    t["reading"] = [ab.verdict(lo, hi, m) for lo, hi, m in zip(t["ci_low"], t["ci_high"], t["metric"])]
    return t


def main() -> None:
    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 60)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = ab._Tee(OUT / "analysis.txt")
    print("Six-model comparison, MMLU, horizon 1 (docs/superpowers/specs/2026-11-20-six-model-comparison.md)")
    print(f"Families in this run: {', '.join(families())}. {pending()}")
    print("Exploratory; unadjusted 95% intervals (subject bootstrap, "
          f"{N_BOOT} replicates, seed {SEED}). Log-loss differences: negative favours a.")

    # 1. completeness gate, every model, before anything is printed
    expected = roster()
    frames, problems, records = {}, [], {}
    for model, n_ckpt in CHECKPOINTS.items():
        missing_files = [f.name for f in files(model) if not f.exists()]
        if missing_files:
            problems.append(f"{model}: missing files {missing_files}")
            continue
        df = pd.concat([pd.read_parquet(f) for f in files(model)], ignore_index=True)
        problems += completeness_problems(df, model, expected, n_ckpt)
        problems += procedure_problems(model, n_ckpt, records)
        frames[model] = df
    problems += source_identity_problems(records)
    if problems:
        raise SystemExit("Incomplete or unverified inputs, nothing reported:\n  " + "\n  ".join(problems))
    print("Completeness and procedure gates passed for all six models.")

    # 2. selection uses validation rows only
    selections, chosen = [], {}
    for model, df in frames.items():
        val = df[df["block"] == "val"]
        chosen[model] = {}
        for family, spec in families().items():
            s = select(val, spec["grid"])
            s.insert(0, "family", family)
            s.insert(0, "model", model)
            selections.append(s)
            chosen[model][family] = s.loc[s["chosen"], "predictor"].iloc[0]
    selection = pd.concat(selections, ignore_index=True)
    selection.to_csv(OUT / "selection.csv", index=False)
    print("\nSelection on the validation block (lowest log-loss per model and family; edge = dials at a grid end)")
    print(selection[selection["chosen"]].set_index(["model", "family"])[["predictor", "log_loss", "edge"]]
          .round(4).to_string())
    same = [m for m, c in chosen.items() if "BKT" in c and c["BKT"] == c.get("BKT without recency")]
    if same:
        print(f"BKT and BKT without recency are the same setting (the family winner has rho = 1) in: {', '.join(same)}")

    # 3. scores and paired differences
    all_scores, all_pairs = [], []
    for model, df in frames.items():
        order = list(dict.fromkeys([BASELINE, BASELINE_A0, BASELINE_STAR, BASELINE_STAR_A0, *chosen[model].values()]))
        blocks = {b: (int(g["target_idx"].min()), int(g["target_idx"].max())) for b, g in df.groupby("block")}
        print(f"\n{'=' * 100}\n{model}: {CHECKPOINTS[model]} checkpoints; scored targets by block {blocks}\n{'=' * 100}")
        scores = score(df, order)
        scores.insert(0, "model", model)
        all_scores.append(scores)
        print(scores.set_index(["block", "predictor"])[["n", "log_loss", "log_loss_se", "auc", "auc_se"]]
              .round(4).to_string())
        pairs = paired(df[df["block"] == "test"], contrasts(chosen[model]))
        pairs.insert(0, "model", model)
        all_pairs.append(pairs)
        print("\ntest block, paired differences a minus b")
        print(pairs.set_index(["kind", "a", "b", "metric"])[["diff", "se", "ci_low", "ci_high", "n_slices", "reading"]]
              .round(4).to_string())
    scores = pd.concat(all_scores, ignore_index=True)
    pairs = pd.concat(all_pairs, ignore_index=True)
    scores.to_csv(OUT / "scores.csv", index=False)
    pairs.to_csv(OUT / "paired_differences.csv", index=False)

    print(f"\n{'=' * 100}\nAcross models, test block log-loss differences (descriptive; no trend test)\n{'=' * 100}")
    side = pairs[pairs["metric"] == "log_loss"].copy()
    side["cell"] = [f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in zip(side["diff"], side["ci_low"], side["ci_high"])]
    kinds = list(dict.fromkeys(side["kind"]))
    for kind in kinds:
        print(f"\n{kind}")
        print(side[side["kind"] == kind].set_index("model")[["a", "cell", "reading"]].reindex(list(CHECKPOINTS)).to_string())
    print(f"\nWrote selection.csv, scores.csv, paired_differences.csv and analysis.txt to {OUT}")


if __name__ == "__main__":
    main()
