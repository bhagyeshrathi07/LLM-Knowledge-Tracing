#!/usr/bin/env python
"""Held-out transfer analysis: selection tables, ladder, contrasts, per-seed table, calibration.

Usage:
    python scripts/analyze_transfer.py [--grid-tag grid] [--dev-tag dev] [--eval-tag final]
                                       [--out-dir data/processed/transfer/results]

Implements the analysis of docs/superpowers/specs/2026-11-09-heldout-transfer.md on the files
written by scripts/run_transfer.py (data/processed/transfer/):

    transfer_tuning_s0_b<budget>_h<h>_<grid-tag>    the tuning grid; selection on validation
                                                    targets 56-74, tuning questions, seed 0
    transfer_tuning_s<seed>_b<budget>_h<h>_<dev-tag> the selected settings on tuning questions,
                                                    seeds 0-4: the DEVELOPMENT PASS (also used
                                                    for selection, so optimistic); scored on the
                                                    validation block
    transfer_evaluation_..._<eval-tag>              the frozen evaluation on evaluation questions,
                                                    test block; analysed only when present

Every table states which of these it comes from. Only T4 - T4g (independently selected), test
block, evaluation questions, whole reservoir, h = 0, log-loss is confirmatory; it does not exist
until the evaluation run is made, and everything from the development pass is labelled
"development pass on tuning questions; not the confirmatory test".

Statistics (spec section 5): per-subject loss sums and question counts averaged over the split
seeds (`llm_kt.transfer.per_subject`), then `contrast_bootstrap` over the 57 subjects with 10,000
replicates and generator seed 0, one set of draws per table group. Each contrast is also
reported per seed. Readings: a side is "better" only when the 95% interval excludes zero.

Assertions (the script stops on failure): every role has identical (seed, origin, target,
subject) slices with identical counts within a run; per-slice counts equal the number of target
questions of that subject; target questions never overlap the observed set; no tuning question
is a target in an evaluation run, and the development pass scores exactly the tuning set.

Coverage (`coverage_problems`). Before any inference on the evaluation tag the script requires
exact coverage and stops otherwise: split seeds 0-4, every budget, every horizon, every role of
the frozen selection (which includes every ladder role and contrast arm), target checkpoints
exactly 75-93 at h = 0 and h = 1 and 79-93 at h = 5 for every role and subject, per-slice counts
equal to the manifest's evaluation counts, observed ids equal to the budget prefix of the
manifest reservoir (in order), and run metadata (roles, settings, selection source) equal to the
frozen selection table. The development pass is checked the same way (targets 56-74); if it is
incomplete the report is still written but marked INCOMPLETE. Only a complete evaluation run can
carry the "confirmatory" label.

Output. G1L and G2L are the logit-scale sensitivity of G1 and G2 (there is no logit frozen-offset
arm). Calibration is reported as tables only. Roles whose predictions are identical on every
slice (for example T4r_matched and T4r_selected when forecast_var_scale is 0) are recorded in
run_info.json and in ladder.csv's identical_to column; both role ids are kept.

Writes to --out-dir: selection.csv, ladder.csv, contrasts.csv, per_seed.csv, shuffle_seeds.csv,
calibration.csv, run_info.json (spec revision and SHA-256, coverage, role identities),
analysis.txt (the console report) and heldout_transfer.png (ladder and contrasts only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_bar import INK, INK_SECONDARY, MUTED, SURFACE, _Tee, style_axes

from llm_kt.evaluate import contrast_bootstrap
from llm_kt.skill_remap import items_by_subject
from llm_kt.transfer import evaluation_names, flatten, per_subject, select_settings, split_items

REPO_ROOT = Path(__file__).resolve().parents[1]
TDIR = REPO_ROOT / "data" / "processed" / "transfer"
RESULTS_DIR = TDIR / "results"
RESPONSES = REPO_ROOT / "data" / "processed" / "fluid_responses.parquet"
MANIFESTS = TDIR / "manifests"
SPEC = REPO_ROOT / "docs" / "superpowers" / "specs" / "2026-11-09-heldout-transfer.md"
BUDGET_N = {"half": None, "25": 25, "10": 10, "5": 5}
N_SUBJECTS = 57
N_BOOT = 10_000
SEED = 0
BUDGETS = ("half", "25", "10", "5")
HORIZONS = (0, 1, 5)
SEEDS = (0, 1, 2, 3, 4)
LADDER = ("T0", "T1", "T1s", "T1c", "T2", "G1", "G1f", "G2", "G1L", "G2L", "T3", "T4r_matched", "T4r_selected",
          "T4", "T4g", "T4g_m", "T4s", "T4s_m", "T5")
PRIMARY = "T4 - T4g"
CONTRASTS = [  # (row, weights, what it asks)
    (PRIMARY, {"T4": 1, "T4g": -1}, "best tested per-subject vs best tested global trajectory (each selected)"),
    ("T4 - T4g_m", {"T4": 1, "T4g_m": -1}, "subject grouping at T4's setting (matched)"),
    ("T4 - T4s_m", {"T4": 1, "T4s_m": -1}, "real subjects vs random groups, matched setting"),
    ("T4 - T4s", {"T4": 1, "T4s": -1}, "real subjects vs random groups, each selected"),
    ("T1 - T0", {"T1": 1, "T0": -1}, "subject information, model-free"),
    ("T1 - T1s", {"T1": 1, "T1s": -1}, "subject information vs random groups, model-free"),
    ("G1 - T0", {"G1": 1, "T0": -1}, "stable subject differences on top of the global trend"),
    ("G1f - T0", {"G1f": 1, "T0": -1}, "train-block subject offsets, frozen, on top of the global trend"),
    ("G2 - G1", {"G2": 1, "G1": -1}, "recent versus cumulative estimation of subject offsets"),
    ("G1 - G1f", {"G1": 1, "G1f": -1}, "cumulative online offset vs offset frozen after the train block"),
    ("G2 - G1f", {"G2": 1, "G1f": -1}, "recent online offset vs offset frozen after the train block"),
    ("G2L - G1L", {"G2L": 1, "G1L": -1}, "logit-scale sensitivity of G2 - G1 (G1 and G2 only)"),
    ("T4 - T4r_matched", {"T4": 1, "T4r_matched": -1}, "carrying the state, at T4's setting"),
    ("T4 - T4r_selected", {"T4": 1, "T4r_selected": -1}, "carried state vs reset, each selected"),
    ("T2 - T1", {"T2": 1, "T1": -1}, "recency-weighted averaging over checkpoints"),
    ("T1c - T1", {"T1c": 1, "T1": -1}, "equal-weight averaging over checkpoints"),
    ("T3 - T1", {"T3": 1, "T1": -1}, "Fluid item parameters on unseen questions"),
    ("T5 - T4", {"T5": 1, "T4": -1}, "BKT against DriftIRT"),
]
METRICS = ("log_loss", "auc")
DEV_LABEL = "development pass on tuning questions (also used for selection, so optimistic); not the confirmatory test"


def fail(msg: str) -> None:
    sys.exit(f"ASSERTION FAILED: {msg}")


def path(target_set: str, seed: int, budget: str, h: int, tag: str) -> Path:
    return TDIR / f"transfer_{target_set}_s{seed}_b{budget}_h{h}_{tag}.parquet"


# -- selection -----------------------------------------------------------------------------


def selection_tables(tag: str) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        for b in BUDGETS:
            p = path("tuning", 0, b, h, tag)
            if not p.exists():
                continue
            order = json.loads(p.with_suffix(".json").read_text())["predictors"]
            s = select_settings(pd.read_parquet(p), order=order)
            s.insert(0, "horizon", h)
            s.insert(1, "budget", b)
            rows.append(s)
    if not rows:
        sys.exit(f"no tuning files with tag {tag!r} in {TDIR}")
    return pd.concat(rows, ignore_index=True)


def print_selection(sel: pd.DataFrame) -> None:
    print("\nSelection (validation targets 56-74, tuning questions, split seed 0; lowest log-loss, ties by grid order)")
    win = sel[sel["chosen"]]
    t = win.pivot_table(index=["horizon", "arm"], columns="budget", values="predictor", aggfunc="first")
    print(t[[b for b in BUDGETS if b in t.columns]].to_string())
    print("\nWinning validation log-loss and the margin to the runner-up")
    second = sel[sel["rank"] == 1].set_index(["horizon", "budget", "arm"])["log_loss"]
    w = win.set_index(["horizon", "budget", "arm"])
    w = w.assign(runner_up_gap=second.reindex(w.index) - w["log_loss"])
    t2 = w["log_loss"].map("{:.4f}".format) + " (+" + w["runner_up_gap"].map("{:.5f}".format) + ")"
    t2 = t2.unstack("budget")
    print(t2[[b for b in BUDGETS if b in t2.columns]].to_string())


# -- loading and assertions ------------------------------------------------------------------


def load_manifests(path: Path = MANIFESTS) -> dict[int, dict]:
    out = {}
    for seed in SEEDS:
        p = path / f"split_seed{seed}.json"
        if not p.exists():
            sys.exit(f"missing manifest {p}; run scripts/run_transfer.py --write-manifests")
        out[seed] = json.loads(p.read_text())
    return out


def manifest_split(man: dict) -> dict[str, dict[str, list[str]]]:
    return {k: {s: man[s][k] for s in man} for k in ("tuning", "reservoir", "evaluation")}


def load_run(target_set: str, tag: str, horizon: int, block: str, manifests: dict,
             n_subjects: int = N_SUBJECTS) -> tuple[pd.DataFrame | None, dict]:
    """Role-labelled rows of every (seed, budget) file of one run, with the assertions applied.

    Returns the rows (None when no file exists) and {(seed, budget): sidecar} for the coverage check.
    """
    frames, meta = [], {}
    for seed in SEEDS:
        sp = manifest_split(manifests[seed])
        for b in BUDGETS:
            p = path(target_set, seed, b, horizon, tag)
            if not p.exists():
                continue
            side = json.loads(p.with_suffix(".json").read_text())
            meta[(seed, b)] = side
            tuning = set(flatten(sp["tuning"]))
            targets, observed = set(side["targets"]), set(side["observed"])
            if targets & observed:
                fail(f"{p.name}: target questions in the observed set")
            if target_set == "evaluation" and targets & tuning:
                fail(f"{p.name}: tuning question scored in an evaluation run")
            if target_set == "evaluation" and targets != set(flatten(sp["evaluation"])):
                fail(f"{p.name}: targets are not the evaluation pool")
            if target_set == "tuning" and targets != tuning:
                fail(f"{p.name}: development targets are not the tuning set")
            if observed & tuning or not observed <= set(flatten(sp["reservoir"])):
                fail(f"{p.name}: observed questions outside the reservoir")
            df = pd.read_parquet(p)
            df = df[df["block"] == block]
            if df.empty:
                continue
            roles = side["roles"] or {n: n for n in side["predictors"]}
            parts = [df[df["predictor"] == name].assign(predictor=role, setting=name) for role, name in roles.items()]
            df = pd.concat(parts, ignore_index=True)
            check_slices(df, p.name, sp["tuning"] if target_set == "tuning" else sp["evaluation"], n_subjects)
            frames.append(df)
    return (pd.concat(frames, ignore_index=True) if frames else None), meta


def expected_targets(target_set: str, h: int) -> list[int]:
    """Scored target checkpoints: test 75-93 (79-93 at h = 5) for evaluation, validation 56-74 otherwise."""
    if target_set == "evaluation":
        return list(range(79 if h == 5 else 75, 94))
    return list(range(56, 75))


def required_roles(expected: dict[str, str] | None) -> set[str]:
    req = set(LADDER) | {r for _, w, _ in CONTRASTS for r in w}
    return req | set(expected or {})


def coverage_problems(df: pd.DataFrame | None, meta: dict, h: int, target_set: str, manifests: dict,
                      expected_roles: dict[str, dict[str, str]] | None, grid_tag: str | None) -> list[str]:
    """Every way the run falls short of exact coverage (empty list: complete).

    expected_roles: {budget: role -> predictor name} from the frozen selection; grid_tag: the
    tuning tag the run must name as its selection source.
    """
    probs: list[str] = []
    if df is None or df.empty:
        return [f"h={h}: no rows"]
    want_t = expected_targets(target_set, h)
    tkey = "evaluation" if target_set == "evaluation" else "tuning"
    for seed in SEEDS:
        man = manifests[seed]
        subjects = sorted(man)
        for b in BUDGETS:
            side = meta.get((seed, b))
            where = f"h={h} seed {seed} budget {b}"
            if side is None:
                probs.append(f"{where}: no run")
                continue
            n = BUDGET_N[b]
            prefix = [i for s in subjects for i in (man[s]["reservoir"] if n is None else man[s]["reservoir"][:n])]
            if list(side["observed"]) != prefix:
                probs.append(f"{where}: observed ids are not the manifest's budget prefix of the reservoir")
            if sorted(side["targets"]) != sorted(i for s in subjects for i in man[s][tkey]):
                probs.append(f"{where}: targets differ from the manifest's {tkey} set")
            exp = (expected_roles or {}).get(b)
            if expected_roles is not None:
                if exp is None:
                    probs.append(f"{where}: no frozen selection for this budget")
                elif side.get("roles") != exp:
                    probs.append(f"{where}: roles or settings differ from the frozen selection")
                if side.get("from_tuning") != grid_tag:
                    probs.append(f"{where}: selection source {side.get('from_tuning')!r}, expected {grid_tag!r}")
            g = df[(df["seed"] == seed) & (df["budget"] == b)]
            missing = sorted(required_roles(exp) - set(g["predictor"]))
            if missing:
                probs.append(f"{where}: roles missing {missing}")
            counts = {s: len(man[s][tkey]) for s in subjects}
            full = pd.MultiIndex.from_product([want_t, subjects], names=["target_idx", "skill"])
            for role, r in g.groupby("predictor"):
                got = r.groupby(["target_idx", "skill"])["n"].agg(["first", "size"])
                if not got.index.sort_values().equals(full):
                    have = sorted(set(r["target_idx"]))
                    probs.append(f"{where} {role}: target/subject grid incomplete (targets {have[:3]}..{have[-3:]}, "
                                 f"{len(got)} of {len(full)} cells)")
                    continue
                if (got["size"] != 1).any():
                    probs.append(f"{where} {role}: duplicate (target, subject) slices")
                if not (got["first"].to_numpy() == got.index.get_level_values("skill").map(counts).to_numpy()).all():
                    probs.append(f"{where} {role}: slice counts differ from the manifest counts")
    extra = sorted(set(df["seed"]) - set(SEEDS))
    if extra:
        probs.append(f"h={h}: unexpected seeds {extra}")
    return probs


def require_complete(probs: list[str], what: str) -> None:
    """Stop before any final inference when coverage is not exact."""
    if probs:
        shown = "\n  ".join(probs[:20]) + ("" if len(probs) <= 20 else f"\n  ... {len(probs) - 20} more")
        sys.exit(f"INCOMPLETE {what}; refusing to report it:\n  {shown}")


def frozen_roles(sel: pd.DataFrame, h: int) -> dict[str, dict[str, str]]:
    """{budget: role -> name} implied by the selection table, as run_transfer --from-tuning builds it."""
    out = {}
    for b in BUDGETS:
        w = sel[(sel["horizon"] == h) & (sel["budget"] == b) & sel["chosen"]]
        if len(w):
            out[b] = evaluation_names(dict(zip(w["arm"], w["predictor"])))
    return out


def identical_roles(df: pd.DataFrame) -> list[dict]:
    """Pairs of roles whose predictions agree on every slice (same metrics and mean prediction)."""
    out = []
    keys = ["seed", "budget", "origin_idx", "target_idx", "skill"]
    cols = ["log_loss", "brier", "mean_pred", "auc"]
    for b, g in df.groupby("budget", sort=False):
        frames = {r: x.set_index(keys)[cols + ["setting"]].sort_index() for r, x in g.groupby("predictor")}
        roles = sorted(frames)
        for i, a in enumerate(roles):
            for c in roles[i + 1:]:
                fa, fc = frames[a], frames[c]
                if fa.index.equals(fc.index) and fa[cols].fillna(-1).equals(fc[cols].fillna(-1)):
                    out.append({"budget": b, "roles": [a, c], "settings": [fa["setting"].iloc[0], fc["setting"].iloc[0]],
                                "same_setting": bool(fa["setting"].iloc[0] == fc["setting"].iloc[0])})
    return out


def check_slices(df: pd.DataFrame, name: str, target_by_subject: dict, n_subjects: int = N_SUBJECTS) -> None:
    keys = ["seed", "budget", "origin_idx", "target_idx", "skill"]
    ref = None
    for role, g in df.groupby("predictor"):
        s = g.set_index(keys)["n"].sort_index()
        if s.index.duplicated().any():
            fail(f"{name}: duplicate slices for {role}")
        if ref is None:
            ref = s
        elif not s.index.equals(ref.index) or not (s.to_numpy() == ref.to_numpy()).all():
            fail(f"{name}: {role} is not scored on the same slices and counts as the other roles")
    expect = ref.index.get_level_values("skill").map(lambda s: len(target_by_subject[s]))
    if not (ref.to_numpy() == np.asarray(expect)).all():
        fail(f"{name}: slice counts differ from the target question counts")
    if df["skill"].nunique() != n_subjects:
        fail(f"{name}: {df['skill'].nunique()} subjects")


# -- ladder, contrasts, per seed ---------------------------------------------------------------


def ladder(df: pd.DataFrame, label: str, h: int) -> pd.DataFrame:
    rows = []
    for b in BUDGETS:
        sub = df[df["budget"] == b]
        if sub.empty:
            continue
        ps = per_subject(sub)
        for role in [r for r in LADDER if r in set(ps["predictor"])]:
            r = ps[ps["predictor"] == role]
            ll = contrast_bootstrap(ps, {role: 1}, n_boot=N_BOOT, seed=SEED).iloc[0]
            rows.append({"label": label, "horizon": h, "budget": b, "role": role,
                         "predictor": sub.loc[sub["predictor"] == role, "setting"].iloc[0],
                         "n_seeds": sub.loc[sub["predictor"] == role, "seed"].nunique(),
                         "log_loss": ll["diff"], "ci_low": ll["ci_low"], "ci_high": ll["ci_high"],
                         "auc": float(r["auc"].mean()), "brier": float((r["brier"] * r["n"]).sum() / r["n"].sum())})
    return pd.DataFrame(rows)


def reading(row: str, lo: float, hi: float, metric: str) -> str:
    if lo <= 0 <= hi:
        return "no demonstrated difference"
    first_better = hi < 0 if metric == "log_loss" else lo > 0
    a, b = row.split(" - ")
    return f"{a} better" if first_better else f"{b} better"


def contrast_rows(df: pd.DataFrame, label: str, h: int, confirm_ok: bool, n_subjects: int = N_SUBJECTS,
                  complete: bool = True) -> pd.DataFrame:
    """Every contrast at every budget. `confirm_ok` must come from a complete evaluation run."""
    confirm_ok = confirm_ok and complete
    out = []
    for b in BUDGETS:
        sub = df[df["budget"] == b]
        if sub.empty:
            continue
        roles = set(sub["predictor"])
        for name, w, asks in CONTRASTS:
            if not set(w) <= roles:
                continue
            seeds = sorted(set.intersection(*[set(sub.loc[sub["predictor"] == r, "seed"]) for r in w]))
            s = sub[sub["seed"].isin(seeds)]
            ps = per_subject(s)
            for metric in METRICS:
                d = contrast_bootstrap(ps, w, metric=metric, n_boot=N_BOOT, seed=SEED).iloc[0]
                if d["n_clusters"] != n_subjects:
                    fail(f"{name} {b}: {d['n_clusters']} clusters")
                confirm = (confirm_ok and name == PRIMARY and b == "half" and h == 0 and metric == "log_loss")
                out.append({"label": label, "horizon": h, "budget": b, "contrast": name, "asks": asks,
                            "metric": metric, "seeds": ",".join(map(str, seeds)), "diff": d["diff"],
                            "se": d["se"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                            "reading": reading(name, d["ci_low"], d["ci_high"], metric),
                            "status": "confirmatory" if confirm
                            else ("exploratory" if complete else "exploratory (INCOMPLETE data)")})
    return pd.DataFrame(out)


def per_seed_rows(df: pd.DataFrame, label: str, h: int) -> pd.DataFrame:
    out = []
    for b in BUDGETS:
        for seed in SEEDS:
            sub = df[(df["budget"] == b) & (df["seed"] == seed)]
            if sub.empty:
                continue
            ps = per_subject(sub)
            roles = set(ps["predictor"])
            for name, w, _ in CONTRASTS + [(f"T4 - T4s_m{k}", {"T4": 1, f"T4s_m{k}": -1}, "") for k in (1, 2, 3)]:
                if set(w) <= roles:
                    d = contrast_bootstrap(ps, w, n_boot=N_BOOT, seed=SEED).iloc[0]
                    out.append({"label": label, "horizon": h, "budget": b, "seed": seed, "contrast": name,
                                "diff": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    return pd.DataFrame(out)


def shuffle_rows(df: pd.DataFrame, label: str, h: int) -> pd.DataFrame:
    out = []
    for b in BUDGETS:
        sub = df[df["budget"] == b]
        for k, role in ((0, "T4s_m"), (1, "T4s_m1"), (2, "T4s_m2"), (3, "T4s_m3")):
            if role in set(sub["predictor"]):
                d = contrast_bootstrap(per_subject(sub), {"T4": 1, role: -1}, n_boot=N_BOOT, seed=SEED).iloc[0]
                out.append({"label": label, "horizon": h, "budget": b, "shuffle_k": k, "diff": d["diff"],
                            "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    return pd.DataFrame(out)


# -- calibration ---------------------------------------------------------------------------------


def calibration(df: pd.DataFrame, label: str, h: int) -> pd.DataFrame:
    """Subject-level calibration per role: pooled over subjects and targets, and within subject.

    Per seed: RMSE and correlation of predicted against observed subject accuracy over all
    (subject, target) cells; within subject, the correlation over targets after removing each
    subject's means, averaged over subjects. Then averaged over seeds.
    """
    out = []
    for (b, role), g in df.groupby(["budget", "predictor"]):
        per = []
        for _, s in g.groupby("seed"):
            p, o = s["mean_pred"].to_numpy(), s["mean_obs"].to_numpy()
            pw = s.assign(dp=s["mean_pred"] - s.groupby("skill")["mean_pred"].transform("mean"),
                          do=s["mean_obs"] - s.groupby("skill")["mean_obs"].transform("mean"))
            within = []
            for _, q in pw.groupby("skill"):
                den = np.sqrt((q["dp"] ** 2).sum() * (q["do"] ** 2).sum())
                if den > 0:
                    within.append(float((q["dp"] * q["do"]).sum() / den))
            per.append((np.sqrt(np.mean((p - o) ** 2)), np.corrcoef(p, o)[0, 1] if p.std() > 0 else np.nan,
                        np.mean(within) if within else np.nan))
        per = np.array(per)
        out.append({"label": label, "horizon": h, "budget": b, "role": role, "n_seeds": len(per),
                    "rmse_pooled": per[:, 0].mean(), "corr_pooled": np.nanmean(per[:, 1]),
                    "corr_within_subject": np.nanmean(per[:, 2])})
    return pd.DataFrame(out)


# -- figure ----------------------------------------------------------------------------------------

FIG_ROLES = {"T0": "#2a78d6", "T1": "#eb6834", "G1": "#1baf7a", "T3": "#eda100", "T4": "#e87ba4", "T4g": "#008300"}


def plot(lad: pd.DataFrame, con: pd.DataFrame, label: str, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor(SURFACE)
    order = [b for b in reversed(BUDGETS) if b in set(lad["budget"])]
    x = np.arange(len(order))
    for role, color in FIG_ROLES.items():
        r = lad[lad["role"] == role].set_index("budget").reindex(order)
        if r["log_loss"].isna().all():
            continue
        ax1.plot(x, r["log_loss"], color=color, lw=2, marker="o", ms=7, label=role)
        ax1.annotate(role, (x[-1], r["log_loss"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                     fontsize=8, color=INK_SECONDARY, va="center")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b} per subject" if b != "half" else "whole reservoir" for b in order], fontsize=8)
    ax1.set_ylabel("log-loss, seeds averaged (lower is better)", fontsize=8, color=INK_SECONDARY)
    ax1.set_title("Ladder by observed budget, h = 0", fontsize=9, color=INK, loc="left")
    ax1.legend(fontsize=7.5, frameon=False, loc="center right", ncol=2)

    c = con[(con["budget"] == "half") & (con["metric"] == "log_loss") & (con["horizon"] == 0)].reset_index(drop=True)
    y = np.arange(len(c))[::-1]
    for yi, (_, r) in zip(y, c.iterrows()):
        prim = r["contrast"] == PRIMARY
        ax2.errorbar(r["diff"], yi, xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
                     color="#eb6834" if prim else INK_SECONDARY, marker="D" if prim else "o", ms=6, capsize=3,
                     lw=0, elinewidth=2.2 if prim else 1.4)
    ax2.axvline(0, color=INK, lw=1.0, ls="--")
    ax2.set_yticks(y)
    ax2.set_yticklabels(c["contrast"], fontsize=7.5)
    ax2.set_xlabel("first minus second, log-loss (below 0: first better)", fontsize=8, color=INK_SECONDARY)
    ax2.set_title("Contrasts, whole reservoir, h = 0, 95% interval", fontsize=9, color=INK, loc="left")
    for ax in (ax1, ax2):
        style_axes(ax)
    ax2.yaxis.grid(False)
    ax2.xaxis.grid(True, color="#e1e0d9", linewidth=0.6)
    fig.suptitle(f"Held-out transfer, OLMo-2 7B MMLU: {label}", fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.925, f"Subject bootstrap, {N_BOOT:,} replicates, seed 0; per-subject sums averaged over split seeds.",
             fontsize=7.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.12, wspace=0.38)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# -- main ------------------------------------------------------------------------------------------


def report(df: pd.DataFrame, label: str, h: int, confirm_ok: bool, acc: dict, complete: bool = True,
           identities: list[dict] | None = None) -> None:
    lad = ladder(df, label, h)
    ident = {}
    for item in identities or []:
        a, c = item["roles"]
        ident.setdefault((item["budget"], a), []).append(c)
        ident.setdefault((item["budget"], c), []).append(a)
    lad["identical_to"] = [",".join(sorted(ident.get((b, r), []))) for b, r in zip(lad["budget"], lad["role"])]
    con = contrast_rows(df, label, h, confirm_ok, complete=complete)
    seeds = per_seed_rows(df, label, h)
    shuf = shuffle_rows(df, label, h)
    cal = calibration(df, label, h)
    for k, v in (("ladder", lad), ("contrasts", con), ("per_seed", seeds), ("shuffle", shuf), ("calibration", cal)):
        acc.setdefault(k, []).append(v)
    print(f"\n{'=' * 110}\n{label}, h = {h}\n{'=' * 110}")
    if not complete:
        print("INCOMPLETE DATA: coverage is not exact (see run_info.json); nothing below is confirmatory.")
    if identities:
        print("Identical predictions on every slice: " + "; ".join(
            f"{i['budget']}: {i['roles'][0]} = {i['roles'][1]} ({i['settings'][0]} / {i['settings'][1]})"
            for i in identities))
    print("G1L and G2L: logit-scale sensitivity of G1 and G2 only.")
    print("\nLadder: log-loss (95% interval), within-subject AUC")
    t = lad.assign(cell=lad["log_loss"].map("{:.4f}".format) + " [" + lad["ci_low"].map("{:.3f}".format) + ", "
                   + lad["ci_high"].map("{:.3f}".format) + "]")
    print(t.pivot(index="role", columns="budget", values="cell").reindex([r for r in LADDER if r in set(t["role"])])
          [[b for b in BUDGETS if b in set(t["budget"])]].to_string())
    print(lad.pivot(index="role", columns="budget", values="auc").reindex([r for r in LADDER if r in set(t["role"])])
          [[b for b in BUDGETS if b in set(t["budget"])]].round(4).to_string())
    print("\nSettings per role")
    print(lad.pivot(index="role", columns="budget", values="predictor").reindex(
        [r for r in LADDER if r in set(t["role"])])[[b for b in BUDGETS if b in set(t["budget"])]].to_string())
    print("\nContrasts, first minus second (seed-averaged per-subject sums; 95% percentile interval)")
    for metric in METRICS:
        c = con[con["metric"] == metric]
        print(f"\n  {metric}")
        print(c.set_index(["budget", "contrast"])[["diff", "ci_low", "ci_high", "reading", "status", "seeds"]]
              .round(5).to_string())
    print("\nPer-seed contrasts, log-loss (diff [interval])")
    if not seeds.empty:
        s = seeds.assign(cell=seeds["diff"].map("{:+.4f}".format) + " [" + seeds["ci_low"].map("{:+.4f}".format)
                         + ", " + seeds["ci_high"].map("{:+.4f}".format) + "]")
        print(s.pivot_table(index=["budget", "contrast"], columns="seed", values="cell", aggfunc="first").to_string())
    if not shuf.empty:
        print("\nT4 - T4s at T4's setting, by shuffle seed k (log-loss)")
        print(shuf.set_index(["budget", "shuffle_k"])[["diff", "ci_low", "ci_high"]].round(5).to_string())
    print("\nSubject-level calibration, tables only (predicted vs observed subject accuracy, per seed then averaged)")
    print(cal.set_index(["budget", "role"])[["rmse_pooled", "corr_pooled", "corr_within_subject"]]
          .round(3).unstack("budget").to_string())


def spec_revision(spec: Path) -> tuple[str, str]:
    """The spec's revision line (the first line mentioning a revision) and the file's SHA-256."""
    text = spec.read_bytes()
    line = next((ln.strip() for ln in text.decode().splitlines() if re.search(r"\brevision\b", ln, re.IGNORECASE)),
                "no revision line found")
    return line, hashlib.sha256(text).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-tag", default="grid")
    parser.add_argument("--dev-tag", default="dev")
    parser.add_argument("--eval-tag", default="final")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(out_dir / "analysis.txt")
    spec_rev, spec_sha = spec_revision(SPEC)
    info: dict = {"spec": str(SPEC.relative_to(REPO_ROOT)), "spec_revision_line": spec_rev, "spec_sha256": spec_sha,
                  "grid_tag": args.grid_tag, "dev_tag": args.dev_tag, "eval_tag": args.eval_tag,
                  "n_boot": N_BOOT, "bootstrap_seed": SEED, "runs": [],
                  "notes": ["G1L and G2L are the logit-scale sensitivity of G1 and G2 only",
                            "calibration is reported as tables only"]}
    print(f"Held-out transfer ({info['spec']}); spec says: {spec_rev}")
    print(f"Spec SHA-256 {spec_sha}")
    print("OLMo-2 7B, MMLU. Blocks by target: train 0-55, val 56-74, test 75-93 (79-93 at h = 5).")

    sel = selection_tables(args.grid_tag)
    sel.to_csv(out_dir / "selection.csv", index=False)
    print_selection(sel)

    items = pd.read_parquet(RESPONSES, columns=["item_id", "skill"],
                            filters=[("model", "=", "olmo2-7b"), ("benchmark", "=", "mmlu"), ("checkpoint_idx", "=", 0)])
    subjects = items_by_subject(items)
    manifests = load_manifests()
    for seed in SEEDS:
        if manifest_split(manifests[seed]) != split_items(subjects, seed):
            fail(f"manifest split_seed{seed}.json does not match split_items")

    acc: dict = {}
    fig_data = None
    # Every evaluation horizon is loaded and checked before anything is reported, so a run that is
    # incomplete at a later horizon can never leave an h = 0 result labelled confirmatory.
    evals: dict = {}
    if any(path("evaluation", s, b, h, args.eval_tag).exists() for h in HORIZONS for s in SEEDS for b in BUDGETS):
        probs = []
        for h in HORIZONS:
            ev, meta = load_run("evaluation", args.eval_tag, h, "test", manifests)
            probs += coverage_problems(ev, meta, h, "evaluation", manifests, frozen_roles(sel, h), args.grid_tag)
            evals[h] = ev
        require_complete(probs, f"evaluation run (all horizons {list(HORIZONS)} are required)")
    for h in HORIZONS:
        roles_h = frozen_roles(sel, h)
        dev, meta = load_run("tuning", args.dev_tag, h, "val", manifests)
        if dev is not None:
            probs = coverage_problems(dev, meta, h, "tuning", manifests, roles_h, args.grid_tag)
            ident = identical_roles(dev)
            info["runs"].append({"set": "development", "horizon": h, "complete": not probs, "problems": probs,
                                 "role_identities": ident})
            print(f"\nAssertions passed for the development pass at h = {h}: identical slices and counts across roles, "
                  "counts equal to the tuning questions per subject, targets disjoint from the observed set."
                  + ("" if not probs else f" Coverage INCOMPLETE ({len(probs)} problems)."))
            rng = f"{int(dev['target_idx'].min())}-{int(dev['target_idx'].max())}"
            report(dev, f"{DEV_LABEL}; validation targets {rng}", h, False, acc, complete=not probs, identities=ident)
            if h == 0:
                fig_data = DEV_LABEL
        ev = evals.get(h)
        if ev is not None:
            ident = identical_roles(ev)
            info["runs"].append({"set": "evaluation", "horizon": h, "complete": True, "problems": [],
                                 "role_identities": ident})
            print(f"\nAssertions and exact coverage passed for the evaluation run at h = {h}: no tuning question scored.")
            rng = f"{int(ev['target_idx'].min())}-{int(ev['target_idx'].max())}"
            report(ev, f"evaluation questions, test block targets {rng}", h, True, acc, identities=ident)
            if h == 0:
                fig_data = "evaluation questions, test block"
    if not acc:
        sys.exit("no development or evaluation files found")
    tables = {k: pd.concat(v, ignore_index=True) for k, v in acc.items()}
    for k, v in tables.items():
        v.to_csv(out_dir / f"{'shuffle_seeds' if k == 'shuffle' else k}.csv", index=False)
    if fig_data is not None:
        lab = tables["ladder"]
        con = tables["contrasts"]
        use = "evaluation" if fig_data.startswith("evaluation") else "development"
        lab = lab[lab["label"].str.startswith(use) & (lab["horizon"] == 0)]
        con = con[con["label"].str.startswith(use)]
        plot(lab, con, fig_data.split(" (")[0] + (", validation targets" if use == "development" else ""),
             out_dir / "heldout_transfer.png")
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1))
    print(f"\nWrote the CSVs, run_info.json, analysis.txt and heldout_transfer.png to {out_dir}")


if __name__ == "__main__":
    main()
