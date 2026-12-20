"""Held-out transfer: track a model on observed questions, predict other questions of a subject.

Design: docs/superpowers/specs/2026-11-09-heldout-transfer.md (revision 2). Every earlier
result scored a predictor on questions whose own history it had seen. Here each subject's
questions are split three ways:

    tuning      25% of the subject, drawn once from `tuning_seed` (the same for every split
                seed). Only for choosing hyperparameters; never evaluated.
    reservoir   50% of the subject, drawn per split seed from the rest. Observed budgets are
                nested prefixes of a fixed per-seed permutation of it (`observed_budget`).
    evaluation  the remaining 25%, the same for every budget of a split seed.

`evaluate_transfer` walks forward over checkpoints. At origin t a predictor sees the observed
questions' rows at checkpoints <= t (never a target question) and predicts the target
questions (tuning or evaluation set) at t + h, h = 0 allowed. Results follow the `evaluate`
schema (one row per predictor, model, origin, target, block, skill) plus `mean_pred`,
`mean_obs`, `horizon`, `seed`, `budget` and `target_set`. Scoring is always on the original
subjects, whatever labels a wrapped predictor sees.

Blocks are by target checkpoint (train 0-55, val 56-74, test 75-93 for 94 checkpoints). A
test-block target is kept only when its origin is at or after the last validation checkpoint,
so at h = 5 the test targets start at 79 and no forecast originates before a tuning
observation; h = 0 and h = 1 are unaffected. Scoring the test block needs include_test=True.

Predictors defined here (model-free ones on the probability scale unless stated):

    GlobalAccuracy                 T0   accuracy of all observed rows at the last checkpoint
    SubjectAccuracy(alpha)         T1   subject accuracy at the last checkpoint, shrunk to T0
                                        with `alpha` pseudo-observations
    SubjectAccuracyCumulative      T1c  equal-weight mean over checkpoints of the shrunk
                                        per-checkpoint subject accuracy
    SubjectAccuracyEWMA(alpha,rho) T2   the same mean with weight rho^age
    TrendOffset(alpha, rho, scale) G1/G2/G1f global accuracy at t plus the rho-weighted mean of the
                                        subject's past deviations from global (rho = 1: static
                                        offset); scale "prob" clips to [0.01, 0.99], scale
                                        "logit" adds the offset on the logit scale
    LastCheckpointOnly(p)               hands the inner predictor only the last checkpoint's
                                        rows: T3 (static IRT) and T4r (DriftIRT reset at every
                                        checkpoint)
    BKTTransfer                    T5   BKT that also answers horizon 0 (the filtered state at
                                        the origin; `forecast_state` rejects h < 1)

`predictor_from_name` builds any arm from its result name (e.g. "T2_a5_r0.9",
"T4s_qt0.01_fv0_k0"), so a selection on the tuning run is reproduced exactly in the
evaluation run.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from llm_kt.bkt import BKT, EPS, _clip_unit, _ids, clip_guess
from llm_kt.drift_irt import DriftIRT
from llm_kt.evaluate import (
    TARGET_COLUMNS,
    _block_of,
    _normalize_blocks,
    assign_blocks,
)
from llm_kt.metrics import score
from llm_kt.skill_remap import RemappedSkills, constant_skill
from llm_kt.static_irt import StaticIRTPersistence

TARGET_SETS = ("tuning", "evaluation")
PROB_CLIP = (0.01, 0.99)

# -- item split ----------------------------------------------------------------------------


def split_items(
    items_by_subject: Mapping[str, Iterable[str]],
    seed: int,
    tuning_seed: int = 12345,
    tuning_frac: float = 0.25,
    reservoir_frac: float = 0.50,
) -> dict[str, dict[str, list[str]]]:
    """Three-way split per subject: {"tuning", "reservoir", "evaluation"} -> {subject: items}.

    Subjects and items are sorted first, so the result depends only on the partition and the
    seeds. Tuning: floor(tuning_frac * n) items drawn with one generator seeded `tuning_seed`
    (the same for every `seed`). Reservoir: floor(reservoir_frac * n) items drawn from the rest
    with a generator seeded `seed`, kept in drawn order (budgets are its prefixes). Evaluation:
    everything else, sorted.
    """
    if not (0 < tuning_frac and 0 < reservoir_frac and tuning_frac + reservoir_frac < 1):
        raise ValueError(f"need positive fractions summing below 1, got {tuning_frac}, {reservoir_frac}")
    rng_t = np.random.default_rng(tuning_seed)
    rng_s = np.random.default_rng(seed)
    out: dict[str, dict[str, list[str]]] = {"tuning": {}, "reservoir": {}, "evaluation": {}}
    for subject in sorted(items_by_subject):
        items = np.array(sorted(set(items_by_subject[subject])), dtype=object)
        n = len(items)
        n_tune, n_res = int(n * tuning_frac), int(n * reservoir_frac)
        tune_pos = np.sort(rng_t.permutation(n)[:n_tune])
        rest = np.delete(items, tune_pos)
        perm = rng_s.permutation(len(rest))
        out["tuning"][subject] = list(items[tune_pos])
        out["reservoir"][subject] = list(rest[perm[:n_res]])
        out["evaluation"][subject] = sorted(rest[perm[n_res:]])
    return out


def observed_budget(reservoir_by_subject: Mapping[str, list[str]], n: int | None) -> dict[str, list[str]]:
    """First n reservoir items per subject (nested in n); n=None keeps the whole reservoir."""
    if n is not None and n < 1:
        raise ValueError(f"budget must be >= 1 or None, got {n}")
    return {s: list(items if n is None else items[:n]) for s, items in reservoir_by_subject.items()}


def flatten(by_subject: Mapping[str, Iterable[str]]) -> list[str]:
    return [i for s in sorted(by_subject) for i in by_subject[s]]


SHUFFLE_SETS = ("observed", "tuning", "evaluation")


def shuffle_within(items: Iterable[str], skill: Mapping[str, str], seed: int) -> dict[str, str]:
    """Subject labels of `items` permuted among themselves (sorted first; counts preserved)."""
    group = sorted(set(items))
    labels = np.array([skill[i] for i in group], dtype=object)
    return dict(zip(group, labels[np.random.default_rng(seed).permutation(len(group))]))


def shuffle_mappings(
    observed: Iterable[str],
    tuning: Iterable[str],
    evaluation: Iterable[str],
    skill: Mapping[str, str],
    seed: int,
) -> dict[str, dict[str, str]]:
    """Three count-preserving relabellings, each permuted within its own set.

    Set j of SHUFFLE_SETS uses the generator seeded [seed, j], so the observed mapping depends
    only on the observed set and the seed: a selection run (observed + tuning) and a later
    evaluation run (observed + evaluation) with the same seed and budget relabel the observed
    questions identically, and the evaluation mapping needs no outcome to build.
    """
    sets = {"observed": set(observed), "tuning": set(tuning), "evaluation": set(evaluation)}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sets[a] & sets[b]:
                raise ValueError(f"{a} and {b} sets overlap")
    return {name: shuffle_within(sets[name], skill, int(np.random.SeedSequence([seed, j]).generate_state(1)[0]))
            for j, name in enumerate(SHUFFLE_SETS)}


def shuffled_groups(
    observed: Iterable[str], targets: Iterable[str], skill: Mapping[str, str], seed: int,
    target_set: str = "tuning",
) -> dict[str, str]:
    """Item -> fake label for one run: the observed mapping plus the `target_set` mapping.

    Every fake group then has exactly its subject's observed count and target count.
    """
    if target_set not in TARGET_SETS:
        raise ValueError(f"target_set must be one of {TARGET_SETS}, got {target_set!r}")
    obs, tgt = set(observed), set(targets)
    if obs & tgt:
        raise ValueError("observed and target sets overlap")
    other = "evaluation" if target_set == "tuning" else "tuning"
    maps = shuffle_mappings(obs, tgt if target_set == "tuning" else (),
                            tgt if target_set == "evaluation" else (), skill, seed)
    assert not maps[other]
    return {**maps["observed"], **maps[target_set]}


def shuffle_seed(split_seed: int, k: int) -> int:
    """Seed of shuffle k under split seed `split_seed` (distinct for k, split_seed < 1000)."""
    return 1000 * (k + 1) + split_seed


# -- model-free predictors ------------------------------------------------------------------


def subject_table(history: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.Series]:
    """Shrunk subject accuracy per (checkpoint, subject) and global accuracy per checkpoint.

    acc[t, s] = (k[t, s] + alpha * g[t]) / (n[t, s] + alpha), g[t] the accuracy of every
    history row at t. A subject without rows at t gets g[t].
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    agg = history.groupby(["checkpoint_idx", "skill"])["correct"].agg(["sum", "count"])
    k = agg["sum"].unstack(fill_value=0).astype(float)
    n = agg["count"].unstack(fill_value=0).astype(float)
    glob = k.sum(axis=1) / n.sum(axis=1)
    acc = k.add(alpha * glob, axis=0).div(n + alpha)
    return acc, glob


def _recency_weights(ckpts: pd.Index, rho: float) -> np.ndarray:
    age = ckpts.max() - ckpts.to_numpy(dtype=float)
    return np.power(rho, age)


def _check_rho(rho: float) -> None:
    if not 0 < rho <= 1:
        raise ValueError(f"rho must be in (0, 1], got {rho}")


class GlobalAccuracy:
    """T0: P = accuracy of every observed row at the last history checkpoint."""

    name = "global_acc"

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        last = history[history["checkpoint_idx"] == history["checkpoint_idx"].max()]
        return np.full(len(target), float(last["correct"].mean()))


class SubjectAccuracy:
    """T1: the subject's accuracy at the last checkpoint, shrunk toward global by `alpha`."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.name = f"subject_acc_a{alpha:g}"

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        acc, glob = subject_table(history, self.alpha)
        last = acc.iloc[-1]
        return target["skill"].map(last).fillna(glob.iloc[-1]).to_numpy(dtype=float)


class SubjectAccuracyEWMA:
    """T2: rho^age-weighted mean over checkpoints of the shrunk subject accuracy."""

    def __init__(self, alpha: float = 1.0, rho: float = 0.9):
        _check_rho(rho)
        self.alpha = alpha
        self.rho = rho
        self.name = f"subject_acc_ewma_a{alpha:g}_r{rho:g}"

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        acc, glob = subject_table(history, self.alpha)
        w = _recency_weights(acc.index, self.rho)
        p = pd.Series(w @ acc.to_numpy() / w.sum(), index=acc.columns)
        return target["skill"].map(p).fillna(glob.iloc[-1]).to_numpy(dtype=float)


class SubjectAccuracyCumulative(SubjectAccuracyEWMA):
    """T1c: equal weight on every past checkpoint (no-drift control); EWMA with rho = 1."""

    def __init__(self, alpha: float = 1.0):
        super().__init__(alpha=alpha, rho=1.0)
        self.name = f"subject_acc_cum_a{alpha:g}"


class TrendOffset:
    """G1 (rho = 1) / G2 (rho < 1): global accuracy at t plus a subject offset.

    The offset is the rho^age-weighted mean of the subject's past deviations from global,
    acc[k, s] - g[k] (scale "prob", result clipped to [0.01, 0.99]) or
    logit(acc[k, s]) - logit(g[k]) (scale "logit", added to logit(g[t]); inputs clipped to
    [0.01, 0.99] before the logit). A subject never observed gets global accuracy.

    freeze_after=c (G1f): only checkpoints k <= c enter the offset, so for origins after c the
    offset is the one estimated on checkpoints 0..c, held fixed, while g[t] still moves.
    """

    def __init__(self, rho: float = 1.0, alpha: float = 1.0, scale: str = "prob",
                 freeze_after: int | None = None):
        _check_rho(rho)
        if scale not in ("prob", "logit"):
            raise ValueError(f"scale must be 'prob' or 'logit', got {scale!r}")
        self.rho = rho
        self.alpha = alpha
        self.scale = scale
        self.freeze_after = freeze_after
        self.name = (f"trend_offset_a{alpha:g}_r{rho:g}" + ("_logit" if scale == "logit" else "")
                     + ("" if freeze_after is None else f"_frz{freeze_after}"))

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        acc, glob = subject_table(history, self.alpha)
        w = _recency_weights(acc.index, self.rho)
        if self.freeze_after is not None and acc.index.min() <= self.freeze_after:
            w = np.where(acc.index.to_numpy() <= self.freeze_after, w, 0.0)
        a, g = acc.to_numpy(), glob.to_numpy()
        if self.scale == "logit":
            a, g = logit(np.clip(a, *PROB_CLIP)), logit(np.clip(g, *PROB_CLIP))
        off = pd.Series(w @ (a - g[:, None]) / w.sum(), index=acc.columns)
        z = g[-1] + target["skill"].map(off).fillna(0.0).to_numpy(dtype=float)
        return expit(z) if self.scale == "logit" else np.clip(z, *PROB_CLIP)


# -- wrappers -------------------------------------------------------------------------------


class LastCheckpointOnly:
    """Hand the inner predictor only the history rows at the last checkpoint (no carried state)."""

    def __init__(self, predictor, suffix: str = "_last"):
        self.predictor = predictor
        self.name = predictor.name + suffix

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        last = history[history["checkpoint_idx"] == history["checkpoint_idx"].max()]
        return np.asarray(self.predictor.predict(last, target, horizon=horizon), dtype=float)


class BKTTransfer(BKT):
    """BKT that also handles horizon 0: the filtered P(learned) at the origin, no transition.

    For horizon >= 1 this is `BKT.predict` unchanged; the body is repeated here only because
    `forecast_state` rejects h = 0.
    """

    def predict(self, history: pd.DataFrame, target: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        if horizon >= 1:
            return super().predict(history, target, horizon=horizon)
        self.fit(history)
        p = np.full(len(target), self._global_last)
        items_all = _ids(target["item_id"])
        for skill, idx in target.groupby("skill").indices.items():
            st = self._state.get(skill)
            if st is None:
                continue
            sp = st["params"]
            z = sp.filtered[-1]
            items = items_all[idx]
            pos = st["items"].get_indexer(items)
            hit = pos >= 0
            a_g, a_s = self._anchor_arrays(items)
            if a_g is None:
                g0, s0 = np.full(len(items), sp.guess_s), np.full(len(items), sp.slip_s)
            else:
                s0 = _clip_unit(np.where(np.isnan(a_s), sp.slip_s, a_s))
                g0 = clip_guess(np.where(np.isnan(a_g), sp.guess_s, a_g), s0)
            guess = np.where(hit, sp.guess[np.where(hit, pos, 0)], g0)
            slip = np.where(hit, sp.slip[np.where(hit, pos, 0)], s0)
            p[idx] = z * (1.0 - slip) + (1.0 - z) * guess
        return np.clip(p, EPS, 1.0 - EPS)


# -- predictors by name -----------------------------------------------------------------------

DRIFT_FIXED = {"q_delta": 0.01, "delta_prior_var": 1.0, "residual_scale": "probit"}
BKT_ARCHIVED = {"kappa": 1.0, "rho": 0.9, "anchor": "fluid", "theta_lo": -2.0, "theta_hi": 1.0}
ARMS = ("T0", "T1", "T1s", "T1c", "T2", "G1", "G2", "G1f", "G1L", "G2L", "T3", "T4r", "T4", "T4g", "T4s",
        "T5")
FREEZE_AFTER = 55  # G1f: subject offsets from the train block only (checkpoints 0..55)
SHUFFLED_ARMS = ("T1s", "T4s")


def arm_of(name: str) -> str:
    return name.split("_")[0]


def parse_name(name: str) -> dict:
    """{"arm", "alpha", "rho", "q_theta", "fv", "k"} from a result name (absent keys omitted)."""
    out: dict = {"arm": arm_of(name)}
    for key, tok in (("alpha", "a"), ("rho", "r"), ("q_theta", "qt"), ("fv", "fv"), ("k", "k")):
        m = re.search(rf"_{tok}([0-9.e+-]+)(?=_|$)", name)
        if m:
            out[key] = int(m.group(1)) if key == "k" else float(m.group(1))
    if out["arm"] not in ARMS:
        raise ValueError(f"unknown arm in predictor name {name!r}")
    return out


def predictor_from_name(
    name: str,
    item_params: pd.DataFrame | None = None,
    shuffles: Mapping[int, Mapping[str, str]] | None = None,
    all_items: Iterable[str] | None = None,
):
    """Build the predictor a result name stands for; its `.name` is set to `name`.

    shuffles: {k: item -> fake label} for T1s / T4s (k defaults to 0); all_items: every item
    the run touches (observed and targets), for T4g's single label.
    """
    p = parse_name(name)
    arm = p["arm"]
    alpha = p.get("alpha", 1.0)
    if arm == "T0":
        m = GlobalAccuracy()
    elif arm in ("T1", "T1s"):
        m = SubjectAccuracy(alpha)
    elif arm == "T1c":
        m = SubjectAccuracyCumulative(alpha)
    elif arm == "T2":
        m = SubjectAccuracyEWMA(alpha, p["rho"])
    elif arm in ("G1", "G1L"):
        m = TrendOffset(1.0, alpha, "logit" if arm == "G1L" else "prob")
    elif arm == "G1f":
        m = TrendOffset(1.0, alpha, "prob", freeze_after=FREEZE_AFTER)
    elif arm in ("G2", "G2L"):
        m = TrendOffset(p["rho"], alpha, "logit" if arm == "G2L" else "prob")
    elif arm == "T3":
        m = LastCheckpointOnly(StaticIRTPersistence(_need(item_params, name), window=1))
    elif arm in ("T4", "T4g", "T4s", "T4r"):
        m = DriftIRT(_need(item_params, name), q_theta=p["q_theta"], forecast_var_scale=p["fv"], **DRIFT_FIXED)
        if arm == "T4r":
            m = LastCheckpointOnly(m)
        elif arm == "T4g":
            if all_items is None:
                raise ValueError(f"{name}: T4g needs all_items")
            m = RemappedSkills(m, constant_skill(all_items), "_gskill")
    elif arm == "T5":
        m = BKTTransfer(item_params=_need(item_params, name), **BKT_ARCHIVED)
    else:  # pragma: no cover - parse_name rejects unknown arms
        raise ValueError(name)
    if arm in SHUFFLED_ARMS:
        k = p.get("k", 0)
        if not shuffles or k not in shuffles:
            raise ValueError(f"{name}: needs shuffle mapping k={k}")
        m = RemappedSkills(m, shuffles[k], f"_shuf{k}")
    m.name = name
    return m


def _need(item_params, name):
    if item_params is None:
        raise ValueError(f"{name}: needs item_params")
    return item_params


def grid_names(
    alphas=(0.5, 1, 2, 5, 10, 20, 50),
    rhos=(0.5, 0.7, 0.8, 0.9, 0.95, 1),
    q_thetas=(0.003, 0.01, 0.03, 0.1),
    fvs=(0, 1),
    arms: Iterable[str] = ("T1", "T1c", "T2", "G1", "G2", "G1f", "G1L", "G2L", "T4", "T4g", "T4s", "T4r"),
) -> list[str]:
    """Every tuning-grid name of the given arms (spec section 5)."""
    out = []
    for arm in arms:
        if arm in ("T1", "T1c", "G1", "G1f", "G1L"):
            out += [f"{arm}_a{a:g}" for a in alphas]
        elif arm in ("T2", "G2", "G2L"):
            out += [f"{arm}_a{a:g}_r{r:g}" for a in alphas for r in rhos]
        elif arm in ("T4", "T4g", "T4r"):
            out += [f"{arm}_qt{q:g}_fv{f:g}" for q in q_thetas for f in fvs]
        elif arm == "T4s":
            out += [f"T4s_qt{q:g}_fv{f:g}_k0" for q in q_thetas for f in fvs]
        elif arm in ("T0", "T3", "T5"):
            out.append(arm)
        else:
            raise ValueError(f"no grid for arm {arm!r}")
    return out


def select_settings(tuning: pd.DataFrame, block: str = "val", order: list[str] | None = None) -> pd.DataFrame:
    """Validation log-loss of every tuned name, ranked within arm; `chosen` marks the minimum.

    Log-loss is pooled over every (origin, target, subject) slice of the block, weighted by n.
    Ties are broken by grid order (`order`, e.g. the run's predictor list), falling back to
    name order for names not in it, so the selection is deterministic.
    """
    v = tuning[tuning["block"] == block]
    if v.empty:
        raise ValueError(f"no {block} rows in the tuning results")
    g = v.assign(_ll=v["log_loss"] * v["n"]).groupby("predictor")[["_ll", "n"]].sum()
    out = pd.DataFrame({"log_loss": g["_ll"] / g["n"], "n": g["n"]}).reset_index()
    out["arm"] = out["predictor"].map(arm_of)
    pos = {n: i for i, n in enumerate(order or [])}
    out["_order"] = out["predictor"].map(lambda n: pos.get(n, len(pos)))
    out = out.sort_values(["arm", "log_loss", "_order", "predictor"]).drop(columns="_order").reset_index(drop=True)
    out["rank"] = out.groupby("arm").cumcount()
    out["chosen"] = out["rank"] == 0
    out["minus_best"] = out["log_loss"] - out.groupby("arm")["log_loss"].transform("min")
    return out


def evaluation_names(chosen: Mapping[str, str], shuffle_ks=(0, 1, 2, 3), with_bkt: bool = True) -> dict[str, str]:
    """Role -> predictor name for an evaluation run from the per-arm winners of `select_settings`.

    Roles: every arm (independently selected; the reset arm's role is T4r_selected), T1s at T1's
    alpha, T4g_m / T4s_m / T4r_matched at T4's winning setting (the matched rows), T4s_m<k> for
    the extra shuffle seeds at T4's setting, and T0, T3 (and T5) which have no grid.
    """
    t4 = chosen["T4"].split("_", 1)[1]  # "qt.._fv.."
    roles = {"T0": "T0", "T3": "T3"}
    for arm in ("T1", "T1c", "T2", "G1", "G2", "G1f", "G1L", "G2L", "T4", "T4g", "T4s"):
        if arm in chosen:
            roles[arm] = chosen[arm]
    if "T4r" in chosen:
        roles["T4r_selected"] = chosen["T4r"]
    roles["T1s"] = "T1s_" + chosen["T1"].split("_", 1)[1] + "_k0"
    roles["T4g_m"] = f"T4g_{t4}"
    roles["T4r_matched"] = f"T4r_{t4}"
    for k in shuffle_ks:
        roles["T4s_m" if k == 0 else f"T4s_m{k}"] = f"T4s_{t4}_k{k}"
    if with_bkt:
        roles["T5"] = "T5"
    return roles


# -- evaluation ------------------------------------------------------------------------------


def transfer_blocks(n_checkpoints: int) -> dict[str, tuple[int, int]]:
    return assign_blocks(n_checkpoints)


def evaluate_transfer(
    responses: pd.DataFrame,
    predictors: list,
    observed_items: Iterable[str],
    target_items: Iterable[str],
    horizon: int,
    blocks: str | list[str] | None,
    min_history: int = 2,
    n_checkpoints: int | None = None,
    include_test: bool = False,
    seed: int | None = None,
    budget: str | int | None = None,
    target_set: str | None = None,
    unlock_evaluation: bool = False,
) -> pd.DataFrame:
    """Score every predictor on target items at t + h given observed items up to t.

    responses: one model's long table (may be truncated in time; n_checkpoints fixes the block
    boundaries). Origins t run from min_history - 1 to n_checkpoints - 1 - h. Only targets in
    `blocks` are scored; any test-block target needs include_test=True (blocks=None means all
    blocks and so also needs it), and a test target is skipped when its origin precedes the
    last validation checkpoint. A run labelled target_set="evaluation" needs
    unlock_evaluation=True (the evaluation pool stays unscored until the design is frozen).
    Raises if observed and target items overlap, if a target
    checkpoint has no rows, or if a predictor returns anything but probabilities.
    """
    if horizon < 0:
        raise ValueError(f"horizon must be >= 0, got {horizon}")
    if min_history < 1:
        raise ValueError(f"min_history must be >= 1, got {min_history}")
    if target_set is not None and target_set not in TARGET_SETS:
        raise ValueError(f"target_set must be one of {TARGET_SETS}, got {target_set!r}")
    if target_set == "evaluation" and not unlock_evaluation:
        raise ValueError("scoring the evaluation pool needs unlock_evaluation=True")
    chosen = _normalize_blocks(blocks)
    if not include_test and (chosen is None or "test" in chosen):
        raise ValueError("scoring the test block needs include_test=True")
    models = responses["model"].unique()
    if len(models) != 1:
        raise ValueError(f"evaluate_transfer expects one model, got {list(models)}")
    model = models[0]
    obs = pd.Index(pd.unique(np.asarray(list(observed_items), dtype=object)))
    tgt = pd.Index(pd.unique(np.asarray(list(target_items), dtype=object)))
    if len(obs.intersection(tgt)):
        raise ValueError(f"{len(obs.intersection(tgt))} items are both observed and targets")

    ids = _ids(responses["item_id"])
    obs_rows = responses[obs.get_indexer(ids) >= 0].sort_values(["checkpoint_idx", "item_id"])
    obs_rows = obs_rows.reset_index(drop=True)
    tgt_rows = responses[tgt.get_indexer(ids) >= 0].sort_values(["checkpoint_idx", "item_id"])
    obs_ckpt = obs_rows["checkpoint_idx"].to_numpy()
    tgt_by_ckpt = dict(tuple(tgt_rows.groupby("checkpoint_idx", sort=True)))

    n_ckpt = n_checkpoints if n_checkpoints is not None else int(responses["checkpoint_idx"].max()) + 1
    ranges = transfer_blocks(n_ckpt)
    val_last = ranges["val"][1]
    extra = {"horizon": horizon, "seed": seed, "budget": None if budget is None else str(budget),
             "target_set": target_set}
    rows = []
    for origin in range(min_history - 1, n_ckpt - horizon):
        target_idx = origin + horizon
        block = _block_of(target_idx, ranges)
        if chosen is not None and block not in chosen:
            continue
        if block == "test" and origin < val_last:
            continue
        end = int(np.searchsorted(obs_ckpt, origin, side="right"))
        if end == 0:
            continue
        history = obs_rows.iloc[:end]
        trows = tgt_by_ckpt.get(target_idx)
        if trows is None or trows.empty:
            raise ValueError(f"no target rows at checkpoint {target_idx}")
        target = trows[TARGET_COLUMNS].reset_index(drop=True)
        y = trows["correct"].to_numpy(dtype=float)
        groups = target.groupby("skill").indices
        base = {"model": model, "origin_idx": origin, "target_idx": target_idx, "block": block}
        for predictor in predictors:
            p = np.asarray(predictor.predict(history, target, horizon=horizon), dtype=float)
            if p.shape != y.shape:
                raise ValueError(f"{predictor.name}: predicted {p.shape}, expected {y.shape}")
            if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
                raise ValueError(f"{predictor.name}: predictions must be finite probabilities in [0, 1]")
            for skill, idx in groups.items():
                rows.append({"predictor": predictor.name, **base, "skill": skill, **score(y[idx], p[idx]),
                             "mean_pred": float(p[idx].mean()), "mean_obs": float(y[idx].mean()), **extra})
    return pd.DataFrame(rows)


# -- seed-averaged contrasts ----------------------------------------------------------------


def per_subject(results: pd.DataFrame) -> pd.DataFrame:
    """One slice per (predictor, skill): loss sums and counts averaged over seeds (spec section 5).

    log_loss, brier and accuracy are mean-over-seeds sums divided by mean-over-seeds counts;
    auc is the mean over that subject's slices. The frame feeds `contrast_bootstrap` with
    cluster="skill", so subjects are resampled jointly across predictors.
    """
    r = results.assign(**{f"_{m}": results[m] * results["n"] for m in ("log_loss", "brier", "accuracy")})
    per_seed = r.groupby(["predictor", "skill", "seed"]).agg(
        n=("n", "sum"), _log_loss=("_log_loss", "sum"), _brier=("_brier", "sum"),
        _accuracy=("_accuracy", "sum"), auc=("auc", "mean"))
    m = per_seed.groupby(["predictor", "skill"]).mean()
    out = pd.DataFrame({"n": m["n"]})
    for k in ("log_loss", "brier", "accuracy"):
        out[k] = m[f"_{k}"] / m["n"]
    out["auc"] = m["auc"]
    return out.reset_index()
