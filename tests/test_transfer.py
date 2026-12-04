import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit, ndtr

from llm_kt.bkt import BKT
from llm_kt.drift_irt import DriftIRT
from llm_kt.evaluate import TARGET_COLUMNS, contrast_bootstrap
from llm_kt.metrics import score
from llm_kt.skill_remap import items_by_subject
from llm_kt.transfer import (
    BKTTransfer,
    GlobalAccuracy,
    LastCheckpointOnly,
    SubjectAccuracy,
    SubjectAccuracyCumulative,
    SubjectAccuracyEWMA,
    TrendOffset,
    evaluate_transfer,
    evaluation_names,
    flatten,
    grid_names,
    observed_budget,
    parse_name,
    per_subject,
    predictor_from_name,
    select_settings,
    shuffle_mappings,
    shuffle_seed,
    shuffled_groups,
    split_items,
)
from llm_kt.tskirt import to_probit

REPO_ROOT = Path(__file__).resolve().parents[1]


def subjects(sizes=(100, 173, 7, 40)) -> dict[str, list[str]]:
    return {f"s{k}": [f"s{k}_q{i}" for i in range(n)] for k, n in enumerate(sizes)}


def make_responses(n_ckpt=12, sizes=(8, 6, 10), seed=0, model="m") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subj = subjects(sizes)
    rows = []
    for t in range(n_ckpt):
        for k, (s, items) in enumerate(subj.items()):
            p = 0.3 + 0.04 * t + 0.1 * k
            for i in items:
                rows.append({"model": model, "checkpoint_idx": t, "step": t, "tokens_seen_b": pd.NA,
                             "benchmark": "mmlu", "skill": s, "item_id": i,
                             "correct": int(rng.random() < min(p, 0.95))})
    return pd.DataFrame(rows)


def params_for(df: pd.DataFrame, seed=1) -> pd.DataFrame:
    ids = sorted(df["item_id"].unique())
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"item_id": ids, "a": rng.uniform(0.8, 2.0, len(ids)), "b": rng.normal(0, 1, len(ids))})


class Recorder:
    """Stub predictor: records what it is shown and predicts 0.5."""

    name = "recorder"

    def __init__(self):
        self.calls = []

    def predict(self, history, target, horizon=1):
        self.calls.append({"hist_items": set(history["item_id"]), "hist_max": int(history["checkpoint_idx"].max()),
                           "hist_ckpts": set(history["checkpoint_idx"]), "tgt_items": set(target["item_id"]),
                           "tgt_ckpt": set(target["checkpoint_idx"]), "horizon": horizon,
                           "has_correct": "correct" in target.columns})
        return np.full(len(target), 0.5)


# -- split --------------------------------------------------------------------------------


class TestSplit:
    def test_disjoint_exhaustive_stratified(self):
        subj = subjects()
        sp = split_items(subj, seed=3)
        for s, items in subj.items():
            t, r, e = (set(sp[k][s]) for k in ("tuning", "reservoir", "evaluation"))
            assert not (t & r) and not (t & e) and not (r & e)
            assert t | r | e == set(items)
            n = len(items)
            assert len(t) == int(n * 0.25) and len(r) == int(n * 0.5) and len(e) == n - len(t) - len(r)
        assert len(sp["tuning"]["s0"]) == 25 and len(sp["reservoir"]["s0"]) == 50 and len(sp["evaluation"]["s0"]) == 25

    def test_deterministic_and_order_free(self):
        subj = subjects()
        rev = {s: list(reversed(v)) for s, v in reversed(list(subj.items()))}
        assert split_items(subj, 2) == split_items(subj, 2) == split_items(rev, 2)

    def test_tuning_independent_of_seed_rest_depends(self):
        subj = subjects()
        a, b = split_items(subj, 0), split_items(subj, 1)
        assert a["tuning"] == b["tuning"]
        assert a["reservoir"] != b["reservoir"]
        assert split_items(subj, 0, tuning_seed=7)["tuning"] != a["tuning"]

    def test_bad_fractions(self):
        with pytest.raises(ValueError):
            split_items(subjects(), 0, tuning_frac=0.5, reservoir_frac=0.5)


class TestBudget:
    def test_nested_and_whole(self):
        sp = split_items(subjects(), 0)
        res = sp["reservoir"]
        b5, b10, b25, full = (observed_budget(res, n) for n in (5, 10, 25, None))
        for s in res:
            assert b5[s] == b10[s][:5] and b10[s] == b25[s][: len(b10[s])] and b25[s] == full[s][: len(b25[s])]
            assert full[s] == res[s]
        assert len(b10["s2"]) == len(res["s2"]) == 3  # a small subject keeps its whole reservoir
        with pytest.raises(ValueError):
            observed_budget(res, 0)


class TestShuffle:
    def test_counts_preserved_in_both_sets(self):
        subj = subjects()
        skill = {i: s for s, v in subj.items() for i in v}
        sp = split_items(subj, 0)
        obs = flatten(observed_budget(sp["reservoir"], 10))
        tgt = flatten(sp["evaluation"])
        m = shuffled_groups(obs, tgt, skill, seed=5, target_set="evaluation")
        assert set(m) == set(obs) | set(tgt)
        for group in (obs, tgt):
            real = pd.Series([skill[i] for i in group]).value_counts().sort_index()
            fake = pd.Series([m[i] for i in group]).value_counts().sort_index()
            assert real.equals(fake)
        assert any(m[i] != skill[i] for i in obs)
        assert m == shuffled_groups(list(reversed(obs)), tgt, skill, seed=5, target_set="evaluation")
        assert m != shuffled_groups(obs, tgt, skill, seed=6, target_set="evaluation")

    def test_overlap_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            shuffled_groups(["a", "b"], ["b"], {"a": "x", "b": "y"}, 0)
        with pytest.raises(ValueError, match="overlap"):
            shuffle_mappings(["a"], ["b"], ["b"], {"a": "x", "b": "y"}, 0)

    def test_three_mappings_and_observed_stable_across_runs(self):
        subj = subjects()
        skill = {i: s for s, v in subj.items() for i in v}
        sp = split_items(subj, 1)
        obs = flatten(observed_budget(sp["reservoir"], 25))
        tune, ev = flatten(sp["tuning"]), flatten(sp["evaluation"])
        maps = shuffle_mappings(obs, tune, ev, skill, seed=9)
        for name, group in (("observed", obs), ("tuning", tune), ("evaluation", ev)):
            assert set(maps[name]) == set(group)
            real = pd.Series([skill[i] for i in group]).value_counts().sort_index()
            assert real.equals(pd.Series(list(maps[name].values())).value_counts().sort_index())
        sel = shuffled_groups(obs, tune, skill, 9, "tuning")       # selection run
        later = shuffled_groups(obs, ev, skill, 9, "evaluation")   # later evaluation run
        assert {i: sel[i] for i in obs} == {i: later[i] for i in obs} == maps["observed"]
        assert {i: sel[i] for i in tune} == maps["tuning"]
        assert {i: later[i] for i in ev} == maps["evaluation"]
        # the evaluation mapping is built from ids and labels alone, with no outcome table
        assert maps["evaluation"] == shuffle_mappings(obs, [], ev, skill, 9)["evaluation"]


# -- evaluate_transfer -------------------------------------------------------------------


def toy_split(df):
    sp = split_items(items_by_subject(df), 0, tuning_frac=0.25, reservoir_frac=0.5)
    return sp, flatten(sp["reservoir"]), flatten(sp["evaluation"]), flatten(sp["tuning"])


class TestEvaluateTransfer:
    @pytest.mark.parametrize("h", [0, 1, 3])
    def test_recording_stub(self, h):
        df = make_responses()
        _, obs, ev, tune = toy_split(df)
        rec = Recorder()
        res = evaluate_transfer(df, [rec], obs, ev, h, ["train", "val"])
        assert rec.calls
        for c in rec.calls:
            assert not (c["hist_items"] & set(ev)) and not (c["hist_items"] & set(tune))
            assert c["hist_items"] <= set(obs)
            assert c["tgt_items"] == set(ev)  # never an observed or tuning question
            assert c["tgt_ckpt"] == {c["hist_max"] + h}
            assert c["hist_ckpts"] == set(range(c["hist_max"] + 1))
            assert c["horizon"] == h and not c["has_correct"]
        assert (res["target_idx"] - res["origin_idx"] == h).all()
        if h == 0:
            assert (res["target_idx"] == res["origin_idx"]).all()
        assert set(res["target_set"].isna()) == {True}

    def test_overlap_rejected(self):
        df = make_responses()
        _, obs, ev, _ = toy_split(df)
        with pytest.raises(ValueError, match="both observed and targets"):
            evaluate_transfer(df, [Recorder()], obs, ev + obs[:1], 0, ["train"])

    def test_evaluation_pool_guard(self):
        df = make_responses()
        _, obs, ev, tune = toy_split(df)
        with pytest.raises(ValueError, match="unlock_evaluation"):
            evaluate_transfer(df, [Recorder()], obs, ev, 0, ["train", "val"], target_set="evaluation")
        res = evaluate_transfer(df, [Recorder()], obs, tune, 0, ["val"], target_set="tuning")
        assert set(res["target_set"]) == {"tuning"}

    def test_test_block_guard(self):
        df = make_responses(n_ckpt=20)
        _, obs, ev, _ = toy_split(df)
        for blocks in (None, "test", ["val", "test"]):
            with pytest.raises(ValueError, match="include_test"):
                evaluate_transfer(df, [Recorder()], obs, ev, 0, blocks)
        res = evaluate_transfer(df, [Recorder()], obs, ev, 0, ["train", "val"])
        assert set(res["block"]) == {"train", "val"}

    def test_test_origins_not_before_last_val(self):
        # 20 checkpoints: train 0-11, val 12-15, test 16-19
        df = make_responses(n_ckpt=20)
        _, obs, ev, _ = toy_split(df)
        for h, first in ((0, 16), (1, 16), (3, 18)):
            res = evaluate_transfer(df, [Recorder()], obs, ev, h, "test", include_test=True)
            assert res["target_idx"].min() == first
            assert res["origin_idx"].min() >= 15
            val = evaluate_transfer(df, [Recorder()], obs, ev, h, "val")
            assert sorted(val["target_idx"].unique()) == list(range(12, 16))

    def test_truncated_table_scores_without_test_rows(self):
        df = make_responses(n_ckpt=20)
        _, obs, ev, _ = toy_split(df)
        cut = df[df["checkpoint_idx"] <= 15]
        a = evaluate_transfer(cut, [GlobalAccuracy()], obs, ev, 1, ["train", "val"], n_checkpoints=20)
        b = evaluate_transfer(df, [GlobalAccuracy()], obs, ev, 1, ["train", "val"])
        pd.testing.assert_frame_equal(a, b)
        assert set(a["block"]) == {"train", "val"}

    def test_metrics_match_manual(self):
        df = make_responses()
        _, obs, ev, _ = toy_split(df)
        res = evaluate_transfer(df, [SubjectAccuracy(2.0)], obs, ev, 1, ["train", "val"],
                                seed=4, budget="half", target_set="evaluation", unlock_evaluation=True)
        assert {"seed", "budget", "target_set", "horizon", "n", "log_loss", "auc", "block"} <= set(res.columns)
        assert (res["seed"] == 4).all() and (res["budget"] == "half").all()
        row = res[(res["origin_idx"] == 6) & (res["skill"] == "s1")].iloc[0]
        h = df[df["item_id"].isin(obs) & (df["checkpoint_idx"] == 6)]
        g = h["correct"].mean()
        s = h[h["skill"] == "s1"]["correct"]
        p = (s.sum() + 2.0 * g) / (len(s) + 2.0)
        y = df[df["item_id"].isin(ev) & (df["checkpoint_idx"] == 7) & (df["skill"] == "s1")]["correct"].to_numpy()
        expect = score(y, np.full(len(y), p))
        for k in ("n", "log_loss", "brier", "accuracy"):
            assert row[k] == pytest.approx(expect[k])
        assert np.isnan(row["auc"]) or row["auc"] == pytest.approx(0.5)
        assert row["mean_pred"] == pytest.approx(p) and row["mean_obs"] == pytest.approx(y.mean())
        assert row["block"] == "val" and row["target_idx"] == 7  # 12 checkpoints: val is 6-8


# -- baselines by hand ---------------------------------------------------------------------


def hand_history():
    # checkpoint 0: s0 1/2, s1 0/2 -> g0 = 1/4; checkpoint 1: s0 2/2, s1 1/2 -> g1 = 3/4
    rows = [(0, "s0", "a", 1), (0, "s0", "b", 0), (0, "s1", "c", 0), (0, "s1", "d", 0),
            (1, "s0", "a", 1), (1, "s0", "b", 1), (1, "s1", "c", 1), (1, "s1", "d", 0)]
    h = pd.DataFrame(rows, columns=["checkpoint_idx", "skill", "item_id", "correct"]).assign(model="m")
    t = pd.DataFrame({"item_id": ["e", "f", "g"], "skill": ["s0", "s1", "s9"], "checkpoint_idx": 1})
    return h, t


class TestBaselinesByHand:
    a = 2.0

    def acc(self):
        a = self.a
        s0 = [(1 + a * 0.25) / (2 + a), (2 + a * 0.75) / (2 + a)]
        s1 = [(0 + a * 0.25) / (2 + a), (1 + a * 0.75) / (2 + a)]
        return s0, s1, [0.25, 0.75]

    def test_global(self):
        h, t = hand_history()
        assert GlobalAccuracy().predict(h, t) == pytest.approx([0.75] * 3)

    def test_subject(self):
        h, t = hand_history()
        s0, s1, _g = self.acc()
        assert SubjectAccuracy(self.a).predict(h, t) == pytest.approx([s0[1], s1[1], 0.75])

    def test_cumulative_and_ewma(self):
        h, t = hand_history()
        s0, s1, _g = self.acc()
        assert SubjectAccuracyCumulative(self.a).predict(h, t) == pytest.approx(
            [np.mean(s0), np.mean(s1), 0.75])
        r = 0.5
        w = np.array([r, 1.0])
        assert SubjectAccuracyEWMA(self.a, r).predict(h, t) == pytest.approx(
            [w @ s0 / w.sum(), w @ s1 / w.sum(), 0.75])

    def test_trend_offset_prob(self):
        h, t = hand_history()
        s0, s1, g = self.acc()
        d0 = np.array(s0) - g
        d1 = np.array(s1) - g
        assert TrendOffset(1.0, self.a).predict(h, t) == pytest.approx(
            np.clip([0.75 + d0.mean(), 0.75 + d1.mean(), 0.75], 0.01, 0.99))
        w = np.array([0.7, 1.0])
        assert TrendOffset(0.7, self.a).predict(h, t) == pytest.approx(
            np.clip([0.75 + w @ d0 / w.sum(), 0.75 + w @ d1 / w.sum(), 0.75], 0.01, 0.99))

    def test_frozen_offset(self):
        # three checkpoints; freeze after checkpoint 1: the offset uses checkpoints 0-1 only
        h, t = hand_history()
        h2 = h[h["checkpoint_idx"] == 1].assign(checkpoint_idx=2)
        h2.loc[h2["skill"] == "s0", "correct"] = 0  # s0 collapses at checkpoint 2
        h3 = pd.concat([h, h2], ignore_index=True)
        s0, s1, g = self.acc()
        g2 = h2["correct"].mean()
        d0 = np.array(s0) - g
        d1 = np.array(s1) - g
        p = TrendOffset(1.0, self.a, freeze_after=1).predict(h3, t)
        assert p == pytest.approx(np.clip([g2 + d0.mean(), g2 + d1.mean(), g2], 0.01, 0.99))
        assert not np.allclose(p, TrendOffset(1.0, self.a).predict(h3, t))
        # before the freeze point it equals G1
        assert TrendOffset(1.0, self.a, freeze_after=1).predict(h, t) == pytest.approx(
            TrendOffset(1.0, self.a).predict(h, t))
        assert predictor_from_name("G1f_a2").freeze_after == 55

    def test_trend_offset_clips(self):
        h, t = hand_history()
        h = h.assign(correct=np.where(h["skill"] == "s0", 1, h["correct"]))
        h.loc[(h["skill"] == "s1") & (h["checkpoint_idx"] == 1), "correct"] = 1
        p = TrendOffset(1.0, 0.5).predict(h, t)
        assert p.max() <= 0.99 and p.min() >= 0.01

    def test_trend_offset_logit(self):
        h, t = hand_history()
        s0, s1, g = self.acc()
        lg = logit(np.array(g))
        d0 = logit(np.array(s0)) - lg
        d1 = logit(np.array(s1)) - lg
        assert TrendOffset(1.0, self.a, scale="logit").predict(h, t) == pytest.approx(
            expit([lg[1] + d0.mean(), lg[1] + d1.mean(), lg[1]]))

    def test_names_and_validation(self):
        assert TrendOffset(0.9, 5, "logit").name == "trend_offset_a5_r0.9_logit"
        with pytest.raises(ValueError):
            TrendOffset(scale="odds")
        with pytest.raises(ValueError):
            SubjectAccuracyEWMA(rho=0)
        with pytest.raises(ValueError):
            SubjectAccuracy(0).predict(*hand_history())


# -- DriftIRT and wrappers -------------------------------------------------------------------


@pytest.fixture
def irt_world():
    df = make_responses(n_ckpt=8, sizes=(30, 20))
    return df, params_for(df)


class TestDriftIRTTransfer:
    def test_unseen_item_has_zero_residual(self, irt_world):
        df, params = irt_world
        seen = df[~df["item_id"].isin(["s0_q0", "s1_q0"])]
        m = DriftIRT(params, q_theta=0.01, forecast_var_scale=0.0, residual_scale="probit")
        hist = seen[seen["checkpoint_idx"] <= 5]
        target = df[(df["checkpoint_idx"] == 5)][TARGET_COLUMNS].reset_index(drop=True)
        p = m.predict(hist, target, horizon=0)
        pi = params.set_index("item_id")
        for item in ("s0_q0", "s1_q0"):
            row = target.index[target["item_id"] == item][0]
            a, b = to_probit(pi.loc[item, "a"], pi.loc[item, "b"])
            th = m._theta_m[m._skills.get_loc(target.loc[row, "skill"])]
            assert p[row] == pytest.approx(ndtr(a * (th - b)))
        # a seen item carries its residual, so its prediction differs from the bare z
        row = target.index[target["item_id"] == "s0_q1"][0]
        a, b = to_probit(pi.loc["s0_q1", "a"], pi.loc["s0_q1", "b"])
        th = m._theta_m[m._skills.get_loc("s0")]
        assert abs(p[row] - ndtr(a * (th - b))) > 1e-6

    def test_horizon_zero_adds_no_drift(self, irt_world):
        df, params = irt_world
        hist = df[df["checkpoint_idx"] <= 4]
        tgt0 = df[df["checkpoint_idx"] == 4][TARGET_COLUMNS].reset_index(drop=True)
        tgt2 = df[df["checkpoint_idx"] == 6][TARGET_COLUMNS].reset_index(drop=True)
        m = DriftIRT(params, q_theta=0.1, q_delta=0.05, forecast_var_scale=1.0, residual_scale="probit")
        p0 = m.predict(hist, tgt0, horizon=0)
        pi = params.set_index("item_id").loc[tgt0["item_id"]]
        a, b = to_probit(pi["a"].to_numpy(), pi["b"].to_numpy())
        sk = m._skills.get_indexer(tgt0["skill"])
        it = m._items.get_indexer(tgt0["item_id"])
        mean = a * (m._theta_m[sk] - b) - m._delta_m[it]
        var = a * a * m._theta_v[sk] + m._delta_v[it]  # d_f = 0: no q terms
        assert p0 == pytest.approx(np.clip(ndtr(mean / np.sqrt(1 + var)), 1e-6, 1 - 1e-6))
        p2 = m.predict(hist, tgt2, horizon=2)
        var2 = a * a * (m._theta_v[sk] + 2 * 0.1) + m._delta_v[it] + 2 * 0.05
        assert p2 == pytest.approx(np.clip(ndtr(mean / np.sqrt(1 + var2)), 1e-6, 1 - 1e-6))

    def test_last_checkpoint_only_equals_fresh_fit(self, irt_world):
        df, params = irt_world
        kw = {"q_theta": 0.03, "forecast_var_scale": 1.0, "residual_scale": "probit"}
        wrapped = LastCheckpointOnly(DriftIRT(params, **kw), "_r")
        assert wrapped.name.endswith("_r")
        for t in range(1, 7):  # walk forward, so the inner cache is exercised
            hist = df[df["checkpoint_idx"] <= t]
            tgt = df[df["checkpoint_idx"] == t + 1][TARGET_COLUMNS].reset_index(drop=True)
            fresh = DriftIRT(params, **kw).predict(df[df["checkpoint_idx"] == t], tgt, horizon=1)
            assert wrapped.predict(hist, tgt, horizon=1) == pytest.approx(fresh)
            carried = DriftIRT(params, **kw).predict(hist, tgt, horizon=1)
            if t > 1:
                assert np.abs(carried - fresh).max() > 1e-6

    def test_t3_equals_window_one_static_irt(self, irt_world):
        from llm_kt.static_irt import StaticIRTPersistence

        df, params = irt_world
        hist = df[df["checkpoint_idx"] <= 5]
        tgt = df[df["checkpoint_idx"] == 5][TARGET_COLUMNS].reset_index(drop=True)
        t3 = predictor_from_name("T3", params)
        assert t3.predict(hist, tgt, 0) == pytest.approx(StaticIRTPersistence(params, window=1).predict(hist, tgt, 0))


class TestBKTTransfer:
    def test_horizon_zero_and_one(self, irt_world):
        df, params = irt_world
        hist = df[df["checkpoint_idx"] <= 5]
        tgt = df[df["checkpoint_idx"] == 5][TARGET_COLUMNS].reset_index(drop=True)
        kw = {"kappa": 1.0, "rho": 0.9, "anchor": "fluid", "item_params": params, "theta_lo": -2.0, "theta_hi": 1.0}
        m = BKTTransfer(**kw)
        p0 = m.predict(hist, tgt, horizon=0)
        sp = m._state["s0"]["params"]
        z = sp.filtered[-1]
        idx = np.flatnonzero(tgt["skill"] == "s0")
        pos = m._state["s0"]["items"].get_indexer(tgt["item_id"].iloc[idx])
        expect = z * (1 - sp.slip[pos]) + (1 - z) * sp.guess[pos]
        assert p0[idx] == pytest.approx(expect)
        assert m.predict(hist, tgt, horizon=1) == pytest.approx(BKT(**kw).predict(hist, tgt, horizon=1))
        with pytest.raises(ValueError):
            BKT(**kw).predict(hist, tgt, horizon=0)


# -- names, selection, seed averaging -------------------------------------------------------


class TestNames:
    def test_parse_and_build(self, irt_world):
        df, params = irt_world
        items = sorted(df["item_id"].unique())
        shuf = {0: {i: "x" for i in items}, 2: {i: "y" for i in items}}
        for name in grid_names(alphas=(1, 5), rhos=(0.9,), q_thetas=(0.01,), fvs=(0, 1)) + [
                "T0", "T3", "T5", "T1s_a5_k0", "T4s_qt0.01_fv0_k2"]:
            m = predictor_from_name(name, params, shuf, items)
            assert m.name == name
        assert parse_name("T2_a0.5_r0.95") == {"arm": "T2", "alpha": 0.5, "rho": 0.95}
        assert parse_name("T4s_qt0.003_fv1_k3") == {"arm": "T4s", "q_theta": 0.003, "fv": 1.0, "k": 3}
        with pytest.raises(ValueError):
            parse_name("X9_a1")
        with pytest.raises(ValueError, match="shuffle"):
            predictor_from_name("T4s_qt0.01_fv0_k1", params, shuf, items)

    def test_grid_sizes(self):
        g = grid_names()
        arms = pd.Series([parse_name(n)["arm"] for n in g]).value_counts()
        assert arms["G1f"] == 7 and arms["T1"] == 7 and arms["T2"] == 42 and arms["G2"] == 42 and arms["T4"] == 8 and arms["T4s"] == 8

    def test_select_and_roles(self):
        rows = []
        for name, ll in (("T1_a1", 0.6), ("T1_a5", 0.5), ("T4_qt0.01_fv0", 0.4), ("T4_qt0.1_fv1", 0.45),
                         ("T4g_qt0.1_fv1", 0.41), ("T4g_qt0.01_fv0", 0.42)):
            for blk, shift in (("val", 0.0), ("train", -1.0)):
                rows.append({"predictor": name, "block": blk, "n": 10, "log_loss": ll + shift})
        sel = select_settings(pd.DataFrame(rows))
        chosen = dict(zip(sel.loc[sel["chosen"], "arm"], sel.loc[sel["chosen"], "predictor"]))
        assert chosen == {"T1": "T1_a5", "T4": "T4_qt0.01_fv0", "T4g": "T4g_qt0.1_fv1"}
        roles = evaluation_names(chosen, shuffle_ks=(0, 1))
        assert roles["T1s"] == "T1s_a5_k0" and roles["T4g_m"] == "T4g_qt0.01_fv0"
        assert roles["T4s_m"] == "T4s_qt0.01_fv0_k0" and roles["T4s_m1"] == "T4s_qt0.01_fv0_k1"
        assert roles["T4r_matched"] == "T4r_qt0.01_fv0" and roles["T5"] == "T5"
        assert "T4r_selected" not in roles
        roles = evaluation_names({**chosen, "T4r": "T4r_qt0.1_fv1"})
        assert roles["T4r_selected"] == "T4r_qt0.1_fv1" and roles["T4r_matched"] == "T4r_qt0.01_fv0"

    def test_selection_ties_follow_grid_order(self):
        rows = [{"predictor": n, "block": "val", "n": 5, "log_loss": 0.5} for n in ("T1_a5", "T1_a0.5", "T1_a2")]
        sel = select_settings(pd.DataFrame(rows), order=["T1_a0.5", "T1_a2", "T1_a5"])
        assert sel.loc[sel["chosen"], "predictor"].item() == "T1_a0.5"

    def test_per_subject_averages_sums_over_seeds(self):
        rows = []
        for seed, ll in ((0, 0.4), (1, 0.6)):
            for o in (1, 2):
                for pred, off in (("A", 0.0), ("B", 0.1)):
                    rows.append({"predictor": pred, "skill": "s", "seed": seed, "origin_idx": o, "n": 4,
                                 "log_loss": ll + off, "brier": 0.2, "accuracy": 0.5, "auc": 0.6})
                    rows.append({"predictor": pred, "skill": "t", "seed": seed, "origin_idx": o, "n": 2,
                                 "log_loss": 1.0 + off, "brier": 0.2, "accuracy": 0.5, "auc": np.nan})
        ps = per_subject(pd.DataFrame(rows))
        a = ps[(ps["predictor"] == "A") & (ps["skill"] == "s")].iloc[0]
        assert a["n"] == 8 and a["log_loss"] == pytest.approx(0.5) and a["auc"] == pytest.approx(0.6)
        d = contrast_bootstrap(ps, {"B": 1, "A": -1}, n_boot=50).iloc[0]
        assert d["diff"] == pytest.approx(0.1) and d["n_clusters"] == 2


# -- run script guard --------------------------------------------------------------------------


def load_script():
    spec = importlib.util.spec_from_file_location("run_transfer", REPO_ROOT / "scripts" / "run_transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRunScriptGuard:
    @pytest.mark.parametrize("extra", [[], ["--include-test"], ["--blocks", "train"]])
    def test_evaluation_needs_unlock(self, monkeypatch, extra):
        mod = load_script()
        monkeypatch.setattr(sys, "argv", ["run_transfer.py", "--target-set", "evaluation", "--predictors", "T0",
                                          "--tag", "x", *extra])
        monkeypatch.setattr(mod, "load_responses", lambda *a, **k: pytest.fail("data loaded"))
        with pytest.raises(SystemExit, match="unlock-evaluation"):
            mod.main()

    def test_default_target_set_is_tuning(self, monkeypatch, tmp_path):
        mod = load_script()
        df = make_responses(n_ckpt=75, sizes=(8, 8), model="olmo2-7b")
        monkeypatch.setattr(mod, "load_responses", lambda *a, **k: df)
        monkeypatch.setattr(mod, "load_item_params", lambda: params_for(df))
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
        monkeypatch.setattr(sys, "argv", ["run_transfer.py", "--predictors", "T0", "T1_a1", "--budget", "5",
                                          "--tag", "x"])
        mod.main()
        res = pd.read_parquet(tmp_path / "transfer_tuning_s0_b5_h0_x.parquet")
        assert set(res["target_set"]) == {"tuning"} and set(res["block"]) == {"val"}
        assert sorted(res["target_idx"].unique()) == list(range(56, 75))

    def test_blocks_test_needs_flag(self, monkeypatch):
        mod = load_script()
        monkeypatch.setattr(sys, "argv", ["run_transfer.py", "--predictors", "T0",
                                          "--blocks", "test", "--tag", "x"])
        with pytest.raises(SystemExit, match="include-test"):
            mod.main()

    def test_loader_drops_test_checkpoints(self, tmp_path):
        mod = load_script()
        df = make_responses(n_ckpt=94, sizes=(2,), model="olmo2-7b")
        path = tmp_path / "r.parquet"
        df.to_parquet(path)
        assert mod.load_responses(path, include_test=False)["checkpoint_idx"].max() == 74
        assert mod.load_responses(path, include_test=True)["checkpoint_idx"].max() == 93


# -- review fixes: test-only CLI run, coverage gate, shuffle archive ---------------------------


def synthetic_parquet(tmp_path, n_ckpt=94, sizes=(8, 8)):
    df = make_responses(n_ckpt=n_ckpt, sizes=sizes, model="olmo2-7b")
    p = tmp_path / "responses.parquet"
    df.to_parquet(p)
    return df, p


class TestTestOnlyCLI:
    def test_test_blocks_two_seeds_complete(self, monkeypatch, tmp_path, capsys):
        mod = load_script()
        df, p = synthetic_parquet(tmp_path)
        monkeypatch.setattr(mod, "load_item_params", lambda: params_for(df))
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "out")
        monkeypatch.setattr(sys, "argv", [
            "run_transfer.py", "--in", str(p), "--target-set", "evaluation", "--unlock-evaluation",
            "--include-test", "--blocks", "test", "--seed", "0", "1", "--budget", "5", "--horizon", "0", "5",
            "--predictors", "T0", "T1_a1", "--tag", "x"])
        mod.main()  # returns normally: exit status 0
        out = capsys.readouterr().out
        for seed in (0, 1):
            for h, first in ((0, 75), (5, 79)):
                f = tmp_path / "out" / f"transfer_evaluation_s{seed}_b5_h{h}_x.parquet"
                assert f.exists() and f.with_suffix(".json").exists()
                res = pd.read_parquet(f)
                assert set(res["block"]) == {"test"}
                assert sorted(res["target_idx"].unique()) == list(range(first, 94))
        assert "best" not in out and "test targets 79-93" in out and "test targets 75-93" in out

    def test_progress_line(self):
        mod = load_script()
        res = pd.DataFrame({"predictor": ["A", "B", "A", "B"], "block": ["val"] * 4, "target_idx": [56, 56, 57, 57],
                            "n": 1, "log_loss": [0.5, 0.4, 0.5, 0.4]})
        line = mod.progress_line("f", res, ["A", "B"], 1.0, "tuning")
        assert "best val log-loss B 0.4000" in line and "val targets 56-57" in line
        assert "best" not in mod.progress_line("f", res, ["A", "B"], 1.0, "evaluation")
        assert "best" not in mod.progress_line("f", res.assign(block="test"), ["A", "B"], 1.0, "tuning")
        assert "no targets" in mod.progress_line("f", res.iloc[:0], ["A"], 1.0, "tuning")


def load_analyzer():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("analyze_transfer", REPO_ROOT / "scripts" / "analyze_transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def coverage_world(mod, h=0, target_set="evaluation"):
    """A complete synthetic evaluation run: 2 subjects, seeds 0-4, every budget and required role."""
    subj = {"sa": [f"a{i}" for i in range(120)], "sb": [f"b{i}" for i in range(100)]}
    manifests = {}
    for seed in mod.SEEDS:
        sp = split_items(subj, seed)
        manifests[seed] = {s: {k: sp[k][s] for k in ("tuning", "reservoir", "evaluation")} for s in sorted(subj)}
    roles = {r: f"{r}_set" for r in sorted(mod.required_roles(None))}
    expected = {b: dict(roles) for b in mod.BUDGETS}
    tkey = "evaluation" if target_set == "evaluation" else "tuning"
    rows, meta = [], {}
    for seed in mod.SEEDS:
        man = manifests[seed]
        for b in mod.BUDGETS:
            n = mod.BUDGET_N[b]
            obs = [i for s in sorted(man) for i in (man[s]["reservoir"] if n is None else man[s]["reservoir"][:n])]
            meta[(seed, b)] = {"observed": obs, "targets": [i for s in sorted(man) for i in man[s][tkey]],
                               "roles": dict(roles), "from_tuning": "grid"}
            for role, setting in roles.items():
                for t in mod.expected_targets(target_set, h):
                    for s in sorted(man):
                        rows.append({"predictor": role, "seed": seed, "budget": b, "origin_idx": t - h,
                                     "target_idx": t, "skill": s, "n": len(man[s][tkey]), "log_loss": 0.5,
                                     "brier": 0.2, "accuracy": 0.6, "auc": 0.7, "mean_pred": 0.6,
                                     "mean_obs": 0.6, "setting": setting})
    return pd.DataFrame(rows), meta, manifests, expected


class TestCoverageGate:
    def test_complete_run_passes(self):
        mod = load_analyzer()
        for h in (0, 5):
            df, meta, man, exp = coverage_world(mod, h)
            assert mod.coverage_problems(df, meta, h, "evaluation", man, exp, "grid") == []
        assert mod.expected_targets("evaluation", 5)[0] == 79 and mod.expected_targets("evaluation", 1)[0] == 75

    def test_missing_seed(self):
        mod = load_analyzer()
        df, meta, man, exp = coverage_world(mod)
        df = df[df["seed"] != 3]
        meta = {k: v for k, v in meta.items() if k[0] != 3}
        probs = mod.coverage_problems(df, meta, 0, "evaluation", man, exp, "grid")
        assert any("seed 3" in p and "no run" in p for p in probs)
        with pytest.raises(SystemExit, match="INCOMPLETE"):
            mod.require_complete(probs, "evaluation run")

    def test_checkpoint_missing_from_every_arm(self):
        mod = load_analyzer()
        df, meta, man, exp = coverage_world(mod)
        probs = mod.coverage_problems(df[df["target_idx"] != 80], meta, 0, "evaluation", man, exp, "grid")
        assert probs and all("grid incomplete" in p for p in probs)
        with pytest.raises(SystemExit):
            mod.require_complete(probs, "evaluation run")

    def test_metadata_and_prefix_checked(self):
        mod = load_analyzer()
        df, meta, man, exp = coverage_world(mod)
        bad = {k: dict(v) for k, v in meta.items()}
        bad[(0, "5")]["observed"] = list(reversed(bad[(0, "5")]["observed"]))   # right set, wrong order
        bad[(1, "10")]["roles"] = {**bad[(1, "10")]["roles"], "T4": "T4_other"}
        bad[(2, "25")]["from_tuning"] = "other"
        probs = mod.coverage_problems(df, bad, 0, "evaluation", man, exp, "grid")
        assert any("budget prefix" in p for p in probs)
        assert any("differ from the frozen selection" in p for p in probs)
        assert any("selection source" in p for p in probs)
        probs = mod.coverage_problems(df[df["predictor"] != "T4g"], meta, 0, "evaluation", man, exp, "grid")
        assert any("roles missing ['T4g']" in p for p in probs)

    def test_one_seed_one_checkpoint_is_never_confirmatory(self):
        mod = load_analyzer()
        df, meta, man, exp = coverage_world(mod)
        tiny = df[(df["seed"] == 0) & (df["target_idx"] == 75)]
        tiny_meta = {k: v for k, v in meta.items() if k[0] == 0}
        probs = mod.coverage_problems(tiny, tiny_meta, 0, "evaluation", man, exp, "grid")
        assert probs
        with pytest.raises(SystemExit):
            mod.require_complete(probs, "evaluation run")
        mod.N_BOOT = 50
        rows = mod.contrast_rows(tiny, "x", 0, confirm_ok=True, n_subjects=2, complete=not probs)
        assert len(rows) and not (rows["status"] == "confirmatory").any()
        assert (rows["status"] == "exploratory (INCOMPLETE data)").all()
        full = mod.contrast_rows(df, "x", 0, confirm_ok=True, n_subjects=2, complete=True)
        conf = full[full["status"] == "confirmatory"]
        assert list(conf["contrast"]) == ["T4 - T4g"] and set(conf["budget"]) == {"half"}

    def test_identical_roles_and_spec_revision(self, tmp_path):
        mod = load_analyzer()
        df, *_ = coverage_world(mod)
        df = df[df["budget"] == "5"].copy()
        df.loc[df["predictor"] == "T4", "log_loss"] = 0.3
        ident = mod.identical_roles(df[df["predictor"].isin(["T4", "T4r_matched", "T4r_selected"])])
        assert [i["roles"] for i in ident] == [["T4r_matched", "T4r_selected"]]
        spec = tmp_path / "s.md"
        spec.write_text("# t\n\nDate: x, revision 7 (draft).\n")
        line, sha = mod.spec_revision(spec)
        assert line == "Date: x, revision 7 (draft)." and len(sha) == 64


def run_analysis(tmp_path, monkeypatch, capsys, case):
    """analyze_transfer.main() on a synthetic evaluation run (2 subjects); returns (exit message, console, out dir)."""
    a = load_analyzer()
    a.TDIR = tmp_path / "scores"
    a.TDIR.mkdir()
    a.N_BOOT = 20
    worlds = {h: coverage_world(a, h) for h in a.HORIZONS}
    man = worlds[0][2]
    a.RESPONSES = tmp_path / "items.parquet"
    pd.DataFrame([{"item_id": i, "skill": s, "model": "olmo2-7b", "benchmark": "mmlu", "checkpoint_idx": 0}
                  for s, parts in man[0].items() for ids in parts.values() for i in ids]).to_parquet(a.RESPONSES)
    a.load_manifests = lambda: man
    a.selection_tables = lambda tag: pd.DataFrame({"chosen": [True]})
    a.print_selection = lambda sel: None
    a.frozen_roles = lambda sel, h: worlds[h][3]
    a.plot = lambda *args, **kwargs: None
    load, contrasts = a.load_run, a.contrast_rows
    a.load_run = lambda *args, **kwargs: load(*args, **kwargs, n_subjects=2)
    a.contrast_rows = lambda *args, **kwargs: contrasts(*args, **kwargs, n_subjects=2)
    for h, (df, meta, _, _) in worlds.items():
        for (seed, budget), side in meta.items():
            part = df[(df["seed"] == seed) & (df["budget"] == budget)].copy()
            part["predictor"] = part["setting"]
            part["block"] = "test"
            if case == "empty_later_horizons" and h in (1, 5):
                part["block"], part["target_idx"] = "val", 56
            if case == "missing_later_checkpoint" and h == 1:
                part = part[part["target_idx"] != 80]
            f = a.path("evaluation", seed, budget, h, "final")
            part.to_parquet(f, index=False)
            f.with_suffix(".json").write_text(json.dumps(side))
    out = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["analyze_transfer.py", "--out-dir", str(out)])
    monkeypatch.setattr(sys, "stdout", sys.stdout)   # main() installs a tee; restore afterwards
    message = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            a.main()
        except SystemExit as exc:
            message = str(exc)
    return message, capsys.readouterr().out, out


class TestAllHorizonGate:
    """No confirmatory label, on the console or in a CSV, unless every horizon of the evaluation run is complete."""

    @pytest.mark.parametrize("case,where", [("empty_later_horizons", "h=1: no rows"),
                                            ("missing_later_checkpoint", "h=1 seed 0")])
    def test_incomplete_later_horizon_blocks_h0(self, tmp_path, monkeypatch, capsys, case, where):
        message, console, out = run_analysis(tmp_path, monkeypatch, capsys, case)
        assert message is not None and message.startswith("INCOMPLETE evaluation run") and where in message
        assert "confirmatory" not in console.replace("not the confirmatory test", "")
        assert not (out / "contrasts.csv").exists() and not (out / "run_info.json").exists()

    def test_complete_run_reports_every_horizon(self, tmp_path, monkeypatch, capsys):
        message, _, out = run_analysis(tmp_path, monkeypatch, capsys, "complete")
        assert message is None
        con = pd.read_csv(out / "contrasts.csv")
        conf = con[con["status"] == "confirmatory"]
        assert set(conf["contrast"]) == {"T4 - T4g"} and set(conf["horizon"]) == {0} and set(conf["budget"]) == {"half"}
        assert [r["horizon"] for r in json.loads((out / "run_info.json").read_text())["runs"]] == [0, 1, 5]


class TestShuffleArchive:
    def test_archive_regenerates(self, tmp_path):
        mod = load_script()
        subj = subjects((60, 40))
        skill = {i: s for s, v in subj.items() for i in v}
        mod.write_shuffle_archive(subj, tmp_path, seeds=(0, 1), ks=(0, 2))
        sums = mod.write_checksums(tmp_path)
        assert len(sums.read_text().splitlines()) == 2 * 2 * (2 + 4)
        sp = split_items(subj, 1)
        obs = flatten(observed_budget(sp["reservoir"], 10))
        run = shuffled_groups(obs, flatten(sp["tuning"]), skill, shuffle_seed(1, 2), "tuning")
        arch_obs = json.loads((tmp_path / "seed1_k2_b10_observed.json").read_text())
        arch_tune = json.loads((tmp_path / "seed1_k2_tuning.json").read_text())
        assert run == {**arch_obs, **arch_tune}
        ev = shuffled_groups(obs, flatten(sp["evaluation"]), skill, shuffle_seed(1, 2), "evaluation")
        assert {i: ev[i] for i in flatten(sp["evaluation"])} == json.loads(
            (tmp_path / "seed1_k2_evaluation.json").read_text())

    def test_archived_project_mappings_regenerate(self):
        man_dir = REPO_ROOT / "data" / "processed" / "transfer" / "manifests"
        if not (man_dir / "shuffles" / "seed3_k1_b25_observed.json").exists():
            pytest.skip("project manifests not written")
        man = json.loads((man_dir / "split_seed3.json").read_text())
        skill = {i: s for s in man for k in ("tuning", "reservoir", "evaluation") for i in man[s][k]}
        obs = [i for s in sorted(man) for i in man[s]["reservoir"][:25]]
        tune = [i for s in sorted(man) for i in man[s]["tuning"]]
        run = shuffled_groups(obs, tune, skill, shuffle_seed(3, 1), "tuning")
        arch = {**json.loads((man_dir / "shuffles" / "seed3_k1_b25_observed.json").read_text()),
                **json.loads((man_dir / "shuffles" / "seed3_k1_tuning.json").read_text())}
        assert run == arch
        import hashlib
        for line in (man_dir / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256((man_dir / name).read_bytes()).hexdigest() == digest
