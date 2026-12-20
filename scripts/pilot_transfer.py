#!/usr/bin/env python
"""Baseline-only pilot of the held-out-item transfer test (OLMo-2 7B, MMLU).

Usage:
    python scripts/pilot_transfer.py

Splits the items of every subject into observed and held-out sets (five seeds), and at every
checkpoint predicts the held-out items from the observed ones with five model-free predictors:
global accuracy, subject accuracy, recency-weighted subject accuracy, the equal-weight
cumulative subject accuracy (no-drift control), and subject accuracy under a random
relabelling that preserves every subject's observed and evaluation counts. The evaluation pool
is a fixed half of each subject; observed budgets are nested subsets of the other half. Uses checkpoints 0 to 74 only, so the
test block (75 to 93) stays untouched for the pre-specified analysis in
docs/superpowers/specs/2026-11-09-heldout-transfer.md. Prints one line per horizon and
observed-set size: log-loss per predictor, paired differences with subject-bootstrap
intervals, and subject-level calibration (RMSE and correlation of predicted against
observed held-out subject accuracy).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = Path(__file__).resolve().parents[1] / "data" / "processed" / "fluid_responses.parquet"
df = pq.read_table(P, filters=[("model", "=", "olmo2-7b"), ("benchmark", "=", "mmlu")],
                   columns=["checkpoint_idx", "skill", "item_id", "correct"]).to_pandas()
df = df[df.checkpoint_idx <= 74]
Y = df.pivot(index="item_id", columns="checkpoint_idx", values="correct").sort_index()
skill = df.drop_duplicates("item_id").set_index("item_id")["skill"].reindex(Y.index)
skills = np.sort(skill.unique()); sidx = pd.Categorical(skill, categories=skills).codes
Yv = Y.to_numpy(dtype=float); n_items, T = Yv.shape; S = len(skills)
print("items", n_items, "checkpoints", T, "subjects", S, "items/subject min/median/max",
      np.bincount(sidx).min(), int(np.median(np.bincount(sidx))), np.bincount(sidx).max())
EPS = 1e-6
def ll(p, y): p = np.clip(p, EPS, 1 - EPS); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def split(seed, n_train):
    """Fixed evaluation pool (half of each subject) and a nested observed subset of the other half."""
    rng = np.random.default_rng(seed); tr = np.zeros(n_items, bool); te = np.zeros(n_items, bool)
    for s in range(S):
        idx = rng.permutation(np.flatnonzero(sidx == s)); half = len(idx) // 2
        reservoir, pool = idx[:half], idx[half:]
        k = half if n_train is None else min(n_train, half)
        tr[reservoir[:k]] = True      # nested: the first k of the reservoir; the rest stay unused
        te[pool] = True               # same evaluation questions for every budget
    return tr, te
def subj_acc(tr, groups, G, alpha=1.0):
    """shrunk accuracy per group per checkpoint from train items; returns (G, T) and global (T,)"""
    glob = Yv[tr].mean(0)
    num = np.zeros((G, T)); den = np.zeros(G)
    np.add.at(num, groups[tr], Yv[tr]); np.add.at(den, groups[tr], 1.0)
    return (num + alpha * glob) / (den[:, None] + alpha), glob
def run(n_train, h, seeds=range(5), rho=0.9):
    rows = []
    for seed in seeds:
        tr, te = split(seed, n_train)
        acc, glob = subj_acc(tr, sidx, S)
        # shuffled control: permute labels within the observed set and within the evaluation
        # pool separately, so every fake group keeps its subject's observed and evaluation counts
        rng = np.random.default_rng(1000 + seed); shuf = sidx.copy()
        shuf[tr] = rng.permutation(sidx[tr]); shuf[te] = rng.permutation(sidx[te])
        acc_sh, _ = subj_acc(tr, shuf, S)
        ew = np.zeros_like(acc); cum = np.zeros_like(acc); w = 0.0; num = np.zeros(S)
        for t in range(T):
            num = rho * num + acc[:, t]; w = rho * w + 1.0; ew[:, t] = num / w
            cum[:, t] = acc[:, : t + 1].mean(1)       # no-drift control: equal weight on every past checkpoint
        # global trend plus a subject offset: static (equal-weight mean of past deviations) or recent (rho-weighted)
        dev = acc - glob[None]; off_static = np.cumsum(dev, 1) / np.arange(1, T + 1)[None]
        off_recent = np.zeros_like(dev); wn = 0.0; nn = np.zeros(S)
        for t in range(T):
            nn = rho * nn + dev[:, t]; wn = rho * wn + 1.0; off_recent[:, t] = nn / wn
        g_static = np.clip(glob[None] + off_static, 0.01, 0.99); g_recent = np.clip(glob[None] + off_recent, 0.01, 0.99)
        ts = np.arange(2, T - h)                      # origins
        yt = Yv[te][:, ts + h]                        # targets: evaluation questions at t+h
        preds = {"global": np.broadcast_to(glob[ts], yt.shape),
                 "subject": acc[sidx[te]][:, ts], "subject_ewma": ew[sidx[te]][:, ts],
                 "subject_cum": cum[sidx[te]][:, ts], "shuffled": acc_sh[shuf[te]][:, ts],
                 "trend_static": g_static[sidx[te]][:, ts], "trend_recent": g_recent[sidx[te]][:, ts]}
        for name, p in preds.items():
            l = ll(p, yt)                              # (items, origins)
            per_s = np.array([l[sidx[te] == s].sum() for s in range(S)])
            n_s = np.array([(sidx[te] == s).sum() * len(ts) for s in range(S)])
            rows.append((seed, name, per_s, n_s))
        obs = np.array([Yv[te][sidx[te] == s][:, ts + h].mean(0) for s in range(S)])
        rows.append((seed, "_rmse_subject", np.sqrt(((acc[:, ts] - obs) ** 2).mean()), None))
        rows.append((seed, "_rmse_global", np.sqrt(((glob[ts][None] - obs) ** 2).mean()), None))
        rows.append((seed, "_corr_subject", np.corrcoef(acc[:, ts].ravel(), obs.ravel())[0, 1], None))
        # within-subject correlation over checkpoints (subject mean removed), averaged over subjects
        a, o = acc[:, ts] - acc[:, ts].mean(1, keepdims=True), obs - obs.mean(1, keepdims=True)
        rows.append((seed, "_corr_within", np.mean((a * o).sum(1) / np.sqrt((a * a).sum(1) * (o * o).sum(1))), None))
        rows.append((seed, "_n_eval", int(te.sum()), None))
    return rows
def summarize(rows, B=2000):
    names = ["global", "subject", "subject_ewma", "subject_cum", "shuffled", "trend_static", "trend_recent"]
    tot = {n: np.mean([r[2] for r in rows if r[1] == n], 0) for n in names}   # mean over seeds, per subject sums
    n_s = np.mean([r[3] for r in rows if r[1] == "global"], 0)
    out = {n: tot[n].sum() / n_s.sum() for n in names}
    rng = np.random.default_rng(0); draws = rng.integers(0, S, (B, S))
    def diff(a, b):
        d = (tot[a][draws].sum(1) - tot[b][draws].sum(1)) / n_s[draws].sum(1)
        return out[a] - out[b], np.percentile(d, 2.5), np.percentile(d, 97.5)
    ex = {k: np.mean([r[2] for r in rows if r[1] == k]) for k in ("_rmse_subject", "_rmse_global", "_corr_subject", "_corr_within", "_n_eval")}
    return out, {"subject-global": diff("subject", "global"), "subject-shuffled": diff("subject", "shuffled"),
                 "ewma-subject": diff("subject_ewma", "subject"),
                 "trend_static-global": diff("trend_static", "global"), "trend_recent-trend_static": diff("trend_recent", "trend_static"),
                 "trend_recent-subject": diff("trend_recent", "subject")}, ex
for h in (0, 1, 5):
    for n_train in (5, 10, 25, None):
        out, d, ex = summarize(run(n_train, h))
        print(f"h={h} n_train={'half' if n_train is None else n_train:>4} | "
              + " ".join(f"{k}={v:.4f}" for k, v in out.items())
              + " | " + " ".join(f"{k}={v[0]:+.4f}[{v[1]:+.4f},{v[2]:+.4f}]" for k, v in d.items())
              + f" | rmse subj={ex['_rmse_subject']:.3f} glob={ex['_rmse_global']:.3f} corr={ex['_corr_subject']:.3f}"
                f" corr_within={ex['_corr_within']:.3f} n_eval={ex['_n_eval']:.0f}")
