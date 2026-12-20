#!/usr/bin/env python
"""Held-out transfer runs (docs/superpowers/specs/2026-11-09-heldout-transfer.md).

Usage:
    # tuning grid: tuning questions, validation targets, split seed 0
    python scripts/run_transfer.py --seed 0 --budget 5 10 25 half --horizon 0 \
        --predictors T0 T1 T1c T2 G1 G2 G1f G1L G2L T3 T4 T4g T4s T4r --tag grid
    # development pass: the selected settings on tuning questions, seeds 0-4
    python scripts/run_transfer.py --seed 0 1 2 3 4 --budget 5 10 25 half --horizon 0 \
        --from-tuning grid --tag dev
    # split manifests (item ids only) for seeds 0-4 and the tuning seed
    python scripts/run_transfer.py --write-manifests
    # the frozen evaluation (only once the spec is frozen)
    python scripts/run_transfer.py --target-set evaluation --unlock-evaluation --include-test \
        --seed 0 1 2 3 4 --budget 5 10 25 half --horizon 0 --from-tuning grid --blocks test --tag final

OLMo-2 7B, MMLU. Each subject's questions are split into tuning (25%, fixed), observed
reservoir (50%) and evaluation pool (25%) per split seed (`llm_kt.transfer.split_items`);
the budget is the number of reservoir questions observed per subject (5, 10, 25 or half,
the whole reservoir). At origin t every predictor sees the observed questions up to t and
predicts the target questions (tuning or evaluation set) at t + h.

Evaluation-pool guard. --target-set defaults to tuning; scoring the evaluation pool at any
checkpoint needs --unlock-evaluation, and targets 75 to 93 additionally need --include-test.

Test-block guard. Without --include-test the response table is read with a filter
checkpoint_idx <= 74 (the last validation checkpoint), so no response at a test checkpoint
is ever loaded, and only train and validation targets are scored (tuning runs: validation
targets only, unless --blocks says otherwise). --include-test lifts both restrictions and
is reserved for the single pre-specified test-block evaluation.

Predictors are given by name (see `llm_kt.transfer.predictor_from_name`) or by arm: an arm
in --predictors expands to its whole grid from --alpha, --rho, --q-theta and
--forecast-var-scale (T0, T3 and T5 have no grid). With --from-tuning TAG the predictors are
the per-arm winners of transfer_tuning_s0_b<budget>_h<h>_<TAG>.parquet on validation
log-loss, plus the matched rows at T4's setting (`evaluation_names`); --predictors then
restricts the roles that are run.

Writes data/processed/transfer/transfer_<targetset>_s<seed>_b<budget>_h<h>_<tag>.parquet and
a .json sidecar with the observed and target items and, for selected runs, the role ->
predictor mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from llm_kt.skill_remap import items_by_subject
from llm_kt.static_irt import load_item_params
from llm_kt.transfer import (
    ARMS,
    SHUFFLED_ARMS,
    evaluate_transfer,
    evaluation_names,
    flatten,
    grid_names,
    observed_budget,
    parse_name,
    predictor_from_name,
    select_settings,
    shuffle_mappings,
    shuffle_seed,
    shuffled_groups,
    split_items,
    transfer_blocks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = REPO_ROOT / "data" / "processed" / "fluid_responses.parquet"
OUT_DIR = REPO_ROOT / "data" / "processed" / "transfer"
MODEL, BENCHMARK, N_CHECKPOINTS = "olmo2-7b", "mmlu", 94
BUDGETS = {"5": 5, "10": 10, "25": 25, "half": None}
TUNING_SEED = 0  # the split seed whose observed set is used for selection (spec section 5)


def out_path(target_set: str, seed: int, budget: str, horizon: int, tag: str) -> Path:
    return OUT_DIR / f"transfer_{target_set}_s{seed}_b{budget}_h{horizon}_{tag}.parquet"


def load_responses(path: Path, include_test: bool) -> pd.DataFrame:
    filters = [("model", "=", MODEL), ("benchmark", "=", BENCHMARK)]
    if not include_test:
        filters.append(("checkpoint_idx", "<=", transfer_blocks(N_CHECKPOINTS)["val"][1]))
    cols = ["model", "checkpoint_idx", "step", "tokens_seen_b", "benchmark", "skill", "item_id", "correct"]
    df = pd.read_parquet(path, columns=cols, filters=filters)
    if not include_test and df["checkpoint_idx"].max() > transfer_blocks(N_CHECKPOINTS)["val"][1]:
        raise SystemExit("test-block rows were loaded without --include-test")
    return df


def load_items(path: Path) -> dict[str, list[str]]:
    """{subject: item ids} from one checkpoint's rows (ids and labels only, no outcomes used)."""
    df = pd.read_parquet(path, columns=["item_id", "skill"],
                         filters=[("model", "=", MODEL), ("benchmark", "=", BENCHMARK), ("checkpoint_idx", "=", 0)])
    return items_by_subject(df)


MANIFEST_NOTE = """Held-out transfer split manifests (docs/superpowers/specs/2026-11-09-heldout-transfer.md)

Files: split_seed<S>.json for split seeds 0-4, {{subject: {{"tuning", "reservoir", "evaluation"}}}}
with item ids only (no outcomes); tuning_seed<T>.json, the tuning set alone. Produced by
llm_kt.transfer.split_items(items_by_subject, seed, tuning_seed={tuning_seed},
tuning_frac=0.25, reservoir_frac=0.50).

Ordering rules. Subjects are processed in sorted order and each subject's item ids are sorted
(Python string order) before drawing. Tuning: one numpy default_rng({tuning_seed}) shared across
subjects in that order; per subject the first floor(0.25 n) positions of rng.permutation(n),
listed in sorted order. Reservoir and evaluation: one default_rng(S) per split seed, shared
across subjects; per subject rng.permutation over the sorted non-tuning items; the first
floor(0.50 n) form the reservoir, listed in drawn order (the budget order: budget k observes the
first k, or all when the subject has fewer; "half" is the whole reservoir); the rest is the
evaluation pool, sorted.

Rounding. floor for the tuning and reservoir sizes; evaluation gets the remainder
(n = 100: 25 / 50 / 25; n = 173: 43 / 86 / 44).

Shuffled-label arms (T1s, T4s). Three count-preserving relabellings per split seed S, budget and
shuffle index k: observed, tuning and evaluation questions, each permuted within its own set
(llm_kt.transfer.shuffle_mappings). Exact derivation, for set j = 0, 1, 2 (observed, tuning,
evaluation): base = 1000 (k + 1) + S; s_j = int(numpy.random.SeedSequence([base, j])
.generate_state(1)[0]) (one uint32); the set's items are sorted, their true subject labels taken
in that order, and the labels permuted with numpy.random.default_rng(s_j).permutation(n). Item i
of the sorted list receives label labels[perm[i]]. The observed mapping depends only on the
observed set, S and k, so it is the same in a selection run and in an evaluation run.
The mappings actually used are archived under shuffles/ (see below).

Selection. Per arm, budget and horizon: lowest validation log-loss (targets 56-74, tuning
questions, split seed 0's observed set), log-loss pooled over all (origin, target, subject)
slices weighted by question count; ties broken by grid order (the order in which the run lists
the predictors: alpha, then rho, then q_theta, then forecast_var_scale, each ascending as
given in the spec).

Shuffle archive. shuffles/seed<S>_k<k>_tuning.json and shuffles/seed<S>_k<k>_evaluation.json
({{item id: fake label}}; independent of the budget), and
shuffles/seed<S>_k<k>_b<budget>_observed.json, for S = 0-4, k = 0-3, budget in 5, 10, 25, half.
SHA256SUMS lists the SHA-256 of every file in this directory and in shuffles/ (except itself).

Bootstrap. contrast_bootstrap, cluster = subject, 10,000 replicates, generator seed 0; per-subject
loss sums and counts averaged over the five split seeds before resampling.
"""


def write_manifests(subjects: dict[str, list[str]], out: Path | None = None) -> None:
    """Split manifests, the archived shuffle mappings and SHA256SUMS (item ids and labels only)."""
    out = out or OUT_DIR / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    tuning_seed = 12345
    for seed in range(5):
        sp = split_items(subjects, seed, tuning_seed=tuning_seed)
        man = {s: {k: sp[k][s] for k in ("tuning", "reservoir", "evaluation")} for s in sorted(subjects)}
        (out / f"split_seed{seed}.json").write_text(json.dumps(man, indent=1))
    sp = split_items(subjects, 0, tuning_seed=tuning_seed)
    (out / f"tuning_seed{tuning_seed}.json").write_text(json.dumps(sp["tuning"], indent=1))
    (out / "README.txt").write_text(MANIFEST_NOTE.format(tuning_seed=tuning_seed))
    write_shuffle_archive(subjects, out / "shuffles")
    write_checksums(out)
    print(f"wrote manifests for seeds 0-4 and tuning seed {tuning_seed}, shuffles and SHA256SUMS to {out}")


def shuffle_archive(subjects: dict[str, list[str]], seed: int, k: int) -> dict[str, dict[str, dict[str, str]]]:
    """{"tuning": map, "evaluation": map, "observed": {budget: map}} for split seed `seed`, shuffle k."""
    skill_of = {i: s for s, items in subjects.items() for i in items}
    sp = split_items(subjects, seed)
    tune, ev = flatten(sp["tuning"]), flatten(sp["evaluation"])
    out: dict = {"observed": {}}
    for budget, n in BUDGETS.items():
        obs = flatten(observed_budget(sp["reservoir"], n))
        maps = shuffle_mappings(obs, tune, ev, skill_of, shuffle_seed(seed, k))
        out["observed"][budget] = maps["observed"]
        out["tuning"], out["evaluation"] = maps["tuning"], maps["evaluation"]
    return out


def write_shuffle_archive(subjects: dict[str, list[str]], out: Path, seeds=range(5), ks=range(4)) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for k in ks:
            a = shuffle_archive(subjects, seed, k)
            for name in ("tuning", "evaluation"):
                (out / f"seed{seed}_k{k}_{name}.json").write_text(json.dumps(a[name], sort_keys=True))
            for budget, m in a["observed"].items():
                (out / f"seed{seed}_k{k}_b{budget}_observed.json").write_text(json.dumps(m, sort_keys=True))


def write_checksums(out: Path) -> Path:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256(p)}  {p.relative_to(out).as_posix()}" for p in files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return out / "SHA256SUMS"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def progress_line(name: str, res: pd.DataFrame, names: list[str], secs: float, target_set: str) -> str:
    """One line per written run: the blocks and target range actually scored.

    A "best" setting is named only for a tuning-set run without test-block rows; evaluation
    and test-block output get row counts only, so nothing about them is ranked or printed.
    """
    head = f"{name}: {len(names)} predictors, {len(res):,} rows, {secs:.0f}s"
    if res.empty:
        return head + "; no targets scored"
    parts = []
    for block, g in res.groupby("block", sort=False):
        parts.append(f"{block} targets {int(g['target_idx'].min())}-{int(g['target_idx'].max())} "
                     f"({len(g):,} rows)")
    head += "; scored " + ", ".join(parts)
    if target_set != "tuning" or "test" in set(res["block"]):
        return head
    s = (res.assign(s=res["log_loss"] * res["n"]).groupby(["block", "predictor"])[["s", "n"]].sum()
         .eval("s / n"))
    blk = "val" if "val" in set(res["block"]) else str(res["block"].iloc[0])
    best = s.loc[blk].sort_values()
    return head + f"; best {blk} log-loss {best.index[0]} {best.iloc[0]:.4f}"


def expand(tokens: list[str], args) -> list[str]:
    names = []
    for tok in tokens:
        if tok in ARMS:
            names += grid_names(args.alpha, args.rho, args.q_theta, args.forecast_var_scale, arms=[tok])
        else:
            parse_name(tok)  # fail fast on a typo
            names.append(tok)
    return list(dict.fromkeys(names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="inp", type=Path, default=DEFAULT_IN)
    parser.add_argument("--seed", nargs="+", type=int, default=[0])
    parser.add_argument("--budget", nargs="+", default=list(BUDGETS), choices=list(BUDGETS))
    parser.add_argument("--horizon", nargs="+", type=int, default=[0], choices=[0, 1, 5])
    parser.add_argument("--target-set", default="tuning", choices=["tuning", "evaluation"])
    parser.add_argument("--unlock-evaluation", action="store_true",
                        help="allow scoring evaluation-pool questions (only for the frozen, pre-specified run)")
    parser.add_argument("--write-manifests", action="store_true",
                        help="write split manifests (item ids only) for seeds 0-4 and the tuning seed, then exit")
    parser.add_argument("--predictors", nargs="+", default=None,
                        help="arms (expanded over the grids) or exact names; with --from-tuning, roles to keep")
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.5, 1, 2, 5, 10, 20, 50])
    parser.add_argument("--rho", nargs="+", type=float, default=[0.5, 0.7, 0.8, 0.9, 0.95, 1])
    parser.add_argument("--q-theta", nargs="+", type=float, default=[0.003, 0.01, 0.03, 0.1])
    parser.add_argument("--forecast-var-scale", nargs="+", type=float, default=[0, 1])
    parser.add_argument("--from-tuning", default=None, metavar="TAG",
                        help="use the per-arm winners of the tuning run with this tag (seed 0, same budget and h)")
    parser.add_argument("--shuffle-ks", nargs="+", type=int, default=[0, 1, 2, 3],
                        help="with --from-tuning: shuffle seeds for T4s at T4's setting (0 is the main one)")
    parser.add_argument("--no-bkt", action="store_true", help="with --from-tuning: leave out T5")
    parser.add_argument("--blocks", nargs="+", default=None, choices=["train", "val", "test"],
                        help="target blocks to score (default: val for tuning, train and val for evaluation)")
    parser.add_argument("--min-history", type=int, default=2)
    parser.add_argument("--include-test", action="store_true",
                        help="load and score test-block checkpoints (only for the frozen, pre-specified run)")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    if args.target_set == "evaluation" and not args.unlock_evaluation:
        raise SystemExit("--target-set evaluation needs --unlock-evaluation")
    if args.write_manifests:
        write_manifests(load_items(args.inp))
        return
    if args.tag is None:
        raise SystemExit("--tag is required")

    blocks = args.blocks or (["val"] if args.target_set == "tuning" else ["train", "val"])
    if args.include_test and args.blocks is None:
        blocks = blocks + ["test"]
    if "test" in blocks and not args.include_test:
        raise SystemExit("--blocks test needs --include-test")
    if args.from_tuning is None and not args.predictors:
        raise SystemExit("give --predictors or --from-tuning")

    responses = load_responses(args.inp, args.include_test)
    params = load_item_params()
    subjects = items_by_subject(responses)
    skill_of = {i: s for s, items in subjects.items() for i in items}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for seed in args.seed:
        split = split_items(subjects, seed)
        tuning = set(flatten(split["tuning"]))
        targets = flatten(split["tuning"] if args.target_set == "tuning" else split["evaluation"])
        if args.target_set == "evaluation" and tuning & set(targets):
            raise SystemExit("a tuning question is in the evaluation targets")
        for budget in args.budget:
            observed = flatten(observed_budget(split["reservoir"], BUDGETS[budget]))
            if tuning & set(observed) or set(observed) & set(targets):
                raise SystemExit("observed set overlaps the tuning or target set")
            for h in args.horizon:
                roles = None
                selection_meta = None
                if args.from_tuning:
                    tpath = out_path("tuning", TUNING_SEED, budget, h, args.from_tuning)
                    if not tpath.exists():
                        raise SystemExit(f"missing tuning results {tpath}")
                    order = json.loads(tpath.with_suffix(".json").read_text())["predictors"]
                    sel = select_settings(pd.read_parquet(tpath), order=order)
                    chosen = dict(zip(sel.loc[sel["chosen"], "arm"], sel.loc[sel["chosen"], "predictor"]))
                    roles = evaluation_names(chosen, tuple(args.shuffle_ks), with_bkt=not args.no_bkt)
                    if args.predictors:
                        roles = {r: n for r, n in roles.items() if r in args.predictors}
                    names = list(dict.fromkeys(roles.values()))
                    selection_meta = {"tuning_file": tpath.name, "tuning_sha256": sha256(tpath), "chosen": chosen}
                else:
                    names = expand(args.predictors, args)
                ks = sorted({parse_name(n).get("k", 0) for n in names if parse_name(n)["arm"] in SHUFFLED_ARMS})
                shuffles = {k: shuffled_groups(observed, targets, skill_of, shuffle_seed(seed, k), args.target_set)
                            for k in ks}
                preds = [predictor_from_name(n, params, shuffles, observed + targets) for n in names]
                t0 = time.time()
                res = evaluate_transfer(
                    responses, preds, observed, targets, h, blocks, min_history=args.min_history,
                    n_checkpoints=N_CHECKPOINTS, include_test=args.include_test, seed=seed,
                    budget=budget, target_set=args.target_set, unlock_evaluation=args.unlock_evaluation,
                )
                secs = time.time() - t0
                out = out_path(args.target_set, seed, budget, h, args.tag)
                res.to_parquet(out, index=False)
                side = {"seed": seed, "budget": budget, "horizon": h, "target_set": args.target_set,
                        "blocks": blocks, "selection": selection_meta, "include_test": args.include_test, "seconds": round(secs, 1),
                        "predictors": names, "roles": roles, "from_tuning": args.from_tuning,
                        "observed": observed, "targets": targets}
                out.with_suffix(".json").write_text(json.dumps(side))
                print(progress_line(out.name, res, names, secs, args.target_set), flush=True)

if __name__ == "__main__":
    main()
