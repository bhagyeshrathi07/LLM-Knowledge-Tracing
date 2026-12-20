# Knowledge Tracing for Large Language Models

CMPE 295A/B master's project, SJSU. Bhagyesh Rathi, Ronak Patel, Aniket Sarrin. Advisor: Dr. Mahima Suresh Agumbe.

We apply knowledge tracing, the learner model used inside intelligent tutoring systems, to LLMs across their training checkpoints. Each checkpoint is a moment in the learner's history; the model's answers to skill-tagged benchmark items at that checkpoint are evidence of what it knows. The output is a per-skill mastery estimate over training, validated by predicting held-out checkpoints.

Start with `docs/team-briefing.md` (what we found, in plain language, with the status of every action item), then `docs/project-notes.md` (background, literature review, design decisions, the BKT write-up in §9, roadmap). `docs/abstract-v2.md` is the current abstract.

## Layout

```
src/llm_kt/       package code: ingest, curves, metrics, evaluation harness, baselines,
                  static_irt, tskirt, recalibrate, calibrate, drift_irt, bkt, forgetting, ladder
scripts/          command-line entry points (one docstring each with its own usage)
tests/            pytest suite
data/raw/         downloaded source data (gitignored)
data/processed/   canonical Parquet tables and per-run result tables (gitignored, rebuilt by the scripts)
docs/             notes, briefing, abstract, lit review, workbook
docs/figures/     committed figures (skill curves, ladder, BKT)
docs/results/     committed result tables per experiment (currently docs/results/bkt/)
docs/superpowers/ design specs and implementation plans (BKT: specs/2026-10-27-bkt-design.md)
meetings/         one note per advisor or team meeting
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Every command below assumes the virtualenv is active and is run from the repository root.

## Phase 1 data

Source: AI2 Fluid Benchmarking release, `allenai/fluid-benchmarking` on HuggingFace. Per-item, per-checkpoint correctness for six models (Amber-7B, K2-65B, OLMo1-7B, OLMo2-7B, Pythia-2.8B, Pythia-6.9B) on six benchmarks.

Build the canonical table:

```bash
python scripts/ingest_fluid.py
```

Writes `data/processed/fluid_responses.parquet`, long format, one row per (model, checkpoint, item): 452 checkpoints, 27,842 items, 12.6 million rows. TruthfulQA is dropped because its scores are continuous rather than 0/1. MMLU skills are the bare subject names (`anatomy`, `high_school_biology`, ...).

## Baselines and evaluation

Per-skill accuracy curves (raw accuracy with a Wilson interval, no learner model):

```bash
python scripts/plot_skill_curves.py --model olmo2-7b --skill high_school_biology
```

Writes `data/processed/skill_curves.parquet` and two figures under `docs/figures/`.

Next-checkpoint prediction harness (`src/llm_kt/evaluate.py`). Walks forward through each model's checkpoints; at each origin the predictor sees all responses up to that checkpoint and predicts P(correct) for every item `--horizon` checkpoints ahead. Scored with log-loss, Brier, accuracy and AUC per (model, target checkpoint, skill); each model's checkpoints are split into chronological train / validation / test blocks (OLMo-2: 0–55 / 56–74 / 75–93), and settings are always chosen on validation and reported on test. `summarize` gives subject-clustered bootstrap standard errors; `paired_difference` gives a difference with a 95% interval between any two predictors.

```bash
python scripts/run_baselines.py --horizon 1
```

No-learning predictors in `src/llm_kt/baselines.py`: `global_mean`, `skill_mean`, `item_mean`, `item_mean_ewma` (recency-weighted item mean, `rho` per checkpoint of age), `copy_last`, `copy_last_calibrated`. The bar every learner model has to clear is `item_mean`: pooled over all six models and benchmarks, h = 1 log-loss 0.360; OLMo-2 on MMLU, 0.457 log-loss / 0.862 AUC. AUC is computed within (model, checkpoint, skill) slices, so any predictor that is constant within a skill scores 0.50 by construction. To add a model, implement the `Predictor` protocol in `src/llm_kt/evaluate.py` (it receives the forecast `horizon`) and pass it to `evaluate()`. Results go to `data/processed/baseline_results_h{horizon}.parquet`.

Baseline-ladder tables and figures (how much knowing the subject vs. the question is worth): `python scripts/analyze_ladder.py`. Forgetting test with the chance-adjusted check: `python scripts/run_forgetting.py --chance-check`.

Same-checkpoint held-out-item diagnosis and cross-benchmark transfer (one OLMo-2 MMLU run):

```bash
python scripts/run_heldout.py
```

The script splits MMLU items within each subject, fits T-SKIRT on one split, selects its drift
setting on the validation checkpoints, and scores the held-out items at those same checkpoints.
It then calibrates the mean MMLU trajectory to ARC-Challenge, HellaSwag and WinoGrande scores on
the train checkpoints and reports performance on later checkpoints. These are diagnostic and
transfer tests, distinct from the next-checkpoint forecast. Results are saved under
`docs/results/heldout/`.

## Learner models

`scripts/run_models.py` scores the learner models with the same harness: static IRT persistence (`static_irt`), T-SKIRT (`tskirt`, with `--recalibrate` for per-model item parameters), DriftIRT (`drift_irt`) and BKT (`bkt`). Learner models run on MMLU only (Decision 6); the other benchmarks stay for the ladder, transfer tests and controls. Output: `data/processed/models_<tag>_h<horizon>.parquet`. Companion analysis scripts: `analyze_sweep.py` and `analyze_horizons.py` (T-SKIRT), `run_calibrated.py` (calibration layer), `analyze_drift_irt.py`, `analyze_bkt.py`. Each script's docstring has its full usage.

### BKT (`src/llm_kt/bkt.py`)

A per-skill two-state hidden Markov model: one learn / forget transition per checkpoint, all items at a checkpoint read as one batch in log space (so 1,500 items do not underflow), and per-item guess and slip pulled toward an anchor by a pseudo-count `kappa` with recency weights `rho^age`. Anchors: `skill` (the subject's shared pair, learned by EM) or `fluid` (Fluid's published 2PL parameters at `--theta-lo` / `--theta-hi`). `kappa` at or above 1e5 pins every item to the anchor, which is classic per-skill BKT.

```bash
# the h = 1 grid as run on 2026-10-27 (about 10 min per setting; split --kappa / --anchor over
# several processes with different --tag values and concatenate into models_bkt_grid_h1.parquet)
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu \
    --predictors bkt item_mean skill_mean --kappa 0.03 0.1 0.3 1 5 20 100 1e6 --rho 1.0 0.9 0.7 \
    --anchor skill fluid --theta-lo -1 -2 --theta-hi 1 2 --horizon 1 --tag bkt_grid
# the selected settings further ahead (models_bkt_best_h{5,20}.parquet; about 70 min per setting at h = 20)
for h in 5 20; do
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors bkt item_mean skill_mean \
      --anchor skill --kappa 0.1 1 1e6 --rho 0.9 --horizon $h --tag bkt_bestS
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors bkt \
      --anchor fluid --theta-lo -2 --theta-hi 1 --kappa 1 --rho 0.9 --horizon $h --tag bkt_bestF
done   # then concatenate bkt_bestS and bkt_bestF into models_bkt_best_h{5,20}.parquet
# the control: recency-weighted item mean with the same rho, at h = 1, 5 and 20
for h in 1 5 20; do
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu \
      --predictors item_mean_ewma --rho 0.9 --horizon $h --tag bkt_ewma
done
# selection on validation, comparisons with item mean and the control, all tables and figures
python scripts/analyze_bkt.py --mastery          # ~10 min: also fits the two mastery settings on the full history
python scripts/analyze_bkt.py --replot-mastery   # seconds: redraw the mastery figures from the stored CSVs
```

`analyze_bkt.py` writes everything to `docs/results/bkt/` (validation table, scores and paired differences at h = 1, 5, 20, mastery curves and skill parameters, the per-slice result parquets, and `analysis.txt`, the console report) and four figures to `docs/figures/`: `bkt_validation_grid.png`, `bkt_horizons.png`, `bkt_mastery_olmo2-7b.png`, `bkt_mastery_olmo2-7b_k1e+06_r1.png`.

Rescoring against the recency-weighted bar (from Sprint 5 the bar is `item_mean_ewma` with `rho` chosen on validation) and the tokens-seen clock:

```bash
# the bar: rho grid at h = 1 (about 1.5 min), then the chosen rho (0.9) further ahead
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors item_mean item_mean_ewma \
    --rho 0.5 0.7 0.8 0.9 0.95 0.99 --horizon 1 --tag ewma_grid
for h in 5 20; do
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors item_mean item_mean_ewma \
      --rho 0.9 --horizon $h --tag ewma_best
done
# sensitivity control, half-life 8 checkpoints (rho = 0.5 ** (1/8)); not the bar, which is the best of the grid above
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors item_mean_ewma \
    --rho 0.917004 --horizon 1 --tag ewma_hl8
# tokens-seen clock, h = 1 grids. T-SKIRT's nu is a standard deviation per sqrt(time), so a 42x longer
# clock rescales it by 1/sqrt(42); DriftIRT's q values are variances per unit time, rescaled by 1/42.
# analyze_bar.py reads exactly models_clock_tskirt_grid_h1, models_clock_drift_grid_h1 and
# models_clock_best_h{5,20}.parquet; the concatenation steps below produce the last three.
# T-SKIRT: about 4.5 min per nu, all seven in one process (about 30 min)
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors tskirt --recalibrate \
    --tau 2 --tau-a 0.5 --time-col tokens_seen_b --nu 0.0119048 0.0238095 0.047619 0.0952381 0.0771517 0.154303 0.308607 \
    --horizon 1 --tag clock_tskirt_grid
# DriftIRT: the 3 x 3 grid, then the extra point added when the optimum sat at the lower q_theta edge
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors drift_irt --time-col tokens_seen_b \
    --q-theta 0.0000714286 0.000238095 0.000714286 --q-delta 0.0000714286 0.000238095 0.000714286 \
    --delta-prior-var 1 --forecast-var-scale 0 --residual-scale probit --horizon 1 --tag clock_drift_grid9
python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors drift_irt --time-col tokens_seen_b \
    --q-theta 0.0000238095 --q-delta 0.000238095 \
    --delta-prior-var 1 --forecast-var-scale 0 --residual-scale probit --horizon 1 --tag clock_drift_extra
python -c "import pandas as pd; d = 'data/processed/'; pd.concat([pd.read_parquet(d + f'models_{t}_h1.parquet') \
    for t in ('clock_drift_grid9', 'clock_drift_extra')]).to_parquet(d + 'models_clock_drift_grid_h1.parquet', index=False)"
# the settings chosen on validation, at h = 5 and 20, one file per horizon
for h in 5 20; do
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors tskirt --recalibrate \
      --tau 2 --tau-a 0.5 --nu 0.154303 --time-col tokens_seen_b --horizon $h --tag clock_best_tskirt
  python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors drift_irt --time-col tokens_seen_b \
      --q-theta 0.0000238095 --q-delta 0.000238095 --delta-prior-var 1 --forecast-var-scale 0 \
      --residual-scale probit --horizon $h --tag clock_best_drift
  python -c "import pandas as pd; d = 'data/processed/'; pd.concat([pd.read_parquet(d + f'models_{t}_h$h.parquet') \
      for t in ('clock_best_tskirt', 'clock_best_drift')]).to_parquet(d + 'models_clock_best_h$h.parquet', index=False)"
done
python scripts/analyze_bar.py   # chooses rho and the clock settings on validation, rescores every learner model
                                # against the bar, adds the half-life-8 sensitivity and the matched-parameter
                                # clock rows; writes docs/results/bar/ and docs/figures/bar_rescoring.png
```

DriftIRT ablation (`docs/superpowers/specs/2026-11-03-driftirt-ablation.md`): which ingredient carries DriftIRT's lead over the bar. OLMo-2 MMLU, h = 1; each arm is one `run_models.py` call with a DriftIRT ablation switch, writing `models_abl_<arm>_h1.parquet` (logs in `data/processed/logs/abl_<arm>_h1.log`). Each grid covers both analyses: the matched setting (`q_delta` 0.01, `q_theta` 0.01 or 0) is in every grid. Run as five parallel processes, about 1.5 min per arm without a state and 5 to 6 min for the nine-setting grids; one process needs about 1.6 GB.

```bash
D="python scripts/run_models.py --models olmo2-7b --benchmarks mmlu --predictors drift_irt \
   --delta-prior-var 1 --forecast-var-scale 0 --residual-scale probit --horizon 1"
$D --q-theta 0 --q-delta 0.003 0.01 0.03 --no-skill-state --flat-items --tag abl_L1   # L1, names end _noskill_flat
$D --q-theta 0 --q-delta 0.003 0.01 0.03 --no-skill-state --tag abl_L2                # L2, _noskill
$D --q-theta 0 --q-delta 0.003 0.01 0.03 --tag abl_L3                                 # L3, static subject ability
$D --q-theta 0 --q-delta 0.003 0.01 0.03 --global-skill --tag abl_L3g                 # L3g, _gskill
$D --q-theta 0.003 0.01 0.03 --q-delta 0.003 0.01 0.03 --tag abl_L4                   # L4 re-tuning grid
$D --q-theta 0.003 0.01 0.03 --q-delta 0.003 0.01 0.03 --global-skill --tag abl_L4g   # L4g
$D --q-theta 0.003 0.01 0.03 --q-delta 0.003 0.01 0.03 --shuffle-skills 0 --tag abl_L4s   # L4s, _shuf0
$D --q-theta 0.01 --q-delta 0.01 --shuffle-skills 1 2 3 --tag abl_L4s123              # shuffle seeds 1-3, matched
$D --q-theta 0.003 --q-delta 0.01 --shuffle-skills 1 2 3 --tag abl_L4s123_retuned     # seeds 1-3 at seed 0's
                                                                                       # validation winner
python scripts/analyze_ablation.py   # matched (primary) and re-tuned analyses, writes docs/results/ablation/
                                     # and docs/figures/driftirt_ablation.png
```

The archived L4 (`drift_irt_qt0.01_qd0.01_pv1_fv0_zres` in `models_drift_grid_h1.parquet`) and the bar (`item_mean_ewma_r0.9` in `models_ewma_grid_h1.parquet`) are read from the earlier runs. Seed 0's validation winner for L4s was `q_theta` 0.003, `q_delta` 0.01, so seeds 1 to 3 needed the second shuffle run above (45 configurations in all, 1.5 min for that run). Logs: `data/processed/logs/abl_*_h1.log`.

## Results so far (OLMo-2 on MMLU, one checkpoint ahead)

| Predictor                                     | Test log-loss | Test AUC |
| --------------------------------------------- | ------------- | -------- |
| Item mean (the bar)                           | 0.375         | 0.916    |
| T-SKIRT, recalibrated                         | 0.375         | 0.912    |
| Recency-weighted item mean (control)          | 0.317         | 0.933    |
| BKT, per-item emissions, chosen on validation | 0.310         | 0.933    |
| BKT, classic per-skill                        | 0.623         | 0.500    |

BKT beats the bar at every horizon, but a recency-weighted item mean ties it on the test block, so most of the gain is recency rather than the per-skill state. The full reading, with intervals, is in `docs/team-briefing.md` §5 and `docs/project-notes.md` §9.

## Tests and lint

```bash
pytest
ruff check .
```
