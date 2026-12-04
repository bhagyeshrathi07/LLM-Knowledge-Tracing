# Six-model comparison at horizon 1

Date: 2026-11-20, revised 2026-12-02 and 2026-12-03 after review.

Status:
- **Frozen 2026-12-02, before any six-model DriftIRT run:** §2 (data and evaluation),
  §3.1 (baselines), the DriftIRT grid in §3.2, §3.3 (selection), §4 (reporting).
- **Changed 2026-12-03, after the first DriftIRT run and before a second:** DriftIRT's
  update is solved to convergence; the six-model DriftIRT rows are recomputed (§11).
- **Frozen 2026-12-03, before any six-model T-SKIRT run:** the T-SKIRT procedure and grid
  (§3.2, §7). The review of §7 closed on 2026-12-03 with the procedure accepted, and
  Ronak confirmed the same day that the fixed-discrimination row is primary and the
  learned-discrimination row supplementary. No six-model T-SKIRT run has been made; the
  commands are in §8.
- **Open:** the BKT grid (Bhagyesh), DAS3H (Aniket). No six-model run of these may start
  until its part is written here.

Owners: Ronak (T-SKIRT, DriftIRT, baseline definitions, final table), Bhagyesh (BKT),
Aniket (baseline runs, DAS3H).

## 1. Purpose

Advisor decision of 2026-11-16 (`meetings/2026-11-16-advisor.md`): run the three learner
models and the baselines on all six models in the data at horizon 1, compare them, and
look for a pattern across model size and family before proposing a hypothesis.

## 2. Data and evaluation

- Fluid release, MMLU only (Decision 6): 57 subjects, 14,042 questions, the same for
  every model.
- Walk-forward, horizon 1, minimum history 2, clock = checkpoint index for every model.
  The first scored target is checkpoint 2; targets 0 and 1 belong to the train block but
  are never scored.
- Blocks by target checkpoint, the existing rule in `evaluate.assign_blocks` (last 20% of
  checkpoints test, the 20% before it validation, sizes rounded up), applied to each
  model separately:

| Model       | Checkpoints | Train targets | Validation targets | Test targets |
| ----------- | ----------- | ------------- | ------------------ | ------------ |
| olmo2-7b    | 94          | 0 to 55       | 56 to 74           | 75 to 93     |
| olmo1-7b    | 83          | 0 to 48       | 49 to 65           | 66 to 82     |
| pythia-7b   | 78          | 0 to 45       | 46 to 61           | 62 to 77     |
| pythia-3b   | 78          | 0 to 45       | 46 to 61           | 62 to 77     |
| amber-7b    | 73          | 0 to 42       | 43 to 57           | 58 to 72     |
| k2-65b      | 46          | 0 to 25       | 26 to 35           | 36 to 45     |

- Metrics, as in `evaluate.summarize`: log-loss is the item-count-weighted mean over
  (target, subject) slices, with probabilities clipped to [1e-6, 1 − 1e-6] for log-loss
  only. AUC is the unweighted mean of the per-slice AUCs that are defined; it is not a
  pooled AUC.
- Bootstrap: clusters are the 57 subjects, resampled with replacement, 2,000 replicates,
  seed 0; intervals are 95% percentile intervals. Paired differences resample paired
  slice differences.

## 3. Predictors

### 3.1 Baselines (no selection)

Both baselines are smoothed item averages with a fixed `alpha`. They are not the literal
average described in the meeting: each adds `alpha` = 1 pseudo-observation at the
history-wide accuracy.

| Label     | Predictor name               | Definition |
| --------- | ---------------------------- | ---------- |
| Baseline  | `item_mean`                  | Each question's past answers with equal weights, plus one pseudo-observation at the history-wide accuracy (`alpha` = 1). |
| Baseline* | `item_mean_ewma_r0.917004`   | The same with weight `rho`^age, `rho` = 2^(-1/8) (half-life 8 checkpoints), `alpha` = 1. |

Sensitivity rows: `item_mean_a0` and `item_mean_ewma_r0.917004_a0`, the literal averages
(`alpha` = 0). They are not used for primary selection or primary comparisons. Every
learner-model contrast against a baseline is repeated against the matching `alpha` = 0
row and reported as a sensitivity contrast, so a conclusion that depends on `alpha` is
visible.

`alpha` and `rho` are the same for all six models. Neither is tuned per model.

### 3.2 Learner models (one grid per family, the same for all six models)

- **DriftIRT (frozen):** `q_theta` in {0.003, 0.01, 0.03} × `q_delta` in
  {0.003, 0.01, 0.03}; residual prior variance 1, plug-in forecast
  (`forecast_var_scale` 0), probit-scale residual. 9 settings, named
  `drift_irt_qt<q_theta>_qd<q_delta>_pv1_fv0_zres`. This is the grid of the ablation's
  re-tuned analysis and is centred on the OLMo-2 setting. From 2026-12-03 each
  checkpoint's update is solved to convergence (§11); the grid and the selection rule are
  unchanged.
- **T-SKIRT (frozen 2026-12-03).** Procedure: recalibrate the item parameters on the
  history with the fit of §7 (a fit that fails its acceptance checks stops the run), then
  fit each subject's ability with the corrected ability solver. Two rows are reported:
  - **T-SKIRT (primary): discrimination fixed.** `nu` in {0.25, 0.5, 1} × `tau` in
    {4, 8, 16}; 9 settings, `tskirt_nu<nu>_checkpoint_idx_recal_tau<tau>`. The fit has a
    unique optimum. Each origin's fit starts from the previous origin's solution when
    nothing but one new checkpoint has changed (§7), otherwise from zero.
  - **T-SKIRT, learned discrimination (supplementary).** `nu` in {0.25, 0.5, 1} × `tau`
    in {2, 4} × `tau_a` = 0.5; 6 settings, `..._recal_tau<tau>_taua0.5`. Every fit starts
    from zero. Its fit is an approximate constrained stationary point reached from zero,
    not a global optimum; a different start can reach a different one (§7 gives a case).
  The primary row was designated before any six-model T-SKIRT result existed, on the
  ground that its fit is uniquely defined, and after OLMo-2 validation scores of both
  rows had been seen (the learned row was lower there, §10). Each row is selected per
  model on validation as in §3.3. The grid is centred on OLMo-2 validation results; `tau`
  16 is its upper end and was still improving slowly there, so an edge winner is expected
  and will be flagged, not chased.
- **BKT (open):** to be entered here by Bhagyesh before his runs. Proposal: `kappa` in
  {0.1, 1} × `rho` in {0.9, 1.0} × anchor in {skill, Fluid with ability range −2 to 1}.
  Two rows are reported per model: the family winner over the whole grid, and "BKT
  without recency", the lowest-validation-loss setting among those with `rho` = 1.0. The
  second row is reported whether or not it is the family winner.
- **DAS3H (open):** definition and settings to be entered here by Aniket. It is not part
  of the required roster of §4 until it is defined here.

### 3.3 Selection rule

For each model and each family separately: the setting with the lowest validation-block
log-loss, slices weighted by item count (`evaluate.summarize`). Ties go to the first
setting in name order. Selection uses validation rows only. That is a statement about what
the choice is computed from, not about what has been computed or read: a run scores every
block, and the analysis script loads whole result files. The analysis prints test scores
only for the selected settings and the baselines, and from 2026-12-03 `run_models.py`
prints train and validation summaries only. (Wording corrected 2026-12-03; it had said the
selection was written "before it reads any test row". The logs of the 2026-12-02 runs
contain summaries pooled over all blocks for every grid setting.) The grid is not
extended after results are seen; a winner on the edge of its grid is flagged.

## 4. What is reported

For each model:

- Validation and test log-loss and AUC of the two baselines, the two sensitivity rows and
  the selected setting of each family, with subject-bootstrap standard errors.
- Paired differences on the test block with 95% intervals: each selected learner model
  minus Baseline*; each minus Baseline; Baseline* minus Baseline; each sensitivity row
  minus its `alpha` = 1 counterpart; and the sensitivity contrasts of §3.1.
- The full validation grid for each family, so the choice can be checked.

Reading rule as before: an interval that includes zero is "no demonstrated difference".

What the intervals cover: variation across the 57 subjects, given the fitted procedures
and these histories. They do not include uncertainty from choosing a setting, and they do
not support claims about model families as populations.

Number of comparisons: the reported learner rows are DriftIRT, T-SKIRT (primary), T-SKIRT
with learned discrimination (supplementary), BKT and BKT without recency: five rows. That
is 60 learner-minus-baseline contrasts (5 × 2 × 6), 78 contrasts per metric including
the six baseline-against-baseline and twelve sensitivity-row contrasts, plus 60
sensitivity contrasts against the `alpha` = 0 rows, before DAS3H. Intervals are
unadjusted. (An earlier version counted three learner rows: 36, 54 and 36.)

Across models: one table and one figure placing the per-model differences side by side.
No trend test. Six models from four families with different checkpoint spacing do not
support one, and eight checkpoints cover different amounts of training in different
models. Any pattern is described as exploratory.

Completeness gate, per model, checked before anything is printed for that model: every
predictor of the expected roster is present; each has exactly one row for every
(target, subject) pair with target from 2 to the last checkpoint and all 57 subjects;
item counts agree across predictors slice by slice. Any missing predictor, missing slice,
duplicate or count mismatch stops the analysis. `evaluate.align_slices` alone does not do
this (it intersects whatever is supplied).

## 5. Labels and disclosures

- Every result is exploratory with unadjusted intervals (§4 gives the counts).
- The OLMo-2 test block has been examined many times and the grids are centred on
  settings chosen on OLMo-2. For the other five models, the test blocks were examined for
  the baseline ladder (`baseline_results_h1.parquet`: `item_mean`, `copy_last`,
  `skill_mean`, `global_mean`) and not for any learner model.
- Half-life 8 was fixed on 2026-11-16, after the OLMo-2 test block had been examined.
- `alpha` = 1 was retained by Ronak on 2026-11-20, after both versions had been scored on
  every block of OLMo-2 and K2, test blocks included. On the OLMo-2 test block the literal
  half-life-8 average is lower by 0.006 log-loss, on K2 by 0.014; on K2 validation it is
  higher by 0.007, and on the two train blocks it is higher by 0.18 to 0.19.
- On 2026-11-20, while comparing ways to stabilise the recalibration step, the T-SKIRT
  log-loss of one test-block forecast (OLMo-2, origin 90, target 91) was inspected for
  three variants at two settings. Later choices use train and validation blocks only;
  that does not undo this exposure.
- The statement above about the other five models describes the position before
  2026-12-02. On that day the test-block results of the baselines and DriftIRT were
  examined for all six models (§9). The T-SKIRT procedure, start policy and grid (§3.2,
  §7) were settled after that, using T-SKIRT scores on train and validation blocks of
  OLMo-2 only.
- The Fluid item parameters used by T-SKIRT, DriftIRT and the Fluid-anchored BKT are
  external: the Fluid authors fitted 2PL models to 102 language models from the Open LLM
  Leaderboard and excluded the six models studied here and related models (Hofmann et
  al. 2025, §4.1). They carry no information from these models' checkpoints.
- The T-SKIRT ability solver was corrected on 2026-11-17. Earlier T-SKIRT results, and
  recalibrated static-IRT results, were generated by routines with demonstrated
  convergence failures and are superseded pending recomputation (§7).

## 6. Not in this comparison

Horizons above 1, benchmarks other than MMLU, the tokens-seen clock, and the
temperature-calibration wrapper.

## 7. T-SKIRT: two numerical defects (status 2026-12-02)

**Defect 1, ability solver (corrected 2026-11-17).** `tskirt.fit_theta_probit` ran 30
undamped Fisher-scoring steps from zero with a clipped cdf and returned the last value
without a convergence check. It now solves the root of the score with a bracketed Brent
method and raises if that fails. The value it returns is the conditional optimum for the
ability given the item parameters passed in. On the OLMo-2 headline setting at forecast
origin 90, 27 of the 57 subject abilities differed between the old and the corrected
solver by more than 0.001 (largest: 2.74 against −0.32). This replaces an earlier
statement that 41 of 228 fits were off by at most 0.032.

**Defect 2, recalibration (replacement implemented 2026-12-02 and 2026-12-03, under
review; described below).** Until then `recalibrate.fit_item_offsets`
alternated three rounds of eight undamped steps on abilities, difficulty offsets and
log-discrimination offsets, with no convergence check. When predicted probabilities
saturate, an offset step can be of order `tau`² × (number of responses) × discrimination.
At OLMo-2 origin 90 the recalibrated difficulties reach 552 in absolute value at `tau` 2
and 10,132 at `tau` 8. The same function is used by recalibrated static IRT.

**Affected:** every T-SKIRT result (both defects where recalibration is on; defect 1
only without it, which includes the held-out branch) and recalibrated static-IRT results
(defect 2). **Not affected:** DriftIRT, BKT, the baselines, the DriftIRT ablation and the
held-out transfer package `transfer.py`; none of them calls either function.

**Re-run of the original 19-setting OLMo-2 grid. Label: ability solver corrected,
recalibration still defective.** Validation / test log-loss, with the old-solver values
in brackets. The lowest-validation setting is the same as before; it is provisional and
is not a result.

| Setting                    | Validation      | Test            |
| -------------------------- | --------------- | --------------- |
| nu 1, tau 2, tau_a 0.5     | 0.3788 (0.3768) | 0.3769 (0.3745) |
| nu 1, tau 2, tau_a 1       | 0.3813 (0.3787) | 0.3838 (0.3808) |
| nu 1, tau 1, tau_a 0.5     | 0.3888 (0.3888) | 0.3870 (0.3870) |
| nu 1, tau 2, tau_a 0.25    | 0.3931 (0.3905) | 0.3889 (0.3865) |
| nu 1, tau 0.5, tau_a 0.5   | 0.4061 (0.4061) | 0.4082 (0.4082) |
| nu 1, tau 4, tau_a 0.25    | 0.4561 (0.3824) | 0.4540 (0.3770) |
| nu 1, tau 4, tau_a 0.5     | 0.4603 (0.3781) | 0.4637 (0.3763) |
| nu 0.5, no recalibration   | 0.4704 (0.4704) | 0.4656 (0.4656) |
| nu 1, tau 4, tau_a 1       | 0.4717 (0.3789) | 0.4786 (0.3796) |
| nu 1, no recalibration     | 0.4783 (0.4784) | 0.4801 (0.4804) |
| nu 0.2, no recalibration   | 0.4817 (0.4817) | 0.4735 (0.4734) |
| nu 1, tau 1, no tau_a      | 0.5006 (0.4160) | 0.5552 (0.4079) |
| nu 0.05, no recalibration  | 0.5045 (0.5044) | 0.4961 (0.4960) |
| nu 2, no recalibration     | 0.5065 (0.5072) | 0.5167 (0.5185) |
| nu 5, no recalibration     | 0.5497 (0.5526) | 0.5617 (0.5699) |
| nu 0.5, tau 1, no tau_a    | 0.5609 (0.4106) | 0.6115 (0.3970) |
| nu 1, tau 8, tau_a 0.25    | 1.2186 (0.3845) | 1.2114 (0.3799) |
| nu 1, tau 8, tau_a 1       | 1.2694 (0.3807) | 1.2827 (0.3780) |
| nu 1, tau 8, tau_a 0.5     | 1.2847 (0.3815) | 1.2586 (0.3768) |

A higher loss after a correct optimisation does not put the correction in doubt; it shows
the earlier numbers depended on where an unfinished iteration happened to stop.

**Statement for the team and the advisor.** Numerical failures make our previous T-SKIRT
comparison unreliable. We are correcting and validating the implementation, then
reselecting on validation. The corrected comparative result is not yet known.

**Replacement for defect 2 (implemented 2026-12-02 and 2026-12-03; under review).**
`recalibrate.fit_item_offsets` now maximises the penalised log-likelihood over abilities,
offsets and (if learned) log-discrimination offsets jointly:

- *Method.* A damped Newton method. Each step solves the full system of second derivatives
  plus the prior precision exactly (the item blocks are eliminated, leaving one
  checkpoints × checkpoints system per subject). Levenberg-Marquardt damping is raised
  until a step increases the objective and lowered as steps succeed, so the last steps are
  plain Newton steps. With discrimination fixed the problem is strictly concave. With
  discrimination learned the Newton matrix is used where it is positive definite and the
  expected information otherwise. The objective never decreases.
- *Acceptance.* A fit is returned only if, within 500 accepted steps, two checks hold at
  the final point, each with tolerance 0.0001 in parameter units: the diagonally scaled
  stationarity residual, and the joint correction (the undamped step computed with the
  expected information). The second check is the one that sees abilities and offsets
  moving together; the first alone can pass far from the optimum. Reaching the step
  limit, or no damping producing a step that raises the objective, raises an error and
  the run stops. No unconverged value is returned.
- *Bounds.* The log-discrimination offset is restricted to ±2 as part of the model. A value
  within 1e-9 of a bound with the gradient pointing outside counts as held there; a
  gradient pointing inside always counts as a residual.
- *Starts.* Learned discrimination: zero, always, so the fit is a deterministic function
  of the history. Fixed discrimination: the previous origin's solution, used only when
  the prior, the items, their parameters and subjects are unchanged and the earlier
  responses are identical (compared by digest); otherwise zero.
- *Sharing.* The fit depends on the history and the two priors only, not on `nu`, so
  settings that differ only in `nu` reuse one fit (in-process cache keyed by a digest of
  all inputs).
- *Record.* Every run writes, next to its results, one diagnostics row per fit (start,
  accepted and rejected steps, both residuals, objective at start and end, values at a
  bound, cache hit) and a run record (arguments, library versions, thread settings, git commit, and a
  digest of every source file).
- *Tests.* The fit is tested against an objective written out independently, against BFGS
  on that objective, against a dense Newton solve, and against a conjugate-gradient solve
  of the same system; on a problem where the diagonal check passes one unit away from the
  optimum; on both bounds with both gradient directions; and on each condition that must
  prevent a warm start.

Two intermediate versions existed and no reported number comes from either: L-BFGS-B with
only the diagonal check (2026-12-02; its acceptance rule was insufficient and it needed
thousands of iterations), and undamped scoring steps with a line search (2026-12-03; it
ran out of steps on saturated questions under loose priors, which is what the damping
fixes). On every fixed-discrimination history where more than one version converged, the
objective values agree to the fourth decimal.

With discrimination learned, different algorithms from the same zero start can end at
different stationary points. Observed on OLMo-1 (history to checkpoint 23, `tau` 4,
`tau_a` 0.5): the undamped scoring iteration had reached an objective 4.8 above the point
where the damped Newton method converges. Together with the K2 case below this is why
the learned-discrimination row is described as the stationary point this algorithm
reaches from zero, and is supplementary.

## 8. Runs and files

Raw results in `data/processed/` (not tracked), tables in `docs/results/six_models/`.

Baselines and DriftIRT, one process per model (`<model>` over the six names in §2):

    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors item_mean item_mean_ewma --rho 0.9170040432046712 --item-alpha 1 0 \
        --tag six_base_<model>
    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors drift_irt --q-theta 0.003 0.01 0.03 --q-delta 0.003 0.01 0.03 \
        --delta-prior-var 1 --forecast-var-scale 0 --residual-scale probit \
        --tag six_drift_<model>

    python scripts/analyze_six_models.py

T-SKIRT (frozen 2026-12-03; not yet run). `scripts/run_six_tskirt.sh` records this file's
SHA-256, snapshots the source tree, and starts these, at most eight at a time with one
thread each:

    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors tskirt --recalibrate --nu 0.25 0.5 1 --tau 4 8 16 \
        --tag six_tskirt_fixed_<model>
    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors tskirt --recalibrate --nu 0.25 0.5 1 --tau <2 or 4> --tau-a 0.5 \
        --tag six_tskirt_learned_tau<2 or 4>_<model>

A first launch on 2026-12-03 at 15:54 was cancelled by Ronak after 13 minutes, before any
job had finished: no result file was written and no T-SKIRT score was seen. The run is
still to be made.

The two T-SKIRT entries of `FAMILIES` in `scripts/analyze_six_models.py` are switched on
(`frozen` True); run it after the jobs finish. Its gates require every result file, every
run record and one accepted recalibration fit behind every (model, setting, origin).

## 9. Run record: baselines and DriftIRT (2026-12-02)

The SHA-256 of this file as it stood when the runs started is in
`docs/results/six_models/spec_sha256_at_run.txt`; this section was appended afterwards.
Tables: `docs/results/six_models/` (`selection.csv`, `scores.csv`,
`paired_differences.csv`, `analysis.txt`). The completeness gate passed for all six
models (13 predictors each).

**Check made before the test block was read: is DriftIRT's update converged?** DriftIRT's
filter update also uses a fixed number of Newton steps (3 rounds of 5, with a step cap),
so it was compared with 20 rounds of 10 on the train and validation blocks of OLMo-2 and
K2 at three grid settings. Block log-loss changed by at most 0.00003; the largest change
in any (target, subject) slice was 0.0045 on train blocks and 0.0007 on validation
blocks. That comparison shows the result is insensitive to those two iteration budgets
on two models; it does not show that either budget has converged, and it did not cover
the other four models. It is superseded by the check against a converged reference in
§10. (An earlier version of this paragraph argued from the size of the reported effects;
that argument is withdrawn: effect size cannot certify numerical accuracy, and Amber's
effect is smaller than the figure it quoted.)

**Selection (validation block).** Every selected setting is at an end of the grid, so
"selected" means best in this grid, not best possible. The grid was not extended.

| Model     | Selected `q_theta` | Selected `q_delta` | At a grid end        |
| --------- | ------------------ | ------------------ | -------------------- |
| olmo2-7b  | 0.003              | 0.01               | `q_theta`            |
| olmo1-7b  | 0.003              | 0.03               | `q_theta`, `q_delta` |
| pythia-7b | 0.003              | 0.03               | `q_theta`, `q_delta` |
| pythia-3b | 0.003              | 0.03               | `q_theta`, `q_delta` |
| amber-7b  | 0.003              | 0.01               | `q_theta`            |
| k2-65b    | 0.03               | 0.03               | `q_theta`, `q_delta` |

**Test block log-loss.**

| Model     | Baseline | Baseline* | DriftIRT | Baseline, `alpha` 0 | Baseline*, `alpha` 0 |
| --------- | -------- | --------- | -------- | ------------------- | -------------------- |
| olmo2-7b  | 0.3747   | 0.3146    | 0.3050   | 0.3744              | 0.3089               |
| olmo1-7b  | 0.4862   | 0.3414    | 0.3184   | 0.4845              | 0.3292               |
| pythia-7b | 0.4217   | 0.3072    | 0.2843   | 0.4210              | 0.2988               |
| pythia-3b | 0.4056   | 0.2998    | 0.2832   | 0.4040              | 0.2894               |
| amber-7b  | 0.4504   | 0.3923    | 0.3928   | 0.4517              | 0.3929               |
| k2-65b    | 0.2836   | 0.2264    | 0.1931   | 0.2857              | 0.2128               |

**Paired differences on the test block (log-loss, 95% interval; exploratory, unadjusted).**
"n.d." = no demonstrated difference.

| Model     | Baseline* − Baseline       | DriftIRT − Baseline*             | Sensitivity: DriftIRT − Baseline* with `alpha` 0 |
| --------- | -------------------------- | -------------------------------- | ------------------------------------------------ |
| olmo2-7b  | −0.0601 [−0.0676, −0.0504] | −0.0097 [−0.0127, −0.0062]       | −0.0040 [−0.0056, −0.0026]                       |
| olmo1-7b  | −0.1448 [−0.1590, −0.1310] | −0.0230 [−0.0274, −0.0187]       | −0.0108 [−0.0129, −0.0088]                       |
| pythia-7b | −0.1145 [−0.1267, −0.1024] | −0.0228 [−0.0266, −0.0189]       | −0.0145 [−0.0188, −0.0100]                       |
| pythia-3b | −0.1057 [−0.1181, −0.0908] | −0.0167 [−0.0198, −0.0135]       | −0.0062 [−0.0082, −0.0040]                       |
| amber-7b  | −0.0582 [−0.0665, −0.0490] | +0.0005 [−0.0004, +0.0014], n.d. | −0.0002 [−0.0022, +0.0018], n.d.                 |
| k2-65b    | −0.0572 [−0.0649, −0.0504] | −0.0332 [−0.0347, −0.0318]       | −0.0197 [−0.0219, −0.0174]                       |

AUC, DriftIRT minus Baseline*: OLMo-2 −0.0001 [−0.0003, +0.0001] (n.d.); OLMo-1 +0.0015
[+0.0011, +0.0019]; Pythia 6.9B +0.0068 [+0.0051, +0.0086]; Pythia 2.8B +0.0017
[+0.0009, +0.0026]; Amber −0.0013 [−0.0017, −0.0008] (Baseline* better); K2 +0.0021
[+0.0017, +0.0024].

What the tables say, and no more: recency weighting lowers test log-loss against the
equal-weight baseline in all six models. On log-loss, DriftIRT is lower than Baseline* in
five models and shows no demonstrated difference on Amber; on AUC Amber's DriftIRT is
slightly below Baseline*. Against the `alpha` = 0 comparator, the DriftIRT log-loss
advantage is 37% to 64% of the original point estimate in the five models where there is
one. These are six models from four families; no ordering by size or family is claimed.

## 10. Numerical checks (2026-12-03; train and validation blocks only)

No test-block target was forecast or scored in anything in this section. Tables:
`docs/results/six_models/numerical_checks/`. Scripts: `scripts/check_driftirt.py`,
`scripts/check_recalibration.py`.

### 10.1 DriftIRT: the fixed-count update against the update solved to convergence

DriftIRT's update at each checkpoint runs 3 rounds of 5 block-wise Newton steps with a
step cap. `drift_irt.filter_update_exact` solves the same strictly concave problem with
joint Newton steps until the largest step is below 1e-8. Both were run over the train and
validation blocks for all nine grid settings of all six models.

| Quantity                                                        | Largest over six models and nine settings |
| --------------------------------------------------------------- | ------------------------------------------ |
| Change in validation log-loss                                   | 0.0000031 (Amber)                          |
| Change in any (target, subject) slice log-loss                  | 0.0046 (K2)                                |
| Change in a single forecast probability                         | 0.029 (Amber)                              |
| Share of forecasts changing by more than 0.001                  | 0.25% overall                              |
| Change in the filter state after the last validation origin     | 0.035 (ability), 0.12 (residual)           |
| Exact joint Newton step at the point where the fixed count stops | 0.064 (ability), 0.10 (residual)           |

The validation ranking of the nine settings is the same under both updates in every
model, and so is the selected setting. The smallest gap between the best and second-best
setting is 0.000015 (K2), five times the largest change in K2's validation log-loss
(0.0000028). For the selected settings, filtered through the whole history without
forecasting anything, the exact joint step where the fixed count stops is at most 0.033
(ability) and 0.095 (residual).

Reading: the fixed-count update does not reach the optimum of its update for every
question, so it must not be described as converged. The selection and the validation
scores are insensitive to this. The rows of §9 were produced by the fixed-count update.
They are recomputed with the converged update (§11).

### 10.2 Recalibration fit: tolerance, start and walk

Three histories per model (targets in the middle of the train block, at the first
validation target and at the last validation target), all six models. Compared
quantities are T-SKIRT's own forecasts for the next checkpoint (`nu` 0.5), not the fitted
probabilities of the recalibration model.

| Check                                                    | Settings                         | Largest forecast difference | Largest log-loss difference |
| -------------------------------------------------------- | -------------------------------- | --------------------------- | --------------------------- |
| Tolerance 0.0001 against 0.00001, zero start             | fixed, `tau` 4, 8, 16            | 0.0000016                   | 0.000000005                 |
| Tolerance 0.0001 against 0.00001, zero start             | learned, `tau` 2 and 4           | 0.00025 (Amber)             | 0.0000004                   |
| Previous-origin start against zero start                 | fixed, `tau` 4, 8, 16            | 0.0000016                   | 0.000000005                 |
| Validation-only run against a run over train and validation | fixed, `tau` 4 and 16, all six models | not compared         | 0.0000002 (largest slice)   |

90 tolerance comparisons, 54 start comparisons, 12 walk comparisons. Every fit met the
acceptance checks; the most steps any took was 170 of the 500 allowed (K2, history to
checkpoint 25, learned discrimination, `tau` 2; the 0.00001 reference fit, which was
allowed 20,000 steps, also took 170).

### 10.3 The proposed T-SKIRT grid on OLMo-2 (development run)

Run with the final solver on train and validation blocks. The diagnostics hold 1,095 rows:
365 optimisations (73 histories × 5 prior settings) and 730 cache hits, since the three
`nu` values share each fit. All 365 were accepted; at most 37 steps with discrimination
fixed (72 of each 73 started from the previous origin, the first from zero) and 108 with
discrimination learned (all from zero). Validation
log-loss, for reference against Baseline* 0.3312 and Baseline 0.3859 on the same block:

| `nu` | fixed, `tau` 4 | fixed, `tau` 8 | fixed, `tau` 16 | learned, `tau` 2 | learned, `tau` 4 |
| ---- | -------------- | -------------- | --------------- | ---------------- | ---------------- |
| 0.25 | 0.3755         | 0.3695         | 0.3676          | 0.3599           | 0.3600           |
| 0.5  | 0.3625         | 0.3560         | 0.3539          | 0.3496           | 0.3462           |
| 1    | 0.3654         | 0.3583         | 0.3559          | 0.3621           | 0.3549           |

The same five `nu` 0.5 values were obtained to four decimals from the two intermediate
solver versions. Offsets reach 58 in absolute value at `tau` 16 (17 at `tau` 4): with a
prior that loose, questions answered the same way at every checkpoint are pushed far out,
which is the model at that setting and not a numerical artefact.

## 11. DriftIRT recomputed with the converged update (decision recorded 2026-12-03, before the run)

**Decision.** The six-model DriftIRT rows are recomputed with each checkpoint's update
solved to convergence (`run_models.py --drift-exact`, which uses
`drift_irt.filter_update_exact`), on all blocks, and those are the reported rows. The
first run (§9), made with the fixed count of block-wise steps, is kept as superseded in
`docs/results/six_models/first_run_fixed_count_update/`.

**Why.** §10.1 shows the fixed-count update stops short of the optimum of its own update
for some questions (by up to 0.1), so that procedure is defined by an iteration count
and not by the quantity it is meant to compute. The converged update is defined by its
objective. Reviewed and agreed on 2026-12-03.

**What does not change.** The model, the nine-setting grid, the selection rule (§3.3), the
baselines, the reporting (§4).

**What this is not.** The converged update gives the exact maximiser of each checkpoint's
update. DriftIRT's filter is still an approximation: it carries a Gaussian with a diagonal
covariance from checkpoint to checkpoint and drops the covariance between an ability and
its questions' residuals. "Converged" refers to the update, not to the filtering
distribution.

**Disclosure.** This scores the test block of all six models a second time for DriftIRT,
after the first test results had been seen, because of a numerical correction and not
because of those results. The validation evidence of §10.1 (ranking unchanged, validation
log-loss changes of at most 0.000003) says nothing certain about the size of the change
on the test block: single forecasts changed by up to 0.029 there. Whatever the recomputed
rows show is reported, next to the first run.

**Record.** Each run writes its results, one update-diagnostics row per filtered
checkpoint (`..._update_diag.parquet`: the size of the exact joint Newton step at the
point returned) and a run record (`..._run.json`: arguments, procedure, library versions,
threads, and a digest of every source file taken before the run; a run whose sources
change before it ends writes nothing). A copy of the source tree as run is kept in
`data/processed/six_models_source_snapshots/`. Predictor names do not distinguish the two
updates, so the recomputed files carry the tag `six_driftx_<model>`, and the analysis
checks each file's run record and update diagnostics before using it.

    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors drift_irt --q-theta 0.003 0.01 0.03 --q-delta 0.003 0.01 0.03 \
        --delta-prior-var 1 --forecast-var-scale 0 --residual-scale probit \
        --drift-exact --tag six_driftx_<model>


**Run record (2026-12-03, appended after the run).** Source snapshot:
`data/processed/six_models_source_snapshots/2026-12-03_driftx_before_run.tar.gz` (its
SHA-256 and the commit it sits on are in
`docs/results/six_models/source_snapshot_driftx_sha256.txt`). The completeness gate and
the procedure gate passed for all six models: every run record names the exact update,
and every one of the 4,014 updates (nine settings, every filtered checkpoint of every
model) left a joint Newton step below 0.000001. Tables: `docs/results/six_models/`.

Against the first run: the same setting is selected in every model. Test log-loss of the
selected DriftIRT setting changed by at most 0.000003 (K2: 0.193147 to 0.193144). Every
DriftIRT paired difference changed by at most 0.000003 in log-loss and 0.000001 in AUC,
and none of the 48 readings changed. The tables of §9 therefore stand to the four decimals
printed there, with one exception in the last digit: the upper end of Pythia 6.9B's AUC
interval against Baseline* is +0.0087 where the first run gave +0.0086. From here on the
reported DriftIRT rows are the recomputed ones.

## 12. Run record: T-SKIRT on six models (2026-12-03)

Appended after the run; wording revised on 2026-12-04 after review (the changes are
listed at the end of this section). Everything above this heading is the file as it stood
at launch; its SHA-256 at launch is in
`docs/results/six_models/spec_sha256_at_tskirt_run.txt`. That hash differs from the one
taken at the freeze (`spec_sha256_at_tskirt_freeze.txt`). Both versions of this file are
kept, the frozen one inside `data/processed/six_models_source_snapshots/2026-12-03_1554_tskirt_before_run.tar.gz` and the
launched one inside `data/processed/six_models_source_snapshots/2026-12-03_2038_tskirt_before_run.tar.gz`. Each hashes to its
recorded value, and a diff of the two shows two changes, both in §8: the note about the
cancelled first launch, and the sentence about the two T-SKIRT entries of the analysis,
which changed from an instruction to switch them on to a statement that they are. The
grid, the start policy, the tolerance and the designation of the primary row are the same
in both.

**Run.** `scripts/run_six_tskirt.sh`, launched 2026-12-03 20:38:44, finished 22:41:25.
18 jobs (three per model), at most eight at a time, one thread each. All 18 result files,
diagnostics files and run records were written and no job reported an error. Source
snapshot: `data/processed/six_models_source_snapshots/2026-12-03_2038_tskirt_before_run.tar.gz`
(SHA-256 and commit in `docs/results/six_models/source_snapshot_tskirt_sha256.txt`); the
18 run records carry identical source digests. The run records also contain the field
`procedure.drift_irt_update` with the value "fixed count"; no DriftIRT predictor was part
of these jobs, so it describes nothing that was run. From 2026-12-04 `run_models.py`
writes that field only for jobs that include DriftIRT, and the launcher exits with an
error status if any job fails (it had discarded the status and relied on its printed
count of result files). The raw result files are not tracked in the repository; Ronak
keeps them in `data/processed/` and a second copy outside the repository.

**Gates.** The completeness gate, the DriftIRT procedure gate and the recalibration gate
passed for all six models. Behind the T-SKIRT rows there are 6,600 diagnostics rows:
2,200 fits and 4,400 cache hits, each fit being shared by the three `nu` values. Every
fit was accepted. Largest residual of either check 0.0000998 against the limit of 0.0001;
most steps in one fit 274 against the limit of 500 (Pythia 2.8B, learned discrimination,
`tau` 2, origin 40). In the learned-discrimination fits up to 668 of the 14,042
discrimination offsets sat on their bound (Pythia 2.8B, `tau` 2). With discrimination
fixed, the largest absolute difficulty offset in any fit grows roughly in proportion to
`tau`: about 15 to 19 at `tau` 4, 29 to 37 at `tau` 8 and 50 to 64 at `tau` 16 (`tau` is
the prior standard deviation of a difficulty offset). The questions responsible were not
examined and no explanation of these magnitudes is offered.

Added to the gate on 2026-12-04: every run record's arguments are compared with the
frozen ones for its tag and model (grid values, horizon, minimum history, all blocks
scored), and all files of one procedure must carry identical source digests. The files of
this run and of the DriftIRT recompute pass, and the tables the analysis writes are
byte-identical to those written on 2026-12-03.

**Selection (validation block).** Every selected setting is at the upper end of its `tau`
grid, in both rows and all six models, and `nu` is at an end of its grid in four models.
"Selected" therefore means best in this grid, not best possible. §3.2 expected an edge
winner in `tau`; the grid was not extended.

| Model     | T-SKIRT: `nu`, `tau` | Validation log-loss | Learned discrimination: `nu`, `tau` | Validation log-loss | At a grid end |
| --------- | -------------------- | ------------------- | ----------------------------------- | ------------------- | ------------- |
| olmo2-7b  | 0.5, 16              | 0.3539              | 0.5, 4                              | 0.3462              | `tau`         |
| olmo1-7b  | 0.5, 16              | 0.5035              | 0.5, 4                              | 0.4928              | `tau`         |
| pythia-7b | 0.25, 16             | 0.4572              | 0.25, 4                             | 0.4567              | `nu`, `tau`   |
| pythia-3b | 0.25, 16             | 0.4872              | 0.25, 4                             | 0.4844              | `nu`, `tau`   |
| amber-7b  | 0.25, 16             | 0.4667              | 0.25, 4                             | 0.4690              | `nu`, `tau`   |
| k2-65b    | 1, 16                | 0.3127              | 1, 4                                | 0.3054              | `nu`, `tau`   |

Validation log-loss of Baseline* for comparison: 0.3312, 0.4201, 0.3967, 0.4118, 0.4285,
0.2871 in the same order. Both T-SKIRT rows are above it in every model.

**Test block log-loss.** DriftIRT is the recomputed row of §11.

| Model     | Baseline | Baseline* | DriftIRT | T-SKIRT | T-SKIRT, learned discrimination |
| --------- | -------- | --------- | -------- | ------- | ------------------------------- |
| olmo2-7b  | 0.3747   | 0.3146    | 0.3050   | 0.3462  | 0.3385                          |
| olmo1-7b  | 0.4862   | 0.3414    | 0.3184   | 0.4393  | 0.4169                          |
| pythia-7b | 0.4217   | 0.3072    | 0.2843   | 0.4289  | 0.4175                          |
| pythia-3b | 0.4056   | 0.2998    | 0.2832   | 0.4108  | 0.4050                          |
| amber-7b  | 0.4504   | 0.3923    | 0.3928   | 0.4614  | 0.4656                          |
| k2-65b    | 0.2836   | 0.2264    | 0.1931   | 0.2578  | 0.2465                          |

**Test block AUC.**

| Model     | Baseline | Baseline* | DriftIRT | T-SKIRT | T-SKIRT, learned discrimination |
| --------- | -------- | --------- | -------- | ------- | ------------------------------- |
| olmo2-7b  | 0.9157   | 0.9336    | 0.9335   | 0.9163  | 0.9212                          |
| olmo1-7b  | 0.8830   | 0.9221    | 0.9236   | 0.8840  | 0.8854                          |
| pythia-7b | 0.8503   | 0.9277    | 0.9345   | 0.8375  | 0.8436                          |
| pythia-3b | 0.8696   | 0.9277    | 0.9294   | 0.8589  | 0.8562                          |
| amber-7b  | 0.8324   | 0.8727    | 0.8715   | 0.8238  | 0.8188                          |
| k2-65b    | 0.9533   | 0.9710    | 0.9731   | 0.9539  | 0.9596                          |

**Paired differences on the test block (log-loss, 95% interval; exploratory, unadjusted).**
Positive means the T-SKIRT row has the higher log-loss. "n.d." = no demonstrated
difference.

| Model     | T-SKIRT − Baseline*        | T-SKIRT − Baseline         | Learned − Baseline*        | Learned − Baseline               |
| --------- | -------------------------- | -------------------------- | -------------------------- | -------------------------------- |
| olmo2-7b  | +0.0315 [+0.0275, +0.0356] | −0.0286 [−0.0381, −0.0182] | +0.0239 [+0.0162, +0.0331] | −0.0362 [−0.0508, −0.0179]       |
| olmo1-7b  | +0.0978 [+0.0888, +0.1099] | −0.0469 [−0.0643, −0.0301] | +0.0755 [+0.0639, +0.0887] | −0.0693 [−0.0905, −0.0487]       |
| pythia-7b | +0.1217 [+0.1091, +0.1339] | +0.0072 [+0.0035, +0.0111] | +0.1103 [+0.0983, +0.1220] | −0.0042 [−0.0128, +0.0067], n.d. |
| pythia-3b | +0.1110 [+0.0938, +0.1247] | +0.0052 [+0.0018, +0.0080] | +0.1051 [+0.0868, +0.1197] | −0.0006 [−0.0079, +0.0063], n.d. |
| amber-7b  | +0.0692 [+0.0607, +0.0770] | +0.0110 [+0.0084, +0.0138] | +0.0733 [+0.0670, +0.0790] | +0.0151 [+0.0093, +0.0212]       |
| k2-65b    | +0.0314 [+0.0211, +0.0439] | −0.0258 [−0.0313, −0.0202] | +0.0201 [+0.0072, +0.0358] | −0.0371 [−0.0454, −0.0275]       |

**Paired differences on the test block (AUC).** Negative means the T-SKIRT row has the
lower AUC.

| Model     | T-SKIRT − Baseline*        | T-SKIRT − Baseline               | Learned − Baseline*        | Learned − Baseline               |
| --------- | -------------------------- | -------------------------------- | -------------------------- | -------------------------------- |
| olmo2-7b  | −0.0173 [−0.0193, −0.0155] | +0.0005 [−0.0003, +0.0013], n.d. | −0.0124 [−0.0146, −0.0106] | +0.0054 [+0.0040, +0.0067]       |
| olmo1-7b  | −0.0381 [−0.0437, −0.0333] | +0.0010 [−0.0010, +0.0029], n.d. | −0.0367 [−0.0443, −0.0302] | +0.0024 [−0.0023, +0.0066], n.d. |
| pythia-7b | −0.0902 [−0.1081, −0.0737] | −0.0128 [−0.0170, −0.0087]       | −0.0842 [−0.1053, −0.0668] | −0.0067 [−0.0170, +0.0027], n.d. |
| pythia-3b | −0.0687 [−0.0852, −0.0543] | −0.0107 [−0.0135, −0.0080]       | −0.0715 [−0.0895, −0.0550] | −0.0134 [−0.0215, −0.0058]       |
| amber-7b  | −0.0489 [−0.0577, −0.0407] | −0.0086 [−0.0111, −0.0063]       | −0.0540 [−0.0630, −0.0453] | −0.0136 [−0.0187, −0.0089]       |
| k2-65b    | −0.0171 [−0.0199, −0.0148] | +0.0006 [−0.0002, +0.0014], n.d. | −0.0114 [−0.0152, −0.0085] | +0.0063 [+0.0042, +0.0079]       |

Sensitivity rows: against the `alpha` = 0 baselines every log-loss reading of the two
tables above is the same (`paired_differences.csv` has the figures). That is a statement
about readings, not about every point estimate: the learned-discrimination row against
Baseline on Pythia 2.8B changes sign, with both intervals including zero. Correction to
§9: it gives DriftIRT's advantage against the `alpha` = 0 comparator as 37% to 64% of the
original point estimate; computed from unrounded values it is 37% to 63%.

Number of comparisons in this table: 15 kinds of contrast × 6 models, so 90 per metric
and 180 in all. The counts in §4 describe the planned comparison with five learner rows.

What the tables say, and no more:

- Against Baseline*, both T-SKIRT rows are worse in all six models, on log-loss and on
  AUC. The log-loss gap is 0.031 to 0.122 for the primary row and 0.020 to 0.110 for the
  learned-discrimination row. For scale, DriftIRT's largest advantage over Baseline* is
  0.033.
- Against Baseline, the primary row has lower log-loss in OLMo-2, OLMo-1 and K2 and
  higher log-loss in Pythia 6.9B, Pythia 2.8B and Amber. On AUC it shows no demonstrated
  difference in the first three and is lower in the other three.
- The learned-discrimination row against Baseline: lower log-loss in OLMo-2, OLMo-1 and
  K2, no demonstrated difference in the two Pythia models, higher in Amber.
- The learned-discrimination row has the lower point estimate of test log-loss in five
  models and the higher one in Amber. That contrast was not declared, has no interval
  here, and is not read further.
- Validation and test point the same way: both rows are above Baseline* on the
  validation block of every model as well.
- Every selected setting is at the largest `tau` of its grid. This comparison therefore
  does not show what T-SKIRT would do with a weaker prior on the item offsets. That is a
  limit of the grid fixed before the run.
- Among the learner families evaluated here, DriftIRT has lower test log-loss than
  Baseline* in five models; Amber shows no demonstrated difference (its point estimate is
  slightly higher, and an interval that includes zero does not show the two are equal).
  BKT and DAS3H are not in the table yet.

**Superseded.** Earlier T-SKIRT figures for OLMo-2 at horizon 1 (project notes §10 and
§12, Workbook 2) came from the defective fits and are superseded by the OLMo-2 row above.
In the 19-setting table of §7, the thirteen settings with recalibration still carried the
recalibration defect and are superseded; its six settings without recalibration were
computed with the corrected ability solver and that defect does not touch them, though
the comparison the table belongs to was provisional.

The earlier reported row (`nu` 1, `tau` 2, `tau_a` 0.5) had test log-loss 0.3745, 0.058
above the bar used then (recency weight 0.9). The new comparison also places T-SKIRT
above the recency-weighted baseline. Its reported gap is smaller, but the selected
T-SKIRT configuration and the baseline definition changed as well, so this comparison
does not isolate the solver corrections. The old numbers are history, not evidence for
the new result.

T-SKIRT figures at horizons 5 and 20, on the tokens-seen clock and in the reselection
study have not been recomputed, and this horizon-1 run does not restore their
conclusions. The held-out transfer study did not include T-SKIRT. The rows of the other
predictors in those earlier tables are unaffected by the T-SKIRT defects; their DriftIRT
rows used the fixed-count update, which §11 rechecked at horizon 1 only.

**Statement for the team and the advisor (2026-12-04).** It replaces the statement in
§7, which is left as written for the record. Not yet delivered.

Two numerical defects were found in our T-SKIRT implementation after the Nov 16 meeting.
The ability estimate and the item recalibration each stopped after a fixed number of
steps without checking for convergence, and often had not converged (for example, 27 of
the 57 subject abilities at OLMo-2's forecast origin 90 differed from the converged
values). Every T-SKIRT number reported to the team or the advisor so far is affected,
including Workbook 2, the Nov 3 rescoring and the Nov 16 robustness check. DriftIRT, BKT, the baselines, the ablation
and the transfer test do not use that code. Both routines were replaced by solvers whose
result is accepted only if it passes a convergence check, and T-SKIRT was rerun on all
six models at horizon 1 with settings chosen on validation. DriftIRT's update was checked
in the same way and recomputed; none of its results changed.

With the corrected code, T-SKIRT has higher test log-loss and lower AUC than the
recency-weighted baseline in all six models. DriftIRT has lower test log-loss than that
baseline in five models and shows no demonstrated difference on Amber. On OLMo-2 the new
comparison places T-SKIRT above the recency-weighted baseline, as the earlier one did;
the earlier T-SKIRT numbers themselves are withdrawn.

Limits: every selected setting is at an end of its grid; the intervals are exploratory
and unadjusted; the test blocks had been examined before (§5); T-SKIRT at horizons 5 and
20 has not been recomputed; BKT and DAS3H are not yet in the six-model table.

**Revisions of 2026-12-04, after review.** The first paragraph now cites the two archived
copies of this file. An unverified explanation of the large difficulty offsets was
removed. "Level with or below Baseline*" was replaced by the five-models-and-Amber
statement. The comparison of old and new OLMo-2 figures no longer presents the smaller
gap as an effect of the corrections. The scope of what is superseded was narrowed for the
19-setting table and widened to the tokens-seen clock. The count of comparisons, the
correction to §9, the added gate checks and the statement above were added. No number in
the tables changed.

## 13. BKT: grid entered and frozen (2026-12-04, before any six-model BKT run under this spec)

This section is the BKT entry that §3.2 left open. It is written at the end of the file so
that the text of §1 to §11 stays exactly as it was when the T-SKIRT run was launched.

**Who enters it.** §3.2 gives this entry and the runs to Bhagyesh. Ronak enters it and
makes the run on 2026-12-04, because a submission is due that day. The proposed grid was
sent to Bhagyesh the same day. The BKT code (`src/llm_kt/bkt.py`) is his and is not
changed; the file is identical on his branch and on this one.

**Procedure.** BKT as described in project notes §9: a two-state model per subject with a
guess and a slip for every question, shrunk toward an anchor with pseudo-count `kappa` and
computed from counts weighted by `rho` per checkpoint of age (`rho` = 1.0 is no recency).
The fit is MAP-EM, stopped after 50 iterations or when the mean log-likelihood per
observation changes by less than 1e-5. With `rho` below 1 the per-question step is a
forgetting-factor approximation, not an exact EM step.

**Grid (the proposal of §3.2, unchanged).** `kappa` in {0.1, 1} × `rho` in {0.9, 1.0} ×
anchor in {skill, Fluid with `theta_lo` −2 and `theta_hi` 1}. 8 settings, the same for all
six models, named `bkt_k<kappa>_r<rho>_skill` and `bkt_k<kappa>_r<rho>_fluid_lo-2_hi1`.
The values come from the OLMo-2 work of project notes §9 and §12. The grid is not extended
after results are seen; a winner on an edge is flagged.

**Rows reported per model (as §3.2).**

- **BKT:** the setting with the lowest validation log-loss among the 8.
- **BKT without recency:** the setting with the lowest validation log-loss among the 4
  with `rho` = 1.0. It is reported whether or not it is the family winner. If the family
  winner itself has `rho` = 1.0, the two rows are the same setting and the table says so.

Selection is per model, on validation rows only, by the rule of §3.3. The contrasts are
those of §4, which already counts these two rows.

**Runs.** `scripts/run_six_bkt.sh` records this file's SHA-256, snapshots the source tree,
and starts 24 jobs (6 models × 2 anchors × 2 values of `kappa`), at most eight at a time
with one thread each:

    python scripts/run_models.py --models <model> --benchmarks mmlu --horizon 1 \
        --predictors bkt --kappa <0.1 or 1> --rho 0.9 1.0 --anchor <skill or fluid> \
        --theta-lo -2 --theta-hi 1 --tag six_bkt_<anchor>_k<kappa>_<model>

`--theta-lo` and `--theta-hi` have no effect with the skill anchor. The baselines are not
rerun; the completeness gate of §4 checks that the BKT rows cover the same (target,
subject) slices with the same item counts.

**Checks before a number is printed.** The completeness gate of §4, and for every result
file a run record whose arguments match the command above and whose source digests are
identical across the 24 files. The run writes no diagnostics for the BKT fit, so whether
each fit reached its tolerance within 50 iterations is not recorded. That is a limit of
this row, stated here before the run.

**Disclosures.**

- One of the eight settings (skill anchor, `kappa` 0.1, `rho` 0.9, the setting selected
  on OLMo-2 in project notes §9) was run by Bhagyesh on all six models on 2026-12-03,
  from the `main` version of the code, and its validation and test scores were published
  for every model (`docs/results/bkt_all_models/` on `bhagyesh_branch`, commit 0a02035).
  Ronak read them on 2026-12-04 and compared its test log-loss with Baseline* by
  subtracting the two published tables: −0.005 (OLMo-2), −0.011 (OLMo-1), −0.012
  (Pythia 6.9B), −0.012 (Pythia 2.8B), +0.004 (Amber), +0.017 (K2); no intervals.
- The grid above is the proposal as it stood in the copy of this file archived on
  2026-12-03 at 15:54 (§12), before that commit, and it is entered without change.
- For OLMo-2, BKT settings were selected and scored on the test block in earlier work
  (project notes §9, §10 and §12). §5 already says the test blocks had been examined.
- His result file is not used. All eight settings are run again here with run records.
  His item-average rows agree with the baseline files of this comparison row for row
  (same slices, item counts and blocks; largest log-loss difference 1e-16).

### 13.1 Run record (2026-12-04)

Launched 10:36:24, finished 11:32:06, 24 jobs, no error in any log. This file as it stood
at launch (everything above this heading) has SHA-256
`3a065944fb34927d8653624e0759d961935e9f4b8710ceacabd4fcd5e52c0558`
(`docs/results/six_models/spec_sha256_at_bkt_run.txt`); a copy is in the source snapshot
`data/processed/six_models_source_snapshots/2026-12-04_1036_bkt_before_run.tar.gz`
(SHA-256 and commit in `docs/results/six_models/source_snapshot_bkt_sha256.txt`). The
analysis script got its two BKT rows and their tests while the run was in progress,
before any BKT result of this run existed.

**Gates.** Passed for all six models: completeness on the roster of 36 predictors, and 24
run records whose arguments match §13 and whose source digests are identical.

**Selection on the validation block** (log-loss).

| Model       | BKT                            | Validation | BKT without recency        | Validation |
| ----------- | ------------------------------ | ---------- | -------------------------- | ---------- |
| OLMo-2 7B   | `bkt_k0.1_r0.9_skill`          | 0.3258     | `bkt_k1_r1_fluid_lo-2_hi1` | 0.3597     |
| OLMo-1 7B   | `bkt_k0.1_r0.9_skill`          | 0.4102     | `bkt_k1_r1_fluid_lo-2_hi1` | 0.4888     |
| Pythia 6.9B | `bkt_k0.1_r0.9_skill`          | 0.4127     | `bkt_k1_r1_skill`          | 0.4566     |
| Pythia 2.8B | `bkt_k0.1_r0.9_fluid_lo-2_hi1` | 0.4133     | `bkt_k0.1_r1_skill`        | 0.4792     |
| Amber 7B    | `bkt_k0.1_r0.9_skill`          | 0.4340     | `bkt_k0.1_r1_skill`        | 0.4601     |
| K2 65B      | `bkt_k0.1_r0.9_fluid_lo-2_hi1` | 0.2721     | `bkt_k1_r1_fluid_lo-2_hi1` | 0.3193     |

The family winner has `rho` 0.9 and `kappa` 0.1 in every model, so the two rows are
different settings everywhere. The grid has two values per dial; every setting is at an
end of it by construction. The full validation grid is in `selection.csv`. The smallest
margins between a chosen setting and its runner-up are 0.0007 for the BKT row (OLMo-2,
skill against Fluid anchor at `kappa` 0.1, `rho` 0.9) and 0.0005 for BKT without recency
(Pythia 2.8B, `kappa` 0.1 against `kappa` 1 with the skill anchor).

**Test block.** Log-loss and AUC of the two rows.

| Model       | BKT log-loss | BKT without recency log-loss | BKT AUC | BKT without recency AUC |
| ----------- | ------------ | ---------------------------- | ------- | ----------------------- |
| OLMo-2 7B   | 0.3095       | 0.3532                       | 0.9326  | 0.9179                  |
| OLMo-1 7B   | 0.3306       | 0.4394                       | 0.9227  | 0.8909                  |
| Pythia 6.9B | 0.2957       | 0.4253                       | 0.9291  | 0.8424                  |
| Pythia 2.8B | 0.3023       | 0.4048                       | 0.9227  | 0.8619                  |
| Amber 7B    | 0.3963       | 0.4537                       | 0.8715  | 0.8329                  |
| K2 65B      | 0.2050       | 0.2801                       | 0.9721  | 0.9543                  |

**Paired differences on the test block, log-loss** (95% interval; negative means the BKT
row is better; "n.d." = no demonstrated difference).

| Model       | BKT − Baseline*                  | BKT − Baseline             | BKT without recency − Baseline* | BKT without recency − Baseline   |
| ----------- | -------------------------------- | -------------------------- | ------------------------------- | -------------------------------- |
| OLMo-2 7B   | −0.0051 [−0.0111, +0.0043], n.d. | −0.0652 [−0.0782, −0.0461] | +0.0386 [+0.0315, +0.0441]      | −0.0216 [−0.0277, −0.0157]       |
| OLMo-1 7B   | −0.0109 [−0.0153, −0.0054]       | −0.1557 [−0.1719, −0.1405] | +0.0979 [+0.0738, +0.1329]      | −0.0468 [−0.0769, −0.0110]       |
| Pythia 6.9B | −0.0114 [−0.0154, −0.0067]       | −0.1259 [−0.1403, −0.1113] | +0.1181 [+0.0983, +0.1379]      | +0.0036 [−0.0086, +0.0164], n.d. |
| Pythia 2.8B | +0.0025 [−0.0070, +0.0138], n.d. | −0.1032 [−0.1234, −0.0787] | +0.1049 [+0.0911, +0.1183]      | −0.0008 [−0.0064, +0.0065], n.d. |
| Amber 7B    | +0.0041 [−0.0031, +0.0136], n.d. | −0.0541 [−0.0641, −0.0439] | +0.0614 [+0.0494, +0.0769]      | +0.0032 [−0.0020, +0.0122], n.d. |
| K2 65B      | −0.0214 [−0.0239, −0.0183]       | −0.0786 [−0.0837, −0.0731] | +0.0538 [+0.0479, +0.0591]      | −0.0035 [−0.0069, −0.0003]       |

**Paired differences on the test block, AUC** (positive means the BKT row is better).

| Model       | BKT − Baseline*                  | BKT − Baseline             | BKT without recency − Baseline* | BKT without recency − Baseline   |
| ----------- | -------------------------------- | -------------------------- | ------------------------------- | -------------------------------- |
| OLMo-2 7B   | −0.0009 [−0.0026, −0.0000]       | +0.0169 [+0.0136, +0.0195] | −0.0157 [−0.0178, −0.0135]      | +0.0021 [+0.0015, +0.0029]       |
| OLMo-1 7B   | +0.0005 [+0.0002, +0.0009]       | +0.0397 [+0.0354, +0.0441] | −0.0313 [−0.0403, −0.0254]      | +0.0079 [−0.0008, +0.0139], n.d. |
| Pythia 6.9B | +0.0014 [−0.0010, +0.0035], n.d. | +0.0788 [+0.0627, +0.0959] | −0.0853 [−0.1061, −0.0676]      | −0.0079 [−0.0236, +0.0049], n.d. |
| Pythia 2.8B | −0.0050 [−0.0080, −0.0025]       | +0.0531 [+0.0389, +0.0697] | −0.0658 [−0.0850, −0.0505]      | −0.0077 [−0.0173, −0.0002]       |
| Amber 7B    | −0.0013 [−0.0049, +0.0012], n.d. | +0.0391 [+0.0317, +0.0469] | −0.0398 [−0.0481, −0.0321]      | +0.0005 [−0.0007, +0.0018], n.d. |
| K2 65B      | +0.0010 [+0.0008, +0.0012]       | +0.0188 [+0.0165, +0.0212] | −0.0167 [−0.0188, −0.0148]      | +0.0010 [+0.0004, +0.0017]       |

**Sensitivity to the baseline's smoothing.** Against the `alpha` = 0 rows, three log-loss
readings of BKT against Baseline* change: OLMo-1 and Pythia 6.9B go from "BKT better" to
no demonstrated difference (+0.0014 [−0.0013, +0.0047] and −0.0030 [−0.0070, +0.0020]),
and Pythia 2.8B goes from no demonstrated difference to "Baseline* better" (+0.0130
[+0.0035, +0.0241]). Against Baseline* with `alpha` = 0, BKT is better only in K2
(−0.0078 [−0.0110, −0.0041]). No other log-loss reading of a BKT row changes, and none
changes for DriftIRT or T-SKIRT (§12).

**Number of comparisons.** With the two BKT rows the table holds 23 kinds of contrast for
each model: 138 per metric and 276 in total, the count §4 gives for five learner rows.

**What the tables say, and no more.**

- BKT has lower test log-loss than the equal-weight Baseline in all six models.
- Against Baseline* it is lower in three models (OLMo-1, Pythia 6.9B, K2) and shows no
  demonstrated difference in three (OLMo-2, Pythia 2.8B, Amber). That count does not
  survive the change of the baseline's smoothing (above).
- BKT without recency has higher log-loss and lower AUC than Baseline* in all six
  models. Against the equal-weight Baseline, where neither side has recency, its
  log-loss is lower in three models (OLMo-2, OLMo-1, K2) and shows no demonstrated
  difference in three.
- DriftIRT's test log-loss is below BKT's in all six models as point estimates. No paired
  difference between two learner rows is specified in §4 and none was computed.

**Agreement with the run of 2026-12-03 on the one shared setting.** For
`bkt_k0.1_r0.9_skill`, this run and Bhagyesh's (another machine, the `main` version of
the harness, the same `bkt.py`) agree on the pooled log-loss of every block of every
model to within 0.00006 (validation 0.00002, test 0.000004). Slice by slice they do not
agree exactly: 96 of 25,080 (target, subject) slices differ by more than 0.000001 and 15
by more than 0.01 (largest 0.16, one Pythia 2.8B slice); K2 has none. The cause was not
examined. An iterative fit with a stopping rule can end at a different point when
floating-point details differ; that is a possibility, not a finding.

**Change to the analysis script made after the run.** `score()` now bootstraps each
predictor's standard errors in its own call from the same seed. In one call the
predictors shared a random stream, so adding the BKT rows moved the standard errors of
every other row. For the 84 score rows reported before, the standard errors in
`scores.csv` changed by at most 0.0006 (Monte Carlo noise of 2,000 replicates); no
document quotes them. Every point estimate in `scores.csv`, all 180 earlier rows of
`paired_differences.csv` with their intervals and readings, and all 144 earlier rows of
`selection.csv` are unchanged.

**Limits.** Those of §12, and for BKT: the fit's convergence is not recorded; the grid has
two values per dial; one setting had been scored on every test block before the grid was
entered (§13, disclosures); in Pythia 2.8B that setting has test log-loss 0.2878 in the
run of 2026-12-03 against 0.3023 for the setting chosen on validation here, and the
choice is not revisited. DAS3H is not in the table.

**Statement of §12.** The statement for the team and the advisor in §12 was written before
this run and lists BKT among the rows not yet in the table. It had not been delivered
when this run finished. When it is delivered, that limit reads "DAS3H is not yet in the
six-model table", and the BKT result is the one recorded here.
