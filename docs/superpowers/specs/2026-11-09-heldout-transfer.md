# Design: held-out transfer test of the per-skill trajectories

Date: 2026-11-09, revision 4 (after three reviews, same day). Status: **frozen 2026-11-15** (§12). Run
so far: the baseline-only pilot in §6, and local construction with tuning on tuning
questions (§5); no evaluation-pool question has been scored under this design. Action item from the 2026-10-19 advisor
meeting (`meetings/2026-10-19-advisor.md`): "fit per-skill trajectories on one item set,
evaluate whether they predict the same checkpoints' performance on held-out items (within
MMLU) and on other benchmarks". Recorded owner: Aniket (due 2026-11-02); this draft is by
Ronak, and ownership stays with Aniket unless the team reassigns it.

Changes in revision 4: completeness requirements before any confirmatory label (§5); the two
reset comparisons kept as distinct definitions and marked identical under the chosen
settings; logit sensitivity scoped to G1 and G2; calibration reported as tables; the
implementation section rewritten to match what was built; the shuffle derivation and archived
mappings added to the replication record; wording of the pre-freeze record and of the pilot's
data access made exact; a statement that the primary is reported whatever its outcome.

Changes in revision 3: the pre-freeze development pass uses tuning questions only, and any
scoring of evaluation-pool questions is locked until the freeze; G1 described as a cumulative
estimator and a literal frozen-offset comparator G1f added; readings about dynamics
narrowed; shuffled mappings defined for all three item sets; the reset comparison split into
matched and independently selected; replication protocol added (§10).

Changes in revision 2: fixed evaluation pool with nested observed budgets (the first pilot
changed the evaluated questions with the budget); three-way item split with a tuning set;
no-drift and global-trend controls, and a reset-every-checkpoint version of the state-space
model, so that subject information, noise reduction and subject-specific dynamics are
separated; the primary contrast now tunes both arms independently on one grid; the shuffled
control preserves observed and evaluation counts separately; AUC statement corrected; h = 5
look-ahead removed; more bootstrap replicates and per-seed reporting; claims narrowed.

## 1. Question

Every result so far scores a predictor on questions whose own history it has seen. In that
setting the recency-weighted history of the question is a strong bar, and the ablation of
2026-11-06 (`docs/project-notes.md` §10) found no demonstrated advantage of the MMLU subject
labels over one global state or a random partition.

The advisor's test removes the question's own history. Split each subject's questions into
an **observed** set and an **evaluation** set, track the model on the observed set only, and
predict its answers on the evaluation set. Three separate things can make a per-subject
predictor better than a global one here, and the design is built to tell them apart:

1. **Subject information.** Subjects differ in level (the model is better at some than at
   others), and that difference is stable. A static per-subject offset captures it.
2. **Noise reduction.** With few observed questions, one checkpoint's subject accuracy is
   noisy; averaging over checkpoints helps whether or not anything subject-specific moves.
3. **Subject-specific dynamics.** A subject's level moves over training differently from
   the global trend. Only this would support a per-subject *trajectory*. No single contrast
   below identifies it; several are informative about it, and the readings in §4 say how far
   each one goes.

A held-out question is also distinguished by Fluid's item parameters where a predictor uses
them. Those were calibrated on other model families (Fluid paper, §4.1), so they are
legitimate external information, and they mean the subject state is not the only
information a model has about an unseen question.

## 2. Setting

- Model and data: OLMo-2 7B, MMLU, 14,042 questions, 57 subjects (100 to 1,534 questions
  per subject, median 173), 94 checkpoints (Decision 6).
- **Three-way item split, within each subject.**
  - *Tuning set*, 25% of the subject, drawn once with a fixed seed and the same for every
    split seed. Scored for hyperparameter selection and for development only; never part of
    a reported result. (In the smallest subject this is 25 questions; selection pools all
    subjects, so subjects are not merged.)
  - *Observed reservoir*, 50% of the subject, and *evaluation pool*, the remaining 25%,
    drawn per split seed (0 to 4) from the questions not in the tuning set.
  - *Budgets* are nested subsets of the reservoir: 5, 10, 25 questions per subject and the
    whole reservoir. Unused reservoir questions stay unused. The evaluation pool is the
    same for every budget, so budgets are comparable.
- **Horizons.** h = 0: observed questions up to and including checkpoint t, predict
  evaluation questions at t. h = 1 and h = 5: observed up to t, predict at t + h.
- **Blocks by target checkpoint:** 0 to 55 train, 56 to 74 validation, 75 to 93 test.
  Hyperparameters are chosen on validation targets, tuning questions. Reported numbers are
  test targets, evaluation questions. For h = 5 the test targets start at 79, so every test
  forecast originates at 74 or later and no tuning observation is later than a forecast
  origin; h = 0 and h = 1 are unaffected.
- **Prior examination.** Checkpoints 75 to 93 were examined by the earlier experiments (in
  the with-history setting). The evaluation-question outcomes at those checkpoints have not
  been used for any choice in this design.
- Metrics: item-level log-loss (primary) and within-subject AUC on evaluation questions;
  subject-level calibration reported two ways, pooled over subjects and checkpoints, and
  within subject over checkpoints (subject mean removed), since the pooled figure is
  dominated by stable differences between subjects.

## 3. Predictors

All see only the observed questions of the current budget.

| Id | Predictor | Subject | Time | Item information for an evaluation question |
|---|---|---|---|---|
| T0 | global accuracy at t | none | snapshot | none |
| T1 | subject accuracy at t, shrunk toward T0 by a pseudo-count `alpha` | per subject | snapshot | none |
| T1s | T1 under a random relabelling (see below) | random groups | snapshot | none |
| T1c | cumulative subject accuracy, equal weight on every past checkpoint | per subject | no drift | none |
| T2 | recency-weighted subject accuracy, weight `rho` per checkpoint | per subject | smoothing | none |
| G1f | global accuracy at t plus a **frozen** subject offset: the subject's mean deviation from global over train-block checkpoints (0 to 55), held fixed afterwards | per subject, level fixed after training block | global trend only | none |
| G1 | global accuracy at t plus a **cumulative** subject offset: equal-weight mean of the subject's deviations from global over all checkpoints up to t, recomputed at every t (an online estimator of a constant offset; the fitted value is not held fixed) | per subject | global trend, offset re-estimated | none |
| G2 | global accuracy at t plus a **recent** subject offset (`rho`-weighted mean of past deviations) | per subject | global trend, offset tracks recent checkpoints | none |
| T3 | per-checkpoint IRT: one ability per subject from the observed questions at t alone, Fluid 2PL parameters | per subject | snapshot | Fluid |
| T4r | DriftIRT reset at every checkpoint (same link, residual treatment and variance handling as T4; no state carried) | per subject | snapshot | Fluid |
| T4 | DriftIRT: drifting per-subject ability, drifting residuals on observed questions; an evaluation question has residual 0, so z = a (theta_s − b) | per subject | state-space | Fluid |
| T4g | T4 with one global ability | global | state-space | Fluid |
| T4s | T4 under a random relabelling (seed 0; seeds 1 to 3 as sensitivity) | random groups | state-space | Fluid |
| T5 | BKT with the Fluid anchor at its archived setting | per subject | HMM | Fluid, through the anchor |

**Random relabelling.** Three mappings per shuffle seed, each a permutation of subject
labels within its own item set: observed, tuning and evaluation. Every fake group therefore
has exactly its subject's observed, tuning and evaluation counts at every budget. The
observed mapping for a seed is the same in the selection run and in the evaluation run.
Scoring is always on the original subjects.

**Offsets.** G1f, G1 and G2 add the offset on the probability scale and clip the result to
[0.01, 0.99]. A logit-scale version of G1 and of G2 (G1L, G2L) is a declared exploratory
sensitivity; there is no logit version of the frozen offset.

**AUC.** T0, T1, T1c, T2, G1f, G1 and G2 give one number to every evaluation question of a
subject, so their within-subject AUC is 0.5 by construction. T1s and T4s do not (questions
of one real subject fall in different fake groups), and T3 onwards use item parameters.

## 4. Contrasts

One primary contrast; everything else exploratory and labelled. First minus second,
test-block log-loss on evaluation questions, whole reservoir observed, h = 0.

| Contrast | Asks | Label |
|---|---|---|
| **T4 − T4g**, each arm selected independently on the same validation grid | does the best tested per-subject trajectory predict evaluation questions better than the best tested global trajectory | **primary, confirmatory** |
| T4 − T4g at T4's chosen setting | the matched-setting ablation: what the subject grouping contributes to this particular model | exploratory |
| T4 − T4s (matched and independently selected) | the real subjects against random groups with the same evidence | exploratory |
| T1 − T0, T1 − T1s | subject information, model-free | exploratory |
| G1f − T0, G1 − T0 | subject offsets on top of the global trend (frozen after the train block; cumulative) | exploratory |
| G2 − G1 | recent against cumulative estimation of subject offsets | exploratory |
| G1 − G1f, G2 − G1f | re-estimating the offset after the train block against holding it fixed | exploratory |
| T4 − T4r at T4's selected parameters (`T4r_matched`) | carrying the state across checkpoints, everything else equal | exploratory |
| T4 − T4r with the reset arm selected on its own grid (`T4r_selected`) | best tested carried-state model against best tested reset model; parameters may differ. Under the chosen forecast setting the drift parameter does not enter a single-checkpoint fit, so this arm makes the same predictions as `T4r_matched`; both definitions are kept in the output and marked identical | exploratory |
| T2 − T1, T1c − T1 | pooling a subject's evidence over checkpoints, model-free, at each budget | exploratory |
| T3 − T1 | Fluid item parameters on unseen questions | exploratory |
| T5 − T4 | BKT against DriftIRT in the transfer setting | exploratory |
| all of the above at h = 1 and h = 5, and at budgets 25, 10, 5 | forecasting, and evaluation cost | exploratory |

Fixed readings. Primary, interval excludes zero and negative: "the best tested per-subject
trajectory predicts held-out questions better than the best tested global trajectory".
Primary, interval excludes zero and positive: "the best tested per-subject trajectory
predicts held-out questions worse than the best tested global trajectory". Interval
includes zero: "no demonstrated difference". The same three-way rule applies to every
exploratory contrast, as the analysis script labels them. A T1 − T0, G1f − T0 or G1 − T0 gain
supports *subject information*. A T2 − T1 gain that G1 also achieves supports *noise
reduction*. G2 − G1, G1 − G1f and G2 − G1f say whether more recent estimates of a subject's
offset predict better than older or frozen ones; a gain is consistent with subject-specific
movement but is also produced by a slowly improving estimate of a constant offset, so none
of them alone identifies subject-specific dynamics. None of these licenses a statement
about how the model learns, and none validates the mastery curves as descriptions of
learning.

## 5. Tuning and statistics

- Hyperparameters, chosen by validation-target log-loss on the tuning questions, per budget
  and horizon, with split seed 0's observed set, then reused for seeds 1 to 4: `alpha` in
  {0.5, 1, 2, 5, 10, 20, 50}; `rho` in {0.5, 0.7, 0.8, 0.9, 0.95, 1}; DriftIRT `q_theta` in
  {0.003, 0.01, 0.03, 0.1}, `q_delta` 0.01, `delta_prior_var` 1, `forecast_var_scale` in
  {0, 1}. T4, T4g, T4s and T4r each search the same grid and are selected independently for
  the primary and the independently-selected rows; the matched rows (T4g, T4s and
  `T4r_matched`) use T4's winner. Selection rule: lowest validation log-loss on tuning
  questions, ties broken by grid order as listed here.
- **Pre-freeze development.** Until this document is frozen, the pipeline is exercised on
  tuning questions only (selection, and an end-to-end pass on validation targets that is
  optimistic because it reuses the selection data). Scoring evaluation-pool questions at
  any checkpoint requires an explicit unlock in the runner and is not done before the
  freeze, so that the evaluation questions do not become development data.
- Seeds: per-subject loss sums and question counts are averaged over the five split seeds,
  then subjects are resampled jointly across all predictors (10,000 replicates, one set of
  draws, `contrast_bootstrap`). The interval is conditional on these five splits and the
  fitted models; it does not remove split noise. Every contrast is also reported per seed.
- Slices: every predictor is scored on identical (seed, origin, target, subject) slices with
  identical evaluation counts; the script asserts this and asserts that tuning questions are
  scored for selection and development only and never enter a reported result.
- **Completeness before any confirmatory label.** The final analysis requires, and fails
  without: seeds 0 to 4; every budget, horizon, role and contrast arm; target checkpoints
  exactly 75 to 93 for h = 0 and h = 1 and 79 to 93 for h = 5; per-slice counts equal to the
  manifest; observed questions equal to the declared budget prefix of the reservoir; and run
  settings equal to the frozen selection table. A partial report is marked incomplete and
  carries no confirmatory label.
- Wording rules as in §10 of the project notes.

## 6. Pilot already seen (disclosed)

A baseline-only pilot was run on 2026-11-09 on **checkpoints 0 to 74 only** (the pilot script loads the model's table and then drops checkpoints above 74, so later
rows were loaded but entered no calculation), model-free predictors, untuned (`alpha` 1, `rho` 0.9), five split seeds, to
check that the setting is informative. `scripts/pilot_transfer.py` reproduces the table
below. Its first version evaluated every untracked question, so the evaluated set grew as
the budget shrank (7,032 questions at half, 13,757 at five per subject, seed 0); the
reviewer caught this. The corrected version below uses a fixed evaluation half (7,032
questions) and nested budgets from the other half, a count-preserving shuffle, and adds
T1c, G1 and G2. The pilot uses a two-way split; the full design's three-way split and
tuning are not in it.

Evaluation-question log-loss, h = 0:

| Observed per subject | T0 global | T1 subject | T1s shuffled | T1c cumulative | T2 recent | G1 trend + cumulative offset | G2 trend + recent offset |
|---|---|---|---|---|---|---|---|
| half | 0.681 | 0.640 | 0.685 | 0.656 | 0.642 | 0.641 | 0.639 |
| 25 | 0.682 | 0.656 | 0.702 | 0.662 | 0.650 | 0.647 | 0.646 |
| 10 | 0.682 | 0.684 | 0.729 | 0.670 | 0.661 | 0.655 | 0.658 |
| 5 | 0.684 | 0.724 | 0.781 | 0.680 | 0.678 | 0.667 | 0.676 |

Paired differences with subject-bootstrap intervals:

| Observed | T1 − T0 | T1 − T1s | G1 − T0 | G2 − G1 |
|---|---|---|---|---|
| half | −0.042 [−0.060, −0.026] | −0.046 [−0.064, −0.030] | −0.040 [−0.056, −0.027] | −0.002 [−0.004, −0.001] |
| 25 | −0.026 [−0.044, −0.010] | −0.046 [−0.065, −0.029] | −0.035 [−0.052, −0.021] | −0.000 [−0.002, +0.002] |
| 10 | +0.002 [−0.018, +0.021] (no demonstrated loss to global) | −0.046 [−0.065, −0.027] | −0.028 [−0.045, −0.013] | +0.003 [+0.000, +0.007] |
| 5 | +0.040 [+0.014, +0.066] | −0.057 [−0.085, −0.031] | −0.017 [−0.036, −0.001] | +0.009 [+0.005, +0.014] |

Calibration of T1 with half observed: pooled correlation between predicted and observed
evaluation-set subject accuracy 0.90 (RMSE 0.076, global 0.151); within subject over
checkpoints, 0.72. h = 1 and h = 5 give the same pattern.

What the pilot supports, on non-test checkpoints with untuned settings:

- **Subject information: yes.** With enough observed questions, subject accuracy predicts
  evaluation questions better than the global mean, and a random grouping with the same
  evidence does not.
- **Noise reduction: yes.** With 5 observed questions a single-checkpoint subject estimate
  is worse than the global mean (no demonstrated loss at 10); averaging over checkpoints
  fixes that.
- **Recent against cumulative offsets: little difference.** A global trend plus a
  cumulatively estimated subject offset (G1) does about as well as anything. Weighting
  recent checkpoints more (G2) is 0.002 better with half observed, no different at 25, and
  worse at 10 and 5. The pilot did not include a literal frozen offset (G1f), and this
  comparison does not by itself say whether subjects move on their own schedules.

The design was written after seeing these.

## 7. What this test does not do

- It does not re-open the with-history comparison; the bar and the ablation stand.
- A positive primary result shows that a per-subject state fitted on observed questions
  predicts other questions of the same subject better than a global state. It is evidence
  for prediction on withheld questions of a known benchmark, not for the mastery curves as
  descriptions of learning, and not for transfer across benchmarks.
- Cross-benchmark transfer (MMLU state predicting ARC and HellaSwag) is a second stage,
  exploratory, specified separately.
- One model. Repeating on the other five is the follow-up.

## 8. Implementation

- `src/llm_kt/transfer.py`: `split_items(responses, seed, tuning_seed)` returning tuning,
  reservoir and evaluation sets per subject, and `observed_budget(reservoir, n)` (nested,
  deterministic); `shuffled_groups(observed, evaluation, seed)` preserving both counts per
  group; `evaluate_transfer(responses, predictors, observed, targets, horizon, blocks)`
  which gives each predictor a history of observed questions up to t and target questions
  at t + h (h = 0 allowed) and returns the `evaluate` result schema plus `seed`, `budget`
  and `target_set` (tuning or evaluation).
- Predictors, all in `transfer.py` so that no existing module changes: `GlobalAccuracy`,
  `SubjectAccuracy(alpha)`, `SubjectAccuracyCumulative(alpha)`,
  `SubjectAccuracyEWMA(alpha, rho)`, `TrendOffset` (G1, G2, the frozen G1f, and the logit
  variants G1L and G2L); a wrapper `LastCheckpointOnly` that passes only the latest
  checkpoint's observed rows to an inner model (T3 from the static IRT model, T4r from
  DriftIRT); DriftIRT and `RemappedSkills` as they are; BKT through a thin subclass that uses
  its filtered state at the origin for h = 0. Tested: DriftIRT gives an unseen question
  residual 0 and adds no drift variance at h = 0.
- `scripts/run_transfer.py` and `scripts/analyze_transfer.py` (validation selection on
  tuning questions, ladder, contrasts with the confirmatory and exploratory labels, per-seed
  table, calibration tables (pooled and within-subject; no calibration figure), one figure
  of the ladder and contrasts). Results stay under `data/processed/transfer/results/` until
  the write-up, then move to `docs/results/transfer/` and `docs/figures/`. The analysis
  records this document's revision line and SHA-256 with every output.
- Tests: the three item sets are disjoint, exhaustive, stratified and deterministic, and the
  tuning set does not depend on the split seed; budgets are nested; the shuffle preserves
  observed and evaluation counts per group; `evaluate_transfer` never passes a target
  question in history (recording stub), never scores an observed or tuning question in the
  evaluation run, and puts h = 0 targets at the origin checkpoint; every new baseline
  against a hand calculation; `reset_each_checkpoint` equals a fresh fit on one checkpoint;
  metrics through `evaluate_transfer` against a manual calculation on a toy table.
- Runtime estimate: baselines seconds; DriftIRT about 20 s per setting, seed and budget;
  BKT with the Fluid anchor at its archived setting only.

## 9. Review questions

1. Is the tuning set at 25% of each subject large enough for the smallest subjects (100
   questions: 25 tuning, 50 reservoir, 25 evaluation), or should small subjects be pooled
   for tuning?
2. G1 and G2 add the subject offset on the probability scale with clipping. Should the
   full design use the logit scale instead?
3. Is G2 − G1 an acceptable model-free dynamics test, and is there a better model
   counterpart than a difference-in-differences over T4 and T4g with `q_theta` 0?
4. Anything in §6's three bullet readings that still overreaches?

## 10. Independent replication

A second implementation is to be written from this document and the pilot script, without
the first implementation's code. It verifies implementation consistency on the same data; it
cannot exclude a mistake shared through this specification, the pilot, or the reused learner
models (DriftIRT, BKT), which both implementations call.

For "the numbers match" to be checkable, the following are fixed and archived with the first
implementation (`data/processed/transfer/manifests/`): the item ids in the tuning set,
reservoir (in budget order) and evaluation pool for every subject and split seed; the shuffle
mappings themselves (question to fake label, per split seed, budget, shuffle index and item
set) together with the exact derivation of their random stream as implemented, and a
SHA-256 checksum of every manifest file; all seeds; the selection rule and tie-breaking above; the bootstrap seed and
replicate count; the clipping rule; and a numerical tolerance (per-slice log-loss equal to
1e-9 for the model-free predictors and 1e-6 for the model arms; aggregate tables equal at the
printed precision). Comparison order: splits, then selections, then per-slice scores, then
aggregate tables. Each implementation archives its results before either inspects the
other's.

## 11. Pre-freeze record (2026-11-09)

What was built and seen before the freeze, so that the freeze decision is made with it in
view. Code is local and untracked: `src/llm_kt/transfer.py`, `scripts/run_transfer.py`,
`scripts/analyze_transfer.py`, `tests/test_transfer.py` (41 tests); results under
`data/processed/transfer/`.

**Data exposure.**
- No result under this design has scored an evaluation-pool question at any checkpoint. The
  runner defaults to tuning questions; evaluation questions need `--unlock-evaluation`, and
  targets 75 to 93 also need `--include-test`. Without `--include-test`, rows above
  checkpoint 74 are not loaded.
- One scratch check, before that lock existed, re-ran the pilot of §6 through the new
  harness on the **pilot's two-way split**, whose scored half overlaps the new evaluation
  pool: checkpoints up to 74, h = 0, seeds 0 to 4, budgets half and 5, the model-free
  predictors at `alpha` 1 and `rho` 0.9. Its numbers were printed and read; they matched the
  §6 table at three decimals. Precisely: outputs of the new harness on already examined
  pilot data were inspected, and their rounded aggregates reproduced the pilot; no run of
  the three-way design has scored an evaluation question. No file was kept.
- Tuning (seed 0) and a development pass (seeds 0 to 4, all budgets, h = 0, 1, 5) were run
  on tuning questions at validation targets 56 to 74. The development pass reuses the
  selection data and is optimistic. It has been read. Its tables are in
  `data/processed/transfer/results/`.

**Observations from the development pass that bear on the design (not results).**
- `T4r_matched` and `T4r_selected` are the same predictor: with `forecast_var_scale` 0,
  `q_theta` has no effect on a fit to a single checkpoint, so every reset setting ties and
  the first grid point is taken. This is an expected equivalence, not a fault: the two rows
  of §4 remain distinct definitions, their predictions agree exactly in all 60 development
  runs, and the grid is not changed to force them apart.
- `forecast_var_scale` 0 won every DriftIRT selection: with 1, an unseen question's forecast
  variance includes the full residual prior, which flattens its prediction.
- Within-subject correlation between predicted and observed subject accuracy is near 0.1 on
  validation targets, against 0.72 in the pilot over checkpoints 2 to 74. A low correlation
  over a short window does not by itself measure how much true performance moves (short
  interval, small range, noisy subject accuracies and prediction error all lower it). It
  limits what the comparisons about movement over time can establish in this window. The
  primary asks whether subject information improves transfer at late checkpoints, which
  stable differences can answer, so the window is kept. Earlier-training dynamics are a
  separate study with its own protocol and an earlier tuning cutoff.
- Subject-bootstrap standard errors of the DriftIRT contrasts are around 0.008 to 0.009,
  several times those of the model-free contrasts. The primary estimate and its interval
  are reported whatever the outcome; the question is not changed, and agreement in sign
  across the five splits is split stability, not five confirmations.

**Implementation decisions not stated above.** DriftIRT uses the probit residual, `q_delta`
0.01 and `delta_prior_var` 1 (the archived ablation setting). `alpha` is tuned for G1, G1f,
G2 and their logit variants as well as T1, T1c and T2. T1s uses T1's `alpha`; T4s shuffle
seeds 1 to 3 use T4's setting. The `rho` grid includes 1. Origins start at checkpoint 1.
Split sizes use the floor (173 questions give 43 tuning, 86 reservoir, 44 evaluation). BKT
does not forecast at h = 0, so a thin subclass uses its filtered state at the origin for
h = 0 and the unchanged model for h ≥ 1. Seed-averaged AUC is the mean of each subject's
slice AUCs. Results are written under `data/processed/transfer/results/` until the write-up.

## 12. Freeze record (2026-11-15)

Frozen on 2026-11-15, before any evaluation-pool question was scored and with no
final-evaluation file in existence. The last reviewed draft had SHA-256
`3f860310b9a72d8d9b8cc6d00d771e43bb1c4149a90a6bb039004b566e41c91e`. This frozen file differs
from it only by the status line at the top and this section; its own SHA-256 is recorded in
`data/processed/transfer/manifests/FREEZE.txt` and in every output of the analysis script.

Changes between the pre-freeze record of 2026-11-09 and the freeze, none of which alters the
design, the predictors, the grid or the selected settings: the analysis script now loads and
checks every evaluation horizon before reporting anything, so an incomplete run at h = 1 or
h = 5 cannot leave an h = 0 result labelled confirmatory; §4 states the reading for an
interval entirely above zero ("worse") separately from "no demonstrated difference"; the
transfer tests number 54. The development result tables are byte-identical before and after.

From this point the selected settings and the protocol are fixed. The evaluation is run once
with the two commands below, and the primary estimate and its interval are reported whatever
they show.

```
.venv/bin/python scripts/run_transfer.py --target-set evaluation --unlock-evaluation --include-test --seed 0 1 2 3 4 --budget 5 10 25 half --horizon 0 1 5 --from-tuning grid --blocks test --tag final
.venv/bin/python scripts/analyze_transfer.py --eval-tag final
```
