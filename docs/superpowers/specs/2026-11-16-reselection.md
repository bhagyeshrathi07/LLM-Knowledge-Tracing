# Re-selection with an earlier cutoff

Date: 2026-11-16, revision 1. Status: selection window and rules declared before any
score on the new window was computed. Owner: Ronak (Sprint 5 item, due 2026-11-11, late).

## 1. Problem

Every hyperparameter (`rho` of the bar, DriftIRT `q`, T-SKIRT `nu`/`tau`/`tau_a`, BKT
`kappa`/`rho`/anchor range) was chosen at horizon 1 on validation targets 56 to 74. Blocks
are assigned by target checkpoint. At h = 20 every test forecast originates at checkpoints
55 to 73, and at h = 5 the first four originate at 70 to 73. Tuning therefore used
observations later than those forecast origins. `docs/project-notes.md` §10 labels the
h = 5 and h = 20 results retrospective for this reason. h = 1 is not affected.

## 2. What this does

Re-choose every setting using only targets up to checkpoint 54, then score the test block
(targets 75 to 93) at h = 1, 5 and 20 with the re-chosen settings. With selection data
ending at 54 and the earliest test origin at 55 (h = 20), no selection observation is later
than any test forecast origin.

This removes the direct selection-window look-ahead. It does not make the test block
fresh (it was read on 2026-11-03 and 2026-11-06), and it does not undo the shaping of the
candidate grids on targets 56 to 74 (§5). Results here are labelled "earlier-cutoff
robustness check: selected on targets 36 to 54 from grids shaped on targets 56 to 74; test
block previously examined". (Label reworded after review on 2026-11-16; revision 1 said
"selected without look-ahead".)

## 3. Rules (fixed before running)

- **Data.** OLMo-2 7B, MMLU, as in §10. Walk-forward, minimum history 2.
- **Selection window (primary).** Horizon 1, targets 36 to 54: 19 targets, the same length
  as the validation block, ending at the cutoff. All models are fitted or filtered online
  at each origin, so a score at target t uses observations up to t − 1 as history and t as
  the label.
- **Selection window (sensitivity).** Horizon 1, all targets 2 to 54. Reported, not used.
- **Criterion.** Lowest log-loss over the window, slices weighted by item count
  (`evaluate.summarize`), as in every earlier selection. Ties: the setting chosen earlier.
- **Selection at h = 1 only, reused at h = 5 and 20**, as before. No per-horizon tuning.
- **Families and candidate sets.** The stored horizon-1 grids, unchanged:
  - Bar: `item_mean_ewma_r{0.5, 0.7, 0.8, 0.9, 0.95, 0.99}` (`models_ewma_grid_h1`).
  - DriftIRT: every `drift_irt_*` setting in `models_drift_grid_h1` (49).
  - T-SKIRT: every uncalibrated checkpoint-clock `tskirt_*` setting stored at h = 1
    (`models_mmlu_h1`, `models_mmlu_wide_h1`, `models_mmlu_recal_h1`,
    `models_mmlu_recal_a_h1`, `models_sweep_taua{0.25,0.5,1}_h1`).
  - BKT, skill anchor and BKT, Fluid anchor, separately: settings with `kappa` below the
    pin limit in `docs/results/bkt/models_bkt_grid_h1`, as in `analyze_bkt.select`.
- **Edge rule.** If a re-chosen setting lies on the edge of its grid in a tuned parameter,
  the grid is extended one step in that direction (same ratio as the neighbouring step) and
  the selection repeated, at most twice per parameter. Extensions are listed in the report.
- **Refits.** A family whose re-chosen setting equals the current one keeps its stored
  h = 5 and h = 20 files. A family whose setting changes is run at h = 5 and h = 20 with
  the new setting (h = 1 is in the grid).
- **Scoring.** Test block, h = 1, 5, 20: scores with subject-bootstrap SEs and paired
  differences model minus the re-chosen bar, log-loss and AUC, 95% intervals, identical
  slices (`align_slices`), as in `scripts/analyze_bar.py`.

## 4. Reporting

- A table of old and new setting per family, with window log-loss of both, primary and
  sensitivity windows.
- Test tables at h = 1, 5, 20 under the re-chosen settings, next to the §10 tables.
- h = 1: the §10 result (selection on 56 to 74) stays the headline; the re-chosen h = 1
  numbers are a sensitivity check of how much the earlier window costs.
- h = 5 and 20: the re-chosen numbers replace the retrospective ones.
- "Beats" only when the interval excludes zero; otherwise "no demonstrated difference".

## 5. Limitations known in advance

- The candidate sets were shaped using validation targets 56 to 74: BKT `kappa` values
  were added when the optimum sat on the grid edge, and the T-SKIRT sweeps were centred on
  `nu` 1. Selection within the sets is clean; the sets are not. The edge rule limits this
  in one direction only.
- Targets 36 to 54 are an earlier training regime than the test block, so the re-chosen
  settings may be worse on test than the current ones. That is the cost of a clean
  protocol and is reported, not corrected.
- The test block has been examined before. Intervals are unadjusted.
- One model and one benchmark.
- The DriftIRT ablation (§10) and the held-out transfer test (§11) are not re-selected
  here. The ablation is h = 1 only and unaffected; the transfer test has its own design.

## 6. Record of the run (2026-11-16)

Revision 1 of this document (SHA-256 beginning `7d549abf53b1008b`) was written before any
score on the new window was computed. Notes added afterwards, none changing a rule:

- Erratum: `models_drift_grid_h1` holds 48 DriftIRT settings, not 49 (the 49th predictor in
  the file is the item mean).
- Edge rule, how it was applied: an edge is counted only for parameters tuned on a numeric
  scale. The binary forecast switch (`forecast_var_scale` 0 or 1) and the Fluid anchor's
  ability pair are categorical and have no "next step".

- Edge extensions run, all at h = 1 (`data/processed/logs/reselect_*`):
  - DriftIRT, first pass: the choice on the stored grid was `q_theta` 0.01, prior variance
    0.5, both the smallest values in the grid. Added `q_theta` 0.002 and prior variance 0.25
    (the two one-step extensions and their combination, three new settings). `q_theta` 0.002
    with prior variance 0.5 was then best, prior variance now interior, `q_theta` again at
    the edge.
  - DriftIRT, second and last pass: added `q_theta` 0.0004. It is worse, so 0.002 is
    interior. 52 candidates in total.
  - BKT, Fluid anchor: `kappa` 1 was the smallest value of its grid {1, 5, 20, 100}. The
    grid is not evenly spaced (factors 5, 4, 5); the neighbouring step, 1 to 5, is a factor
    of 5, so the rule prescribes `kappa` 0.2. **Deviation, caught in
    review:** `kappa` 0.3 was run first by mistake (a value from the skill-anchor grid) and
    the setting was reported as unchanged. The prescribed 0.2 was then run and is better
    than `kappa` 1 on the window (0.3648 against 0.3674). Second and last pass, `kappa`
    0.04: worse (0.3696), so 0.2 is interior. 0.3 stays in the candidate set as an extra
    candidate (0.3683). 39 candidates in total. On this window 0.3 is worse than both of its
    neighbours (by 0.0035 against 0.2 and 0.0009 against 1), so the window curve is not
    smooth there; on the old validation block the three are in order.
- Result of the selection: the bar, T-SKIRT and the skill-anchored BKT are unchanged.
  DriftIRT changes from `q_theta` 0.01, prior variance 1 to `q_theta` 0.002, prior variance
  0.5 (window log-loss 0.3626 against 0.3630). The Fluid-anchored BKT changes from `kappa`
  1 to `kappa` 0.2. Both re-chosen settings would also have been chosen on the old
  validation block had they been in the grids then.
- Refits at h = 5 and 20: DriftIRT's re-chosen setting
  (`models_reselect_drift_best_h{5,20}.parquet`) and the Fluid-anchored BKT's
  (`models_reselect_bktF_best_h{5,20}.parquet`).
- Scoring: `scripts/analyze_reselection.py`, tables in `docs/results/reselection/`. For
  every predictor shared with `docs/results/bar/`, the point estimates and the paired
  differences with their intervals reproduce exactly. The standalone bootstrap SEs in the
  score tables do not: adding a predictor shifts the random draws used for the groups after
  it (for example the earlier DriftIRT setting's h = 1 log-loss SE is 0.0213 in the current
  table and 0.0218 there, and it was 0.0198 before the Fluid-anchored BKT row was added). No paired verdict depends on those SEs.

## 7. Result

An earlier-cutoff robustness check. Test block, model minus the bar on log-loss, 95%
interval. Settings selected on targets 36 to 54 from candidate sets shaped on targets 56 to
74; test block previously examined; intervals unadjusted.

| Model | h = 1 | h = 5 | h = 20 |
|---|---|---|---|
| DriftIRT, re-chosen (`q_theta` 0.002, prior variance 0.5) | −0.0116 [−0.0142, −0.0083] | −0.0106 [−0.0141, −0.0058] | −0.0087 [−0.0130, −0.0038] |
| DriftIRT, earlier setting (for comparison) | −0.0112 [−0.0140, −0.0077] | −0.0100 [−0.0140, −0.0044] | −0.0083 [−0.0131, −0.0026] |
| BKT, skill anchor (unchanged) | −0.0070 [−0.0126, +0.0023] | −0.0021 [−0.0085, +0.0081] | +0.0031 [−0.0020, +0.0112] |
| BKT, Fluid anchor, re-chosen (`kappa` 0.2) | −0.0082 [−0.0131, −0.0002] | −0.0035 [−0.0087, +0.0052] | +0.0022 [−0.0036, +0.0110] |
| BKT, Fluid anchor, earlier setting (`kappa` 1, for comparison) | −0.0002 [−0.0084, +0.0088] | +0.0004 [−0.0065, +0.0084] | +0.0007 [−0.0056, +0.0079] |
| T-SKIRT (unchanged) | +0.0579 [+0.0440, +0.0727] | +0.0560 [+0.0473, +0.0634] | +0.0816 [+0.0682, +0.0911] |

AUC against the bar: no demonstrated difference for DriftIRT at any horizon, nor for the
re-chosen Fluid-anchored BKT at any horizon (its earlier setting was worse at h = 1 and 5);
T-SKIRT worse at every horizon; BKT skill anchor worse at h = 20.

Reading. The tested earlier-cutoff selections preserve the qualitative conclusions for
DriftIRT (improves on the bar in log-loss at all three horizons, no demonstrated AUC
difference), for the skill-anchored BKT (no demonstrated log-loss difference) and for
T-SKIRT (loses). One reading changes: the re-chosen Fluid-anchored BKT is better than the
bar in log-loss at h = 1, by 0.0082 with an interval whose upper end is −0.0002, and shows
no demonstrated difference at h = 5 and 20. The candidate was added through the prescribed edge rule, which is
legitimate. The label is exploratory because the test block had been examined, the
comparisons are unadjusted and the interval only narrowly excludes zero (a 100,000-draw
bootstrap in review gave about [−0.0136, −0.0003], which shows numerical stability, not a
fresh confirmation). It is reported as an observation that the Fluid-anchor grid of §9
stopped one step short, not as a new headline; there is no demonstrated AUC advantage. Against its own earlier setting at h = 1 the re-chosen
Fluid-anchored BKT is better by 0.0080 [−0.0137, −0.0037] in log-loss and 0.0034 in AUC.

What this does and does not remove. It removes one thing: at h = 5 and 20, settings chosen
on a window containing observations later than the test forecast origins. It does not
remove the rest of the exposure: the candidate grids incorporate decisions made on targets
56 to 74, and the test block had been examined. The h = 5 and h = 20 rows here are
therefore an earlier-cutoff robustness check, not clean forecasts. Unchanged in status: the
h = 1 result of §10 stays the headline (§4); the rows for the earlier DriftIRT setting keep
their original caveat; the tokens-clock comparisons of §10 were not re-selected and keep
theirs.

Sensitivity window (targets 2 to 54, not used): it would choose `rho` 0.8 for the bar, a
faster DriftIRT (`q` 0.05, forecast variance on), BKT skill `kappa` 1, and for the
Fluid-anchored BKT `kappa` 1, the earlier setting, not the 0.2 chosen on the primary
window. The broader window's choice, `kappa` 1, shows no demonstrated improvement against the
fixed published `rho` 0.9 bar. That window also selects a different bar (`rho` 0.8), so
this does not describe a fully re-selected comparison; no test comparison was run under
the sensitivity window's settings as a set. T-SKIRT is the
only family whose choice is the same on all three windows. The 2 to 54 window is dominated
by early training, where accuracy moves quickly.

The comparison rows for the earlier DriftIRT setting and the earlier Fluid-anchored BKT
setting keep their original provenance: both were selected on targets 56 to 74.
