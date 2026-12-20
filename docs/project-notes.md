# Knowledge Tracing for LLMs — Project Notes

Working notes for the team. Covers what we are building, what prior work exists, the design problems we found, and the decisions made so far. Last updated 2026-12-04 (Section 13, six-model comparison). Section 14 holds the 2026-11-16 held-out-item/transfer evaluation and the rerun chance-adjusted forgetting results; it was numbered 10 on its branch and renumbered when merged on 2026-12-19.

**Status:** Decisions 1–5 adopted by the team on 2026-09-29 (Section 6); advisor sign-off on Decisions 1–2 still pending. Phase 1 data verified (Section 3). An independent review on 2026-09-30 corrected several empirical numbers, citations and method claims; see the dated corrections in Sections 3, 4 and 6 and `docs/workbook/Workbook1-review-2026-09-30.md`.

---

## 1. What we are building (plain-language version)

Large language models learn in stages. During training, developers save a snapshot of the model at many points along the way (often hundreds or thousands). Today, each snapshot is usually judged by a single score, like one exam grade. That score cannot tell you which specific skills the model has picked up, when it picked each one up, or whether it later lost some.

Educational software already solves this for human students. Tutoring apps use a technique called **knowledge tracing (KT)**. After every question a student answers, the app updates its estimate of how well the student knows each skill (fractions, algebra, etc.), uses that estimate to decide what to teach next, and notices when a student has forgotten something.

**Our project applies that same student-tracking method to AI models.** Each saved training snapshot is one "moment in time," and each test question is tagged with the skill it tests. The result is a per-skill progress report for the AI across its whole training: which skills appear first, which ones get forgotten, and which questions get easier or harder over time. We validate the tracker by asking it to predict how the *next* snapshot will do on questions it has not seen.

Per advisor feedback, the project also includes a **visualization tool** that lets a developer or researcher browse these per-skill progress reports. Target venue is **NeurIPS** (deadline historically mid-May; confirm 2027 dates).

### How knowledge tracing works (for those new to it)

Picture a math tutoring app. Each problem is tagged with a skill. The app keeps a hidden guess per skill: "60% chance this student has mastered adding fractions." After every answer, the guess moves up or down, but not all the way, because students sometimes guess right by luck or slip on something they know. The app checks its guesses by predicting the student's *next* answer before seeing it. Accurate predictions mean the mastery estimates are trustworthy.

Applied to an LLM, with a concrete example:

- **Observed:** on "adding fractions," checkpoint 1 got 5/10, checkpoint 2 got 7/10, checkpoint 3 got 6/10.
- **Hidden estimate:** mastery 48% → 69% → 71%. Smoothed, noise-adjusted. Not simply raw accuracy.
- **Prediction test:** before seeing checkpoint 3, the tracker predicted about 7/10. Actual was 6/10. Close enough; the tracker is working.

The mastery number differs from raw accuracy in three ways:

1. It smooths out noise (7/10 then 6/10 is probably not real forgetting).
2. It accounts for lucky guesses (25% chance on 4-option multiple choice) and careless slips.
3. It is tested by prediction, not just described. That is what makes it science rather than a chart.

---

## 2. Technical breakdown

**Data pipeline**
- Collect item-level correctness (right or wrong on each question) for every checkpoint.
- Phase 1: use already-published checkpoint responses from six open models (see Section 3).
- Phase 2: run OLMo-2 intermediate checkpoints ourselves on a skill-tagged math benchmark (MathCAMPS). This needs GPU time.
- Canonical table, as built by `src/llm_kt/ingest.py` (corrected 2026-10-27): `(model, checkpoint_idx, checkpoint_label, step, tokens_seen_b, benchmark, skill, item_id, correct)`, long format, one row per (model, checkpoint, item). `step` and `tokens_seen_b` are null where the source column names do not carry them.

**Models**
- Time step = training checkpoint. Each skill-tagged item = one noisy observation of mastery at that checkpoint.
- KT-family models with forgetting and temporal priors (see Decision 2).
- Baselines: static IRT per checkpoint, per-skill accuracy curves, threshold-based emergence.

**Evaluation (the paper's claims)**
- Next-checkpoint prediction: hold out checkpoint t+1, predict its responses, score with AUC and log-loss. Time-based split only.
- Item-difficulty invariance: does an item's difficulty stay stable across training or drift?
- Per-skill learning curves: emergence order, mastery timing, forgetting events.

**Visualization tool**
- Web app showing per-skill mastery over checkpoints with uncertainty; views for emergence order, forgetting events, difficulty drift; side-by-side model comparison.
- Likely stack: FastAPI backend serving fitted KT outputs, React frontend with charts. Built mainly in semester 2 once results exist.

---

## 3. The "six open models" (Phase 1 data)

Almost certainly the **Fluid Benchmarking** data release from AI2 (COLM 2025). Needs confirmation from the team that this is what the abstract meant.

| Model  | Size | Trained by | Id in our tables |
| ------ | ---- | ---------- | ---------------- |
| Amber  | 6.7B | LLM360     | `amber-7b`       |
| K2     | 65B  | LLM360     | `k2-65b`         |
| OLMo-1 | 7B   | AI2        | `olmo1-7b`       |
| OLMo-2 | 7B   | AI2        | `olmo2-7b`       |
| Pythia | 2.8B | EleutherAI | `pythia-3b`      |
| Pythia | 6.9B | EleutherAI | `pythia-7b`      |

Each has 46–94 pretraining checkpoints evaluated on six benchmarks: ARC-Challenge, GSM8K, HellaSwag, MMLU, TruthfulQA, WinoGrande. Data lives at `allenai/fluid-benchmarking` on HuggingFace.

Note that OLMo-2 7B is both one of the six and the Phase 2 target. Phase 2 differs by benchmark (MathCAMPS, skill-tagged), not by model.

### Data verification (done 2026-09-29)

Inspected the HuggingFace dataset directly. **Per-item, per-checkpoint correctness is present.** Phase 1 needs no GPU.

Files (16 total):

- `data/lm_eval_results/{model}.csv` — one per model. Rows = 28,659 items, columns = checkpoints, cells = correctness. This is the table we need.
- `data/irt_models/{benchmark}.csv` — fitted 2PL IRT parameters (`a` discrimination, `b` difficulty) per item. A free static-IRT baseline.
- `data/id_to_item_map.json` — question text and answer choices for every item id.
- `data/open_llm_leaderboard_results.json` — 102 final models, not checkpoints. Not needed for now.

Per model:

| Model     | Checkpoints | Column format (raw column names, kept as `checkpoint_label`)                              | Parsed                  |
| --------- | ----------- | ----------------------------------------------------------------------------------------- | ----------------------- |
| amber-7b  | 73          | `ckpt_000`, `ckpt_005`, … `ckpt_358` (LLM360 checkpoint index)                            | neither step nor tokens |
| k2-65b    | 46          | `ckpt_093`, `ckpt_099`, … `ckpt_360` (LLM360 checkpoint index)                            | neither step nor tokens |
| olmo1-7b  | 83          | `step0-tokens0B`, `step5000-tokens20B`, … `step650650-tokens2729B`                        | step and tokens         |
| olmo2-7b  | 94          | `stage1-step150-tokens1B`, `stage1-step5000-tokens21B`, … `stage1-step928646-tokens3896B` | step and tokens         |
| pythia-3b | 78          | `step0`, `step2`, `step8`, … `step143000`                                                 | step only               |
| pythia-7b | 78          | same as pythia-3b                                                                         | step only               |

(Column formats corrected 2026-10-27 against `fluid_responses.parquet`; the earlier table listed Amber, K2 and OLMo-1 as plain `step` columns.)

Total: 452 checkpoints × 28,659 items, about 13M cells, no missing correctness values. (Time metadata is incomplete: `step` is null for Amber and K2, `tokens_seen_b` is null for Amber, K2 and Pythia. The Fluid paper reports 467 checkpoints including 61 for K2; the release we inspected has 452 including 46 for K2. We report the release figures.)

Items per benchmark:

| Benchmark     | Items  | Phase 1 treatment           |
| ------------- | ------ | --------------------------- |
| ARC-Challenge | 1,172  | one skill                   |
| GSM8K         | 1,319  | one skill                   |
| HellaSwag     | 10,042 | one skill                   |
| MMLU          | 14,042 | 57 subjects, one skill each |
| TruthfulQA    | 817    | dropped (continuous scores) |
| WinoGrande    | 1,267  | one skill                   |
| Total         | 28,659 | 27,842 kept                 |

MMLU item ids embed the subject (e.g. `mmlu_abstract_algebra_0`). All 57 subjects present. Subjects are unbalanced: `professional_law` 1,534 items, `moral_scenarios` 895, smallest around 100.

Caveats:

1. **TruthfulQA is not binary.** Cells are continuous probabilities (mc2 metric). Every other benchmark is strictly 0/1. Drop it for Phase 1.
2. **GSM8K is near floor for most models.** Mean correctness: Pythia ~1%, Amber 2%, OLMo-1 8%, OLMo-2 13%, K2 36%. Little learning-curve signal except for K2.
3. OLMo-2 checkpoints are stage-1 pretraining only (ends at 3.9T tokens). Stage-2 annealing checkpoints are not included. Fine for Phase 1.

Local setup: `.venv/` at repo root with `huggingface_hub`, `datasets`, `pandas`, `pyarrow`. Data caches to `~/.cache/huggingface/`, not the repo.

---

## 4. Prior work (literature review, ~25 searches, 2026-09-22)

**Bottom line:** no prior work does exactly what the abstract proposes. The core claim ("no existing method maintains a per-skill knowledge state for an LLM, updated after each response and validated by predicting its next response") holds. But the abstract's sentence "skill emergence order, forgetting, and shifts in item difficulty go unmeasured" is too strong: these have been *described* (accuracy charts, thresholds, counting) but not *modeled* (a latent state that makes testable predictions).

### Closest work, ranked by overlap

1. **Mishra, Poesia & Goodman, "From Next-Token to Mathematics" (COLM 2025)** — closest overlap. Introduces MathCAMPS: math problems tagged with 44 Common Core standards. Tested Pythia, OLMo, Amber checkpoints; found skills emerge in roughly school-curriculum order; looked at which skills improve or degrade under instruction tuning. Only plots per-skill accuracy. No latent mastery state, no forgetting model, no next-checkpoint prediction. **This is the baseline our Phase 2 must beat, and MathCAMPS is likely our Phase 2 dataset.**

2. **Liu et al. (Neubig group), "The Implicit Curriculum Hypothesis" (April 2026)** — tracked 91 tasks across 9 models (OLMo-2, OLMo-3, Pythia, LLM360). Emergence order stable across models; composite skills emerge after components. Uses accuracy threshold, not latent state. No forgetting, no standard benchmarks. Directly contradicts our "emergence order goes unmeasured" claim.

3. **Fluid Benchmarking, AI2 (COLM 2025)** — fits IRT and adaptively selects items over ~450+ checkpoints of the six models above. IRT is static: one fixed difficulty per item, each checkpoint scored separately, no skill tags, no forgetting. Our natural baseline. Also observed that the most informative items change over training, which supports our difficulty-drift hypothesis.

4. **Harmon et al., "Mapping Post-Training Forgetting at Scale" (Oct 2025)** — counts item-level 1→0 transitions (forgetting) and 0→1 (backward transfer) across ~100 subdomains. Simple counting, no latent learner model, post-training only. Weakens our "forgetting goes unmeasured" claim.

5. **Item Response Scaling Laws (June 2026)** — IRT over 6,612 checkpoints and 37,682 questions to forecast performance vs scale. No skill tags, no sequential state.

### Related but not competing

- **Hu, Chen, Saphra & Cho, "Latent State Models of Training Dynamics" (TMLR 2023)** — fits an HMM (same family as BKT) to aggregate training metrics like loss. Not per skill or per item. Good methodological precedent to cite.
- **"Exploring Forgetting in LLM Pre-Training" (ACL 2025)** — forgetting of individual facts/entities, not skills.
- **Cognitive diagnosis for LLMs (FinCDM 2025; medical CDM, Sci. Reports 2026)** — per-skill profile of a single frozen model. No time dimension.
- **"Fast and Accurate Probing of In-Training LLMs" (April 2026)** — predicts later-checkpoint performance from internals, per task not per item. Another baseline for "predict the next checkpoint."
- **LLM-for-KT papers (LLM-KT, NTKT, CLST, LLMKT for dialogues)** — use an LLM to trace *human* students. Reverse direction from ours. Must state the distinction early in the paper so reviewers do not confuse them.
- **"DKT is an implicit dynamic multidimensional IRT" (2023)** — theory connecting the two model families we will use. Cite.
- **Visualization** — nothing found that shows per-skill mastery across training checkpoints. Existing tools are training dashboards or model comparators. This piece appears open.

### Implications for the abstract

- Keep the core novelty claim.
- Rephrase "go unmeasured" to "have been described but not modeled."
- Name baselines up front: static IRT (Fluid), per-skill accuracy curves (MathCAMPS), threshold emergence (Implicit Curriculum).
- Re-check arXiv and OpenReview before submission; this area moved fast in 2025–26.

### Deep literature review (2026-09-30)

A five-priority review by research agents is in `docs/lit-review-2026-09-30.md`, spot-verified against primary sources with four minor corrections applied. Headline consequences for this project:

1. **Core claim survives.** No prior work fits a sequential latent learner model to an LLM's checkpoint responses, validates it on held-out later checkpoints, or tests item-parameter drift within one model's training run.
2. **Item Response Scaling Laws (arXiv 2606.07616) already fits static IRT to 6,612 pretraining checkpoints.** It estimates each checkpoint's ability independently and fits a monotone scaling law through the estimates (the estimates themselves are not constrained). Our framing must say: they fit static per-checkpoint IRT with frozen items; we add the sequential state, test the invariance they assume, and validate forward in time at the item level. Forgetting is not something their scaling law represents.
3. **Per-item difficulty drift is probably below detectability at our data density.** A first-order application of the SLC bound gives δ_min ≈ 2.26 logits per item per checkpoint, but that bound assumes independent observations; a project-specific simulation-based power analysis is required before any claim. Plan to test at bank level or in early/mid/late thirds, and target discrimination, which prior evidence says is the parameter that drifts. (Corrected 2026-09-30.)
4. **MMLU subjects share most of their variance.** STEM and non-STEM abilities correlate at ρ = 0.965 across 1,000 final models (arXiv 2609.09372); the paper concludes they are nevertheless distinguishable. Measure inter-subject trajectory correlation early; if subjects separate across checkpoints where they barely do across final models, that is the headline. This is a question to test, not an assumption either way.
5. **Model choice updated.** Primary temporal-IRT model: a Kalman-filter dynamic IRT *inspired by* Martin-Quinn / `emIRT::dynIRT`. **Correction 2026-09-30:** dynIRT assigns each item to one session (`bill.session`), so sharing item parameters across checkpoints needs a real adaptation or a custom implementation, not a two-line patch; its manual also says its variational variances are "far too small and generally unusable," so uncertainty needs a separate procedure (bootstrap or MCMC refit). Martin-Quinn's data had changing cases per term, not a shared item bank. BKT via pyBKT: its internal format allows several observations per step, but the E-step multiplies raw emissions before normalising, which underflows for batches of hundreds of items, so a log-space implementation is required; with one guess/slip pair per skill BKT's within-skill AUC is 0.50 by construction, so it needs per-item emissions to compete on AUC. T-SKIRT (~50 lines; probit link, so Fluid's logistic 2PL parameters need conversion) as the first thing to run. VTIRT not adopted (one item per step). DAS3H added as a sixth trivial baseline.
6. **Forgetting prior.** Chang et al. (NeurIPS 2024) show pretraining forgetting of injected facts follows a power law, so a constant BKT forget rate is misspecified; use a gap-scaled forget rate or let dynIRT's random walk absorb it.
7. **More data exists.** `allenai/DataDecide-eval-instances` (ODC-BY, ~150k checkpoints, 122.9 GB, MMLU near chance at ≤1B) and `KaiserWhoLearns/ElementalTask` (MIT, per-item results for Amber, OLMo-2, Pythia-6.9B on 91 skill-structured tasks). Both are Phase 2 options that need no GPU.
8. **Statistics.** Cluster standard errors by subject; run the McNemar flip-rate test (arXiv 2602.10144) on the forgetting list before claiming forgetting; run a parametric-recovery simulation over 6 autocorrelated trajectories rather than arguing from 452 checkpoints.

New papers to add to the related-work list: Signal and Noise (2508.13144), Hidden Measurement Error (2604.11581), MMLU Psychometric Audit (2609.09372), Training on the Test Task (2407.07890), Factual Knowledge Acquisition (2406.11813), DeepTracker (1808.08531), Martin and Quinn 2002 / Imai et al. 2016, SLC (2606.14123), DataDecide.

### Sources

- [From Next-Token to Mathematics (arXiv 2407.00900)](https://arxiv.org/abs/2407.00900)
- [AI2: Watching an LLM learn math skills](https://allenai.org/blog/llm-math-skills)
- [Implicit Curriculum Hypothesis (arXiv 2604.08510)](https://arxiv.org/html/2604.08510)
- [Fluid Language Model Benchmarking (arXiv 2509.11106)](https://arxiv.org/html/2509.11106)
- [allenai/fluid-benchmarking GitHub](https://github.com/allenai/fluid-benchmarking)
- [Mapping Post-Training Forgetting (arXiv 2510.17776)](https://arxiv.org/abs/2510.17776)
- [Item Response Scaling Laws (arXiv 2606.07616)](https://arxiv.org/abs/2606.07616)
- [Latent State Models of Training Dynamics (arXiv 2308.09543)](https://arxiv.org/abs/2308.09543)
- [Exploring Forgetting in LLM Pre-Training (arXiv 2410.17018)](https://arxiv.org/abs/2410.17018)
- [FinCDM (arXiv 2508.13491)](https://arxiv.org/abs/2508.13491)
- [Fine-grained LLM evaluation in medicine via CDM (Sci. Reports)](https://www.nature.com/articles/s41598-026-36627-7)
- [Item Response Theory for AI Safety (arXiv 2608.05086)](https://arxiv.org/html/2608.05086v1)
- [Probing In-Training LLMs (arXiv 2604.01025)](https://arxiv.org/abs/2604.01025)
- [DKT is an implicit dynamic multidimensional IRT (arXiv 2309.12334)](https://arxiv.org/pdf/2309.12334)
- [LLM-KT (arXiv 2502.02945)](https://arxiv.org/abs/2502.02945)
- [Next Token Knowledge Tracing (arXiv 2511.02599)](https://arxiv.org/pdf/2511.02599)
- [Exploring KT in Tutor-Student Dialogues (arXiv 2409.16490)](https://arxiv.org/pdf/2409.16490)
- [CogLM (NAACL 2025)](https://aclanthology.org/2025.naacl-long.4/)
- [Skill-it! (NeurIPS 2023)](https://arxiv.org/abs/2307.14430)

---

## 5. Two design problems found

Both surfaced when comparing the abstract against the literature. Both must be resolved before writing code.

### Problem 1: KT assumes learning happens from practice. Here it does not.

**Plain version.** In a tutoring app, answering a problem *is* how the student learns; the test and the lesson are the same thing. For an LLM they are separate. The model learns by reading training data. At certain points someone pauses training, saves a snapshot, and runs a test. The model learns nothing from the test; it is a thermometer reading. All actual learning happened *between* snapshots.

So the abstract's phrase "each skill-tagged benchmark item as a practice opportunity" describes the test as if it were the lesson. The fix: mastery changes *between checkpoints*, and at each checkpoint we get a batch of test questions telling us where mastery currently sits. The math stays close to standard KT (there are existing variants built for "batch of observations at each time point"). Only the abstract sentence and the specific model variant change.

**Technical version.** Time step = checkpoint. Mastery transition happens once per step. All items at a checkpoint are simultaneous, conditionally independent noisy observations of the skill state. This is closer to temporal IRT (VTIRT, dynamic GP-IRT) or BKT with one transition per checkpoint and batched emissions.

### Problem 2: KT models train across thousands of students. We have six.

**Plain version.** KT tools were built for platforms with thousands of students. The neural-network variants learn their patterns by looking across all of them. Each AI model is one "student" for us, and we have six. A neural network trained on six examples will memorize them and be useless.

**Options.** (a) Treat each (model, benchmark) pair as a pseudo-learner. (b) Use the simpler per-skill models (BKT, temporal IRT) that fit one small model per skill and do not need a crowd. (c) Get more models: Pythia has 16 models at 8 sizes with 154 checkpoints each; OLMo-3 also releases checkpoints.

---

## 6. Decisions

### Decision 1: What is a "time step"? — DECIDED: Option B

**Option A — per item (abstract as written).** Every benchmark question is a step; mastery updates after each.
- Pro: matches standard KT exactly; off-the-shelf libraries (pyBKT, pyKT) work unchanged.
- Pro: easier to explain to KT reviewers.
- Con: conceptually wrong. The model does not learn from test items. Reviewers who know LLM training will flag it.
- Con: item order within a checkpoint is arbitrary, so the model learns a fake sequence.

**Option B — per checkpoint, batched observations.** Step = checkpoint. Mastery transitions once per step. All items at that checkpoint are simultaneous noisy readings.
- Pro: correct framing. Defensible in the paper.
- Pro: naturally handles uneven checkpoint spacing (tokens seen between steps becomes a feature).
- Con: off-the-shelf KT libraries do not support this directly. Custom HMM or temporal IRT code needed.
- Con: fewer time steps per learner (60–90 instead of hundreds of thousands).

**Agreed: Option B.** Cost is engineering; gain is correctness. Correctness is what gets NeurIPS acceptance. The abstract sentence about "practice opportunity" must be reworded.

### Decision 2: Which model family? — DECIDED: A + B, C as ablation

**Option A — BKT-style (per-skill hidden Markov model).**
- Pro: works with few learners; one small model per skill.
- Pro: interpretable: explicit learn rate, forget rate, guess, slip per skill. Those *are* the paper's findings.
- Pro: binary mastery state with probability; easy to visualize.
- Con: binary mastered/not is coarse for gradual skill growth.
- Con: no item difficulty; every item in a skill treated the same.

**Option B — temporal IRT (ability drifts over time, items have difficulty).**
- Pro: continuous ability per skill; item difficulty built in. Directly enables the "item difficulty invariance" test from the abstract.
- Pro: Fluid Benchmarking already fit static IRT on the same data. Natural extension, clear baseline.
- Con: more math; needs Bayesian inference (Stan/NumPyro or variational). Slower to build.
- Con: forgetting must be added explicitly; not native.

**Option C — deep KT (DKT, AKT, SAINT).**
- Pro: strongest predictive accuracy on human KT benchmarks.
- Pro: pyKT provides implementations.
- Con: needs thousands of learners. We have 6–20. Will overfit.
- Con: black box; per-skill learn/forget parameters not readable out.

**Agreed: A and B as primary models, C as ablation only.** A gives the interpretable forgetting story; B gives the difficulty story. The paper needs both. C shows we tried and explains why it fails with few learners, which is itself a finding.

### Decision 3: Phase 1 data source — ADOPTED 2026-09-29: Option A (data verified)

**Option A — Fluid Benchmarking release only.**
- Pro: free, immediate. 6 models × 6 benchmarks × 46–94 checkpoints. **Verified 2026-09-29: per-item, per-checkpoint correctness is included** (see Section 3).
- Pro: includes fitted static IRT parameters per item, which is a baseline for free.
- Con: 6 learners is thin.
- Con: TruthfulQA is non-binary and must be dropped; GSM8K is near floor for most models.

**Option B — run our own evals on the Pythia suite (16 models at 8 sizes × 154 checkpoints).**
- Pro: up to 16 learners, uniform checkpoint spacing, identical data order across sizes. Clean for cross-model comparison.
- Con: GPU cost. Weeks of compute unless subsetted hard.
- Con: delays first results to December or later.

**Proposed: Option A for Phase 1. No GPU needed.** Option B stays as an optional semester 2 expansion if more learners are needed. Needs team sign-off.

### Decision 4: Skill tags for Phase 1 — ADOPTED 2026-09-29: Option A

**Option A — MMLU subjects (57 subjects).**
- Pro: tags exist in the item ids; parsing is one regex. Zero labeling work. Confirmed present in the data.
- Pro: widely understood taxonomy.
- Con: subjects are topics ("high school chemistry"), not skills. In the paper, call them "knowledge components," KT's own term, which covers both.
- Con: unbalanced. Small subjects (~100 items) will give noisy mastery estimates. Mitigate by reporting uncertainty and by adding a rollup into MMLU's 4 standard categories (STEM, humanities, social sciences, other) as a coarse backup.
- Con: only covers MMLU.

**Option B — LLM auto-tag all items with skills.**
- Pro: `id_to_item_map.json` has the full text of all 28,659 items, so tagging is feasible offline.
- Pro: finer granularity, covers other benchmarks.
- Con: tags unvalidated. Reviewers will ask how we know they are right. Needs a human-labeled sample (~200 items) with reported agreement.
- Con: adds 2–3 weeks. HellaSwag and WinoGrande test commonsense and have no clean skill decomposition anyway.

**Option C — skip Phase 1 skills; go straight to MathCAMPS (44 Common Core standards).**
- Pro: cleanest skill taxonomy available. Already used by the COLM 2025 paper, so results are comparable.
- Con: only OLMo-2 (and Pythia if we run it). Requires our own GPU evals. No free data.

**Proposed: Option A for semester 1.** Use all 57 MMLU subjects as skills plus the 4-category rollup. Treat ARC-Challenge, GSM8K, HellaSwag and WinoGrande as single-skill benchmarks (one "skill" each) so they still feed the model and the difficulty-drift analysis. Drop TruthfulQA. Option C in semester 2. Option B only for ARC-Challenge, only if time allows. Needs team sign-off.

### Decision 5: Pseudo-learners? — ADOPTED 2026-09-29: Option (iii), ablation only

Context: the primary models (BKT, temporal IRT) fit per skill. For a skill like "high_school_chemistry" there are 6 sequences (one per model) of 46–94 checkpoints each. That is enough for models with 4–5 parameters per skill. Deep KT needs many more sequences.

**(i) No pseudo-learners.** 6 sequences. Deep KT unusable; skip it.
- Pro: honest, simple.
- Con: paper lacks the "we tried the modern method" ablation reviewers expect.

**(ii) (model, benchmark) pseudo-learners.** 6 × 5 = 30 sequences.
- Con: still too few for deep KT. Same independence problem. Little gained.

**(iii) (model, MMLU-subject) pseudo-learners.** 6 × 57 = 342 sequences of length 46–94, each step carrying ~100–1,500 item observations.
- Pro: enough to train a small DKT without immediate collapse. Makes the ablation meaningful.
- Con: sequences from the same model are correlated. Train/test split must be **leave-one-model-out**, never a random split over sequences, or leakage inflates results.
- Con: still far below human-KT scale (thousands of students). Expect deep KT to lose to BKT. That is itself a finding.

**Proposed: (iii), ablation only, leave-one-model-out split, clearly labeled.** Never for headline numbers. Headline numbers come from BKT and temporal IRT fit per skill on the real 6 learners. Needs team sign-off.

### Decision 6: Which benchmarks feed the learner models? — ADOPTED 2026-10-27: MMLU only for headline results

Context: the Fluid release carries five binary benchmarks (ARC-Challenge, GSM8K, HellaSwag, MMLU, WinoGrande). Only MMLU has skill labels (57 subjects). The advisor suggested not including HellaSwag and WinoGrande, because no specific skill can be assigned to their questions. All learner-model runs to date (`scripts/run_models.py --benchmarks mmlu`) have already been MMLU only; this decision makes that the rule rather than a convenience.

**(i) All five benchmarks, one skill per non-MMLU benchmark.**
- Pro: more data; a single run covers everything.
- Con: a per-skill model on a benchmark with one skill reduces to one ability number plus per-item offsets, which is a benchmark score with extra steps, not knowledge tracing. Dilutes the claim and invites the question "what did KT add here?".
- Con: ARC-Challenge also has no official skill tags; GSM8K is near floor for most models (§3), so there is little to trace.

**(ii) MMLU only for learner models and headline results; other benchmarks retained in the data table for three narrow roles.**
- Role 1, baseline ladder: the per-benchmark item gap (global vs skill vs item mean) is a finding about where predictability lives, not a KT-model result. Keep the one table (`scripts/analyze_ladder.py`).
- Role 2, held-out transfer targets: the advisor's 2026-10-19 suggestion is to fit per-skill trajectories on one dataset and test whether they predict the same checkpoints' performance on another. HellaSwag and WinoGrande are useful here precisely because they sit outside the fitted skill set.
- Role 3, single-skill controls: a DriftIRT or T-SKIRT run on one skill-less benchmark shows how much of a gain comes from recency alone, since the skill term is inert. Appendix material.
- Pro: headline claim stays "per-skill mastery with uncertainty"; MMLU already strains skill quality (subjects are topics, §4 item 4), so adding skill-less benchmarks would worsen that.
- Con: Phase 1 headline results rest on one benchmark and its subject labels. Phase 2 on MathCAMPS (real Common Core skill tags) is the fix.

**(iii) Drop the non-MMLU benchmarks from the processed table.**
- Con: kills Roles 1–3 and forces a re-ingest later; keeping 12.6M rows costs nothing.

**Adopted: (ii).** Filter at the experiment level (the `--benchmarks` flag), never in `ingest.py` or the processed Parquet. Every write-up labels model results as "OLMo-2, MMLU" (or whichever model/benchmark slice) and keeps ARC, GSM8K, HellaSwag and WinoGrande to the ladder table, transfer tests and controls.

---

## 7. Next steps

### Immediate (weeks 5–8, through ~Oct 20)

1. ~~Revise the abstract.~~ Done: `docs/abstract-v2.md` (advisor's last-paragraph fix; "goes unmeasured" softened to "described but not modeled"; "practice opportunity" framing removed per Decision 1).
2. ~~Data feasibility spike.~~ Done 2026-09-29. Fluid data has per-item correctness. See Section 3.
3. ~~Team sign-off on Decisions 3–5~~ (Decisions 1–5 adopted by the team 2026-09-29); **advisor sign-off on Decisions 1–2 still to be recorded.**
4. **Compute plan (Phase 2 only).** OLMo-2 7B has ~900 checkpoints; pick ~50–100 log-spaced. MathCAMPS is generation-based eval. Estimate GPU-hours; source access (SJSU HPC, Colab Pro, Lambda/RunPod). Get a quote before the semester 1 report. No GPU needed for Phase 1.
5. **Related-work section.** Expand Section 4 into a formal write-up for the 295A report.
6. ~~Repo and schema.~~ Done (commit `5a4abcd`, 2026-09-30): `scripts/ingest_fluid.py` converts the six Fluid CSVs into `data/processed/fluid_responses.parquet` per Section 2 (long format: one row per model × checkpoint × item, `step` and `tokens_seen_b` parsed from column names where available, `skill` parsed from MMLU item ids, TruthfulQA dropped). Everything downstream reads it.
7. **Split work across three tracks:** data/infra; modeling; visualization + writing. Weekly advisor meeting at a fixed slot.

### Rest of semester 1 (weeks 9–15, ~Oct 20–Dec 12)

- Baselines: static 2PL IRT per checkpoint (Fluid), per-skill accuracy curves (MathCAMPS-style), threshold emergence (Implicit Curriculum).
- First KT model: BKT with forgetting, one transition per checkpoint, batched observations. pyBKT as a starting point; likely need a custom HMM. **Done 2026-10-27 as a custom log-space HMM with per-item emissions; see §9.**
- Eval harness: hold out checkpoint t+1, predict item responses, AUC + log-loss. Compare against a "copy last checkpoint" baseline, which will be hard to beat since adjacent checkpoints are near-identical; widen checkpoint gaps if so.
- First result on Fluid data with MMLU subjects: one figure, per-subject mastery curve with uncertainty for one model. Centerpiece of the 295A presentation.
- 295A deliverables: report (abstract, related work, method, preliminary results, 295B plan) and presentation.

### Semester 2 (Jan–May)

- Jan–Feb: OLMo-2 × MathCAMPS eval run. Deep KT (DKT/AKT via pyKT) as ablation.
- Feb–Mar: analyses: item-difficulty invariance (IRT per checkpoint window, drift test), per-skill learning curves, forgetting events, emergence order vs Common Core order.
- Mar–Apr: visualization dashboard (FastAPI + React).
- Apr: paper draft, internal review, arXiv preprint.
- May: NeurIPS submission, 295B report, defense.

### Biggest risks, in order

1. ~~Fluid data lacks per-item correctness.~~ Resolved: it is present.
2. Next-checkpoint prediction is trivially easy because adjacent checkpoints are near-identical. Mitigate with wider gaps and a copy-last baseline.
3. Skill tags limited to MMLU in Phase 1; small subjects give noisy estimates. Acceptable; state it and use the 4-category rollup.
4. GPU access for OLMo-2 (Phase 2). Secure before December.

---

## 8. Future work (not this semester)

### Knowledge tracing on chain-of-thought responses

Raised by the advisor on 2026-10-19 (`meetings/2026-10-19-advisor.md`) as a later direction. Recorded here so it is not lost; nothing in the semester-1 or semester-2 plan depends on it.

**The idea.** Same knowledge-tracing machinery, different clock. In the current project the learner is a model observed across training checkpoints. Here the learner is one fixed model observed across the turns of a single conversation, and the chain-of-thought it writes at each turn is the evidence. The quantity being traced is whether the model's working state is still grounded in the facts in play or has started to drift, and the question is what changes over a conversation that precedes a hallucination.

|              | Current project                                 | Chain-of-thought variant                                                                    |
| ------------ | ----------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Learner      | One model across training                       | One model across one conversation                                                           |
| Time step    | Training checkpoint                             | Conversation turn, or a step inside a long reasoning chain                                  |
| Observation  | Right or wrong on a skill-tagged benchmark item | Each factual claim in the chain, labeled correct or hallucinated                            |
| Hidden state | Per-skill mastery                               | Per-topic grounding (how far the model can still be trusted on that topic)                  |
| Validation   | Predict the next checkpoint's answers           | Predict whether the next step hallucinates, before seeing it                                |
| Covariates   | Tokens seen between checkpoints                 | Context length, an earlier wrong premise accepted, an unanswerable question, a topic switch |

**Why it fits.** Decisions 1 and 2 carry over unchanged: the time step is a point at which a batch of observations is taken (all claims in one turn), the state transitions between those points, and small interpretable models (BKT-style or temporal IRT) are the primary tools because there are few "students". The next-step prediction test is the same validation we use now.

**Data it would need.** Multi-turn conversations with (a) the model's full reasoning trace at every turn and (b) a correct / hallucinated label on each claim, plus the covariates above. Pieces of this exist separately; to our knowledge none combines all three, so a usable dataset would probably have to be assembled or labeled by us. Candidate ingredients, all to be verified before use:

- *Traces.* Open reasoning models publish their chains of thought (for example DeepSeek-R1 and OLMo-3 Think), so traces can be generated on any prompt set at the cost of inference.
- *Hallucination labels.* Existing benchmarks are mostly single-turn: TruthfulQA, HaluEval, FELM, FActScore (claim-level factuality for long-form answers), RAGTruth (grounding against retrieved context). HalluDial labels hallucination in dialogue but, as far as we know, without reasoning traces.
- *Claim labeling at scale.* Would need an automatic judge (an LLM checking each claim against a reference or retrieved evidence) with a human-labeled sample to report agreement, as planned for Option B of Decision 4.

**Open questions.** What counts as a "skill" or topic in free conversation (hand-tagged domains, clustered claims, or the retrieval source); whether a step-level clock inside one long chain is too fine to carry a state; and how to separate hallucination caused by the conversation's history from hallucination the model would have produced on the first turn anyway.

**Status.** Future work only. Revisit after the Phase 2 go/no-go (2026-12-12) if semester 2 has room.

---

## 9. BKT: design, why, results (2026-10-27)

Action item from the 2026-10-19 advisor meeting: "log-space BKT with forgetting and per-item emissions, scored against the item-mean bar." Code: `src/llm_kt/bkt.py` (26 tests in `tests/test_bkt.py`), `scripts/run_models.py --predictors bkt`, `scripts/analyze_bkt.py`. Design document: `docs/superpowers/specs/2026-10-27-bkt-design.md`; implementation plan: `docs/superpowers/plans/2026-10-27-bkt.md`. Every table below is also stored as a CSV under `docs/results/bkt/`, with the console report in `docs/results/bkt/analysis.txt`. One command, `python scripts/analyze_bkt.py --mastery`, regenerates every table and all four figures (`docs/figures/bkt_validation_grid.png`, `bkt_horizons.png`, `bkt_mastery_olmo2-7b.png`, `bkt_mastery_olmo2-7b_k1e+06_r1.png`) from the stored result parquets; `--replot-mastery` redraws the two mastery figures from the stored CSVs in seconds.

### What BKT is here

Bayesian Knowledge Tracing is the second model family adopted in Decision 2. For each MMLU subject the model has a hidden state with two values, *not learned* and *learned*. The state can switch once per checkpoint: up with probability `learn`, down with probability `forget`. At each checkpoint every question in the subject is one noisy reading of that state: a learned subject answers question `i` correctly with probability `1 - slip_i`, an unlearned one with probability `guess_i`. The readings at one checkpoint are combined by adding their log-probabilities, so a subject with 1,500 questions gives one very sharp reading per checkpoint instead of 1,500 practice opportunities. That is Decision 1 applied to BKT: the model learns between checkpoints, and the test is a thermometer.

To predict `h` checkpoints ahead, the filtered state at the last seen checkpoint is pushed through the transition `h` times, which pulls it toward its long-run value, and the prediction for question `i` is `P(learned) (1 - slip_i) + P(not learned) guess_i`. There is no separate forecast-uncertainty knob; longer horizons get softer on their own.

### The four design choices and why

- **Log space, own implementation.** pyBKT multiplies raw emission probabilities before normalising. With 100 to 1,534 items per checkpoint the product underflows to zero, so pyBKT cannot be used on batched checkpoints. We run forward-backward on log-probabilities with `logsumexp`; tests check the recursion against brute-force enumeration and a 2,000-item checkpoint for underflow.
- **Forgetting.** A forget rate is native to BKT and is what lets the state go down. The item mean never forgets. The forgetting analysis (§5.6 of the briefing) is the paper's story, so the learner model must be able to express it.
- **Per-item guess and slip.** With one guess/slip pair per subject, every question in the subject gets the same probability at a checkpoint, and within-subject AUC is 0.50 by construction. The baseline ladder says per-question information is what matters, so each question gets its own guess and slip. We still run the per-subject version as a limit to show the gap.
- **Shrinkage with recency, two anchors.** 14,042 questions times two parameters, each seen at most 94 times, overfit if left free and trade off against the state. Each question's guess and slip start at an anchor and move away only as evidence accumulates, with pseudo-count `kappa`. Recent checkpoints can count more through `rho^(age)`. Anchor `skill`: the subject's own shared guess/slip, learned by EM. Anchor `fluid`: the guess and slip implied by Fluid's published 2PL parameters at two global ability levels, the "borrowed parameters" variant.

Fitting is MAP-EM per subject at every origin of the walk-forward harness, warm-started from the previous origin. The skill-level rates get a weak pseudo-count prior so a two-checkpoint history cannot push a rate to exactly 0 or 1. The item-level update with `rho < 1` is a forgetting-factor approximation, not exact EM. `kappa` at or above 1e5 pins every question to its anchor exactly, which is how the per-subject limit is produced; this guarantees the ties that give AUC 0.50 rather than leaving them to floating-point luck.

### The grid and the selection rule

Everything is OLMo-2 on MMLU (Decision 6: learner models on MMLU only), horizon 1, walk-forward with at least two checkpoints of history. The grid is `kappa` in {0.03, 0.1, 0.3, 1, 5, 20, 100, 1e6} by `rho` in {1.0, 0.9, 0.7} for the skill anchor, and `kappa` in {1, 5, 20, 100, 1e6} by the same `rho` by `(theta_lo, theta_hi)` in {(-1, 1), (-2, 1), (-1, 2)} for the Fluid anchor. The `kappa` values 0.3, 0.1 and then 0.03 were added after each pass put the optimum at the grid's lower edge; 0.03 is worse than 0.1, so the optimum is interior. The best skill-anchored and best Fluid-anchored setting are chosen by validation log-loss (checkpoints 56 to 74) and only then scored on the test block (75 to 93) and at horizons 5 and 20. Test numbers are reported, never ranked.

The grid took one evening on a laptop: about 10 minutes per setting at horizon 1 (61 BKT settings in eight parallel chunks of `run_models.py`, concatenated into `models_bkt_grid_h1.parquet`), 70 minutes per setting at horizon 20. The horizon 5 and 20 files (`models_bkt_best_h{5,20}.parquet`) are the concatenation of three tagged runs: the two skill-anchored settings with the baselines, then the Fluid setting. The README has the commands.

### Results at horizon 1 (OLMo-2, MMLU)

Validation-block ranking, the one used to choose. Full table: `docs/results/bkt/validation_table.csv` (64 rows: 61 BKT settings, item mean, skill mean, the control).

| Setting                                         | Val log-loss | Val AUC |
| ----------------------------------------------- | ------------ | ------- |
| BKT, skill anchor, `kappa` 0.1, `rho` 0.9       | 0.326        | 0.925   |
| BKT, skill anchor, `kappa` 0.3, `rho` 0.9       | 0.326        | 0.925   |
| BKT, Fluid anchor (−2, 1), `kappa` 1, `rho` 0.9 | 0.331        | 0.923   |
| Recency-weighted item mean, `rho` 0.9           | 0.332        | 0.927   |
| BKT, skill anchor, `kappa` 1, `rho` 0.9         | 0.351        | 0.925   |
| BKT, skill anchor, `kappa` 0.1, `rho` 1         | 0.375        | 0.910   |
| Item mean (the bar)                             | 0.386        | 0.912   |
| BKT, skill anchor, `kappa` 5, `rho` 1           | 0.414        | 0.908   |
| Skill mean                                      | 0.626        | 0.500   |
| BKT per-skill limit (`kappa` 1e6)               | 0.630        | 0.500   |

The whole grid is drawn in `docs/figures/bkt_validation_grid.png` (validation log-loss against `kappa`, one line per `rho`, skill anchor solid and Fluid anchor dashed, with the item mean, the control and the per-skill limit as reference lines). Selected: skill anchor with `kappa` 0.1 and `rho` 0.9; Fluid anchor with `theta_lo` −2, `theta_hi` 1, `kappa` 1, `rho` 0.9. Both optima sit at `rho` 0.9; `rho` 0.7 is always worse. The Fluid optimum is at its grid's lower `kappa` edge; that grid was not extended (each Fluid chunk took 3.5 hours, and the skill anchor already won at every shared `kappa`).

Scores for the chosen settings. "±" is a bootstrap standard error over the 57 subjects. Stored in `docs/results/bkt/h1_scores.csv`.

| Predictor                                       | Pooled log-loss | Pooled AUC | Test log-loss | Test AUC      |
| ----------------------------------------------- | --------------- | ---------- | ------------- | ------------- |
| Item mean (the bar)                             | 0.457           | 0.862      | 0.375 ± 0.015 | 0.916 ± 0.006 |
| Recency-weighted item mean, `rho` 0.9 (control) | 0.403           | 0.880      | 0.317 ± 0.019 | 0.933 ± 0.006 |
| BKT, skill anchor, `kappa` 0.1, `rho` 0.9       | 0.411           | 0.880      | 0.310 ± 0.023 | 0.933 ± 0.006 |
| BKT, Fluid anchor, `kappa` 1, `rho` 0.9         | 0.388           | 0.882      | 0.316 ± 0.022 | 0.929 ± 0.007 |
| BKT per-skill limit (`kappa` 1e6)               | 0.637           | 0.500      | 0.623 ± 0.011 | 0.500         |
| Skill mean                                      | 0.632           | 0.500      | 0.618 ± 0.013 | 0.500         |

Paired differences on the test block, BKT minus the other predictor, with 95% intervals. Negative log-loss and positive AUC favour BKT. Stored in `docs/results/bkt/h1_paired_differences.csv` and `extra_paired_differences.csv` (both written by `analyze_bkt.py`).

| Comparison                                        | Log-loss                | AUC                     | Reading                               |
| ------------------------------------------------- | ----------------------- | ----------------------- | ------------------------------------- |
| BKT skill anchor minus item mean                  | −0.065 [−0.078, −0.045] | +0.017 [+0.014, +0.020] | BKT wins on both                      |
| BKT Fluid anchor minus item mean                  | −0.059 [−0.073, −0.039] | +0.014 [+0.009, +0.017] | BKT wins on both                      |
| BKT per-skill limit minus item mean               | +0.248 [+0.216, +0.270] | −0.416 [−0.425, −0.403] | the limit loses badly                 |
| BKT per-skill limit minus skill mean              | +0.005 [+0.004, +0.006] | 0 (both 0.50)           | the limit is the skill mean           |
| BKT skill anchor minus recency-weighted item mean | −0.007 [−0.013, +0.002] | −0.001 [−0.002, +0.000] | tie                                   |
| BKT Fluid anchor minus recency-weighted item mean | −0.000 [−0.008, +0.009] | −0.004 [−0.007, −0.002] | tie on log-loss, control ranks better |

### Further ahead

Test-block log-loss, pooled in brackets. Horizon 5 and 20 runs use the settings chosen at horizon 1. Drawn with standard errors in `docs/figures/bkt_horizons.png`. Stored in `docs/results/bkt/h5_scores.csv`, `h20_scores.csv` and the paired-difference files.

| Horizon | Item mean     | Recency item mean | BKT skill anchor | BKT Fluid anchor | BKT skill minus item mean | BKT skill minus recency item mean |
| ------- | ------------- | ----------------- | ---------------- | ---------------- | ------------------------- | --------------------------------- |
| 1       | 0.375 [0.457] | 0.317 [0.403]     | 0.310 [0.411]    | 0.316 [0.388]    | −0.065 [−0.078, −0.045]   | −0.007 [−0.013, +0.002], tie      |
| 5       | 0.382 [0.484] | 0.326 [0.430]     | 0.323 [0.450]    | 0.326 [0.405]    | −0.059 [−0.071, −0.041]   | −0.002 [−0.009, +0.008], tie      |
| 20      | 0.414 [0.545] | 0.355 [0.487]     | 0.359 [0.525]    | 0.356 [0.436]    | −0.055 [−0.067, −0.039]   | +0.003 [−0.002, +0.011], tie      |

Unlike T-SKIRT (§5.4 of the briefing), BKT keeps its lead over the item mean at horizon 20 on the test block, because its per-item part never spreads out with horizon the way a forecast variance does. Against the recency-weighted item mean it is a tie at every horizon on the test block, and on the pooled run the control is better (by 0.008, 0.020 and 0.038 log-loss at horizons 1, 5 and 20, all intervals excluding zero).

The Fluid anchor is the one setting that beats the control anywhere: pooled over the whole run it leads the recency-weighted item mean by 0.015, 0.025 and 0.051 log-loss at horizons 1, 5 and 20 (intervals exclude zero), while tying it on the late test block. The pooled run includes the early checkpoints, where an item has been seen a handful of times and a prior from Fluid's published parameters is worth something; by the test block every item has 75 or more observations and its own recent history is all that matters.

### What `kappa` and `rho` say

- **`kappa` 0.1** means each question's guess and slip move off the subject anchor after a fraction of one observation. The question-level parameters are essentially free, and the grid is flat below `kappa` 1 (0.326, 0.326, 0.327 at 0.1, 0.3, 0.03). The model wanted every question to carry its own numbers, which is the baseline-ladder finding again (§5.1 of the briefing).
- **`rho` 0.9** (half-life of about 6.6 checkpoints) is where most of the win comes from. With `rho` 1 the best skill-anchored setting on validation (`kappa` 0.3) beats the item mean by only 0.013 log-loss on the test block (0.361 against 0.375; paired difference −0.013 [−0.021, −0.005]) and by 0.016 on validation. Turning recency on moves the test log-loss to 0.310 and the paired difference to −0.065, so recency carries about four fifths of the gain. This matches what Ronak reported for DriftIRT. Stored in `extra_paired_differences.csv`.
- With `kappa` near zero and `rho` below one, BKT's per-item emission for a question is a recency-weighted average of that question's own answers, split by the hidden state. When the state is constant, that is exactly the recency-weighted item mean. That is why the control was built and why it ties.

### The mastery figure

`docs/figures/bkt_mastery_olmo2-7b.png` is the selected setting fitted once on all 94 OLMo-2 checkpoints (tables: `docs/results/bkt/bkt_mastery_olmo2-7b.csv`, `bkt_skill_params_olmo2-7b.csv`). It should be read as a diagnostic, not as a learning curve:

- The filtered state is 0 or 1 (outside 0.01 to 0.99) on 98.5% of subject-checkpoints. With hundreds of readings per checkpoint a two-state model is always certain.
- The median subject switches state once; the worst switches 33 times. Seven subjects never leave the "not learned" state at all (`college_mathematics`, `college_physics`, `elementary_mathematics`, `global_facts`, `high_school_mathematics`, `high_school_physics`, `professional_accounting`): EM stopped after three or four iterations with `learn` at 0.001, and their per-question parameters carry all the information. Fifty of 57 subjects end in the learned state.
- For several subjects the two states are not "knows" and "does not know". `moral_scenarios` ends with `slip` 0.74 in the learned state and `guess` 0.21 in the other, which is two near-identical states that the per-question parameters then correct. This is the identifiability problem the design document predicted for small `kappa`: the per-question parameters explain the history and the state has nothing left to do.
- Outside those seven, learn rates are 0.05 to 0.86 per checkpoint (median 0.11); forget rates have median 0.001 and a tail to 0.35. (`pi`, the initial probability, is not informative: with one pseudo-count against a single starting observation it can only be 0.1 or 0.6, which is what the table shows.) The tail is not evidence of forgetting in the model: it belongs to subjects whose state flips back and forth to relabel noise.

**The per-skill limit is the figure to read for when subjects were learned.** `docs/figures/bkt_mastery_olmo2-7b_k1e+06_r1.png` is the same fit with `kappa` 1e6 and `rho` 1 (classic BKT, one guess/slip pair per subject; tables with the `_k1e+06_r1` suffix). There the state means what it says: curves are single steps, 45 of 57 subjects end learned, the median subject switches on at checkpoint 8 of 93 (about 9% of the way through training; earliest `virology` at 6, latest `machine_learning` at 29), and only nine subjects switch more than twice. Fitted forget rates are at most 0.047 per checkpoint (`professional_medicine`), with a median of zero, so this model sees no forgetting in OLMo-2 on MMLU, consistent with §5.6 of the briefing. Twelve subjects never leave "not learned": the mathematics and physics subjects, `abstract_algebra`, `formal_logic`, `econometrics`, `global_facts`, `professional_accounting`, `moral_scenarios` and `professional_law`, which are the subjects where OLMo-2 stays near chance, so the learned state is never the better explanation. This is the mastery figure Decision 2 promised, and it costs 0.31 log-loss against the predictive setting.

### Honest verdict

The briefing's open question 1 asked whether BKT with per-item emissions would also only tie the item mean. It does better than that: on the late test block it beats the bar by 0.065 log-loss and 0.017 AUC at horizon 1 and holds the lead to horizon 20. But the control shows where most of the gain lives. A recency-weighted item mean, one line of code with the same `rho`, ties BKT on the test block at every horizon and beats it pooled; with recency off, BKT's edge over the item mean is 0.013. The per-skill state adds nothing measurable at the selected setting, and classic per-skill BKT (the `kappa` 1e6 limit) is the skill mean with AUC 0.50. The shared finding across T-SKIRT, DriftIRT and BKT is therefore sharper than the one proposed in the briefing: *recent per-item state is what matters*. The only place a prior beyond the question's own history helped was the Fluid anchor early in training, when histories are short.

What BKT still offers the project is the forgetting machinery and the interpretable state, and the figure shows that at a setting chosen for prediction the state is not interpretable. The two goals pull against each other: prediction wants small `kappa`, interpretation wants large.

### Limitations

- Checkpoint index is the clock; uneven spacing in steps or tokens is ignored (T-SKIRT and DriftIRT can use the other clocks).
- The recency-weighted item step is a forgetting-factor approximation inside EM, not exact EM; the fitted `loglik` is not a likelihood of the data under one model.
- Two of 57 subjects hit the 50-iteration cap in the full-history fit, and the seven never-learned subjects stopped at a cold-start fixed point. A second initialisation (start in the learned state) was not tried.
- One model (OLMo-2 7B), one benchmark (MMLU), per Decision 6. The per-skill limit's AUC of 0.50 is by construction and holds for any model.
- Selection used horizon 1 only; the horizon 5 and 20 runs reuse those settings. `kappa` 1 is better than `kappa` 0.1 pooled at horizons 5 and 20 (0.435 against 0.450; 0.477 against 0.525) but worse on the test block, so the choice does not change the verdict.

### Next steps

1. Decide with the team whether the recency-weighted item mean replaces the item mean as the bar. If it does, every learner model is re-scored against it; T-SKIRT and DriftIRT have not been.
2. Fit the per-skill limit with a second initialisation and report its mastery curves as the forgetting story's figure; that figure, not the selected setting's, is the one to show the advisor.
3. Pool across the six models at the skill level (shared `learn` and `forget` per subject, per-model emissions) as the one way a per-skill state could add information the item's own history does not have.
4. Try the Fluid anchor with `kappa` below 1 and with `rho` between 0.9 and 1, since both optima were at grid edges in the directions that matter least for the verdict.

---

## 10. Rescoring against the recency-weighted bar and the tokens-seen clock, 2026-11-03

**Note added 2026-12-03.** Every T-SKIRT figure in this section came from a T-SKIRT fit with two numerical defects (§13). The horizon-1 row is superseded by §13. The rows at horizons 5 and 20 and on the tokens-seen clock are superseded and have not been recomputed; the horizon-1 rerun does not restore their conclusions. The other rows are unaffected by the T-SKIRT defects. Their DriftIRT rows used an update with a fixed number of steps; solving that update to convergence changed no reading at horizon 1 on six models (§13) and was not rechecked at horizons 5 and 20.

Two questions left open by §9. First, Workbook 2 set the bar from Sprint 5 to the recency-weighted item mean with its weight `rho` chosen on validation. `rho` 0.9 had been run as the BKT control on Oct 27, and DriftIRT had been compared once against a half-life-8 variant in the Oct 27 DriftIRT analysis; no model had been rescored against a bar chosen on validation at every horizon with archived tables. Second, T-SKIRT and DriftIRT can measure time in tokens seen instead of checkpoint index, and that had never been run. Everything is OLMo-2 7B on MMLU (Decision 6), walk-forward, train targets 0 to 55, validation 56 to 74, test 75 to 93. Selection uses the validation block only; test numbers are reported, never ranked. "±" is a bootstrap standard error over the 57 subjects (200 replicates); intervals are 95% paired cluster-bootstrap intervals. Tables: `docs/results/bar/`; figure: `docs/figures/bar_rescoring.png`; script: `scripts/analyze_bar.py`.

**Headline.** On OLMo-2 MMLU at h=1, recency captures most of the improvement over the plain item mean; DriftIRT adds a reproducible 0.011 log-loss improvement with no demonstrated AUC difference, and its mechanism is unproven. ("Most": the `rho` 0.9 bar recovers 0.0582 of DriftIRT's 0.0694 test log-loss gain over the item mean, 84%; the half-life-8 control recovers 87%; `sensitivity_halflife8.csv`.)

**Correction to Workbook 2.** Workbook 2 (submitted Oct 29) attributed DriftIRT's gain over the recency-weighted item mean to the per-skill state. That attribution is withdrawn; the ablation result below replaces it with a measured one. It also quoted DriftIRT's lead as −0.009 [−0.012, −0.006]. That figure came from the Oct 27 DriftIRT analysis against an exponentially weighted item mean with half-life 8 checkpoints (`rho` 0.917), which was never archived; it is not the comparison against `rho` 0.9 and it did not come from a repository CSV. The archived comparison against `rho` 0.9 gives −0.011 [−0.014, −0.008]; the sensitivity run below now archives the half-life-8 comparison: −0.0093 [−0.0120, −0.0058], the quoted figure at three decimals.

**Ablation result (2026-11-06).** Pre-specified in `docs/superpowers/specs/2026-11-03-driftirt-ablation.md` before any arm was run, but on a test block that had already been examined (this section and the October model selection both reported it), so the test block is not fresh. OLMo-2 MMLU, h = 1. Arms: L0 the bar; L1 item-only probit random walk with a flat item prior; L2 the same with Fluid's 2PL prior; L3 static per-subject ability (`q_theta` 0); L3g static global ability; L4 full DriftIRT (archived setting); L4g drifting global ability; L4s full model with subjects replaced by a random partition of equal sizes. Analysis 1 (primary) holds every arm at the archived setting wherever the ingredient exists (`q_delta` 0.01; `q_theta` 0.01 for drifting states, 0 for static ones); no selection. Intervals are 95% paired cluster-bootstrap intervals over the 57 subjects, 2,000 replicates, one set of subject draws shared by every contrast. Only L4 − L3 on test log-loss is confirmatory; every other row is exploratory. Tables: `docs/results/ablation/`; figure `docs/figures/driftirt_ablation.png`; script `scripts/analyze_ablation.py`.

| Arm | Test log-loss | Test AUC |
| --- | --- | --- |
| L0, the bar | 0.3165 ± 0.0186 | 0.9334 ± 0.0056 |
| L1, no skill state, flat prior | 0.3075 ± 0.0199 | 0.9335 ± 0.0054 |
| L2, no skill state, Fluid prior | 0.3076 ± 0.0200 | 0.9335 ± 0.0056 |
| L3, static subject ability | 0.3064 ± 0.0196 | 0.9335 ± 0.0055 |
| L3g, static global ability | 0.3063 ± 0.0197 | 0.9335 ± 0.0055 |
| L4, full DriftIRT | 0.3053 ± 0.0202 | 0.9334 ± 0.0055 |
| L4g, drifting global ability | 0.3044 ± 0.0196 | 0.9335 ± 0.0055 |
| L4s, subjects shuffled (seed 0) | 0.3044 ± 0.0192 | 0.9334 ± 0.0053 |

(`matched_ladder.csv`; SEs per arm, so they say nothing about paired differences.) Contrasts, test log-loss, first arm minus second (`matched_contrasts.csv`):

| Contrast | Label | Test log-loss | Reading |
| --- | --- | --- | --- |
| L1 − L0, link and filter plus prior treatment (two changes) | exploratory | −0.0090 [−0.0108, −0.0068] | L1 beats the bar |
| L2 − L1, Fluid prior centre | exploratory | +0.0001 [−0.0001, +0.0004] | no demonstrated difference |
| L3 − L2, static subject level | exploratory | −0.0012 [−0.0016, −0.0007] | L3 beats L2 |
| **L4 − L3, drift in the per-skill ability** | **confirmatory** | **−0.0011 [−0.0021, −0.00002]** | **L4 beats L3** |
| L3 − L3g, subject versus global static level | exploratory | +0.0001 [−0.0001, +0.0005] | no demonstrated difference |
| (L4 − L3) − (L4g − L3g) | exploratory | +0.0008 [+0.000001, +0.0021] | see below |
| L4 − L4s, real subjects versus a random partition (seed 0) | exploratory | +0.0009 [−0.0001, +0.0025] | no demonstrated difference |

On AUC no contrast in this table has an interval that excludes zero on the test block (exploratory). The confirmatory result: allowing the per-skill ability to drift beats holding it static by 0.0011 test log-loss, an interval whose upper end lies just below zero, with no demonstrated AUC difference. The difference-in-differences row (exploratory) reads: allowing drift provides a smaller predictive benefit in the subject model than in the global model at these matched settings; its lower end is 0.000001, at the margin. Shuffle sensitivity (exploratory, `shuffle_seeds.csv`): L4 − L4s is +0.00088, +0.00092, +0.00094 and +0.00091 for seeds 0 to 3 (mean +0.00091, range +0.00088 to +0.00094), no interval excludes zero; that is no demonstrated advantage of the MMLU subject labels over these tested partitions, not evidence that groupings are interchangeable. Analysis 2 (exploratory, `retuned_validation.csv`, `retuned_contrasts.csv`): re-tuned on validation, L1, L2, L3 and L3g choose `q_delta` 0.03, and L4, L4g and L4s choose `q_theta` 0.003, `q_delta` 0.01; L4's winner therefore differs from the archived pair (validation log-loss 0.3207 against 0.3210). At those settings L4 − L3 is −0.0018 [−0.0041, −0.0002] on test log-loss, a comparison that also changes `q_delta`. A positive drift result shows that the ability drift predicts, not that the fitted ability curves are interpretable. The Workbook 2 attribution of the gain to the per-skill state stays withdrawn: the confirmatory test supports a drifting ability over a static one, but the exploratory rows show no demonstrated advantage of the subject grouping over a single global ability or a random partition.

### Method

- **The bar.** The recency-weighted item mean gives each past checkpoint weight `rho` to the power of its age and shrinks the result toward the overall mean with one pseudo-observation (`rho` 1 is the item mean). `rho` in {0.5, 0.7, 0.8, 0.9, 0.95, 0.99} at horizon 1, chosen by validation log-loss, then run at horizons 5 and 20.
- **The learner models are rescored, not re-tuned.** T-SKIRT (`nu` 1, `tau` 2, `tau_a` 0.5), DriftIRT (`q_theta` 0.01, `q_delta` 0.01, residual prior variance 1, plug-in forecast, probit-scale residual) and the two BKT settings of §9 keep the settings chosen earlier on validation. T-SKIRT and DriftIRT were chosen when the item mean was the bar; that does not change which setting won, because each was chosen by its own validation log-loss within its family. The result files on disk were reused (no BKT rerun).
- **Look-ahead at h = 5 and 20.** Blocks are assigned by *target* checkpoint, and every hyperparameter (`rho`, `q`, `nu`) was chosen on validation targets 56 to 74. At h = 20 every test forecast originates at checkpoints 55 to 73, and at h = 5 the first four origins (70 to 73) are before 74. Tuning therefore saw observations later than those forecast origins; the test labels themselves stay held out. The h = 5 and h = 20 results, paired comparisons included, are retrospective. h = 1 is unaffected (test origins 74 to 92).
- **Row alignment.** Every predictor is matched on (model, origin, target, subject) before pairing. All files share identical row sets at every horizon (5,244 slices at horizon 1, 5,016 at 5, 4,161 at 20), so nothing was dropped (`docs/results/bar/alignment.csv`).

### The chosen `rho`

| `rho`         | Val log-loss    | Val AUC |
| ------------- | --------------- | ------- |
| 0.5           | 0.4087 ± 0.0120 | 0.9115  |
| 0.7           | 0.3705 ± 0.0126 | 0.9196  |
| 0.8           | 0.3502 ± 0.0136 | 0.9238  |
| 0.9           | 0.3324 ± 0.0123 | 0.9269  |
| 0.95          | 0.3352 ± 0.0129 | 0.9256  |
| 0.99          | 0.3693 ± 0.0102 | 0.9164  |
| 1 (item mean) | 0.3859 ± 0.0097 | 0.9116  |

`rho` 0.9 is chosen (half-life about 6.6 checkpoints): the best of the declared six-point grid {0.5, 0.7, 0.8, 0.9, 0.95, 0.99}, and the value Bhagyesh used for the BKT control; the h = 1 run reproduces his file to machine precision. Stored in `validation_rho.csv`. It is not the strongest known control: the half-life-8 control below has lower validation log-loss.

**Sensitivity: half-life 8** (`rho` = 0.5^(1/8) = 0.917004, h = 1, `sensitivity_halflife8.csv`). `rho` 0.9 stays the bar because it was chosen on a grid declared in advance; half-life 8 is archived as a sensitivity check.

| Control                     | Val log-loss    | Test log-loss   | Test AUC | DriftIRT minus control, test log-loss | DriftIRT minus control, test AUC | Share of DriftIRT's gain over item mean |
| --------------------------- | --------------- | --------------- | -------- | ------------------------------------- | -------------------------------- | --------------------------------------- |
| `rho` 0.9 (the bar)         | 0.3324 ± 0.0133 | 0.3165 ± 0.0186 | 0.9334   | −0.0112 [−0.0140, −0.0077]            | −0.0000 [−0.0003, +0.0003]       | 0.839                                   |
| `rho` 0.917 (half-life 8)   | 0.3312 ± 0.0140 | 0.3146 ± 0.0199 | 0.9336   | −0.0093 [−0.0120, −0.0058]            | −0.0002 [−0.0004, +0.0000]       | 0.866                                   |

Item mean: test log-loss 0.3747; DriftIRT: 0.3053. The share is (item mean − control) / (item mean − DriftIRT) on test log-loss. DriftIRT's log-loss lead survives either control; there is no demonstrated AUC difference against either. (SEs here come from a separate bootstrap over four predictors, so they differ from the table above in the third decimal.)

### Every model against the bar

Test block, log-loss and AUC with SEs; the last two columns are the paired difference model minus the bar (negative log-loss and positive AUC favour the model). Pooled log-loss is over the whole run.

Horizon 1 (`h1_scores.csv`, `h1_paired_differences.csv`):

| Predictor                                       | Pooled log-loss | Test log-loss | Test AUC      | Test log-loss minus the bar | Test AUC minus the bar  |
| ----------------------------------------------- | --------------- | ------------- | ------------- | --------------------------- | ----------------------- |
| Copy last                                       | 0.573           | 0.490 ± 0.035 | 0.809 ± 0.008 | +0.173 [+0.148, +0.212]     | −0.125 [−0.129, −0.120] |
| Item mean (old bar)                             | 0.457           | 0.375 ± 0.014 | 0.916 ± 0.005 | +0.058 [+0.048, +0.066]     | −0.018 [−0.020, −0.016] |
| Recency-weighted item mean, `rho` 0.9 (the bar) | 0.403           | 0.317 ± 0.019 | 0.933 ± 0.006 |                             |                         |
| T-SKIRT                                         | 0.446           | 0.374 ± 0.024 | 0.912 ± 0.006 | +0.058 [+0.044, +0.073]     | −0.021 [−0.024, −0.018] |
| DriftIRT                                        | 0.385           | 0.305 ± 0.022 | 0.933 ± 0.006 | −0.011 [−0.014, −0.008]     | −0.000 [−0.000, +0.000] |
| BKT, skill anchor                               | 0.411           | 0.310 ± 0.023 | 0.933 ± 0.006 | −0.007 [−0.013, +0.002]     | −0.001 [−0.002, +0.000] |
| BKT, Fluid anchor                               | 0.388           | 0.316 ± 0.022 | 0.929 ± 0.007 | −0.000 [−0.008, +0.009]     | −0.004 [−0.007, −0.002] |

Horizon 5 (`h5_scores.csv`, `h5_paired_differences.csv`). Retrospective: hyperparameters were chosen on targets up to 74, later than these forecast origins.

| Predictor                                       | Pooled log-loss | Test log-loss | Test AUC      | Test log-loss minus the bar | Test AUC minus the bar  |
| ----------------------------------------------- | --------------- | ------------- | ------------- | --------------------------- | ----------------------- |
| Copy last                                       | 0.607           | 0.503 ± 0.024 | 0.799 ± 0.006 | +0.177 [+0.166, +0.190]     | −0.130 [−0.134, −0.126] |
| Item mean (old bar)                             | 0.484           | 0.382 ± 0.013 | 0.912 ± 0.005 | +0.057 [+0.048, +0.064]     | −0.017 [−0.019, −0.015] |
| Recency-weighted item mean, `rho` 0.9 (the bar) | 0.430           | 0.325 ± 0.018 | 0.929 ± 0.005 |                             |                         |
| T-SKIRT                                         | 0.463           | 0.381 ± 0.018 | 0.910 ± 0.006 | +0.056 [+0.047, +0.063]     | −0.019 [−0.021, −0.016] |
| DriftIRT                                        | 0.406           | 0.316 ± 0.022 | 0.929 ± 0.006 | −0.010 [−0.014, −0.004]     | +0.000 [−0.000, +0.001] |
| BKT, skill anchor                               | 0.450           | 0.323 ± 0.022 | 0.928 ± 0.006 | −0.002 [−0.008, +0.008]     | −0.001 [−0.003, +0.000] |
| BKT, Fluid anchor                               | 0.405           | 0.326 ± 0.020 | 0.925 ± 0.006 | +0.000 [−0.006, +0.008]     | −0.004 [−0.007, −0.001] |

Horizon 20 (`h20_scores.csv`, `h20_paired_differences.csv`). Retrospective: hyperparameters were chosen on targets up to 74, later than these forecast origins.

| Predictor                                       | Pooled log-loss | Test log-loss | Test AUC      | Test log-loss minus the bar | Test AUC minus the bar  |
| ----------------------------------------------- | --------------- | ------------- | ------------- | --------------------------- | ----------------------- |
| Copy last                                       | 0.643           | 0.539 ± 0.027 | 0.786 ± 0.007 | +0.183 [+0.167, +0.208]     | −0.128 [−0.131, −0.126] |
| Item mean (old bar)                             | 0.545           | 0.414 ± 0.012 | 0.898 ± 0.006 | +0.058 [+0.050, +0.065]     | −0.017 [−0.018, −0.015] |
| Recency-weighted item mean, `rho` 0.9 (the bar) | 0.487           | 0.355 ± 0.017 | 0.914 ± 0.006 |                             |                         |
| T-SKIRT                                         | 0.518           | 0.437 ± 0.013 | 0.897 ± 0.006 | +0.082 [+0.068, +0.091]     | −0.018 [−0.020, −0.016] |
| DriftIRT                                        | 0.455           | 0.347 ± 0.021 | 0.915 ± 0.006 | −0.008 [−0.013, −0.003]     | +0.000 [−0.000, +0.001] |
| BKT, skill anchor                               | 0.525           | 0.359 ± 0.020 | 0.914 ± 0.006 | +0.003 [−0.002, +0.011]     | −0.001 [−0.002, −0.000] |
| BKT, Fluid anchor                               | 0.436           | 0.356 ± 0.019 | 0.912 ± 0.007 | +0.001 [−0.006, +0.008]     | −0.002 [−0.006, +0.000] |

Validation-block and pooled differences are in the same CSVs and in `analysis.txt`.

### Verdict per model

Verdicts are metric by metric. "No demonstrated difference" means the 95% interval includes zero; it is not a claim that the two match. h = 5 and 20 carry the look-ahead qualification above.

- **The ladder.** Copy last, item mean, recency-weighted item mean: each step is a clear win at every horizon. The recency-weighted item mean beats the item mean by 0.057 to 0.058 test log-loss and 0.017 to 0.018 AUC at every horizon, a bigger step than any learner model takes above it.
- **T-SKIRT loses to the bar on both metrics at every horizon**: 0.056 to 0.082 worse on test log-loss and about 0.02 worse on AUC, all intervals excluding zero. The stored temperature-calibrated variant (`tskirt_nu1_checkpoint_idx_recal_tau2_taua0.5_cal_temperaturek5`, in `models_calibrated_h1.parquet`) has slightly better validation log-loss (0.3752 against 0.3768) and was not rescored; it would not change the verdict, since both are 0.043 to 0.044 behind the bar on validation log-loss (`tskirt_calibrated_validation.csv`).
- **DriftIRT beats the bar on log-loss at h = 1, 5 and 20** (test −0.011, −0.010, −0.008, every interval below zero; pooled over the run −0.018, −0.024, −0.031), with no demonstrated AUC difference at any horizon. Under the Workbook 1 criterion (beat the bar on both log-loss and within-skill AUC) DriftIRT therefore does not fully clear the bar. The log-loss gain is reproducible. Its source is unproven: DriftIRT differs from the bar in link function, prior, residual update and the shared skill state at once, so this comparison cannot say which of them produces the gain. An ablation that freezes or removes the skill state is the follow-up.
- **BKT, skill anchor:** no demonstrated log-loss difference at any horizon; AUC behind by 0.001 at h = 20 (interval excludes zero), no demonstrated AUC difference at h = 1 and 5.
- **BKT, Fluid anchor:** no demonstrated log-loss difference at any horizon; AUC behind by 0.004 at h = 1 and h = 5, no demonstrated AUC difference at h = 20. Pooled over the run the Fluid anchor leads (§9), the skill anchor trails.
- **Summary.** Recency-weighted per-question history carries most of the improvement over the plain item mean. Of the three learner families, only DriftIRT shows a measurable log-loss improvement beyond it on the late test block, about 0.01, and not on AUC.

### The tokens-seen clock

OLMo-2's checkpoints are almost evenly spaced in tokens: 81 of the 93 gaps are 42 billion tokens, 7 are 46, 3 are 41, one is 20 (the first gap) and one is 28 (the last). Switching the clock from checkpoint index to tokens seen (in billions) therefore mostly rescales the drift parameters, plus a little unevenness at the ends. The two models scale differently:

- **DriftIRT** `q_theta` and `q_delta` are variances per unit time, so a clock 42 times longer divides them by 42. Grid: `q_theta` and `q_delta` each in {0.003, 0.01, 0.03} / 42 (nine settings), plus `q_theta` 0.001 / 42 with `q_delta` 0.01 / 42 after the first pass put the optimum at the lower `q_theta` edge. About 21 s per setting.
- **T-SKIRT** `nu` is a standard deviation per square root of time (the ability moves as N(0, `nu`² d)), so the counterpart of `nu` 1 on a 42 times longer clock is 1/√42 ≈ 0.154, not 1/42. The grid was the planned {0.5, 1, 2, 4} / 42 plus {0.5, 1, 2} / √42. About 4.5 min per setting.

Validation log-loss at horizon 1 (`clock_validation.csv`):

| Setting                                                    | Val log-loss |
| ---------------------------------------------------------- | ------------ |
| T-SKIRT, checkpoint clock, `nu` 1                          | 0.3768       |
| T-SKIRT, tokens clock, `nu` 1/√42 = 0.154 (chosen)         | 0.3769       |
| T-SKIRT, tokens clock, `nu` 4/42 = 0.095                   | 0.3785       |
| T-SKIRT, tokens clock, `nu` 1/42 = 0.024                   | 0.4178       |
| T-SKIRT, tokens clock, `nu` 0.5/42 = 0.012                 | 0.4379       |
| DriftIRT, checkpoint clock, `q_theta` 0.01, `q_delta` 0.01 | 0.3210       |
| DriftIRT, tokens clock, `q_theta` 0.001/42, `q_delta` 0.01/42 (chosen) | 0.3206 |
| DriftIRT, tokens clock, `q_theta` 0.01/42, `q_delta` 0.01/42 | 0.3210 |
| DriftIRT, tokens clock, `q_delta` 0.003/42 (any `q_theta`) | 0.3291 to 0.3299 |

For T-SKIRT the validation optimum lands on the square-root rescaling, which confirms the scaling argument; the planned 1/42 grid is best at its top value 4/42 (0.3785), and its centre 1/42 is 0.041 worse than the chosen value. For DriftIRT `q_theta` hardly matters (0.3206 to 0.3216 across a factor of 30) and `q_delta` 0.01/42 is best, the direct rescaling of the checkpoint-clock value.

**Re-tuned on validation.** Each family's tokens-clock setting chosen on validation, against its checkpoint-clock version (`clock_comparison.csv`, rows with `tuning` = "re-tuned on validation"; paired differences tokens minus checkpoint clock, 95% intervals). The h = 5 and 20 rows are retrospective: hyperparameters were chosen on targets up to 74, later than these forecast origins.

| Model    | Horizon | Test log-loss, checkpoint clock | Test log-loss, tokens clock | Test log-loss difference   | Test AUC difference        | Pooled log-loss difference | Tokens clock minus the bar, test log-loss |
| -------- | ------- | ------------------------------- | --------------------------- | -------------------------- | -------------------------- | -------------------------- | ----------------------------------------- |
| T-SKIRT  | 1       | 0.3745                          | 0.3745                      | +0.0000 [−0.0001, +0.0002] | −0.0000 [−0.0000, +0.0000] | −0.0000 [−0.0001, +0.0000] | +0.0580 [+0.0440, +0.0728]                |
| T-SKIRT  | 5       | 0.3815                          | 0.3814                      | −0.0000 [−0.0001, +0.0001] | −0.0000 [−0.0000, +0.0000] | +0.0000 [+0.0000, +0.0001] | +0.0560 [+0.0472, +0.0633]                |
| T-SKIRT  | 20      | 0.4370                          | 0.4371                      | +0.0001 [+0.0001, +0.0001] | +0.0000 [−0.0000, +0.0000] | +0.0001 [+0.0000, +0.0001] | +0.0817 [+0.0682, +0.0912]                |
| DriftIRT | 1       | 0.3053                          | 0.3049                      | −0.0005 [−0.0008, −0.0001] | +0.0001 [+0.0000, +0.0002] | +0.0019 [+0.0010, +0.0028] | −0.0117 [−0.0143, −0.0084]                |
| DriftIRT | 5       | 0.3155                          | 0.3148                      | −0.0007 [−0.0019, +0.0001] | +0.0001 [+0.0000, +0.0002] | +0.0037 [+0.0023, +0.0050] | −0.0107 [−0.0141, −0.0062]                |
| DriftIRT | 20      | 0.3471                          | 0.3469                      | −0.0003 [−0.0017, +0.0009] | −0.0001 [−0.0002, +0.0001] | +0.0072 [+0.0052, +0.0091] | −0.0085 [−0.0125, −0.0038]                |

On the test block the clock makes no practical difference: every difference is below 0.001 log-loss and 0.0002 AUC, and a few intervals exclude zero only because two near-identical predictors make the paired bootstrap very tight. That statement is scoped to the test block. Pooled over the run, DriftIRT on the re-tuned tokens clock is worse by 0.002, 0.004 and 0.007 at h = 1, 5 and 20 (intervals exclude zero). That setting comes with a chosen `q_theta` ten times smaller than the rescaled checkpoint value (0.001/42 against 0.01/42), so the re-tuned comparison confounds the clock with the tuning and cannot attribute the pooled gap to either.

**Matched parameters (h = 1 only).** The clean comparison pairs each checkpoint-clock setting with its exact rescaling on the tokens clock: DriftIRT `q_theta` = `q_delta` = 0.01/42 (predictor `drift_irt_qt0.000238095_qd0.000238095_pv1_fv0_zres_tokens_seen_b`) against `q_theta` = `q_delta` = 0.01, and T-SKIRT `nu` 1/√42 = 0.154303 against `nu` 1 (the same pair as above, since validation chose the rescaled value). Rows with `tuning` = "matched parameters" in `clock_comparison.csv`:

| Model    | Scope  | Log-loss, checkpoint clock | Log-loss, tokens clock | Log-loss difference           | AUC difference                | Tokens clock minus the bar, log-loss |
| -------- | ------ | -------------------------- | ---------------------- | ----------------------------- | ----------------------------- | ------------------------------------ |
| T-SKIRT  | test   | 0.3745                     | 0.3745                 | +0.00003 [−0.00005, +0.00015] | −0.00002 [−0.00005, +0.00000] | +0.0580 [+0.0440, +0.0728]           |
| T-SKIRT  | pooled | 0.4460                     | 0.4460                 | −0.00001 [−0.00005, +0.00004] | +0.00000 [−0.00002, +0.00004] | +0.0435 [+0.0359, +0.0501]           |
| DriftIRT | test   | 0.3053                     | 0.3053                 | −0.00002 [−0.00003, −0.00000] | +0.00001 [−0.00000, +0.00002] | −0.0112 [−0.0140, −0.0077]           |
| DriftIRT | pooled | 0.3846                     | 0.3845                 | −0.00006 [−0.00007, −0.00005] | +0.00001 [+0.00001, +0.00002] | −0.0180 [−0.0226, −0.0126]           |

With matched parameters the clock changes DriftIRT by less than 0.0001 log-loss on the test block and pooled; the pooled +0.002 of the re-tuned comparison at h = 1 does not appear, which suggests the re-tuning rather than the clock produced it. The matched comparison exists only at h = 1; it was not run at h = 5 or 20. The stored parameters (0.000238095, 0.154303) are six-significant-figure approximations of the exact rescaling (relative error below 1e-6), so no rerun is warranted. Neither model's verdict against the bar changes under either comparison.

The clock should matter only when checkpoint spacing is uneven within a model or differs between models that are pooled. That is the case for Pythia, Amber and K2, whose tokens-seen values are now derived or estimated (`src/llm_kt/time_metadata.py`), so the tokens clock is the right default once learner models are fitted across models. For single-model OLMo-2 results at h = 1 with matched parameters, either clock gives the same numbers to within 0.0001 log-loss.

### Limitations

- **Look-ahead at h = 5 and 20.** Hyperparameters were chosen on validation targets 56 to 74, while the test forecasts at h = 20 originate at 55 to 73 and the first four at h = 5 originate at 70 to 73. Tuning saw observations later than those origins, so the h = 5 and h = 20 tables, including the paired comparisons against the bar, are retrospective, not clean forecasts. h = 1 is unaffected.
- **Mechanism.** The comparisons measure whether a model beats the bar, not why. DriftIRT's gain is reproducible, but DriftIRT and the bar differ in link, prior, residual update and the shared skill state at once.
- **Workbook 1 criterion.** No learner model beats the bar on both log-loss and within-skill AUC on the test block at any horizon.
- Only one model and one benchmark, as in §9.
- The learner models were not re-tuned against the new bar. For T-SKIRT and DriftIRT this cannot change the selected setting (each was chosen by its own validation log-loss), but it means no setting was searched specifically to beat recency weighting.
- The `rho` grid is coarse between 0.9 and 0.95; the two differ by 0.003 validation log-loss, smaller than either's standard error. The half-life-8 value (0.917) in that gap has 0.0013 lower validation log-loss than 0.9; it is kept as a sensitivity control, not the bar.
- The temperature-calibrated T-SKIRT variant was not rescored (verdict unaffected, see above).
- The DriftIRT tokens-clock optimum is at the lower edge of `q_theta` twice in a row; the curve is flat there (0.3206, 0.3207, 0.3210), so it was not extended further.

### Follow-ups

1. **Fix the look-ahead.** Re-select every hyperparameter (`rho`, `q`, `nu`, BKT `kappa`/`rho`) on targets up to 54 and report test from target 75, so that at h = 20 no test forecast originates inside the selection window. Until then the h = 5 and h = 20 results stay labelled retrospective.
2. **DriftIRT ablation.** Done 2026-11-06; see "Ablation result" at the top of this section.
3. **Matched clock at h = 5 and 20.** Only if the clock question comes back for OLMo-2; the h = 1 matched comparison shows no clock effect.

## 11. Held-out transfer test: pilot, freeze and final result (2026-11-09 to 2026-11-15)

The advisor's suggestion of 2026-10-19: follow the model on one set of questions and predict its answers on questions it was never tracked on. Design, predictors, grid and readings are in `docs/superpowers/specs/2026-11-09-heldout-transfer.md` (frozen 2026-11-15, SHA-256 `46019dde798292fcc7126ba7a33fcb0c0f3816313b99e8b320bcb834c2e84db8`, also in `data/processed/transfer/manifests/FREEZE.txt`). This section records what was run and what it showed.

### Record of work

- Assigned owner in the plan: Aniket, due 2026-11-02. No deliverable for this task had been received from the owner by 2026-11-15.
- Design, pilot (`scripts/pilot_transfer.py`), implementation (`src/llm_kt/transfer.py`, `scripts/run_transfer.py`, `scripts/analyze_transfer.py`, `tests/test_transfer.py`, 54 tests) and the final run of 2026-11-15: Ronak.
- The design went through four rounds of independent review before the freeze; after the run the reviewer reproduced all 216 log-loss contrasts and intervals from the raw outputs.
- Open: an independent re-implementation from the frozen design, compared split by split and score by score. Until then the result rests on one implementation, checked numerically.
- As of 2026-11-16 the transfer code, tests, frozen design and result tables are local and not yet committed, so the result cannot yet be reproduced from the repository.

### Protocol

OLMo-2 7B, MMLU. Each subject's questions are split 25% tuning, 50% reservoir (may be tracked), 25% evaluation (scored only in the final run), five split seeds. Budgets: 5, 10, 25 tracked questions per subject, or the whole reservoir ("half"; 50 to 767 questions, about 86 for a typical subject). Horizons 0, 1 and 5. Settings were chosen on tuning questions at validation targets 56 to 74 with split seed 0 and reused unchanged. The evaluation was run once, on evaluation questions at test targets 75 to 93 (79 to 93 at h = 5): 60 score files, all complete. Inference: each subject's loss sums and counts are first averaged over the five split seeds, then a paired bootstrap over the 57 subjects (10,000 replicates) gives the 95% interval. Five separate intervals are not averaged. The intervals are conditional on the chosen splits and the fitted models. "Scored only in the final run" refers to this three-way design: the same test block had been read by earlier experiments on tracked questions (§10), and the pilot's two-way split overlaps the evaluation pool at checkpoints up to 74; the frozen design records both disclosures (§11 of the design, pre-freeze record). A contrast is read as "better" or "worse" only when its interval excludes zero.

### Primary result (confirmatory)

Per-subject DriftIRT (T4) minus global DriftIRT (T4g), each arm selected independently, whole reservoir tracked, h = 0, log-loss:

**−0.0101 [−0.0262, +0.0008]. No demonstrated difference.**

Per-subject 0.4670, global 0.4771. The point estimate favours the per-subject model; the interval includes zero. The interval does not establish an advantage or equivalence.

### Exploratory results (pre-specified, intervals unadjusted for multiplicity)

Whole reservoir tracked, h = 0, unless stated.

| Contrast | Difference in log-loss | Reading and limit |
|---|---|---|
| T4 − T4g at T4's setting (shared parameters) | −0.0139 [−0.0319, −0.0015] | Per-subject better at this setting. Answers what the grouping adds to this particular model, not best against best. No demonstrated difference at 25, 10 and 5 (−0.0053, −0.0031, +0.0046). |
| T4 − T4g, independently selected, at 25 / 10 / 5 | −0.0005 / +0.0013 / +0.0046 | No demonstrated difference. |
| T4 − T4g, independently selected, h = 1 / h = 5 | −0.0080 [−0.0206, +0.0010] / −0.0094 [−0.0244, +0.0006] | No demonstrated difference. |
| T4 − T4s, matched setting, shuffle 0 | −0.0124 [−0.0266, −0.0030]; −0.0118, −0.0102, −0.0192 at 25, 10, 5 | Real labels better than shuffled labels at every budget, and for each of the four shuffles. Does not establish an advantage over the global model. |
| T4 − T4s at 5 tracked, detail | shuffles 0 to 3: −0.0192, −0.0131, −0.0240, −0.0154 (mean −0.018); independently selected shuffled arm: −0.0175 [−0.0252, −0.0104] | As above. |
| Subject accuracy − global accuracy (T1 − T0) | −0.0607 [−0.0831, −0.0410] | Subject level carries over to unseen questions. |
| Frozen subject offset − global (G1f − T0) | −0.0588 [−0.0796, −0.0402] | An offset fixed after the train block already gives almost all of that. |
| Cumulative offset − frozen offset (G1 − G1f) | −0.0022 [−0.0032, −0.0014] | Small gain from re-estimating. Also produced by a slowly improving estimate of a constant offset. |
| Recent − cumulative offset (G2 − G1) | −0.0014 [−0.0022, −0.0006]; no demonstrated difference at 25, 10, 5 | As above; does not identify subject-specific dynamics. |
| Carried state − reset each checkpoint (T4 − T4r) | +0.0031 [+0.0013, +0.0052]; −0.0001 at 25; −0.0059 and −0.0081 at 10 and 5 | Reset slightly better with many tracked questions; carried state better with few. |
| Fluid-based per-checkpoint IRT − subject accuracy (T3 − T1) | −0.1570 [−0.1750, −0.1367] | Changes item parameters, link and ability fitting together; does not isolate the contribution of item difficulty. |
| BKT − DriftIRT (T5 − T4) | −0.0025 [−0.0059, +0.0005]; −0.0055 [−0.0094, −0.0020] at h = 1 | No demonstrated difference at h = 0; BKT better one checkpoint ahead. |

Test log-loss at h = 0, whole reservoir: global accuracy 0.6772, shuffled groups 0.6803, subject accuracy 0.6165, frozen offset 0.6185, cumulative offset 0.6163, DriftIRT shuffled 0.4794, DriftIRT global 0.4771, DriftIRT per-subject 0.4670, BKT 0.4645, DriftIRT reset 0.4639, Fluid-based IRT 0.4596.

### Reading

Together with the ablation of 2026-11-06 (§10): subjects differ in level, and that level transfers to questions never tracked. Neither experiment demonstrates that a per-subject trajectory predicts better than one global trajectory on MMLU; the transfer test leans that way without resolving it. None of this licenses a statement about how the model learns, and none validates the mastery curves as descriptions of learning.

### Pilot (2026-11-09)

Baseline-only, untuned, checkpoints 0 to 74, two-way split with a fixed scored half (7,032 questions). Subject accuracy minus global accuracy −0.042 [−0.060, −0.026] with half tracked; +0.040 [+0.014, +0.066] with 5 tracked, where one checkpoint's subject accuracy is too noisy. Global trend plus cumulative subject offset beat global at every budget (−0.040 to −0.017). The pilot motivated the three-way split and the frozen-offset comparator. Full table in the spec, §6.

### Files

Final tables and figure: `docs/results/transfer/`, copied unchanged on 2026-12-04 from `data/processed/transfer/results/`, where the analysis wrote them (`contrasts.csv`, `ladder.csv`, `per_seed.csv`, `shuffle_seeds.csv`, `calibration.csv`, `selection.csv`, `analysis.txt`, `run_info.json`, `heldout_transfer.png`). Raw final outputs: 60 `transfer_evaluation_*_final.parquet` files with sidecars in `data/processed/transfer/` (not tracked), checksums in `docs/results/transfer/final_raw_SHA256SUMS`. Split manifests and shuffle mappings: `data/processed/transfer/manifests/`. Development tables from before the freeze: `data/processed/transfer/results_dev_prefreeze/`.

### Follow-ups

1. Independent re-implementation from the frozen design (owner as assigned).
2. Commit the transfer code, tests and result tables.
3. Second stage: ARC and HellaSwag questions as unseen targets.
4. Coarser groupings (the four MMLU categories, or clusters of questions by response pattern) in both the ablation and the transfer test.

## 12. Earlier-cutoff robustness check of the h = 5 and h = 20 results (2026-11-16)

**Note added 2026-12-03.** The T-SKIRT rows in this section came from a T-SKIRT fit with two numerical defects (§13). They are superseded and have not been recomputed; the horizon-1 rerun of §13 does not restore their conclusions. The other rows are unaffected by the T-SKIRT defects. Their DriftIRT rows used an update with a fixed number of steps; solving that update to convergence changed no reading at horizon 1 on six models (§13) and was not rechecked at horizons 5 and 20.

Follow-up 1 of §10. Design, run record and full tables: `docs/superpowers/specs/2026-11-16-reselection.md`, `docs/results/reselection/`; code `scripts/reselect.py`, `scripts/analyze_reselection.py` (3 tests). Not yet committed.

**What was done.** Every setting was re-chosen at horizon 1 on targets 36 to 54 (19 targets, declared before any score on that window was computed), from the stored grids, with a declared rule for extending a grid when the choice sits on its edge. With selection data ending at 54 and the earliest test origin at 55, no selection observation is later than a test forecast origin.

**Selection.** The bar (`rho` 0.9), T-SKIRT and the skill-anchored BKT are unchanged. DriftIRT changes from `q_theta` 0.01, prior variance 1 to `q_theta` 0.002, prior variance 0.5 (window log-loss 0.3626 against 0.3630). The Fluid-anchored BKT changes from `kappa` 1 to `kappa` 0.2 (0.3648 against 0.3674): its grid {1, 5, 20, 100} stopped one step short, and 0.2 would also have been chosen on targets 56 to 74 had it been in the grid. A first extension to 0.3 was run by mistake and corrected in review; the design records it.

**Test block, model minus the bar on log-loss, 95% interval.**

| Model | h = 1 | h = 5 | h = 20 |
|---|---|---|---|
| DriftIRT, re-chosen | −0.0116 [−0.0142, −0.0083] | −0.0106 [−0.0141, −0.0058] | −0.0087 [−0.0130, −0.0038] |
| BKT, Fluid anchor, re-chosen (`kappa` 0.2) | −0.0082 [−0.0131, −0.0002] | −0.0035 [−0.0087, +0.0052] | +0.0022 [−0.0036, +0.0110] |
| BKT, skill anchor (unchanged) | −0.0070 [−0.0126, +0.0023] | −0.0021 [−0.0085, +0.0081] | +0.0031 [−0.0020, +0.0112] |
| T-SKIRT (unchanged) | +0.0579 [+0.0440, +0.0727] | +0.0560 [+0.0473, +0.0634] | +0.0816 [+0.0682, +0.0911] |

**Reading.** DriftIRT's log-loss advantage over the bar persists at all three horizons, with no demonstrated AUC difference. T-SKIRT loses. The skill-anchored BKT shows no demonstrated log-loss difference. The extended Fluid-anchored BKT shows an h = 1 log-loss advantage whose interval narrowly excludes zero, with no demonstrated AUC advantage and no demonstrated difference at h = 5 and 20; this is exploratory.

**Status of the labels.** This is an earlier-cutoff robustness check, not a clean forecast: the grids were shaped on targets 56 to 74, the test block had been examined, and the intervals are unadjusted. It removes one defect of the h = 5 and h = 20 tables of §10, settings chosen on a window later than some forecast origins. The h = 1 result of §10 remains the headline. The §10 rows for the earlier DriftIRT and Fluid-anchored BKT settings keep their original provenance and caveat, and the tokens-clock comparisons were not re-selected. A broader window (targets 2 to 54, declared as sensitivity only) selects different settings for the bar, DriftIRT and the skill-anchored BKT, and keeps `kappa` 1 for the Fluid anchor; no test comparison was run under that window's settings as a set.

---

## 13. Six-model comparison at horizon 1 (2026-11-20 to 2026-12-04)

Follow-up to the Nov 16 advisor meeting (`meetings/2026-11-16-advisor.md`). Design, disclosures, run records and full tables: `docs/superpowers/specs/2026-11-20-six-model-comparison.md`, `docs/results/six_models/`; figure `docs/figures/six_models_h1.png`; code `scripts/analyze_six_models.py`, `scripts/plot_six_models.py`, `scripts/run_six_tskirt.sh`, `scripts/run_six_bkt.sh`, `scripts/check_driftirt.py`, `scripts/check_recalibration.py`.

**What was done.** The horizon-1 walk-forward of §10 was run on all six Fluid models with intermediate checkpoints (OLMo-2 7B, OLMo-1 7B, Pythia 6.9B, Pythia 2.8B, Amber 7B, K2 65B), MMLU only. Each model has its own blocks: the last 20% of its checkpoints is the test block and the 20% before it the validation block. Each learner family has one grid, the same for all six models, and one setting per model is chosen on that model's validation block. Everything is exploratory and the intervals are unadjusted.

**The two baselines, as agreed after the meeting.** "Baseline" is the item average with equal weights. "Baseline*" is the item average with recency weights, half-life 8 checkpoints. Both keep the one pseudo-observation of smoothing used all along (`alpha` = 1); rows without it (`alpha` = 0) are reported as a sensitivity check. Against them every log-loss reading of a DriftIRT, T-SKIRT or "BKT without recency" row is the same (better, worse or no demonstrated difference), though the sizes change. Three readings of the BKT row do change; see the BKT paragraph below.

**Numerical corrections made on the way.** T-SKIRT had two defects (spec §7). Its ability solver took 30 undamped steps without a convergence check; it is now a bracketed root solve. Its recalibration fit took a fixed number of undamped Newton steps and did not reach its optimum; it is now a damped Newton fit that is accepted only when two stationarity checks pass, and a run stops if one fit fails. DriftIRT's update was checked against the same update solved to convergence and recomputed with it; the selected settings did not change, test log-loss moved by at most 0.000003 and no reading changed (spec §10, §11).

**BKT, added 2026-12-04.** Grid of 8 settings fixed before the run (spec §13): `kappa` in {0.1, 1} × `rho` in {0.9, 1.0} × anchor in {skill, Fluid}. Two rows per model: "BKT", the best of the 8 on validation, and "BKT without recency", the best of the 4 with `rho` = 1.0. The run was made by Ronak with Bhagyesh's unchanged `bkt.py`. Bhagyesh had run one of the 8 settings on all six models the day before (`docs/results/bkt_all_models/` on his branch), on another machine. For that setting the two runs agree on the pooled log-loss of every block to within 0.00006, but not slice by slice: 96 of 25,080 (checkpoint, subject) slices differ by more than 0.000001 and 15 by more than 0.01.

**Test-block log-loss.** Every learner row at its selected setting.

| Model       | Checkpoints | Baseline | Baseline* | DriftIRT | BKT    | BKT without recency | T-SKIRT | T-SKIRT, learned discrimination |
| ----------- | ----------- | -------- | --------- | -------- | ------ | ------------------- | ------- | ------------------------------- |
| OLMo-2 7B   | 94          | 0.3747   | 0.3146    | 0.3050   | 0.3095 | 0.3532              | 0.3462  | 0.3385                          |
| OLMo-1 7B   | 83          | 0.4862   | 0.3414    | 0.3184   | 0.3306 | 0.4394              | 0.4393  | 0.4169                          |
| Pythia 6.9B | 78          | 0.4217   | 0.3072    | 0.2843   | 0.2957 | 0.4253              | 0.4289  | 0.4175                          |
| Pythia 2.8B | 78          | 0.4056   | 0.2998    | 0.2832   | 0.3023 | 0.4048              | 0.4108  | 0.4050                          |
| Amber 7B    | 73          | 0.4504   | 0.3923    | 0.3928   | 0.3963 | 0.4537              | 0.4614  | 0.4656                          |
| K2 65B      | 46          | 0.2836   | 0.2264    | 0.1931   | 0.2050 | 0.2801              | 0.2578  | 0.2465                          |

**Paired differences from Baseline* on the test block (log-loss, 95% interval).** Negative means the row is better than Baseline*. "n.d." = no demonstrated difference.

| Model       | DriftIRT − Baseline*             | T-SKIRT − Baseline*        | T-SKIRT, learned discrimination − Baseline* |
| ----------- | -------------------------------- | -------------------------- | ------------------------------------------- |
| OLMo-2 7B   | −0.0097 [−0.0127, −0.0062]       | +0.0315 [+0.0275, +0.0356] | +0.0239 [+0.0162, +0.0331]                  |
| OLMo-1 7B   | −0.0230 [−0.0274, −0.0187]       | +0.0978 [+0.0888, +0.1099] | +0.0755 [+0.0639, +0.0887]                  |
| Pythia 6.9B | −0.0228 [−0.0266, −0.0189]       | +0.1217 [+0.1091, +0.1339] | +0.1103 [+0.0983, +0.1220]                  |
| Pythia 2.8B | −0.0167 [−0.0198, −0.0135]       | +0.1110 [+0.0938, +0.1247] | +0.1051 [+0.0868, +0.1197]                  |
| Amber 7B    | +0.0005 [−0.0004, +0.0014], n.d. | +0.0692 [+0.0607, +0.0770] | +0.0733 [+0.0670, +0.0790]                  |
| K2 65B      | −0.0332 [−0.0347, −0.0318]       | +0.0314 [+0.0211, +0.0439] | +0.0201 [+0.0072, +0.0358]                  |

**BKT rows: paired differences on the test block (log-loss, 95% interval).** Negative means the BKT row is better than the baseline named.

| Model       | BKT − Baseline*                  | BKT − Baseline             | BKT without recency − Baseline* | BKT without recency − Baseline   |
| ----------- | -------------------------------- | -------------------------- | ------------------------------- | -------------------------------- |
| OLMo-2 7B   | −0.0051 [−0.0111, +0.0043], n.d. | −0.0652 [−0.0782, −0.0461] | +0.0386 [+0.0315, +0.0441]      | −0.0216 [−0.0277, −0.0157]       |
| OLMo-1 7B   | −0.0109 [−0.0153, −0.0054]       | −0.1557 [−0.1719, −0.1405] | +0.0979 [+0.0738, +0.1329]      | −0.0468 [−0.0769, −0.0110]       |
| Pythia 6.9B | −0.0114 [−0.0154, −0.0067]       | −0.1259 [−0.1403, −0.1113] | +0.1181 [+0.0983, +0.1379]      | +0.0036 [−0.0086, +0.0164], n.d. |
| Pythia 2.8B | +0.0025 [−0.0070, +0.0138], n.d. | −0.1032 [−0.1234, −0.0787] | +0.1049 [+0.0911, +0.1183]      | −0.0008 [−0.0064, +0.0065], n.d. |
| Amber 7B    | +0.0041 [−0.0031, +0.0136], n.d. | −0.0541 [−0.0641, −0.0439] | +0.0614 [+0.0494, +0.0769]      | +0.0032 [−0.0020, +0.0122], n.d. |
| K2 65B      | −0.0214 [−0.0239, −0.0183]       | −0.0786 [−0.0837, −0.0731] | +0.0538 [+0.0479, +0.0591]      | −0.0035 [−0.0069, −0.0003]       |

**Reading.**

- Recency weighting is the largest step in every model: Baseline* is 0.057 to 0.145 below Baseline on test log-loss.
- DriftIRT is below Baseline* on log-loss in five models and shows no demonstrated difference on Amber. Against the `alpha` = 0 version of Baseline* its advantage is 37% to 63% of the figure above in those five models.
- T-SKIRT has higher log-loss and lower AUC than Baseline* in all six models, in both rows. Against the equal-weight Baseline the primary row is better on log-loss in OLMo-2, OLMo-1 and K2 and worse in the two Pythia models and Amber.
- Among the learner families evaluated here, DriftIRT has lower test log-loss than Baseline* in five models; Amber shows no demonstrated difference, which is not the same as showing the two are equal. Why the families differ is not established by this table.
- BKT has lower test log-loss than the equal-weight Baseline in all six models (by 0.054 to 0.156). Against Baseline* it is lower in three models (OLMo-1, Pythia 6.9B, K2; by 0.011 to 0.021) and shows no demonstrated difference in the other three. That reading depends on the baseline's smoothing: against Baseline* with `alpha` = 0, BKT is lower only in K2, shows no demonstrated difference in four models and is higher in Pythia 2.8B. On AUC against Baseline* it is higher in two models, lower in two and shows no demonstrated difference in two.
- BKT without recency has higher test log-loss than Baseline* in all six models (by 0.039 to 0.118). Against the equal-weight Baseline, the comparison in which neither side has recency, it is lower in three models (OLMo-2, OLMo-1, K2) and shows no demonstrated difference in the other three. In every model the BKT setting chosen on validation has `rho` = 0.9, so BKT's standing against Baseline* comes with its recency weighting, not without it.
- DriftIRT's test log-loss is below BKT's in all six models. That is a comparison of point estimates: no paired difference between two learner rows was specified or computed.

**Limits.**

- Every selected setting, in every family and model, is at an end of its grid. The grids were fixed before the runs and not extended, so "selected" means best in the grid. For T-SKIRT the end reached is the weakest prior on the item offsets in the grid; what a weaker one would give is not known. The BKT grid has two values per dial, so every BKT setting is at an end by construction; the chosen `kappa` is 0.1, the smaller value, in all six models.
- BKT's fit stops after 50 iterations or at its tolerance, and the run does not record which. BKT has not been through numerical checks like those made for T-SKIRT and DriftIRT. The slices that differ between the two machines (above) show that some fits depend on floating-point details; the pooled scores did not move by more than 0.00006.
- One of the eight BKT settings had been scored on the test block of every model before the grid was entered in the spec (spec §13, disclosures). In Pythia 2.8B the validation block chooses a different setting (Fluid anchor) from that one, with test log-loss 0.3023 against 0.2878; the choice is not revisited.
- The learned-discrimination T-SKIRT fit is a stationary point reached from a zero start, not a global optimum.
- Six models from four families with different checkpoint spacing: no ordering by size or family is claimed.
- The test blocks are not untouched. The exposures are listed in spec §5 (among them: the T-SKIRT grid was settled after the six-model DriftIRT test results had been seen, and DriftIRT's test rows were scored twice because of the numerical correction).
- DAS3H is not in the table yet.

**Superseded.** The horizon-1 T-SKIRT figures for OLMo-2 in §10 and §12 (test log-loss 0.3745, 0.058 above the bar used then) came from the defective fit and are superseded by the OLMo-2 row above. The new comparison also places T-SKIRT above the recency-weighted baseline. Its reported gap is smaller, but the selected T-SKIRT configuration and the baseline definition changed as well, so this comparison does not isolate the solver corrections. The T-SKIRT rows at horizons 5 and 20, on the tokens-seen clock and in the reselection check have not been recomputed, and this run does not restore their conclusions.

**Follow-ups.**

1. BKT rows: done 2026-12-04 (spec §13).
2. DAS3H definition and rows (Aniket).
3. Tell the team and the advisor about the two T-SKIRT defects and the corrected result (wording in spec §12, statement of 2026-12-04).
4. The T-SKIRT rows at horizons 5 and 20 are not being recomputed. The advisor's decision of 2026-11-16 keeps the comparison at horizon 1 for now (`meetings/2026-11-16-advisor.md`), so those rows stay marked as superseded.

---

## 14. Held-out items, transfer and chance-adjusted forgetting (2026-11-16)

### Same-checkpoint held-out-item diagnosis

`scripts/run_heldout.py` divides OLMo-2 MMLU items deterministically within each of the 57
subjects (seed 0): 7,020 fit items and 7,022 held-out items. T-SKIRT sees only fit-item responses
through each checkpoint and uses Fluid's externally fitted 2PL item parameters; held-out answers
are scored at that same checkpoint. This is a within-checkpoint diagnosis, not a future-time
forecast. The `nu` value is selected on the validation block, then reported once on the test block.

At `nu=0.3`, test log-loss is 0.466 and mean within-subject AUC is 0.846 on held-out items. The
same-checkpoint skill-mean control has log-loss 0.622 and AUC 0.500; the global-mean control has
0.677 and 0.500. The external item parameters plus the fitted per-subject trajectories therefore
generalize beyond the items used to fit them, conditional on those item calibrations.

### Transfer to other benchmarks

For ARC-Challenge, HellaSwag and WinoGrande, a linear calibration from the mean fitted MMLU
ability trajectory to each benchmark's accuracy is fit using train-block checkpoints only; later
checkpoints are held out for scoring. The test-block log-losses for the trajectory transfer are
0.680, 0.497 and 0.551, respectively, versus 0.681, 0.498 and 0.551 for the train-prevalence
control. A control mapping raw MMLU fit-item accuracy transfers better (0.674, 0.491 and 0.545).
These weak gains do not support useful cross-benchmark transfer from the fitted ability summary.
All three transfer predictors output one probability per benchmark/checkpoint, so their AUC is
0.5 by construction; this test evaluates benchmark-level accuracy calibration, not item ranking.
Full per-checkpoint scores are in `docs/results/heldout/`.

### Chance-adjusted forgetting rerun

Re-running `scripts/run_forgetting.py --chance-check` with the MMLU answer key finds five
selection-adjusted peak-to-final drops, as before. The gold-letter analysis classifies the Amber
professional-medicine drop and all three Pythia drops as position bias. OLMo-1
`moral_scenarios` remains distinct: its 0.124 accuracy drop is reduced by only 0.022 after the
letter adjustment, leaving a 0.102 residual; the position-bias flag is false. This is evidence of
a subject-specific behavioral drop, not by itself proof of latent forgetting. Reproducible tables
are written to the gitignored `data/processed/forgetting_peak_to_final.parquet` and
`data/processed/forgetting_chance_check.parquet`.
