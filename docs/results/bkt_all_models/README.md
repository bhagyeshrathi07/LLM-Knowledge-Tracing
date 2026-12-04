# BKT on all six models, horizon 1

Run on 2026-12-03. One BKT setting, the skill-anchored setting selected on the OLMo-2 validation
block (`kappa` 0.1, `rho` 0.9), scored on MMLU for every Fluid model at horizon 1, with
`item_mean` and `skill_mean` on identical rows. The setting was chosen on OLMo-2 only; the other
five models are scored with it as is, with no per-model selection.

Command (one process per model, run in parallel on an 8-core M1 laptop, then concatenated):

```bash
for m in amber-7b k2-65b olmo1-7b olmo2-7b pythia-3b pythia-7b; do
  PYTHONPATH=src python scripts/run_models.py --models $m --benchmarks mmlu \
      --predictors bkt item_mean skill_mean --anchor skill --kappa 0.1 --rho 0.9 \
      --horizon 1 --tag bkt_all_$m &
done; wait
```

Wall time per model with all six running at once: K2 104 s, Amber 471 s, OLMo-2 544 s,
OLMo-1 651 s, Pythia-2.8B 908 s, Pythia-6.9B 937 s. Whole run about 16 min.

Files:

| File                        | Contents                                                              |
| --------------------------- | --------------------------------------------------------------------- |
| `models_bkt_all_h1.parquet` | per (model, target checkpoint, skill) scores, three predictors        |
| `h1_scores_{all,val,test}.csv` | pooled log-loss, Brier, accuracy, AUC per model and predictor      |
| `h1_bkt_minus_item_mean.csv` | mean paired difference BKT minus item_mean over slices, val and test |
| `summary.txt`               | the three tables and the paired differences as printed                |

Test-block log-loss, BKT vs item_mean (lower is better):

| Model     | BKT   | item_mean | Slices where BKT is better |
| --------- | ----- | --------- | -------------------------- |
| amber-7b  | 0.396 | 0.450     | 82%                        |
| k2-65b    | 0.244 | 0.284     | 77%                        |
| olmo1-7b  | 0.331 | 0.486     | 97%                        |
| olmo2-7b  | 0.310 | 0.375     | 95%                        |
| pythia-3b | 0.288 | 0.406     | 90%                        |
| pythia-7b | 0.296 | 0.422     | 96%                        |

BKT beats item_mean on log-loss and within-skill AUC for every model on both the validation and
the test block. No bootstrap standard errors here; `scripts/analyze_bkt.py` computes them but is
OLMo-2 only (`FOCUS_MODEL`). The OLMo-2 rows reproduce `docs/results/bkt/` exactly.
