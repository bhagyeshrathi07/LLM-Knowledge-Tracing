#!/usr/bin/env bash
# Six-model T-SKIRT run, as frozen in docs/superpowers/specs/2026-11-20-six-model-comparison.md
# (sections 3.2, 7 and 8). Run from the repository root:
#
#     bash scripts/run_six_tskirt.sh
#
# 18 jobs (per model: fixed discrimination; learned discrimination at tau 2 and at tau 4),
# at most eight at a time with one thread each (16 cores, about 15 GB of RAM; more jobs or
# more threads per job make it slower, not faster). Expect about two hours.
# Do not edit src/llm_kt or scripts/run_models.py while it runs: a job whose sources change
# before it finishes writes nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPEC=docs/superpowers/specs/2026-11-20-six-model-comparison.md
OUT=docs/results/six_models
LOGS=data/processed/logs
SNAP=data/processed/six_models_source_snapshots/$(date +%Y-%m-%d_%H%M)_tskirt_before_run.tar.gz
mkdir -p "$OUT" "$LOGS" "$(dirname "$SNAP")"

# what is being run: the spec as it stands and a copy of the source tree
{ sha256sum "$SPEC"; date -Iseconds; } > "$OUT/spec_sha256_at_tskirt_run.txt"
tar czf "$SNAP" src/llm_kt scripts tests pyproject.toml "$SPEC"
{ sha256sum "$SNAP"; git rev-parse HEAD; date -Iseconds; } > "$OUT/source_snapshot_tskirt_sha256.txt"

RUN=".venv/bin/python scripts/run_models.py --benchmarks mmlu --horizon 1 --predictors tskirt --recalibrate --nu 0.25 0.5 1"
JOBS=()
for M in olmo2-7b olmo1-7b pythia-7b pythia-3b amber-7b k2-65b; do
  JOBS+=("$RUN --models $M --tau 4 8 16 --tag six_tskirt_fixed_$M > $LOGS/six_tskirt_fixed_$M.log 2>&1")
  JOBS+=("$RUN --models $M --tau 2 --tau-a 0.5 --tag six_tskirt_learned_tau2_$M > $LOGS/six_tskirt_learned_tau2_$M.log 2>&1")
  JOBS+=("$RUN --models $M --tau 4 --tau-a 0.5 --tag six_tskirt_learned_tau4_$M > $LOGS/six_tskirt_learned_tau4_$M.log 2>&1")
done
STATUS=0
printf '%s\n' "${JOBS[@]}" | xargs -P 8 -I{} bash -c '{}' || STATUS=$?

echo "Finished $(date -Iseconds). Result files written:"
grep -l "^Wrote .* rows to" "$LOGS"/six_tskirt_*.log | wc -l
echo "of 18. Any problems:"
grep -H "Error\|Traceback\|did not converge\|changed while" "$LOGS"/six_tskirt_*.log || echo "none"
if [ "$STATUS" -ne 0 ]; then
  echo "At least one job exited with an error (xargs status $STATUS)."
  exit "$STATUS"
fi
