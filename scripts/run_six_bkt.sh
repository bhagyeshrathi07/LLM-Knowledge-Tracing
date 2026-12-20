#!/usr/bin/env bash
# Six-model BKT run, as frozen in docs/superpowers/specs/2026-11-20-six-model-comparison.md
# (section 13). Run from the repository root:
#
#     bash scripts/run_six_bkt.sh
#
# 24 jobs (per model: skill anchor and Fluid anchor, each at kappa 0.1 and at kappa 1; every
# job runs rho 0.9 and rho 1.0), at most eight at a time with one thread each. The models
# with the longest runs come first so that the eight slots stay full.
# Do not edit src/llm_kt or scripts/run_models.py while it runs: a job whose sources change
# before it finishes writes nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPEC=docs/superpowers/specs/2026-11-20-six-model-comparison.md
OUT=docs/results/six_models
LOGS=data/processed/logs
SNAP=data/processed/six_models_source_snapshots/$(date +%Y-%m-%d_%H%M)_bkt_before_run.tar.gz
mkdir -p "$OUT" "$LOGS" "$(dirname "$SNAP")"

# what is being run: the spec as it stands and a copy of the source tree
{ sha256sum "$SPEC"; date -Iseconds; } > "$OUT/spec_sha256_at_bkt_run.txt"
tar czf "$SNAP" src/llm_kt scripts tests pyproject.toml "$SPEC"
{ sha256sum "$SNAP"; git rev-parse HEAD; date -Iseconds; } > "$OUT/source_snapshot_bkt_sha256.txt"

RUN=".venv/bin/python scripts/run_models.py --benchmarks mmlu --horizon 1 --predictors bkt --rho 0.9 1.0 --theta-lo -2 --theta-hi 1"
JOBS=()
for M in pythia-7b pythia-3b olmo1-7b olmo2-7b amber-7b k2-65b; do
  for A in skill fluid; do
    for K in 0.1 1; do
      TAG=six_bkt_${A}_k${K}_$M
      JOBS+=("$RUN --models $M --anchor $A --kappa $K --tag $TAG > $LOGS/$TAG.log 2>&1")
    done
  done
done
STATUS=0
printf '%s\n' "${JOBS[@]}" | xargs -P 8 -I{} bash -c '{}' || STATUS=$?

echo "Finished $(date -Iseconds). Result files written:"
grep -l "^Wrote .* rows to" "$LOGS"/six_bkt_*.log | wc -l
echo "of ${#JOBS[@]}. Any problems:"
grep -H "Error\|Traceback\|did not converge\|changed while" "$LOGS"/six_bkt_*.log || echo "none"
if [ "$STATUS" -ne 0 ]; then
  echo "At least one job exited with an error (xargs status $STATUS)."
  exit "$STATUS"
fi
