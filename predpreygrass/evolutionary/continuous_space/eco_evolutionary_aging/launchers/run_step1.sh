#!/usr/bin/env bash
# Step 1 main runs + analysis (DESIGN.md, pre-registered). Run from anywhere,
# e.g. under systemd-run --user:
#   systemd-run --user --unit aging-step1 bash $PWD/predpreygrass/evolutionary/continuous_space/eco_evolutionary_aging/launchers/run_step1.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
PY="${PY:-/home/doesburg/Projects/PredPreyGrass/.conda/bin/python}"
OUT="$HERE/../results/step1"
WORKERS="${WORKERS:-4}"
M=predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT"
"$PY" -m "$M" run "$OUT" --workers "$WORKERS"
"$PY" -m "$M" analyze "$OUT" > "$OUT/analyze_stdout.json"
echo "step 1 done: $OUT/summary.json"
