#!/usr/bin/env bash
# Step 1 / 1b main runs + analysis (DESIGN.md, pre-registered); DESIGN=1b for
# the wider activation range. Run from anywhere,
# e.g. under systemd-run --user:
#   systemd-run --user --unit aging-step1b -E DESIGN=1b -E WORKERS=8 bash $PWD/predpreygrass/evolutionary/continuous_space/eco_evolutionary_aging/launchers/run_step1.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
PY="${PY:-/home/doesburg/Projects/PredPreyGrass/.conda/bin/python}"
DESIGN="${DESIGN:-1}"
OUT="$HERE/../results/step$DESIGN"
WORKERS="${WORKERS:-4}"
M=predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT"
"$PY" -m "$M" run "$OUT" --workers "$WORKERS" --design "$DESIGN"
"$PY" -m "$M" analyze "$OUT" --design "$DESIGN" > "$OUT/analyze_stdout.json"
echo "step $DESIGN done: $OUT/summary.json"
