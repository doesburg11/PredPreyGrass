#!/usr/bin/env bash
# Rung 0 gate (DESIGN.md): kin records for the final checkpoints of
# eco_evolutionary_deer_stag_hunt's section 3 main runs, 50 episodes each, then
# each arm pooled. Run from anywhere, e.g. under systemd-run --user:
#   systemd-run --user --unit kin-rung0 bash $PWD/predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection/launchers/run_gate.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
STAG="$ROOT/predpreygrass/evolutionary/continuous_space/eco_evolutionary_deer_stag_hunt/runs"
OUT="$HERE/../runs/rung0"
WORKERS="${WORKERS:-10}"
M=predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0
cd "$ROOT"
for arm in L B; do
  for k in 1 2 3 4 5 6; do
    run="main3_${arm}${k}"
    [ -d "$STAG/$run/checkpoint" ] || { echo "missing $STAG/$run/checkpoint" >&2; exit 1; }
    if [ ! -f "$OUT/$run/gate.json" ]; then
      python -m "$M" checkpoint "$STAG/$run/checkpoint" 50 "$OUT/$run" --workers "$WORKERS"
    fi
  done
  python -m "$M" analyse "$OUT/arm_${arm}" --from $(for k in 1 2 3 4 5 6; do echo "$OUT/main3_${arm}${k}"; done)
done
echo "gate (decided by arm L):"; cat "$OUT/arm_L/gate.json"
