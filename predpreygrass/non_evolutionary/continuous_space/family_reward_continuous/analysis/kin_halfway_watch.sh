#!/usr/bin/env bash
# Halfway check of RESULTS.md section 4 for one pair, run as a systemd unit
# beside the two training units:
#
#   kin_halfway_watch.sh <pair name> <control unit> <shared unit> <started after, epoch seconds>
#
# Finds the pair's two run folders (started after the given time; share 0
# and 1 in their settings.json), waits until both have saved iteration
# 1,510 (so iteration 1,500 is complete), plays the iteration-1,500
# checkpoints with true and fake labels on seeds 3000 to 3099, runs the
# registered check, and stops both training units if it says stop.
set -euo pipefail

PAIR=$1 CONTROL_UNIT=$2 SHARED_UNIT=$3 AFTER=$4
REPO=/home/doesburg/Projects/PredPreyGrass
PY=$REPO/.conda/bin/python
M=predpreygrass.non_evolutionary.continuous_space.family_reward_continuous
MOD=$REPO/predpreygrass/non_evolutionary/continuous_space/family_reward_continuous
OUT=$MOD/analysis/results/kin_$PAIR
mkdir -p "$OUT"
cd "$REPO"

find_run() {  # share -> run folder
    for run in "$MOD"/runs/family_reward_continuous_*; do
        settings=$run/source_code/settings.json
        [[ -f $settings ]] || continue
        (( $(stat -c %Y "$settings") >= AFTER )) || continue
        if "$PY" -c "import json,sys; c=json.load(open(sys.argv[1]))['config_env']; sys.exit(0 if c.get('family_predator_share')==float(sys.argv[2]) and c.get('family_observe_kin') and not c.get('give_predator') else 1)" "$settings" "$1"; then
            echo "$run"; return 0
        fi
    done
    return 1
}

until CONTROL=$(find_run 0.0) && SHARED=$(find_run 1.0); do sleep 60; done
echo "control run: $CONTROL" | tee "$OUT/runs.txt"
echo "shared run: $SHARED" | tee -a "$OUT/runs.txt"

until [[ -d $CONTROL/checkpoint/iter_001510 && -d $SHARED/checkpoint/iter_001510 ]]; do
    for unit in "$CONTROL_UNIT" "$SHARED_UNIT"; do
        if ! systemctl --user is-active --quiet "$unit"; then
            echo "training unit $unit is no longer running before iteration 1,510" | tee "$OUT/halfway_error.txt"
            exit 1
        fi
    done
    sleep 120
done
echo "iteration 1,500 saved in both runs: $(date)"

play() {  # run, label (true|fake)
    extra=()
    [[ $2 == fake ]] && extra=(--set family_fake_labels=true)
    "$PY" -m $M.measure_families --checkpoint "$1/checkpoint/iter_001500" --episodes 100 --seed 3000 \
        --workers 8 "${extra[@]}" --out "$OUT/halfway_$3_$2.json" > /dev/null
}
play "$CONTROL" true control
play "$CONTROL" fake control
play "$SHARED" true shared
play "$SHARED" fake shared

"$PY" -m $M.analysis.kin_training halfway \
    --control-true "$OUT/halfway_control_true.json" --control-fake "$OUT/halfway_control_fake.json" \
    --shared-true "$OUT/halfway_shared_true.json" --shared-fake "$OUT/halfway_shared_fake.json" \
    --out "$OUT/halfway.json"

decision=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['decision'])" "$OUT/halfway.json")
echo "halfway decision: $decision ($(date))"
if [[ $decision == stop ]]; then
    systemctl --user stop "$CONTROL_UNIT" "$SHARED_UNIT"
    echo "stopped $CONTROL_UNIT and $SHARED_UNIT"
fi
