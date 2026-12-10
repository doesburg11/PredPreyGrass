#!/usr/bin/env bash
# Pair 2 of RESULTS.md section 4, run at the user's request after pair 1 was
# stopped at the halfway check (section 4.4). Outside the registration: the
# halfway reading is taken but never stops the runs.
#
#   kin_pair2_run.sh
#
# 1. Waits until the aging_family_provisioning training runs have exited and
#    the GPU has at least 8 GB free.
# 2. Starts the two training units (families = share 0, families_all = share 1),
#    3,000 iterations each, 14 env runners each.
# 3. At iteration 1,500: plays true and fake labels, 100 episodes, seeds
#    3000-3099, and runs the halfway check (recorded, not acted on).
# 4. After both runs finish: plays the final checkpoints with true and fake
#    labels, 200 episodes, seeds 4000-4199, and runs the final tests.
set -euo pipefail

REPO=/home/doesburg/Projects/PredPreyGrass
PY=$REPO/.conda/bin/python
M=predpreygrass.non_evolutionary.continuous_space.family_reward_continuous
MOD=$REPO/predpreygrass/non_evolutionary/continuous_space/family_reward_continuous
OUT=$MOD/analysis/results/kin_pair2
LOGS=$MOD/analysis/results
CONTROL_UNIT=kin4-pair2-control SHARED_UNIT=kin4-pair2-shared
mkdir -p "$OUT"
cd "$REPO"

echo "waiting for the aging runs to finish: $(date)"
while pgrep -f "aging_family_provisioning.train_kin" > /dev/null; do sleep 120; done
until (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) >= 8000 )); do sleep 120; done
echo "GPU free, starting pair 2: $(date)"

AFTER=$(date +%s)
systemd-run --user --unit $CONTROL_UNIT --working-directory="$REPO" \
    -p StandardOutput=file:$LOGS/kin4-pair2-control.log -p StandardError=inherit \
    "$PY" -m $M.train_family families
systemd-run --user --unit $SHARED_UNIT --working-directory="$REPO" \
    -p StandardOutput=file:$LOGS/kin4-pair2-shared.log -p StandardError=inherit \
    "$PY" -m $M.train_family families_all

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

check_alive() {
    for unit in $CONTROL_UNIT $SHARED_UNIT; do
        if ! systemctl --user is-active --quiet $unit; then
            echo "training unit $unit is no longer running before $1" | tee "$OUT/error.txt"
            exit 1
        fi
    done
}

play() {  # checkpoint, label (true|fake), name, episodes, seed
    extra=()
    [[ $2 == fake ]] && extra=(--set family_fake_labels=true)
    "$PY" -m $M.measure_families --checkpoint "$1" --episodes "$4" --seed "$5" \
        --workers 8 "${extra[@]}" --out "$OUT/$3_$2.json" > /dev/null
}

# Halfway reading (not acted on).
until [[ -d $CONTROL/checkpoint/iter_001510 && -d $SHARED/checkpoint/iter_001510 ]]; do
    check_alive "iteration 1,510"; sleep 120
done
echo "iteration 1,500 saved in both runs: $(date)"
for arm in control shared; do
    run=$CONTROL; [[ $arm == shared ]] && run=$SHARED
    play "$run/checkpoint/iter_001500" true halfway_$arm 100 3000
    play "$run/checkpoint/iter_001500" fake halfway_$arm 100 3000
done
"$PY" -m $M.analysis.kin_training halfway \
    --control-true "$OUT/halfway_control_true.json" --control-fake "$OUT/halfway_control_fake.json" \
    --shared-true "$OUT/halfway_shared_true.json" --shared-fake "$OUT/halfway_shared_fake.json" \
    --out "$OUT/halfway.json"
echo "halfway decision (recorded, not acted on): $("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['decision'])" "$OUT/halfway.json") ($(date))"

# Final.
while systemctl --user is-active --quiet $CONTROL_UNIT || systemctl --user is-active --quiet $SHARED_UNIT; do sleep 120; done
for unit in $CONTROL_UNIT $SHARED_UNIT; do
    result=$(systemctl --user show -p Result --value $unit)
    if [[ $result != success ]]; then
        echo "training unit $unit ended with result $result" | tee "$OUT/error.txt"; exit 1
    fi
done
grep -q "iter 3000/3000" "$LOGS/kin4-pair2-control.log" && grep -q "iter 3000/3000" "$LOGS/kin4-pair2-shared.log" \
    || { echo "a run did not reach iteration 3,000" | tee "$OUT/error.txt"; exit 1; }
echo "both runs finished: $(date)"
for arm in control shared; do
    run=$CONTROL; [[ $arm == shared ]] && run=$SHARED
    play "$run/checkpoint" true final_$arm 200 4000
    play "$run/checkpoint" fake final_$arm 200 4000
done
"$PY" -m $M.analysis.kin_training final \
    --control-true "$OUT/final_control_true.json" --control-fake "$OUT/final_control_fake.json" \
    --shared-true "$OUT/final_shared_true.json" --shared-fake "$OUT/final_shared_fake.json" \
    --out "$OUT/final.json"
echo "pair 2 done: $(date)"
