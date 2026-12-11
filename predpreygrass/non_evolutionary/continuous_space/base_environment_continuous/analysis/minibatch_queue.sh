#!/bin/bash
# Minibatch test (RESULTS.md, section 4): three pairs, run one pair at a time.
# Each pair trains minibatch 1024 (arm A) and 4096 (arm B) side by side,
# then plays each final checkpoint for 50 seeded episodes. The queue stops
# when a run or evaluation fails (killing a still-running sibling), or when
# a pair misses a bar that no later pair can make up (the kill rule).
# Launch with systemd-run from the repository root (see RESULTS.md).
set -u
REPO=/home/doesburg/Projects/PredPreyGrass
PY=${MB_PY:-$REPO/.conda/bin/python}  # Overridable for testing.
PKG=predpreygrass.non_evolutionary.continuous_space.base_environment_continuous
RUNS=${MB_RUNS:-$REPO/predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/runs}
cd "$REPO"

shopt -s nullglob
existing=("$RUNS"/train_mb0* "$RUNS"/final_check_mb0* "$RUNS"/time_mb0* "$RUNS"/minibatch_*)
if [ ${#existing[@]} -gt 0 ]; then
    echo "outputs of an earlier attempt exist (${existing[*]}): move them away first"; exit 1
fi

train() {  # label minibatch log: train, and record start and end times.
    local start; start=$(date +%s.%N)
    $PY -m $PKG.analysis.minibatch_run "$2" > "$3" 2>&1
    local status=$?
    echo "$start $(date +%s.%N)" > "$RUNS/time_$1.txt"
    return $status
}

wait_pair() {  # pid_a pid_b: 0 when both exit 0; at the first failure
    # stop the other (and the python under it) and return 1. `wait PID`
    # returns a job's status even after it has ended, so no failure is missed.
    local pids=("$1" "$2") finished=(0 0) left=2 i j status
    while :; do
        for i in 0 1; do
            [ ${finished[$i]} -eq 1 ] && continue
            kill -0 ${pids[$i]} 2>/dev/null && continue
            wait ${pids[$i]}; status=$?
            finished[$i]=1; left=$((left - 1))
            if [ $status -ne 0 ]; then
                echo "$(date '+%F %T') pid ${pids[$i]} failed with exit $status: stopping the other"
                for j in 0 1; do
                    if [ ${finished[$j]} -eq 0 ]; then
                        pkill -P ${pids[$j]}; kill ${pids[$j]} 2>/dev/null
                    fi
                done
                wait
                return 1
            fi
        done
        [ $left -eq 0 ] && return 0
        sleep ${MB_POLL:-10}
    done
}

checkpoint_of() {  # The run folder printed by train.py in this log, plus /checkpoint.
    local dir
    dir=$(grep -m1 "source code and settings saved to" "$1" | sed 's/.*saved to //; s#/source_code$##')
    [ -n "$dir" ] && [ -d "$dir/checkpoint" ] && echo "$dir/checkpoint"
}

for pair in "mb01 mb02" "mb03 mb04" "mb05 mb06"; do
    set -- $pair
    A=$1 B=$2
    stamp=$(date +%Y-%m-%d_%H-%M-%S)
    log_a="$RUNS/train_${A}_$stamp.log" log_b="$RUNS/train_${B}_$stamp.log"
    echo "$(date '+%F %T') pair $A/$B started"
    train $A 1024 "$log_a" &
    pid_a=$!
    sleep ${MB_GAP:-20}  # Separate run folders (timestamps) and Ray start-ups.
    train $B 4096 "$log_b" &
    pid_b=$!
    wait_pair $pid_a $pid_b || { echo "queue stopped"; exit 1; }
    echo "$(date '+%F %T') pair $A/$B trained"

    ck_a=$(checkpoint_of "$log_a") && ck_b=$(checkpoint_of "$log_b") || { echo "checkpoint not found"; exit 1; }
    $PY -m $PKG.analysis.final_check "$ck_a" 50 "$RUNS/final_check_$A.json" > "$RUNS/final_check_$A.txt" 2>&1 &
    pid_a=$!
    $PY -m $PKG.analysis.final_check "$ck_b" 50 "$RUNS/final_check_$B.json" > "$RUNS/final_check_$B.txt" 2>&1 &
    pid_b=$!
    wait_pair $pid_a $pid_b || { echo "final check failed: queue stopped"; exit 1; }
    echo "$(date '+%F %T') pair $A/$B final checks done"

    $PY -m $PKG.analysis.minibatch_check "$RUNS" "$RUNS/minibatch_check_$B.json" --kill-check $A $B
    status=$?
    if [ $status -eq 3 ]; then
        echo "$(date '+%F %T') pair $A/$B missed a bar: kill rule, verdict NOT MET, queue stopped"; exit 3
    elif [ $status -ne 0 ]; then
        echo "kill check failed with exit $status: queue stopped"; exit 1
    fi
done
$PY -m $PKG.analysis.minibatch_check "$RUNS" "$RUNS/minibatch_verdict.json" || { echo "verdict failed"; exit 1; }
echo "$(date '+%F %T') all pairs done"
