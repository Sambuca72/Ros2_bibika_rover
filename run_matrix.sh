#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${AUTORACE_WORKSPACE:-"$HOME/autorace_ws"}
runner=${AUTORACE_RUNNER:-"$project/run_environment.sh"}
output="$workspace/runtime/matrix-$(date +%Y%m%d-%H%M%S)"
if (( $# )) && [[ $1 != -- ]]; then
    output=$1
    shift
fi
if (( $# )); then
    if [[ $1 != -- ]]; then
        echo "Usage: $0 [output-directory] [-- DRIVER_ARGS...]" >&2
        exit 2
    fi
    shift
fi
mkdir -p "$output" "$workspace/runtime"
exec 8>"$workspace/runtime/autorace-matrix.lock"
if ! flock -n 8; then
    echo "Another matrix is using this simulator workspace." >&2
    exit 1
fi
export ROS_DOMAIN_ID=${AUTORACE_MATRIX_ROS_DOMAIN_ID:-84}
export GZ_PARTITION=${GZ_PARTITION:-autorace_matrix_$$}
sim_pid=
trial_pid=

stop_simulator() {
    [[ -n $sim_pid ]] || return 0
    kill -TERM -- "-$sim_pid" 2>/dev/null || true
    for (( poll = 0; poll < 20; poll++ )); do
        kill -0 -- "-$sim_pid" 2>/dev/null || break
        sleep 0.25
    done
    kill -KILL -- "-$sim_pid" 2>/dev/null || true
    wait "$sim_pid" 2>/dev/null || true
    sim_pid=
}
cleanup() {
    if [[ -n $trial_pid ]]; then
        kill -TERM "$trial_pid" 2>/dev/null || true
        wait "$trial_pid" 2>/dev/null || true
    fi
    stop_simulator
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
seed=2026

for first in left right; do
    for occupied in left right; do
        stem="$output/$first-$occupied"
        setsid "$runner" ros2 launch robot_bringup autorace_2026.launch.py rviz:=false \
            > "$stem.simulator.log" 2>&1 &
        sim_pid=$!
        ready=false
        for (( try = 0; try < 18; try++ )); do
            kill -0 "$sim_pid" 2>/dev/null || break
            if timeout 4 "$runner" ros2 topic echo --once --qos-reliability best_effort \
                    /odom nav_msgs/msg/Odometry --field child_frame_id >/dev/null 2>&1; then
                ready=true
                break
            fi
        done
        if [[ $ready != true ]]; then
            echo "Gazebo did not publish odometry. See $stem.simulator.log" >&2
            exit 1
        fi

        echo "Running first block $first, occupied bay $occupied (seed $seed)"
        AUTORACE_RUNNER="$runner" "$project/run_trial.sh" "$first" "$occupied" "$stem.json" "$seed" -- "$@" &
        trial_pid=$!
        wait "$trial_pid"
        trial_pid=
        stop_simulator
        seed=$((seed + 1))
    done
done
