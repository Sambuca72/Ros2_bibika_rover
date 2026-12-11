#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 first-block occupied-bay output.json [seed] [time-limit] [-- DRIVER_ARGS...]" >&2
    exit 2
}
(( $# >= 3 )) || usage
first=$1
occupied=$2
requested_output=$3
shift 3
seed=2026
limit=240
if (( $# )) && [[ $1 != -- ]]; then seed=${1:-2026}; shift; fi
if (( $# )) && [[ $1 != -- ]]; then limit=${1:-240}; shift; fi
if (( $# )); then
    [[ $1 == -- ]] || usage
    shift
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${AUTORACE_WORKSPACE:-"$HOME/autorace_ws"}
runner=${AUTORACE_RUNNER:-"$project/run_environment.sh"}
# The installed simulator shares a ROS domain and a Gazebo partition.
mkdir -p "$workspace/runtime"
exec 9>"$workspace/runtime/autorace-trial.lock"
if ! flock -n 9; then
    echo "Another AutoRace trial is using this simulator." >&2
    exit 1
fi
output=$(realpath -m -- "$requested_output")
mkdir -p "$(dirname -- "$output")"
trial_dir=$(mktemp -d "$workspace/runtime/trial.XXXXXX")
referee_pid=
driver_pid=

cleanup() {
    if [[ -n $driver_pid ]]; then
        kill -TERM -- "-$driver_pid" 2>/dev/null || true
        wait "$driver_pid" 2>/dev/null || true
    fi
    if [[ -n $referee_pid ]]; then
        kill -TERM -- "-$referee_pid" 2>/dev/null || true
        wait "$referee_pid" 2>/dev/null || true
    fi
    rm -f -- "$trial_dir/ready" "$trial_dir/start" "$trial_dir/driver-ready"
    rmdir -- "$trial_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONDONTWRITEBYTECODE=1

setsid "$runner" python3 "$project/autorace_referee.py" --first "$first" --occupied "$occupied" \
    --seed "$seed" --limit "$limit" --output "$output" \
    --ready-file "$trial_dir/ready" --start-file "$trial_dir/start" \
    > "${output%.json}.referee.log" 2>&1 &
referee_pid=$!

for (( attempt = 0; attempt < 120; attempt++ )); do
    [[ -e "$trial_dir/ready" ]] && break
    if ! kill -0 "$referee_pid" 2>/dev/null; then
        cat "${output%.json}.referee.log" >&2
        exit 1
    fi
    sleep 0.25
done
if [[ ! -e "$trial_dir/ready" ]]; then
    echo "Referee did not report readiness. See ${output%.json}.referee.log" >&2
    exit 1
fi

setsid "$runner" python3 "$project/autorace_driver.py" --ready-file "$trial_dir/driver-ready" "$@" \
    > "${output%.json}.driver.log" 2>&1 &
driver_pid=$!
for (( attempt = 0; attempt < 100; attempt++ )); do
    [[ -e "$trial_dir/driver-ready" ]] && break
    if ! kill -0 "$driver_pid" 2>/dev/null; then
        cat "${output%.json}.driver.log" >&2
        exit 1
    fi
    sleep 0.25
done
if [[ ! -e "$trial_dir/driver-ready" ]]; then
    echo "Driver did not receive camera, lidar and odometry." >&2
    exit 1
fi
touch "$trial_dir/start"

status=0
wait -n -p ended "$referee_pid" "$driver_pid" || status=$?
if [[ ${ended:-} != "$referee_pid" ]]; then
    echo "Driver exited before the referee finished. See ${output%.json}.driver.log" >&2
    exit 1
fi
referee_pid=
[[ -e $output ]] && cat "$output"
exit "$status"
