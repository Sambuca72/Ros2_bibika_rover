#!/usr/bin/env bash
set -eo pipefail

workspace=${AUTORACE_WORKSPACE:-"$HOME/autorace_ws"}
setup="$workspace/install/setup.bash"
if [[ ! -r $setup ]]; then
    echo "Build the AutoRace simulator workspace first: $setup is missing." >&2
    exit 1
fi

if [[ -n ${AUTORACE_ROS_SETUP:-} ]]; then
    source "$AUTORACE_ROS_SETUP"
    source "$workspace/install/local_setup.bash"
else
    source "$setup"
fi

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-83}
export ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}
export GZ_PARTITION=${GZ_PARTITION:-autorace_team}
export GZ_IP=${GZ_IP:-127.0.0.1}

if (( $# == 0 )); then
    set -- ros2 launch robot_bringup autorace_2026.launch.py rviz:=false
fi
if [[ ${AUTORACE_HEADLESS:-0} == 1 && ${1:-} == ros2 && ${2:-} == launch &&
      ${3:-} == robot_bringup && ${4:-} == autorace_2026.launch.py ]]; then
    set -- "$@" 'gz_args:=-r -s --headless-rendering autorace_2026.sdf'
fi
exec "$@"
