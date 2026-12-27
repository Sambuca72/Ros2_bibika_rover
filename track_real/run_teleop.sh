#!/bin/bash
set -eo pipefail
cd -- "$(dirname -- "$0")"

exec 9<../sensors/install
flock -n 9 || { echo "На этом стенде уже выполняется запуск" >&2; exit 2; }

isolated=$(cat <<'ISOLATED'
    ip link set lo up
    mount -t tmpfs -o size=256m,mode=1777 tmpfs /dev/shm
    source /opt/ros/lyrical/setup.bash
    source ../sensors/install/local_setup.bash
    export ROS_DOMAIN_ID=23 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1
    export ROS_HOME="$PWD/../ros-home"
    mkdir -p "$ROS_HOME"
    exec python3 -u teleop_web.py
ISOLATED
)
exec unshare -Urnm -- bash -eo pipefail -c "$isolated"
