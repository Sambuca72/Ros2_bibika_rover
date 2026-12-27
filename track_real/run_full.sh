#!/bin/bash
# Robot 00 only. Keep this directory next to bibika/ and sensors/ (symlinks OK).
set -eo pipefail
cd -- "$(dirname -- "$0")"

usage() {
    cat <<'HELP'
Без параметров скрипт только показывает справку.
  bash run_full.sh --dry-run               Проверка датчиков без Arm
  bash run_full.sh --wait-light            Заезд со старта по зелёному
  bash run_full.sh --start-stage ЭТАП      Движение без ожидания светофора
Этапы для отдельного теста: bumps, slalom, to_parking, parking, exit, gate, finish.
Этап exit начинается на прямой рядом с центром второго места.
Для проверки выезда используйте --stop-after exit, для остановки у линии --stop-after gate_stop.
Дополнительно: --stop-after ЭТАП, --max-time СЕКУНДЫ, --skip-parking, --record (полная запись ROS, нужно 6 ГБ).
HELP
}

fail() { printf '%s\n' "$*" >&2; exit 2; }
if [[ $# -eq 0 ]]; then usage; exit 0; fi
args=("$@")
dry=0
light=0
stage=
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1 ;;
        --wait-light) light=1 ;;
        --start-stage|--start-stage=*)
            [[ -z $stage ]] || fail "Повтор --start-stage"
            if [[ $1 == --start-stage ]]; then
                (( $# >= 2 )) || fail "Укажите начальный этап"
                shift
                stage=$1
            else
                stage=${1#*=}
            fi
            case "$stage" in
                sprint|bumps|slalom|to_parking|parking|exit|gate|finish) ;;
                *) fail "Неизвестный начальный этап: $stage" ;;
            esac ;;
        --max-time|--max-time=*)
            if [[ $1 == --max-time ]]; then
                (( $# >= 2 )) || fail "Укажите значение $1"
                shift
                duration=$1
            else
                duration=${1#*=}
            fi
            [[ $duration =~ ^[0-9]{1,6}([.][0-9]+)?$ && $duration =~ [1-9] ]] || fail "Укажите положительное время в секундах" ;;
        --stop-after)
            [[ $# -ge 2 && $2 != -* ]] || fail "Укажите значение $1"
            shift ;;
        --stop-after=*|--skip-parking|--record) ;;
        *) fail "Неизвестный аргумент: $1" ;;
    esac
    shift
done
if (( dry )); then
    (( !light )) && [[ -z $stage ]] || fail "Запускайте --dry-run отдельно"
elif (( light )); then
    [[ -z $stage || $stage == sprint ]] || fail "Светофор доступен только на старте"
elif [[ -z $stage || $stage == sprint ]]; then
    fail "Для старта нужен --wait-light. Для проверки без движения укажите --dry-run."
fi

[[ $(uname -s) == Linux && $(hostname) == orangepi5 ]] || fail "Нужен Orange Pi робота 00"
for tool in unshare ip mount flock fuser python3; do
    command -v "$tool" >/dev/null || fail "Не найдена команда $tool"
done
for path in mission_full.py params.yaml navigation.py path_control.py runtime_fast.py vision_track.py \
    ../bibika/{bench,inspect_ap,usb_camera}.py /opt/ros/lyrical/setup.bash \
    ../sensors/install/local_setup.bash; do
    [[ -r $path ]] || fail "Недоступен файл $path"
done
for path in ../sensors/install/sllidar_ros2/lib/sllidar_ros2/sllidar_node \
    ../sensors/install/micro_ros_agent/lib/micro_ros_agent/micro_ros_agent; do
    [[ -x $path ]] || fail "Не найден исполняемый файл $path"
done

# Shared directory lock survives exec, including when multiple checkouts use symlinks.
exec 9<../sensors/install
flock -n 9 || fail "На этом стенде уже выполняется запуск"
devices=(/dev/video0 /dev/ttyS0 /dev/ttyS3)
for dev in "${devices[@]}"; do
    [[ -c $dev && -r $dev && -w $dev ]] || fail "Недоступно устройство $dev"
done
if fuser "${devices[@]}"; then
    fail "Устройство уже занято"
else
    [[ $? == 1 ]] || fail "Не удалось проверить занятость устройств"
fi

# Run only in a fresh user/network/mount namespace. Never fall back to host ROS.
isolated=$(cat <<'ISOLATED'
    [[ $(readlink /proc/self/ns/net) != "$(readlink /proc/1/ns/net)" ]]
    [[ $(ip -o link show | cut -d: -f2 | tr -d " ") == lo ]]
    ip link set lo up
    mount -t tmpfs -o size=768m,mode=1777 tmpfs /dev/shm
    readonly -a mission_args=("$@")
    set --
    source /opt/ros/lyrical/setup.bash
    source ../sensors/install/local_setup.bash
    export ROS_DOMAIN_ID=23 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1
    export ROS_HOME="$PWD/../ros-home"
    mkdir -p "$ROS_HOME"
    exec python3 -u mission_full.py "${mission_args[@]}"
ISOLATED
)
exec unshare -Urnm -- bash -eo pipefail -c "$isolated" run_full "${args[@]}"
