#!/usr/bin/env python3
"""Read-only check of Bibika's ROS 2 graph and sensor data on the physical rover."""

import argparse
from dataclasses import dataclass
import hashlib
from importlib.util import find_spec
import math
import os
from pathlib import Path
import time

# Exact source of the 29 October robocar quickstart, not an assumption about a remote node.
KNOWN_R6_CORE = "d3663defc70b15af1722ae72bcad029394e19f7c460f3711912c7a7d229cbad0"


def check_odom(msg):
    pose = msg.pose.pose
    twist = msg.twist.twist
    pos, rot = pose.position, pose.orientation
    q = (rot.x, rot.y, rot.z, rot.w)
    if (msg.header.frame_id, msg.child_frame_id) != ("odom", "base_footprint"):
        return "ожидаются кадры odom → base_footprint"
    if not all(math.isfinite(v) for v in (*q, pos.x, pos.y, pos.z, twist.linear.x, twist.angular.z)):
        return "NaN/Inf в позе или скорости"
    if abs(math.hypot(*q) - 1.0) > 0.05:
        return "некорректный кватернион"
    return ""


def check_scan(msg):
    if msg.header.frame_id != "laser_frame":
        return "ожидается кадр laser_frame"
    limits = (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
    if not all(math.isfinite(v) for v in limits) or msg.angle_increment <= 0:
        return "некорректные параметры сканирования"
    if not 0 <= msg.range_min < msg.range_max:
        return "некорректные пределы дальности"
    if sum(math.isfinite(value) and msg.range_min <= value <= msg.range_max for value in msg.ranges) < 3:
        return "меньше трёх конечных измерений в диапазоне"
    return ""


def check_image(msg):
    if not msg.header.frame_id or msg.width <= 0 or msg.height <= 0:
        return "некорректные кадр или размеры изображения"
    if msg.encoding not in ("rgb8", "bgr8"):
        return f"кодировка {msg.encoding!r}, Bibika принимает rgb8/bgr8"
    if msg.step < msg.width * 3 or len(msg.data) != msg.height * msg.step:
        return "длина буфера не согласована с высотой и шагом строки"
    return ""


@dataclass
class Stream:
    maximum_age: float
    count: int = 0
    good_count: int = 0
    first: float = 0.0
    last: float = 0.0
    stamp: int = 0
    issue: str = "сообщения не получены"

    def observe(self, msg, validate):
        arrival = time.monotonic()
        if self.count == 0:
            self.first = arrival
        self.count += 1
        self.last = arrival
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self.issue = validate(msg)
        if not self.issue and (stamp <= 0 or not 0 <= msg.header.stamp.nanosec < 1_000_000_000):
            self.issue = "некорректная метка времени ROS"
        age = (time.time_ns() - stamp) / 1e9
        if not self.issue and not -0.05 <= age <= self.maximum_age:
            self.issue = f"возраст при получении {age:.3f} с, проверьте синхронизацию часов"
        if not self.issue and stamp <= self.stamp:
            self.issue = "метка времени остановилась или ушла назад"
        if not self.issue:
            self.stamp = stamp
            self.good_count += 1

    def report(self):
        hz = (self.count - 1) / (self.last - self.first) if self.count > 1 and self.last > self.first else 0.0
        summary = f"{hz:.1f} Гц приём; валидных {self.good_count}/{self.count}"
        if self.issue:
            return False, f"{summary}; {self.issue}"
        if self.good_count < 2:
            return False, f"{summary}; недостаточно валидных кадров для оценки потока"
        age = max(time.monotonic() - self.last, (time.time_ns() - self.stamp) / 1e9)
        if age > self.maximum_age:
            return False, f"{summary}; последнее сообщение устарело ({age:.3f} с)"
        return True, f"{summary}; возраст последнего {age:.3f} с"


def print_local_runtime():
    spec = find_spec("robocar_runtime")
    for location in (spec.submodule_search_locations or ()) if spec else ():
        core = Path(location) / "core.py"
        try:
            digest = hashlib.sha256(core.read_bytes()).hexdigest()
        except OSError:
            continue
        if digest == KNOWN_R6_CORE:
            print("Локальная копия runtime r6: |v| ≤ 0.10 м/с, |ω| ≤ 0.30 рад/с, тайм-аут команды 0.30 с.")
            print("Режим Hold завершает сеанс управления. Лимиты активного узла надо сверить на роботе.")
            return
    print("Лимиты активного runtime по графу ROS 2 не определяются. Сверьте версию и настройки на Orange Pi.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=5.0, help="длительность наблюдения, с (по умолчанию 5)")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout должен быть конечным положительным числом")

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan

    try:
        from ardupilot_msgs.msg import Status
    except ImportError:
        Status = None

    rclpy.init(args=[])
    node = rclpy.create_node("bibika_preflight")
    specs = {
        "/odom": (Odometry, "nav_msgs/msg/Odometry", 0.50, check_odom),
        "/scan": (LaserScan, "sensor_msgs/msg/LaserScan", 0.50, check_scan),
        "/camera/image_raw": (Image, "sensor_msgs/msg/Image", 0.40, check_image),
    }
    streams = {}
    last_status = []

    def observe_status(msg):
        last_status[:] = [msg, time.monotonic()]

    try:
        for path, (ros_type, _, max_age, validate) in specs.items():
            stream = streams[path] = Stream(max_age)
            node.create_subscription(
                ros_type, path, lambda msg, s=stream, v=validate: s.observe(msg, v),
                qos_profile_sensor_data,
            )
        if Status is not None:
            node.create_subscription(Status, "/ap/status", observe_status, qos_profile_sensor_data)

        print(f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')} | окно {args.timeout:g} с", flush=True)
        start = time.monotonic()
        while (remaining := args.timeout - (time.monotonic() - start)) > 0 and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=min(0.2, remaining))

        passed = True
        for path, (_, expected, _, _) in specs.items():
            publishers = sorted({endpoint.topic_type for endpoint in node.get_publishers_info_by_topic(path)})
            valid, detail = streams[path].report()
            okay = valid and publishers == [expected]
            passed &= okay
            actual = ", ".join(publishers) or "издатель не обнаружен"
            print(f"{'OK' if okay else 'FAIL'} {path}: {actual} | {detail}")

        subscribers = {endpoint.topic_type for endpoint in node.get_subscriptions_info_by_topic("/cmd_vel")}
        accepts_cmd = subscribers == {"geometry_msgs/msg/TwistStamped"}
        passed &= accepts_cmd
        actual = ", ".join(sorted(subscribers)) or "подписчик не обнаружен"
        print(f"{'OK' if accepts_cmd else 'FAIL'} /cmd_vel (вход): {actual}")
        services = dict(node.get_service_names_and_types())
        for name, expected in (
            ("/robocar/check_ready", "std_srvs/srv/Trigger"),
            ("/robocar/enable_control", "std_srvs/srv/SetBool"),
            ("/ap/mode_switch", "ardupilot_msgs/srv/ModeSwitch"),
        ):
            types = services.get(name, ())
            found = expected in types
            passed &= found
            print(f"{'OK' if found else 'FAIL'} {name}: {', '.join(types) or 'сервис не обнаружен'}")

        if last_status and time.monotonic() - last_status[1] <= 1.5:
            status = last_status[0]
            mode = {0: "Manual", 4: "Hold", 15: "Guided"}.get(status.mode, "режим")
            print(f"/ap/status: {mode} ({status.mode}), armed={status.armed}, failsafe={list(status.failsafe)}")
        else:
            print("/ap/status: свежий режим не виден. Проверьте телеметрию и пакет ardupilot_msgs.")
        print_local_runtime()
        print("Проверка касается потоков и ROS-интерфейса. Это не разрешение движения.")
        return 0 if passed else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
