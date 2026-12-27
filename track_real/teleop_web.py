#!/usr/bin/env python3
"""Safe manual teleop runner for Robot 00 web panel (reads 'v w' lines from stdin)."""

import contextlib
import math
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bibika"))
from bench import process  # type: ignore


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

import rclpy
from rclpy.qos import qos_profile_sensor_data
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TwistStamped
from std_srvs.srv import Trigger



def main():
    require(socket.gethostname() == "orangepi5" and os.environ.get("ROS_DOMAIN_ID") == "23", "Expected isolated robot 00")
    install = Path("../sensors/install")
    stop_flag = False

    def _on_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            process(
                "teleop-agent",
                (
                    install / "micro_ros_agent/lib/micro_ros_agent/micro_ros_agent",
                    "serial",
                    "--dev",
                    "/dev/ttyS3",
                    "-b",
                    "115200",
                    "-v",
                    "3",
                ),
            )
        )
        time.sleep(4)
        subprocess.run([sys.executable, "-u", "../bibika/inspect_ap.py"], timeout=23, check=True)

        rclpy.init()
        node = rclpy.create_node("teleop_web")
        last_status = [None]
        node.create_subscription(Status, "/ap/status", lambda m: last_status.__setitem__(0, m), qos_profile_sensor_data)
        pub_cmd = node.create_publisher(TwistStamped, "/ap/cmd_vel", 10)
        cli_mode = node.create_client(ModeSwitch, "/ap/mode_switch")
        cli_arm = node.create_client(ArmMotors, "/ap/arm_motors")
        cli_prearm = node.create_client(Trigger, "/ap/prearm_check")

        def spin_until(timeout_s, pred=None, ignore_stop=False):
            t_end = time.monotonic() + timeout_s
            while time.monotonic() < t_end and (ignore_stop or not stop_flag):
                rclpy.spin_once(node, timeout_sec=0.04)
                if pred is not None and pred():
                    return True
            return False

        def call_srv(cli, req, timeout_s=3.0, ignore_stop=False):
            require(cli.wait_for_service(timeout_sec=timeout_s), f"Сервис недоступен: {cli.srv_name}")
            fut = cli.call_async(req)
            spin_until(timeout_s, lambda: fut.done(), ignore_stop=ignore_stop)
            require(fut.done(), f"Тайм-аут сервиса: {cli.srv_name}")
            return fut.result()

        def send_vel(v, w):
            msg = TwistStamped()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.twist.linear.x = float(v)
            msg.twist.angular.z = float(w)
            pub_cmd.publish(msg)

        def safe_stop():
            for _ in range(5):
                send_vel(0.0, 0.0)
                rclpy.spin_once(node, timeout_sec=0.02)
            try:
                call_srv(cli_mode, ModeSwitch.Request(mode=4), 2.5, ignore_stop=True)
                call_srv(cli_arm, ArmMotors.Request(arm=False), 2.5, ignore_stop=True)
            except Exception:
                pass
            spin_until(2.0, lambda: last_status[0] is not None and last_status[0].mode == 4 and not last_status[0].armed, ignore_stop=True)
            st = last_status[0]
            if st is not None and st.mode == 4 and not st.armed:
                print("Подтверждено: Hold, Disarmed.", flush=True)

        try:
            spin_until(3.0, lambda: last_status[0] is not None)
            res_p = call_srv(cli_prearm, Trigger.Request(), 3.0)
            print(f"PreArm: success={res_p.success} msg={res_p.message}", flush=True)
            require(res_p.success, "PreArm не пройден (проверьте Safety)")

            res_m = call_srv(cli_mode, ModeSwitch.Request(mode=15), 3.0)
            require(res_m.status, "Не удалось переключить в Guided")
            res_a = call_srv(cli_arm, ArmMotors.Request(arm=True), 3.0)
            require(res_a.result, "Не удалось выполнить Arm")
            spin_until(2.0, lambda: last_status[0] is not None and last_status[0].mode == 15 and last_status[0].armed)
            print("STAGE TELEOP", flush=True)
            print("Ручное управление активно (стрелочки / WASD). Watchdog 0.45с.", flush=True)

            cam_stop = threading.Event()

            def _cam_worker():
                try:
                    import cv2
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        return
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                    try:
                        while not cam_stop.is_set() and not stop_flag:
                            ok, frame = cap.read()
                            if ok and frame is not None:
                                ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                                if ok2:
                                    tmp = "/tmp/vaas_cam.jpg.tmp"
                                    with open(tmp, "wb") as f:
                                        f.write(buf.tobytes())
                                    os.replace(tmp, "/tmp/vaas_cam.jpg")
                            cam_stop.wait(0.18)
                    finally:
                        cap.release()
                except Exception:
                    pass

            cam_thread = threading.Thread(target=_cam_worker, daemon=True)
            cam_thread.start()

            cur_v, cur_w = 0.0, 0.0
            last_cmd_t = time.monotonic()

            while not stop_flag:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.02)
                if rlist:
                    line = sys.stdin.readline()
                    if not line or line.strip().upper() == "STOP":
                        break
                    parts = line.strip().split()
                    if len(parts) == 2:
                        try:
                            cur_v = max(-0.25, min(0.25, float(parts[0])))
                            cur_w = max(-0.95, min(0.95, float(parts[1])))
                            last_cmd_t = time.monotonic()
                        except ValueError:
                            pass
                now = time.monotonic()
                if now - last_cmd_t > 0.55:
                    cur_v, cur_w = 0.0, 0.0
                send_vel(cur_v, cur_w)
                rclpy.spin_once(node, timeout_sec=0.01)
                st = last_status[0]
                if st is not None and (st.mode != 15 or not st.armed):
                    print("Потерян статус Guided/Armed", flush=True)
                    break
        finally:
            try:
                cam_stop.set()
                cam_thread.join(timeout=1.0)
            except Exception:
                pass
            safe_stop()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
