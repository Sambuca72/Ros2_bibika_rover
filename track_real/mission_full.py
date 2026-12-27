"""Full-circuit AutoRace 2026 controller for physical Robot 00.

Stations:
  1. WAIT_LIGHT      : Wait for green LED in traffic-light ROI (--wait-light)
  2. SPRINT_STRIPES  : Faster straight sprint to 5 yellow stripes (+roll-in), >=1.15s Hold pause
  3. BUMPS_ZIGZAG    : Turn 1 -> 2 speed bumps -> Turn 2 & 50cm Zig-Zag (with anti-stall) -> detect 1st box
  4. SLALOM_BOXES    : Lidar-detected alternating slalom around 3 construction boxes + live repulsor
  5. PARK_*          : 180-deg turn -> lidar free-bay detection -> front-in entry -> >=2.3s Hold ->
                       gyro-stabilized reverse exit -> pivot back east
  6. INNER_TO_GATE   : Inner 180-deg right hairpin -> 40cm lane -> stop at white stop-line / red gate arm ->
                       wait in Hold until red arm lifts -> resume
  7. TO_FINISH       : Second 180-deg left hairpin -> checkered finish / green mat -> roll-in -> full stop
"""

import argparse
import contextlib
import csv
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data as sensor
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image, LaserScan
from std_srvs.srv import SetBool, Trigger

from vision_track import (
    annotate_frame,
    bay_ahead,
    detect_blue_parking,
    detect_finish_line,
    detect_gate_bar,
    detect_green,
    detect_lane_road,
    detect_stripes,
    detect_white_stopline,
    raised_bands,
)

sys.path.insert(0, str(Path("../bibika").resolve()))
from bench import process

clock = time.monotonic
cancelled = False


def cancel(*_):
    global cancelled
    cancelled = True


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_odom(odom):
    q = odom.pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def scan_points_robot(scan, laser_x=-0.13):
    """Return Nx2 array of (x, y) in robot base_link frame (+x forward, +y left)."""
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32)
    idx = np.flatnonzero(valid)
    angles = scan.angle_min + idx * scan.angle_increment + math.pi
    r = ranges[valid]
    x = laser_x + r * np.cos(angles)
    y = r * np.sin(angles)
    return np.column_stack((x, y))


def corridor_distance(pts, half_y, min_points=2, x_min=0.07, x_max=3.0):
    """Closest x distance in [x_min, x_max] x [-half_y, +half_y]."""
    if pts.shape[0] == 0:
        return float("inf"), 0
    m = (pts[:, 0] > x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= half_y)
    xs = pts[m, 0]
    if xs.size < min_points:
        return float("inf"), int(xs.size)
    xs_s = np.sort(xs)
    return float(xs_s[min(1, xs_s.size - 1)]), int(xs.size)


def detect_nearest_box_cluster(pts, x_min=0.12, x_max=0.95, half_y=0.26, min_points=4):
    """Return (x_front, y_mean, count) of the closest obstacle cluster in front of robot."""
    if pts.shape[0] == 0:
        return None
    m = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= half_y)
    sub = pts[m]
    if sub.shape[0] < min_points:
        return None
    x_min_val = float(np.percentile(sub[:, 0], 10))
    # Keep points belonging to the nearest box (within +0.18 m depth of its front face)
    near = sub[sub[:, 0] <= x_min_val + 0.18]
    if near.shape[0] < min_points:
        return None
    return float(np.percentile(near[:, 0], 15)), float(np.median(near[:, 1])), int(near.shape[0])


def count_points_box(pts, x0, x1, y0, y1):
    if pts.shape[0] == 0:
        return 0
    m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return int(np.count_nonzero(m))


def compute_slalom_gap(pts, v_lat, dyaw_w, lane_half=0.31, max_amp=0.165):
    """Follow-the-Gap inside the 65cm lane: find closest blocking box ahead and center of widest free gap.

    Ignores boxes that are already beside the robot's front bumper (u < 0.13 and laterally clear >= 0.14m)
    so the rover starts smoothly transitioning to the next box 15-20cm earlier.
    Returns (v_ref, (bu, by_med, gap_side)) or (None, None) if no box in [0.04, 0.72]m.
    """
    if pts.shape[0] == 0:
        return None, None
    cd, sd = math.cos(dyaw_w), math.sin(dyaw_w)
    u_pts = pts[:, 0] * cd - pts[:, 1] * sd
    y_pts = v_lat + pts[:, 0] * sd + pts[:, 1] * cd
    # Keep points ahead of bumper (u >= 0.13) OR still blocking our path at close range
    m_ahead = (u_pts >= 0.13) & (u_pts <= 0.72) & (np.abs(y_pts) <= lane_half)
    m_close_block = (u_pts >= 0.04) & (u_pts < 0.13) & (np.abs(y_pts - v_lat) < 0.14)
    m_box = m_ahead | m_close_block
    sub_u = u_pts[m_box]
    sub_y = y_pts[m_box]
    if sub_u.size < 4:
        return None, None
    u_near = float(np.percentile(sub_u, 10))
    near_m = sub_u <= u_near + 0.18
    if int(np.count_nonzero(near_m)) < 4:
        return None, None
    ny = sub_y[near_m]
    bu = float(np.percentile(sub_u[near_m], 15))
    y_lo = float(np.percentile(ny, 10))
    y_hi = float(np.percentile(ny, 90))
    y_med = float(np.median(ny))

    # Compare free gap width on left [y_hi .. +lane_half] vs right [-lane_half .. y_lo]
    gap_l = lane_half - y_hi
    gap_r = y_lo - (-lane_half)
    if gap_l >= gap_r:
        v_target = 0.5 * (y_hi + lane_half)
        v_target = max(0.115, min(max_amp, v_target))
        return v_target, (bu, y_med, "L")
    v_target = 0.5 * (-lane_half + y_lo)
    v_target = min(-0.115, max(-max_amp, v_target))
    return v_target, (bu, y_med, "R")


class FullMissionNode:
    def __init__(self, cfg, run_dir):
        self.cfg = cfg
        self.run_dir = run_dir
        self.img_idx = 0
        self.last_img_save = -10.0
        self.csv_file = open(run_dir / "telemetry.csv", "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "t", "stage", "dist_m", "stage_s_m", "yaw_deg",
            "err_raw", "err_filt", "v_cmd", "w_cmd", "v_odom", "w_odom",
            "l_pts", "r_pts", "bumper_m", "note",
        ])

        self.n = n = rclpy.create_node("bibika_mission_full")
        self.last = {}
        self.ending = False
        self.mode = n.create_client(ModeSwitch, "/ap/mode_switch")
        self.arm = n.create_client(ArmMotors, "/ap/arm_motors")
        self.pre = n.create_client(Trigger, "/ap/prearm_check")
        self.ready = n.create_client(Trigger, "/robocar/check_ready")
        self.enable = n.create_client(SetBool, "/robocar/enable_control")
        self.pub = n.create_publisher(TwistStamped, "/cmd_vel", 1)
        n.create_subscription(Status, "/ap/status", lambda m: self._obs("/ap/status", m), sensor)
        n.create_subscription(Odometry, "/odom", lambda m: self._obs("/odom", m), sensor)
        n.create_subscription(LaserScan, "/scan", lambda m: self._obs("/scan", m), sensor)
        n.create_subscription(
            Image,
            "/camera/image_raw",
            lambda m: self._obs("/camera/image_raw", m),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE),
        )

    def _obs(self, path, msg):
        self.last[path] = (clock(), msg)

    def close_logs(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass

    def spin(self, dur, until=lambda: False):
        dl = clock() + dur
        while clock() < dl:
            require(self.ending or not cancelled, "Отмена оператором")
            if until():
                return
            rclpy.spin_once(self.n, timeout_sec=max(0.0, min(0.02, dl - clock())))

    def call(self, client, req, lim=1.8):
        require(client.service_is_ready(), f"Нет сервиса {client.srv_name}")
        fut = client.call_async(req)
        self.spin(lim, fut.done)
        require(fut.done(), f"Тайм-аут {client.srv_name}")
        return fut.result()

    def state(self, mode, armed, since=0.0, check_flying=True):
        if "/ap/status" not in self.last:
            return False
        t, m = self.last["/ap/status"]
        fly_ok = (m.flying == armed) if check_flying else True
        return t > since and clock() - t < 1.2 and m.mode == mode and m.armed == armed and fly_ok and not m.failsafe

    def cmd(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.n.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(w)
        self.pub.publish(msg)

    def engage_guided(self):
        _, st = self.last["/ap/status"]
        if st.mode != 15:
            ans = self.call(self.mode, ModeSwitch.Request(mode=15))
            require(ans.status and ans.curr_mode == 15, "Guided не принят")
            self.spin(2.0, lambda: self.last["/ap/status"][1].mode == 15)
        _, st = self.last["/ap/status"]
        if not st.armed:
            pre_res = None
            for _ in range(4):
                pre_res = self.call(self.pre, Trigger.Request())
                if pre_res.success:
                    break
                self.spin(0.35)
            require(pre_res is not None and pre_res.success, f"PreArm в Guided не пройден ({getattr(pre_res, 'message', '')})")
            require(self.call(self.arm, ArmMotors.Request(arm=True)).result, "Arm отклонён")
        t_wait = clock()
        self.spin(2.5, lambda: self.state(15, True, t_wait - 0.5, check_flying=True))
        require(self.state(15, True, 0.0, check_flying=True), "Нет подтверждения Guided+Armed+SafetyOff")
        rdy = self.call(self.ready, Trigger.Request(), 1.2)
        require(rdy.success, rdy.message)
        en = self.call(self.enable, SetBool.Request(data=True), 1.2)
        require(en.success, en.message)

    def pause_in_hold(self, hold_seconds, label=""):
        """Stop into Hold, confirm stationary >= hold_seconds, keep armed."""
        self.call(self.enable, SetBool.Request(data=False), 1.0)
        self.spin(1.8, lambda: self.last["/ap/status"][1].mode == 4)
        require(self.last["/ap/status"][1].mode == 4, f"Hold ({label}) не подтверждён")
        self.spin(1.0, lambda: abs(self.last["/odom"][1].twist.twist.linear.x) < 0.018)
        t_still = clock()
        while clock() - t_still < hold_seconds:
            self.spin(0.05)
        print(f"ПАУЗА ({label}) ВЫДЕРЖАНА: {clock() - t_still:.2f} с в Hold!", flush=True)

    def stop_final(self, enabled):
        self.ending = True
        def safe(fn):
            try:
                fn()
            except Exception as e:
                print("Ошибка останова:", e, flush=True)
        if enabled:
            safe(lambda: self.cmd(0.0, 0.0))
            safe(lambda: self.call(self.enable, SetBool.Request(data=False), 0.8))
        for _ in range(2):
            since = clock()
            safe(lambda: self.call(self.arm, ArmMotors.Request(arm=False), 1.0))
            if not self.state(4, False, since):
                safe(lambda: self.call(self.mode, ModeSwitch.Request(mode=4), 1.0))
            self.spin(1.4, lambda: self.state(4, False, since))
            if self.state(4, False, since):
                print("Подтверждено: Hold, Disarmed.", flush=True)
                return
        print("ВНИМАНИЕ: ОСТАНОВ НЕ ПОДТВЕРЖДЁН, ВЫКЛЮЧИ ПИТАНИЕ!", flush=True)

    def bgr_from_msg(self, im):
        return np.frombuffer(im.data, dtype=np.uint8).reshape(im.height, im.width, 3)

    def save_debug_image(self, bgr, info, pts_l, pts_r, pts_c, tag=None):
        now_t = clock()
        if tag is None and (now_t - self.last_img_save) < self.cfg["image_log_period_s"]:
            return
        self.last_img_save = now_t
        vis = annotate_frame(bgr, self.cfg, info, pts_l, pts_r, pts_c)
        suffix = f"_{tag}" if tag else ""
        fname = f"frame_{self.img_idx:03d}{suffix}.jpg"
        self.img_idx += 1
        cv2.imwrite(str(self.run_dir / fname), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84])

    def compute_curve_speed(self, err_abs):
        cfg = self.cfg
        if err_abs <= 0.16:
            return cfg["speed_straight"]
        if err_abs <= 0.45:
            u = (err_abs - 0.16) / (0.45 - 0.16)
            return cfg["speed_straight"] + u * (cfg["speed_turn_mid"] - cfg["speed_straight"])
        if err_abs <= 0.78:
            return cfg["speed_turn_sharp"]
        return cfg["speed_turn_pivot"]

    def run(self, args):
        self.spin(3.5)
        for p in ("/ap/status", "/odom", "/scan", "/camera/image_raw"):
            require(p in self.last, f"Нет топика {p}")
        pre = self.call(self.pre, Trigger.Request())
        print(
            f"PreArm: success={pre.success} msg={pre.message} | "
            f"start={args.start_stage} stop={args.stop_after} max_t={args.max_time:.0f}s | Логи: {self.run_dir}",
            flush=True,
        )

        if args.dry_run:
            yaw0 = yaw_from_odom(self.last["/odom"][1])
            for i in range(4):
                self.spin(0.35)
                bgr = self.bgr_from_msg(self.last["/camera/image_raw"][1])
                pts = scan_points_robot(self.last["/scan"][1], self.cfg["laser_x_offset"])
                err, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                hit_s, sfrac, srows = detect_stripes(bgr, self.cfg)
                is_g, gn = detect_green(bgr, self.cfg)
                is_b, bfrac = detect_blue_parking(bgr, self.cfg)
                red_px, _ = detect_gate_bar(bgr, self.cfg)
                hit_f, gfrac, crows = detect_finish_line(bgr, self.cfg)
                d_bump, _ = corridor_distance(pts, self.cfg["bumper_half_y"])
                yaw_deg = math.degrees(wrap(yaw_from_odom(self.last["/odom"][1]) - yaw0))
                info = dict(
                    stage="DRY_RUN", t=i * 0.35, dist=0.0, yaw_deg=yaw_deg,
                    err=err or 0.0, v=0.0, w=0.0, front=min(9.99, d_bump),
                    extra=f"g={gn} b={bfrac:.2f} r={red_px}",
                )
                self.save_debug_image(bgr, info, pl, pr, pc, tag=f"dry{i}")
                print(
                    f"DRY {i}: err={0.0 if err is None else err:+.3f} L/R=({len(pl)},{len(pr)}) "
                    f"strp={hit_s}({sfrac:.3f}) green={is_g}({gn}) blue={is_b}({bfrac:.3f}) "
                    f"gate_r={red_px} fin={hit_f}({gfrac:.2f},{crows}) bump={d_bump:.2f}m",
                    flush=True,
                )
            print(f"DRY-RUN OK. Сохранено {self.img_idx} кадров в {self.run_dir}", flush=True)
            return

        require(pre.success, "PreArm не пройден")

        # Stage 1: Traffic light
        if args.wait_light and args.start_stage == "sprint":
            print("Жду зелёный сигнал светофора (ROI=" + str(self.cfg["light_roi"]) + ")...", flush=True)
            bgr_w = self.bgr_from_msg(self.last["/camera/image_raw"][1])
            self.save_debug_image(
                bgr_w,
                dict(stage="WAIT_LIGHT", t=0.0, dist=0.0, yaw_deg=0.0, err=0.0, v=0.0, w=0.0, front=9.99, extra=""),
                [], [], [], tag="wait_light",
            )
            t_wait = clock()
            last_log = t_wait
            streak = 0
            while clock() - t_wait < 90.0:
                self.spin(0.08)
                bgr = self.bgr_from_msg(self.last["/camera/image_raw"][1])
                is_g, gn = detect_green(bgr, self.cfg)
                streak = streak + 1 if is_g else 0
                if clock() - last_log >= 2.0:
                    last_log = clock()
                    print(f"  жду зелёный... t={clock() - t_wait:.0f}s green_px={gn} streak={streak}", flush=True)
                if streak >= 3:
                    print(f"ЗЕЛЁНЫЙ СВЕТ ({gn} px)! Стартуем!", flush=True)
                    self.save_debug_image(
                        bgr,
                        dict(stage="GREEN_GO", t=clock() - t_wait, dist=0.0, yaw_deg=0.0,
                             err=0.0, v=0.0, w=0.0, front=9.99, extra=f"g={gn}"),
                        [], [], [], tag="green_go",
                    )
                    break
            else:
                raise RuntimeError("Тайм-аут ожидания зелёного сигнала")

        enabled = False
        try:
            self.engage_guided()
            enabled = True

            odom0 = self.last["/odom"][1]
            prev_x, prev_y = odom0.pose.pose.position.x, odom0.pose.pose.position.y
            yaw0 = yaw_from_odom(odom0)
            # If starting directly at a westbound stage (slalom/to_parking/gate), shift yaw0 by pi so east=0, west=pi
            if args.start_stage in ("slalom", "to_parking", "gate"):
                yaw0 = wrap(yaw0 - math.pi)

            stage_map = {
                "sprint": "SPRINT_STRIPES",
                "bumps": "BUMPS_ZIGZAG",
                "slalom": "SLALOM_INIT",
                "to_parking": "TO_PARKING",
                "parking": "PARK_SEARCH",
                "gate": "INNER_TO_GATE",
                "finish": "TO_FINISH",
            }
            stage = stage_map[args.start_stage]

            dist = 0.0
            stage_s = 0.0
            err_f = 0.0
            stripes_seen_dist = None
            sprint_gate1_t = None
            sprint_yaw_samples = []
            blind_since = None
            blind_yaw = None

            # Anti-stall tracker
            stall_since = None
            boost_until = -1.0

            # Slalom state
            slalom_origin = None  # (ox, oy, yaw_west)
            slalom_u_b1 = 0.65
            slalom_s1 = 1  # +1 pass left, -1 pass right
            slalom_v_ref = 0.0
            slalom_clear_since = None
            slalom_recoveries = 0
            slalom_rec_phase = None  # "back" or "turn"
            slalom_rec_s = 0.0
            slalom_rec_dir = 1.0     # +1 left, -1 right
            slalom_rec_t0 = 0.0

            # Parking state
            park_east_s = 0.0
            park_blue_s = None
            park_votes_left_occ = 0
            park_votes_right_occ = 0
            park_chosen_bay = None  # "left" or "right"
            park_drive_s = 0.0
            park_paint_hits = 0
            park_abort_to_right = False
            park_exit_u_east = 0.90

            # Gate / Finish state
            gate_seen_east_to_west = (args.start_stage == "gate")
            gate_pass_yaw = math.pi
            finish_east_s = 0.0
            finish_seen_s = None

            t0 = clock()
            step = 0
            yaw_deg = 0.0

            bgr0 = self.bgr_from_msg(self.last["/camera/image_raw"][1])
            e0, pl0, pr0, pc0 = detect_lane_road(bgr0, self.cfg, straight_mode=(stage == "SPRINT_STRIPES"))
            self.save_debug_image(
                bgr0,
                dict(stage=stage, t=0.0, dist=0.0, yaw_deg=0.0, err=e0 or 0.0,
                     v=0.0, w=0.0, front=9.99, extra="start"),
                pl0, pr0, pc0, tag="start",
            )

            while clock() - t0 < args.max_time:
                now_t = clock()
                el = now_t - t0
                require(self.state(15, True), "Потерян статус Guided/Armed")
                t_cam, im = self.last["/camera/image_raw"]
                require(now_t - t_cam < self.cfg["camera_timeout_s"], "Тайм-аут камеры > 0.45 с")
                t_sc, sc = self.last["/scan"]
                require(now_t - t_sc < 0.45, "Тайм-аут лидара")

                od = self.last["/odom"][1]
                px, py = od.pose.pose.position.x, od.pose.pose.position.y
                ds = math.hypot(px - prev_x, py - prev_y)
                dist += ds
                stage_s += ds
                prev_x, prev_y = px, py
                yaw_rel = wrap(yaw_from_odom(od) - yaw0)
                yaw_deg = math.degrees(yaw_rel)
                v_odom = od.twist.twist.linear.x
                w_odom = od.twist.twist.angular.z

                pts = scan_points_robot(sc, self.cfg["laser_x_offset"])
                bgr = self.bgr_from_msg(im)

                # Stage-appropriate emergency front bumper (disabled during reverse!)
                if stage in ("PARK_REVERSE", "SLALOM_RECOVER"):
                    d_bump = float("inf")
                    bump_lim = 0.0
                elif stage == "SLALOM_BOXES":
                    d_bump, _ = corridor_distance(
                        pts, self.cfg["slalom_bumper_half_y"], min_points=3, x_min=0.05, x_max=2.0
                    )
                    bump_lim = self.cfg["slalom_bumper_m"]
                elif stage == "TO_FINISH" and stage_s < 2.00:
                    # Narrow bumper while passing between the barrier gate posts & traffic-light stand (40 cm lane)
                    d_bump, _ = corridor_distance(
                        pts, 0.070, min_points=3, x_min=0.05, x_max=2.0
                    )
                    bump_lim = 0.11
                elif stage == "PARK_DRIVE_IN":
                    d_bump, _ = corridor_distance(
                        pts, self.cfg["bumper_half_y"], min_points=3, x_min=0.06, x_max=2.0
                    )
                    bump_lim = 0.14  # soft park_front_stop_m handles normal stop cleanly
                else:
                    d_bump, _ = corridor_distance(
                        pts, self.cfg["bumper_half_y"], min_points=2, x_min=0.06, x_max=2.5
                    )
                    bump_lim = self.cfg["bumper_stop_m"]

                if stage not in ("PARK_REVERSE", "SLALOM_RECOVER") and d_bump < bump_lim:
                    self.save_debug_image(
                        bgr,
                        dict(stage="BUMPER_STOP", t=el, dist=dist, yaw_deg=yaw_deg,
                             err=err_f or 0.0, v=0.0, w=0.0, front=d_bump, extra="BUMPER"),
                        [], [], [], tag="bumper_stop",
                    )
                    print(f"[{el:.1f}s] ЭКСТРЕННЫЙ СТОП ({stage}): препятствие {d_bump:.2f} м!", flush=True)
                    break

                err_raw = None
                pl, pr, pc = [], [], []
                v_cmd, w_cmd = 0.0, 0.0
                note = ""

                # ================================================================
                # STAGE 2: SPRINT_STRIPES (faster straight + 10cm extra roll-in + 1s pause)
                # ================================================================
                if stage == "SPRINT_STRIPES":
                    if sprint_gate1_t is None and dist >= 0.16:
                        sprint_gate1_t = el
                    hit_s, sfrac, _ = detect_stripes(bgr, self.cfg)
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                    note = f"strp={sfrac:.2f}"

                    if stripes_seen_dist is None and dist >= self.cfg["stripes_min_dist_m"] and hit_s:
                        stripes_seen_dist = dist
                        print(
                            f"[{el:.1f}s] Вижу 5 полосочек (d={dist:.2f}m, frac={sfrac:.3f}) -> "
                            f"докат +{self.cfg['stripes_roll_in_m']:.2f}m",
                            flush=True,
                        )
                    rolled = stripes_seen_dist is not None and (dist - stripes_seen_dist) >= self.cfg["stripes_roll_in_m"]
                    if rolled or dist >= self.cfg["stripes_fallback_dist_m"]:
                        why = f"roll={dist - stripes_seen_dist:.2f}m" if rolled else "fallback"
                        sprint_dt = (el - sprint_gate1_t) if sprint_gate1_t is not None else el
                        bonus_str = "БОНУС <=12с ОК!" if sprint_dt <= 12.0 else "медленнее 12с"
                        print(
                            f"[{el:.1f}s] 5 ПОЛОСОЧЕК ({why}, d={dist:.2f}m) | "
                            f"от 1-го створа: {sprint_dt:.2f}с ({bonus_str}) -> ПАУЗА {self.cfg['stripes_pause_s']}с!",
                            flush=True,
                        )
                        self.save_debug_image(
                            bgr,
                            dict(stage="STRIPES_HIT", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=err_f or 0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra=f"dt={sprint_dt:.1f}s"),
                            pl, pr, pc, tag="stripes_hit",
                        )
                        enabled = False
                        self.pause_in_hold(self.cfg["stripes_pause_s"], "5 полос")
                        if args.stop_after == "stripes":
                            break
                        self.engage_guided()
                        enabled = True
                        if len(sprint_yaw_samples) >= 5:
                            dy_cal = sum(wrap(s - yaw0) for s in sprint_yaw_samples) / len(sprint_yaw_samples)
                            dy_cal = max(-0.28, min(0.28, dy_cal))
                            yaw0 = wrap(yaw0 + dy_cal)
                            print(f"[{clock() - t0:.1f}s] АВТОКАЛИБРОВКА yaw0 по стартовой прямой: {math.degrees(dy_cal):+.1f}d", flush=True)
                        stage = "BUMPS_ZIGZAG"
                        stage_s = 0.0
                        err_f = None
                        stall_since = None
                        od_r = self.last["/odom"][1]
                        prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                        print(f"[{clock() - t0:.1f}s] СТАРТ ЭТАПА BUMPS_ZIGZAG!", flush=True)
                        continue

                    # Fast sprint on straight; brake down to 0.10 m/s immediately upon seeing stripes for zero overshoot
                    if stripes_seen_dist is not None:
                        v_cmd = self.cfg["speed_straight"]
                    else:
                        v_cmd = self.cfg["speed_sprint"]

                    vis_term = 0.0
                    if dist >= 0.05 and sfrac < 0.02 and err_raw is not None:
                        err_f = 0.5 * err_raw + 0.5 * (0.0 if err_f is None else err_f)
                        v_clamp = max(0.28, self.cfg["vis_clamp_straight"])
                        clamped = max(-v_clamp, min(v_clamp, err_f))
                        vis_term = self.cfg["k_vis_straight"] * clamped
                        if 0.85 <= dist <= 1.75 and abs(err_f) < 0.14:
                            sprint_yaw_samples.append(wrap(yaw0 + yaw_rel))
                    w_cmd = -0.55 * self.cfg["k_yaw_straight"] * yaw_rel + vis_term
                    w_cmd = max(-self.cfg["max_turn_straight"], min(self.cfg["max_turn_straight"], w_cmd))

                # ================================================================
                # STAGE 3: BUMPS_ZIGZAG (Turn 1 -> 2 bumps -> Turn 2 -> 50cm Zig-Zag -> Box 1)
                # ================================================================
                elif stage == "BUMPS_ZIGZAG":
                    _, sfrac, _ = detect_stripes(bgr, self.cfg)
                    westbound = abs(wrap(yaw_rel - math.pi)) < self.cfg["boxes_yaw_tol_rad"]
                    if stage_s >= self.cfg["boxes_min_s_after_m"] and westbound and (abs(err_f or 0.0) < 0.35 or d_bump < 0.65):
                        box1 = detect_nearest_box_cluster(
                            pts, x_min=0.14, x_max=self.cfg["boxes_detect_m"],
                            half_y=self.cfg["boxes_half_y"], min_points=4,
                        )
                        if box1 is not None:
                            bx, by, bcnt = box1
                            # Rotate box1 vector into the true westbound lane axis so any residual yaw angle can't flip left/right!
                            dyaw = wrap(yaw_rel - math.pi)
                            bx_lane = bx * math.cos(dyaw) - by * math.sin(dyaw)
                            by_lane = bx * math.sin(dyaw) + by * math.cos(dyaw)
                            side_str = "СПРАВА" if by_lane < 0 else "СЛЕВА"
                            pass_str = "СЛЕВА" if by_lane < 0 else "СПРАВА"
                            print(
                                f"[{el:.1f}s] ОБНАРУЖЕНА 1-Я КОРОБКА СТРОЙКИ: x={bx_lane:.2f}m y={by_lane:+.2f}m ({bcnt}т, {side_str}) "
                                f"-> ОБХОД {pass_str}!",
                                flush=True,
                            )
                            self.save_debug_image(
                                bgr,
                                dict(stage="BOX1_DETECT", t=el, dist=dist, yaw_deg=yaw_deg,
                                     err=err_f or 0.0, v=0.0, w=0.0, front=bx_lane, extra=f"by={by_lane:+.2f}"),
                                [], [], [], tag="box1_detect",
                            )
                            if args.stop_after == "boxes_detect":
                                break
                            # Initialize slalom frame aligned with westbound lane
                            yaw_west = wrap(yaw0 + math.pi)
                            slalom_origin = (px, py, yaw_west)
                            slalom_u_b1 = max(0.36, bx_lane + 0.04)
                            slalom_s1 = 1 if by_lane < 0.0 else -1
                            slalom_v_ref = slalom_s1 * self.cfg["slalom_lat_amp"]
                            slalom_clear_since = None
                            stage = "SLALOM_BOXES"
                            stage_s = 0.0
                            stall_since = None
                            continue

                    l_scale = 0.82 if stage_s >= 2.8 else 1.0
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False, lane_scale=l_scale)

                    if stage_s < 0.35 or (stage_s < 0.65 and sfrac > 0.015):
                        blind_since = None
                        err_f = 0.22
                        w_cmd = 0.22
                        v_cmd = 0.088
                    elif err_raw is None:
                        v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                            now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                        )
                        if stop_blind:
                            break
                    else:
                        blind_since = None
                        blind_yaw = None
                        err_f = err_raw if err_f is None else (
                            self.cfg["err_alpha"] * err_raw + (1.0 - self.cfg["err_alpha"]) * err_f
                        )
                        w_cmd = self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom
                        if stage_s < 1.2 and yaw_deg < 50.0:
                            w_cmd = max(0.05, w_cmd)
                        w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], w_cmd))
                        # Speed boost ONLY on the straight with the 2 speed bumps (after Turn 1, before Turn 2)
                        on_bumps_straight = (
                            0.95 <= stage_s <= 2.55
                            and abs(wrap(yaw_rel - math.pi / 2.0)) < 0.24
                            and abs(err_f) < 0.18
                        )
                        if on_bumps_straight:
                            v_cmd = self.cfg["speed_bumps_straight"]
                        else:
                            v_cmd = self.compute_curve_speed(abs(err_f))

                # ================================================================
                # STAGE 4: SLALOM_BOXES (3 alternating construction boxes)
                # ================================================================
                elif stage == "SLALOM_INIT":
                    box1 = detect_nearest_box_cluster(
                        pts, x_min=0.14, x_max=1.10, half_y=self.cfg["boxes_half_y"], min_points=4
                    )
                    if box1 is not None:
                        bx, by, bcnt = box1
                        yaw_west = wrap(yaw0 + math.pi)
                        slalom_origin = (px, py, yaw_west)
                        slalom_u_b1 = max(0.36, bx + 0.04)
                        slalom_s1 = 1 if by < 0.0 else -1
                        slalom_v_ref = slalom_s1 * self.cfg["slalom_lat_amp"]
                        slalom_clear_since = None
                        slalom_recoveries = 0
                        print(f"[{el:.1f}s] SLALOM_INIT: box1 x={bx:.2f} y={by:+.2f} s1={slalom_s1:+d}", flush=True)
                        stage = "SLALOM_BOXES"
                        stage_s = 0.0
                        continue
                    v_cmd = self.cfg["slalom_speed"]
                    w_cmd = max(-0.20, min(0.20, -1.2 * wrap(yaw_rel - math.pi)))

                elif stage == "SLALOM_RECOVER":
                    # Short backup + pivot toward free gap instead of aborting the whole run
                    if slalom_rec_phase == "back":
                        slalom_rec_s += ds
                        if slalom_rec_s >= self.cfg["slalom_recover_back_m"] or (now_t - slalom_rec_t0) >= 2.2:
                            slalom_rec_phase = "turn"
                            slalom_rec_t0 = now_t
                            print(f"[{el:.1f}s] SLALOM_RECOVER: откат {slalom_rec_s:.2f}м готов -> доворот {'ВЛЕВО' if slalom_rec_dir > 0 else 'ВПРАВО'}!", flush=True)
                        v_cmd = -0.115
                        w_cmd = 0.0
                        note = f"rec_back={slalom_rec_s:.2f}"
                    else:
                        if (now_t - slalom_rec_t0) >= 0.85:
                            print(f"[{el:.1f}s] SLALOM_RECOVER: доворот готов -> возврат в SLALOM_BOXES!", flush=True)
                            stage = "SLALOM_BOXES"
                            continue
                        v_cmd = 0.078
                        w_cmd = 0.35 * slalom_rec_dir
                        note = f"rec_turn={'L' if slalom_rec_dir > 0 else 'R'}"

                elif stage == "SLALOM_BOXES":
                    ox, oy, yaw_west = slalom_origin
                    dx_w = px - ox
                    dy_w = py - oy
                    cw, sw = math.cos(yaw_west), math.sin(yaw_west)
                    u = cw * dx_w + sw * dy_w       # forward progress along west straight
                    v_lat = -sw * dx_w + cw * dy_w  # lateral offset (+left)
                    dyaw_w = wrap(yaw_from_odom(od) - yaw_west)

                    # Follow-the-Gap inside the 65cm lane
                    gap_v_ref, gap_info = compute_slalom_gap(
                        pts, v_lat, dyaw_w, lane_half=0.31, max_amp=self.cfg["slalom_lat_amp"]
                    )
                    if gap_v_ref is not None:
                        slalom_clear_since = None
                        bu, by_lane, gside = gap_info
                        # Smooth lateral reference transition so the rover arcs smoothly instead of snapping
                        slalom_v_ref = 0.40 * gap_v_ref + 0.60 * slalom_v_ref
                        box_tag = f"GAP({gside},u={bu:.2f},y={by_lane:+.2f})"
                    else:
                        box_tag = "GAP(clear)"
                        if u >= slalom_u_b1 + 0.38:
                            if slalom_clear_since is None:
                                slalom_clear_since = now_t

                    # Close-range backup-pivot recovery BEFORE hitting emergency bumper
                    if d_bump <= self.cfg["slalom_recover_m"] and slalom_recoveries < self.cfg["slalom_recover_max"]:
                        slalom_recoveries += 1
                        slalom_rec_phase = "back"
                        slalom_rec_s = 0.0
                        slalom_rec_t0 = now_t
                        slalom_rec_dir = 1.0 if slalom_v_ref >= v_lat else -1.0
                        print(
                            f"[{el:.1f}s] SLALOM_RECOVER #{slalom_recoveries}: близко к коробке ({d_bump:.2f}м) "
                            f"-> откат {self.cfg['slalom_recover_back_m']:.2f}м и доворот {'ВЛЕВО' if slalom_rec_dir > 0 else 'ВПРАВО'}!",
                            flush=True,
                        )
                        self.save_debug_image(
                            bgr,
                            dict(stage="SLALOM_RECOVER", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=v_lat, v=0.0, w=0.0, front=d_bump, extra=f"rec#{slalom_recoveries}"),
                            [], [], [], tag=f"slalom_rec{slalom_recoveries}",
                        )
                        stage = "SLALOM_RECOVER"
                        continue

                    done_clear = (
                        u >= slalom_u_b1 + 0.38
                        and slalom_clear_since is not None
                        and (now_t - slalom_clear_since) >= 0.20
                    )
                    if done_clear or u >= slalom_u_b1 + 0.78:
                        print(f"[{el:.1f}s] СТРОЙКА (3 КОРОБКИ) ПРОЙДЕНА! u={u:.2f}m lat={v_lat:+.2f}m -> TO_PARKING", flush=True)
                        self.save_debug_image(
                            bgr,
                            dict(stage="SLALOM_DONE", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=v_lat, v=0.0, w=0.0, front=min(9.99, d_bump), extra=f"u={u:.2f}"),
                            [], [], [], tag="slalom_done",
                        )
                        if args.stop_after == "slalom":
                            break
                        stage = "TO_PARKING"
                        stage_s = 0.0
                        err_f = None
                        blind_since = None
                        stall_since = None
                        continue

                    v_ref = slalom_v_ref
                    # Live close-range side repulsor in robot frame
                    repulse = 0.0
                    near_box = detect_nearest_box_cluster(pts, x_min=0.04, x_max=0.40, half_y=0.22, min_points=3)
                    if near_box is not None:
                        _, nby, _ = near_box
                        if abs(nby) < self.cfg["slalom_repulse_y"]:
                            push_dir = 1.0 if nby < 0.0 else -1.0
                            repulse = push_dir * (self.cfg["slalom_repulse_y"] - abs(nby)) * 1.9

                    lat_err = v_ref - v_lat
                    # Smooth <= 30 deg (0.52 rad) attack angle so the rover glides through all 3 boxes without stalling sideways
                    yaw_des = wrap(
                        yaw_west + max(-0.52, min(0.52, self.cfg["slalom_k_lat"] * lat_err + repulse))
                    )
                    yaw_err = wrap(yaw_des - yaw_from_odom(od))
                    s_max_w = self.cfg["slalom_max_turn"]
                    w_cmd = max(-s_max_w, min(s_max_w, self.cfg["slalom_k_yaw"] * yaw_err))
                    v_cmd = (
                        self.cfg["slalom_turn_speed"]
                        if (abs(yaw_err) > 0.24 or abs(lat_err) > 0.11)
                        else self.cfg["slalom_speed"]
                    )
                    note = f"u={u:.2f} lat={v_lat:+.2f}/{v_ref:+.2f} {box_tag}"

                # ================================================================
                # STAGE 5A: TO_PARKING (180-deg left turn from west straight to east straight)
                # ================================================================
                elif stage == "TO_PARKING":
                    eastbound = abs(wrap(yaw_rel - 0.0)) < 0.28
                    if stage_s >= self.cfg["park_min_s_after_slalom"] and eastbound:
                        if args.skip_parking:
                            print(f"[{el:.1f}s] --skip-parking: едем сразу к INNER_TO_GATE", flush=True)
                            stage = "INNER_TO_GATE"
                            stage_s = 0.0
                            err_f = None
                            continue
                        print(f"[{el:.1f}s] ВЫШЛИ НА ПРЯМУЮ К ПАРКОВКЕ (s={stage_s:.2f}m, yaw={yaw_deg:+.1f}d) -> PARK_SEARCH", flush=True)
                        self.save_debug_image(
                            bgr,
                            dict(stage="PARK_SEARCH", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra="enter"),
                            [], [], [], tag="park_search",
                        )
                        stage = "PARK_SEARCH"
                        stage_s = 0.0
                        park_east_s = 0.0
                        park_blue_s = None
                        park_votes_left_occ = 0
                        park_votes_right_occ = 0
                        park_chosen_bay = None
                        err_f = 0.0
                        continue

                    # Turn 3 after boxes is always a 180-deg LEFT turn toward parking
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False)
                    if err_raw is None:
                        v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                            now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                        )
                        if stop_blind:
                            break
                    else:
                        blind_since = None
                        err_f = err_raw if err_f is None else (
                            self.cfg["err_alpha"] * err_raw + (1.0 - self.cfg["err_alpha"]) * err_f
                        )
                        w_cmd = self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom
                        if stage_s < 0.80 and len(pl) == 0:
                            w_cmd = max(0.05, w_cmd)
                        w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], w_cmd))
                        v_cmd = self.compute_curve_speed(abs(err_f))

                # ================================================================
                # STAGE 5B: PARK_SEARCH (global east-frame bay coordinates + lidar voting)
                # ================================================================
                elif stage == "PARK_SEARCH":
                    park_east_s += ds
                    _, bfrac = detect_blue_parking(bgr, self.cfg)

                    # Transform lidar points into the eastbound parking-straight frame (origin = PARK_SEARCH start)
                    cy_p, sy_p = math.cos(yaw_rel), math.sin(yaw_rel)
                    if pts.shape[0] > 0:
                        u_pts_p = park_east_s + pts[:, 0] * cy_p - pts[:, 1] * sy_p
                        y_pts_p = pts[:, 0] * sy_p + pts[:, 1] * cy_p
                        m_y = (y_pts_p >= 0.28) & (y_pts_p <= 1.25)
                        cnt_bay1 = int(np.count_nonzero(m_y & (u_pts_p >= 0.22) & (u_pts_p < 0.68)))
                        cnt_bay2 = int(np.count_nonzero(m_y & (u_pts_p >= 0.68) & (u_pts_p <= 1.18)))
                    else:
                        cnt_bay1, cnt_bay2 = 0, 0

                    if park_east_s <= 0.26:
                        if cnt_bay1 >= 3:
                            park_votes_left_occ += 1
                        if cnt_bay2 >= 3:
                            park_votes_right_occ += 1

                    # Calibrated for full-run yaw0: Bay 1 turn = 0.24m, Bay 2 turn = 0.56m
                    turn_left_s = 0.24
                    turn_right_s = 0.72

                    if park_chosen_bay is None and park_east_s >= turn_left_s - 0.02:
                        left_occupied = (park_votes_left_occ > park_votes_right_occ) or (cnt_bay1 >= 3)
                        park_chosen_bay = "right" if left_occupied else "left"
                        print(
                            f"[{el:.1f}s] ВЫБОР ПАРКОВКИ: {park_chosen_bay.upper()} "
                            f"(s_east={park_east_s:.2f}m, votes B1={park_votes_left_occ} B2={park_votes_right_occ}, "
                            f"live B1={cnt_bay1} B2={cnt_bay2})",
                            flush=True,
                        )

                    target_turn_s = turn_left_s if park_chosen_bay == "left" else turn_right_s
                    if park_chosen_bay is not None and park_east_s >= target_turn_s:
                        if park_chosen_bay == "left" and cnt_bay1 >= 3:
                            print(f"[{el:.1f}s] В 1-й клетке препятствие ({cnt_bay1}т) -> едем во 2-ю (ПРАВУЮ)!", flush=True)
                            park_chosen_bay = "right"
                        else:
                            park_exit_u_east = park_east_s
                            print(
                                f"[{el:.1f}s] ЗАЕЗД В {park_chosen_bay.upper()} СИНЮЮ КЛЕТКУ "
                                f"(s_east={park_east_s:.2f}m, B1/B2={cnt_bay1}/{cnt_bay2})!",
                                flush=True,
                            )
                            self.save_debug_image(
                                bgr,
                                dict(stage="PARK_PIVOT_IN", t=el, dist=dist, yaw_deg=yaw_deg,
                                     err=0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra=park_chosen_bay),
                                [], [], [], tag="park_pivot_in",
                            )
                            stage = "PARK_PIVOT_IN"
                            stage_s = 0.0
                            continue

                    # Drive dead straight east along lane via gyro
                    err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=True)
                    vis_term = 0.0
                    if err_raw is not None and len(pr) >= 1 and len(pl) >= 1:
                        err_f = 0.4 * err_raw + 0.6 * (0.0 if err_f is None else err_f)
                        vis_term = 0.22 * max(-0.10, min(0.10, err_f))
                    w_cmd = max(-0.22, min(0.22, -1.35 * yaw_rel + vis_term))
                    v_cmd = self.cfg["speed_straight"]
                    note = f"b={bfrac:.2f} B1/B2={cnt_bay1}/{cnt_bay2}"

                # ================================================================
                # STAGE 5C..5F: PARK_PIVOT_IN -> PARK_DRIVE_IN -> PAUSE >=2.3s -> REVERSE -> PIVOT_OUT
                # ================================================================
                elif stage == "PARK_PIVOT_IN":
                    yaw_err = wrap(math.pi / 2.0 - yaw_rel)
                    if abs(yaw_err) < 0.09 or yaw_rel >= math.pi / 2.0 - 0.06:
                        print(f"[{el:.1f}s] Повернули на Север (yaw={yaw_deg:+.1f}d) -> заезжаем в клетку!", flush=True)
                        stage = "PARK_DRIVE_IN"
                        park_drive_s = 0.0
                        park_paint_hits = 0
                        stage_s = 0.0
                        continue
                    v_cmd = self.cfg["park_pivot_v"]
                    w_cmd = self.cfg["park_pivot_w"]
                    note = f"to+90d"

                elif stage == "PARK_DRIVE_IN":
                    park_drive_s += ds
                    d_front_bay, _ = corridor_distance(pts, 0.16, min_points=3, x_min=0.08, x_max=1.5)
                    # Vision check from feat/parking-recovery: confirm blue paint directly ahead & center inside bay!
                    blue_ok, bay_off = bay_ahead(bgr, self.cfg)
                    if blue_ok:
                        park_paint_hits += 1
                    vis_steer = 0.0
                    if blue_ok and bay_off is not None and abs(bay_off) < 0.21:
                        vis_steer = max(-0.18, min(0.18, -1.6 * bay_off))

                    # Double-check: if we turned into LEFT bay and see boxes right in front (<0.85m), abort to RIGHT bay!
                    if park_chosen_bay == "left" and park_drive_s < 0.14 and d_front_bay < 0.85:
                        print(
                            f"[{el:.1f}s] В ЛЕВОЙ клетке впереди коробка ({d_front_bay:.2f}м) -> "
                            f"отменяем, возвращаемся на полосу и едем к ПРАВОЙ!",
                            flush=True,
                        )
                        park_chosen_bay = "right"
                        park_abort_to_right = True
                        stage = "PARK_PIVOT_OUT"
                        stage_s = 0.0
                        continue
                    # Blue-bay verification: if NO blue paint ahead after 0.26m, reverse out immediately (never park on white!)
                    if park_chosen_bay == "left" and park_drive_s >= 0.26 and park_paint_hits < 2:
                        print(
                            f"[{el:.1f}s] НЕТ СИНЕЙ КРАСКИ ВПЕРЕДИ (paint={park_paint_hits}, d_in={park_drive_s:.2f}m) -> "
                            f"откат и переезд к ПРАВОЙ клетке!",
                            flush=True,
                        )
                        park_chosen_bay = "right"
                        park_abort_to_right = True
                        stage = "PARK_REVERSE"
                        stage_s = 0.0
                        continue
                    if park_drive_s >= self.cfg["park_entry_dist"] or d_front_bay <= self.cfg["park_front_stop_m"]:
                        why = f"d_in={park_drive_s:.2f}m" if park_drive_s >= self.cfg["park_entry_dist"] else f"lidar={d_front_bay:.2f}m"
                        print(
                            f"[{el:.1f}s] В КЛЕТКЕ ПАРКОВКИ ({why}, blue_hits={park_paint_hits}) -> "
                            f"ПАУЗА {self.cfg['park_pause_s']} с в Hold!",
                            flush=True,
                        )
                        self.save_debug_image(
                            bgr,
                            dict(stage="PARKED", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=0.0, v=0.0, w=0.0, front=min(9.99, d_front_bay), extra=f"{why} bp={park_paint_hits}"),
                            [], [], [], tag="parked",
                        )
                        enabled = False
                        self.pause_in_hold(self.cfg["park_pause_s"], "Парковка")
                        if args.stop_after == "parking":
                            break
                        self.engage_guided()
                        enabled = True
                        stage = "PARK_REVERSE"
                        stage_s = 0.0
                        od_r = self.last["/odom"][1]
                        prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                        print(f"[{clock() - t0:.1f}s] ЗАДНИЙ ХОД С ПАРКОВКИ (гиростабилизация +90d)!", flush=True)
                        continue
                    v_cmd = 0.085
                    w_cmd = max(-0.25, min(0.25, 1.35 * wrap(math.pi / 2.0 - yaw_rel) + vis_steer))
                    note = f"in={park_drive_s:.2f}m bp={park_paint_hits}"

                elif stage == "PARK_REVERSE":
                    # Gyro-stabilized reverse back onto the eastbound lane (leave room for reverse arc)
                    rev_target = max(0.24, park_drive_s - 0.10)
                    if stage_s >= rev_target:
                        print(f"[{el:.1f}s] Выехали задом (s_rev={stage_s:.2f}m, yaw={yaw_deg:+.1f}d) -> обратная дуга на Восток!", flush=True)
                        stage = "PARK_PIVOT_OUT"
                        stage_s = 0.0
                        continue
                    v_cmd = self.cfg["park_reverse_v"]
                    w_cmd = max(
                        -0.30,
                        min(0.30, self.cfg["park_reverse_k_yaw"] * wrap(math.pi / 2.0 - yaw_rel)),
                    )
                    note = f"rev={stage_s:.2f}/{rev_target:.2f}"

                elif stage == "PARK_PIVOT_OUT":
                    # Reverse the entry arc (-v, -w) from feat/parking-recovery so rover returns cleanly to lane centerline (y ~ 0)!
                    yaw_err = wrap(0.0 - yaw_rel)
                    if abs(yaw_err) < 0.09 or yaw_rel <= 0.07:
                        if park_abort_to_right:
                            park_abort_to_right = False
                            park_east_s += 0.22
                            print(f"[{el:.1f}s] Вернулись на полосу (yaw={yaw_deg:+.1f}d, s_east={park_east_s:.2f}m) -> в ПРАВУЮ клетку!", flush=True)
                            stage = "PARK_SEARCH"
                            stage_s = 0.0
                            continue
                        print(f"[{el:.1f}s] ПАРКОВКА ЗАВЕРШЕНА (yaw={yaw_deg:+.1f}d) -> INNER_TO_GATE!", flush=True)
                        self.save_debug_image(
                            bgr,
                            dict(stage="PARK_EXIT_OK", t=el, dist=dist, yaw_deg=yaw_deg,
                                 err=0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra="to_gate"),
                            [], [], [], tag="park_exit",
                        )
                        stage = "INNER_TO_GATE"
                        stage_s = 0.0
                        err_f = None
                        blind_since = None
                        gate_seen_east_to_west = False
                        continue
                    v_cmd = -self.cfg["park_pivot_v"]
                    w_cmd = -self.cfg["park_pivot_w"]
                    note = "rev_arc->0d"

                # ================================================================
                # STAGE 6: INNER_TO_GATE (180-deg right hairpin -> 40cm lane -> gate stop & wait)
                # ================================================================
                elif stage == "INNER_TO_GATE":
                    westbound = abs(wrap(yaw_rel - math.pi)) < 0.42
                    if westbound and stage_s >= 1.2:
                        gate_seen_east_to_west = True

                    red_px, red_cols = detect_gate_bar(bgr, self.cfg)
                    hit_wl, wfrac, wrows = detect_white_stopline(bgr, self.cfg)
                    d_gate_arm, _ = corridor_distance(pts, 0.065, min_points=2, x_min=0.06, x_max=0.60)
                    note = f"r={red_px} wl={wrows} ga={min(9.9, d_gate_arm):.2f}"

                    if gate_seen_east_to_west and stage_s >= self.cfg["gate_min_s_after_park"] and westbound:
                        # Stop ONLY right at the white stop-line OR within 0.38m of the lowered wooden gate bar
                        should_stop = hit_wl or (d_gate_arm <= 0.38)
                        if should_stop:
                            why = f"stopline(rows={wrows})" if hit_wl else f"gate_lidar({d_gate_arm:.2f}m)"
                            print(
                                f"[{el:.1f}s] СТОП ПЕРЕД ШЛАГБАУМОМ ({why}, ga={min(9.99, d_gate_arm):.2f}m, r={red_px}) -> ЖДЁМ ПОДНЯТИЯ!",
                                flush=True,
                            )
                            self.save_debug_image(
                                bgr,
                                dict(stage="GATE_STOP", t=el, dist=dist, yaw_deg=yaw_deg,
                                     err=err_f or 0.0, v=0.0, w=0.0, front=min(9.99, d_gate_arm), extra=f"ga={min(9.9, d_gate_arm):.2f}"),
                                [], [], [], tag="gate_stop",
                            )
                            enabled = False
                            self.call(self.enable, SetBool.Request(data=False), 1.0)
                            self.spin(1.8, lambda: self.last["/ap/status"][1].mode == 4)
                            require(self.last["/ap/status"][1].mode == 4, "Hold у шлагбаума не подтверждён")

                            # Wait in Hold for wooden gate arm to lift above the near-field lidar box [0.06..0.58m]
                            t_gw = clock()
                            pts_g0 = scan_points_robot(self.last["/scan"][1], self.cfg["laser_x_offset"])
                            ga0, _ = corridor_distance(pts_g0, 0.065, min_points=2, x_min=0.06, x_max=0.58)
                            saw_closed_arm = (ga0 <= 0.56)
                            max_red = min(1800, red_px)
                            open_streak = 0
                            last_glog = t_gw
                            while clock() - t_gw < self.cfg["gate_wait_timeout_s"]:
                                self.spin(0.10)
                                bgr_g = self.bgr_from_msg(self.last["/camera/image_raw"][1])
                                pts_g = scan_points_robot(self.last["/scan"][1], self.cfg["laser_x_offset"])
                                ga_now, _ = corridor_distance(pts_g, 0.065, min_points=2, x_min=0.06, x_max=0.58)
                                if ga_now <= 0.56:
                                    saw_closed_arm = True
                                rpx, _ = detect_gate_bar(bgr_g, self.cfg)
                                if rpx < 2000:
                                    max_red = max(max_red, rpx)

                                lidar_clear = (ga_now > 0.58)
                                if saw_closed_arm:
                                    is_open_now = lidar_clear
                                else:
                                    closed_ref = max(max_red, self.cfg["gate_red_closed_px"])
                                    open_thresh = max(100, int(0.42 * closed_ref)) if max_red >= 450 else 90
                                    is_open_now = lidar_clear and (rpx <= open_thresh or max_red < 250)

                                if (clock() - t_gw) >= 1.4 and is_open_now:
                                    open_streak += 1
                                else:
                                    open_streak = 0
                                if clock() - last_glog >= 1.5:
                                    last_glog = clock()
                                    print(
                                        f"  жду шлагбаум... t={clock() - t_gw:.1f}s lidar_arm={min(9.99, ga_now):.2f}m "
                                        f"(saw_closed={saw_closed_arm}) red_px={rpx} streak={open_streak}",
                                        flush=True,
                                    )
                                if open_streak >= 4:
                                    print(
                                        f"[{clock() - t0:.1f}s] ШЛАГБАУМ ОТКРЫТ (lidar={min(9.99, ga_now):.2f}m, red={rpx})! ЕДЕМ К ФИНИШУ!",
                                        flush=True,
                                    )
                                    self.save_debug_image(
                                        bgr_g,
                                        dict(stage="GATE_OPEN", t=clock() - t0, dist=dist, yaw_deg=yaw_deg,
                                             err=0.0, v=0.0, w=0.0, front=min(9.99, ga_now), extra=f"ga={min(9.9, ga_now):.2f}"),
                                        [], [], [], tag="gate_open",
                                    )
                                    break
                            else:
                                print("Тайм-аут ожидания шлагбаума — завершаем безопасно.", flush=True)
                                break

                            if args.stop_after == "gate":
                                break
                            # Align heading tightly along the westbound gate corridor (+/-7 deg) so we never drift into the post
                            od_g = self.last["/odom"][1]
                            cur_yaw_rel = wrap(yaw_from_odom(od_g) - yaw0)
                            gate_pass_yaw = wrap(math.pi + max(-0.12, min(0.12, wrap(cur_yaw_rel - math.pi))))
                            self.engage_guided()
                            enabled = True
                            stage = "TO_FINISH"
                            stage_s = 0.0
                            finish_east_s = 0.0
                            finish_seen_s = None
                            err_f = None
                            blind_since = None
                            od_r = self.last["/odom"][1]
                            prev_x, prev_y = od_r.pose.pose.position.x, od_r.pose.pose.position.y
                            continue

                    # Drive straight east past the remaining parking bay before entering the 180-deg right hairpin!
                    straight_clear_m = max(0.38, 1.15 - park_exit_u_east)
                    if stage_s < straight_clear_m:
                        w_cmd = max(-0.18, min(0.18, -1.35 * yaw_rel))
                        v_cmd = self.cfg["speed_straight"]
                        note = f"clear_park {stage_s:.2f}/{straight_clear_m:.2f}"
                    else:
                        l_scale = self.cfg["gate_lane_scale"] if gate_seen_east_to_west else 0.76
                        err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False, lane_scale=l_scale)
                        if err_raw is None:
                            if not gate_seen_east_to_west:
                                # Inside 180-deg RIGHT hairpin to gate: if blind, keep turning RIGHT around inner white tip
                                v_cmd = self.cfg["speed_turn_sharp"]
                                w_cmd = -0.28
                            else:
                                v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                                    now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                                )
                                if stop_blind:
                                    break
                        else:
                            blind_since = None
                            if not gate_seen_east_to_west:
                                # Allow modest left lane-centering without crossing into the adjacent zig-zag lane
                                err_raw = min(0.18, err_raw)
                            err_f = err_raw if err_f is None else (
                                self.cfg["err_alpha"] * err_raw + (1.0 - self.cfg["err_alpha"]) * err_f
                            )
                            w_cmd = max(
                                -self.cfg["max_turn"],
                                min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom),
                            )
                            if not gate_seen_east_to_west:
                                # Enforce right-hand hairpin progression without cutting the corner before entering the curve
                                w_cmd = min(0.14, w_cmd)
                                if -145.0 < yaw_deg < -35.0 and err_f < 0.08:
                                    w_cmd = min(-0.09, w_cmd)
                            v_cmd = self.compute_curve_speed(abs(err_f))

                # ================================================================
                # STAGE 7: TO_FINISH (pass gate -> 2nd hairpin left -> checkered finish -> stop!)
                # ================================================================
                elif stage == "TO_FINISH":
                    eastbound = abs(wrap(yaw_rel - 0.0)) < 0.35
                    if stage_s >= self.cfg["finish_min_s_after_gate"] and eastbound:
                        finish_east_s += ds
                        hit_f, gfrac, crows = detect_finish_line(bgr, self.cfg)
                        note = f"fin g={gfrac:.2f} c={crows}"
                        if finish_seen_s is None and hit_f:
                            finish_seen_s = finish_east_s
                            print(
                                f"[{el:.1f}s] ВИЖУ ФИНИШНЫЙ СТВОР (g={gfrac:.2f}, c={crows}) -> "
                                f"докат +{self.cfg['finish_roll_in_m']:.2f}m!",
                                flush=True,
                            )
                        rolled_fin = (
                            finish_seen_s is not None
                            and (finish_east_s - finish_seen_s) >= self.cfg["finish_roll_in_m"]
                        )
                        if rolled_fin or finish_east_s >= self.cfg["finish_fallback_east_m"]:
                            why = "rolled_finish" if rolled_fin else "fallback_east"
                            print(
                                f"[{el:.1f}s] ФИНИШ! ПОЛНЫЙ КРУГ ЗАВЕРШЁН ({why}, dist={dist:.2f}m, t={el:.1f}s)!",
                                flush=True,
                            )
                            self.save_debug_image(
                                bgr,
                                dict(stage="FINISH_WIN", t=el, dist=dist, yaw_deg=yaw_deg,
                                     err=0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra=why),
                                [], [], [], tag="finish_win",
                            )
                            break

                    if stage_s < 0.62:
                        # Drive straight through the open barrier gate + gentle lidar side-post centering
                        blind_since = None
                        err_f = 0.0
                        post_push = 0.0
                        near_post = detect_nearest_box_cluster(pts, x_min=0.04, x_max=0.38, half_y=0.17, min_points=3)
                        if near_post is not None:
                            _, npy, _ = near_post
                            if abs(npy) < 0.16:
                                post_push = (1.0 if npy < 0.0 else -1.0) * 0.12
                        w_cmd = max(-0.20, min(0.20, 1.35 * wrap(gate_pass_yaw - yaw_rel) + post_push))
                        v_cmd = self.cfg["speed_straight"]
                        note = f"gate_pass s={stage_s:.2f}"
                    elif finish_seen_s is not None:
                        # Roll straight across the checkered/green finish mat by gyro (ignore vision confusion on start/finish markings!)
                        blind_since = None
                        w_cmd = max(-0.20, min(0.20, -1.35 * yaw_rel))
                        v_cmd = self.cfg["speed_straight"]
                        note = f"finish_roll {finish_east_s - finish_seen_s:.2f}/{self.cfg['finish_roll_in_m']:.2f}"
                    else:
                        l_scale = self.cfg["gate_lane_scale"] if stage_s < 1.2 else 0.88
                        err_raw, pl, pr, pc = detect_lane_road(bgr, self.cfg, straight_mode=False, lane_scale=l_scale)
                        if err_raw is None:
                            if not eastbound and stage_s >= 0.90:
                                # Inside 2nd (LEFT) hairpin around yellow tip toward finish
                                v_cmd = self.cfg["speed_turn_sharp"]
                                w_cmd = 0.28
                            else:
                                v_cmd, w_cmd, err_f, blind_since, blind_yaw, stop_blind = self._handle_blind(
                                    now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump
                                )
                                if stop_blind:
                                    break
                        else:
                            blind_since = None
                            err_f = err_raw if err_f is None else (
                                self.cfg["err_alpha"] * err_raw + (1.0 - self.cfg["err_alpha"]) * err_f
                            )
                            w_cmd = max(
                                -self.cfg["max_turn"],
                                min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f - self.cfg["kd_gyro"] * w_odom),
                            )
                            if not eastbound and stage_s >= 1.15 and yaw_deg < -15.0:
                                # Keep turning LEFT only while still inside the 2nd hairpin (-180 -> -15 deg), never block right correction after exit!
                                w_cmd = max(-0.06, w_cmd)
                            v_cmd = self.compute_curve_speed(abs(err_f))

                # ================================================================
                # Anti-stall boost (prevents sitting still in tight zig-zag / hairpins)
                # ================================================================
                if stage in ("BUMPS_ZIGZAG", "TO_PARKING", "INNER_TO_GATE", "TO_FINISH", "SLALOM_BOXES"):
                    if v_cmd > 0.02 and abs(v_odom) < 0.012 and abs(w_odom) < 0.045:
                        if stall_since is None:
                            stall_since = now_t
                        elif (now_t - stall_since) >= self.cfg["stall_detect_s"]:
                            boost_until = now_t + self.cfg["stall_boost_s"]
                            stall_since = None
                    else:
                        stall_since = None
                    if now_t < boost_until:
                        v_cmd = max(v_cmd, self.cfg["stall_boost_v"])
                        note = (note + " BOOST").strip()

                self.cmd(v_cmd, w_cmd)

                err_disp = 0.0 if err_f is None else err_f
                self.csv_writer.writerow([
                    f"{el:.2f}", stage, f"{dist:.3f}", f"{stage_s:.3f}", f"{yaw_deg:.1f}",
                    "" if err_raw is None else f"{err_raw:.4f}", f"{err_disp:.4f}",
                    f"{v_cmd:.3f}", f"{w_cmd:.3f}", f"{v_odom:.3f}", f"{w_odom:.3f}",
                    len(pl), len(pr), f"{min(9.99, d_bump):.2f}", note,
                ])
                self.save_debug_image(
                    bgr,
                    dict(stage=stage, t=el, dist=dist, yaw_deg=yaw_deg,
                         err=err_disp, v=v_cmd, w=w_cmd, front=min(9.99, d_bump), extra=note),
                    pl, pr, pc,
                )

                if step % 5 == 0:
                    print(
                        f"[{stage[:9]:9s}] t={el:5.1f}s d={dist:5.2f}m s={stage_s:4.2f} yaw={yaw_deg:+6.1f}d "
                        f"err={err_disp:+.3f} v={v_cmd:+.3f} w={w_cmd:+.3f} fr={min(9.99, d_bump):.2f}m {note}",
                        flush=True,
                    )
                step += 1
                self.spin(0.08)

            if "/camera/image_raw" in self.last:
                bgr_f = self.bgr_from_msg(self.last["/camera/image_raw"][1])
                self.save_debug_image(
                    bgr_f,
                    dict(stage="END", t=clock() - t0, dist=dist, yaw_deg=yaw_deg,
                         err=err_f or 0.0, v=0.0, w=0.0, front=9.99, extra="done"),
                    [], [], [], tag="end",
                )
            print(
                f"Завершено: stage={stage} dist={dist:.2f} м, t={clock() - t0:.1f} с, "
                f"кадров={self.img_idx}, папка={self.run_dir}",
                flush=True,
            )
        finally:
            self.stop_final(enabled)
            self.close_logs()

    def _handle_blind(self, now_t, el, dist, yaw_rel, yaw_deg, err_f, blind_since, blind_yaw, bgr, d_bump):
        if blind_since is None:
            blind_since = now_t
            blind_yaw = yaw_rel
        blind_dt = now_t - blind_since
        if blind_dt > self.cfg["blind_stop_s"]:
            self.save_debug_image(
                bgr,
                dict(stage="BLIND_STOP", t=el, dist=dist, yaw_deg=yaw_deg,
                     err=err_f or 0.0, v=0.0, w=0.0, front=min(9.99, d_bump), extra="blind"),
                [], [], [], tag="blind_stop",
            )
            print(f"[{el:.1f}s] СТОП: разметка потеряна на {blind_dt:.1f} с", flush=True)
            return 0.0, 0.0, err_f, blind_since, blind_yaw, True
        if blind_dt <= self.cfg["blind_straight_s"]:
            w_cmd = max(-0.18, min(0.18, -1.1 * wrap(yaw_rel - blind_yaw)))
            v_cmd = self.cfg["speed_straight"]
            return v_cmd, w_cmd, err_f, blind_since, blind_yaw, False
        err_f = 0.0 if err_f is None else (err_f * 0.85)
        w_cmd = max(-self.cfg["max_turn"], min(self.cfg["max_turn"], self.cfg["kp_curve"] * err_f))
        v_cmd = self.cfg["speed_turn_mid"]
        return v_cmd, w_cmd, err_f, blind_since, blind_yaw, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait-light", action="store_true")
    ap.add_argument("--start-stage", choices=("sprint", "bumps", "slalom", "to_parking", "parking", "gate", "finish"), default="sprint")
    ap.add_argument("--stop-after", choices=("stripes", "boxes_detect", "slalom", "parking", "gate", "finish"), default="finish")
    ap.add_argument("--skip-parking", action="store_true")
    ap.add_argument("--max-time", type=float, default=240.0)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("params.yaml").read_text())
    require(socket.gethostname() == "orangepi5" and os.environ["ROS_DOMAIN_ID"] == "23", "Expected isolated robot 00")

    runs_root = Path("runs")
    runs_root.mkdir(exist_ok=True)
    stamp_str = time.strftime("%Y%m%d_%H%M%S") + ("_dry" if args.dry_run else "")
    run_dir = (runs_root / f"run_{stamp_str}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = runs_root / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir.name)
    except Exception:
        pass

    install = Path("../sensors/install")
    with contextlib.ExitStack() as stack:
        def start(label, *cmd):
            stack.enter_context(process("mission-" + label, cmd))
        start("scan", install / "sllidar_ros2/lib/sllidar_ros2/sllidar_node",
              "--ros-args", "-p", "serial_port:=/dev/ttyS0", "-p", "serial_baudrate:=460800",
              "-p", "frame_id:=laser_frame", "-p", "angle_compensate:=true", "-p", "scan_mode:=Standard")
        start("agent", install / "micro_ros_agent/lib/micro_ros_agent/micro_ros_agent",
              "serial", "--dev", "/dev/ttyS3", "-b", "115200", "-v", "3")
        time.sleep(5)
        subprocess.run([sys.executable, "-u", "../bibika/inspect_ap.py"], timeout=23, check=True)
        start("camera", sys.executable, "-Bu", "../bibika/usb_camera.py")
        # Use runtime_fast.py wrapper (all robocar_runtime watchdogs + Hold=4 intact, max_v=0.35 m/s for ~8s sprint)
        start("runtime", sys.executable, "-Bu", "runtime_fast.py",
              "--ros-args", "-p", "ap_estimator_verified:=true",
              "-p", "max_linear_speed:=0.35", "-p", "max_angular_speed:=0.42")
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = FullMissionNode(cfg, run_dir)
        try:
            node.run(args)
        finally:
            node.close_logs()
            node.n.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, cancel)
    try:
        main()
    except Exception as e:
        print("Остановлено:", e, flush=True)
        sys.exit(1)
