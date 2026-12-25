"""Stations 5-7. All coordinates are local to the parking straight.
No world pose, model identity, ground truth or ROS dependency in the controller.
"""

from collections import deque
from math import atan2, cos, sin, pi, hypot, isfinite
import numpy as np

from vision_track import (
    detect_blue_parking,
    detect_finish_line,
    detect_gate_bar,
    detect_lane_road,
    detect_white_stopline,
)


def wrap(a):
    return atan2(sin(a), cos(a))


def limit(x, cap):
    return max(-cap, min(cap, x))


class Stop(RuntimeError):
    """A failed precondition terminates the run. Never silently try a third bay."""


def check(ok, reason):
    if not ok:
        raise Stop(reason)


class Scan:
    """Keep valid no-return rays (+inf) separate from invalid ones (NaN, 0).
    All distances relative to the drive axle, not the laser head.
    """

    def __init__(self, msg, offset):
        r = np.asarray(msg.ranges, dtype=float)
        check(
            r.size >= 90
            and 0 < abs(msg.angle_increment) < 0.1
            and msg.range_max > 1.5
            and msg.range_min > 0,
            "scan geometry",
        )
        self.a = msg.angle_min + np.arange(len(r)) * msg.angle_increment + pi
        self.offset = offset
        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        check(valid.sum() >= 3, "no valid lidar returns")
        self.r = np.where(valid, r, np.where(np.isposinf(r), msg.range_max, 0.0))
        self.x = offset + r[valid] * np.cos(self.a[valid])
        self.y = r[valid] * np.sin(self.a[valid])

    def clear(self, x, y, half_width, beyond):
        dx = x - self.offset
        d = hypot(dx, y)
        ray = np.cos(self.a - atan2(y, dx)) > cos(atan2(half_width, d))
        return ray.sum() >= 5 and (self.r[ray] > d + beyond).mean() >= 0.85

    def bumper(self, reverse=False):
        d = -self.x if reverse else self.x
        hits = d[(d > 0.05) & (abs(self.y) < 0.13)]
        return float(np.partition(hits, 1)[1]) if len(hits) >= 2 else 9.99

    def flag(self):
        # Offset vertical flag, base of raised arm is outside the corridor.
        m = (self.x > 0.25) & (self.x < 0.91) & (abs(self.y) < 0.18)
        if m.sum() < 2:
            return None
        near = m & (self.x < self.x[m].min() + 0.08)
        if near.sum() < 2:
            return None
        return float(np.median(self.x[near])), float(np.median(self.y[near]))


class Route:
    """Straight, semicircle, straight. Look ahead on the same local path."""

    def __init__(self, start, turn, radius):
        angles = np.linspace(0.0, pi, 121)
        x = np.r_[
            np.linspace(start, turn, 180),
            turn + radius * np.sin(angles),
            np.linspace(turn, turn - 1.9, 191),
        ]
        y = np.r_[np.zeros(180), radius * (np.cos(angles) - 1), np.full(191, -2 * radius)]
        self.x, self.y = x, y
        self.s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]

    def steer(self, x, y, yaw, speed):
        i = int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        check(hypot(self.x[i] - x, self.y[i] - y) < 0.18, "off route")
        j = min(len(self.x) - 1, int(np.searchsorted(self.s, self.s[i] + 0.28)))
        dx, dy = self.x[j] - x, self.y[j] - y
        bearing = wrap(atan2(dy, dx) - yaw)
        check(abs(bearing) < 1.0, "heading diverged")
        return 2 * speed * sin(bearing) / max(0.1, hypot(dx, dy))


class Navigator:
    def __init__(self, cfg, start="parking"):
        self.c = cfg
        self.stage = {
            "parking": "SEARCH",
            "exit": "REJOIN",
            "skip": "REJOIN",
            "gate": "GATE",
            "finish": "FINISH",
        }[start]
        self.x = self.y = self.yaw = 0.0
        self.second = cfg["park_first_m"] + cfg["park_bay_spacing"] if start == "skip" else 0.0
        self.turn = self.second + cfg["gate_turn_after_second_m"]
        self.gate_line = self.turn - cfg["gate_line_after_turn_m"]
        if start == "gate":
            self.x, self.y = self.gate_line + 0.65, -2 * cfg["gate_radius_m"]
        if start == "finish":
            self.x, self.y = self.gate_line + 0.15, -2 * cfg["gate_radius_m"]
        self.route = None
        self.s = self.total = 0.0
        self.first = cfg["park_first_m"]
        self.radius = cfg["park_pivot_v"] / cfg["park_pivot_w"]
        self.chosen = 0
        self.votes = deque(maxlen=5)
        self.blue = self.lock = self.line = self.finish = self.open = 0
        self.scan_id = self.cam_id = self.blind = self.entered = None
        self.flag = self.roll = None
        self.red = 0
        self.note = ""
        self.err = None
        self.front = 9.99
        self.last_motion = None
        self.last_scan_t = self.last_cam_t = None
        self.mark = None

    def change(self, stage, t):
        self.stage, self.s, self.entered = stage, 0.0, t
        self.held = 0.0
        self.blind = self.mark = None
        self.note = ""

    def local(self, x, y):
        dx, dy = x - self.x, y - self.y
        return dx * cos(self.yaw) + dy * sin(self.yaw), -dx * sin(self.yaw) + dy * cos(self.yaw)

    def observe_bays(self, scan):
        # Only one occupied marker is specified. Never infer a free bay from silence alone.
        u = self.x + scan.x * cos(self.yaw) - scan.y * sin(self.yaw)
        v = self.y + scan.x * sin(self.yaw) + scan.y * cos(self.yaw)
        area = (v > 0.36) & (v < 1.12)
        centers = (self.first, self.first + self.c["park_bay_spacing"])
        hits = [u[area & (abs(u - center) < 0.245)] for center in centers]
        counts = [len(h) for h in hits]
        self.note = f"hits={counts} blue={self.blue}"
        occupied = int(counts[1] > counts[0])
        free = 1 - occupied
        h = hits[occupied]
        # A single stray point is not a second marker. Repeated clusters block the turn.
        if len(h) < 3 or counts[free] >= 2 or np.ptp(h) > 0.25:
            return None
        offset = 0.5 * (h.min() + h.max()) - centers[occupied]
        if abs(offset) > 0.20:
            return None
        target = centers[free] + offset
        dx, dy = self.local(target, 0.81)
        if not scan.clear(dx, dy, 0.10, 0.06):
            return None
        return free + 1, float(offset)

    def approach(self, t, scan, frame):
        c = self.c
        if self.new_cam:
            blue, _ = detect_blue_parking(frame, c)
            self.blue = min(4, self.blue + 1) if blue else max(0, self.blue - 1)
        if self.new_scan:
            self.votes.append(self.observe_bays(scan))
        if not self.chosen:
            good = [v for v in self.votes if v]
            if len(good) >= 4 and self.blue >= 2 and len({v[0] for v in good}) == 1:
                offsets = [v[1] for v in good]
                check(np.ptp(offsets) < 0.11, "unstable bay position")
                self.chosen = good[0][0]
                self.first += float(np.median(offsets))
                self.second = self.first + c["park_bay_spacing"]
                self.target = self.first if self.chosen == 1 else self.second
                self.turn = self.second + c["gate_turn_after_second_m"]
                self.gate_line = self.turn - c["gate_line_after_turn_m"]
                self.votes.clear()
                self.change("APPROACH", t)
            else:
                check(
                    self.x < self.first - self.radius - 0.04, "bay unknown: check blue paint and lidar"
                )
                return 0.06, limit(-1.5 * self.yaw, 0.20)
        # Slow slightly for one bad observation. Never cross the turn point
        # on a stale decision or turn through a newly detected cluster.
        if self.x >= self.target - self.radius:
            check(self.x < self.target - self.radius + 0.045, "turn point passed")
            confirmed = sum(1 for v in self.votes if v and v[0] == self.chosen and abs(v[1]) < 0.11)
            if not (confirmed >= 3 and self.votes[-1] and self.votes[-1][0] == self.chosen):
                check(self.x < self.target - self.radius + 0.025, "bay not confirmed before turn")
                return 0.055, limit(-1.6 * self.yaw, 0.20)
            check(abs(self.yaw) < 0.13 and abs(self.y) < 0.06, "parking approach misaligned")
            self.change("TURN_IN", t)
            return c["park_pivot_v"], c["park_pivot_w"]
        return 0.085, limit(-1.6 * self.yaw - 1.5 * self.y, 0.22)

    def parking(self, t, scan, frame, still):
        c = self.c
        if self.stage in ("SEARCH", "APPROACH"):
            return self.approach(t, scan, frame)
        if self.stage == "TURN_IN":
            check(-0.25 < self.yaw < 1.85, "turn-in heading")
            if self.yaw < pi / 2 - 0.065:
                check(self.s < 0.38, "turn-in overrun")
                return c["park_pivot_v"], c["park_pivot_w"]
            self.change("ENTER", t)
        if self.stage == "ENTER":
            check(
                abs(self.x - self.target) < 0.12 and abs(self.yaw - pi / 2) < 0.24, "entry misaligned"
            )
            check(self.front > c["park_front_stop_m"], "obstacle in bay")
            if self.y < c["park_depth_m"]:
                return 0.085, limit(1.6 * (pi / 2 - self.yaw) + 2.0 * (self.x - self.target), 0.22)
            self.change("PARKED", t)
        if self.stage == "PARKED":
            check(t - self.entered < 12.0, "parking not stationary")
            check(
                abs(self.y - c["park_depth_m"]) < 0.08 and abs(self.x - self.target) < 0.11,
                "parking drift",
            )
            self.hold_timer(t, still)
            if self.held < c["park_pause_s"]:
                return 0.0, 0.0
            self.change("REVERSE", t)
        if self.stage == "REVERSE":
            check(
                abs(self.yaw - pi / 2) < 0.32 and self.y < c["park_depth_m"] + 0.10,
                "wrong reverse direction",
            )
            if self.y > self.radius:
                check(abs(self.x - self.target) < 0.12, "reverse misaligned")
                return c["park_reverse_v"], limit(
                    1.6 * wrap(pi / 2 - self.yaw) - 2.0 * (self.x - self.target), 0.22
                )
            self.change("TURN_OUT", t)
        if self.stage == "TURN_OUT":
            # Reverse the entry arc. A forward clockwise arc would add another radius to y.
            check(-0.15 < self.yaw < 1.86, "turn-out heading")
            if self.yaw > 0.065:
                check(self.s < 0.38 and self.y > -0.08, "reverse arc overrun")
                return -c["park_pivot_v"], -c["park_pivot_w"]
            check(abs(self.y) < 0.09 and abs(self.yaw) < 0.14, "did not return to lane")
            self.change("REJOIN", t)
        return self.road(t, scan, frame, still)

    def hold_timer(self, t, still):
        if not still:
            self.mark = None
        elif self.mark is None:
            self.mark = t
        self.held = 0.0 if self.mark is None else t - self.mark

    def wait_gate(self, t, scan, frame, still):
        c = self.c
        self.hold_timer(t, still)
        check(t - self.entered < c["gate_wait_timeout_s"], "gate timeout")
        if not still:
            self.open = 0
        if self.new_cam and self.new_scan:
            red, _ = detect_gate_bar(frame, c)
            flag = scan.flag()
            self.red = max(red, self.red)
            if flag:
                self.flag = flag
            visible = self.red >= c["gate_red_closed_px"]
            lifted = self.flag is not None and scan.clear(*self.flag, 0.055, 0.10)
            visual = visible and red < 0.32 * self.red
            clear = (
                flag is None
                and (lifted if self.flag else visual)
                and (not visible or visual)
                and scan.clear(0.66, 0.0, 0.09, 0.04)
            )
            self.open = self.open + 1 if self.held >= 3.0 and clear else 0
            self.note = f"hold={self.held:.1f} red={red}/{self.red} open={self.open}"
            if self.open >= 5:
                self.change("FINISH", t)
                self.route = None
                return 0.08, 0.0
        return 0.0, 0.0

    def road(self, t, scan, frame, still):
        c = self.c
        if self.stage == "WAIT_GATE":
            return self.wait_gate(t, scan, frame, still)
        final = self.stage == "FINISH"
        if self.route is None:
            if final:
                self.route = Route(
                    -self.x, c["finish_turn_after_line_m"] - self.gate_line, c["finish_radius_m"]
                )
            else:
                self.route = Route(self.x, self.turn, c["gate_radius_m"])
        x, y, a = self.x, self.y, self.yaw
        if final:
            x, y, a = -x, y + 2 * c["gate_radius_m"], wrap(pi - a)
        narrow = (
            final
            and x < c["finish_turn_after_line_m"] - self.gate_line - 0.10
            or not final
            and abs(a) > 2.65
        )
        # Use the original lane tracker with exposure compensation only after parking.
        # Do not let glare in the middle of a white stop line reset the road threshold.
        patch = frame[225:380:5, ::5, 2]
        dark, light = np.percentile(patch, [20, 98])
        lane_cfg = c
        if light - dark >= 43:
            lane_cfg = dict(c, road_red_max=float(np.clip(dark + 0.6 * (light - dark), 85, 185)))
        self.err, left, right, pts = detect_lane_road(
            frame, lane_cfg, lane_scale=c["gate_lane_scale"] if narrow else 1.0, exclude_blue=True
        )
        valid = self.err is not None and len(pts) >= 2
        if valid:
            self.blind = None
        elif self.blind is None:
            self.blind = t
        check(self.blind is None or t - self.blind < 1.5, "lane lost")
        self.note = f"lane={len(left)}/{len(right)}"
        # On straight segments estimate lateral drift from paired edges, rejecting
        # the mouth of a bay, a stop stripe, or the tip of a hairpin as outliers.
        forward = abs(a) < 0.12
        on_gate_lane = not final and abs(a) > pi - 0.12 and self.x - self.gate_line > 0.52
        on_parking_lane = not final and forward and self.turn - self.x > 0.55
        after_gate = (
            final
            and forward
            and x < c["finish_turn_after_line_m"] - self.gate_line - 0.48
            and self.s > 0.36
        )
        if valid and self.new_cam and (on_parking_lane or on_gate_lane or after_gate):
            right_by_row = {row: u for u, row in right}
            widths = []
            for u, row in left:
                if row not in right_by_row:
                    continue
                other = right_by_row[row]
                nominal = 2 * (186.0 + 3.63 * (row - 260)) * (c["gate_lane_scale"] if narrow else 1.0)
                if 0.72 * nominal < other - u < 1.29 * nominal:
                    widths.append(
                        ((u + other) * 0.5 - c["target_x"]) * (0.4 if narrow else 0.65) / (other - u)
                    )
            if len(widths) >= 2 and np.ptp(widths) < 0.065:
                lateral = float(np.median(widths)) - 0.31 * wrap(self.yaw - (pi if narrow else 0.0))
                estimate = (-2 * c["gate_radius_m"] - lateral) if narrow else lateral
                self.y += limit(0.12 * (estimate - self.y), 0.004)
                y = self.y + 2 * c["gate_radius_m"] if final else self.y
        if self.stage == "REJOIN":
            if self.new_cam:
                self.lock = self.lock + 1 if valid and abs(self.err) < 0.42 and abs(a) < 0.16 else 0
            if self.lock >= 4:
                self.change("GATE", t)
            check(self.s < 0.24, "cannot reacquire lane")
        elif not final and abs(a) > 2.75:
            dist = self.x - self.gate_line
            if dist < 0.54:
                hit, _, _ = detect_white_stopline(frame, c)
                red, _ = detect_gate_bar(frame, c)
                flag = scan.flag()
                if self.new_cam:
                    self.line = self.line + 1 if hit else 0
                self.note += f" line={self.line} red={red} flag={flag}"
                if self.line >= 2 or (flag and flag[0] < 0.61):
                    self.red, self.flag = red, flag
                    if flag:
                        # The hanging flag is 38 cm beyond the stop line.
                        correction = flag[0] - 0.38 - dist
                        self.x += limit(correction, 0.14)
                    self.change("WAIT_GATE", t)
                    return 0.0, 0.0
                check(dist > 0.10, "gate stop line not confirmed")
        elif final and abs(a) > 2.75:
            if self.new_cam and self.roll is None:
                hit, g, rows = detect_finish_line(frame, c)
                self.finish = self.finish + 1 if hit else 0
                self.note += f" finish={self.finish} green={g:.2f} rows={rows}"
                if self.finish >= 2:
                    self.roll = self.s
            if self.roll is not None and self.s - self.roll >= c["finish_roll_in_m"]:
                self.change("DONE", t)
                return 0.0, 0.0
            check(self.s < 3.70, "finish not confirmed")
        speed = 0.075 if self.stage == "REJOIN" or not valid else 0.115
        w = self.route.steer(x, y, a, speed) * (-1 if final else 1)
        if valid:
            w += limit(0.22 * self.err, 0.045)
        return speed, limit(w, 0.35)

    def tick(self, t, travel, yaw, scan, frame, scan_id, cam_id, still=False):
        check(all(isfinite(v) for v in (t, travel, yaw)) and abs(travel) < 0.12, "odometry jump")
        check(frame.shape == (480, 640, 3) and np.ptp(frame) > 10, "invalid camera")
        if self.entered is None:
            self.entered = t
        if self.total or self.mark is not None:
            check(abs(wrap(yaw - self.yaw)) < 0.35, "heading jump")
        mid = yaw - 0.5 * wrap(yaw - self.yaw)
        self.x += travel * cos(mid)
        self.y += travel * sin(mid)
        self.yaw = yaw
        self.s += abs(travel)
        self.total += abs(travel)
        self.new_scan = scan_id != self.scan_id
        self.new_cam = cam_id != self.cam_id
        if self.new_cam:
            self.last_cam_t = t
        if self.new_scan:
            self.last_scan_t = t
        check(
            self.last_cam_t is not None
            and self.last_scan_t is not None
            and t - self.last_cam_t < 0.45
            and t - self.last_scan_t < 0.45,
            "sensor stream frozen",
        )
        self.scan_id, self.cam_id = scan_id, cam_id
        self.front = scan.bumper()
        if self.stage in ("REJOIN", "GATE", "WAIT_GATE", "FINISH"):
            v, w = self.road(t, scan, frame, still)
        else:
            v, w = self.parking(t, scan, frame, still)
        if v < 0:
            check(scan.bumper(True) > self.c["rear_stop_m"], "rear obstacle")
            check(scan.clear(-0.36, 0.0, 0.10, 0.04), "rear scan uncertain")
        elif v > 0:
            check(self.front >= self.c["bumper_stop_m"], "front obstacle")
        if not v:
            self.last_motion = None
        elif self.last_motion is None or abs(travel) > 0.001:
            self.last_motion = t
        else:
            check(t - self.last_motion < 1.5, "motion stalled")
        return v, w
