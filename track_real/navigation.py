"""Stations 5-7. All coordinates are local to the parking straight.
No world pose, model identity, ground truth or ROS dependency in the controller.
"""

from collections import deque
from math import atan2, cos, sin, pi, hypot, isfinite
import numpy as np

from vision_track import (
    bay_guidance,
    raised_bands,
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

    def flag(self, half=0.18):
        # Offset vertical flag, base of raised arm is outside the corridor.
        m = (self.x > 0.25) & (self.x < 0.91) & (abs(self.y) < half)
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
        self.second = (
            cfg["park_first_m"] + cfg["park_bay_spacing"] if start in ("parking", "skip") else 0.0
        )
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
        self.attempt = 1
        self.skipped = ""
        self.entered_bay = False
        self.paint = 0
        self.centres = deque(maxlen=5)
        self.initial_target = None
        self.bad_alignment = 0
        self.last_paint = None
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
        if len(h) < 3 or counts[free] >= 2 or np.ptp(h) > 0.41:
            return None
        offset = 0.5 * (h.min() + h.max()) - centers[occupied]
        if abs(offset) > 0.20:
            return None
        target = centers[free] + offset
        dx, dy = self.local(target, 0.81)
        if not scan.clear(dx, dy, 0.10, 0.06):
            return None
        return free + 1, float(offset)

    def bypass(self, t, reason):
        self.skipped = reason
        self.change("REJOIN", t)
        self.note = f"SKIP {reason}"
        return 0.06, limit(-1.6 * self.yaw, 0.2)

    def approach(self, t, scan, frame):
        c = self.c
        if self.new_cam:
            blue, _ = detect_blue_parking(frame, c)
            self.blue = min(4, self.blue + 1) if blue else max(0, self.blue - 1)
        if self.new_scan:
            self.votes.append(self.observe_bays(scan))
        if not self.chosen:
            # Three views on the move. A positive result ends the search immediately.
            # A glimpse of blue supports a smaller quorum; a clear scan of the
            # marker is sufficient if the side of the image is washed out.
            good = [v for v in self.votes if v]
            offsets = [v[1] for v in good]
            if (
                len(good) >= (3 if self.blue else 4)
                and len({v[0] for v in good}) == 1
                and np.ptp(offsets) < 0.11
                and self.votes[-1]
            ):
                self.chosen = good[0][0]
                shift = float(np.median(offsets))
                self.first += shift
                self.second = self.first + c["park_bay_spacing"]
                self.target = self.first if self.chosen == 1 else self.second
                self.turn = self.second + c["gate_turn_after_second_m"]
                self.gate_line = self.turn - c["gate_line_after_turn_m"]
                self.initial_target = self.target
                self.votes = deque(((v[0], v[1] - shift) if v else None for v in self.votes), maxlen=5)
                self.change("APPROACH", t)
            else:
                if self.x >= (0.065, 0.135, 0.225)[self.attempt - 1]:
                    if self.attempt == 3:
                        return self.bypass(t, "ambiguous bays")
                    self.attempt += 1
                    self.votes.clear()
                return 0.06, limit(-1.5 * self.yaw, 0.2)
        # Once selected, recheck the target itself. The marker in the other
        # bay can disappear from view while its neighbour remains clear.
        # Keep the occupied marker as a moving range reference on the
        # approach. Do not accumulate a turn distance from noisy path length.
        if self.new_scan:
            good = [v[1] for v in self.votes if v and v[0] == self.chosen]
            if len(good) >= 3 and np.ptp(good) < 0.055:
                shift = limit(float(np.median(good)), 0.004)
                if abs(self.target + shift - self.initial_target) < 0.135:
                    self.first += shift
                    self.second += shift
                    self.target += shift
                    self.turn += shift
                    self.gate_line += shift
                    self.votes = deque(
                        ((v[0], v[1] - shift) if v else None for v in self.votes), maxlen=5
                    )
        turn_at = self.target - self.radius * (1 - sin(self.yaw)) - 0.008
        if self.x >= turn_at:
            beyond = self.x - turn_at
            if beyond > 0.04:
                return self.bypass(t, "turn passed")
            dx, dy = self.local(self.target, 0.81)
            visible = scan.clear(dx, dy, 0.12, 0.08)
            u = self.x + scan.x * cos(self.yaw) - scan.y * sin(self.yaw)
            v = self.y + scan.x * sin(self.yaw) + scan.y * cos(self.yaw)
            blocked = np.count_nonzero((abs(u - self.target) < 0.22) & (v > 0.31) & (v < 1.1)) >= 2
            if blocked or not visible or abs(self.yaw) > 0.15 or abs(self.y) > 0.075:
                if beyond >= 0.026:
                    return self.bypass(t, "turn unsafe")
                return 0.055, limit(-1.6 * self.yaw, 0.2)
            self.change("TURN_IN", t)
            return c["park_pivot_v"], c["park_pivot_w"]
        return 0.085, limit(-1.6 * self.yaw - 1.5 * self.y, 0.22)

    def inside(self):
        """CAD envelope about the drive axle. Require every corner inside paint."""
        m = self.c["park_margin_m"]
        half = (self.c["park_bay_spacing"] - self.c["park_line_m"]) / 2 - m
        mouth = self.c["park_mouth_m"]
        for u in (-0.213, 0.070):
            for v in (-0.11025, 0.11025):
                lateral = self.x - self.target + u * cos(self.yaw) - v * sin(self.yaw)
                depth = self.y + u * sin(self.yaw) + v * cos(self.yaw) - mouth
                if abs(lateral) > half or not m <= depth <= self.c["park_length_m"] - m:
                    return False
        return True

    def retreat(self, t, scan, frame, still, reason):
        # Only from a known entry path and with a clear rear sector (checked in tick).
        self.skipped = reason
        self.change("REVERSE", t)
        return self.parking(t, scan, frame, still)

    def parking(self, t, scan, frame, still):
        c = self.c
        if self.stage in ("SEARCH", "APPROACH"):
            return self.approach(t, scan, frame)
        if self.stage == "TURN_IN":
            check(-0.25 < self.yaw < 1.85, "turn-in heading")
            if self.yaw < pi / 2 - 0.065:
                check(self.s < 0.38, "turn-in overrun")
                # Use remaining radius to compensate for a slow motor response.
                radius = (self.target - self.x) / max(0.12, 1 - sin(self.yaw))
                speed = c["park_pivot_v"]
                if self.yaw < 0.94:
                    radius = max(self.radius - 0.022, min(self.radius + 0.035, radius))
                    return speed, min(0.36, speed / radius)
                return speed, c["park_pivot_w"]
            self.change("ENTER", t)
        if self.stage == "ENTER":
            check(abs(self.x - self.target) < 0.12 and abs(self.yaw - pi / 2) < 0.24, "entry misaligned")
            # A tall marker off the forward centreline can still hit the
            # shoulder or a wheel. Check the whole front and a short lead.
            shoulder = (scan.x > -0.08) & (scan.x < 0.24) & (abs(scan.y) < 0.155)
            if self.front <= c["park_front_stop_m"] or shoulder.sum() >= 2:
                return self.retreat(t, scan, frame, still, "obstacle in bay")
            if self.new_cam and self.chosen:
                seen, offset, divider = bay_guidance(frame, c, self.chosen)
                if seen:
                    self.paint += 1
                    self.last_paint = self.y
                if seen and offset is not None and self.y < 0.56:
                    # Remove heading error at the viewing distance. The divider
                    # identifies the correct side even when looking at both bays.
                    miss = offset * sin(self.yaw) + 0.40 * cos(self.yaw)
                    self.bad_alignment = self.bad_alignment + 1 if divider and abs(miss) > 0.15 else 0
                    if self.bad_alignment >= 2:
                        return self.retreat(t, scan, frame, still, "divider across wheels")
                    if abs(miss) < 0.15 and self.initial_target is not None:
                        self.centres.append(self.x + miss)
                        if len(self.centres) >= 3:
                            delta = limit(float(np.median(self.centres)) - self.initial_target, 0.105)
                            correction = limit(self.initial_target + delta - self.target, 0.009)
                            self.target += correction
                            self.second += correction
                            self.turn += correction
                            self.gate_line += correction
                self.note = f"paint={self.paint} divider={int(divider)} offset={offset}"
            if self.y >= 0.265 and self.paint < 2:
                return self.retreat(t, scan, frame, still, "no blue bay ahead")
            if self.last_paint is not None and self.y - self.last_paint > 0.115 and self.y < 0.69:
                return self.retreat(t, scan, frame, still, "bay lost")
            if self.y < c["park_depth_m"]:
                # Correct early, straighten before the final stop.
                v = (
                    0.062
                    if abs(self.x - self.target) > 0.05 or self.y > c["park_depth_m"] - 0.08
                    else 0.085
                )
                gain = 4.8 if self.y < 0.57 else 1.5
                return v, limit(1.7 * (pi / 2 - self.yaw) + gain * (self.x - self.target), 0.24)
            check(self.inside(), "body not inside selected bay")
            self.entered_bay = True
            self.change("PARKED", t)
        if self.stage == "PARKED":
            check(t - self.entered < 12.0, "parking not stationary")
            check(
                self.inside() and abs(self.y - c["park_depth_m"]) < 0.08,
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
            slope = raised_bands(frame)
            flag = scan.flag(0.15 if slope else 0.18)
            self.red = max(red, self.red)
            if flag and self.flag is None and not slope:
                self.flag = flag
            visible = self.red >= c["gate_red_closed_px"]
            lifted = self.flag is not None and scan.clear(*self.flag, 0.055, 0.10)
            visual = visible and red < 0.32 * self.red
            if slope is not None:
                visual = slope
            clear = (
                flag is None
                and (lifted if self.flag else visual)
                and slope is not False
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
        if final and self.s < 0.34:
            # Recheck after the Guided service handshake, including a start at the gate.
            red, _ = detect_gate_bar(frame, c)
            slope = raised_bands(frame)
            check(
                scan.flag(0.15 if slope else 0.18) is None
                and slope is not False
                and (slope or red < max(c["gate_red_closed_px"], 0.48 * self.red)),
                "gate closed again",
            )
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
        if self.skipped and self.stage in ("REVERSE", "TURN_OUT", "REJOIN", "GATE"):
            self.note = f"SKIP {self.skipped}" + (
                " " + self.note if self.stage in ("REJOIN", "GATE") and "SKIP" not in self.note else ""
            )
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
