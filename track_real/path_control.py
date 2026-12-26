"""Local reference paths for the measured AutoRace 2026 layout (metres).

Pose is dead reckoned from wheel increments and yaw, with bounded corrections
from the visible lane edges. No world coordinates are read from a simulator.
"""

from math import atan2, cos, sin, hypot, pi
import numpy as np
from navigation import check, wrap, limit

# Centre line from the braking zone to the entry of construction.
# Survey from the team's AutoRace 2026 map, axes relative to heading at start.
OUTER = np.array(
    [
        (1.30, -1.74),
        (1.50, -1.74),
        (1.73, -1.71),
        (1.92, -1.58),
        (2.05, -1.39),
        (2.11, -1.14),
        (2.10, -0.72),
        (2.10, 0.21),
        (2.11, 0.78),
        (2.10, 1.13),
        (2.06, 1.36),
        (1.94, 1.55),
        (1.75, 1.69),
        (1.51, 1.74),
        (1.32, 1.69),
        (1.16, 1.56),
        (1.03, 1.43),
        (0.86, 1.37),
        (0.69, 1.41),
        (0.54, 1.54),
        (0.40, 1.67),
        (0.28, 1.72),
        (0.16, 1.72),
        (-0.12, 1.72),
    ]
)


# Two quarter turns, with a short straight between them. End on the
# parking straight, 40 cm before the first bay centre.
def parking_approach():
    a = np.linspace(0, pi / 2, 25)
    r = 0.515
    return np.vstack(
        (
            [-1.30, 1.72],
            np.c_[-1.60 - r * np.sin(a), 1.72 - r * (1 - np.cos(a))],
            np.c_[-1.60 - r * np.cos(a), 0.05 + r * (1 - np.sin(a))],
            [-1.10, 0.05],
        )
    )


class LanePath:
    def __init__(self, approach=False, lateral=0.0, yaw=None):
        self.approach = approach
        points = parking_approach() if approach else OUTER
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        self.dist = np.arange(0.0, s[-1], 0.012)
        self.line = np.column_stack([np.interp(self.dist, s, col) for col in points.T])
        self.x, self.y = (-1.45, 1.72 - lateral) if approach else (1.28, -1.74)
        self.last = yaw if yaw is not None else (pi if approach else 0.0)
        self.blind = None
        self.frame = None
        self.error = 0.0

    def correct(self, yaw, left, right, half, cfg):
        # Project both boundaries separately onto the floor, ignoring outliers
        # at the rim, intersections, glare and unmodelled slopes on the bumps.
        # Only use the normal component; longitudinal progress stays odometric.
        observations = []
        for side, edge in ((1, left), (-1, right)):
            for u, v in edge:
                mpp = cfg["camera_height_m"] / (v - cfg["horizon_y"])
                forward = cfg["camera_offset_m"] + cfg["focal_px"] * mpp
                lateral = (cfg["target_x"] - u) * mpp
                observations.append((forward, lateral, side))
        if len(observations) < 2:
            return
        f, lat, side = np.array(observations).T
        c, s = cos(yaw), sin(yaw)
        x = self.x + f * c - lat * s
        y = self.y + f * s + lat * c
        diff_x = x[:, None] - self.line[:, 0]
        diff_y = y[:, None] - self.line[:, 1]
        d = np.sqrt((diff_x**2 + diff_y**2).min(axis=1))
        residual = side * (half - d)
        valid = (abs(residual) < 0.105) & (side * lat > 0.025)
        if valid.sum() < 2:
            return
        drift = float(np.median(residual[valid]))
        gain = 0.045 if len(set(side[valid])) == 2 else 0.018
        delta = limit(gain * drift, 0.003)
        self.x -= s * delta
        self.y += c * delta

    def follow(self, ds, yaw, left, right, now, stamp, cfg):
        mid = self.last + 0.5 * wrap(yaw - self.last)
        self.x += ds * cos(mid)
        self.y += ds * sin(mid)
        self.last = yaw
        zig = not self.approach and self.y > 1.2 and self.x < 1.63
        if left or right:
            self.blind = None
            if self.frame != stamp and not zig:
                self.correct(yaw, left, right, 0.325, cfg)
            self.frame = stamp
        elif self.blind is None:
            self.blind = now
        check(self.blind is None or now - self.blind < cfg["blind_stop_s"], "lane lost")
        distances = (self.line[:, 0] - self.x) ** 2 + (self.line[:, 1] - self.y) ** 2
        i = int(np.argmin(distances))
        self.error = float(np.sqrt(distances[i]))
        check(self.error < (0.115 if zig else 0.175), "lane clearance exhausted")
        look = 0.195 if zig else 0.30
        j = min(len(self.line) - 1, i + round(look / 0.012))
        dx, dy = self.line[j] - [self.x, self.y]
        bearing = wrap(atan2(dy, dx) - yaw)
        check(abs(bearing) < 1.05, "unexpected heading")
        k = 2 * sin(bearing) / max(0.11, hypot(dx, dy))
        # Leave angular headroom in bends and slow before a narrow passage.
        cap = cfg["speed_straight"] if self.approach or zig else cfg["speed_bumps_straight"]
        if self.blind is not None or self.error > 0.075:
            cap = min(cap, cfg["speed_turn_mid"])
        v = min(cap, (cfg["max_turn"] - 0.015) / max(0.1, abs(k)))
        return v, v * k


def weave(u, lat, yaw, first, sign, cfg):
    """Delay each lateral peak so the rear clears the box before switching."""
    look = 0.145
    spacing = cfg["slalom_box_spacing"]
    phase = (u + look - first - 0.055) / spacing
    target = cfg["slalom_lat_amp"] * sign * cos(max(0.0, min(phase, 2.0)) * pi)
    if phase > 2.10:
        target *= max(0.0, 1.0 - (phase - 2.10) / 0.47)
    delta = target - lat
    error = wrap(atan2(delta, look) - yaw)
    k = 2 * sin(error) / hypot(look, delta)
    cap = cfg["slalom_max_turn"]
    v = max(0.05, min(cfg["slalom_speed"], (cap - 0.01) / max(0.1, abs(k))))
    return v, limit(v * k, cap)


def block_reference(points, heading, cfg):
    """Measure the front and the inside edge in corridor coordinates.

    The median of all visible returns on a box changes as its side comes
    into view. The inside edge stays 98 mm from the lane axis.
    """
    c, s = cos(heading), sin(heading)
    f = c * points[:, 0] - s * points[:, 1]
    left = s * points[:, 0] + c * points[:, 1]
    candidates = (f > 0.14) & (f < cfg["boxes_detect_m"]) & (abs(left) < 0.34)
    if candidates.sum() < 5:
        return None
    face = np.partition(f[candidates], 2)[2]
    cluster = candidates & (abs(f - face) < 0.10)
    if cluster.sum() < 5:
        return None
    side = 1 if np.median(left[cluster]) > 0 else -1
    inner = float(np.percentile(side * left[cluster], 5))
    lateral = side * (cfg["slalom_inside_m"] - inner)
    if abs(lateral) > 0.135:
        return None
    return float(face) + 0.0425, -side, lateral


def straight_scale(first_hit, strong_frames, cfg):
    """Calibrate only on a full start and sustained paint at the braking zone.

    2.54 m to the zone, less the visible floor offset at first detection.
    Do not infer a gain from one glint, fallback braking or a partial start.
    """
    if first_hit is None or strong_frames < 2:
        return 1.0
    reference = cfg["stripes_reference_m"]
    if not 0.80 * reference <= first_hit < 0.94 * reference:
        return 1.0
    return min(cfg["max_odom_gain"], reference / first_hit)
