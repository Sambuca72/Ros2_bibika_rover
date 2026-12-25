"""Pace control for the AutoRace 2026 layout. No Gazebo or world pose input."""

from math import atan2, cos, sin, sqrt, hypot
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
S = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(OUTER, axis=0), axis=1))]
DIST = np.linspace(0.0, S[-1], 650)
LINE = np.column_stack([np.interp(DIST, S, col) for col in OUTER.T])


def brake_speed(remaining, measured, cap=0.35):
    # Include a command interval plus drive lag. Stop at low approach speed
    # even if the camera misses the stripes.
    margin = 0.17 * max(0.0, measured)
    return min(cap, max(0.075, sqrt(0.9 * max(0.0, remaining - margin))))


class Outer:
    def __init__(self):
        self.x, self.y = OUTER[0]
        self.last = 0.0
        self.progress = 0.0
        self.blind = None

    def follow(self, ds, yaw, err, t):
        h = self.last + 0.5 * wrap(yaw - self.last)
        self.x += ds * cos(h)
        self.y += ds * sin(h)
        self.last = yaw
        index = int(np.argmin((LINE[:, 0] - self.x) ** 2 + (LINE[:, 1] - self.y) ** 2))
        check(hypot(*(LINE[index] - [self.x, self.y])) < 0.19, "outer path lost")
        self.progress = DIST[index]
        zig = self.y > 1.23 and self.x < 1.6
        look = 0.19 if zig else 0.30
        target = LINE[min(len(LINE) - 1, np.searchsorted(DIST, self.progress + look))]
        dx, dy = target - [self.x, self.y]
        angle = wrap(atan2(dy, dx) - yaw)
        check(abs(angle) < 1.0, "outer heading diverged")
        k = 2 * sin(angle) / max(0.11, hypot(dx, dy))
        # Keep angular headroom before accelerating. Bumps and the final
        # S-bend get lower caps than the clean part of the straight.
        cap = 0.25
        if -0.74 < self.y < 0.43 and self.x > 1.78:
            cap = 0.185
        if zig:
            cap = 0.139
        if zig and self.x < 0.53:
            cap = 0.095
        if err is None:
            if self.blind is None:
                self.blind = t
            check(t - self.blind < 2.0, "outer lane not visible")
            cap = min(cap, 0.09)
        else:
            self.blind = None
        check(self.x > 0.11 or not zig, "first block not found")
        v = min(cap, 0.38 / max(0.01, abs(k)))
        # Feedback from the lane is deliberately small at a hairpin tip.
        adjust = limit(0.11 * err, 0.028) if err is not None and abs(err) < 0.55 else 0.0
        return v, limit(v * k + adjust, 0.41)


def accelerate_turn(v, w):
    """Raise v and omega together to keep the radius; leave headroom for feedback."""
    scale = min(1.45, 0.40 / max(0.01, abs(w)))
    return min(0.17, v * scale), w * scale


def weave(u, lat, yaw, first, sign, spacing):
    # Offset the peaks so the rear corners clear the obstacle before changing side.
    look = 0.145
    phase = (u + look - first - 0.055) / spacing
    target = 0.111 * sign * cos(np.clip(phase, 0.0, 2.0) * np.pi)
    if phase > 2.10:
        target *= max(0.0, 1.0 - (phase - 2.10) / 0.47)
    delta = target - lat
    error = wrap(atan2(delta, look) - yaw)
    k = 2 * sin(error) / hypot(look, delta)
    v = max(0.05, min(0.112, 0.387 / max(0.1, abs(k))))
    return v, limit(v * k, 0.4)
