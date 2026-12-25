"""Check the speed envelope, including delayed commands and encoder scale errors."""

from collections import deque
from itertools import product
from math import pi
import unittest
from turbo import brake_speed, Outer, accelerate_turn
from navigation import Stop, wrap


def sprint(target, dt, delay, scale, deceleration):
    v = x = 0.0
    pending = deque([0.0] * delay)
    stopping = False
    peak = 0.0
    for tick in range(550):
        remain = target - x * scale
        stopping = stopping or remain <= 0.015
        pending.append(0.0 if stopping else brake_speed(remain, v))
        desired = pending.popleft()
        new = max(v - deceleration * dt, min(v + 0.85 * dt, desired))
        x += 0.5 * (v + new) * dt
        v = new
        peak = max(peak, v)
        if stopping and v <= 0.0001:
            return x, (tick + 1) * dt, peak
    raise AssertionError("no stop")


def matrix():
    for params in product(
        (2.66, 2.72, 2.75), (0.05, 0.075, 0.10), (0, 1, 2), (0.97, 1.0, 1.03), (0.40, 0.60, 0.85)
    ):
        yield params, sprint(*params)


class TurboTests(unittest.TestCase):
    def test_sprint(self):
        for params, (x, t, peak) in matrix():
            with self.subTest(params=params):
                self.assertAlmostEqual(peak, 0.35)
                self.assertLessEqual(t, 12.0)
                self.assertLessEqual(2.54, x)
                self.assertLessEqual(x, 2.90)

    def test_outer(self):
        for dt in (0.055, 0.08, 0.10):
            n = Outer()
            d = yaw = 0.0
            for step in range(1000):
                v, w = n.follow(d, yaw, 0.0, step * dt)
                self.assertLessEqual(v, 0.35)
                self.assertLessEqual(abs(w), 0.42)
                d = v * dt
                yaw = wrap(yaw + w * dt)
                if n.x < 0.34 and abs(wrap(yaw - pi)) < 0.22:
                    break
            self.assertAlmostEqual(n.y, 1.72, delta=0.075)
            self.assertGreater(n.x, 0.11)
            self.assertLess(n.x, 0.34)

    def test_blind(self):
        n = Outer()
        n.follow(0.0, 0.0, None, 0.0)
        with self.assertRaises(Stop):
            n.follow(0.005, 0.0, None, 2.1)

    def test_curvature(self):
        for w in (0.0, 0.18, 0.32, 0.35, -0.18, -0.35):
            v1, w1 = accelerate_turn(0.09, w)
            self.assertAlmostEqual(w1 / v1, w / 0.09)
            self.assertLessEqual(abs(w1), 0.42)
            self.assertGreater(v1, 0.09)


class SlalomTests(unittest.TestCase):
    def test_clearance(self):
        from math import cos, sin
        from turbo import weave

        # Drive axle has 213 mm behind it and only 70 mm in front.
        # Test the complete body with a one-tick command delay.
        for direction, heading, bias, shift in product(
            (-1, 1), (-0.22, 0.0, 0.18), (-0.025, 0.0, 0.025), (-0.02, 0.0, 0.02)
        ):
            with self.subTest(direction=direction, heading=heading, bias=bias, shift=shift):
                u = lat = 0.0
                v, w = 0.095, 0.22
                dt = 0.075
                for _ in range(400):
                    c, s = cos(heading), sin(heading)
                    for j in range(3):
                        x = 0.385 + 0.49 * j
                        y = -direction * (-1) ** j * 0.188
                        dx = x - u + 0.0715 * c
                        dy = y - lat - bias + 0.0715 * s
                        self.assertTrue(
                            abs(dx) > 0.0425 + 0.1415 * abs(c) + 0.11025 * abs(s)
                            or abs(dy) > 0.09 + 0.1415 * abs(s) + 0.11025 * abs(c)
                            or abs(c * dx + s * dy) > 0.1415 + 0.0425 * abs(c) + 0.09 * abs(s)
                            or abs(-s * dx + c * dy) > 0.11025 + 0.0425 * abs(s) + 0.09 * abs(c)
                        )
                    if u > 1.645:
                        break
                    nv, nw = weave(u, lat, heading, 0.385 + shift, direction, 0.49)
                    self.assertLessEqual(abs(nw), 0.42)
                    u += dt * v * cos(heading + 0.5 * w * dt)
                    lat += dt * v * sin(heading + 0.5 * w * dt)
                    heading += dt * w
                    v, w = nv, nw
                self.assertGreater(u, 1.645)


if __name__ == "__main__":
    unittest.main()
