"""Offline tests. No ROS imports, publishers or access to the rover."""

from math import atan2, hypot, pi, sin, cos
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import yaml

from navigation import Navigator, Scan, Stop, wrap
from vision_track import detect_blue_parking, detect_finish_line, detect_gate_bar, detect_white_stopline

CFG = yaml.safe_load(Path(__file__).with_name("params.yaml").read_text())


def frame(kind="lane", exposure=1.0):
    im = np.full((480, 640, 3), 214, np.uint8)
    cv2.fillPoly(
        im,
        [np.array([[0, 480], [0, 300], [195, 240], [475, 240], [639, 300], [639, 480]])],
        (90, 85, 80),
    )
    if kind == "parking":
        im[220:305, :125] = (165, 104, 57)
    elif kind == "bay":
        im[215:400, 165:505] = (165, 104, 57)
    elif kind == "closed":
        im[202:222, 190:370] = (18, 23, 165)
    elif kind == "line":
        im[355:376, 170:465] = (224, 219, 215)
    elif kind == "finish":
        for i in range(7):
            im[303:331, 152 + i * 45 : 174 + i * 45] = (235, 235, 235)
    return cv2.convertScaleAbs(im, alpha=exposure)


def laser(*points, invalid=False):
    r = np.full(720, np.inf)
    r[40:46] = 3.0
    for x, y in points:
        a = atan2(y, x + 0.13)
        j = round(a * 360 / pi)
        r[np.arange(j - 3, j + 4) % 720] = hypot(x + 0.13, y)
    if invalid:
        r[:] = np.nan
    return Scan(
        SimpleNamespace(
            ranges=r, angle_min=-pi, angle_increment=pi / 360, range_min=0.05, range_max=6.0
        ),
        -0.13,
    )


class NavigationTests(unittest.TestCase):
    def test_exposure(self):
        for light in (0.64, 0.8, 1.0, 1.25):
            with self.subTest(light=light):
                self.assertTrue(detect_blue_parking(frame("parking", light), CFG)[0])
                self.assertGreater(detect_gate_bar(frame("closed", light), CFG)[0], 120)
                self.assertTrue(detect_white_stopline(frame("line", light), CFG)[0])
                self.assertTrue(detect_finish_line(frame("finish", light), CFG)[0])
                self.assertFalse(detect_blue_parking(frame("lane", light), CFG)[0])
                self.assertFalse(detect_finish_line(frame("lane", light), CFG)[0])

    def test_missing_and_ambiguous(self):
        n = Navigator(CFG)
        with self.assertRaises(Stop):
            laser(invalid=True)
        for scan in (laser(), laser((0.4, 0.81), (0.94, 0.81))):
            self.assertIsNone(n.observe_bays(scan))
        self.assertIsNone(n.observe_bays(laser((0.18, 0.81))))

    def test_no_repeated_vote(self):
        n = Navigator(CFG)
        for i in range(5):
            n.tick(i * 0.08, 0.005, 0.0, laser((0.4, 0.8)), frame("parking"), 1, i)
        self.assertEqual(n.chosen, 0)
        with self.assertRaisesRegex(Stop, "frozen"):
            n.tick(0.5, 0.005, 0.0, laser((0.4, 0.8)), frame("parking"), 1, 8)

    def test_one_noisy_scan(self):
        n = Navigator(CFG)
        for i in range(5):
            s = laser((0.4, 0.81)) if i != 2 else laser()
            n.tick(0.1 * i, 0.005, 0.0, s, frame("parking"), i, i)
        self.assertEqual(n.chosen, 2)

    def test_blocked_before_turn(self):
        n = Navigator(CFG)
        for i in range(45):
            extras = [(0.4 - n.x, 0.8)] if i >= 12 else []
            n.tick(i * 0.1, 0.008, 0.0, laser((0.94 - n.x, 0.8), *extras), frame("parking"), i, i)
            self.assertNotIn(n.stage, ("TURN_IN", "ENTER", "PARKED"))
        self.assertEqual(n.skipped, "turn unsafe")
        self.assertEqual(n.stage, "GATE")

    def test_obstacle_is_not_parking_success(self):
        for bay in (1, 2):
            n = Navigator(CFG)
            n.stage = "ENTER"
            n.y = 0.33
            n.target = n.x = 0.4 if bay == 1 else 0.94
            n.chosen = bay
            v, w = n.tick(1.0, 0.0, pi / 2, laser((0.22, 0)), frame(), 1, 1)
            self.assertLess(v, 0.0)
            self.assertEqual(n.stage, "REVERSE")
            self.assertEqual(n.skipped, "obstacle in bay")
            self.assertFalse(n.entered_bay)
            with self.assertRaisesRegex(Stop, "rear obstacle"):
                n.tick(1.1, 0.0, pi / 2, laser((-0.28, 0)), frame(), 2, 2)

    def test_missing_bay_in_front(self):
        n = Navigator(CFG)
        n.stage = "ENTER"
        n.target = n.x = 0.4
        n.y = 0.2
        angle = pi / 2
        travel = 0.008
        maximum = 0.0
        for i in range(130):
            v, w = n.tick(i * 0.1, travel, angle, laser(), frame("lane"), i, i)
            maximum = max(n.y, maximum)
            travel = v * 0.1
            angle = wrap(angle + w * 0.1)
            self.assertNotIn(n.stage, ("PARKED", "SEARCH", "APPROACH"))
            if n.stage == "GATE":
                break
        self.assertLess(maximum, 0.28)
        self.assertEqual(n.stage, "GATE")
        self.assertLess(abs(n.y), 0.08)
        self.assertFalse(n.entered_bay)
        self.assertEqual(n.skipped, "no blue bay ahead")

    def test_look_again_and_park(self):
        for delay in (0, 13, 26):
            n = Navigator(CFG)
            for i in range(55):
                scan = laser() if i < delay else laser((0.94 - n.x, 0.81))
                n.tick(i * 0.1, 0.006, 0.0, scan, frame("lane"), i, i)
                if n.stage == "TURN_IN":
                    break
            self.assertEqual(n.stage, "TURN_IN")
            self.assertEqual(n.chosen, 1)
            self.assertEqual(n.attempt, (0, 13, 26).index(delay) + 1)
            self.assertFalse(n.skipped)

    def test_no_marker_or_both_occupied(self):
        for both in (False, True):
            n = Navigator(CFG)
            for i in range(60):
                scan = laser((0.4 - n.x, 0.8), (0.94 - n.x, 0.8)) if both else laser()
                n.tick(0.1 * i, 0.006, 0.0, scan, frame("parking"), i, i)
                self.assertEqual(n.chosen, 0)
                self.assertNotIn(n.stage, ("TURN_IN", "PARKED"))
            self.assertEqual(n.attempt, 3)
            self.assertEqual(n.stage, "GATE")
            self.assertTrue(n.skipped)

    def test_partial_gate_lift(self):
        for rise, expected in [(8, "WAIT_GATE"), (30, "WAIT_GATE"), (48, "FINISH")]:
            n = Navigator(CFG, "gate")
            n.change("WAIT_GATE", 0.0)
            n.red = 700
            n.flag = (0.58, 0.10)
            im = frame("lane")
            # Two bands 22 pixels apart horizontally. A shallow slope must veto
            # even a completely empty lidar corridor and a low red pixel count.
            for u, v in [(370, 210 - rise), (392, 210)]:
                im[v : v + 6, u : u + 9] = (10, 15, 194)
            for i in range(36):
                n.tick(i * 0.1, 0.0, pi, laser(), im, i, i, still=True)
            self.assertEqual(n.stage, expected)

    def test_gate_reclosed(self):
        for closed in ("lidar", "camera"):
            n = Navigator(CFG, "finish")
            scan = laser((0.55, 0.11)) if closed == "lidar" else laser()
            im = frame("closed" if closed == "camera" else "lane")
            with self.assertRaisesRegex(Stop, "gate closed again"):
                n.tick(0.0, 0.0, pi, scan, im, 1, 1)

    def test_rear_stop(self):
        n = Navigator(CFG)
        n.stage = "REVERSE"
        n.target = n.x = 0.4
        n.y = 0.7
        with self.assertRaisesRegex(Stop, "rear obstacle"):
            n.tick(1.0, 0.0, pi / 2, laser((-0.29, 0)), frame(), 1, 1)

    def test_no_blind_rejoin(self):
        n = Navigator(CFG, "exit")
        blank = np.full((480, 640, 3), 90, np.uint8)
        blank[:80] = 140
        with self.assertRaisesRegex(Stop, "lane lost"):
            for i in range(19):
                n.tick(i * 0.1, 0.006, 0.0, laser(), blank, i, i)

    def test_stationary_reset(self):
        n = Navigator(CFG)
        n.stage = "PARKED"
        n.target = n.x = 0.4
        n.y = 0.775
        for i in range(42):
            v, _ = n.tick(i * 0.1, 0.0, pi / 2, laser(), frame(), i, i, still=i != 20)
            self.assertEqual(v, 0.0)
        self.assertEqual(n.stage, "PARKED")

    def test_gate_needs_positive_evidence(self):
        n = Navigator(CFG, "gate")
        n.change("WAIT_GATE", 0.0)
        for i in range(52):
            v, _ = n.tick(i * 0.1, 0.0, pi, laser(), frame(), i, i, still=True)
            self.assertEqual(v, 0.0)
        for i in range(52, 65):
            red = "closed" if i < 60 else "lane"
            scan = laser((0.56, 0.11)) if (i < 55 or i >= 60) else laser()
            n.tick(i * 0.1, 0.0, pi, scan, frame(red), i, i, still=True)
            self.assertEqual(n.stage, "WAIT_GATE")
        for i in range(65, 70):
            n.tick(i * 0.1, 0.0, pi, laser(), frame(), i, i, still=True)
        self.assertEqual(n.stage, "FINISH")

    def test_no_finish_by_odometry(self):
        n = Navigator(CFG, "finish")
        n.y -= 2 * CFG["finish_radius_m"]
        n.x = n.gate_line - 0.5
        n.s = 3.71
        with self.assertRaisesRegex(Stop, "finish not confirmed"):
            n.tick(0.0, 0.0, 0.0, laser(), frame(), 1, 1)

    def test_closed_loop_parking(self):
        # No global pose is fed back. Integrate actual commands with independent
        # perturbations of start position, initial yaw, motor response and light.
        for occupied in (1, 2):
            for dx, h, gain, brightness in (
                (0.0, 0.0, 1.0, 1.0),
                (-0.09, -0.18, 0.88, 0.68),
                (0.09, 0.14, 1.12, 1.22),
            ):
                with self.subTest(occupied=occupied, dx=dx):
                    n = Navigator(CFG)
                    x = y = d = 0.0
                    first = 0.40 + dx
                    marker = first + 0.54 * (occupied - 1)
                    target = first + 0.54 * (2 - occupied)
                    park_im = frame("parking", brightness)
                    lane = frame("lane", brightness)
                    bay = frame("bay", brightness)
                    paused = False
                    for i in range(570):
                        a, b = marker - x, 0.81 - y
                        s = laser((a * cos(h) + b * sin(h), b * cos(h) - a * sin(h)))
                        image = park_im if n.stage in ("SEARCH", "APPROACH") else lane
                        if n.stage in ("TURN_IN", "ENTER"):
                            image = bay
                        v, w = n.tick(i * 0.08, d, h, s, image, i, i, abs(d) < 0.001)
                        if n.stage == "PARKED":
                            self.assertAlmostEqual(x, target, delta=0.10)
                            self.assertGreater(y, 0.67)
                            paused = True
                        if n.stage == "GATE":
                            break
                        d = v * 0.08
                        turn = w * 0.08 * gain
                        x += d * cos(h + 0.5 * turn)
                        y += d * sin(h + 0.5 * turn)
                        h = wrap(h + turn)
                    self.assertTrue(paused)
                    self.assertFalse(n.skipped)
                    self.assertTrue(n.entered_bay)
                    self.assertEqual(n.chosen, 3 - occupied)
                    self.assertEqual(n.stage, "GATE")
                    self.assertLess(abs(y), 0.08)
                    self.assertLess(abs(h), 0.16)


if __name__ == "__main__":
    unittest.main()
