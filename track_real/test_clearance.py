"""Regressions from the two-bay run. Entirely offline."""

import math
import unittest

import cv2
import numpy as np

from navigation import Navigator, Stop
from path_control import block_reference, LanePath, straight_scale, weave
from test_navigation import CFG, frame, laser
from vision_track import bay_guidance


def divided_paint(x):
    image = np.full((480, 640, 3), (133, 85, 42), np.uint8)
    cv2.line(image, (x, 220), (x, 438), (238, 239, 241), 21)
    return image


class ClearanceTest(unittest.TestCase):
    def test_divider_selects_the_respective_side(self):
        image = divided_paint(335)
        for bay, expected in [(1, -0.27), (2, 0.27)]:
            seen, offset, line = bay_guidance(image, CFG, bay)
            self.assertTrue(seen and line)
            self.assertAlmostEqual(offset, expected, delta=0.012)

    def test_dont_follow_divider_between_cells(self):
        for chosen in (1, 2):
            nav = Navigator(CFG)
            nav.stage = "ENTER"
            nav.target = nav.initial_target = nav.x = 0.40 + (chosen - 1) * 0.54
            nav.y = 0.19
            nav.chosen = chosen
            im = divided_paint(325)
            for i, key in enumerate((0, 0, 1)):
                v, _ = nav.tick(i * 0.1, 0.005, math.pi / 2, laser(), im, i, key)
                if i < 2:
                    self.assertEqual(nav.stage, "ENTER")
            self.assertLess(v, 0)
            self.assertEqual(nav.skipped, "divider across wheels")
            self.assertFalse(nav.entered_bay)

    def test_side_marker_outside_original_bumper(self):
        nav = Navigator(CFG)
        nav.stage = "ENTER"
        nav.target = nav.x = 0.94
        nav.y = 0.32
        nav.chosen = 2
        nav.tick(0.0, 0.0, math.pi / 2, laser((0.1, 0.145)), frame("bay"), 1, 1)
        self.assertEqual(nav.stage, "REVERSE")
        self.assertFalse(nav.entered_bay)

    def test_axle_inside_is_insufficient(self):
        nav = Navigator(CFG)
        nav.target = nav.x = 0.94
        nav.yaw = math.pi / 2
        nav.y = 0.625
        self.assertFalse(nav.inside())
        nav.y = 0.79
        self.assertTrue(nav.inside())
        nav.x -= 0.17
        self.assertFalse(nav.inside())

    def test_road_is_not_blue_paint(self):
        image = np.full((480, 640, 3), (53, 45, 32), np.uint8)
        self.assertFalse(bay_guidance(image, CFG, 2)[0])

    def test_calibration_needs_persistent_evidence(self):
        self.assertEqual(straight_scale(None, 4, CFG), 1.0)
        self.assertEqual(straight_scale(1.97, 1, CFG), 1.0)
        self.assertEqual(straight_scale(1.50, 8, CFG), 1.0)
        self.assertEqual(straight_scale(2.41, 5, CFG), 1.0)
        self.assertAlmostEqual(straight_scale(1.97, 3, CFG) * 0.82, 1.0, delta=0.01)

    def test_block_relative_to_lane_not_current_robot(self):
        for side in (-1, 1):
            for lateral in (-0.11, 0.0, 0.11):
                for angle in (-0.38, 0.22):
                    f = np.full(60, 0.42)
                    y = side * np.linspace(0.098, 0.278, 60) - lateral
                    c, s = np.cos(angle), np.sin(angle)
                    points = np.column_stack((c * f + s * y, -s * f + c * y))
                    distance, sign, offset = block_reference(points, angle, CFG)
                    self.assertAlmostEqual(distance, 0.4625)
                    self.assertEqual(sign, -side)
                    self.assertAlmostEqual(offset, lateral, delta=0.011)
        self.assertIsNone(block_reference(np.empty((0, 2)), 0.0, CFG))

    def test_mirrored_weave(self):
        for u in np.arange(0.0, 1.9, 0.025):
            v, w = weave(u, 0.01, 0.1, 0.43, 1, CFG)
            v2, w2 = weave(u, -0.01, -0.1, 0.43, -1, CFG)
            self.assertAlmostEqual(v, v2)
            self.assertAlmostEqual(w, -w2)
            self.assertLessEqual(abs(w), CFG["slalom_max_turn"])

    def test_lane_loss(self):
        p = LanePath()
        p.follow(0.0, 0.0, [], [], 0.0, 0, CFG)
        with self.assertRaisesRegex(Stop, "lane lost"):
            p.follow(0.01, 0.0, [], [], 2.21, 1, CFG)
