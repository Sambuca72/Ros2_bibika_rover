import argparse
import math
from types import SimpleNamespace
import unittest

import numpy as np

from autorace_profile import SIM_LIGHT_ROI, configure, green_light, obstacle_in_corridor


class ProfileTests(unittest.TestCase):
    def test_defaults_and_real_preview(self):
        _, sim, _ = configure(argparse.ArgumentParser(), [])
        _, robot, _ = configure(argparse.ArgumentParser(), ['--platform', 'robocar'])
        self.assertEqual((sim.cmd_topic, sim.speed_limit, sim.turn_limit), ('/cmd_vel', 0.4, 1.25))
        self.assertEqual((robot.cmd_topic, robot.speed_limit, robot.turn_limit),
                         ('/bibika/preview_cmd_vel', 0.1, 0.3))

    def test_real_command_topic_requires_measured_roi(self):
        parser = argparse.ArgumentParser()
        with self.assertRaises(SystemExit):
            configure(parser, ['--platform', 'robocar', '--cmd-topic', '/cmd_vel'])

    def test_camera_formats_stride_and_resolution(self):
        for width, height in ((640, 480), (320, 240)):
            for encoding in ('rgb8', 'bgr8'):
                with self.subTest(width=width, encoding=encoding):
                    step = width * 3 + 4
                    data = np.zeros((height, step), dtype=np.uint8)
                    x0, y0, x1, y1 = (round(edge * size) for edge, size in
                                      zip(SIM_LIGHT_ROI, (width, height, width, height)))
                    frame = SimpleNamespace(width=width, height=height, step=step,
                                            encoding=encoding, data=data.tobytes())
                    self.assertFalse(green_light(frame, SIM_LIGHT_ROI))
                    data[y0:y1, 3*x0+1:3*x1:3] = 235
                    frame.data = data.tobytes()
                    self.assertTrue(green_light(frame, SIM_LIGHT_ROI))
                    frame.data = frame.data[:-1]
                    self.assertIsNone(green_light(frame, SIM_LIGHT_ROI))

    def test_clearance_depends_on_direction_and_laser_frame(self):
        missing = math.inf
        scan = SimpleNamespace(angle_min=-math.pi, angle_increment=math.pi / 2,
                               range_min=0.03, range_max=8.0, ranges=[0.24, missing, 0.10, missing])
        self.assertTrue(obstacle_in_corridor(scan, (0, 0, 0), 0.1, 0))
        self.assertTrue(obstacle_in_corridor(scan, (0, 0, 0), -0.1, 0))
        scan.ranges = [missing, missing, 0.10, missing]
        self.assertFalse(obstacle_in_corridor(scan, (0, 0, 0), -0.1, 0))
        self.assertFalse(obstacle_in_corridor(scan, (0, 0, math.pi / 2), 0.1, 0))


if __name__ == '__main__':
    unittest.main()
