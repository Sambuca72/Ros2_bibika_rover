"""Platform calibration and input validation for the Bibika controller."""

from dataclasses import dataclass
import math

import numpy as np


SIM_LIGHT_ROI = (191 / 640, 174 / 480, 211 / 640, 199 / 480)
SIM_GREEN_THRESHOLDS = (175, 65, 35)
LASER_POSE = (-0.13, 0.0, math.pi)


@dataclass(frozen=True)
class Profile:
    platform: str
    pace: str
    speed_limit: float
    turn_limit: float
    light_roi: tuple[float, float, float, float]
    green_thresholds: tuple[int, int, int]
    laser_pose: tuple[float, float, float]
    odom_scale: float
    cmd_topic: str

    @property
    def real(self):
        return self.platform == 'robocar'


def configure(parser, argv=None):
    parser.add_argument('--platform', choices=('sim', 'robocar'), default='sim')
    parser.add_argument('--pace', choices=('score', 'fast'), default='score')
    parser.add_argument('--max-speed', type=float, metavar='M/S')
    parser.add_argument('--max-turn', type=float, metavar='RAD/S')
    parser.add_argument('--cmd-topic')
    parser.add_argument('--odom-scale', type=float, default=1.0)
    parser.add_argument('--light-roi', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'))
    parser.add_argument('--green-thresholds', type=int, nargs=3, metavar=('G', 'G-R', 'G-B'))
    parser.add_argument('--laser-pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW'))
    args, ros_args = parser.parse_known_args(argv)

    real = args.platform == 'robocar'
    default_v, default_w = (0.10, 0.30) if real else (0.40, 1.25)
    speed = default_v if args.max_speed is None else args.max_speed
    turn = default_w if args.max_turn is None else args.max_turn
    if not all(math.isfinite(x) and x > 0 for x in (speed, turn, args.odom_scale)):
        parser.error('speed, turn and odometry scale must be positive and finite')
    roi = tuple(args.light_roi or SIM_LIGHT_ROI)
    if not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        parser.error('light ROI must be ordered and normalized to [0, 1]')
    thresholds = tuple(args.green_thresholds or SIM_GREEN_THRESHOLDS)
    if not all(0 <= threshold < 255 for threshold in thresholds):
        parser.error('green thresholds must be in [0, 254]')
    laser = tuple(args.laser_pose or LASER_POSE)
    if not all(map(math.isfinite, laser)):
        parser.error('laser pose must be finite')
    topic = args.cmd_topic or ('/bibika/preview_cmd_vel' if real else '/cmd_vel')
    if real and topic not in ('/bibika/preview_cmd_vel', '/cmd_vel'):
        parser.error('robocar output must be /bibika/preview_cmd_vel or /cmd_vel')
    if real and topic == '/cmd_vel' and args.light_roi is None:
        parser.error('set the measured --light-roi explicitly before real drive output')
    profile = Profile(args.platform, args.pace, speed, turn, roi, thresholds, laser, args.odom_scale, topic)
    return args, profile, ros_args


def green_light(msg, roi, thresholds=SIM_GREEN_THRESHOLDS):
    """Return True/False for supported frames, or None for malformed camera data."""
    height, width, stride = msg.height, msg.width, msg.step
    if (msg.encoding not in ('rgb8', 'bgr8') or min(height, width) <= 0
            or stride < width * 3 or len(msg.data) < height * stride):
        return None
    x0, y0, x1, y1 = (round(edge * size) for edge, size in zip(roi, (width, height, width, height)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    pixels = np.frombuffer(msg.data, dtype=np.uint8, count=height * stride)
    light = pixels.reshape(height, stride)[y0:y1, 3*x0:3*x1].reshape(y1-y0, x1-x0, 3)
    if msg.encoding == 'bgr8':
        light = light[:, :, ::-1]
    r, g, b = light.astype(np.int16).transpose(2, 0, 1)
    minimum, above_red, above_blue = thresholds
    green = np.count_nonzero((g > minimum) & (g - r > above_red) & (g - b > above_blue))
    return green >= max(3, math.ceil((x1-x0) * (y1-y0) / 100))


def obstacle_in_corridor(scan, laser_pose, speed, turn):
    """Check the immediate forward/reverse bumper corridor or the pivot footprint."""
    ranges = np.asarray(scan.ranges)
    valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    x0, y0, yaw = laser_pose
    angles = scan.angle_min + np.flatnonzero(valid) * scan.angle_increment + yaw
    points = ranges[valid]
    x, y = x0 + points * np.cos(angles), y0 + points * np.sin(angles)
    ahead = 0.070
    rear = -0.213
    half_width = 0.11025 + 0.020
    buffer = 0.055 + abs(speed) * 0.30
    if speed > 0:
        return bool(np.any((x >= ahead - 0.015) & (x < ahead + buffer) & (abs(y) <= half_width)))
    if speed < 0:
        return bool(np.any((x <= rear + 0.015) & (x > rear - buffer) & (abs(y) <= half_width)))
    if abs(turn) > 0:
        behind_body = (x < rear) | (x > ahead) | (abs(y) > 0.11025)
        return bool(np.any(behind_body & (x*x + y*y < 0.252**2)))
    return False
