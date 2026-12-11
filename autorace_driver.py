"""Drive the AutoRace 2026 map using wheel odometry, camera and lidar."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan

from autorace_profile import configure, green_light, obstacle_in_corridor
from autorace_route import START, smooth_waypoints, track_segments
from robocar_preflight import check_image, check_odom, check_scan


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


class PathFollower:
    """Track an ordered polyline without jumping to adjacent stretches of the circuit."""

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        self.points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
        self.delta = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        self.distance = np.r_[0.0, np.cumsum(self.length)]
        self.progress = 0.0

    def follow(self, x, y, yaw, limit, speed_limit, turn_limit, reverse=False):
        position = np.array([x, y])
        start = max(0, np.searchsorted(self.distance, self.progress - 0.12) - 1)
        end = min(len(self.delta), np.searchsorted(self.distance, self.progress + 0.45))
        relative = position - self.points[start:end]
        delta = self.delta[start:end]
        length = self.length[start:end]
        frac = np.clip(np.sum(relative * delta, axis=1) / length**2, 0, 1)
        near = np.argmin(np.sum((relative - frac[:, None] * delta)**2, axis=1))
        self.progress = max(self.progress, self.distance[start + near] + frac[near] * length[near])

        final_distance = np.linalg.norm(self.points[-1] - position)
        remaining = self.distance[-1] - self.progress
        if remaining < 0.07 and final_distance < 0.052:
            return 0.0, 0.0, True
        lookahead = min(0.20, max(0.10, limit * 0.52))
        target_s = min(self.distance[-1], self.progress + lookahead)
        target = [np.interp(target_s, self.distance, self.points[:, axis]) for axis in (0, 1)]
        angle = math.atan2(target[1] - y, target[0] - x)
        error = wrap(angle - yaw - (math.pi if reverse else 0.0))
        if abs(error) > 0.8:
            pivot_limit = min(1.05, turn_limit)
            return 0.0, float(np.clip(2.2 * error, -pivot_limit, pivot_limit)), False
        speed = min(limit, max(0.075, 1.8 * final_distance) if remaining < 0.22 else limit)
        curvature = 2.0 * math.sin(error) / max(0.085, math.dist(target, position))
        turn_limit = min(1.13, turn_limit)
        speed = min(speed, speed_limit, min(1.04, turn_limit) / max(1.0, abs(curvature)))
        turn = float(np.clip(speed * curvature, -turn_limit, turn_limit))
        return (-speed if reverse else speed), turn, False


class Driver(Node):
    def __init__(self, profile, ready_file=None):
        super().__init__('autorace_driver')
        if profile.real and self.resolve_topic_name(profile.cmd_topic) != profile.cmd_topic:
            self.destroy_node()
            raise ValueError('robocar output remapping is unsupported; use --cmd-topic')
        self.profile = profile
        self.ready_file = ready_file
        self.odom = None
        self.odom_origin = None
        self.previous_odometry = None
        self.imu_origin = None
        self.imu_yaw = None
        self.scan = None
        self.last_image = None
        self.input_stamps = {}
        self.scan_arrived = -math.inf
        self.fault = None
        self.green_streak = 0
        self.gate_streak = 0
        self.gate_closed_seen = False
        self.pose = START
        self.stage = 'start'
        self.path = None
        self.stationary_since = None
        self.last_report = -100.0
        self.last_scan_processed = None
        self.votes = []
        self.first_block = 'left'
        self.occupied_bay = 'left'

        # Steady time keeps the command watchdog fed even while simulation time is paused.
        self.publisher = self.create_publisher(TwistStamped, profile.cmd_topic, 10)
        self.create_subscription(Odometry, '/odom', self.receive_odom, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self.receive_image, qos_profile_sensor_data)
        if not profile.real:
            self.create_subscription(Imu, '/imu', self.receive_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.receive_scan, qos_profile_sensor_data)
        self.create_timer(0.04, self.control)
        self.get_logger().info(f'{profile.platform}/{profile.pace}: output {profile.cmd_topic}, '
                               f'limits {profile.speed_limit:.2f} m/s, {profile.turn_limit:.2f} rad/s')

    def accept_stamp(self, source, msg, limit):
        if not self.profile.real:
            return True
        stamp = msg.header.stamp
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        age = (self.get_clock().now().nanoseconds - ns) * 1e-9
        if ns <= self.input_stamps.get(source, 0) or not -0.05 <= age <= limit:
            return False
        self.input_stamps[source] = ns
        return True

    def receive_imu(self, msg):
        yaw = yaw_of(msg.orientation)
        if self.imu_origin is None:
            self.imu_origin = yaw
        self.imu_yaw = wrap(START[2] + yaw - self.imu_origin)
        self.imu_arrived = time.monotonic()

    def receive_odom(self, msg):
        if self.profile.real and check_odom(msg):
            return
        point = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        if not self.accept_stamp('/odom', msg, 0.50):
            return
        self.odom = msg
        self.odom_arrived = time.monotonic()
        wheel_yaw = yaw_of(orientation)
        if self.profile.real:
            if self.odom_origin is None:
                self.odom_origin = point.x, point.y, wheel_yaw
            x0, y0, yaw0 = self.odom_origin
            c, s = math.cos(START[2] - yaw0), math.sin(START[2] - yaw0)
            dx = self.profile.odom_scale * (point.x - x0)
            dy = self.profile.odom_scale * (point.y - y0)
            self.pose = (START[0] + c*dx - s*dy, START[1] + s*dx + c*dy,
                         wrap(START[2] + wheel_yaw - yaw0))
            return
        if self.imu_yaw is None:
            return
        if self.previous_odometry is not None:
            prev_x, prev_y, prev_yaw = self.previous_odometry
            wheel_heading = prev_yaw + 0.5 * wrap(wheel_yaw - prev_yaw)
            travel = ((point.x - prev_x) * math.cos(wheel_heading)
                      + (point.y - prev_y) * math.sin(wheel_heading))
            x, y, yaw = self.pose
            heading = yaw + 0.5 * wrap(self.imu_yaw - yaw)
            self.pose = (x + travel * math.cos(heading), y + travel * math.sin(heading), self.imu_yaw)
        self.previous_odometry = point.x, point.y, wheel_yaw

    def receive_image(self, msg):
        green = None if self.profile.real and check_image(msg) else green_light(
            msg, self.profile.light_roi, self.profile.green_thresholds)
        if green is None or not self.accept_stamp('camera', msg, 0.40):
            self.green_streak = 0
            return
        self.last_image = time.monotonic()
        if self.stage == 'start':
            self.green_streak = self.green_streak + 1 if green else 0

    def receive_scan(self, msg):
        if self.profile.real and check_scan(msg):
            return
        if not self.accept_stamp('/scan', msg, 0.50):
            return
        previous_arrival = self.scan_arrived
        self.scan = msg
        self.scan_arrived = time.monotonic()
        if self.stage != 'wait_gate':
            return
        if self.scan_arrived - previous_arrival > 0.35:
            self.gate_streak = 0

        flag = (-1.02, -0.983)
        if self.returns_in_box(flag, (0.10, 0.08)) >= 2:
            if not self.gate_closed_seen:
                self.get_logger().info('Lidar detected the lowered gate flag')
            self.gate_closed_seen = True
            self.gate_streak = 0
        elif self.gate_closed_seen and self.rays_clear_flag(msg, flag):
            self.gate_streak += 1
        else:
            self.gate_streak = 0

    def rays_clear_flag(self, msg, flag):
        """Require observed rays along the old flag position to extend beyond it."""
        x, y, yaw = self.pose
        offset_x, offset_y, angle_offset = self.profile.laser_pose
        laser_x = x + offset_x * math.cos(yaw) - offset_y * math.sin(yaw)
        laser_y = y + offset_x * math.sin(yaw) + offset_y * math.cos(yaw)
        ranges = np.asarray(msg.ranges)
        if np.count_nonzero(np.isfinite(ranges)) < 3 or msg.angle_increment <= 0:
            return False
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment + yaw + angle_offset
        toward_gate = np.cos(angles) < -0.2
        distance = (flag[0] - laser_x) / np.cos(angles[toward_gate])
        crossing_y = laser_y + distance * np.sin(angles[toward_gate])
        useful = (distance > 0.0) & (abs(crossing_y - flag[1]) < 0.055)
        useful &= distance + 0.10 < msg.range_max
        clear = ranges[toward_gate][useful] > distance[useful] + 0.10
        return clear.size >= 5 and np.count_nonzero(clear) >= 0.85 * clear.size

    def returns_in_box(self, center, half_size):
        msg = self.scan
        x, y, yaw = self.pose
        ranges = np.asarray(msg.ranges)
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        offset_x, offset_y, angle_offset = self.profile.laser_pose
        angles = msg.angle_min + np.flatnonzero(valid) * msg.angle_increment + yaw + angle_offset
        px = x + offset_x * math.cos(yaw) - offset_y * math.sin(yaw) + ranges[valid] * np.cos(angles)
        py = y + offset_x * math.sin(yaw) + offset_y * math.cos(yaw) + ranges[valid] * np.sin(angles)
        return np.count_nonzero((abs(px - center[0]) <= half_size[0]) &
                                (abs(py - center[1]) <= half_size[1]))

    def drive(self, speed=0.0, yaw_rate=0.0):
        if (self.profile.real and (speed or yaw_rate) and self.scan is not None
                and obstacle_in_corridor(self.scan, self.profile.laser_pose, speed, yaw_rate)):
            self.stop('obstacle inside the active motion corridor')
            return
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(speed)
        msg.twist.angular.z = float(yaw_rate)
        self.publisher.publish(msg)

    def stop(self, reason):
        if self.fault is None:
            self.fault = reason
            self.get_logger().error(f'Protective stop: {reason}. Restart after inspection.')
        self.drive()

    def change_stage(self, stage, now, segment=None):
        self.stage = stage
        self.stationary_since = None
        self.votes.clear()
        if segment:
            route = track_segments(self.first_block, self.occupied_bay)
            points = route[segment]
            self.path = PathFollower(smooth_waypoints(points))
        self.get_logger().info(f'{stage} at {now:.2f} s, pose={tuple(round(p, 3) for p in self.pose)}')

    def settled(self, now, duration):
        twist = self.odom.twist.twist
        if abs(twist.linear.x) > 0.013 or abs(twist.angular.z) > 0.06:
            self.stationary_since = None
            return False
        if self.stationary_since is None:
            self.stationary_since = now
        return now - self.stationary_since >= duration

    def classify_layout(self, choices, half_size):
        if self.scan is None or self.last_scan_processed is self.scan:
            return None
        self.last_scan_processed = self.scan
        votes = {side: sum(self.returns_in_box(center, half_size) for center in centers)
                 for side, centers in choices.items()}
        left, right = votes['left'], votes['right']
        if max(left, right) < 3 or abs(left - right) < 3:
            return None
        self.votes.append('left' if left > right else 'right')
        if len(self.votes) < 5:
            return None
        recent = self.votes[-5:]
        result = max(choices, key=recent.count)
        if recent.count(result) >= 4:
            self.get_logger().info(f'Layout observation {votes}: {result}')
            return result
        return None

    def control(self):
        wall_time = time.monotonic()
        if self.profile.real:
            if self.fault:
                self.drive()
                return
            times = (('/odom', getattr(self, 'odom_arrived', -math.inf), 0.5),
                     ('/scan', self.scan_arrived, 0.5),
                     ('camera', self.last_image if self.last_image is not None else -math.inf, 0.4))
            now_ns = self.get_clock().now().nanoseconds
            stale = [name for name, arrival, limit in times
                     if wall_time - arrival > limit
                     or not -0.05 <= (now_ns - self.input_stamps.get(name, 0)) * 1e-9 <= limit]
            if stale:
                if self.stage != 'start':
                    self.stop('stale data: ' + ', '.join(stale))
                else:
                    self.green_streak = 0
                return
        elif (self.odom is None or self.imu_yaw is None
              or wall_time - min(self.odom_arrived, self.imu_arrived) > 0.75):
            self.drive()
            return
        stamp = self.odom.header.stamp
        now = stamp.sec + stamp.nanosec * 1e-9
        if now - self.last_report >= 3.0:
            self.last_report = now
            self.get_logger().info(f'{self.stage}: {now:.2f} {self.pose[0]:.3f} {self.pose[1]:.3f} {self.pose[2]:.3f}')
        if self.stage == 'start':
            if not self.profile.real:
                self.drive()
            if self.ready_file and self.last_image is not None and self.scan is not None:
                self.ready_file.touch()
                self.ready_file = None
            if self.green_streak >= 3 and time.monotonic() - self.last_image < 0.6:
                self.change_stage('brake', now, 'brake')
            return
        if self.stage in ('pivot_north', 'pivot_east'):
            north = self.stage == 'pivot_north'
            error = wrap((math.pi / 2 if north else 0.0) - self.pose[2])
            if abs(error) < 0.025:
                self.drive()
                if self.settled(now, 0.15):
                    self.change_stage('park_entry' if north else 'gate', now,
                                      'park_entry' if north else 'gate')
            else:
                self.stationary_since = None
                pivot_limit = min(0.85, self.profile.turn_limit)
                self.drive(0.0, float(np.clip(2.4 * error, -pivot_limit, pivot_limit)))
            return
        waits = {'brake_hold', 'detect_blocks', 'detect_bay', 'park_hold', 'wait_gate', 'done'}
        if self.stage in waits:
            self.drive()
            if self.stage == 'brake_hold' and self.settled(now, 1.15):
                self.change_stage('approach_blocks', now, 'approach_blocks')
            elif self.stage == 'detect_blocks':
                blocks = {'left': ((-.19, 1.532), (-.68, 1.908), (-1.17, 1.532)),
                          'right': ((-.19, 1.908), (-.68, 1.532), (-1.17, 1.908))}
                result = self.classify_layout(blocks, (0.11, 0.14))
                if result:
                    self.first_block = result
                    self.change_stage('blocks', now, 'blocks')
            elif self.stage == 'detect_bay':
                result = self.classify_layout({'left': ((-1.22, .87),), 'right': ((-.68, .87),)},
                                              (0.12, 0.15))
                if result:
                    self.occupied_bay = result
                    self.change_stage('park_turn', now, 'park_turn')
            elif self.stage == 'park_hold' and self.settled(now, 2.2):
                self.change_stage('reverse_parking', now, 'park_exit')
            elif self.stage == 'wait_gate' and self.gate_streak >= 6 and time.monotonic() - self.scan_arrived < 0.5:
                self.change_stage('finish', now, 'finish')
            return

        next_stage = {
            'brake': ('brake_hold', None, 0.34),
            'approach_blocks': ('detect_blocks', None, 0.22),
            'blocks': ('approach_parking', 'approach_parking', 0.15),
            'approach_parking': ('detect_bay', None, 0.20),
            'park_turn': ('pivot_north', None, 0.15),
            'park_entry': ('park_hold', None, 0.12),
            'reverse_parking': ('pivot_east', None, 0.12),
            'gate': ('wait_gate', None, 0.18),
            'finish': ('done', None, 0.20),
        }
        next_name, next_path, speed = next_stage[self.stage]
        if self.profile.pace == 'fast':
            if self.stage == 'brake':
                speed = self.profile.speed_limit
            elif self.stage in ('approach_parking', 'gate'):
                speed += 0.02
        v, omega, arrived = self.path.follow(*self.pose, speed, self.profile.speed_limit,
                                            self.profile.turn_limit, reverse=self.stage == 'reverse_parking')
        self.drive(v, omega)
        if arrived:
            self.change_stage(next_name, now, next_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready-file', type=Path)
    args, profile, ros_args = configure(parser)
    rclpy.init(args=ros_args)
    driver = None
    try:
        driver = Driver(profile, args.ready_file)
        rclpy.spin(driver)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if driver is not None:
            if rclpy.ok():
                driver.drive()
            driver.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
