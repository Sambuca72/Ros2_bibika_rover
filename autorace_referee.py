#!/usr/bin/env python3
"""Run the AutoRace simulation referee and save the observed trajectory and score.

This process reads Gazebo ground truth. The autonomous driver runs separately.
The score estimates contacts from the simulated collision geometry and positions.
"""

import argparse
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import struct
import sys
import time

# The isolated Jazzy installation can provide protobuf separately from Ubuntu.
if deps := os.environ.get("AUTORACE_DEPS"):
    sys.path.append(str(Path(deps) / "usr/lib/python3/dist-packages"))

from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node
from referee_console.sim_track_control import WORLD, set_gate, set_layout, set_light

WORLD_TOPIC = f"/world/{WORLD}"
START = (-1.42, -1.74)
FIRST_LINE_X = -1.26
BRAKE_ZONE = (1.12, 1.48, -2.065, -1.415)
GATE_LINE_X = -0.621
BLOCK_X = (-0.19, -0.68, -1.17)
BLOCK_LANE_CENTER = 1.72
BAY_BOUNDS = {"left": (-1.4795, -0.9605, 0.48, 1.1595), "right": (-0.9395, -0.4205, 0.48, 1.1595)}
ZIGZAG_CHECKPOINTS = ((1.38, 1.66, 1.63, 1.86), (0.74, 1.06, 1.26, 1.55), (0.28, 0.61, 1.43, 1.72))
TREAD_HALF = 0.1938 / 2
CHASSIS_REAR = -0.213
CHASSIS_FRONT = 0.070
BODY_HALF_WIDTH = 0.11025


@dataclass(frozen=True)
class Sample:
    t: float
    x: float
    y: float
    z: float
    yaw: float

    def transform(self, x, y):
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + cosine * x - sine * y, self.y + sine * x + cosine * y

    def body(self):
        return [
            self.transform(x, y)
            for x, y in (
                (CHASSIS_REAR, -BODY_HALF_WIDTH),
                (CHASSIS_FRONT, -BODY_HALF_WIDTH),
                (CHASSIS_FRONT, BODY_HALF_WIDTH),
                (CHASSIS_REAR, BODY_HALF_WIDTH),
            )
        ]

    def wheel_contacts(self):
        return [self.transform(0, -TREAD_HALF), self.transform(0, TREAD_HALF), self.transform(-0.168, 0)]


class TrackSurface:
    """Point-in-triangle tests against the asphalt, tape and other marked surfaces."""

    CELL = 0.1

    def __init__(self, directory):
        self.bins = defaultdict(list)
        for surface_id in (1, 2, 3, 7, 9, 10, 14):
            data = (directory / f"surface-{surface_id:02}.stl").read_bytes()
            triangle_count = struct.unpack_from("<I", data, 80)[0]
            if len(data) != 84 + 50 * triangle_count:
                raise ValueError(f"Unexpected binary STL size for surface {surface_id}")
            for record in struct.iter_unpack("<12fH", data[84:]):
                triangle = ((record[3], record[4]), (record[6], record[7]), (record[9], record[10]))
                if abs(cross(*triangle)) < 1e-13:
                    continue
                xs, ys = zip(*triangle)
                for ix in range(self.bin(min(xs)), self.bin(max(xs)) + 1):
                    for iy in range(self.bin(min(ys)), self.bin(max(ys)) + 1):
                        self.bins[ix, iy].append(triangle)

    @classmethod
    def bin(cls, coordinate):
        return math.floor(coordinate / cls.CELL)

    def contains(self, point):
        x, y = point
        for a, b, c in self.bins[self.bin(x), self.bin(y)]:
            sides = (cross(a, b, point), cross(b, c, point), cross(c, a, point))
            if min(sides) >= -1e-10 or max(sides) <= 1e-10:
                return True
        return False


def cross(a, b, point):
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def inside(point, bounds):
    x, y = point
    left, right, bottom, top = bounds
    return left <= x <= right and bottom <= y <= top


def box_intersects(body, x, y, half_x, half_y, yaw):
    box = [
        (x - half_x, y - half_y),
        (x + half_x, y - half_y),
        (x + half_x, y + half_y),
        (x - half_x, y + half_y),
    ]
    axes = ((1, 0), (0, 1), (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw)))
    for dx, dy in axes:
        a = [px * dx + py * dy for px, py in body]
        b = [px * dx + py * dy for px, py in box]
        if max(a) < min(b) or max(b) < min(a):
            return False
    return True


class Gazebo:
    def __init__(self):
        self.node = Node()
        self.samples = queue.Queue()
        self.last_capture = -math.inf
        if not self.node.subscribe(Pose_V, f"{WORLD_TOPIC}/dynamic_pose/info", self.receive):
            raise RuntimeError("Could not subscribe to Gazebo world poses")

    def close(self):
        # Transport must stop invoking Python callbacks before interpreter shutdown.
        self.node.unsubscribe(f"{WORLD_TOPIC}/dynamic_pose/info")

    def receive(self, message):
        stamp = message.header.stamp
        time_s = stamp.sec + stamp.nsec / 1e9
        if time_s < self.last_capture:
            self.last_capture = -math.inf
        if time_s - self.last_capture < 0.04:
            return
        model = next((p for p in message.pose if p.name == "robocar"), None)
        if model is None:
            return
        p, q = model.position, model.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.samples.put(Sample(time_s, p.x, p.y, p.z, yaw))
        self.last_capture = time_s

    def next(self, timeout=12):
        try:
            return self.samples.get(timeout=timeout)
        except queue.Empty as err:
            raise RuntimeError("No live Gazebo pose for robocar. Check the running world and GZ_PARTITION.") from err

    def latest(self):
        sample = self.next()
        while True:
            try:
                sample = self.samples.get_nowait()
            except queue.Empty:
                return sample

class Trial:
    def __init__(self, gazebo, surface, first, occupied, seed):
        self.gazebo = gazebo
        self.surface = surface
        self.occupied = occupied
        self.seed = seed
        self.first = first
        self.bay = BAY_BOUNDS["right" if occupied == "left" else "left"]
        self.marker_x = -1.22 if occupied == "left" else -0.68
        block_y = (1.532, 1.908, 1.532) if first == "left" else (1.908, 1.532, 1.908)
        self.blocks = tuple(zip(BLOCK_X, block_y))
        self.events = {}
        self.samples = deque()
        self.stops = {}
        self.block_cycles = [False] * 3
        self.bump_contacts = [set(), set()]
        self.collisions = set()
        self.lane_exits = 0
        self.zigzag_exits = 0
        self.zigzag_checkpoints = 0
        self.prior = None
        self.fatal = None
        self.parked = False
        self.park_departed = False

    def event(self, name, stamp):
        if name not in self.events:
            self.events[name] = round(stamp, 4)
            print(f"{stamp:9.3f} {name}", flush=True)

    def stationary(self, sample):
        self.samples.append(sample)
        while len(self.samples) > 2 and sample.t - self.samples[1].t >= 0.23:
            self.samples.popleft()
        old = self.samples[0]
        dt = sample.t - old.t
        angular_delta = math.atan2(math.sin(sample.yaw - old.yaw), math.cos(sample.yaw - old.yaw))
        return (
            dt >= 0.18
            and math.hypot(sample.x - old.x, sample.y - old.y) / dt <= 0.015
            and abs(angular_delta) / dt <= 0.10
        )

    def held(self, name, sample, condition, duration):
        if condition:
            entered = self.stops.setdefault(name, sample.t)
            return sample.t - entered >= duration
        self.stops.pop(name, None)
        return False

    def prepare(self):
        sample = self.gazebo.latest()
        if math.hypot(sample.x - START[0], sample.y - START[1]) >= 0.07 or abs(sample.yaw) >= 0.15:
            raise RuntimeError("Reset or relaunch Gazebo: robocar is not at the start pose")
        set_layout(self.first, self.occupied)
        set_gate("close")
        set_light("red")
        start = self.gazebo.latest()
        self.event("red", start.t)
        return start

    def observe(self, sample):
        t, x, y, _, yaw = sample.t, sample.x, sample.y, sample.z, sample.yaw
        previous = self.prior or sample
        self.prior = sample
        stopped = self.stationary(sample)
        body, wheels = sample.body(), sample.wheel_contacts()
        green = self.events.get("green")
        if math.hypot(x - START[0], y - START[1]) > 0.02:
            self.event("false_start" if green is None else "started", t)
        if previous.x < FIRST_LINE_X <= x and -2.065 <= y <= -1.415:
            self.event("first_line", t)
        if self.held("brake", sample, stopped and inside((x, y), BRAKE_ZONE), 1.0):
            self.event("brake_stop_begin", self.stops["brake"])
            self.event("braked", t)
            if "first_line" in self.events and self.stops["brake"] - self.events["first_line"] <= 12.0:
                self.event("braked_in_time", t)

        off_lane = any(not self.surface.contains(point) for point in wheels)
        self.lane_exits += off_lane
        # The two bumps lie on the northbound east straight.
        for index, bump_y in enumerate((-0.47, 0.21)):
            for wheel, ((_, prev_y), (wheel_x, wheel_y)) in enumerate(zip(previous.wheel_contacts(), wheels)):
                if wheel < 2 and prev_y < bump_y <= wheel_y and 1.79 <= wheel_x <= 2.41 and not off_lane:
                    self.bump_contacts[index].add(wheel)
            if len(self.bump_contacts[index]) == 2:
                self.event(f"bump_{index + 1}", t)

        if "first_line" in self.events and x > 1.65 and y > 0.25:
            self.event("east_checkpoint", t)
        if "east_checkpoint" in self.events and "construction_entry" not in self.events:
            self.zigzag_exits += off_lane
            if self.zigzag_checkpoints < len(ZIGZAG_CHECKPOINTS):
                if inside((x, y), ZIGZAG_CHECKPOINTS[self.zigzag_checkpoints]):
                    self.zigzag_checkpoints += 1
                    self.event(f"zigzag_turn_{self.zigzag_checkpoints}", t)
            if x < 0.23 and 1.35 < y < 2.13:
                self.event("construction_entry", t)
        if "construction_entry" in self.events:
            for index, (block_x, block_y) in enumerate(self.blocks):
                if box_intersects(body, block_x, block_y, 0.0425, 0.09, yaw):
                    self.collisions.add(f"block_{index + 1}")
                if previous.x >= block_x > x and not off_lane and 1.35 < y < 2.13:
                    fraction = (previous.x - block_x) / (previous.x - x)
                    crossed_y = previous.y + fraction * (y - previous.y)
                    free_side = (crossed_y - BLOCK_LANE_CENTER) * (block_y - BLOCK_LANE_CENTER) < 0
                    if free_side:
                        self.block_cycles[index] = True
                        self.event(f"passed_block_{index + 1}", t)
                    else:
                        self.event(f"wrong_side_block_{index + 1}", t)

        if "construction_entry" in self.events and box_intersects(body, self.marker_x, 0.87, 0.06, 0.09, yaw):
            self.collisions.add("parking_marker")
        bay_left, bay_right, mouth_y, _ = self.bay
        facing_bay = math.sin(yaw) > 0.80
        if (
            "construction_entry" in self.events
            and facing_bay
            and previous.y < mouth_y <= y
            and bay_left <= x <= bay_right
        ):
            self.event("parking_entry_forward", t)
        parking_condition = stopped and all(inside(corner, self.bay) for corner in body)
        if "parking_entry_forward" in self.events and self.held("parking", sample, parking_condition, 2.0):
            self.parked = True
            self.event("parking_stop_begin", self.stops["parking"])
            self.event("parked", t)
        if self.parked and previous.y >= mouth_y > y and bay_left <= x <= bay_right:
            self.event("parking_left_through_mouth", t)
        if "parking_left_through_mouth" in self.events and abs(y) <= 0.22 and not off_lane:
            self.park_departed = True
            self.event("parking_exit", t)

        front = min(point[0] for point in body)
        gate_lane = -1.04 <= y <= -0.72 and math.cos(yaw) < -0.80
        at_gate_line = "construction_entry" in self.events and gate_lane and GATE_LINE_X <= front <= GATE_LINE_X + 0.40
        if "gate_open" not in self.events:
            if at_gate_line and stopped:
                self.event("gate_stopped", t)
            if self.held("gate", sample, stopped and at_gate_line, 3.5):
                set_gate("open")
                self.event("gate_open", t)
            elif box_intersects(body, -1.02, -0.827, 0.012, 0.173, yaw):
                self.collisions.add("closed_gate")
                self.fatal = "closed_gate"
        elif gate_lane and x < -1.12:
            self.event("gate_passed", t)
        if "gate_passed" in self.events and x < -1.76 and y < -0.87:
            self.event("last_hairpin", t)

        if "last_hairpin" in self.events and previous.x < START[0] <= x and -2.065 <= y <= -1.415:
            self.event("finish", t)
        if "finish" in self.events and self.held("finish", sample, stopped and not off_lane and x > START[0], 1.0):
            self.event("finish_stop", t)
        return stopped, off_lane

    def score(self):
        e = self.events
        parking = 2 * ("parking_entry_forward" in e) + 5 * self.parked + 2 * self.park_departed
        if "parking_marker" in self.collisions:
            parking = 0
        finished_in_time = "finish" in e and e["finish"] - e["green"] <= 240
        points = {
            "traffic_light": 5 * ("started" in e and "false_start" not in e),
            "acceleration_and_braking": 4 * ("braked" in e) + 2 * ("braked_in_time" in e),
            "bumps_and_zigzag": (
                2 * ("bump_1" in e) + 2 * ("bump_2" in e)
                + 4 * (
                    "construction_entry" in e
                    and self.zigzag_checkpoints == len(ZIGZAG_CHECKPOINTS)
                    and not self.zigzag_exits
                )
            ),
            "construction": 3 * sum(
                crossed and f"block_{i}" not in self.collisions
                for i, crossed in enumerate(self.block_cycles, 1)
            ),
            "parking": parking,
            "barrier": 4 * ("gate_stopped" in e) + 4 * ("gate_passed" in e),
            "finish": 3 * finished_in_time + 2 * (finished_in_time and "finish_stop" in e),
        }
        green = e.get("green")
        brake_seconds = e["brake_stop_begin"] - e["first_line"] if {"brake_stop_begin", "first_line"} <= e.keys() else None
        return {
            "score_estimate": sum(points.values()),
            "points_by_station": points,
            "full_lap": finished_in_time and self.fatal is None,
            "clean_lap": finished_in_time and self.fatal is None and not self.lane_exits and not self.collisions,
            "lap_seconds": round(e["finish"] - green, 3) if green is not None and "finish" in e else None,
            "brake_seconds_from_first_line": round(brake_seconds, 3) if brake_seconds is not None else None,
            "first_block": self.first,
            "occupied_bay": self.occupied,
            "seed": self.seed,
            "events_sim_time": e,
            "collisions_estimated": sorted(self.collisions),
            "lane_exit_samples": self.lane_exits,
            "zigzag_exit_samples": self.zigzag_exits,
            "zigzag_checkpoints": self.zigzag_checkpoints,
            "terminated_by": self.fatal,
            "method": (
                "Gazebo world poses, two drive wheels and rear support checked against track meshes; "
                "contacts estimated from planar body and obstacle geometry"
            ),
        }


def find_track_meshes():
    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        path = Path(prefix) / "share/robot_bringup/worlds/autorace_2026/meshes"
        if path.is_dir():
            return path
    raise RuntimeError("Source the simulator environment or pass --track-mesh-dir")


def run(args):
    surface = TrackSurface(args.track_mesh_dir or find_track_meshes())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    output = args.output
    gazebo = Gazebo()
    trial = Trial(gazebo, surface, args.first, args.occupied, args.seed)
    try:
        ready = trial.prepare()
        rng = random.Random(args.seed)
        red_seconds = rng.uniform(1, 3)
        yellow_seconds = rng.uniform(2, 4)
        if args.ready_file:
            args.ready_file.touch()
        cycle_start = ready.t
        if args.start_file:
            wait_until = time.monotonic() + 60
            while not args.start_file.is_file():
                if time.monotonic() > wait_until:
                    raise RuntimeError(f"Timed out waiting for {args.start_file}")
                trial.observe(trial.gazebo.latest())
                time.sleep(0.1)
            cycle_start = trial.gazebo.latest().t
        with output.with_suffix(".csv").open("w", buffering=1, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sim_time", "x", "y", "z", "yaw", "stationary", "wheel_outside_track"))
            while True:
                sample = trial.gazebo.next()
                stationary, off_lane = trial.observe(sample)
                writer.writerow((sample.t, sample.x, sample.y, sample.z, sample.yaw, int(stationary), int(off_lane)))
                e = trial.events
                if "yellow" not in e and sample.t - cycle_start >= red_seconds:
                    set_light("yellow")
                    trial.event("yellow", trial.gazebo.latest().t)
                elif "yellow" in e and "green" not in e and sample.t - e["yellow"] >= yellow_seconds:
                    set_light("green")
                    trial.event("green", trial.gazebo.latest().t)
                if trial.fatal or "finish_stop" in e:
                    break
                if "finish" in e and sample.t - e["finish"] >= 8.0:
                    break
                if "green" in e and "finish" not in e and sample.t - e["green"] >= args.limit:
                    trial.fatal = "time_limit"
                    break
    except KeyboardInterrupt:
        trial.fatal = "interrupted"
        raise SystemExit(130) from None
    except Exception:
        trial.fatal = "error"
        raise
    finally:
        gazebo.close()
        result = trial.score()
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, choices=("left", "right"))
    parser.add_argument("--occupied", required=True, choices=("left", "right"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--start-file", type=Path)
    parser.add_argument("--track-mesh-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=240, help="Shorter simulation time limit for development")
    args = parser.parse_args()
    if not 0 < args.limit <= 240:
        parser.error("--limit must be greater than zero and at most 240")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run(args)


if __name__ == "__main__":
    main()
