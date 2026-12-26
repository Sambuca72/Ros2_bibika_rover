"""Offline check, never publishes commands. Track raster from actual STL (1 mm).
Excludes stop/start/finish bars, brake stripes and dashed parking entrance but counts
both parking separators including the white tongue; reports crossing of lane marks
or leaving driveable area by finite-width wheel ground contact. Approximate raster resolution 1 mm, use at least 2 mm tolerance.

    python3 wheel_check.py /path/to/my_robot logs/run1 logs/run2
"""

import csv
from pathlib import Path
import json
import sys

import cv2 as cv
import numpy as np
import yaml

import struct


def raster(root):
    mesh = root / "robot_bringup/worlds/autorace_2026/meshes"
    m = np.zeros((4700, 5200), np.uint8)
    for i in [8, 1, 14, 7, 9, 2, 3, 10]:
        data = (mesh / f"surface-{i:02d}.stl").read_bytes()[84:]
        q = np.array([t[3:12] for t in struct.iter_unpack("<12fH", data)]).reshape(
            -1, 3, 3
        )
        triangles = np.round((q[:, :, :2] * [1, -1] + [2.6, 2.35]) * 1000).astype(
            np.int32
        )
        for triangle in triangles:
            cv.fillConvexPoly(m, triangle, i)
    return m


def clearance_field(root):
    m = raster(root)
    for i in (2, 3):
        # By connected component the lateral boundaries are the main white and
        # yellow networks. Smaller components are permitted transverse lines.
        n, labels, stats, _ = cv.connectedComponentsWithStats((m == i).astype("uint8"))
        assert n == (4 if i == 2 else 12), (i, n)
        main = np.argmax(stats[1:, 4]) + 1
        m[(labels != main) & (labels > 0)] = 1
        del labels
    surfaces = np.isin(m, [1, 7, 9, 14]).astype("uint8")
    # A 26 mm black rim outside the inner yellow boundary joins the
    # parking road at both ends of the broken yellow lane. Close just
    # those two rim openings between the paint and the island (at x
    # -1.544 and -0.399), then keep the component at the start pose.
    for edge in [-1544, -399]:
        surfaces[2350 - 425 : 2350 - 394, 2600 + edge] = 0
    _, labels = cv.connectedComponents(surfaces)
    core = (labels == labels[4090, 1180]).astype("uint8")
    del labels
    assert not core[2350 + 1370, 2600 + 1100] and core[2350 + 1750, 2600 + 1100]
    assert not core[2350 - 408, 2600 - 1620] and core[2350 - 408, 2600 - 1220]
    assert core[2350 - 840, 2600 - 1220] and core[2350 - 840, 2600 - 680]
    inside = cv.distanceTransform(core, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    outside = cv.distanceTransform(1 - core, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    return np.where(core, inside - 0.5, 0.5 - outside)


def poses(rows):
    t, x, y, yaw = np.array(
        [[float(r[k]) for k in ("t", "x", "y", "yaw")] for r in rows]
    ).T
    yaw = np.unwrap(yaw)
    # Adjacent poses at most 1 mm apart, including the swept rear support.
    n = np.maximum(
        1,
        np.ceil(
            (np.hypot(np.diff(x), np.diff(y)) + 0.17 * abs(np.diff(yaw))) * 1000
        ).astype(int),
    )
    i = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(len(i)) - np.repeat(n.cumsum() - n, n)) / n[i]
    idx = np.r_[i + frac, len(t) - 1]
    stages = np.array([r["stage"] for r in rows])[idx.astype(int)]
    ti, xi, yi, ai = [np.interp(idx, np.arange(len(t)), arr) for arr in (t, x, y, yaw)]
    return stages, ti, xi, yi, ai


def measure(field, cfg, rows):
    if not rows:
        raise ValueError("Empty trajectory")
    half = cfg["wheel_separation"] * 0.5
    tread = cfg["wheel_width"] * 0.5
    stage, t, x, y, yaw = poses(rows)
    n = 1 + int(np.ceil(2000 * tread))
    side = np.linspace(half - tread, half + tread, n)
    offsets = np.r_[side, -side, 0.0]
    forward = np.zeros_like(offsets)
    forward[-1] = cfg["rear_caster_x"]
    c, s = np.cos(yaw[:, None]), np.sin(yaw[:, None])
    wx = x[:, None] + forward * c - offsets * s
    wy = y[:, None] + forward * s + offsets * c
    mx = (2600 + wx * 1000).astype("float32")
    my = (2350 - wy * 1000).astype("float32")
    d = np.vstack(
        [
            cv.remap(field, xx, yy, cv.INTER_LINEAR, borderValue=-1000)
            for xx, yy in zip(
                np.array_split(mx, 1 + len(mx) // 31000),
                np.array_split(my, 1 + len(my) // 31000),
            )
        ]
    )
    mins = np.c_[d[:, :n].min(axis=1), d[:, n:-1].min(axis=1), d[:, -1]]
    front = mins[:, :2].min(axis=1)
    all3 = mins.min(axis=1)

    def event(i, drive=False):
        j = d[i, :-1].argmin() if drive else d[i].argmin()
        return dict(
            t=round(float(t[i]), 3),
            stage=str(stage[i]),
            wheel=["L", "R", "caster"][j // n],
            mm=round(float(d[i, j]), 1),
            x=round(float(wx[i, j]), 4),
            y=round(float(wy[i, j]), 4),
            axle=[round(float(u[i]), 4) for u in [x, y, yaw]],
        )

    def spans(mm, drive=False):
        hit = mm <= 0
        boundaries = np.where(np.diff(np.r_[False, hit, False]))[0].reshape(-1, 2)
        return [
            dict(
                start=round(float(t[a]), 3),
                end=round(float(t[b - 1]), 3),
                worst=event(a + mm[a:b].argmin(), drive),
            )
            for a, b in boundaries
        ]

    result = dict(
        model=dict(separation=half * 2, tire=tread * 2, rear=cfg["rear_caster_x"]),
        minimum_mm=round(float(all3.min()), 1),
        front_mm=round(float(front.min()), 1),
        worst=event(all3.argmin()),
        contacts=spans(all3),
        drive_contacts=spans(front, True),
        stages={
            s: dict(
                zip(
                    ("L", "R", "caster"),
                    [round(float(v), 1) for v in mins[stage == s].min(axis=0)],
                )
            )
            for s in dict.fromkeys(stage)
        },
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    cfg = yaml.safe_load(
        (root / "robot_description/config/robocar_params.yaml").read_text()
    )
    field = clearance_field(root)
    passed = True
    for arg in sys.argv[2:]:
        p = Path(arg)
        if p.is_dir():
            p = p / "truth.csv"
        with p.open() as stream:
            rows = list(csv.DictReader(stream))
        r = measure(field, cfg, rows)
        passed &= not r["contacts"]
        dst = p.parent / "clearance.json"
        dst.write_text(json.dumps(r, indent=2))
        print(
            dst, r["minimum_mm"], "mm,", len(r["contacts"]), "contact(s),", r["worst"]
        )
        for k, v in r["stages"].items():
            if min(v.values()) < 80:
                print(k, v)
        for x in r["contacts"]:
            print(x)
    raise SystemExit(0 if passed else 1)
