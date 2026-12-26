"""Parking selection and entry model. Run offline with Python 3.10+.
Assumes one scan per 100 ms. Objects are tall enough to intercept the laser.
A skip is a decision, not a simulation of the subsequent road manoeuvre.
"""

import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from navigation import Navigator, Scan, Stop

root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root / "params.yaml").read_text())
cv2.setNumThreads(1)
A = np.linspace(0.0, 2 * np.pi, 720)


def project(x, y, a, shift, dy, hue, light):
    im = np.full((480, 640, 3), 88, np.uint8)
    co, si = math.cos(a), math.sin(a)
    color = cv2.cvtColor(
        np.array([[[105 + hue, 195, min(255, 125 * light)]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )
    for cx in [0.4, 0.94]:
        pts = []
        for u, v in [(cx - 0.254, 0.43), (cx + 0.254, 0.43), (cx + 0.254, 1.11), (cx - 0.254, 1.11)]:
            front = max(0.04, (u - x) * co + (v - y) * si - 0.065)
            right = (u - x) * si - (v - y) * co
            z = front * 0.98 + 0.103 * 0.199
            pts.append(
                (
                    int(324 + shift + 204 * right / z),
                    int(240 + dy + 204 * (0.103 * 0.98 - front * 0.199) / z),
                )
            )
        cv2.fillConvexPoly(im, np.array(pts, dtype=np.int32), color[0, 0].tolist())
    im[0:160] = 145
    return im


# dimensions XY metres, all objects assumed to intersect lidar plane
shapes = [
    ("box", 0.12, 0.18),
    ("box", 0.08, 0.08),
    ("box", 0.23, 0.12),
    ("box", 0.30, 0.22),
    ("cylinder", 0.055, 0.055),
    ("cylinder", 0.17, 0.17),
]
colors = dict(
    black=(13, 13, 13),
    blue=(136, 84, 28),
    green=(10, 166, 24),
    red=(13, 18, 165),
    white=(230, 230, 230),
    yellow=(15, 202, 220),
)
lights = [
    ("base", 0, 1.0),
    ("cool", 12, 0.86),
    ("warm", -10, 1.25),
    ("bright", 0, 1.7),
    ("dark", 0, 0.4),
    ("teal", -25, 0.95),
]


def run(args):
    idx, (shape, W, D), occ, (illum, hue, light), variant, color = args
    rng = np.random.default_rng(91 + idx)
    bgr = np.clip(np.array(colors[color]) * light, 0, 255).astype(np.uint8).tolist()
    shift, height, dx, dy, x, y, angle, rot, bias, drop, noise = (
        (0,) * 11
        if not variant
        else (9, -10, 0.038, -0.03, -0.05, 0.025, 0.155, 0.22, 0.015, 0.12, 0.008)
    )
    ca, sa = math.cos(rot), math.sin(rot)
    centers = [(0.4 + 0.54 * (int(k) - 1) + dx, 0.82 + dy) for k in occ if k != "0"]
    if shape == "box":
        corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * [W / 2, D / 2]
    else:
        u = np.arange(16) * np.pi / 8
        corners = np.c_[np.cos(u), np.sin(u)] * W / 2
    vertices = [corners @ np.array([[ca, sa], [-sa, ca]]) + np.array([mx, my]) for mx, my in centers]
    n = Navigator(cfg)
    dt = 0.1
    ds = 0
    wrong = False

    def report(status, reason=""):
        return dict(
            id=idx,
            shape=shape,
            width=W,
            depth=D,
            color=color,
            occupied=occ,
            illumination=illum,
            hue_shift=hue,
            light=light,
            variant=variant,
            chosen=n.chosen,
            turn_to_occupied=int(wrong),
            status=status,
            reason=reason,
            stage=n.stage,
            t=round(i * dt, 2),
            x=round(x, 4),
            y=round(y, 4),
            yaw=round(angle, 4),
        )

    for i in range(285):
        c, s = math.cos(angle), math.sin(angle)
        ray = A + angle - rot
        cx, cy = np.cos(ray), np.sin(ray)
        rr = np.full(720, np.inf)
        rr[320:340] = 3.0
        frame = project(x, y, angle, shift, height, hue, light)
        for (mx, my), points in reversed(list(zip(centers, vertices))):
            ux, uy = mx - x + 0.13 * c, my - y + 0.13 * s
            px, py = ux * ca + uy * sa, -ux * sa + uy * ca
            if shape == "box":
                with np.errstate(divide="ignore"):
                    a, b = (px - W / 2) / cx, (px + W / 2) / cx
                    d, e = (py - D / 2) / cy, (py + D / 2) / cy
                near = np.maximum(np.minimum(a, b), np.minimum(d, e))
                hit = (near > 0) & (near <= np.minimum(np.maximum(a, b), np.maximum(d, e)))
            else:
                along = px * cx + py * cy
                discr = (W / 2) ** 2 - (px * cy - py * cx) ** 2
                near = along - np.sqrt(np.maximum(discr, 0.0))
                hit = (discr >= 0) & (near > 0)
            rr[hit] = np.minimum(rr[hit], near[hit])
            front = (points[:, 0] - x) * c + (points[:, 1] - y) * s - 0.065
            right = (points[:, 0] - x) * s - (points[:, 1] - y) * c
            if front.max() > 0.04:
                front = np.maximum(0.04, front)
                pix = []
                for z0 in (0.103, -0.097):
                    z = np.maximum(0.02, front * 0.98 + z0 * 0.199)
                    pix.append(
                        np.c_[
                            324 + shift + 204 * right / z,
                            240 + height + 204 * (z0 * 0.98 - front * 0.199) / z,
                        ]
                    )
                cv2.fillConvexPoly(frame, cv2.convexHull(np.vstack(pix).astype(np.int32)), bgr)
        if variant:
            rr += rng.normal(0, noise, 720)
            rr[rng.random(720) < drop] = np.inf
        try:
            scan = Scan(
                SimpleNamespace(
                    ranges=rr, angle_min=-np.pi, angle_increment=A[1], range_min=0.05, range_max=12.0
                ),
                -0.13,
            )
            v, w = n.tick(i * dt, ds, angle + bias, scan, frame, i, i, still=not ds)
        except Stop as e:
            return report("stop", str(e))
        if n.stage == "TURN_IN" and str(n.chosen) in occ:
            wrong = True
        if n.skipped:
            return report("skipped", n.skipped)
        if n.stage == "REVERSE":
            if occ in ("0", "12") or wrong:
                return report("error", "bad occupancy")
            target = 0.4 + 0.54 * (n.chosen - 1)
            ok = all(
                abs(x + u * c - v * s - target) <= 0.2595 and 0.43 <= y + u * s + v * c <= 1.1095
                for u in (-0.213, 0.07)
                for v in (-0.11025, 0.11025)
            )
            return report("parked" if ok else "error", "" if ok else "body outside")
        ds = v * dt
        x += ds * math.cos(angle + 0.5 * w * dt)
        y += ds * math.sin(angle + 0.5 * w * dt)
        angle += dt * w
    return report("error", "timeout")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Use: python3 parking_matrix.py NEW_DIRECTORY")
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    cases = [
        (i, *parts)
        for i, parts in enumerate(
            itertools.product(shapes, ["1", "2", "0", "12"], lights, [0, 1], list(colors))
        )
    ]
    hashes = {
        f: hashlib.sha256((root / f).read_bytes()).hexdigest()
        for f in ["navigation.py", "vision_track.py", "params.yaml"]
    }
    with ProcessPoolExecutor(3) as pool, open(dest / "matrix.csv", "w") as out:
        for row in pool.map(run, cases, chunksize=2):
            if not rows:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 48 == 0:
                print(len(rows), Counter(r["status"] for r in rows), flush=True)
                out.flush()
    summary: dict = dict(
        total=len(rows), hashes=hashes, wrong_turns=sum(r["turn_to_occupied"] for r in rows)
    )
    for occ in ["1", "2", "0", "12", "either"]:
        group = [
            r
            for r in rows
            if (r["occupied"] in ["1", "2"] if occ == "either" else r["occupied"] == occ)
        ]
        summary[occ] = {
            k: dict(Counter((str(r[k]) + " | " + r["status"]) for r in group))
            for k in ("illumination", "width", "color", "variant", "reason")
        }
        summary[occ]["results"] = dict(Counter(r["status"] for r in group))
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["either"], indent=2))

    if summary["wrong_turns"] or any(
        r["status"] != ("parked" if r["occupied"] in ("1", "2") else "skipped") for r in rows
    ):
        raise SystemExit("Unexpected parking result. Inspect matrix.csv.")
