"""Glare-proof road-corridor, stripes, traffic light, parking, gate & finish vision for Robot 00."""

import cv2
import numpy as np


def detect_stripes(bgr, cfg):
    """Detect the 5 yellow transverse brake-zone stripes in bottom-center ROI."""
    x0, y0, x1, y1 = cfg["stripes_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    ym = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 65)
        & (hsv[:, :, 2] >= 105)
    )
    row_hits = int(np.count_nonzero(np.count_nonzero(ym, axis=1) >= 18))
    frac = float(np.count_nonzero(ym)) / float(ym.size)
    hit = frac >= cfg["stripes_min_frac"] and row_hits >= cfg["stripes_min_rows"]
    return hit, frac, row_hits


def detect_green(bgr, cfg):
    """Detect green LED in traffic light ROI."""
    x0, y0, x1, y1 = cfg["light_roi"]
    patch = bgr[y0:y1, x0:x1]
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    mask = (
        (g > cfg["green_min_g"])
        & (g - r > cfg["green_diff_r"])
        & (g - b > cfg["green_diff_b"])
    )
    n = int(np.count_nonzero(mask))
    return n >= cfg["green_min_pixels"], n


def detect_blue_parking(bgr, cfg):
    """Detect bright blue parking bay paint on the left side of the road."""
    x0, y0, x1, y1 = cfg["park_blue_roi"]
    patch = bgr[y0:y1, x0:x1]
    bm = blue_mask(patch)
    frac = float(np.count_nonzero(bm)) / float(bm.size)
    return frac >= cfg["park_blue_min_frac"], frac


def blue_mask(patch):
    """Contiguous blue paint mask rejecting tiny specular reflections."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    b = patch[:, :, 0].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    bm = (
        (b - r >= 28)
        & (b >= 40)
        & (hsv[:, :, 0] >= 78)
        & (hsv[:, :, 0] <= 134)
        & (hsv[:, :, 1] >= 65)
    )
    return cv2.morphologyEx(bm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def bay_guidance(bgr, cfg, bay):
    """Offsets to the selected space, positive to camera right.

    The divider is a narrow white run with *blue on both sides*. It is the
    right edge of B1 and the left edge of B2. Never switch sides because the
    optical axis crossed that run. Rows near the horizon can contain walls.
    """
    if bay not in (1, 2):
        raise ValueError("Expected B1 or B2")
    roi = bgr[225:421]
    paint = blue_mask(roi)
    white = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), np.array([0, 0, 132], np.uint8), np.array([179, 72, 255], np.uint8))
    cx = cfg["target_x"]
    sign = 1 if bay == 2 else -1
    pitch = cfg["park_bay_spacing"]
    half = (pitch - cfg["park_line_m"]) * 0.5
    centers, dividers = [], []
    for j in range(0, len(roi), 5):
        row = paint[j]
        span = 2 * half * (225 + j - cfg["horizon_y"]) / cfg["camera_height_m"]
        cut = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        bands = [(int(a), int(b)) for a, b in cut if b - a >= 14]
        for (lo, a), (b, hi) in zip(bands, bands[1:]):
            if not (max(3, 0.017 * span) <= b - a <= 0.093 * span):
                continue
            if np.count_nonzero(white[j, a:b]) < 0.58 * (b - a):
                continue
            if min(a - lo, hi - b) < 0.07 * span:
                continue
            scale = (hi - b) if sign == 1 else (a - lo)
            complete = hi < 636 if sign == 1 else lo > 4
            if not complete or not 0.76 * span < scale < 1.26 * span:
                scale = span
            dividers.append(((a + b) / 2 - cx) * (2 * half / scale) + sign * pitch / 2)
        for lo, hi in bands:
            if 4 < lo < cx < hi < 636 and 0.72 * span < hi - lo < 1.28 * span:
                centers.append(((lo + hi) / 2 - cx) * (2 * half / (hi - lo)))
    present = np.count_nonzero(paint[:, int(cx)-90:int(cx)+90].sum(axis=1) >= 80) >= 14
    divider = len(dividers) >= 4
    samples = dividers if divider else centers
    if len(samples) < 4 or np.std(samples) > 0.062:
        return present, None, False
    return present, float(np.median(samples)), divider


def raised_bands(bgr):
    """Estimate gate boom slope from the two red bands beside the hinge (True=raised, False=low, None=unclear)."""
    b, g, r = cv2.split(bgr[125:300, 320:510].astype(np.int16))
    bands = ((r >= 38) & (r - g > 21) & (r - b > 21)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(bands)
    marks = [
        (x, y, area)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:])
        if 14 <= area <= 350 and max(w, h) < 40
    ]
    if len(marks) != 2:
        return None
    (x0, y0, a0), (x1, y1, a1) = marks
    dx, dy = abs(x0 - x1), abs(y0 - y1)
    if not 18 < np.hypot(dx, dy) < 90 or min(a0, a1) < 0.45 * max(a0, a1):
        return None
    return bool(dy >= 1.65 * dx)


def detect_white_stopline(bgr, cfg):
    """Detect transverse white stop-line across center of the 40 cm gate lane."""
    x0, y0, x1, y1 = cfg["gate_stopline_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Bright low-saturation white pixels
    floor = float(np.median(bgr[355:470:5, 220:420:5, 2]))
    wm = (hsv[:, :, 2] >= max(125, min(182, floor+65))) & (hsv[:, :, 1] <= 65)
    # Require contiguous horizontal runs >= 75 px wide in at least 4 rows
    # (filters out thin vertical/diagonal lane borders on left/right edges)
    horizontal = cv2.morphologyEx(wm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 75), np.uint8))
    row_counts = np.count_nonzero(horizontal, axis=1)
    wide_rows = int(np.count_nonzero(row_counts >= 75))
    frac = float(np.count_nonzero(wm)) / float(wm.size)
    hit = wide_rows >= 4 and 0.04 <= frac < .85
    return hit, frac, wide_rows


def detect_gate_bar(bgr, cfg):
    """Count saturated red/orange pixels of the barrier gate arm in front of the robot."""
    x0, y0, x1, y1 = cfg["gate_red_roi"]
    patch = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    rm = (
        ((h <= 12) | (h >= 166))
        & (s >= 84)
        & (v >= 50)
        & (r - g >= 30)
        & (r - b >= 30)
    )
    red_px = int(np.count_nonzero(rm))
    # Also check how widely spread horizontally across center the red bar is
    col_hits = int(np.count_nonzero(np.count_nonzero(rm, axis=0) >= 2))
    return red_px, col_hits


def detect_finish_line(bgr, cfg):
    """Detect finish checkered line or green start/finish acceleration mat ahead."""
    x0, y0, x1, y1 = cfg["finish_roi"]
    patch = bgr[y0:y1, x0:x1]
    # 1) Green mat pixels (calibrated on real onboard frame_001: BGR~[146,145,128] vs asphalt [106,100,97])
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    gm = ((g - r >= 11) & (g >= 76) & (b >= 40) & (r <= 185)
          & (abs(b-g) < 28) & (b-r >= 8))
    green_frac = float(np.count_nonzero(gm)) / float(gm.size)

    # 2) Checkered pattern: rows with >= 5 sharp horizontal brightness transitions (|diff| > 42)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.int16)
    # Smooth slightly along x to suppress noise
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 1), 0)
    dx = np.abs(np.diff(smooth, axis=1))
    # Count strong edges spaced at least 12 px apart per row
    checker_rows = 0
    for row in dx[::2]:
        peaks = np.where(row > 20.0)[0]
        if peaks.size >= 4:
            # Count distinct clusters separated by >= 12 px
            clusters = 1 + int(np.count_nonzero(np.diff(peaks) >= 12))
            if clusters >= 5:
                checker_rows += 1
    hit = (green_frac >= 0.14) or (checker_rows >= 5)
    return hit, green_frac, checker_rows


def detect_lane_road(bgr, cfg, straight_mode=False, lane_scale=1.0, exclude_blue=False):
    """Bottom-up connected road-corridor tracker using Red-channel road mask + boundary checks."""
    red = bgr[:, :, 2]
    blue = bgr[:, :, 0]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rows = [290, 275, 260] if straight_mode else [370, 350, 330, 310, 290, 275, 260]
    target_x = float(cfg["target_x"])
    r_thresh = int(cfg["road_red_max"])

    cx = target_x
    prev_interval = None
    prev_y = None

    pts_l = []
    pts_r = []
    pts_c = []
    weighted_c = []
    weights = []
    kernel = np.ones(5, dtype=np.float32) / 5.0

    for y in rows:
        hw = (186.0 + 3.63 * (y - 260.0)) * lane_scale
        r_smooth = np.convolve(red[y].astype(np.float32), kernel, mode="same")
        rh = hsv[y]
        ym = (rh[:, 0] >= 14) & (rh[:, 0] <= 38) & (rh[:, 1] >= 70) & (rh[:, 2] >= 115)
        if int(np.count_nonzero(ym)) > 65:
            road_mask = (r_smooth < r_thresh) | ym
        else:
            road_mask = (r_smooth < r_thresh) & (~ym)

        if exclude_blue:
            bm = (
                (blue[y].astype(np.int16) - red[y].astype(np.int16) >= 32)
                & (blue[y] >= 95)
                & (rh[:, 0] >= 95)
                & (rh[:, 0] <= 130)
                & (rh[:, 1] >= 70)
            )
            road_mask = road_mask & (~bm)

        padded = np.r_[False, road_mask, False]
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]

        candidates = []
        for s_idx, e_idx in zip(starts, ends):
            w_run = int(e_idx - s_idx)
            if w_run < 34:
                continue
            l_edge = int(s_idx)
            r_edge = int(e_idx - 1)
            # Ignore the thin dark outer rim outside the white lane border (35-65 px wide with both edges visible)
            if l_edge > 8 and r_edge < 631 and w_run < 85:
                continue
            if prev_interval is not None:
                ov_l = max(l_edge, prev_interval[0])
                ov_r = min(r_edge, prev_interval[1])
                if ov_r - ov_l < 18:
                    continue
                if not straight_mode and prev_y is not None:
                    ymid = (prev_y + y) // 2
                    xmid = (ov_l + ov_r) // 2
                    patch_r = float(np.mean(red[ymid, max(0, xmid - 8):min(640, xmid + 9)]))
                    if patch_r >= r_thresh:
                        continue
            mid = 0.5 * (l_edge + r_edge)
            candidates.append((abs(mid - cx), l_edge, r_edge))

        if not candidates:
            if not straight_mode and prev_interval is not None:
                break
            continue

        candidates.sort(key=lambda t: t[0])
        _, l_edge, r_edge = candidates[0]
        prev_interval = (l_edge, r_edge)
        prev_y = y

        has_l = l_edge > 8
        has_r = r_edge < 631

        row_c = None
        if has_l and has_r:
            row_c = 0.5 * (l_edge + r_edge)
            pts_l.append((l_edge, y))
            pts_r.append((r_edge, y))
        elif has_l:
            row_c = float(l_edge) + hw
            pts_l.append((l_edge, y))
        elif has_r:
            row_c = float(r_edge) - hw
            pts_r.append((r_edge, y))

        if row_c is not None:
            cx = 0.65 * row_c + 0.35 * cx
            pts_c.append((int(round(row_c)), y))
            w_row = 1.35 if 270 <= y <= 335 else 1.0
            weighted_c.append(row_c * w_row)
            weights.append(w_row)

    if not weights:
        return None, pts_l, pts_r, pts_c

    center = sum(weighted_c) / sum(weights)
    err = (target_x - center) / 320.0
    return err, pts_l, pts_r, pts_c


def annotate_frame(bgr, cfg, info, pts_l, pts_r, pts_c):
    """Draw lightweight telemetry and vision overlays onto a 640x480 copy."""
    vis = bgr.copy()
    tx = int(round(cfg["target_x"]))
    cv2.line(vis, (tx, 240), (tx, 479), (255, 255, 255), 1)
    sx0, sy0, sx1, sy1 = cfg["stripes_roi"]
    cv2.rectangle(vis, (sx0, sy0), (sx1, sy1), (0, 230, 230), 1)
    lx0, ly0, lx1, ly1 = cfg["light_roi"]
    cv2.rectangle(vis, (lx0, ly0), (lx1, ly1), (0, 180, 0), 1)

    stage = info.get("stage", "")
    if "GATE" in stage:
        gx0, gy0, gx1, gy1 = cfg["gate_red_roi"]
        cv2.rectangle(vis, (gx0, gy0), (gx1, gy1), (0, 60, 255), 1)
    elif "PARK" in stage:
        px0, py0, px1, py1 = cfg["park_blue_roi"]
        cv2.rectangle(vis, (px0, py0), (px1, py1), (255, 140, 0), 1)

    for x, y in pts_l:
        cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)
    for x, y in pts_r:
        cv2.circle(vis, (x, y), 5, (255, 255, 0), -1)
    for x, y in pts_c:
        cv2.circle(vis, (max(2, min(637, x)), y), 5, (0, 0, 255), -1)

    cv2.rectangle(vis, (0, 0), (640, 52), (20, 20, 20), -1)
    extra = info.get("extra", "")
    line1 = f"{stage} | t={info['t']:.1f}s d={info['dist']:.2f}m yaw={info['yaw_deg']:+.0f}d"
    line2 = (
        f"err={info['err']:+.3f} v={info['v']:+.3f} w={info['w']:+.3f} "
        f"fr={info['front']:.2f}m {extra}"
    )
    cv2.putText(vis, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
