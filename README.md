# AutoRace 2026 — Bibika Rover ("Робот по имени Вась")

## Verified Real-Track Performance

Tested on the physical **5.20 × 4.70 m** AutoRace 2026 track (**6+ consecutive 50/50 full circuits**, all well within the 240 s time limit, ending cleanly in `Hold, Disarmed`):

| Stage | Objective | Points | Verified Result |
|---|---|---:|---|
| 1. Traffic Light | Detect green LED and start cleanly (even from angled placement) | +5 | Auto-`yaw0` calibration + wide ROI |
| 2. Sprint & Brake | Stop ≥ 1.0 s on 5 yellow stripes within ≤ 12.0 s, zero overshoot | +6 | **7.67 – 8.26 s** |
| 3. Speed Bumps & Zig-Zag | Traverse 50 cm zig-zag and bumps without stalling | +8 | Smooth transition into slalom |
| 4. Construction Boxes | Color-agnostic LiDAR slalom around 3 alternating boxes | +9 | Works in any box order |
| 5. Front-In Parking | Detect free blue bay (`LEFT` or `RIGHT`), park ≥ 2.0 s, reverse out | +9 | Calibrated for 52+2 cm bays, both sides verified |
| 6. Barrier Gate | Stop at stop-line / bar in `Hold`, wait for lift, pass cleanly | +8 | Outer-rim vision filter prevents border lock |
| 7. Finish | Cross finish line and stop near traffic light in `Hold, Disarmed` | +5 | Gyro-locked `0.38 m` roll-in |
| **Total** | **Full Autonomous Circuit** | **50 / 50** | **186.6 – 198.7 s** (limit: 240 s) |

---

## Key Features

- **Resilient Lane & Vision Pipeline (`vision_track.py`):**
  - Traffic light HSV detection with wide ROI (`[20, 105, 245, 275]`).
  - Dual-edge outer-rim rejection to avoid locking onto the black banner border after the barrier gate.
  - Yellow sprint stripes, blue parking bay verification, and checkered/green finish-line detection.
- **Closed-Loop Full-Circuit Controller (`mission_full.py`):**
  - Crooked-start tolerance: early lane centering from `0.05 m` with automatic heading (`yaw0`) calibration on the opening straight.
  - Color-agnostic LiDAR slalom and near-field bumper protection.
  - Geometry-calibrated front-in parking and reverse exit for both `LEFT` and `RIGHT` bays.
  - Gyro-locked finish roll-in (`0.38 m`) that ignores checkered floor patterns after crossing the finish line.
- **Web Operator Panel & Manual Teleop (`panel.py`, `panel.html`, `teleop_web.py`):**
  - One-click autonomous launch and emergency stop at `http://127.0.0.1:8765`.
  - Manual keyboard/D-pad teleop (`↑↓←→` / `WASD`, `Space` to stop, in-place spin) with clean `Hold, Disarmed` handoff back to autonomous mode.
  - Live camera stream (`/api/camera`) in both autonomous and manual modes.

---

## Repository Structure

```text
track_real/
├── mission_full.py    # Full-circuit autonomous state machine & controller
├── vision_track.py    # OpenCV vision module (lanes, light, stripes, parking, finish)
├── params.yaml        # Calibrated real-track parameters & thresholds
├── runtime_fast.py    # Low-latency ROS 2 / ArduPilot DDS client
├── panel.py           # Local web operator server & live camera endpoint
├── panel.html         # Operator UI (autonomous start/stop, teleop, camera feed)
├── teleop_web.py      # Keyboard/web manual drive controller with safe disarm
├── run_full.sh        # Autonomous run launcher (with pre-flight checks)
├── run_teleop.sh      # Manual teleop launcher
└── README.md          # Track-specific operational notes
```

---

## Quick Start (On Robot)

### 1. Launch Web Operator Panel
Start the panel on the robot (e.g., via SSH port-forwarding `-L 127.0.0.1:8765:127.0.0.1:8765`):

```bash
cd track_real
python3 -u panel.py
```

Open **`http://127.0.0.1:8765`** in your browser to:
- Start/stop a full autonomous run (`Старт` / `Стоп`).
- Switch to manual teleop (`🎮 Ручной режим (↑↓←→)`).
- Monitor live robot camera and run logs.

### 2. Direct CLI Autonomous Run
```bash
cd track_real
./run_full.sh
```

---

## Safety & Pre-Flight Guarantees

- Hardware and DDS isolation checks (`orangepi5`, `ROS_DOMAIN_ID=23`).
- Mandatory `PreArm`, EKF3 stationary velocity checks, and sensor freshness watchdogs.
- Every autonomous and manual session terminates in **`Hold, Disarmed`**.
