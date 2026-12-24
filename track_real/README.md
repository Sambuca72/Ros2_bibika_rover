# Real-Track Controller (`track_real`) — AutoRace 2026 Robot 00

Autonomous 7-station controller deployed on Orange Pi 5 (`~/bibika-00-a0b11d1/track_real/`).

## Files
- `mission_full.py` — full 7-station state machine (traffic light, sprint & 5-stripe brake, speed bumps & zig-zag, lidar Follow-the-Gap slalom around 3 boxes, front-in parking + reverse exit, barrier gate stop/wait/pass via lidar + camera, finish line stop).
- `params.yaml` — tuned parameters for all 7 stations, vision ROIs, lidar geometry, speeds, and logging.
- `vision_track.py` — glare-proof road-corridor tracker, 5 stripes, green traffic light, blue parking bay, white stop-line, red gate bar, and checkered/green finish detectors.
- `runtime_fast.py` — thin wrapper around `robocar_runtime.runtime.Runtime` raising speed limits (`max_v=0.35 m/s`, `max_w=0.42 rad/s`) while keeping all watchdogs and `Hold=4` safety checks intact.

## CLI Options (`mission_full.py`)
```bash
# Full run waiting for green traffic light (240 s cap)
bash ./run_full.sh --wait-light --max-time 240.0

# Dry-run stationary check (no arming)
bash ./run_full.sh --dry-run

# Start from a specific stage
bash ./run_full.sh --start-stage {sprint,bumps,slalom,to_parking,parking,gate,finish}

# Stop after a specific stage
bash ./run_full.sh --stop-after {stripes,boxes_detect,slalom,parking,gate,finish}
```

## Notes
- `run_full.sh` runs `mission_full.py` inside the isolated `unshare -Urnm` namespace with `ROS_DOMAIN_ID=23`.
- Before running on the physical track: confirm stationary `Hold, Disarmed` and solid red `Safety` switch.
