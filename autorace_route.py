"""Survey of the AutoRace 2026 course in Gazebo world coordinates, in metres."""

from math import hypot

START = (-1.42, -1.74, 0.0)
BRAKE_XY = (1.30, -1.74)
GATE_STOP_XY = (-0.46, -0.88)
FINISH_XY = (-1.18, -1.74)
BAY_CENTERS = {"left": (-1.22, 0.82), "right": (-0.68, 0.82)}
BLOCK_DETECTION_XY = (0.25, 1.72)
PARK_DETECTION_XY = (-1.62, 0.05)
PARK_LANE_Y = 0.05

OUTER_STRAIGHT_AND_ZIGZAG = (
    BRAKE_XY, (1.50, -1.74), (1.73, -1.71), (1.92, -1.58),
    (2.05, -1.39), (2.11, -1.14), (2.11, -0.95), (2.10, -0.47),
    (2.10, 0.21), (2.11, 0.78), (2.10, 1.13), (2.06, 1.36),
    (1.94, 1.55), (1.75, 1.69), (1.51, 1.74), (1.32, 1.69),
    (1.16, 1.56), (1.03, 1.43), (0.86, 1.37), (0.69, 1.41),
    (0.53, 1.52), (0.39, 1.64), BLOCK_DETECTION_XY,
)

PARK_APPROACH = (
    (-1.45, 1.72), (-1.66, 1.72), (-1.87, 1.65), (-2.03, 1.49),
    (-2.12, 1.27), (-2.12, 1.03), (-2.12, 0.56), (-2.09, 0.35),
    (-1.97, 0.18), (-1.80, 0.08), PARK_DETECTION_XY,
)

INNER_HAIRPIN_AND_GATE = (
    (0.39, PARK_LANE_Y), (0.66, PARK_LANE_Y), (0.84, 0.01),
    (0.99, -0.09), (1.10, -0.24), (1.13, -0.42), (1.10, -0.60),
    (0.99, -0.76), (0.84, -0.86), (0.66, -0.90), (0.34, -0.88),
    (-0.13, -0.88), GATE_STOP_XY,
)

GATE_AND_FINISH = (
    GATE_STOP_XY, (-1.02, -0.88), (-1.25, -0.88), (-1.46, -0.87),
    (-1.65, -0.88), (-1.81, -0.91), (-1.97, -1.00), (-2.08, -1.14),
    (-2.13, -1.31), (-2.08, -1.48), (-1.97, -1.63), (-1.81, -1.72),
    (-1.65, -1.74), FINISH_XY,
)


def blocks_path(first_block: str) -> tuple[tuple[float, float], ...]:
    """Return a westbound slalom for the first block side seen from the rover."""
    if first_block not in ("left", "right"):
        raise ValueError(f"Unknown first block side: {first_block}")
    sign = 1 if first_block == "left" else -1
    upper = 1.72 + sign * 0.119
    lower = 1.72 - sign * 0.119
    return (
        BLOCK_DETECTION_XY, (0.05, upper), (-0.13, upper), (-0.25, upper),
        (-0.43, 1.72), (-0.62, lower), (-0.74, lower), (-0.92, 1.72),
        (-1.11, upper), (-1.23, upper), (-1.45, 1.72),
    )


def track_segments(first_block: str, occupied_bay: str) -> dict[str, tuple[tuple[float, float], ...]]:
    """Return the ordered waypoints for each station.

    At park_turn, face north before park_entry. Follow park_exit in reverse
    with the rover still facing north. Face east again before following gate.
    """
    if occupied_bay not in BAY_CENTERS:
        raise ValueError(f"Unknown occupied bay: {occupied_bay}")
    free_bay = "right" if occupied_bay == "left" else "left"
    parked_xy = BAY_CENTERS[free_bay]
    park_turn = (parked_xy[0], PARK_LANE_Y)
    return {
        "brake": (START[:2], BRAKE_XY),
        "approach_blocks": OUTER_STRAIGHT_AND_ZIGZAG,
        "blocks": blocks_path(first_block),
        "approach_parking": PARK_APPROACH,
        "park_turn": (PARK_DETECTION_XY, park_turn),
        "park_entry": (park_turn, parked_xy),
        "park_exit": (parked_xy, park_turn),
        "gate": (park_turn, *INNER_HAIRPIN_AND_GATE),
        "finish": GATE_AND_FINISH,
    }


def smooth_waypoints(
    waypoints: tuple[tuple[float, float], ...], spacing: float = 0.025
) -> tuple[tuple[float, float], ...]:
    """Interpolate sparse survey points with a cubic Hermite curve.

    Endpoint tangents use the neighboring leg, and interior tangents are
    weighted by chord lengths. Use separate calls for deliberate pivots.
    """
    if len(waypoints) < 2:
        return waypoints

    lengths = [hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(waypoints, waypoints[1:])]
    if any(length == 0 for length in lengths):
        raise ValueError("Repeated waypoints do not define a tangent")

    tangents = []
    for index in range(len(waypoints)):
        lo = max(0, index - 1)
        hi = min(len(waypoints) - 1, index + 1)
        chord_length = sum(lengths[lo:hi])
        tangents.append(
            tuple((waypoints[hi][axis] - waypoints[lo][axis]) / chord_length for axis in (0, 1))
        )

    samples = [waypoints[0]]
    for index, length in enumerate(lengths):
        sample_count = max(1, round(length / spacing))
        for step in range(1, sample_count + 1):
            t = step / sample_count
            t2 = t * t
            t3 = t2 * t
            samples.append(
                tuple(
                    (2 * t3 - 3 * t2 + 1) * waypoints[index][axis]
                    + (t3 - 2 * t2 + t) * length * tangents[index][axis]
                    + (-2 * t3 + 3 * t2) * waypoints[index + 1][axis]
                    + (t3 - t2) * length * tangents[index + 1][axis]
                    for axis in (0, 1)
                )
            )
    return tuple(samples)
