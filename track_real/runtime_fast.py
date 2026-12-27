"""Wrapper around official robocar_runtime with configurable speed/turn caps.

Preserves 100% of robocar_runtime safety checks (AP clock freshness, /cmd_vel
0.3s watchdog, ap_estimator_verified, Hold=4 on stop/timeout, Safety/PreArm)
without modifying any files in ~/bibika-00-a0b11d1/sensors/.
"""

import rclpy
from robocar_runtime.core import ControlGuard
from robocar_runtime.runtime import Runtime


class ConfigurableControlGuard(ControlGuard):
    def __init__(self, max_v=0.22, max_w=0.40, accel_v=0.40, accel_w=1.00):
        super().__init__()
        self.max_v = float(max_v)
        self.max_w = float(max_w)
        self.accel_v = float(accel_v)
        self.accel_w = float(accel_w)

    def step(self, ready, wall_ns, mono, dt):
        if not ready:
            self.disable()
        if not self.enabled or self.command is None:
            return (0.0, 0.0)
        v, w, source_ns, received = self.command
        if mono - received > 0.3 or not -0.05 <= (wall_ns - source_ns) * 1e-9 <= 0.3:
            self.disable()
            return self.output
        targets = (
            max(-self.max_v, min(self.max_v, v)),
            max(-self.max_w, min(self.max_w, w)),
        )
        dt = max(0.0, min(0.1, dt))
        self.output = tuple(
            old + max(-limit * dt, min(limit * dt, new - old))
            for old, new, limit in zip(self.output, targets, (self.accel_v, self.accel_w))
        )
        return self.output


class FastRuntime(Runtime):
    def __init__(self):
        super().__init__()
        max_v = float(self.declare_parameter("max_linear_speed", 0.35).value)
        max_w = float(self.declare_parameter("max_angular_speed", 0.42).value)
        self.guard = ConfigurableControlGuard(max_v=max_v, max_w=max_w, accel_v=0.85, accel_w=1.20)
        self.get_logger().info(
            f"FastRuntime active: max_v={max_v:.2f} m/s, max_w={max_w:.2f} rad/s "
            "(all robocar_runtime watchdogs and Hold=4 stops enabled)."
        )


def main():
    rclpy.init()
    node = FastRuntime()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_control("shutdown")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
