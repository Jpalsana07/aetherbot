"""Motion primitives: the action API the planner will call in Phase 4.

move_to steers with a classic two-gain unicycle law — rotate in place while
the goal is far off-axis, then drive with speed scaled by heading alignment
and remaining distance. Every forward motion is guarded by the proximity
sensor: the rover stops before contact and reports "blocked" rather than
plowing through obstacles.

Primitives are blocking: they run physics until done/blocked/timeout and
return an ActionResult. Timeouts use simulation time, so results are
deterministic. Pass on_tick to render while they run.
"""

import math
from dataclasses import dataclass

import numpy as np

from aetherbot.sim import World

CONTROL_DT = 1.0 / 30.0
PROX_STOP = 0.35          # m from ray origin; ~0.55m from rover center
TURN_FIRST = math.radians(60)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class ActionResult:
    status: str           # "done" | "blocked" | "timeout"
    pose: tuple           # (x, y, yaw_deg) when the action ended
    detail: str = ""

    def __str__(self):
        return f"{self.status} @ {self.pose}  {self.detail}".rstrip()


class Controller:
    def __init__(self, world: World, on_tick=None, rng_seed=None):
        self.world = world
        self.on_tick = on_tick
        self.rng = np.random.default_rng(rng_seed)
        self._steps = max(1, round(CONTROL_DT / world.timestep))

    # -- the action API ------------------------------------------------------

    def move_to(self, x, y, speed=0.6, tol=0.15, timeout=40.0):
        """Drive to world point (x, y). Stops early if an obstacle blocks."""
        deadline = self.world.data.time + timeout
        while self.world.data.time < deadline:
            rx, ry, yaw = self.world.robot_pose()
            dist = math.hypot(x - rx, y - ry)
            if dist < tol:
                self.stop()
                return self._result("done", f"reached ({x:.2f}, {y:.2f})")
            alpha = _wrap(math.atan2(y - ry, x - rx) - yaw)
            w = float(np.clip(2.5 * alpha, -2.5, 2.5))
            v = 0.0 if abs(alpha) > TURN_FIRST else \
                min(speed, 1.2 * dist) * max(0.0, math.cos(alpha))
            if not self._tick(v, w):
                return self._result(
                    "blocked",
                    f"obstacle {self.world.proximity():.2f}m ahead, "
                    f"{dist:.2f}m short of goal")
        rx, ry, _ = self.world.robot_pose()
        self.stop()
        return self._result("timeout", f"{math.hypot(x - rx, y - ry):.2f}m short of goal")

    def rotate(self, degrees, timeout=10.0):
        """Turn in place by a relative angle (+ left / CCW)."""
        _, _, yaw0 = self.world.robot_pose()
        target = yaw0 + math.radians(degrees)
        deadline = self.world.data.time + timeout
        while self.world.data.time < deadline:
            _, _, yaw = self.world.robot_pose()
            err = _wrap(target - yaw)
            if abs(err) < math.radians(3):
                self.stop()
                return self._result("done", f"rotated {degrees:+.0f} deg")
            self._tick(0.0, float(np.clip(3.0 * err, -2.5, 2.5)))
        self.stop()
        return self._result("timeout", "rotate did not converge")

    def explore(self, seconds=4.0, speed=0.5):
        """Turn a random amount, then drive forward until blocked or time's up."""
        angle = float(self.rng.uniform(40, 180) * self.rng.choice((-1, 1)))
        self.rotate(angle)
        deadline = self.world.data.time + seconds
        while self.world.data.time < deadline:
            if not self._tick(speed, 0.0):
                return self._result("done", f"explored (turned {angle:+.0f} deg, stopped at obstacle)")
        self.stop()
        return self._result("done", f"explored (turned {angle:+.0f} deg)")

    def stop(self, settle=0.2):
        self.world.set_velocity(0.0, 0.0)
        self.world.step(seconds=settle)

    # -- internals -----------------------------------------------------------

    def _tick(self, v, w):
        """One 30Hz control tick. Returns False if forward motion is blocked."""
        if v > 0 and self.world.proximity() < PROX_STOP:
            self.stop()
            if self.on_tick:
                self.on_tick(self.world)
            return False
        self.world.set_velocity(v, w)
        self.world.step(steps=self._steps)
        if self.on_tick:
            self.on_tick(self.world)
        return True

    def _result(self, status, detail=""):
        x, y, yaw = self.world.robot_pose()
        return ActionResult(status, (round(x, 2), round(y, 2),
                                     round(math.degrees(yaw))), detail)
