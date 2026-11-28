"""Phase 3 sanity check: motion primitives work and nothing gets plowed.

Run:  .venv/bin/python scripts/check_phase3.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.control import Controller

PILLAR = (-1.5, -1.5)


def main():
    world = World()
    ctrl = Controller(world, rng_seed=7)

    # 1. Go-to-point across the room (clear path).
    r = ctrl.move_to(3.0, -1.0)
    x, y, _ = world.robot_pose()
    err = math.hypot(x - 3.0, y + 1.0)
    assert r.status == "done" and err < 0.25, f"move_to failed: {r} (err {err:.2f}m)"
    print(f"move_to    OK   (3.0,-1.0): {r}")

    # 2. Turn-around trip back across the room.
    r = ctrl.move_to(-2.5, 0.0)
    x, y, _ = world.robot_pose()
    err = math.hypot(x + 2.5, y)
    assert r.status == "done" and err < 0.25, f"return trip failed: {r} (err {err:.2f}m)"
    print(f"move_to    OK   turn-around to (-2.5,0.0): {r}")

    # 3. Rotate in place is accurate.
    world.teleport_robot(0, 0, 0)
    ctrl.rotate(90)
    _, _, yaw = world.robot_pose()
    assert abs(math.degrees(yaw) - 90) < 5, f"rotate(90) -> {math.degrees(yaw):.1f}"
    ctrl.rotate(-180)
    _, _, yaw = world.robot_pose()
    assert abs(math.degrees(yaw) + 90) < 5, f"rotate(-180) -> {math.degrees(yaw):.1f}"
    print("rotate     OK   +90 then -180, within 5 deg")

    # 4. Obstacle guard: aim straight through the pillar — must stop, not plow.
    world.teleport_robot(0, 0, math.atan2(PILLAR[1], PILLAR[0]))
    r = ctrl.move_to(-3.0, -3.0)
    x, y, _ = world.robot_pose()
    gap = math.hypot(x - PILLAR[0], y - PILLAR[1])
    assert r.status == "blocked", f"expected blocked, got {r}"
    assert gap > 0.45, f"stopped too close to pillar ({gap:.2f}m from center)"
    print(f"obstacle   OK   {r}  (pillar gap {gap:.2f}m)")

    # 5. Explore moves the robot somewhere new without errors.
    x0, y0, _ = world.robot_pose()
    r = ctrl.explore(seconds=3.0)
    x, y, _ = world.robot_pose()
    moved = math.hypot(x - x0, y - y0)
    assert r.status == "done" and moved > 0.3, f"explore barely moved ({moved:.2f}m): {r}"
    print(f"explore    OK   moved {moved:.2f}m: {r}")

    world.close()
    print("\nPhase 3 check passed.")


if __name__ == "__main__":
    main()
