"""Phase 2 sanity check: perception finds each object with sane geometry.

Points the rover at each known object, runs FastSAM perception, and checks
color, bearing, and distance against ground truth from the simulator.

Run:  .venv/bin/python scripts/check_phase2.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver

TARGETS = {
    "red": (2.0, 2.0),
    "blue": (-2.0, 1.5),
    "green": (1.5, -2.0),
}


def main():
    world = World()
    perceiver = Perceiver(device="cpu",
                          fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())

    failures = 0
    for color, (ox, oy) in TARGETS.items():
        yaw = math.atan2(oy, ox)
        world.teleport_robot(0, 0, yaw)
        world.step(seconds=0.3)  # settle contacts
        frame = world.render("onboard")
        dets = perceiver.perceive(frame)

        matches = [d for d in dets if d.color == color]
        if not matches:
            print(f"FAIL  {color}: not detected (saw: {[d.label for d in dets]})")
            failures += 1
            continue
        d = min(matches, key=lambda d: abs(d.bearing_deg))
        true_dist = math.hypot(ox, oy)
        ok_bearing = abs(d.bearing_deg) < 10
        ok_dist = abs(d.distance_m - true_dist) < 0.6
        status = "ok  " if (ok_bearing and ok_dist) else "FAIL"
        print(f"{status}  {d}   (truth: {true_dist:.1f}m, 0°)   "
              f"[{perceiver.last_ms:.0f}ms]")
        failures += 0 if (ok_bearing and ok_dist) else 1

    # Facing empty space (95°: between red cube at 45° and blue ball at 143°,
    # both outside the ~29° half-FOV): nothing should be detected.
    world.teleport_robot(0, 0, math.radians(95))
    world.step(seconds=0.3)
    dets = perceiver.perceive(world.render("onboard"))
    strong = [d for d in dets if d.area_frac > 0.003]
    if strong:
        print(f"FAIL  empty view: ghost detections {[d.label for d in strong]}")
        failures += 1
    else:
        print("ok    empty view: no ghost objects")

    world.close()
    if failures:
        sys.exit(f"\nPhase 2 check FAILED ({failures} problems)")
    print("\nPhase 2 check passed.")


if __name__ == "__main__":
    main()
