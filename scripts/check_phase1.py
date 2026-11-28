"""Phase 1 sanity check: the rover drives, turns, and both cameras see.

Run:  .venv/bin/python scripts/check_phase1.py
"""

import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def yaw_of(data):
    w, x, y, z = data.body("robot").xquat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def settle(model, data, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "world.xml"))
    data = mujoco.MjData(model)
    left = model.actuator("left").id
    right = model.actuator("right").id

    # 1. Drive straight for 3s.
    data.ctrl[left] = data.ctrl[right] = 10.0  # 0.5 m/s
    settle(model, data, 3.0)
    x, y, z = data.body("robot").xpos
    assert x > 0.8, f"rover barely moved forward (x={x:.2f})"
    assert abs(y) < 0.3, f"rover drifted sideways (y={y:.2f})"
    assert abs(z - 0.1) < 0.1, f"rover left the floor or flipped (z={z:.2f})"
    print(f"drive   OK   {x:.2f}m forward in 3s, drift {y:+.2f}m")

    # 2. Turn in place for 2s.
    mujoco.mj_resetData(model, data)
    data.ctrl[left], data.ctrl[right] = -3.0, 3.0
    settle(model, data, 2.0)
    yaw = yaw_of(data)
    assert abs(yaw) > 0.8, f"rover barely turned (yaw={yaw:.2f} rad)"
    assert yaw > 0, f"left-turn command turned the wrong way (yaw={yaw:.2f})"
    dist = np.linalg.norm(data.body("robot").xpos[:2])
    assert dist < 0.3, f"turn-in-place drifted {dist:.2f}m"
    print(f"turn    OK   {yaw:+.2f} rad in 2s, drift {dist:.2f}m")

    # 3. Both cameras render a non-empty view.
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=360, width=480) as renderer:
        for cam in ("onboard", "chase"):
            renderer.update_scene(data, camera=cam)
            frame = renderer.render()
            assert frame.shape == (360, 480, 3)
            assert frame.max() > 30, f"camera '{cam}' renders black"
            print(f"camera  OK   {cam}: {frame.shape[1]}x{frame.shape[0]}, "
                  f"mean brightness {frame.mean():.0f}")

    print("\nPhase 1 check passed. Run scripts/teleop.py to drive.")


if __name__ == "__main__":
    main()
