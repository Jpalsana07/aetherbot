"""Phase 0 sanity check: physics steps + offscreen camera rendering work.

Run:  .venv/bin/python scripts/check_setup.py
"""

import mujoco
import numpy as np

SCENE = """
<mujoco model="phase0-check">
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="red_cube" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
    </body>
    <camera name="cam" pos="1.5 0 0.8" xyaxes="0 1 0 -0.4 0 1"/>
  </worldbody>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)

    # Drop the cube from 1m and let physics settle.
    z_start = data.qpos[2]
    for _ in range(1000):
        mujoco.mj_step(model, data)
    z_end = data.qpos[2]
    assert z_end < z_start, "cube did not fall — physics broken"
    print(f"physics OK   cube fell {z_start:.2f}m -> {z_end:.2f}m")

    # Render the camera view offscreen.
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera="cam")
        frame = renderer.render()
    assert frame.shape == (240, 320, 3)
    red = frame[..., 0].astype(int) - frame[..., 1].astype(int)
    assert (red > 60).sum() > 50, "red cube not visible in camera frame"
    print(f"render  OK   {frame.shape[1]}x{frame.shape[0]} frame, red cube visible")

    print("\nPhase 0 check passed. MuJoCo is ready.")


if __name__ == "__main__":
    main()
