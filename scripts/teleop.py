"""Phase 1 teleop: drive the rover with the keyboard, watch its cameras live.

Run:   .venv/bin/python scripts/teleop.py
Keys:  W/S speed up / slow down   A/D turn left / right
       SPACE stop                 Q or ESC quit

Left view = onboard camera (what the robot sees — perception input in
Phase 2). Right view = chase camera.
"""

import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Must match assets/world.xml rover geometry.
WHEEL_RADIUS = 0.05
HALF_TRACK = 0.15

LIN_STEP, LIN_MAX = 0.15, 1.2   # m/s
ANG_STEP, ANG_MAX = 0.4, 3.0    # rad/s
FPS = 30


def wheel_ctrl(v, w):
    """(linear m/s, angular rad/s) -> (left, right) wheel rad/s."""
    return (v - w * HALF_TRACK) / WHEEL_RADIUS, (v + w * HALF_TRACK) / WHEEL_RADIUS


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "world.xml"))
    data = mujoco.MjData(model)
    left = model.actuator("left").id
    right = model.actuator("right").id

    frame_dt = 1.0 / FPS
    steps_per_frame = max(1, round(frame_dt / model.opt.timestep))
    v = w = 0.0

    with mujoco.Renderer(model, height=360, width=480) as renderer:
        last = time.monotonic()
        while True:
            data.ctrl[left], data.ctrl[right] = wheel_ctrl(v, w)
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            views = []
            for cam in ("onboard", "chase"):
                renderer.update_scene(data, camera=cam)
                views.append(renderer.render())
            frame = np.hstack(views)[:, :, ::-1].copy()  # RGB -> BGR for OpenCV

            hud = f"v {v:+.2f} m/s   w {w:+.2f} rad/s   [W/S A/D SPACE Q]"
            cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("AetherBot teleop  |  onboard / chase", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("w"):
                v = min(v + LIN_STEP, LIN_MAX)
            elif key == ord("s"):
                v = max(v - LIN_STEP, -LIN_MAX)
            elif key == ord("a"):
                w = min(w + ANG_STEP, ANG_MAX)
            elif key == ord("d"):
                w = max(w - ANG_STEP, -ANG_MAX)
            elif key == ord(" "):
                v = w = 0.0

            sleep = frame_dt - (time.monotonic() - last)
            if sleep > 0:
                time.sleep(sleep)
            last = time.monotonic()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
