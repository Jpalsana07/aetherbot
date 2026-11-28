"""Phase 2 live demo: drive the rover, watch perception label what it sees.

Like teleop.py, but FastSAM runs on the onboard camera a few times per
second — detected objects get contour overlays and "label distance bearing"
tags, and each perception tick prints a scene line to the console.

Run:   .venv/bin/python scripts/perceive_live.py [--device mps]
Keys:  W/S speed, A/D turn, SPACE stop, Q quit.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver

LIN_STEP, LIN_MAX = 0.15, 1.2
ANG_STEP, ANG_MAX = 0.4, 3.0
FPS = 30
PERCEIVE_EVERY = 6  # frames (~5 Hz at 30 fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="cpu or mps")
    args = ap.parse_args()

    world = World()
    perceiver = Perceiver(device=args.device,
                          fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())

    v = w = 0.0
    frame_dt = 1.0 / FPS
    steps_per_frame = max(1, round(frame_dt / world.timestep))
    dets, tick = [], 0
    last = time.monotonic()

    while True:
        world.set_velocity(v, w)
        world.step(steps=steps_per_frame)

        onboard = world.render("onboard")
        if tick % PERCEIVE_EVERY == 0:
            dets = perceiver.perceive(onboard)
            t = world.data.time
            scene = "  |  ".join(str(d) for d in dets) or "(nothing)"
            print(f"t={t:6.1f}s  {scene}   [{perceiver.last_ms:.0f}ms]")
        tick += 1

        left = perceiver.annotate(onboard[:, :, ::-1].copy(), dets)
        right = world.render("chase")[:, :, ::-1]
        frame = np.hstack([left, right]).copy()
        hud = (f"v {v:+.2f}  w {w:+.2f}   seen: {len(dets)}   "
               f"sam {perceiver.last_ms:.0f}ms   [W/S A/D SPACE Q]")
        cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("AetherBot perception  |  onboard / chase", frame)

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

    world.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
