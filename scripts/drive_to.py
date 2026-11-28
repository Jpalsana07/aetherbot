"""Phase 3 demo: watch the rover drive itself to a point.

Run:  .venv/bin/python scripts/drive_to.py 3 -1
      .venv/bin/python scripts/drive_to.py -3 -3    # blocked by the pillar

Opens the camera window and runs move_to(x, y). No keyboard driving —
the controller is in charge; press Q to abort.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.control import Controller, CONTROL_DT


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tx, ty = float(sys.argv[1]), float(sys.argv[2])

    world = World()
    aborted = []

    def on_tick(w):
        views = [w.render(cam) for cam in ("onboard", "chase")]
        frame = np.hstack(views)[:, :, ::-1].copy()
        x, y, _ = w.robot_pose()
        hud = f"target ({tx:.1f}, {ty:.1f})   pose ({x:+.2f}, {y:+.2f})   prox {w.proximity():.2f}m"
        cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("AetherBot drive_to", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            aborted.append(True)
            raise KeyboardInterrupt
        time.sleep(CONTROL_DT * 0.5)  # don't outrun real time too much

    ctrl = Controller(world, on_tick=on_tick)
    try:
        result = ctrl.move_to(tx, ty)
        print(f"result: {result}")
    except KeyboardInterrupt:
        print("aborted")
    world.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
