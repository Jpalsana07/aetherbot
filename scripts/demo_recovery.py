"""Phase 5 demo: yank the cube away mid-task and watch the agent recover.

The agent starts facing the red cube. The moment it first SEES the cube,
we teleport the cube behind the robot. The agent drives to where the cube
was, finds nothing, re-scans the room, finds the cube at its new spot, and
finishes the job.

Run:  .venv/bin/python scripts/demo_recovery.py [--planner rule|gemini|ollama] [--no-gui]
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver
from aetherbot.planner import RulePlanner, LLMPlanner
from aetherbot.agent import Agent
from aetherbot.control import CONTROL_DT

NEW_SPOT = (-2.5, -2.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="rule",
                    choices=("rule", "gemini", "ollama"))
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    world = World()
    world.teleport_robot(0, 0, math.radians(45))  # facing the red cube
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu", fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())

    on_tick = None
    if not args.no_gui:
        def on_tick(w):
            views = [w.render(cam) for cam in ("onboard", "chase")]
            frame = np.hstack(views)[:, :, ::-1].copy()
            cv2.imshow("AetherBot recovery demo", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                raise KeyboardInterrupt
            time.sleep(CONTROL_DT * 0.5)

    planner = RulePlanner() if args.planner == "rule" else \
        LLMPlanner(backend=args.planner)
    agent = Agent(world, perceiver, planner, on_tick=on_tick, max_steps=25)

    moved = []

    def sabotage(step, ag):
        if not moved and any(d.color == "red" for d in ag.dets):
            world.teleport_object("red_cube", *NEW_SPOT)
            moved.append(step)
            print(f"\n*** SABOTAGE at step {step}: red cube teleported to "
                  f"{NEW_SPOT} — it saw the cube, now it's gone ***")

    run = agent.run("find the red cube and go to it", on_step=sabotage)
    x, y, _ = world.robot_pose()
    cx, cy = world.body_xy("red_cube")
    dist = math.hypot(x - cx, y - cy)
    print(f"\n=== {'RECOVERED' if run.success and dist < 1.1 else 'FAILED'} "
          f"in {run.steps} steps (cube moved at step {moved[0] if moved else '-'}) "
          f"— final distance {dist:.2f}m")
    world.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
