"""Record an agent run to an mp4 — portfolio/demo footage without screen capture.

Run:  .venv/bin/python scripts/record_demo.py "find the red cube and go to it"
      .venv/bin/python scripts/record_demo.py "..." --planner gemini --sabotage

Writes recordings/<slug>.mp4 (gitignored — upload to the portfolio/socials).
"""

import argparse
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver
from aetherbot.planner import RulePlanner, LLMPlanner
from aetherbot.agent import Agent

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goal")
    ap.add_argument("--planner", default="rule",
                    choices=("rule", "gemini", "ollama"))
    ap.add_argument("--yaw", type=float, default=180.0)
    ap.add_argument("--sabotage", action="store_true",
                    help="teleport the red cube away when first seen")
    args = ap.parse_args()

    slug = re.sub(r"[^a-z0-9]+", "-", args.goal.lower()).strip("-")[:40]
    if args.sabotage:
        slug += "-sabotage"
    out = ROOT / "recordings" / f"{slug}-{args.planner}.mp4"
    out.parent.mkdir(exist_ok=True)

    world = World()
    world.teleport_robot(0, 0, math.radians(args.yaw))
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu", fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             30, (960, 360))
    status = {"text": f"goal: {args.goal}"}

    def on_tick(w):
        views = [w.render(cam) for cam in ("onboard", "chase")]
        frame = np.hstack(views)[:, :, ::-1].copy()
        cv2.putText(frame, status["text"], (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        writer.write(frame)

    planner = RulePlanner() if args.planner == "rule" else \
        LLMPlanner(backend=args.planner)
    agent = Agent(world, perceiver, planner, on_tick=on_tick, max_steps=25,
                  log=lambda *a: None)

    moved = []

    def on_step(step, ag):
        act_hint = f"step {step}"
        status["text"] = f"goal: {args.goal}   |   {act_hint}"
        if args.sabotage and not moved and any(d.color == "red" for d in ag.dets):
            world.teleport_object("red_cube", -2.5, -2.8)
            moved.append(step)
            status["text"] += "   |   CUBE MOVED!"

    run = agent.run(args.goal, on_step=on_step)
    writer.release()
    world.close()
    print(f"{'SUCCESS' if run.success else 'FAILED'} in {run.steps} steps "
          f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
