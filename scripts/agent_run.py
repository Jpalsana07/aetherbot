"""Phase 4: give the robot a goal in plain language and watch it work.

Run:
  .venv/bin/python scripts/agent_run.py "find the red cube and go to it"
  .venv/bin/python scripts/agent_run.py "go to the blue ball" --planner gemini
  .venv/bin/python scripts/agent_run.py "go to the green cylinder" --planner ollama --no-gui

Planners: rule (default, no LLM needed) | gemini (needs GEMINI_API_KEY) |
ollama (needs local ollama serve).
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
from aetherbot.planner import RulePlanner, LLMPlanner
from aetherbot.agent import Agent
from aetherbot.control import CONTROL_DT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goal")
    ap.add_argument("--planner", default="rule",
                    choices=("rule", "gemini", "ollama"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu", help="perception device: cpu/mps")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--yaw", type=float, default=180.0,
                    help="start heading in degrees (default 180: facing away "
                         "from the red cube, so the agent must search)")
    args = ap.parse_args()

    world = World()
    world.teleport_robot(0, 0, np.radians(args.yaw))
    world.step(seconds=0.3)
    perceiver = Perceiver(device=args.device,
                          fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())

    on_tick = None
    if not args.no_gui:
        def on_tick(w):
            views = [w.render(cam) for cam in ("onboard", "chase")]
            frame = np.hstack(views)[:, :, ::-1].copy()
            cv2.putText(frame, f"goal: {args.goal}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imshow("AetherBot agent", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                raise KeyboardInterrupt
            time.sleep(CONTROL_DT * 0.5)

    planner = RulePlanner() if args.planner == "rule" else \
        LLMPlanner(backend=args.planner, model=args.model)
    agent = Agent(world, perceiver, planner, on_tick=on_tick)

    try:
        run = agent.run(args.goal)
        print(f"\n=== {'SUCCESS' if run.success else 'FAILED'} "
              f"in {run.steps} steps: {run.summary}")
    except KeyboardInterrupt:
        print("\naborted")
    world.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
