"""Phase 4 sanity check: the full agent loop works end-to-end.

The rover starts facing AWAY from the red cube (cube out of view), so the
agent must scan, find it, approach it, and declare success — perception,
planning, and control all working together. Uses the deterministic rule
planner, so no API key is needed; agent_run.py --planner gemini|ollama
exercises the LLM path with the identical loop.

Run:  .venv/bin/python scripts/check_phase4.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver
from aetherbot.planner import RulePlanner, parse_action
from aetherbot.agent import Agent

RED_CUBE = (2.0, 2.0)


def check_parse_action():
    ok = parse_action('{"action":"rotate","degrees":400}')
    assert ok["degrees"] == 180, "rotate not clamped"
    ok = parse_action('Sure! Here is my plan:\n{"action":"explore"}')
    assert ok["action"] == "explore", "JSON not extracted from prose"
    for bad in ('{"action":"fly"}', 'no json here',
                '{"action":"move_to_object"}'):
        try:
            parse_action(bad)
            raise AssertionError(f"accepted invalid action: {bad}")
        except (ValueError, KeyError):
            pass
    print("parse    OK   clamping, prose-wrapped JSON, invalid rejection")


def check_agent_e2e():
    world = World()
    world.teleport_robot(0, 0, math.pi)  # facing away from the red cube
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu",
                          fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())
    agent = Agent(world, perceiver, RulePlanner(),
                  log=lambda *_: None, max_steps=20)

    run = agent.run("find the red cube and go to it")
    x, y, _ = world.robot_pose()
    dist = math.hypot(x - RED_CUBE[0], y - RED_CUBE[1])
    world.close()

    assert run.success, f"agent did not succeed: {run.summary}\n" + \
        "\n".join(run.history)
    assert dist < 1.1, f"agent declared success but is {dist:.2f}m from cube"
    print(f"agent    OK   success in {run.steps} steps, "
          f"final distance to cube {dist:.2f}m")
    print(f"             summary: {run.summary}")
    for i, h in enumerate(run.history, 1):
        print(f"             {i}. {h}")


def main():
    check_parse_action()
    check_agent_e2e()
    print("\nPhase 4 check passed.")


if __name__ == "__main__":
    main()
