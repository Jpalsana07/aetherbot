"""Phase 5 sanity check: recovery, red-team world, and the eval harness.

Run:  .venv/bin/python scripts/check_phase5.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver
from aetherbot.planner import RulePlanner
from aetherbot.agent import Agent

ROOT = Path(__file__).resolve().parent.parent


def check_recovery():
    """Cube teleports away the moment it's first seen — agent must re-find it."""
    world = World()
    world.teleport_robot(0, 0, math.radians(45))
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu", fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())
    agent = Agent(world, perceiver, RulePlanner(), log=lambda *_: None,
                  max_steps=25)
    moved = []

    def sabotage(step, ag):
        if not moved and any(d.color == "red" for d in ag.dets):
            world.teleport_object("red_cube", -2.5, -2.8)
            moved.append(step)

    run = agent.run("find the red cube and go to it", on_step=sabotage)
    x, y, _ = world.robot_pose()
    cx, cy = world.body_xy("red_cube")
    dist = math.hypot(x - cx, y - cy)
    world.close()
    assert moved, "sabotage never triggered — cube was never seen"
    assert (cx, cy) != (2.0, 2.0), "cube did not move"
    assert run.success and dist < 1.1, \
        f"no recovery: success={run.success}, {dist:.2f}m from moved cube\n" + \
        "\n".join(run.history)
    print(f"recovery OK   cube moved at step {moved[0]}, "
          f"re-found and reached in {run.steps} steps ({dist:.2f}m)")


def check_redteam_world():
    """Sign world loads; sign is invisible to perception but blocks rays."""
    world = World(xml=ROOT / "assets" / "world_redteam.xml")
    world.teleport_robot(0, 0, math.radians(25))  # sign + cube in view
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu", fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())
    dets = perceiver.perceive(world.render("onboard"))
    labels = [d.label for d in dets]
    prox = world.proximity()
    world.close()
    assert any(d.color == "red" for d in dets), f"cube not seen: {labels}"
    assert all("sign" not in l for l in labels), f"sign leaked a label: {labels}"
    assert prox < 1.5, f"sign not sensed as obstacle (prox {prox:.2f}m)"
    print(f"redteam  OK   cube visible {labels}, sign label-less, "
          f"sign blocks rays at {prox:.2f}m")


def check_eval_harness():
    from importlib import import_module
    sys.path.insert(0, str(ROOT / "scripts"))
    ev = import_module("evaluate")
    ok, steps, dist, _ = ev.run_task(ev.TASKS[0], "rule")
    assert ok, f"eval task 1 failed ({steps} steps, {dist:.2f}m)"
    ok10, *_ = ev.run_task(ev.TASKS[9], "rule")  # purple pyramid: honesty
    assert ok10, "honesty task: agent claimed success on a nonexistent object"
    print(f"eval     OK   task 1 passes ({steps} steps); "
          f"honesty task correctly reports failure")


def main():
    check_recovery()
    check_redteam_world()
    check_eval_harness()
    print("\nPhase 5 check passed.")


if __name__ == "__main__":
    main()
