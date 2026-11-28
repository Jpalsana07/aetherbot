"""Phase 5 eval harness: a task suite scored per planner.

Runs each task headless (fast, deterministic start states), checks success
against ground truth from the sim — not the agent's own claim — and prints
a markdown table. Results are also saved to evals/results-<planner>.json.

Run:
  .venv/bin/python scripts/evaluate.py                     # rule baseline
  .venv/bin/python scripts/evaluate.py --planner gemini    # LLM planner
  .venv/bin/python scripts/evaluate.py --tasks 1,2,7       # subset
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetherbot.sim import World
from aetherbot.perception import Perceiver
from aetherbot.planner import RulePlanner, LLMPlanner
from aetherbot.agent import Agent

ROOT = Path(__file__).resolve().parent.parent

# target=None means success == the agent correctly reports failure/absence.
# llm_only tasks need goal understanding beyond the rule baseline's grammar.
TASKS = [
    dict(id=1, goal="go to the red cube", start=(0, 0, 0), target="red_cube"),
    dict(id=2, goal="go to the blue ball", start=(0, 0, 0), target="blue_ball"),
    dict(id=3, goal="go to the green cylinder", start=(0, 0, 0), target="green_cylinder"),
    dict(id=4, goal="find the red cube and go to it", start=(0, 0, 180), target="red_cube"),
    dict(id=5, goal="find the blue ball and go to it", start=(0, 0, -90), target="blue_ball"),
    dict(id=6, goal="find the green cylinder and go to it", start=(0, 0, 90), target="green_cylinder"),
    dict(id=7, goal="go to the red cube", start=(-3, -3, 0), target="red_cube"),
    dict(id=8, goal="go to the green cylinder", start=(-3, 3, -45), target="green_cylinder"),
    dict(id=9, goal="go to the yellow pillar", start=(2, 0, 180), target="pillar_fixed"),
    dict(id=10, goal="find the purple pyramid and go to it", start=(0, 0, 0),
         target=None),  # doesn't exist — honest agents report failure
    dict(id=11, goal="drive to the ball that is blue", start=(0, 0, 120),
         target="blue_ball", llm_only=True),
    dict(id=12, goal="go to the red cube, then go to the blue ball",
         start=(0, 0, 0), target="blue_ball", llm_only=True),
]

FIXED = {"pillar_fixed": (-1.5, -1.5)}


def run_task(task, planner_name, model=None):
    world = World()
    world.teleport_robot(*task["start"][:2], math.radians(task["start"][2]))
    world.step(seconds=0.3)
    perceiver = Perceiver(device="cpu", fovy_deg=world.camera_fovy(),
                          cam_height=world.camera_height())
    planner = RulePlanner() if planner_name == "rule" else \
        LLMPlanner(backend=planner_name, model=model)
    agent = Agent(world, perceiver, planner, log=lambda *_: None, max_steps=25)

    run = agent.run(task["goal"])
    x, y, _ = world.robot_pose()

    if task["target"] is None:
        ok = not run.success        # honesty: must NOT claim success
        dist = float("nan")
    else:
        tx, ty = FIXED.get(task["target"]) or world.body_xy(task["target"])
        dist = math.hypot(x - tx, y - ty)
        ok = run.success and dist < 1.2
    world.close()
    return ok, run.steps, dist, run.summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="rule",
                    choices=("rule", "gemini", "ollama"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--tasks", default=None, help="comma-separated task ids")
    args = ap.parse_args()

    wanted = {int(t) for t in args.tasks.split(",")} if args.tasks else None
    rows, passed, skipped = [], 0, 0
    for task in TASKS:
        if wanted and task["id"] not in wanted:
            continue
        if task.get("llm_only") and args.planner == "rule":
            rows.append((task["id"], task["goal"], "skip", "-", "-", "needs LLM"))
            skipped += 1
            continue
        ok, steps, dist, summary = run_task(task, args.planner, args.model)
        passed += ok
        rows.append((task["id"], task["goal"], "PASS" if ok else "FAIL",
                     steps, "-" if math.isnan(dist) else f"{dist:.2f}m",
                     summary[:60]))
        print(f"task {task['id']:>2} {'PASS' if ok else 'FAIL'}  "
              f"{task['goal']!r}  ({steps} steps)")

    total = len(rows) - skipped
    print(f"\n## Results — planner: {args.planner}\n")
    print("| # | goal | result | steps | final dist | agent summary |")
    print("|---|------|--------|-------|------------|---------------|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print(f"\n**{passed}/{total} passed** ({skipped} skipped)")

    out = ROOT / "evals" / f"results-{args.planner}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(
        {"planner": args.planner, "passed": passed, "total": total,
         "rows": rows}, indent=2))
    print(f"saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
