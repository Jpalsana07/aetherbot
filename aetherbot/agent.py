"""The agent loop: perceive -> plan -> act -> repeat until done.

Each step: render the onboard camera, run perception, build a text state
(pose, proximity, visible objects, action history), ask the planner for ONE
action, execute it with the Controller, and feed the result back into the
next step's state. The planner never sees pixels — only perception's words —
and never moves motors — only the guarded action API.
"""

import math
from dataclasses import dataclass, field

from aetherbot.control import Controller
from aetherbot.planner import parse_action


@dataclass
class AgentRun:
    goal: str
    success: bool
    summary: str
    steps: int
    history: list = field(default_factory=list)


class Agent:
    def __init__(self, world, perceiver, planner, on_tick=None,
                 max_steps=20, log=print):
        self.world = world
        self.perceiver = perceiver
        self.planner = planner
        self.ctrl = Controller(world, on_tick=on_tick)
        self.max_steps = max_steps
        self.log = log
        self.dets = []

    # -- state ---------------------------------------------------------------

    def _perceive(self):
        self.dets = self.perceiver.perceive(self.world.render("onboard"))
        return self.dets

    def _state(self, history, steps_left):
        x, y, yaw = self.world.robot_pose()
        seen = "; ".join(str(d) for d in self.dets) or "nothing notable"
        lines = [
            f"pose: x={x:+.2f} y={y:+.2f} heading={math.degrees(yaw):+.0f} deg",
            f"nearest obstacle ahead: {self.world.proximity():.2f}m",
            f"visible now: {seen}",
            f"steps left: {steps_left}",
        ]
        if history:
            lines.append("previous actions:")
            lines += [f"  {i + 1}. {h}" for i, h in enumerate(history[-6:])]
        return {"text": "\n".join(lines), "detections": self.dets,
                "pose": (x, y, yaw), "last": history[-1] if history else ""}

    # -- executor ------------------------------------------------------------

    def _execute(self, act):
        name = act["action"]
        if name == "rotate":
            return self.ctrl.rotate(act["degrees"])
        if name == "move_to":
            return self.ctrl.move_to(act["x"], act["y"])
        if name == "explore":
            return self.ctrl.explore()
        if name == "move_to_object":
            det = next((d for d in self.dets if d.label == act["label"]), None) \
               or next((d for d in self.dets if d.color in act["label"]), None)
            if det is None:
                return f"failed: '{act['label']}' is not in the visible list"
            x, y, yaw = self.world.robot_pose()
            b = yaw + math.radians(det.bearing_deg)
            # Object position: camera sits 0.18m ahead of the robot center.
            ox = x + (0.18 + det.distance_m) * math.cos(b)
            oy = y + (0.18 + det.distance_m) * math.sin(b)
            gap = max(det.distance_m - act["standoff"], 0.0)
            tx = x + (0.18 + gap) * math.cos(b)
            ty = y + (0.18 + gap) * math.sin(b)
            r = self.ctrl.move_to(max(-3.5, min(3.5, tx)),
                                  max(-3.5, min(3.5, ty)))
            if r.status == "blocked":
                rx, ry, _ = self.world.robot_pose()
                if math.hypot(ox - rx, oy - ry) < 1.0:
                    return f"done (stopped right in front of {det.label})"
            return r
        raise ValueError(name)

    # -- the loop ------------------------------------------------------------

    def run(self, goal, on_step=None):
        """on_step(step, agent) runs after each perceive — used by demos and
        tests to interfere with the world mid-task (e.g. move the target)."""
        history = []
        for step in range(1, self.max_steps + 1):
            self._perceive()
            if on_step is not None:
                on_step(step, self)
            state = self._state(history, self.max_steps - step + 1)
            self.log(f"\n--- step {step}/{self.max_steps} "
                     f"[planner: {self.planner.name}]\n{state['text']}")

            try:
                act = parse_action_or_pass(self.planner.plan(goal, state))
            except Exception as e:  # planner misbehaved; tell it next round
                history.append(f"invalid plan ({e})")
                self.log(f"planner error: {e}")
                continue

            self.log(f"action: {act}")
            if act["action"] == "done":
                return AgentRun(goal, act["success"], act["summary"],
                                step, history)

            result = self._execute(act)
            record = f"{_describe(act)} -> {result}"
            history.append(record)
            self.log(f"result: {result}")

        return AgentRun(goal, False, "step budget exhausted",
                        self.max_steps, history)


def parse_action_or_pass(act):
    """RulePlanner returns dicts already; LLMPlanner validates internally.
    Re-validate here so a buggy custom planner can't crash the executor."""
    return act if isinstance(act, dict) and "action" in act else parse_action(str(act))


def _describe(act):
    name = act["action"]
    args = {k: v for k, v in act.items() if k != "action"}
    return f"{name} {args}" if args else name
