"""Planners: goal + world state -> ONE next action as a dict.

Three interchangeable backends:
  RulePlanner — deterministic scan/approach logic, no LLM. Offline baseline
                for development, CI, and the Phase 5 eval comparison.
  LLMPlanner  — Gemini (free API tier) or Ollama (local), same prompt and
                JSON contract for both.

The action contract (what plan() must return):
  {"action": "rotate", "degrees": -180..180}
  {"action": "move_to_object", "label": "<visible label>", "standoff": 0.5}
  {"action": "move_to", "x": -3.5..3.5, "y": -3.5..3.5}
  {"action": "explore"}
  {"action": "done", "success": true|false, "summary": "..."}
"""

import json
import os
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv():
    """Load KEY=VALUE lines from <repo>/.env into os.environ (no override)."""
    env = _ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

SYSTEM_PROMPT = """\
You control a small wheeled robot in an 8x8 meter walled room (world \
coordinates -4..4 on both axes). You receive the robot's state and what its \
forward camera sees RIGHT NOW. The camera only covers a ~58 degree cone in \
front of the robot. Decide exactly ONE next action.

Reply with EXACTLY one JSON object and nothing else. Available actions:
{"action":"rotate","degrees":D}  turn in place, D in -180..180, positive = left
{"action":"move_to_object","label":"L","standoff":S}  drive toward a CURRENTLY \
VISIBLE object with label L, stopping S meters short (default 0.5)
{"action":"move_to","x":X,"y":Y}  drive to world coordinates, each in -3.5..3.5
{"action":"explore"}  turn a random amount and drive to somewhere new
{"action":"done","success":B,"summary":"one short sentence"}

Rules:
- If the target object is not in the visible list, scan: rotate in +55 degree \
steps until you have covered a full circle; only then explore and scan again.
- move_to_object only accepts labels from the CURRENT visible list.
- "X at 2.3m bearing -12" means X is 2.3 meters away, 12 degrees to the right.
- If an action result says "blocked", you stopped in front of an obstacle: \
rotate away or approach from a different direction; if you were already close \
to the target object, you may be done.
- Declare {"action":"done","success":true} only when the goal is clearly \
achieved (for a go-to goal: target visible at under ~0.9m).
- You have a limited step budget shown in the state; be efficient.
"""


def parse_action(text):
    """Extract and validate the action JSON from a model reply."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in reply")
    act = json.loads(m.group(0))
    name = act.get("action")
    if name == "rotate":
        act["degrees"] = max(-180.0, min(180.0, float(act["degrees"])))
    elif name == "move_to_object":
        if not act.get("label"):
            raise ValueError("move_to_object needs a label")
        act["standoff"] = max(0.3, min(1.5, float(act.get("standoff", 0.5))))
    elif name == "move_to":
        act["x"] = max(-3.5, min(3.5, float(act["x"])))
        act["y"] = max(-3.5, min(3.5, float(act["y"])))
    elif name == "explore":
        pass
    elif name == "done":
        act["success"] = bool(act.get("success"))
        act.setdefault("summary", "")
    else:
        raise ValueError(f"unknown action {name!r}")
    return act


class RulePlanner:
    """No-LLM baseline: scan in place, approach when seen, done when close.

    Understands goals of the form "find/go to the <color> <thing>" by
    extracting the color word — enough for the benchmark tasks.
    """

    COLORS = ("red", "blue", "green", "yellow")
    name = "rule"

    def __init__(self):
        self._scans = 0
        self._side = 1

    def plan(self, goal, state):
        import math
        target_color = next((c for c in self.COLORS if c in goal.lower()), None)
        dets = state["detections"]
        target = next((d for d in dets if d.color == target_color), None)

        if target is not None and target.distance_m < 0.9:
            return {"action": "done", "success": True,
                    "summary": f"{target.label} reached at {target.distance_m:.1f}m"}
        if "blocked" in state.get("last", ""):
            # Something is in the way: sidestep ~75° off-heading, alternating
            # sides each consecutive block, then re-approach from there.
            x, y, yaw = state["pose"]
            th = yaw + self._side * math.radians(75)
            self._side *= -1
            return {"action": "move_to",
                    "x": max(-3.4, min(3.4, x + 1.2 * math.cos(th))),
                    "y": max(-3.4, min(3.4, y + 1.2 * math.sin(th)))}
        if target is not None:
            self._scans = 0
            return {"action": "move_to_object", "label": target.label,
                    "standoff": 0.5}
        if self._scans < 7:                 # 7 x 55° ≈ full circle
            self._scans += 1
            return {"action": "rotate", "degrees": 55}
        self._scans = 0
        return {"action": "explore"}


class LLMPlanner:
    """Gemini or Ollama behind the same prompt + JSON contract."""

    def __init__(self, backend="gemini", model=None):
        self.name = backend
        if backend == "gemini":
            from google import genai  # pip install google-genai
            _load_dotenv()
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise SystemExit(
                    "GEMINI_API_KEY is not set. Get a free key at "
                    "https://aistudio.google.com/apikey and `export GEMINI_API_KEY=...`")
            self._client = genai.Client()
            self.model = model or "gemini-2.5-flash"
        elif backend == "ollama":
            self.model = model or "qwen3:4b"
        else:
            raise ValueError(f"unknown backend {backend!r}")

    def plan(self, goal, state):
        prompt = f"GOAL: {goal}\n\nSTATE:\n{state['text']}"
        reply = self._ask(prompt)
        try:
            return parse_action(reply)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            # One retry with the error fed back — handles chatty/invalid replies.
            reply = self._ask(f"{prompt}\n\nYour previous reply was invalid "
                              f"({e}). Reply with ONE valid JSON action only.")
            return parse_action(reply)

    def _ask(self, prompt):
        if self.name == "gemini":
            resp = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"system_instruction": SYSTEM_PROMPT,
                        "response_mime_type": "application/json"})
            return resp.text
        import requests
        r = requests.post("http://localhost:11434/api/chat", timeout=120, json={
            "model": self.model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["message"]["content"]
