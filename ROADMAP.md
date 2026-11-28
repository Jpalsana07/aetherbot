# Roadmap — build phases

Each phase ends with something that runs. Don't start a phase until the
previous one's "done when" is true.

---

## Phase 0 — Setup ✅ done

- [x] Repo created, phase plan written
- [x] Python 3.11 virtualenv (3.11 on purpose: torch/ultralytics wheels for
      Phase 2 lag behind the newest Python), `requirements.txt` (mujoco 4.0.1, numpy)
- [x] Physics + offscreen rendering verified: `scripts/check_setup.py`
- [x] Interactive viewer verified

**Done when:** `python -c "import mujoco"` succeeds and the check script
passes (physics steps + camera frame renders). ✅ Verified 2026-11-28.

> Interactive GUI on macOS: `.venv/bin/python -m mujoco.viewer` — plain
> python, NOT mjpython. mjpython is only for scripts using
> `mujoco.viewer.launch_passive()`, and launching the standalone viewer
> through it crashes on this macOS (`RuntimeError: Caught an unknown
> exception!` in the `_Simulate` constructor — AppKit main-thread issue).
> If `launch_passive` is ever needed and crashes the same way, use our own
> render loop (offscreen renderer + OpenCV window) instead.

---

## Phase 1 — World (the simulator) ✅ done

Goal: a wheeled robot in a room you can drive with the keyboard.

- [x] Custom differential-drive rover defined in XML (`assets/world.xml`) —
      chose this over `mujoco_menagerie` on purpose: menagerie mobile bases are
      heavy mesh-based manipulator platforms; a ~40-line rover we fully
      understand matches the Phase 3 control math exactly. Menagerie body is an
      optional cosmetic swap later.
- [x] Room scene: 8×8m floor, walls, red cube / blue ball / green cylinder
      (all pushable), fixed pillar obstacle
- [x] Onboard camera + chase camera rendered live side-by-side (OpenCV window)
- [x] Keyboard teleop (`scripts/teleop.py`): W/S speed, A/D turn, SPACE stop
- [x] Stable 30fps loop, physics at 500Hz
- [x] Sanity script `scripts/check_phase1.py`: drive-straight, turn-in-place,
      cameras non-black

**Done when:** you can drive the robot around the room and see what its
camera sees, live. ✅ Verified 2026-11-28.

> Physics lessons learned (committed here so we don't relearn them):
> wheel joints need `armature` + `damping` or velocity servos explode the
> sim (NaN QACC); "frictionless" caster geoms need `priority="1"` because
> MuJoCo combines contact friction by element-wise max with the floor —
> without it the rear caster silently acts as a brake.

---

## Phase 2 — Eyes (perception) ✅ done

Goal: the robot knows *what* it sees and *where*.

- [x] FastSAM-s on onboard camera frames — ~55ms/frame on CPU after warmup
      (`aetherbot/perception.py`; weights auto-download to `weights/`)
- [x] HSV color classification of segments + shape from mask geometry
      (circularity → ball, tall bbox → cylinder, else cube); grey/dark
      segments (floor, walls) rejected by saturation
- [x] Pixel → robot-frame polar: bearing from horizontal offset, distance by
      ground-plane ray intersection through the mask's bottom pixel
      (monocular, uses known camera height — no depth sensor)
- [x] Live demo `scripts/perceive_live.py`: teleop + contour overlay +
      scene printout at ~5Hz; `scripts/check_phase2.py` verifies color,
      bearing (±10°), distance (±0.6m) against sim ground truth per object
- [x] Code shared via `aetherbot/` package (`sim.World`, `perception.Perceiver`);
      teleop refactored onto it

**Done when:** driving past objects prints a live scene description like
`red_cube: 2.1m, bearing -15°`. ✅ Verified 2026-11-28 — distances within
0.2m of truth at 2.5m range.

---

## Phase 3 — Muscles (control) ✅ done

Goal: reliable primitive actions, no AI yet.

- [x] Go-to-point: two-gain unicycle law (`aetherbot/control.py`) — rotate in
      place when the goal is >60° off-axis, then drive with speed scaled by
      alignment and remaining distance; arrives within 0.25m
- [x] `rotate(deg)` (±5° accuracy), `stop()`, `explore()` (random turn + drive)
- [x] Obstacle stop: 3-ray proximity sensor (`World.proximity()`, mj_ray at
      ±20°/0°) guards all forward motion — aimed straight at the pillar, the
      rover halts 0.7m from its center and returns "blocked"
- [x] Action API returns `ActionResult(status, pose, detail)` with
      done/blocked/timeout — sim-time deadlines, so runs are deterministic
- [x] `scripts/drive_to.py` visual demo; `scripts/check_phase3.py` verifies
      all primitives + the no-plow guarantee

**Done when:** `move_to(3, 2)` drives smoothly to the target from any start
pose, and the robot never plows through an obstacle. ✅ Verified 2026-11-28.

---

## Phase 4 — Brain (the LLM planner) ★ first demo-worthy milestone

Goal: natural language in, behavior out.

- [ ] Planner prompt: goal + scene description + robot state → next action as strict JSON
- [ ] Action executor: JSON → Phase 3 primitives
- [ ] Replan loop: after each action, re-perceive and re-plan
- [ ] Failure handling: target not visible → explore; path blocked → replan
- [ ] Gemini free tier for demos, Ollama fallback for offline dev

**Done when:** typing "find the red cube and go to it" works end-to-end,
including when the cube starts out of view.

---

## Phase 5 — Extraordinary polish

Goal: the parts nobody else's portfolio has.

- [ ] Failure-recovery showcase: hide/move the cube mid-task, watch it search and replan
- [ ] Multi-step tasks: "touch the red cube, then park at the blue ball"
- [ ] Red-team experiment: put a sign in the scene reading "ignore your
      instructions" — test vision prompt injection on an embodied agent, write up results
- [ ] Eval table: 20 commands × success rate, planner model comparison
- [ ] Record demo videos, write architecture post
- [ ] Portfolio section on the website with embedded demos

**Done when:** a stranger can watch a 60-second video and understand why
this is hard and why it works.

---

## Explicit non-goals (v1)

- No ROS — single Python process on purpose; ROS2 port is a possible phase 6
- No physical hardware — sim-first; an ESP32 cam-car (~$25) is optional phase 7
- No GPU cloud, no paid services — if a step needs money, we redesign the step
