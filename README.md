# AetherBot — Language-Commanded Robot in Simulation

Type a sentence. Watch a robot perceive, plan, and act.

```
"Find the red cube, avoid the obstacle, bring it to the loading zone"
        ↓
Vision (SAM-family segmentation) → LLM planner → motion control → MuJoCo physics
```

An embodied-AI stack built from scratch: a mobile robot in a physics simulator,
driven by a perceive–plan–act loop — camera frames go through a segmentation
model, an LLM planner decides the next action as structured JSON, and a
differential-drive controller executes it. No ROS, no cloud, no hardware —
one Python loop, zero cost.

## Why simulation?

Sim-first is how the robotics industry actually works: build and validate the
full autonomy stack in physics simulation, transfer to hardware last. The AI
stack can't tell the difference — it receives camera images and emits motor
commands either way.

## Architecture

| Layer | Role | Tech |
|---|---|---|
| Demo | Videos + live writeup | Portfolio site (Next.js) |
| Agent / Planner | Goal → next action, replans on failure | Gemini (free tier) / Ollama local |
| Perception | Camera frames → labeled scene objects | FastSAM / MobileSAM + OpenCV |
| Control | "Go to (x, y)" → wheel velocities | Python + NumPy (differential drive) |
| Simulation | Physics world, robot body, virtual cameras | MuJoCo + mujoco_menagerie |

The loop: **sim renders frame → perception describes scene → planner picks
action → controller executes → repeat.**

## Status

🚧 Phase 2 done — the rover sees: FastSAM segments the onboard camera,
objects get color/shape labels and bearing/distance from monocular
ground-plane geometry (~55ms/frame on CPU). Next: Phase 3 (motion control).
See [ROADMAP.md](ROADMAP.md) for the full plan.

```bash
# drive with live perception overlay (labels, distance, bearing)
.venv/bin/python scripts/perceive_live.py

# plain driving, no AI
.venv/bin/python scripts/teleop.py        # W/S A/D, SPACE stop, Q quit

# inspect the world in the 3D viewer
.venv/bin/python -m mujoco.viewer --mjcf=assets/world.xml
```

## Project layout

```
aetherbot/          the package
  sim.py            World: step physics, drive, render cameras, poses
  perception.py     Perceiver: FastSAM -> labeled Detections with bearing/distance
assets/world.xml    room, objects, and the rover (MJCF)
scripts/            runnable entry points (teleop, perceive_live, checks)
weights/            model weights (auto-downloaded, gitignored)
```

## Stack & cost

- MuJoCo, mujoco_menagerie, OpenCV, NumPy, FastSAM — open source, $0
- Gemini API free tier (planning) + Ollama (local dev) — $0
- Runs on a laptop, no GPU required

## Author

**Jaydip Palsana** — robotics & computer vision engineer.
[GitHub](https://github.com/Jpalsana07) · [LinkedIn](https://www.linkedin.com/in/jaydip-palsana-a01b33115)
