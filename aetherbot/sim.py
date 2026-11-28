"""Thin wrapper around the MuJoCo world: drive, step physics, render cameras."""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORLD_XML = ROOT / "assets" / "world.xml"

# Must match the rover geometry in assets/world.xml.
WHEEL_RADIUS = 0.05
HALF_TRACK = 0.15
SPAWN_Z = 0.052


class World:
    def __init__(self, cam_width=480, cam_height=360):
        self.model = mujoco.MjModel.from_xml_path(str(WORLD_XML))
        self.data = mujoco.MjData(self.model)
        self._left = self.model.actuator("left").id
        self._right = self.model.actuator("right").id
        self._renderer = mujoco.Renderer(self.model, height=cam_height, width=cam_width)
        self._qadr = self.model.jnt_qposadr[self.model.body("robot").jntadr[0]]
        mujoco.mj_forward(self.model, self.data)

    @property
    def timestep(self):
        return self.model.opt.timestep

    def set_velocity(self, v, w):
        """Command body velocity: v m/s forward, w rad/s CCW."""
        self.data.ctrl[self._left] = (v - w * HALF_TRACK) / WHEEL_RADIUS
        self.data.ctrl[self._right] = (v + w * HALF_TRACK) / WHEEL_RADIUS

    def step(self, seconds=None, steps=None):
        n = steps if steps is not None else max(1, round(seconds / self.timestep))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def render(self, camera="onboard"):
        """RGB uint8 frame from a named camera."""
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def robot_pose(self):
        """(x, y, yaw) of the rover in world frame."""
        x, y = self.data.body("robot").xpos[:2]
        w, qx, qy, qz = self.data.body("robot").xquat
        yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return float(x), float(y), float(yaw)

    def teleport_robot(self, x, y, yaw):
        """Place the rover (tests/setup only — real control drives there)."""
        q = self.data.qpos
        q[self._qadr:self._qadr + 3] = [x, y, SPAWN_Z]
        q[self._qadr + 3:self._qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def camera_height(self, camera="onboard"):
        return float(self.data.cam(camera).xpos[2])

    def camera_fovy(self, camera="onboard"):
        return float(self.model.cam(camera).fovy[0])

    def close(self):
        self._renderer.close()
