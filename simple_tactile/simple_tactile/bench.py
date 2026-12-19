"""Kinematic test bench: a robot's real gripper plus mocap test objects posed relative to the tactile pad.

Each world holds one scenario: an object (box, cylinder, sphere, capsule, ellipsoid, hexagonal prism mesh) placed
in the pad frame (u along image columns, v along image rows, w along the outward normal) and pressed in by a given
depth, or parked far away. Only forward kinematics runs (no physics), so the expected contact maps follow from the
geometry alone. Used by the validation gallery and the tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from .sensor import TactileSensor, TactileSensorCfg

PARK = np.array([0.0, 0.0, -5.0])
HEX_R, HEX_H = 0.006, 0.010         # hexagonal prism: circumradius, half-height

# test objects: name -> (MuJoCo type, size)
OBJECTS = {
    "box": ("box", (0.010, 0.006, 0.010)),          # 20 x 12 mm face (local x, y), 20 mm deep along local z
    "plate": ("box", (0.030, 0.030, 0.003)),        # larger than any pad: covers the whole sensor
    "cylinder": ("cylinder", (0.004, 0.030)),       # r = 4 mm, 60 mm long
    "sphere": ("sphere", (0.006,)),
    "capsule": ("capsule", (0.003, 0.010)),
    "ellipsoid": ("ellipsoid", (0.012, 0.005, 0.004)),
    "hexprism": ("mesh", None),
}


def hex_vertices():
    a = np.arange(6) * np.pi / 3
    ring = np.c_[HEX_R * np.cos(a), HEX_R * np.sin(a)]
    return np.r_[np.c_[ring, np.full(6, -HEX_H)], np.c_[ring, np.full(6, HEX_H)]]


def quat_axis_angle(axis, angle_deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    h = np.radians(angle_deg) / 2
    return np.r_[np.cos(h), np.sin(h) * axis]


def quat_mul(a, b):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float))
    return q


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def support(kind, size, R_obj, direction):
    """max over the object of x . direction (object centred at 0, rotation R_obj)."""
    a = R_obj.T @ direction
    if kind == "box":
        return float(np.abs(a) @ np.asarray(size))
    if kind == "sphere":
        return float(size[0])
    if kind == "cylinder":
        r, h = size
        return float(h * abs(a[2]) + r * np.sqrt(max(0.0, 1 - a[2] ** 2)))
    if kind == "capsule":
        r, h = size
        return float(h * abs(a[2]) + r)
    if kind == "ellipsoid":
        return float(np.linalg.norm(np.asarray(size) * a))
    if kind == "mesh":
        return float((hex_vertices() @ a).max())
    raise ValueError(kind)


@dataclass
class Scenario:
    name: str
    obj: str | None = None             # key of OBJECTS, None: nothing near the pad
    u: float = 0.0                     # object centre along the image columns (m, from the pad centre)
    v: float = 0.0                     # along the image rows (towards the palm)
    depth: float = 3e-4                # penetration into the undeformed surface (negative: gap)
    quat: tuple = (1.0, 0.0, 0.0, 0.0)  # object orientation in the pad frame (x_s, y_s, n)
    finger_q: float | None = None      # finger opening per finger (None: half open)
    extra: dict = field(default_factory=dict)


class Bench:
    """Robot gripper + test objects on the GPU, one scenario per world."""

    def __init__(self, robot: str = "franka", cfg: TactileSensorCfg | None = None, nworld: int = 16,
                 device: str = "cuda:0", task: str = "P8"):
        from nist_mjlab.robots import get_robot
        self.robot = get_robot(robot)
        spec = mujoco.MjSpec.from_string(self.robot.build_xml(task))
        spec.add_mesh(name="hexprism", uservert=hex_vertices().ravel().tolist())
        self.mocap = {}
        for k, (name, (kind, size)) in enumerate(OBJECTS.items()):
            b = spec.worldbody.add_body(name=f"test_{name}", mocap=True, pos=PARK + [0.1 * k, 0, 0])
            g = dict(type=getattr(mujoco.mjtGeom, f"mjGEOM_{kind.upper()}"), contype=2, conaffinity=5,
                     rgba=[0.9, 0.5, 0.2, 1])
            if kind == "mesh":
                b.add_geom(meshname="hexprism", **g)
            else:
                b.add_geom(size=list(size) + [0.0] * (3 - len(size)), **g)
            self.mocap[name] = k
        self.mj_model = spec.compile()
        self.mj_model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        self.mj_data = mujoco.MjData(self.mj_model)
        self.nworld, self.device = nworld, device
        wp.init()
        with wp.ScopedDevice(device):
            self.model = mjwarp.put_model(self.mj_model)
            self.data = mjwarp.put_data(self.mj_model, self.mj_data, nworld=nworld)
        self.cfg = cfg or TactileSensorCfg()
        self.sensor = TactileSensor(self.cfg, self.mj_model, self.model, self.data, device=device)
        m = self.mj_model
        jid = lambda n: m.joint(n).id if n in [m.joint(i).name for i in range(m.njnt)] else None
        self.finger_qadr = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
        self.qpos = wp.to_torch(self.data.qpos)
        self.mocap_pos, self.mocap_quat = wp.to_torch(self.data.mocap_pos), wp.to_torch(self.data.mocap_quat)

    # ------------------------------------------------------------------------------------------ placement
    def pad_world(self, finger_q):
        """World pose (origin, rotation columns x_s, y_s, n) of the pad frame for a finger opening."""
        m, d = self.mj_model, self.mj_data
        d.qpos[:] = m.qpos0
        d.qpos[self.finger_qadr] = finger_q
        mujoco.mj_kinematics(m, d)
        pad = self.sensor.pad
        Rb = d.xmat[pad.body_id].reshape(3, 3)
        return d.xpos[pad.body_id] + Rb @ pad.center, Rb @ pad.rot

    def taxel_rays(self, finger_q):
        """World-frame ray origins (rows*cols, 3), outward normal (3,) and segment length of every taxel."""
        m, d = self.mj_model, self.mj_data
        d.qpos[:] = m.qpos0
        d.qpos[self.finger_qadr] = finger_q
        mujoco.mj_kinematics(m, d)
        s = self.sensor
        Rb, pb = d.xmat[s.pad.body_id].reshape(3, 3), d.xpos[s.pad.body_id]
        n = Rb @ s.pad.normal
        return pb + (s.taxel_pos - s.cfg.start_depth * s.pad.normal) @ Rb.T, n, s.seg

    def object_pose(self, sc: Scenario, finger_q):
        o, R = self.pad_world(finger_q)
        kind, size = OBJECTS[sc.obj]
        Rl = quat_to_mat(sc.quat)                         # object in the pad frame
        w = support(kind, size, Rl, np.array([0.0, 0.0, -1.0])) - sc.depth
        pos = o + R @ np.array([sc.u, sc.v, w])
        Rw = R @ Rl
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rw.ravel())
        return pos, q

    def run(self, scenarios: list[Scenario]) -> torch.Tensor:
        """Pose every world, run kinematics, cast; returns (len(scenarios), 1, rows, cols) on the device."""
        assert len(scenarios) <= self.nworld
        m = self.mj_model
        qpos = np.tile(m.qpos0, (self.nworld, 1))
        mpos = np.tile(PARK, (self.nworld, m.nmocap, 1)) + np.arange(m.nmocap)[None, :, None] * [0.1, 0, 0]
        mquat = np.tile([1.0, 0, 0, 0], (self.nworld, m.nmocap, 1))
        for i, sc in enumerate(scenarios):
            fq = 0.5 * self.robot.finger_open if sc.finger_q is None else sc.finger_q
            qpos[i, self.finger_qadr] = fq
            if sc.obj is not None:
                k = self.mocap[sc.obj]
                mpos[i, k], mquat[i, k] = self.object_pose(sc, fq)
        self.qpos.copy_(torch.as_tensor(qpos, dtype=self.qpos.dtype))
        self.mocap_pos.copy_(torch.as_tensor(mpos, dtype=self.mocap_pos.dtype))
        self.mocap_quat.copy_(torch.as_tensor(mquat, dtype=self.mocap_quat.dtype))
        img = self.sensor.cast(kinematics=True)
        return img[:len(scenarios)].clone()
