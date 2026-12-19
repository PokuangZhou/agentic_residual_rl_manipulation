"""Learner-side pieces that depend on the robot: gripper point cloud, the rollout's action-rate term, policy loading.

The Franka uses the original objects unchanged (PointTables, Trainer.collect, TorchPolicy). For another robot:
  * RobotPointTables: the gripper points are sampled on that robot's finger collision geoms (the original samples the
    Franka's left finger and mirrors it), in the TCP frame at zero opening; as in the original, the left finger
    points move along +y_tcp with the first finger coordinate and the right finger points along -y_tcp with the second.
  * collect: Trainer.collect with its two Franka index expressions bound to the robot: the previous arm action in
    the newest proprio frame (columns 22:29 of 30 for the Franka) and the arm part of the action (act[:, :7]).
  * RobotTorchPolicy: TorchPolicy with the robot's point tables and network dimensions.
"""
from __future__ import annotations

import inspect
import textwrap

import mujoco
import numpy as np
import torch

import assembly_policy.train as _train
from assembly_policy.evaluate import TorchPolicy
from assembly_policy.rl.nets import ActorCritic
from assembly_policy.rl.obs import PointTables, _box_surface, sample_surface
from assembly_policy.sim.env import HISTORY
from assembly_policy.sim.robot import quat_to_mat

from . import RobotSpec, get_robot


# ------------------------------------------------------------------------------------------------ gripper points
def gripper_points(robot: RobotSpec, n_per_finger: int, seed=0):
    """(left, right): n_per_finger points on each finger's collision geoms, in the TCP frame at zero opening."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(robot.build_xml("R16"))
    d = mujoco.MjData(m)
    d.qpos[:robot.arm_dof] = robot.home_q
    mujoco.mj_kinematics(m, d)
    tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    Rt, pt = d.site_xmat[tcp].reshape(3, 3), d.site_xpos[tcp]
    out = []
    for name in ("left_finger", "right_finger"):
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        pts = []
        for g in [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_contype[g]]:
            R = quat_to_mat(m.geom_quat[g]); p0 = m.geom_pos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
                local = sample_surface(m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn], 4 * n_per_finger, rng)
            else:
                local = _box_surface(m.geom_size[g], n_per_finger, rng)
            pts.append(local @ R.T + p0)
        pts = np.concatenate(pts)
        pts = pts[rng.choice(len(pts), n_per_finger, replace=False)]
        Rb, pb = d.xmat[body].reshape(3, 3), d.xpos[body]
        out.append(((pts @ Rb.T + pb) - pt) @ Rt)          # body frame -> world -> TCP frame
    return out


class RobotPointTables(PointTables):
    def __init__(self, task_names, n_part=128, n_fix=128, n_grip=64, seed=0, device="cpu", robot="franka"):
        super().__init__(task_names, n_part, n_fix, n_grip, seed, device)
        robot = get_robot(robot) if isinstance(robot, str) else robot
        if robot.name != "franka":
            left, right = gripper_points(robot, n_grip // 2, seed)
            self.left = torch.tensor(left, dtype=torch.float32, device=self.left.device)
            self.right = torch.tensor(right, dtype=torch.float32, device=self.right.device)


# ------------------------------------------------------------------------------------------------ rollout
def _robot_collect():
    """Trainer.collect (the original rollout / GAE code) with the Franka action layout replaced by the robot's."""
    src = textwrap.dedent(inspect.getsource(_train.Trainer.collect))
    reps = {"view(N, HISTORY, PROPRIO_DIM)[:, -1, 22:29]": "view(N, HISTORY, self.robot.proprio_dim)[:, -1, self.prev_arm]",
            "act[:, :7]": "act[:, :self.robot.arm_dof]"}
    for a, b in reps.items():
        if src.count(a) != 1:
            raise RuntimeError(f"assembly_policy.train.Trainer.collect changed: expected one {a!r}")
        src = src.replace(a, b)
    ns = dict(vars(_train))
    exec(compile(src, f"<robot collect from {inspect.getsourcefile(_train)}>", "exec"), ns)
    return ns["collect"]


robot_collect = _robot_collect()


def prev_arm_slice(robot: RobotSpec) -> slice:
    """Columns of the previous arm action in a proprio frame: tcp pose 7, twist 6, arm q n, fingers 2, then it."""
    start = 7 + 6 + robot.arm_dof + 2
    return slice(start, start + robot.arm_dof)


# ------------------------------------------------------------------------------------------------ policy
class RobotTorchPolicy(TorchPolicy):
    """TorchPolicy (original) for a checkpoint of any robot: point tables and network sized for it."""

    def __init__(self, ckpt, tasks, device="cpu", deterministic=False):
        from ..tasks import resolve_tasks
        d = torch.load(ckpt, map_location=device, weights_only=False)
        a = d["args"]
        self.robot = get_robot(a.get("robot", "franka"))
        train_tasks = resolve_tasks(a.get("tasks", "pegs"))
        self.pts = RobotPointTables(train_tasks, a["n_part"], a["n_fix"], a["n_grip"], device=device, robot=self.robot)
        self.remap = torch.as_tensor([train_tasks.index(t) for t in tasks], device=device)
        self.model = ActorCritic(self.pts.n_pts, proprio_dim=HISTORY * self.robot.proprio_dim, act_dim=self.robot.act_dim,
                                 max_std=a.get("max_std", 2.0), min_std=a.get("min_std", 1e-3)).to(device)
        actor = {k: v for k, v in d["model"].items() if not k.startswith(("critic.", "priv_norm."))}
        self.model.load_state_dict(actor, strict=False); self.model.eval()
        self.dev, self.args, self.deterministic = device, a, deterministic
        self.it, self.transitions = d.get("it"), d.get("transitions")


def make_policy(ckpt, tasks, device="cpu", deterministic=False):
    """The original TorchPolicy for Franka checkpoints, RobotTorchPolicy for other robots."""
    a = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    if a.get("robot", "franka") == "franka":
        return TorchPolicy(ckpt, tasks, device, deterministic=deterministic)
    return RobotTorchPolicy(ckpt, tasks, device, deterministic=deterministic)
