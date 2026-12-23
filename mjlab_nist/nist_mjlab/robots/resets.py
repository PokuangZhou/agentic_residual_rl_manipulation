"""Reset-state generation for any robot: the original OmniReset-style generator (assembly_policy.sim.resets),
pointed at the robot's scene, IK, home pose and gripper constants (`use_robot_for_resets`).

Changes for robots other than the Franka (none apply to the Franka):
  * `_set` writes ctrl[0:arm_dof] (arm targets) and ctrl[arm_dof] (gripper), instead of ctrl[0:7] / ctrl[7];
  * the reset workspace may be lowered (RobotSpec.reset_overrides) to the robot's reach;
  * a loose start is kept only if the settled part has a downward grasp the robot can reach (the Franka reaches the
    whole board; a smaller arm may not, and an unreachable part would be an impossible episode);
  * two-arm robots (R1D): the task's working arm ("@L": left) is generated in its own view of the model
    (robots.r1d), and `_set` holds the other arm at RobotSpec.hold_q with its gripper closed;
  * two-arm robots at a finer timestep than the default (gears: 0.0005 s instead of 0.0025 s): every settle gets the
    same simulated time as at the default timestep (step budgets and the stable-step count scaled by 5). The original
    counts give the R1D 0.1 s, too short for its arm to come to rest, and ~95 % of the gear starts were thrown away.
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from assembly_policy.sim import resets as _orig
from assembly_policy.sim.scene import PhysicsConfig

from . import RobotSpec, for_task, get_robot, use_robot_for_resets

FAMILIES = _orig.FAMILIES


class RobotResetGenerator(_orig.ResetGenerator):
    def __init__(self, task_name: str, robot: RobotSpec | str = "franka", pcfg=None, rcfg=None, seed=0):
        robot = get_robot(robot) if isinstance(robot, str) else robot
        robot = for_task(robot, task_name)
        if robot.dual:      # "<task>@L" in the task registries (worker processes may not have it yet)
            from ..tasks import LEFT_SUFFIX, register_left
            if task_name.endswith(LEFT_SUFFIX):
                register_left(task_name)
        use_robot_for_resets(robot)
        rcfg = rcfg or dataclasses.replace(_orig.ResetConfig(), **robot.reset_overrides)
        super().__init__(task_name, pcfg, rcfg, seed)
        self.robot, self.n_arm = robot, robot.arm_dof
        self.hold = None
        if robot.dual:      # the other arm: 7 joints, 2 fingers, 7 actuators + gripper, all with its name prefix
            pre = ("l_" if robot.side == "right" else "r_")
            jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
            aid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            self.hold = dict(
                q=np.array([self.m.jnt_qposadr[jid(f"{pre}joint{i + 3}")] for i in range(self.n_arm - 2)]),
                fq=np.array([self.m.jnt_qposadr[jid(f"{pre}finger_joint{i + 1}")] for i in range(2)]),
                c=np.array([aid(f"{pre}actuator{i + 3}") for i in range(self.n_arm - 2)]),
                gc=aid(f"{pre}actuator{self.n_arm + 1}"), val=np.asarray(robot.hold_q, float))
            assert len(self.hold["val"]) == self.n_arm - 2 and min(self.hold["q"]) >= 0 and min(self.hold["c"]) >= 0
            assert list(self.hold["c"]) == list(range(self.n_arm + 1, 2 * self.n_arm - 1))
        self.settle_scale = 1
        if robot.dual:
            self.settle_scale = max(1, int(round(PhysicsConfig().timestep / self.m.opt.timestep)))
            if self.settle_scale > 1:
                self.rcfg = dataclasses.replace(self.rcfg, stable_steps=self.rcfg.stable_steps * self.settle_scale,
                                                settle_max_steps=self.rcfg.settle_max_steps * self.settle_scale)
        assert len(self.ix.arm_qpos) == self.n_arm and \
            self.m.nu == self.n_arm + 1 + (self.n_arm - 1 if robot.dual else 0)

    def _set(self, q_arm, finger, part_pos, part_quat, ctrl_finger):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.ix.arm_qpos] = q_arm
        d.qpos[self.ix.finger_qpos] = finger
        d.qpos[self.ix.part_qpos:self.ix.part_qpos + 3] = part_pos
        d.qpos[self.ix.part_qpos + 3:self.ix.part_qpos + 7] = part_quat / np.linalg.norm(part_quat)
        d.ctrl[:self.n_arm] = q_arm
        d.ctrl[self.n_arm] = ctrl_finger
        if self.hold is not None:
            h = self.hold
            d.qpos[h["q"]] = h["val"]
            d.qpos[h["fq"]] = 0.0
            d.ctrl[h["c"]] = h["val"]
            d.ctrl[h["gc"]] = 0.0
        mujoco.mj_forward(self.m, d)

    def _settle(self, max_steps=None, part_free=True):
        if max_steps is not None:
            max_steps = max_steps * self.settle_scale
        return super()._settle(max_steps, part_free)

    def loose(self):
        if self.robot.name == "franka":
            return super().loose()
        for _ in range(20):
            s = super().loose()
            if s is None or self._part_reachable(s):
                return s
        return None

    def _part_reachable(self, state, tries=12):
        """True if some downward grasp of the part in `state` is IK-feasible."""
        d = mujoco.MjData(self.m)
        mujoco.mj_setState(self.m, d, state, _orig.STATE_SPEC)
        pq = self.ix.part_qpos
        part_pos, part_quat = d.qpos[pq:pq + 3].copy(), d.qpos[pq + 3:pq + 7].copy()
        for _ in range(tries):
            g = self._down_grasp(part_pos, part_quat)
            if g is None:
                return False
            tp, tq, _ = self._world_grasp(part_pos, part_quat, g)
            if self._ik(tp, tq)[1]:
                return True
        return False
