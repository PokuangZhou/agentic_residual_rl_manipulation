"""Reset-state generation for any robot: the original OmniReset-style generator (assembly_policy.sim.resets),
pointed at the robot's scene, IK, home pose and gripper constants (`use_robot_for_resets`).

Changes for robots other than the Franka (none apply to the Franka):
  * `_set` writes ctrl[0:arm_dof] (arm targets) and ctrl[arm_dof] (gripper), instead of ctrl[0:7] / ctrl[7];
  * the reset workspace may be lowered (RobotSpec.reset_overrides) to the robot's reach;
  * a loose start is kept only if the settled part has a downward grasp the robot can reach (the Franka reaches the
    whole board; a smaller arm may not, and an unreachable part would be an impossible episode).
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from assembly_policy.sim import resets as _orig

from . import RobotSpec, get_robot, use_robot_for_resets

FAMILIES = _orig.FAMILIES


class RobotResetGenerator(_orig.ResetGenerator):
    def __init__(self, task_name: str, robot: RobotSpec | str = "franka", pcfg=None, rcfg=None, seed=0):
        robot = get_robot(robot) if isinstance(robot, str) else robot
        use_robot_for_resets(robot)
        rcfg = rcfg or dataclasses.replace(_orig.ResetConfig(), **robot.reset_overrides)
        super().__init__(task_name, pcfg, rcfg, seed)
        self.robot, self.n_arm = robot, robot.arm_dof
        assert len(self.ix.arm_qpos) == self.n_arm and self.m.nu == self.n_arm + 1

    def _set(self, q_arm, finger, part_pos, part_quat, ctrl_finger):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.ix.arm_qpos] = q_arm
        d.qpos[self.ix.finger_qpos] = finger
        d.qpos[self.ix.part_qpos:self.ix.part_qpos + 3] = part_pos
        d.qpos[self.ix.part_qpos + 3:self.ix.part_qpos + 7] = part_quat / np.linalg.norm(part_quat)
        d.ctrl[:self.n_arm] = q_arm
        d.ctrl[self.n_arm] = ctrl_finger
        mujoco.mj_forward(self.m, d)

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
