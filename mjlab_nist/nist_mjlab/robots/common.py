"""Robot-generic helpers: model indices and damped-least-squares IK on the TCP site (any number of arm joints).

Generalizes `assembly_policy.sim.robot.Indices` / `solve_ik` (written for the 7-DoF Franka) to an arm of `arm_dof`
joints named joint1..joint<arm_dof>, with the same algorithm, tolerances and restarts.
"""
from __future__ import annotations

import mujoco
import numpy as np

from assembly_policy.sim.robot import mat_to_quat, quat_to_mat


class Indices:
    """Same attributes as assembly_policy.sim.robot.Indices, for `arm_dof` arm joints."""

    def __init__(self, m: mujoco.MjModel, arm_dof: int):
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.arm_dof_n = arm_dof
        self.arm_qpos = np.array([m.jnt_qposadr[jid(f"joint{i+1}")] for i in range(arm_dof)])
        self.arm_dof = np.array([m.jnt_dofadr[jid(f"joint{i+1}")] for i in range(arm_dof)])
        self.finger_qpos = np.array([m.jnt_qposadr[jid(f"finger_joint{i+1}")] for i in range(2)])
        self.finger_dof = np.array([m.jnt_dofadr[jid(f"finger_joint{i+1}")] for i in range(2)])
        self.part_qpos = m.jnt_qposadr[jid("part_free")]
        self.part_dof = m.jnt_dofadr[jid("part_free")]
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.part_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "part_frame")
        self.fixture_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fixture_frame")
        self.part_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part")
        self.hand_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.finger_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_finger", "right_finger")]
        self.jnt_range = np.array([m.jnt_range[jid(f"joint{i+1}")] for i in range(arm_dof)])


def make_solve_ik(home_q):
    """solve_ik(m, d, idx, target_pos, target_quat, ...) with the original's algorithm for any arm_dof."""
    home_q = np.asarray(home_q, float)

    def solve_ik(m, d, idx: Indices, target_pos, target_quat, q_init=None, iters=200, tol_pos=5e-4,
                 tol_rot=5e-3, damping=1e-3, null_gain=0.05, rng=None, restarts=4):
        """DLS IK for the TCP site. Returns (q_arm, success). Leaves d.qpos arm entries at the result."""
        n = len(idx.arm_qpos)
        target_R = quat_to_mat(target_quat)
        jac_p = np.zeros((3, m.nv)); jac_r = np.zeros((3, m.nv))
        lo, hi = idx.jnt_range[:, 0], idx.jnt_range[:, 1]
        best = (None, np.inf)
        for attempt in range(restarts):
            if attempt == 0:
                q = np.array(home_q if q_init is None else q_init, dtype=float)
            else:
                rng = rng or np.random.default_rng(0)
                q = np.clip(home_q + rng.normal(0, 0.5, n), lo + 0.05, hi - 0.05)
            for _ in range(iters):
                d.qpos[idx.arm_qpos] = q
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                pos = d.site_xpos[idx.tcp_site]
                R = d.site_xmat[idx.tcp_site].reshape(3, 3)
                e_p = target_pos - pos
                Re = target_R @ R.T
                e_r = np.zeros(3); mujoco.mju_quat2Vel(e_r, mat_to_quat(Re[None])[0], 1.0)
                err = np.linalg.norm(e_p) + 0.05 * np.linalg.norm(e_r)
                if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
                    return q, True
                mujoco.mj_jacSite(m, d, jac_p, jac_r, idx.tcp_site)
                J = np.vstack([jac_p[:, idx.arm_dof], jac_r[:, idx.arm_dof]])
                e = np.r_[e_p, e_r]
                JJt = J @ J.T + damping * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, e)
                Nn = np.eye(n) - J.T @ np.linalg.solve(JJt, J)        # null space (empty for a 6-DoF arm)
                dq += Nn @ (null_gain * (home_q - q))
                q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 1e-3, hi - 1e-3)
            if err < best[1]:
                best = (q.copy(), err)
        d.qpos[idx.arm_qpos] = best[0]
        return best[0], False

    return solve_ik
