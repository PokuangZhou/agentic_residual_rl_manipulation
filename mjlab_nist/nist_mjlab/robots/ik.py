"""IK of the reBot: the original damped-least-squares iteration with reBot-specific initial guesses.

The original `solve_ik` restarts from HOME_Q plus N(0, 0.5) noise. That works for the redundant Franka but misses
about half of the reachable reBot poses (6 DoF, joint 4 working near its limit for downward grasps). The reBot
solver keeps the DLS step, tolerances and return values, and tries, in order: q_init (if given), nine elbow-up seeds
of the natural family facing the target (joint 1 at the target bearing, joint 6 rotating the TCP y axis onto the
target's), then `restarts` uniform random seeds within the joint ranges.

Most targets the reset generator asks for are either solved from the first seed within ~10 iterations or not
reachable at all (measured on partial-insertion targets: 72 / 300 solved, all from the first seed). So the first seed
gets the original 200 iterations, further seeds at most `iters_extra`, and a seed is abandoned once its error stalls.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from assembly_policy.sim.robot import mat_to_quat, quat_to_mat

_FAMILY = [(j2, j3, j4) for j4 in (1.05, 0.6, 1.4) for (j2, j3) in ((-1.5, -1.1), (-1.9, -1.6), (-1.1, -0.6))]


def _dls(m, d, idx, q, target_pos, target_R, iters, tol_pos, tol_rot, damping, stall=20):
    """DLS iterations from q (the original's step). Returns (q, converged, error). A run stops early once its error
    has not improved by 1 % within `stall` iterations."""
    lo, hi = idx.jnt_range[:, 0], idx.jnt_range[:, 1]
    jac_p, jac_r = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    best_err, best_it, err = np.inf, 0, np.inf
    for it in range(iters):
        d.qpos[idx.arm_qpos] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e_p = target_pos - d.site_xpos[idx.tcp_site]
        R = d.site_xmat[idx.tcp_site].reshape(3, 3)
        e_r = np.zeros(3); mujoco.mju_quat2Vel(e_r, mat_to_quat((target_R @ R.T)[None])[0], 1.0)
        if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
            return q, True, 0.0
        err = np.linalg.norm(e_p) + 0.05 * np.linalg.norm(e_r)
        if err < 0.99 * best_err:
            best_err, best_it = err, it
        elif it - best_it >= stall:
            break
        mujoco.mj_jacSite(m, d, jac_p, jac_r, idx.tcp_site)
        J = np.vstack([jac_p[:, idx.arm_dof], jac_r[:, idx.arm_dof]])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), np.r_[e_p, e_r])
        q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 1e-3, hi - 1e-3)
    return q, False, err


def make_rebot_ik(iters_extra: int = 60):
    def solve_ik(m, d, idx, target_pos, target_quat, q_init=None, iters=200, tol_pos=5e-4, tol_rot=5e-3,
                 damping=1e-3, null_gain=0.05, rng=None, restarts=4):
        """Same signature and result as the original solve_ik: (q_arm, success), d.qpos arm entries at q_arm.
        null_gain is unused (a 6-DoF arm has no null space)."""
        rng = rng or np.random.default_rng(0)
        lo, hi = idx.jnt_range[:, 0], idx.jnt_range[:, 1]
        base = m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rebot_base")]
        bearing = math.atan2(target_pos[1] - base[1], target_pos[0] - base[0])
        target_R = quat_to_mat(target_quat)
        seeds = [] if q_init is None else [np.asarray(q_init, float)]
        for j2, j3, j4 in _FAMILY:
            s = np.array([bearing, j2, j3, j4, 0.0, 0.0])
            d.qpos[idx.arm_qpos] = s
            mujoco.mj_kinematics(m, d)
            Rc = d.site_xmat[idx.tcp_site].reshape(3, 3)
            s[5] = math.atan2(np.dot(np.cross(Rc[:, 1], target_R[:, 1]), Rc[:, 2]), np.dot(Rc[:, 1], target_R[:, 1]))
            seeds.append(np.clip(s, lo + 1e-3, hi - 1e-3))
        seeds += [rng.uniform(lo + 0.05, hi - 0.05) for _ in range(restarts)]
        best = (None, np.inf)
        for k, s in enumerate(seeds):
            q, ok, err = _dls(m, d, idx, s, target_pos, target_R, iters if k == 0 else min(iters, iters_extra),
                              tol_pos, tol_rot, damping)
            if ok:
                d.qpos[idx.arm_qpos] = q
                return q, True
            if err < best[1]:
                best = (q, err)
        d.qpos[idx.arm_qpos] = best[0]
        return best[0], False

    return solve_ik
