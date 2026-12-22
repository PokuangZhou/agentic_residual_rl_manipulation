"""Damped-least-squares IK of the R1D arm (7 DoF) on the TCP site, with collision check.

The DLS step is the one of the original / reBot solvers (mjlab_nist/nist_mjlab/robots/common.py), plus a null-space
pull toward a posture. A pose counts as reachable when the solver converges (position 1 mm, orientation 0.01 rad)
within the joint limits and the arm and gripper do not penetrate anything (table, board, fixtures, robot body) by
more than `pen_tol`.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .robot import ARM_DOF, HOME_Q


def down_R(yaw: float) -> np.ndarray:
    """TCP orientation, gripper pointing straight down, closing axis (TCP y) at `yaw` in the world xy plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    y = np.array([c, s, 0.0]); z = np.array([0.0, 0.0, -1.0])
    return np.stack([np.cross(y, z), y, z], 1)


class ArmIK:
    def __init__(self, m: mujoco.MjModel, pen_tol: float = 0.001, ignore_geoms=(), home=HOME_Q):
        self.m, self.d = m, mujoco.MjData(m)
        self.home = np.asarray(home, float)            # IK seed and null-space posture (robot.home_q(side))
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qadr = np.array([m.jnt_qposadr[jid(f"joint{i + 1}")] for i in range(ARM_DOF)])
        self.vadr = np.array([m.jnt_dofadr[jid(f"joint{i + 1}")] for i in range(ARM_DOF)])
        self.lo = np.array([m.jnt_range[jid(f"joint{i + 1}")][0] for i in range(ARM_DOF)])
        self.hi = np.array([m.jnt_range[jid(f"joint{i + 1}")][1] for i in range(ARM_DOF)])
        self.tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        # moving robot geoms: the arm chain from joint1's body down
        b1 = m.jnt_bodyid[jid("joint1")]
        moving = {b for b in range(m.nbody) if self._descends(b, b1)}
        self.arm_geom = np.array([m.geom_bodyid[g] in moving for g in range(m.ngeom)])
        self.ignore = np.zeros(m.ngeom, bool)
        for g in ignore_geoms:
            self.ignore[g] = True
        part = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "part_free")
        if part >= 0:                                  # the free part far away
            a = m.jnt_qposadr[part]
            self.d.qpos[a:a + 7] = [5.0, 5.0, 1.0, 1, 0, 0, 0]
        self.pen_tol = pen_tol

    def _descends(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def set_fingers(self, q):
        for n in ("finger_joint1", "finger_joint2"):
            self.d.qpos[self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = q

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def dls(self, q, p_t, R_t, iters=150, tol_p=1e-3, tol_r=1e-2, damping=1e-4, null_gain=0.02, posture=None,
            stall=15):
        """Returns (q, converged)."""
        m, d = self.m, self.d
        posture = self.home if posture is None else posture
        best, best_it = np.inf, 0
        for it in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e_p = p_t - d.site_xpos[self.tcp]
            R = d.site_xmat[self.tcp].reshape(3, 3)
            Re = R_t @ R.T
            # rotation error vector (axis * angle) of Re
            c = max(-1.0, min(1.0, (np.trace(Re) - 1) / 2))
            ang = math.acos(c)
            v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            e_r = v * (0.5 if ang < 1e-6 else ang / (2 * math.sin(ang))) if ang < math.pi - 1e-3 else \
                math.pi * np.sqrt(np.clip((np.diag(Re) + 1) / 2, 0, 1))
            np_, nr = np.linalg.norm(e_p), np.linalg.norm(e_r)
            if np_ < tol_p and nr < tol_r:
                return q, True
            err = np_ + 0.05 * nr
            if err < 0.99 * best:
                best, best_it = err, it
            elif it - best_it >= stall:
                break
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.tcp)
            J0 = np.vstack([self.jp[:, self.vadr], self.jr[:, self.vadr]])
            e = np.r_[e_p, e_r]
            # active set: a joint at its limit whose step points outward is frozen and the step re-solved with the
            # other joints (plain clamping stalls there; the 7th joint gives room to move around the limit)
            free = np.ones(ARM_DOF, bool)
            for _ in range(3):
                J = J0 * free
                JJt = J @ J.T + damping * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, e)
                dq += ((np.eye(ARM_DOF) - J.T @ np.linalg.solve(JJt, J)) @ (null_gain * (posture - q))) * free
                out = ((q <= self.lo + 2e-4) & (dq < 0)) | ((q >= self.hi - 2e-4) & (dq > 0))
                if not (out & free).any():
                    break
                free &= ~out
            q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo + 1e-4, self.hi - 1e-4)
        return q, False

    def dls_tilt(self, q, p_t, y_t, max_tilt=math.radians(45), iters=150, tol_p=1e-3, tol_r=1e-2, damping=1e-4,
                 tilt_gain=0.3, stall=15):
        """Position + closing axis (TCP y = y_t, horizontal) as the primary task; the approach may tilt about the
        closing axis (a peg held between the pads stays vertical), pulled toward straight down in the primary task's
        null space. Converged when the primary task is met and the tilt is <= max_tilt. Returns (q, converged)."""
        m, d = self.m, self.d
        down = np.array([0.0, 0.0, -1.0])
        best, best_it = np.inf, 0
        for it in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e_p = p_t - d.site_xpos[self.tcp]
            R = d.site_xmat[self.tcp].reshape(3, 3)
            y, z = R[:, 1], R[:, 2]
            e_y = np.cross(y, y_t)
            tilt = math.acos(max(-1.0, min(1.0, float(z @ down))))
            np_, ny = np.linalg.norm(e_p), np.linalg.norm(e_y)
            if np_ < tol_p and ny < tol_r and tilt <= max_tilt and float(y @ y_t) > 0:
                return q, True
            err = np_ + 0.05 * ny
            if err < 0.99 * best:
                best, best_it = err, it
            elif it - best_it >= stall and tilt <= max_tilt + 0.5:
                break
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.tcp)
            Jr = self.jr[:, self.vadr]
            P = np.eye(3) - np.outer(y, y)                      # rotations that move the y axis
            J1 = np.vstack([self.jp[:, self.vadr], P @ Jr])
            e1 = np.r_[e_p, e_y]
            A = J1 @ J1.T + damping * np.eye(6)
            dq = J1.T @ np.linalg.solve(A, e1)
            N1 = np.eye(ARM_DOF) - J1.T @ np.linalg.solve(A, J1)
            # secondary: rotate about y toward straight down
            e_t = float(np.cross(z, down) @ y)
            jt = (y @ Jr) @ N1
            dq += N1 @ (jt * (tilt_gain * e_t / (jt @ jt + 1e-3)))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo + 1e-4, self.hi - 1e-4)
        return q, False

    def solve_tilt(self, p_t, yaw, seeds, ignore=None, max_tilt=math.radians(45)):
        """First collision-free solution with the closing axis at `yaw` and the approach within max_tilt of
        straight down (any tilt about the closing axis), or None."""
        y_t = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        for s in seeds:
            if s is None:
                continue
            q, ok = self.dls_tilt(np.clip(np.asarray(s, float), self.lo, self.hi), p_t, y_t, max_tilt)
            if ok and not self.collides(q, ignore):
                return q
        return None

    def tilt(self, q):
        _, R = self.fk(q)
        return math.degrees(math.acos(max(-1.0, min(1.0, -R[2, 2]))))

    def collides(self, q, ignore=None):
        """Deepest penetration of a moving arm / gripper geom into anything else (> pen_tol) -> True."""
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        ign = self.ignore if ignore is None else (self.ignore | ignore)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -self.pen_tol:
                continue
            g1, g2 = c.geom1, c.geom2
            if (self.arm_geom[g1] or self.arm_geom[g2]) and not (ign[g1] or ign[g2]):
                return True
        return False

    def solve(self, p_t, R_t, seeds, ignore=None):
        """First collision-free converged solution from the seeds, or None."""
        for s in seeds:
            if s is None:
                continue
            q, ok = self.dls(np.clip(np.asarray(s, float), self.lo, self.hi), p_t, R_t)
            if ok and not self.collides(q, ignore):
                return q
        return None

    def margin(self, q):
        """Smallest distance to a joint limit, as a fraction of the joint's range."""
        return float(np.min(np.minimum(q - self.lo, self.hi - q) / (self.hi - self.lo)))

    def manipulability(self, q):
        """Yoshikawa manipulability of the full 6 x 7 TCP Jacobian."""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.tcp)
        J = np.vstack([self.jp[:, self.vadr], self.jr[:, self.vadr]])
        return float(math.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
