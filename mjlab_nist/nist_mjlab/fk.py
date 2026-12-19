"""Batched Franka forward kinematics in torch (port of assembly_policy.sim.kinematics.FrankaFK).

Like the original, the TCP pose and twist are computed exactly from the post-step joint positions / velocities
(not from lagging sensors), in float64 on the device.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from assembly_policy.sim.robot import quat_to_mat


class TorchFrankaFK:
    def __init__(self, m: mujoco.MjModel, prefix: str = "robot/", device="cuda", dtype=torch.float64):
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + n)
        body = [bid(f"link{i}") for i in range(1, 8)] + [bid("hand")]
        base = bid("link0")
        for b in body[:7]:
            j = m.body_jntadr[b]
            assert np.allclose(m.jnt_axis[j], [0, 0, 1]) and np.allclose(m.jnt_pos[j], 0)
        # link0's parent (mjlab's unwrapped base body) sits at the world origin with identity orientation
        parent = m.body_parentid[base]
        assert np.allclose(m.body_pos[parent], 0) and np.allclose(m.body_quat[parent], [1, 0, 0, 0])
        tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + "tcp")
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
        self.pos = f([m.body_pos[b] for b in body])
        self.rot = f(quat_to_mat(np.array([m.body_quat[b] for b in body])))
        self.base_pos, self.base_rot = f(m.body_pos[base]), f(quat_to_mat(m.body_quat[base]))
        self.tcp_pos = f(m.site_pos[tcp])
        self.dtype = dtype

    def forward(self, q: torch.Tensor) -> dict:
        """q: (N, 7) -> joint origins / axes (N, 7, 3), hand and TCP pose."""
        q = q.to(self.dtype)
        N = q.shape[0]
        R = self.base_rot.expand(N, 3, 3)
        p = self.base_pos.expand(N, 3)
        origins, axes = [], []
        c, s = torch.cos(q), torch.sin(q)
        z, o = torch.zeros_like(c), torch.ones_like(c)
        Rz = torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(N, 7, 3, 3)
        for i in range(8):
            p = p + torch.einsum("nij,j->ni", R, self.pos[i])
            R = R @ self.rot[i]
            if i < 7:
                origins.append(p); axes.append(R[:, :, 2])
                R = R @ Rz[:, i]
        tcp = p + torch.einsum("nij,j->ni", R, self.tcp_pos)
        return dict(origins=torch.stack(origins, 1), axes=torch.stack(axes, 1), hand_R=R, hand_p=p, tcp_p=tcp, tcp_R=R)

    @staticmethod
    def tcp_twist(fk: dict, qd: torch.Tensor):
        """Linear and angular TCP velocity in the world frame. qd: (N, 7)."""
        qd = qd.to(fk["axes"].dtype)
        w = torch.einsum("nij,ni->nj", fk["axes"], qd)
        lin = torch.einsum("ni,nij->nj", qd, torch.linalg.cross(fk["axes"], fk["tcp_p"][:, None, :] - fk["origins"]))
        return lin, w


class TorchChainFK:
    """Batched forward kinematics of a serial chain of hinge joints (any joint axes and anchors, any body frames)
    ending in a TCP site with its own orientation; same outputs as TorchFrankaFK. Used for robots other than the
    Franka (the Franka keeps TorchFrankaFK)."""

    def __init__(self, m: mujoco.MjModel, joints: list[str], tcp_site: str, device="cuda", dtype=torch.float64):
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joints]
        assert min(jid) >= 0 and all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in jid)
        bodies = [int(m.jnt_bodyid[j]) for j in jid]
        for b in bodies:
            assert m.body_jntnum[b] == 1
        for a, b in zip(bodies[:-1], bodies[1:]):
            assert m.body_parentid[b] == a, "arm joints must form a serial chain, one joint per body"
        tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tcp_site)
        assert tcp >= 0
        fixed, b = [], int(m.site_bodyid[tcp])          # joint-free bodies between the last arm body and the TCP
        while b != bodies[-1]:
            assert m.body_jntnum[b] == 0
            fixed.insert(0, b); b = int(m.body_parentid[b])
        root = int(m.body_parentid[bodies[0]])
        r = root
        while r != 0:                                   # everything above the chain is welded to the world
            assert m.body_jntnum[r] == 0 and m.body_mocapid[r] < 0
            r = int(m.body_parentid[r])
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        f = lambda x: torch.as_tensor(np.asarray(x, float), dtype=dtype, device=device)
        self.root_p, self.root_R = f(d.xpos[root]), f(d.xmat[root].reshape(3, 3))
        self.pos = f([m.body_pos[b] for b in bodies])
        self.rot = f(quat_to_mat(np.array([m.body_quat[b] for b in bodies])))
        self.jpos = f([m.jnt_pos[j] for j in jid])
        self.jaxis = f([m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j]) for j in jid])
        self.fpos = f([m.body_pos[b] for b in fixed]) if fixed else None
        self.frot = f(quat_to_mat(np.array([m.body_quat[b] for b in fixed]))) if fixed else None
        self.tcp_pos, self.tcp_rot = f(m.site_pos[tcp]), f(quat_to_mat(m.site_quat[tcp]))
        self.n, self.dtype = len(jid), dtype

    def forward(self, q: torch.Tensor) -> dict:
        """q: (N, n) -> joint anchors / axes (N, n, 3), hand (TCP site body) and TCP pose."""
        q = q.to(self.dtype)
        N = q.shape[0]
        R = self.root_R.expand(N, 3, 3)
        p = self.root_p.expand(N, 3)
        a = self.jaxis                                   # (n, 3) unit axes in the body frames
        K = torch.zeros(self.n, 3, 3, dtype=self.dtype, device=q.device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
        K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = a[:, 2], -a[:, 1], a[:, 0]
        s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        Rq = torch.eye(3, dtype=self.dtype, device=q.device) + s * K + (1 - c) * (K @ K)   # (N, n, 3, 3) Rodrigues
        origins, axes = [], []
        for i in range(self.n):
            p = p + torch.einsum("nij,j->ni", R, self.pos[i])
            R = R @ self.rot[i]
            o = p + torch.einsum("nij,j->ni", R, self.jpos[i])           # joint anchor (fixed under rotation)
            origins.append(o); axes.append(torch.einsum("nij,j->ni", R, a[i]))
            R = R @ Rq[:, i]
            p = o - torch.einsum("nij,j->ni", R, self.jpos[i])
        if self.fpos is not None:
            for i in range(len(self.fpos)):
                p = p + torch.einsum("nij,j->ni", R, self.fpos[i])
                R = R @ self.frot[i]
        tcp = p + torch.einsum("nij,j->ni", R, self.tcp_pos)
        return dict(origins=torch.stack(origins, 1), axes=torch.stack(axes, 1), hand_R=R, hand_p=p, tcp_p=tcp,
                    tcp_R=R @ self.tcp_rot)

    tcp_twist = staticmethod(TorchFrankaFK.tcp_twist)


def make_fk(m: mujoco.MjModel, robot: str, arm_dof: int, prefix: str = "robot/", device="cuda"):
    if robot == "franka":
        return TorchFrankaFK(m, prefix, device=device)
    return TorchChainFK(m, [f"{prefix}joint{i + 1}" for i in range(arm_dof)], prefix + "tcp", device=device)


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) -> (N, 4) wxyz with w >= 0; Shepperd pivot on the largest component (port of _mat_to_quat_batch)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    cand = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = cand.argmax(1)
    s = torch.sqrt(cand.gather(1, k[:, None])[:, 0].clamp_min(1e-300)) * 2
    a21, a12, a02, a20, a10, a01 = R[:, 2, 1], R[:, 1, 2], R[:, 0, 2], R[:, 2, 0], R[:, 1, 0], R[:, 0, 1]
    q0 = torch.stack([s / 4, (a21 - a12) / s, (a02 - a20) / s, (a10 - a01) / s], 1)
    q1 = torch.stack([(a21 - a12) / s, s / 4, (a01 + a10) / s, (a02 + a20) / s], 1)
    q2 = torch.stack([(a02 - a20) / s, (a01 + a10) / s, s / 4, (a12 + a21) / s], 1)
    q3 = torch.stack([(a10 - a01) / s, (a02 + a20) / s, (a12 + a21) / s, s / 4], 1)
    q = torch.where((k == 0)[:, None], q0, torch.where((k == 1)[:, None], q1, torch.where((k == 2)[:, None], q2, q3)))
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def quat_to_mat_t(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))
