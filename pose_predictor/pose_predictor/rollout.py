"""Shared pieces of training and evaluation: pose frames, the frozen policy acting on a given part pose, symmetric
error metrics, a GPU replay buffer, and the closed-loop policy that acts on predicted poses."""
from __future__ import annotations

import math

import torch

from nist_mjlab.fk import mat_to_quat, quat_to_mat_t

from .symmetry import Canonicalizer


def tcp_relative(obs):
    """True part pose in the TCP frame: (t (N, 3), R (N, 3, 3))."""
    Rt = obs["tcp_R"].float().transpose(1, 2)
    t = torch.einsum("nij,nj->ni", Rt, obs["part_p"].float() - obs["tcp_p"].float())
    return t, Rt @ quat_to_mat_t(obs["part_q"].float())


def to_world(obs, t, R):
    Rtcp = obs["tcp_R"].float()
    return obs["tcp_p"].float() + torch.einsum("nij,nj->ni", Rtcp, t), Rtcp @ R


@torch.no_grad()
def policy_act(pol, obs, part_p, part_q, deterministic=False):
    """The frozen policy's action (as TorchPolicy.__call__) with the given part pose in place of the true one."""
    f = lambda k: obs[k].float()
    pts = pol.pts(pol.remap[obs["task"].long()], f("tcp_p"), f("tcp_R"), part_p.float(), part_q.float(), f("finger"))
    dist = pol.model.dist(pts, f("proprio"))
    return dist.mean if deterministic else dist.sample()


@torch.no_grad()
def pose_errors(canon: Canonicalizer, task, R, t, Rt, tt):
    """Symmetric errors of predicted (R, t) vs true (Rt, tt), any common frame: point error (m, the loss), centre error
    (m, the part's geometric centre, which every symmetry fixes) and rotation error (deg; rods: axis direction)."""
    e = canon.loss.per_element(task, R, t, Rt, tt)
    pt, k = e.min(1)
    c = canon.centre[task]
    ce = ((t + torch.einsum("nij,nj->ni", R, c)) - (tt + torch.einsum("nij,nj->ni", Rt, c))).norm(dim=1)
    Rk = R @ canon.Rg[task, k]
    cos = ((torch.einsum("nij,nij->n", Rk, Rt) - 1) / 2).clamp(-1, 1)
    ang = torch.rad2deg(torch.acos(cos))
    ax = canon.axis[task]
    if ax.any():
        za = (R[:, :, 2] * Rt[:, :, 2]).sum(1).abs().clamp(max=1)
        ang = torch.where(ax, torch.rad2deg(torch.acos(za)), ang)
    return pt, ce, ang


class Buffer:
    """Ring buffer of training samples on the GPU."""

    def __init__(self, capacity: int, specs: dict, device):
        self.cap, self.n, self.ptr = int(capacity), 0, 0
        self.data = {k: torch.empty((self.cap,) + tuple(shape), dtype=dt, device=device) for k, (shape, dt) in specs.items()}

    def add(self, batch: dict):
        B = next(iter(batch.values())).shape[0]
        idx = (self.ptr + torch.arange(B, device=next(iter(self.data.values())).device)) % self.cap
        for k, v in batch.items():
            self.data[k][idx] = v
        self.ptr = (self.ptr + B) % self.cap
        self.n = min(self.n + B, self.cap)

    def sample(self, B: int, gen=None):
        idx = torch.randint(0, self.n, (B,), device=next(iter(self.data.values())).device, generator=gen)
        return {k: v[idx] for k, v in self.data.items()}


class PredictedPosePolicy:
    """Closed-loop policy for nist_mjlab.evaluate.evaluate: renders the cameras, predicts the part pose, makes it
    canonical (continuous within each episode) and feeds it to the frozen policy in place of the true pose.

    mode "predicted" (default) or "true" (the same loop on the true pose: the reference). Estimation errors of every
    step of every still-running episode are kept in self.log (call track_done after each env step)."""

    def __init__(self, model, pol, syms, env, mode="predicted", deterministic=False):
        self.model, self.pol, self.env, self.mode, self.det = model, pol, env, mode, deterministic
        self.canon = Canonicalizer(syms, env.N, env.dev)
        self.alive = torch.ones(env.N, dtype=torch.bool, device=env.dev)
        self.log = []                            # (step, task, point err, centre err, rot err) of alive worlds

    def track_done(self, done):
        self.alive &= ~torch.as_tensor(done, device=self.env.dev)

    @torch.no_grad()
    def __call__(self, env):
        obs = env.observe()
        task = obs["task"]
        self.canon.reset(env.t == 0)
        if self.mode == "true":
            return policy_act(self.pol, obs, obs["part_p"], obs["part_q"], self.det)
        imgs = env.cameras.render()
        t, R = self.model.predict(imgs, obs["proprio"], task, obs.get("tactile"))
        pw, Rw = to_world(obs, t, R)
        Rc, pc = self.canon(task, Rw, pw, tcp=obs["tcp_p"].float())
        a = self.alive
        if a.any():
            Rt = quat_to_mat_t(obs["part_q"].float())
            pt, ce, ang = pose_errors(self.canon, task[a], Rc[a], pc[a], Rt[a], obs["part_p"].float()[a])
            self.log.append((int(env.t.max()), task[a].cpu(), pt.cpu(), ce.cpu(), ang.cpu(), a.nonzero()[:, 0].cpu()))
        return policy_act(self.pol, obs, pc, mat_to_quat(Rc), self.det)


def cosine_lr(step, total, base, warmup=500, final=0.05):
    if step < warmup:
        return base * (step + 1) / warmup
    u = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * u)))
