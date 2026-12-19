"""Part symmetries: a pose loss that ignores what no camera or tactile sensor can tell apart, and a canonical choice of
the equivalent poses at run time.

Rods are cylinders, identical end to end: kind "axis". The loss compares points on the rod axis (the axial angle is
unobservable and irrelevant) with an end-over-end flip about the mid-height.
Pegs (boxes) and gears: kind "discrete", a finite group of rigid symmetries g: x -> R (x - c) + c of the part frame,
found on the part geometry (pegs: the collision box, 4 elements, 8 for the square P4; gears: exact turns of the
gear mesh about its axis, Gs every 90 deg, Gm 180 deg, Gl 30 deg: the spokes / holes break the tooth-pitch symmetry,
which holds only to ~0.2 mm). The loss compares the policy's own part points, minimised over the group.

`PoseLoss` takes predicted and true part poses in one frame (the TCP frame here) and returns the symmetric point
error (m). `Canonicalizer` turns a prediction into the equivalent pose closest to a reference (the previous estimate
of the same episode, or the assembled orientation at an episode start), so the estimate does not jump between
equivalent poses from step to step.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from assembly_policy.sim.robot import quat_to_mat
from assembly_policy.sim.tasks import TASKS, load_obj, scene_pose

AXIS_POINTS = 11


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


RX_PI = np.diag([1.0, -1.0, -1.0])


def _farthest(A, B):
    """Max over A of the distance to the nearest point of B (chunked)."""
    return max(np.sqrt(((A[i:i + 512, None] - B[None]) ** 2).sum(-1)).min(1).max() for i in range(0, len(A), 512))


def _is_symmetry(P, R, c, tol, sub=None):
    """g(P) = P to `tol` (both ways). sub: a subsample of P to transform (tested against all of P, both g and g^-1)."""
    S = P if sub is None else sub
    return _farthest((S - c) @ R.T + c, P) <= tol and _farthest((S - c) @ R + c, P) <= tol


def tooth_count(V, centre_xy, band=3e-4) -> int:
    """Teeth of a gear mesh: angular clusters of the outermost vertices about the gear axis."""
    xy = V[:, :2] - centre_xy
    r = np.linalg.norm(xy, axis=1)
    a = np.sort(np.arctan2(xy[r > r.max() - band, 1], xy[r > r.max() - band, 0]))
    gaps = np.diff(np.concatenate([a, a[:1] + 2 * np.pi]))
    return int((gaps > np.radians(3)).sum())


@dataclass
class TaskSymmetry:
    task: str
    kind: str                    # "axis" | "discrete"
    points: np.ndarray           # (P, 3) loss points, part frame
    elems: list                  # [(R, c)] group elements incl. the identity: x -> R (x - c) + c
    centre: np.ndarray           # (3,) point fixed by every element (part frame): the part's geometric centre

    def describe(self) -> str:
        return f"{self.task}: {self.kind}, {len(self.elems)} elements, {len(self.points)} loss points"


def task_symmetry(robot, task: str, part_points: np.ndarray, tol=2e-5) -> TaskSymmetry:
    """part_points: the policy's part point samples of this task (part frame)."""
    t = TASKS[task]
    if t.family == "rod":
        V, _ = load_obj(t.part_asset)
        z0, z1 = V[:, 2].min(), V[:, 2].max()
        c = np.array([0.0, 0.0, 0.5 * (z0 + z1)])
        pts = np.stack([np.zeros(AXIS_POINTS), np.zeros(AXIS_POINTS), np.linspace(z0, z1, AXIS_POINTS)], 1)
        return TaskSymmetry(task, "axis", pts, [(np.eye(3), c), (RX_PI, c)], c)
    if t.family == "peg":                         # the collision box (the physics' and the renderer's geometry)
        from nist_mjlab.env import _collision_points
        m = mujoco.MjModel.from_xml_string(robot.build_xml(task))
        P = _collision_points(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part"))
        c = 0.5 * (P.min(0) + P.max(0))
        cands = [_rz(k * np.pi / 2) @ F for F in (np.eye(3), RX_PI) for k in range(4)]
        tol_g = 2e-5
    elif t.family == "gear":                      # exact turns about the gear's own axis (candidates: tooth pitches)
        P, _ = load_obj(t.part_asset)
        c = 0.5 * (P.min(0) + P.max(0))
        n = tooth_count(P, c[:2])
        cands = [_rz(2 * np.pi * k / n) @ F for F in (np.eye(3), RX_PI) for k in range(n)]
        sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 600), replace=False)]
        elems = [(R, c) for R in cands if _is_symmetry(P, R, c, tol, sub)]
        assert np.allclose(elems[0][0], np.eye(3)), "identity must be a symmetry"
        return TaskSymmetry(task, "discrete", np.asarray(part_points, float), elems, c)
    else:
        raise ValueError(f"no symmetry model for family {t.family!r}")
    elems = [(R, c) for R in cands if _is_symmetry(P, R, c, tol_g)]
    assert np.allclose(elems[0][0], np.eye(3)), "identity must be a symmetry"
    return TaskSymmetry(task, "discrete", np.asarray(part_points, float), elems, c)


def _pad(arrs, n):
    return np.stack([np.concatenate([a, np.repeat(a[:1], n - len(a), 0)]) for a in arrs])


class PoseLoss(torch.nn.Module):
    """Symmetric point error between predicted and true part poses (any common frame).

    error(R, t; R*, t*) = min_g  mean_i | R g(p_i) + t - (R* p_i + t*) |   (per sample, metres)
    """

    def __init__(self, syms: list[TaskSymmetry], device):
        super().__init__()
        P = max(len(s.points) for s in syms)
        G = max(len(s.elems) for s in syms)
        pts, w, gp, valid = [], [], [], []
        for s in syms:
            p = s.points
            n = len(p)
            pts.append(np.concatenate([p, np.zeros((P - n, 3))]))
            w.append(np.concatenate([np.full(n, 1.0 / n), np.zeros(P - n)]))
            g = [(p - c) @ R.T + c for R, c in s.elems]
            gp.append(np.stack([np.concatenate([x, np.zeros((P - n, 3))]) for x in g + [g[0]] * (G - len(g))]))
            valid.append(np.arange(G) < len(s.elems))
        f = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=device)
        self.pts, self.w, self.gpts = f(pts), f(w), f(gp)             # (T, P, 3), (T, P), (T, G, P, 3)
        self.valid = torch.tensor(np.stack(valid), device=device)     # (T, G)

    def per_element(self, task, R, t, Rt, tt):
        """(B, G) mean point distance for every symmetry element (invalid elements: +inf)."""
        true = torch.einsum("bij,bpj->bpi", Rt, self.pts[task]) + tt[:, None]             # (B, P, 3)
        pred = torch.einsum("bij,bgpj->bgpi", R, self.gpts[task]) + t[:, None, None]       # (B, G, P, 3)
        d = (pred - true[:, None]).norm(dim=-1)                                            # (B, G, P)
        e = (d * self.w[task][:, None]).sum(-1)
        return torch.where(self.valid[task], e, torch.full_like(e, float("inf")))

    def forward(self, task, R, t, Rt, tt):
        return self.per_element(task, R, t, Rt, tt).min(1).values


def _min_rotation(a, b):
    """(B, 3, 3) smallest rotations taking unit vectors a to b (antiparallel: half turn about an axis normal to a)."""
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    v = torch.cross(a, b, dim=-1)
    c = (a * b).sum(-1, keepdim=True)
    anti = c[:, 0] < -1 + 1e-6
    K = torch.zeros(a.shape[0], 3, 3, device=a.device, dtype=a.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K = K - K.transpose(1, 2)
    I = torch.eye(3, device=a.device, dtype=a.dtype).expand_as(K)
    R = I + K + K @ K / (1 + c[..., None]).clamp_min(1e-6)
    if anti.any():
        n = torch.cross(a[anti], torch.tensor([1.0, 0, 0], device=a.device, dtype=a.dtype).expand_as(a[anti]), dim=-1)
        n2 = torch.cross(a[anti], torch.tensor([0, 1.0, 0], device=a.device, dtype=a.dtype).expand_as(a[anti]), dim=-1)
        n = torch.where(n.norm(dim=-1, keepdim=True) > 1e-3, n, n2)
        n = n / n.norm(dim=-1, keepdim=True)
        R[anti] = 2 * n[:, :, None] * n[:, None, :] - I[anti]
    return R


class Canonicalizer:
    """Per-env choice among the equivalent poses of a prediction, continuous within an episode (world frame).

    discrete: the group element g whose pose (R g, t + R (c - R_g c)) is closest to the reference pose (point error).
    axis:     the end (flip) whose axis is closer to the reference axis, and the axial angle obtained by turning the
              reference frame minimally onto the predicted axis. Given the TCP position, the end then follows the
              gripper: the label flips when the TCP is more than TCP_MARGIN onto the rod's -z half. The frozen rods
              policy grasps rods on their +z half (93-100% of grasped start states) and fails when told the other end
              is the bottom (79% vs 98.8% with the true pose); the end of a perfect cylinder is not observable, and
              this rule matches the true-pose success (98.9% vs 98.7%, 2560 episodes; goal-referenced end: 93.5%).
    Reference: the previous canonical estimate of the env, or the assembled orientation at an episode start."""

    TCP_MARGIN = 0.005

    def __init__(self, syms: list[TaskSymmetry], n_envs: int, device):
        self.loss = PoseLoss(syms, device)
        self.axis = torch.tensor([s.kind == "axis" for s in syms], device=device)
        G = self.loss.gpts.shape[1]
        Rg, cg = [], []
        for s in syms:
            el = s.elems + [s.elems[0]] * (G - len(s.elems))
            Rg.append(np.stack([R for R, _ in el])); cg.append(np.stack([c for _, c in el]))
        f = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=device)
        self.Rg, self.cg = f(Rg), f(cg)                                  # (T, G, 3, 3), (T, G, 3)
        self.centre = f([s.centre for s in syms])                        # (T, 3), fixed by every element
        goal = [quat_to_mat(scene_pose(TASKS[s.task].part_scene)[1]) for s in syms]
        self.goal_R = f(goal)
        self.ref_R = torch.zeros(n_envs, 3, 3, device=device)
        self.ref_p = torch.zeros(n_envs, 3, device=device)
        self.has_ref = torch.zeros(n_envs, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.has_ref[ids] = False

    @torch.no_grad()
    def __call__(self, task, R, t, ids=None, tcp=None):
        """task (n,), predicted world pose R (n, 3, 3), t (n, 3) of the envs `ids` (default: all) -> canonical (R, t),
        which become those envs' references. tcp (n, 3): world TCP position (rods: the end follows the gripper)."""
        N = R.shape[0]
        ids = torch.arange(N, device=R.device) if ids is None else ids
        ar = torch.arange(N, device=R.device)
        c0 = self.centre[task]
        has = self.has_ref[ids]
        refR = torch.where(has[:, None, None], self.ref_R[ids], self.goal_R[task])
        # at an episode start the reference is the assembled orientation placed at the predicted centre, so only the
        # orientation decides
        refp = torch.where(has[:, None], self.ref_p[ids],
                           t + torch.einsum("nij,nj->ni", R, c0) - torch.einsum("nij,nj->ni", refR, c0))
        # candidate poses for every element: R_k = R Rg_k, t_k = t + R (c_k - Rg_k c_k)
        Rg, cg = self.Rg[task], self.cg[task]                                         # (N, G, 3, 3), (N, G, 3)
        Rk = torch.einsum("nij,ngjk->ngik", R, Rg)
        tk = t[:, None] + torch.einsum("nij,ngj->ngi", R, cg - torch.einsum("ngij,ngj->ngi", Rg, cg))
        p, w = self.loss.pts[task], self.loss.w[task]                                 # (N, P, 3), (N, P)
        cand = torch.einsum("ngij,npj->ngpi", Rk, p) + tk[:, :, None]                 # (N, G, P, 3)
        ref = torch.einsum("nij,npj->npi", refR, p) + refp[:, None]                   # (N, P, 3)
        e = ((cand - ref[:, None]).norm(dim=-1) * w[:, None]).sum(-1)                 # (N, G)
        e = torch.where(self.loss.valid[task], e, torch.full_like(e, float("inf")))
        k = e.argmin(1)
        Rc, tc = Rk[ar, k], tk[ar, k]
        ax = self.axis[task]
        if ax.any():                      # rods: keep the reference's axial angle, turned onto the predicted axis
            z = Rc[ax][:, :, 2]
            M = _min_rotation(refR[ax][:, :, 2], z)
            # the frame is carried from step to step, so rebuild it as an exact rotation on the predicted axis: without
            # this, float32 rounding compounds through M @ refR and diverges (1e26, then NaN, in ~70 noisy steps)
            x = (M @ refR[ax])[:, :, 0]
            x = x - (x * z).sum(-1, keepdim=True) * z
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            Rc[ax] = torch.stack([x, torch.cross(z, x, dim=-1), z], -1)
            if tcp is not None:           # rods: flip the end when the gripper is clearly on the -z half
                c = c0[ax]
                proj = (Rc[ax][:, :, 2] * (tcp[ax] - tc[ax] - torch.einsum("nij,nj->ni", Rc[ax], c))).sum(-1)
                flip = proj < -self.TCP_MARGIN
                F = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=R.device))
                Rf = Rc[ax] @ F
                tf = tc[ax] + torch.einsum("nij,nj->ni", Rc[ax], c - c @ F.T)
                Rc[ax] = torch.where(flip[:, None, None], Rf, Rc[ax])
                tc[ax] = torch.where(flip[:, None], tf, tc[ax])
        self.ref_R[ids], self.ref_p[ids] = Rc, tc
        self.has_ref[ids] = True
        return Rc, tc
