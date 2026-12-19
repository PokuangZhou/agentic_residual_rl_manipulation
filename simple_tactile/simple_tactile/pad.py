"""Host-side geometry of the sensing surface: which finger face is the tactile pad, and where its taxels are.

Everything here runs once, on the CPU MjModel, at sensor construction. The result (`PadSurface`) is expressed in
the finger body frame, so the sensor stays rigidly attached to the finger.

Auto-detection (no per-robot constants):
  * contact normal n: points from this finger towards the other finger of the gripper (the sibling body with a
    slide joint); snapped to this finger's slide-joint axis when it has one;
  * pad faces: the faces of the finger's collision boxes whose outward normal is n and which lie in the most
    advanced plane along n (within `plane_tol`): the flat surface that touches a grasped object first. Boxes set
    back from that plane (finger hulls, carriages, stops) are not part of the sensing surface;
  * rectangle: the bounding rectangle of those faces; taxels outside every face (a stepped pad) are masked out;
  * image axes: rows run from the fingertip towards the palm (the approach direction comes from the `tcp` site's
    z axis when the model has one, otherwise from the hand's centre of mass towards the pad); columns complete a
    right-handed frame (x_s, y_s, n). The image is the pad seen from inside the finger, looking out along n,
    like the camera of an optical tactile sensor.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class PadSurface:
    body_id: int
    body_name: str
    geom_ids: tuple            # collision boxes whose faces form the sensing surface
    rot: np.ndarray            # (3, 3) columns x_s, y_s, n (sensor axes) in the finger body frame
    center: np.ndarray         # (3,) centre of the sensing rectangle, on the undeformed surface, body frame
    size: tuple                # (width along x_s, height along y_s), metres
    faces: tuple               # per pad face: (centre (3,), t1 (3,), t2 (3,), half1, half2), body frame

    @property
    def normal(self) -> np.ndarray:
        return self.rot[:, 2]


def find_body(m: mujoco.MjModel, name: str) -> int:
    """Body id by exact name, or by unique suffix (entity prefixes such as 'robot/')."""
    names = [m.body(i).name for i in range(m.nbody)]
    if name in names:
        return names.index(name)
    hits = [i for i, n in enumerate(names) if n.endswith("/" + name)]
    if len(hits) != 1:
        raise ValueError(f"finger body {name!r} not found uniquely (candidates: {[names[i] for i in hits]})")
    return hits[0]


def _find_site(m: mujoco.MjModel, name: str) -> int:
    for i in range(m.nsite):
        n = m.site(i).name
        if n == name or n.endswith("/" + name):
            return i
    return -1


def _slide_axis(m, d, bid):
    """World-frame axis of the body's slide joint, or None."""
    for j in range(m.njnt):
        if m.jnt_bodyid[j] == bid and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            return d.xmat[bid].reshape(3, 3) @ m.jnt_axis[j]
    return None


def _collision_geoms(m, bid):
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]


def _geom_frame(m, g):
    """Geom pose in its body frame."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return m.geom_pos[g].copy(), R.reshape(3, 3)


def detect_pad(m: mujoco.MjModel, finger_body: str = "left_finger", normal=None, approach=None,
               approach_site: str = "tcp", plane_tol: float = 2e-4) -> PadSurface:
    """Find the tactile pad surface of `finger_body` (see the module docstring).

    normal / approach: optional overrides, in the finger body frame.
    """
    bid = find_body(m, finger_body)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    Rb = d.xmat[bid].reshape(3, 3)                 # body -> world

    if normal is None:
        mine = _collision_geoms(m, bid)
        others = [b for b in range(m.nbody) if b != bid and m.body_parentid[b] == m.body_parentid[bid]
                  and _slide_axis(m, d, b) is not None and _collision_geoms(m, b)]
        if not mine or not others:
            raise ValueError(f"cannot infer the contact normal of {finger_body!r}: pass normal=(x, y, z)")
        c_me = d.geom_xpos[mine].mean(0)
        c_other = d.geom_xpos[_collision_geoms(m, others[0])].mean(0)
        n_w = c_other - c_me
        ax = _slide_axis(m, d, bid)
        if ax is not None:                         # snap to the finger's travel axis
            n_w = np.sign(n_w @ ax) * ax
        n = Rb.T @ n_w
    else:
        n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)

    # pad faces: box faces with outward normal n, in the most advanced plane along n
    faces = []
    for g in _collision_geoms(m, bid):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        p, R = _geom_frame(m, g)
        s = m.geom_size[g]
        for i in range(3):
            for sign in (-1.0, 1.0):
                f = sign * R[:, i]
                if f @ n > 1.0 - 1e-6:
                    j, k = [a for a in range(3) if a != i]
                    c = p + sign * s[i] * R[:, i]
                    faces.append((g, float(c @ n), (c, R[:, j], R[:, k], float(s[j]), float(s[k]))))
    if not faces:
        raise ValueError(f"{finger_body!r} has no collision box face facing the other finger; pass a box pad")
    h = max(f[1] for f in faces)
    faces = [f for f in faces if f[1] >= h - plane_tol]

    # image axes: y_s from the fingertip towards the palm, x_s = y_s x n
    if approach is None:
        sid = _find_site(m, approach_site)
        if sid >= 0:
            a_w = d.site_xmat[sid].reshape(3, 3)[:, 2]
            a = Rb.T @ a_w
        else:                                      # hand centre of mass -> pad
            pad_c = np.mean([f[2][0] for f in faces], 0)
            parent = m.body_parentid[bid]
            a = Rb.T @ (d.xpos[bid] + Rb @ pad_c - d.xipos[parent])
    else:
        a = np.asarray(approach, float)
    a = a - (a @ n) * n
    if np.linalg.norm(a) < 1e-9:
        raise ValueError("approach direction is parallel to the contact normal")
    y_s = -a / np.linalg.norm(a)
    x_s = np.cross(y_s, n)
    rot = np.stack([x_s, y_s, n], 1)

    corners = []
    for _, _, (c, t1, t2, e1, e2) in faces:
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                corners.append(c + s1 * e1 * t1 + s2 * e2 * t2)
    uv = np.asarray(corners) @ rot[:, :2]
    lo, hi = uv.min(0), uv.max(0)
    center = h * n + 0.5 * (lo[0] + hi[0]) * x_s + 0.5 * (lo[1] + hi[1]) * y_s
    return PadSurface(body_id=bid, body_name=m.body(bid).name, geom_ids=tuple(sorted({f[0] for f in faces})),
                      rot=rot, center=center, size=(float(hi[0] - lo[0]), float(hi[1] - lo[1])),
                      faces=tuple(f[2] for f in faces))


def taxel_grid(pad: PadSurface, rows: int, cols: int, size=None):
    """Taxel centres on the undeformed surface (body frame, (rows*cols, 3), row-major) and the pad mask
    (rows, cols): True where the taxel centre lies on a pad face. `size` = (width, height) overrides the
    detected rectangle (same centre)."""
    W, H = pad.size if size is None else size
    x_s, y_s = pad.rot[:, 0], pad.rot[:, 1]
    u = (np.arange(cols) + 0.5) / cols * W - 0.5 * W
    v = (np.arange(rows) + 0.5) / rows * H - 0.5 * H
    V, U = np.meshgrid(v, u, indexing="ij")
    pts = pad.center + U.reshape(-1, 1) * x_s + V.reshape(-1, 1) * y_s
    inside = np.zeros(len(pts), bool)
    for c, t1, t2, e1, e2 in pad.faces:
        q = pts - c
        inside |= (np.abs(q @ t1) <= e1 + 1e-9) & (np.abs(q @ t2) <= e2 + 1e-9)
    return pts, inside.reshape(rows, cols)
