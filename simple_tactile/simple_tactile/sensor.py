"""Binary raycast tactile sensor on one gripper finger, for MuJoCo Warp (mjlab) on the GPU.

Each taxel casts one ray from `start_depth` inside the undeformed pad surface along the outward contact normal.
The ray is the segment [0, start_depth + tolerance]; a taxel is in contact (1) when that segment meets any
non-robot collision geom, i.e. when the first intersection along the ray lies at most `tolerance` beyond the
undeformed surface. The test clips the segment against the solid (entry and exit), so a taxel whose ray starts
inside a deeply penetrating object still reads 1, unlike a first-surface-hit ray query.

Geometry is the collision geometry the physics uses: primitives analytically, meshes through the convex hull
MuJoCo collides with (`mesh_graph`). The robot's own geoms (its whole kinematic tree) are excluded, as are geoms
that cannot collide with the pad (contype / conaffinity, <exclude> pairs).

One Warp kernel, one thread per (world, taxel), no host synchronization; the kernels only read MuJoCo Warp Data,
so they never change the simulation. `update(dt)` can be captured in a CUDA graph after every physics substep: a
one-thread kernel advances the sensor clock and the cast runs only when a frame is due (`update_hz`), through a
CUDA conditional node when captured.

Output `image`: float32 (num_envs, 1, rows, cols), 0 = no contact, 1 = contact; a zero-copy torch view that every
cast overwrites in place (clone it to keep a frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from .pad import PadSurface, detect_pad, taxel_grid

wp.set_module_options({"enable_backward": False})

_PLANE, _SPHERE, _CAPSULE, _ELLIPSOID, _CYLINDER, _BOX, _MESH = (int(mujoco.mjtGeom.mjGEOM_PLANE),
    int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_MESH))
SUPPORTED = {_PLANE, _SPHERE, _CAPSULE, _ELLIPSOID, _CYLINDER, _BOX, _MESH}


@dataclass
class TactileSensorCfg:
    finger_body: str = "left_finger"       # body of the one sensorized finger (exact name or suffix after a prefix)
    resolution: tuple = (32, 32)           # (rows, cols)
    update_hz: float | None = 30.0         # frames per second of simulated time; None / 0: every update() call
    start_depth: float = 1.0e-3            # ray origins this far inside the undeformed surface (m)
    tolerance: float = 2.0e-4              # contact if the object is at most this far outside the surface (m)
    size: tuple | None = None              # (width, height) of the taxel grid in m; None: the detected pad
    mask_outside_pad: bool = True          # taxels whose centre is off every pad face always read 0
    normal: tuple | None = None            # outward contact normal (finger body frame); None: auto
    approach: tuple | None = None          # palm -> fingertip direction (finger body frame); None: auto
    collision_filter: bool = True          # only geoms that can collide with the pad
    exclude_bodies: tuple = field(default_factory=tuple)   # extra body names to ignore


# ------------------------------------------------------------------------------------------------ warp
@wp.func
def _half(num: float, den: float, t: wp.vec2) -> wp.vec2:
    """Keep {s in [t0, t1] : den * s <= num}."""
    if wp.abs(den) < 1.0e-12:
        if num < 0.0:
            return wp.vec2(1.0, -1.0)
        return t
    s = num / den
    if den > 0.0:
        return wp.vec2(t[0], wp.min(t[1], s))
    return wp.vec2(wp.max(t[0], s), t[1])


@wp.func
def _quad(a: float, b: float, c: float, t: wp.vec2) -> wp.vec2:
    """Keep {s in [t0, t1] : a s^2 + 2 b s + c <= 0}, a >= 0."""
    if a < 1.0e-12:
        return _half(-c, 2.0 * b, t)
    disc = b * b - a * c
    if disc < 0.0:
        return wp.vec2(1.0, -1.0)
    sq = wp.sqrt(disc)
    return wp.vec2(wp.max(t[0], (-b - sq) / a), wp.min(t[1], (-b + sq) / a))


@wp.func
def _box(o: wp.vec3, d: wp.vec3, s: wp.vec3, t: wp.vec2) -> wp.vec2:
    for i in range(3):
        t = _half(s[i] - o[i], d[i], t)
        t = _half(s[i] + o[i], -d[i], t)
    return t


@wp.func
def _sphere(o: wp.vec3, d: wp.vec3, r: float, t: wp.vec2) -> wp.vec2:
    return _quad(wp.dot(d, d), wp.dot(o, d), wp.dot(o, o) - r * r, t)


@wp.func
def _cyl(o: wp.vec3, d: wp.vec3, r: float, h: float, t: wp.vec2) -> wp.vec2:
    t = _half(h - o[2], d[2], t)
    t = _half(h + o[2], -d[2], t)
    return _quad(d[0] * d[0] + d[1] * d[1], o[0] * d[0] + o[1] * d[1], o[0] * o[0] + o[1] * o[1] - r * r, t)


@wp.func
def _overlap(gtype: int, size: wp.vec3, mesh: int, hull_adr: wp.array(dtype=int), hull_num: wp.array(dtype=int),
             hull_plane: wp.array(dtype=wp.vec4), o: wp.vec3, d: wp.vec3, seg: float) -> bool:
    """Does the segment o + s d, s in [0, seg] (geom frame) meet the solid geom?"""
    t = wp.vec2(0.0, seg)
    if gtype == 6:      # box
        t = _box(o, d, size, t)
    elif gtype == 7:    # mesh: convex hull planes n.x <= c
        if mesh < 0:
            return False
        a = hull_adr[mesh]
        for p in range(a, a + hull_num[mesh]):
            pl = hull_plane[p]
            nn = wp.vec3(pl[0], pl[1], pl[2])
            t = _half(pl[3] - wp.dot(nn, o), wp.dot(nn, d), t)
            if t[0] > t[1]:
                return False
    elif gtype == 5:    # cylinder
        t = _cyl(o, d, size[0], size[1], t)
    elif gtype == 2:    # sphere
        t = _sphere(o, d, size[0], t)
    elif gtype == 0:    # plane: half-space z <= 0 (infinite, as in collision)
        t = _half(-o[2], d[2], t)
    elif gtype == 3:    # capsule = cylinder U two spheres
        tc = _cyl(o, d, size[0], size[1], t)
        if tc[0] <= tc[1]:
            return True
        tc = _sphere(o - wp.vec3(0.0, 0.0, size[1]), d, size[0], t)
        if tc[0] <= tc[1]:
            return True
        t = _sphere(o + wp.vec3(0.0, 0.0, size[1]), d, size[0], t)
    elif gtype == 4:    # ellipsoid
        os = wp.cw_div(o, size)
        ds = wp.cw_div(d, size)
        t = _quad(wp.dot(ds, ds), wp.dot(os, ds), wp.dot(os, os) - 1.0, t)
    else:
        return False
    return t[0] <= t[1]


@wp.kernel
def _cast(geom_type: wp.array(dtype=int), geom_dataid: wp.array2d(dtype=int), geom_size: wp.array2d(dtype=wp.vec3),
          geom_rbound: wp.array2d(dtype=float), hull_adr: wp.array(dtype=int), hull_num: wp.array(dtype=int),
          hull_plane: wp.array(dtype=wp.vec4), xpos: wp.array2d(dtype=wp.vec3), xmat: wp.array2d(dtype=wp.mat33),
          geom_xpos: wp.array2d(dtype=wp.vec3), geom_xmat: wp.array2d(dtype=wp.mat33), body: int,
          origin: wp.array(dtype=wp.vec3), pixel: wp.array(dtype=int), normal: wp.vec3, seg: float,
          cand: wp.array(dtype=int), due: wp.array(dtype=int), gate: wp.array(dtype=int),
          out: wp.array2d(dtype=float)):
    w, k = wp.tid()
    if due[0] == 0 and gate[w] == 0:
        return
    R = xmat[w, body]
    o = xpos[w, body] + R @ origin[k]
    d = R @ normal
    hit = float(0.0)
    for c in range(cand.shape[0]):
        g = cand[c]
        p = geom_xpos[w, g]
        rb = geom_rbound[w % geom_rbound.shape[0], g]
        if rb > 0.0:      # bounding sphere vs segment (planes have rbound 0)
            s = wp.clamp(wp.dot(p - o, d), 0.0, seg)
            q = o + s * d - p
            if wp.dot(q, q) > rb * rb:
                continue
        MT = wp.transpose(geom_xmat[w, g])
        if _overlap(geom_type[g], geom_size[w % geom_size.shape[0], g], geom_dataid[w % geom_dataid.shape[0], g],
                    hull_adr, hull_num, hull_plane, MT @ (o - p), MT @ d, seg):
            hit = 1.0
            break
    out[w, pixel[k]] = hit


@wp.kernel
def _tick(clock: wp.array(dtype=wp.float64), dt: wp.float64, period: wp.float64, due: wp.array(dtype=int),
          count: wp.array(dtype=int)):
    """clock[0]: sensor time; clock[1]: time of the next frame. due[0] = 1 when a frame is due."""
    t = clock[0] + dt
    clock[0] = t
    if t >= clock[1] - wp.float64(1.0e-9):
        due[0] = 1
        count[0] = count[0] + 1
        nxt = clock[1] + period
        if nxt <= t:
            nxt = t + period
        clock[1] = nxt
    else:
        due[0] = 0


# ------------------------------------------------------------------------------------------------ host
def hull_planes(m: mujoco.MjModel, mesh_ids=None):
    """Outward planes (n, c), n.x <= c, of the convex hull of each mesh in its geom frame (MuJoCo's collision
    hull, `mesh_graph`). Returns adr (nmesh,), num (nmesh,), planes (P, 4), and the meshes that have no usable
    hull (no graph and non-convex faces; num = 0, they never register contact)."""
    mesh_ids = range(m.nmesh) if mesh_ids is None else mesh_ids
    adr, num = np.zeros(m.nmesh, np.int32), np.zeros(m.nmesh, np.int32)
    planes, bad = [], []
    for i in mesh_ids:
        V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(np.float64)
        ga = m.mesh_graphadr[i]
        if ga >= 0:
            nv, nf = m.mesh_graph[ga], m.mesh_graph[ga + 1]
            F = m.mesh_graph[ga + 2 + 2 * nv + nv + 3 * nf: ga + 2 + 2 * nv + nv + 6 * nf].reshape(nf, 3)
        else:      # no hull graph: the mesh faces (convex meshes)
            F = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        ok = np.linalg.norm(n, axis=1) > 1e-18
        n, F = n[ok] / np.linalg.norm(n[ok], axis=1, keepdims=True), F[ok]
        flip = (n * (V[F[:, 0]] - V.mean(0))).sum(1) < 0     # orient outward (the centroid is inside)
        n[flip] = -n[flip]
        # supporting plane along each face normal: every vertex lies behind it even when the normal of a sliver
        # face is slightly off (the intersection is then a hair larger than the hull, never smaller)
        c = (V @ n.T).max(0)
        if ga < 0:      # mesh faces of a possibly non-convex mesh: keep the faces that lie on their plane
            on_hull = c - (n * V[F[:, 0]]).sum(1) < 1e-5
            n, c = n[on_hull], c[on_hull]
        if len(n) < 4:
            bad.append(i)
            continue
        pl = np.unique(np.round(np.c_[n, c], 9), axis=0)
        adr[i], num[i] = sum(len(p) for p in planes), len(pl)
        planes.append(pl)
    P = np.concatenate(planes) if planes else np.zeros((1, 4))
    return adr, num, P, bad


def _wp(model):
    return getattr(model, "struct", model)


class TactileSensor:
    """See the module docstring. mj_model: the compiled host model; model / data: MuJoCo Warp Model / Data
    (e.g. `sim.wp_model`, `sim.wp_data` of an mjlab Simulation)."""

    def __init__(self, cfg: TactileSensorCfg, mj_model: mujoco.MjModel, model, data, device: str | None = None):
        self.cfg = cfg
        self.mj_model, self.model, self.data = mj_model, model, data
        self.device = str(device or data.qpos.device)
        self.N = int(data.nworld)
        m = mj_model
        rows, cols = cfg.resolution
        self.rows, self.cols = int(rows), int(cols)
        self.pad: PadSurface = detect_pad(m, cfg.finger_body, cfg.normal, cfg.approach)
        self.size = tuple(cfg.size) if cfg.size is not None else self.pad.size
        self.pitch = (self.size[0] / self.cols, self.size[1] / self.rows)       # (along columns, along rows)
        pts, inside = taxel_grid(self.pad, self.rows, self.cols, self.size)
        mask = inside if cfg.mask_outside_pad else np.ones_like(inside)
        active = np.nonzero(mask.ravel())[0]
        n = self.pad.normal
        self.seg = float(cfg.start_depth + cfg.tolerance)
        self.taxel_pos = pts                                                     # (rows*cols, 3) body frame

        # candidate geoms: collision geoms outside the robot's kinematic tree that can touch the pad
        bid = self.pad.body_id
        root = m.body_rootid[bid]
        excl = {m.exclude_signature[i] for i in range(m.nexclude)}
        extra = {i for i in range(m.nbody) for nm in cfg.exclude_bodies
                 if m.body(i).name == nm or m.body(i).name.endswith("/" + nm)}
        pads = self.pad.geom_ids
        cand, skipped = [], []
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.body_rootid[b] == root or b in extra:
                continue
            if cfg.collision_filter and not any((m.geom_contype[g] & m.geom_conaffinity[p]) or
                                                (m.geom_contype[p] & m.geom_conaffinity[g]) for p in pads):
                continue
            if ((min(b, bid) << 16) + max(b, bid)) in excl:
                continue
            if int(m.geom_type[g]) not in SUPPORTED:
                skipped.append(g)
                continue
            cand.append(g)
        if skipped:
            print(f"[simple_tactile] ignoring {len(skipped)} geoms of unsupported type (hfield / sdf / flex)")
        self.candidates = np.asarray(cand, np.int32)
        # hulls of every mesh: per-world geom_dataid may point a candidate geom at any mesh (mjlab slot scenes)
        adr, num, P, bad = hull_planes(m)
        used = {int(x) for x in np.unique(wp.to_torch(_wp(model).geom_dataid).cpu().numpy()[:, cand])} \
            if len(cand) else set()
        if used & set(bad):
            print(f"[simple_tactile] meshes without a convex hull are ignored: "
                  f"{[m.mesh(i).name for i in sorted(used & set(bad))]}")

        dev = self.device
        self._hull = (wp.array(adr, dtype=int, device=dev), wp.array(num, dtype=int, device=dev),
                      wp.array(P.astype(np.float32), dtype=wp.vec4, device=dev))
        self._origin = wp.array((pts[active] - cfg.start_depth * n).astype(np.float32), dtype=wp.vec3, device=dev)
        self._pixel = wp.array(active.astype(np.int32), dtype=int, device=dev)
        self._normal = wp.vec3(*n.astype(np.float32))
        self._cand = wp.array(self.candidates if len(cand) else np.zeros(0, np.int32), dtype=int, device=dev)
        self._out = wp.zeros((self.N, self.rows * self.cols), dtype=float, device=dev)
        self._clock = wp.zeros(2, dtype=wp.float64, device=dev)
        self._due = wp.zeros(1, dtype=int, device=dev)
        self._count = wp.zeros(1, dtype=int, device=dev)
        self._one = wp.ones(1, dtype=int, device=dev)
        self._zero = wp.zeros(1, dtype=int, device=dev)
        self._gate = wp.zeros(self.N, dtype=int, device=dev)
        self._nogate = wp.zeros(self.N, dtype=int, device=dev)
        self._period = 0.0 if not cfg.update_hz else 1.0 / float(cfg.update_hz)
        self.reset_clock()
        self.image = wp.to_torch(self._out).view(self.N, 1, self.rows, self.cols)
        self.mask = torch.as_tensor(mask, device=dev)
        self._gate_t = wp.to_torch(self._gate)

    # -------------------------------------------------------------------------------------------- casting
    def _launch(self, due, gate):
        m, d = _wp(self.model), self.data
        if len(self.candidates) == 0 or self._pixel.shape[0] == 0:
            return
        wp.launch(_cast, dim=(self.N, self._pixel.shape[0]), device=self.device,
                  inputs=[m.geom_type, m.geom_dataid, m.geom_size, m.geom_rbound, *self._hull, d.xpos, d.xmat,
                          d.geom_xpos, d.geom_xmat, self.pad.body_id, self._origin, self._pixel, self._normal,
                          self.seg, self._cand, due, gate, self._out])

    def update(self, dt: float) -> None:
        """Advance the sensor clock by dt (one physics step) and cast if a frame is due. CUDA-graph capturable;
        call it after every physics step. Uses the poses of the last kinematics pass (mj_step computes them at the
        start of the step, so a frame lags the state by one physics step)."""
        wp.launch(_tick, dim=1, inputs=[self._clock, float(dt), float(self._period), self._due, self._count],
                  device=self.device)
        if wp.get_device(self.device).is_capturing:
            wp.capture_if(self._due, on_true=lambda: self._launch(self._due, self._nogate))
        else:
            self._launch(self._due, self._nogate)     # the kernel exits at once when no frame is due

    def cast(self, env_ids=None, kinematics: bool = False) -> torch.Tensor:
        """Cast now (outside the schedule) for all worlds or `env_ids`; kinematics=True first recomputes body and
        geom poses from qpos (mjwarp.kinematics; reads only qpos, writes only pose fields). Returns `image`."""
        if kinematics:
            mjwarp.kinematics(_wp(self.model), self.data)
        if env_ids is None:
            self._launch(self._one, self._nogate)
        else:
            self._gate_t.zero_()
            self._gate_t[torch.as_tensor(env_ids, device=self._gate_t.device, dtype=torch.long)] = 1
            self._launch(self._zero, self._gate)
        return self.image

    def reset_clock(self) -> None:
        """Sensor time 0; the first scheduled frame is due one period later (every call if update_hz is None)."""
        self._clock.assign(np.array([0.0, self._period]))
        self._count.zero_(); self._due.zero_()

    # -------------------------------------------------------------------------------------------- info
    @property
    def frames(self) -> int:
        """Scheduled frames cast so far (host sync)."""
        return int(self._count.numpy()[0])

    def describe(self) -> dict:
        m = self.mj_model
        return dict(finger=self.pad.body_name, pad_geoms=[m.geom(g).name or str(g) for g in self.pad.geom_ids],
                    resolution=(self.rows, self.cols), size_mm=tuple(round(1e3 * s, 3) for s in self.size),
                    pitch_mm=tuple(round(1e3 * p, 3) for p in self.pitch), active_taxels=int(self._pixel.shape[0]),
                    normal_body=self.pad.normal.round(4).tolist(), rows_axis_body=self.pad.rot[:, 1].round(4).tolist(),
                    candidates=len(self.candidates), update_hz=self.cfg.update_hz,
                    start_depth_mm=1e3 * self.cfg.start_depth, tolerance_mm=1e3 * self.cfg.tolerance)
