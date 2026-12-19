"""RGB cameras for the NIST GPU env (MuJoCo Warp batch renderer): wrist, global (overview) and a per-task fixed close-up.

All three cameras are added to the scene (`CameraRigCfg.add_to_spec`, called by `NistGpuEnv(cameras=...)` before the
scene is compiled; cameras do not touch the physics). Only the cameras of `CameraRigCfg.active` are rendered.

  wrist    on the gripper housing (robot-specific mount, `WRIST_MOUNTS`), looking at the point between the
           fingertips; it moves with the gripper.
  global   fixed in the world, opposite the robot, 45 deg down: the board (mounting plate) just fills the frame.
  closeup  fixed in the world, one pose per task: the insertion close-up of `nist_mjlab.showcase` (look at the
           assembled part, azimuth / elevation / distance chosen by segmentation renders so that the part and the
           fixture are visible and the arm is not), made square. The model holds one close-up camera; its world
           pose is written per world, from the world's task, before every render.

`CameraRig.render()` renders the active cameras of every world after recomputing the kinematics of the current state
(the env's control-step graph leaves the pose fields one substep behind) and returns uint8 (N, 3, H, W) tensors.
Images are rendered from the collision geometry the physics uses (geom groups 0-3).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mujoco_warp._src import bvh as _bvh

CAMERAS = ("wrist", "global", "closeup")
DATA_DIR = Path(__file__).resolve().parent / "data"

# wrist mount per robot, in the gripper body ("hand") frame: (camera position, look-at point, up hint)
#   reBot hand frame: x = approach (palm -> fingertips, origin at the fingertip end), y = finger closing axis.
#   Housing: x -107..-73 mm, |z| <= 34 mm; fingers x -83..0 mm. The camera sits 26 mm above the housing face on +z,
#   looking at the point 5 mm behind the fingertip end (5 mm beyond the TCP), with the palm at the image top.
WRIST_MOUNTS = {
    "rebot": ((-0.095, 0.0, 0.060), (-0.005, 0.0, 0.0), (-1.0, 0.0, 0.0)),
}
# global camera: viewing direction (world frame), opposite the robot base and 45 deg down; its distance and aim are
# fitted so that the board's top face just fills the square frame (GLOBAL_MARGIN of the half field of view)
GLOBAL_DIR = (-1.0, 0.0, -1.0)
GLOBAL_MARGIN = 0.97


def look_at(pos, target, up) -> np.ndarray:
    """Camera rotation (columns x = image right, y = image up, z = backwards: MuJoCo cameras look along -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    y = np.asarray(up, float) - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1)


def fit_view(points, direction, fovy, margin=0.97, up=(0.0, 0.0, 1.0)):
    """(position, look-at) of a camera looking along `direction` whose square frame (vertical field of view `fovy`
    deg) just contains `points` (centred; the farthest point at `margin` of the half field of view)."""
    P = np.asarray(points, float)
    f = np.asarray(direction, float) / np.linalg.norm(direction)
    R = look_at(np.zeros(3), f, up)
    right, upv = R[:, 0], R[:, 1]
    tan_h = math.tan(math.radians(fovy) / 2) * margin
    look = P.mean(0)

    def extent(look, d):
        pos = look - d * f
        rel = P - pos
        depth = rel @ f
        return (rel @ right) / depth, (rel @ upv) / depth

    d = 1.0
    for _ in range(60):
        x, y = extent(look, d)
        look = look + d * (0.5 * (x.max() + x.min())) * right + d * (0.5 * (y.max() + y.min())) * upv   # centre
        x, y = extent(look, d)
        d *= max(np.abs(x).max(), np.abs(y).max()) / tan_h                                              # fit
    return look - d * f, look


def board_corners():
    """The four corners of the board's top face (world frame)."""
    from assembly_policy.sim.tasks import BOARD_CENTER_WORLD_X, BOARD_HALF, BOARD_TOP_WORLD_Z
    return np.array([[BOARD_CENTER_WORLD_X + sx * BOARD_HALF, sy * BOARD_HALF, BOARD_TOP_WORLD_Z]
                     for sx in (-1, 1) for sy in (-1, 1)])


def mat_to_quat(R) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return q


def _basis(az, el):          # MuJoCo free camera (as nist_mjlab.showcase)
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    return f, np.cross(f, up), up


@dataclass
class CameraRigCfg:
    active: tuple = ("wrist", "closeup")            # cameras to render (all three are in the model)
    resolution: dict = field(default_factory=lambda: {"wrist": (128, 128), "closeup": (128, 128), "global": (256, 256)})
    fovy: dict = field(default_factory=lambda: {"wrist": 75.0, "closeup": 50.0, "global": 55.0})
    closeup_dists: tuple = (0.20, 0.26)              # candidate distances of the close-up search (showcase: 0.2, 0.26)

    def __post_init__(self):
        self.active = tuple(self.active)
        bad = [c for c in self.active if c not in CAMERAS]
        if bad or not self.active:
            raise ValueError(f"unknown / no cameras {self.active}; choose from {CAMERAS}")

    # ------------------------------------------------------------------ called by NistGpuEnv
    def add_to_spec(self, spec: mujoco.MjSpec, robot) -> None:
        if robot.name not in WRIST_MOUNTS:
            raise NotImplementedError(f"no wrist camera mount for robot {robot.name!r}")
        pos, target, up = WRIST_MOUNTS[robot.name]
        hand = spec.body("robot/hand")
        hand.add_camera(name="wrist", pos=list(pos), quat=list(mat_to_quat(look_at(pos, target, up))),
                        fovy=self.fovy["wrist"])
        gp, gt = fit_view(board_corners(), GLOBAL_DIR, self.fovy["global"], GLOBAL_MARGIN)
        spec.worldbody.add_camera(name="global", pos=list(gp), quat=list(mat_to_quat(look_at(gp, gt, (0, 0, 1)))),
                                  fovy=self.fovy["global"])
        # placeholder pose: the close-up's world pose is written per world (task) before each render
        spec.worldbody.add_camera(name="closeup", pos=[0.5, -0.3, 0.3], quat=[1, 0, 0, 0], fovy=self.fovy["closeup"])

    def build(self, env) -> "CameraRig":
        return CameraRig(self, env)


# ------------------------------------------------------------------------------------------------ close-up views
def _body_classes(m):
    """Per body: 1 part, 2 fixture, 3 gripper (hand and fingers), 4 rest of the robot, 0 other (as the showcase)."""
    cls = np.zeros(m.nbody, np.int8)
    base = m.body_parentid[m.jnt_bodyid[0]]
    for b in range(m.nbody):
        a = b
        while a not in (0, base):
            a = m.body_parentid[a]
        if a == base:
            cls[b] = 4
    for name, c in (("part", 1), ("fixture", 2), ("hand", 3), ("left_finger", 3), ("right_finger", 3)):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        for k in range(m.nbody):
            a = k
            while a not in (0, b):
                a = m.body_parentid[a]
            if b >= 0 and a == b:
                cls[k] = c
    return cls


def closeup_view(robot, task: str, bank_dir, fovy: float, dists=(0.20, 0.26), n_states=8, seed=0):
    """(camera position, rotation) of the task's close-up: the showcase insertion close-up (24 azimuths x 2 elevations x
    len(dists) distances, scored on segmentation renders: part and fixture visible, arm hidden), square at `fovy`.

    Scored states: near-mating and partially inserted states of the task's training bank (the robot holding the part
    at the fixture) and the same states with the part moved to its assembled pose."""
    from assembly_policy.sim.robot import quat_to_mat
    from assembly_policy.sim.tasks import TASKS, scene_pose
    m = mujoco.MjModel.from_xml_string(robot.build_xml(task))
    m.vis.global_.fovy = fovy
    d = mujoco.MjData(m)
    bank = np.load(Path(bank_dir) / f"{task}_train.npz")
    rng = np.random.default_rng(seed)
    fam = bank["family"]
    idx = np.concatenate([rng.choice(np.nonzero(fam == f)[0], n_states // 2, replace=False) for f in (3, 4)])
    pq = robot.arm_dof + 2
    t = TASKS[task]
    ppos, pquat = scene_pose(t.part_scene)
    states = []
    for i in idx:
        q = bank["states"][i, 1:1 + m.nq].copy()
        states.append(q)
        q2 = q.copy(); q2[pq:pq + 3] = ppos; q2[pq + 3:pq + 7] = pquat
        states.append(q2)
    look = (ppos + np.asarray(t.keypoints) @ quat_to_mat(pquat).T).mean(0) + np.array([0.0, 0.0, 0.002])
    cls = _body_classes(m)
    geom_cls = cls[m.geom_bodyid]
    opt = mujoco.MjvOption()
    opt.geomgroup[:4] = 1
    r = mujoco.Renderer(m, 96, 96)
    r.enable_segmentation_rendering()
    best = None
    try:
        for el in (-18.0, -32.0):
            for dist in dists:
                for az in np.arange(0.0, 360.0, 15.0):
                    cam = mujoco.MjvCamera()
                    cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
                    score = 0.0
                    for q in states:
                        d.qpos[:] = q; mujoco.mj_forward(m, d)
                        r.update_scene(d, camera=cam, scene_option=opt)
                        seg = r.render()
                        ids, typ = seg[..., 0], seg[..., 1]
                        g = np.where((typ == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0), ids, -1)
                        c = np.where(g >= 0, geom_cls[np.clip(g, 0, None)], 0)
                        n = c.size
                        score += 3.0 * min((c == 1).sum() / n, 0.04) / 0.04 + 1.0 * min((c == 2).sum() / n, 0.08) / 0.08 \
                            - 4.0 * (c == 4).sum() / n - 0.5 * max(0.0, (c == 3).sum() / n - 0.25)
                    score -= 0.1 * (el < -25)
                    if best is None or score > best[0]:
                        best = (score / len(states), az, el, dist)
    finally:
        r.close()
    _, az, el, dist = best
    f, right, up = _basis(az, el)
    pos = look - dist * f
    R = np.stack([right, up, -f], 1)
    return pos, R, dict(lookat=look.tolist(), azimuth=float(az), elevation=float(el), distance=float(dist),
                        score=float(best[0]))


def closeup_table(robot, tasks, bank_dir, fovy, dists) -> dict:
    """Per-task close-up poses, cached in pose_predictor/data/closeup_<robot>.json (keyed by fovy and distances)."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"closeup_{robot.name}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = lambda t: f"{t}|fovy={fovy:g}|dists={','.join(f'{x:g}' for x in dists)}"
    changed = False
    for t in tasks:
        if key(t) not in cache:
            pos, R, info = closeup_view(robot, t, bank_dir, fovy, dists)
            cache[key(t)] = dict(pos=pos.tolist(), R=R.tolist(), **info)
            changed = True
    if changed:
        path.write_text(json.dumps(cache, indent=1))
    return {t: (np.asarray(cache[key(t)]["pos"]), np.asarray(cache[key(t)]["R"])) for t in tasks}


# ------------------------------------------------------------------------------------------------ rig
class CameraRig:
    """Renders the active cameras of every world of a NistGpuEnv (MuJoCo Warp ray-traced RGB)."""

    def __init__(self, cfg: CameraRigCfg, env):
        self.cfg, self.env = cfg, env
        m = env.mj_model
        self.cam_id = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMERAS}
        assert all(i >= 0 for i in self.cam_id.values()), self.cam_id
        order = sorted(cfg.active, key=lambda c: self.cam_id[c])      # render-context order = model order
        self.order = order
        self.res = {c: tuple(cfg.resolution[c]) for c in order}          # (width, height)
        active = [False] * m.ncam
        for c in order:
            active[self.cam_id[c]] = True
        self.rc = mjwarp.create_render_context(
            m, nworld=env.N, cam_res=[self.res[c] for c in order], render_rgb=True, render_depth=False,
            render_seg=False, enabled_geom_groups=[0, 1, 2, 3], use_shadows=False, cam_active=active)
        adr = self.rc.rgb_adr.numpy()
        self.adr = {c: int(adr[k]) for k, c in enumerate(order)}
        dev = env.dev
        self.closeup = None
        if "closeup" in order:
            from nist_mjlab.tasks import BANK_DIR
            bank_dir = BANK_DIR if env.robot.name == "franka" else env.robot.bank_dir
            tab = closeup_table(env.robot, env.task_names, bank_dir, cfg.fovy["closeup"], cfg.closeup_dists)
            self.closeup = (torch.tensor(np.stack([tab[t][0] for t in env.task_names]), dtype=torch.float32, device=dev),
                            torch.tensor(np.stack([tab[t][1] for t in env.task_names]), dtype=torch.float32, device=dev))
        d = env.sim.wp_data
        self._cam_xpos, self._cam_xmat = wp.to_torch(d.cam_xpos), wp.to_torch(d.cam_xmat)
        self._rgb = wp.to_torch(self.rc.rgb_data)                       # (N, pixels) uint32, 0xAARRGGBB

    def describe(self) -> dict:
        return dict(active=list(self.order), resolution={c: list(self.res[c]) for c in self.order},
                    fovy={c: self.cfg.fovy[c] for c in self.order})

    @torch.no_grad()
    def render(self) -> dict[str, torch.Tensor]:
        """{camera: uint8 (N, 3, H, W)} of the current state of every world (fresh tensors)."""
        env = self.env
        m, d = env.sim.wp_model, env.sim.wp_data
        with wp.ScopedDevice(env.device):
            mjwarp.kinematics(m, d)          # pose fields of the current qpos (writes pose fields only)
            mjwarp.camlight(m, d)
            if self.closeup is not None:
                k = self.cam_id["closeup"]
                self._cam_xpos[:, k] = self.closeup[0][env.task]
                self._cam_xmat[:, k] = self.closeup[1][env.task]
            _bvh.refit_bvh(m, d, self.rc)
            mjwarp.render(m, d, self.rc)
        raw = self._rgb.view(torch.uint8).view(env.N, -1, 4)               # bytes b, g, r, a
        out = {}
        for c in self.order:
            w, h = self.res[c]
            a = self.adr[c]
            out[c] = raw[:, a:a + w * h, [2, 1, 0]].reshape(env.N, h, w, 3).permute(0, 3, 1, 2).contiguous()
        return out
