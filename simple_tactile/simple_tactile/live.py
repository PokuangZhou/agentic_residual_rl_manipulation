"""Live grayscale view of the tactile map while a trained policy runs in the NIST GPU env.

    python -m simple_tactile.live                                  # Franka pegs policy, live window (TkAgg)
    python -m simple_tactile.live --policy runs/rebot_rods_e8192/model_010000.pt --family pickup
    python -m simple_tactile.live --no-gui --video results/live_rebot.mp4 --episodes 3   # headless MP4

One world runs on the GPU with the sensor in the control-step graph (default 30 Hz). Left: a close-up of the
gripper (CPU MuJoCo render of the same state; red dots = taxels in contact, drawn on the pad); right: the binary
tactile map (white = contact, grey = off pad, fingertip at the top). Paths are relative to mjlab_nist/.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import time
from pathlib import Path

import numpy as np

DEFAULT_POLICY = "runs/pegs_e8192/model_010000.pt"


def _project_path(p):
    from nist_mjlab.tasks import PROJECT_ROOT
    p = Path(p)
    return p if p.is_absolute() or p.exists() else PROJECT_ROOT / p


class SceneRenderer:
    """CPU render of a GPU world: visual task model, close-up of the sensorized pad seen from the side of the
    finger, the part drawn semi-transparent, and the taxels in contact as red dots on the pad."""

    VIEW = np.array([0.8, 0.35, 0.45])     # camera direction in the pad frame (x_s, y_s = towards the palm, n)

    def __init__(self, robot, task, sensor, width=720, height=544, distance=0.14, part_alpha=0.4):
        import mujoco
        self.mj = mujoco
        from nist_mjlab.robots import get_robot
        m = self.m = mujoco.MjModel.from_xml_string(get_robot(robot).build_xml(task, visual=True))
        m.vis.global_.offwidth, m.vis.global_.offheight = max(width, 640), max(height, 480)
        part = m.body("part").id
        for g in np.nonzero(m.geom_bodyid == part)[0]:          # see the pad through the part
            m.geom_rgba[g, 3] = part_alpha
            if m.geom_matid[g] >= 0:
                m.mat_rgba[m.geom_matid[g], 3] = part_alpha
        self.d = mujoco.MjData(m)
        self.r = mujoco.Renderer(m, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.distance = distance
        self.body = m.body(sensor.pad.body_name.split("/")[-1]).id
        self.pad = sensor.pad
        self.taxels = sensor.taxel_pos + 4e-4 * sensor.pad.normal      # just outside the surface, body frame
        self.lookat = self.view = None

    def render(self, qpos, tactile_img):
        mj, m, d = self.mj, self.m, self.d
        d.qpos[:] = qpos
        mj.mj_forward(m, d)
        R = d.xmat[self.body].reshape(3, 3)
        target = d.xpos[self.body] + R @ self.pad.center
        view = R @ self.pad.rot @ (self.VIEW / np.linalg.norm(self.VIEW))
        self.lookat = target                                     # the pad stays centred
        self.view = view if self.view is None else 0.6 * self.view + 0.4 * view   # damped view direction
        f = -self.view / np.linalg.norm(self.view)               # camera forward
        self.cam.lookat[:] = self.lookat
        self.cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        self.cam.elevation = float(np.degrees(np.arcsin(np.clip(f[2], -1, 1))))
        self.r.update_scene(d, camera=self.cam)
        sc = self.r.scene
        on = np.nonzero(np.asarray(tactile_img).ravel() > 0.5)[0]
        for k in on[: sc.maxgeom - sc.ngeom]:
            mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.full(3, 4.5e-4),
                            d.xpos[self.body] + R @ self.taxels[k], np.eye(3).ravel(),
                            np.array([1.0, 0.1, 0.1, 1.0], np.float32))
            sc.ngeom += 1
        return self.r.render()


def tactile_panel(img, mask, pitch, height, title=""):
    """Grayscale map as an RGB panel of the given height (true aspect, nearest neighbour) with a caption."""
    from PIL import Image, ImageDraw
    from .viz import to_gray, upsample
    scale = (height - 60) / (pitch[1] * mask.shape[0] * 1e3)          # px per mm: the map fills the height
    big = upsample(to_gray(img, mask), pitch, px_per_mm=scale, grid=True)
    canvas = Image.new("RGB", (-(-max(big.shape[1] + 40, 380) // 8) * 8, height), (30, 30, 30))
    canvas.paste(Image.fromarray(big).convert("RGB"), (20, 40))
    dr = ImageDraw.Draw(canvas)
    dr.text((20, 10), title, fill=(255, 255, 255))
    dr.text((20, height - 18), "fingertip at top, seen from inside the finger", fill=(170, 170, 170))
    return np.asarray(canvas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--tasks", default=None, help="'+' list; default: the checkpoint's training tasks")
    ap.add_argument("--family", default="pickup", help="loose / pickup / inhand / partial / near / all")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--update-hz", type=float, default=30.0)
    ap.add_argument("--resolution", type=int, nargs=2, default=(32, 32), metavar=("ROWS", "COLS"))
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed vs real time (GUI)")
    ap.add_argument("--video", default=None, help="also write an MP4 (25 fps, real time)")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    import torch
    from assembly_policy.evaluate import env_config
    from assembly_policy.sim.resets import FAMILIES
    from nist_mjlab.env import NistGpuEnv
    from nist_mjlab.evaluate import default_bank_dir
    from nist_mjlab.robots.learner import make_policy
    from nist_mjlab.tasks import resolve_tasks
    from .sensor import TactileSensorCfg

    ck_path = _project_path(a.policy)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    robot = ck["args"].get("robot", "franka")
    tasks = resolve_tasks(a.tasks or ck["args"].get("tasks", "pegs"))
    pol = make_policy(str(ck_path), tasks, a.device)
    cfg = TactileSensorCfg(update_hz=a.update_hz or None, resolution=tuple(a.resolution))
    env = NistGpuEnv(tasks, 1, env_config(pol.args, 1), device=a.device, robot=robot, tactile=cfg)
    sensor = env.tactile
    mask = sensor.mask.cpu().numpy()
    print(sensor.describe())
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    banks = {t: np.load(Path(default_bank_dir(robot)) / f"{t}_eval.npz") for t in tasks}

    view = None if a.no_gui else None
    writer = None
    if a.video:
        import imageio.v2 as imageio
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(a.video, fps=int(round(1 / env.ecfg.control_dt)), codec="libx264", quality=7,
                                    macro_block_size=8)
    renderers = {}
    dt = env.ecfg.control_dt
    for ep in range(a.episodes):
        k = int(rng.integers(len(tasks)))
        z = banks[tasks[k]]
        pool = np.arange(len(z["states"])) if a.family == "all" else np.nonzero(z["family"] == FAMILIES.index(a.family))[0]
        i = int(rng.choice(pool))
        env.set_states([0], z["states"][i:i + 1], [k])
        if tasks[k] not in renderers:
            renderers[tasks[k]] = SceneRenderer(robot, tasks[k], sensor)
        rend = renderers[tasks[k]]
        rend.lookat = None
        outcome = "..."
        for t in range(env.horizon + 1):
            t_wall = time.time()
            img = env.observe()["tactile"][0, 0].cpu().numpy()
            qpos = env.qpos[0].double().cpu().numpy()
            scene = rend.render(qpos, img)
            label = f"{tasks[k]} {FAMILIES[z['family'][i]]} | ep {ep + 1} | t = {t * dt:4.2f} s | {outcome}"
            if not a.no_gui:
                if view is None:
                    from .viz import LiveTactileView
                    view = LiveTactileView(sensor, scene.shape[:2], title=f"{robot}: {sensor.pad.body_name} tactile")
                if not view.open:
                    break
                view.update(img, scene, text=f"| {label}")
            if writer is not None:
                panel = tactile_panel(img, mask, sensor.pitch, scene.shape[0],
                                      f"tactile {sensor.rows}x{sensor.cols}: {int(img.sum())} taxels in contact\n{label}")
                writer.append_data(np.concatenate([scene, panel], 1))
            if outcome != "...":
                break
            _, done, info = env.step(pol(env))
            if bool(done[0]):
                outcome = "SUCCESS" if bool(info["success"][0]) else ("SAFETY" if bool(info["safety"][0]) else "timeout")
            if not a.no_gui:
                time.sleep(max(0.0, dt / a.speed - (time.time() - t_wall)))
        print(f"episode {ep + 1}: {tasks[k]} {FAMILIES[z['family'][i]]} -> {outcome} after {t * dt:.2f} s")
        if view is not None and not view.open:
            break
    if writer is not None:
        writer.close()
        print("video:", a.video)


if __name__ == "__main__":
    main()
