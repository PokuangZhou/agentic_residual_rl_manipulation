"""Render the R1D at a board placement: the P16 peg seated in its socket (IK pose of the insertion check) and a
pickup pose, from two viewpoints.

MUJOCO_GL=egl python -m r1d_nist.preview --fwd 0.35 --lat -0.20 --shoulder 0.45 --out results/preview.png
"""
from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np

from .ik import ArmIK, down_R
from .placement import BOARD_TOP, GRASP_BELOW_TOP, PEG_H, SOCKETS, seeds_for
from .robot import HOME_Q, Placement, build_xml

PEG_HALF = (0.008, 0.005)        # P16 cross-section half sizes (part frame x, y)


def solve_any(ik, p, yaws, rng, warm=()):
    for yaw in yaws:
        seeds = seeds_for(ik, rng, warm, 40)
        q = ik.solve(p, down_R(yaw), seeds)
        if q is None:
            q = ik.solve_tilt(p, yaw, seeds)
        if q is not None:
            return q, yaw
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd", type=float, required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--shoulder", type=float, required=True)
    ap.add_argument("--pick", type=float, nargs=2, default=(0.50, -0.10), help="pickup position on the board (x y)")
    ap.add_argument("--out", default="results/preview.png")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    from PIL import Image, ImageDraw
    pl = Placement(fwd=a.fwd, lat=a.lat, shoulder=a.shoulder)
    m = mujoco.MjModel.from_xml_string(build_xml("P16", pl, visual=True))
    ik = ArmIK(m)
    rng = np.random.default_rng(0)
    sx, sy, syaw = SOCKETS["P16"]
    p = np.array([sx, sy, BOARD_TOP + PEG_H - GRASP_BELOW_TOP])
    q_ins, yaw = solve_any(ik, p, [math.radians(syaw + 90 * k) for k in range(4)], rng)
    if q_ins is None:
        raise SystemExit("P16 insertion pose not reachable at this placement")
    # grasp width: the closing axis is along the peg's x (16 mm) when yaw = socket yaw (mod 180), else its y (10 mm)
    k_par = round((math.degrees(yaw) - syaw) / 90) % 2
    opening = PEG_HALF[k_par]
    px, py = a.pick
    q_pick, yaw_p = solve_any(ik, np.array([px, py, BOARD_TOP + 0.04]), [math.radians(y) for y in range(0, 360, 15)],
                              rng, [q_ins])
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(m, 720, 960)
    part = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "part_free")]
    tiles = []
    for q, peg in ((q_ins, "seated"), (q_pick, "pick")):
        if q is None:
            continue
        d = mujoco.MjData(m)
        d.qpos[ik.qadr] = q
        for n in ("finger_joint1", "finger_joint2"):
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = opening if peg == "seated" else PEG_HALF[0] + 0.002
        if peg == "seated":
            quat = np.empty(4); mujoco.mju_axisAngle2Quat(quat, np.array([0, 0, 1.0]), math.radians(syaw))
            d.qpos[part:part + 7] = [sx, sy, BOARD_TOP, *quat]
        else:
            quat = np.empty(4); mujoco.mju_axisAngle2Quat(quat, np.array([0, 0, 1.0]), yaw_p)
            d.qpos[part:part + 7] = [px, py, BOARD_TOP, *quat]
        mujoco.mj_forward(m, d)
        for az, el, dist, look in ((150, -22, 1.6, (0.30, 0.05, 0.05)), (200, -35, 0.9, (sx if peg == "seated" else px,
                                                                                         sy if peg == "seated" else py, 0.05))):
            cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = look
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            ImageDraw.Draw(img).text((12, 10), f"{'P16 peg seated' if peg == 'seated' else 'pickup'}: tilt "
                                     f"{ik.tilt(q):.0f} deg", fill=(255, 255, 255))
            tiles.append(np.asarray(img))
    grid = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0)
    img = Image.fromarray(grid)
    title = a.title or (f"R1D right arm - board centre {100 * a.fwd:.0f} cm ahead, {100 * -a.lat:.0f} cm right of the "
                        f"waist, table {100 * a.shoulder:.0f} cm below the shoulder (lift {pl.lift:.2f} m at a 0.75 m table)")
    ImageDraw.Draw(img).text((12, grid.shape[0] - 22), title, fill=(255, 255, 255))
    img.save(a.out)
    print("wrote", a.out, "insertion tilt", round(ik.tilt(q_ins), 1), "pick", q_pick is not None)


if __name__ == "__main__":
    main()
