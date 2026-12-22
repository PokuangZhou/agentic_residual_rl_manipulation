"""Reach of the rod / gear insertion lines (and the peg lines for reference) in each task's own scene, per board
distance, arm and dz above the seated grasp: the best level any (shoulder, waist) setting reaches,
S straight down, T45 / T75 tilted about the closing axis (<= 45 / 75 deg), '-' none.

python -m r1d_nist.reach_diag --fwd 0.21 0.24 0.27 0.30 0.33 --workers 22 --out results/reach_diag.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from multiprocessing import Pool

import mujoco
import numpy as np

from . import placement as P
from .ik import ArmIK
from .lines import LINES
from .robot import Placement, build_xml, home_q

SHOULDERS = (0.24, 0.30, 0.36, 0.42, 0.48, 0.52)
WAISTS = (-20, 0, 20, 40)
DZ = (0.0, 0.03, 0.06, 0.10)
TASKS = ("G", "R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16")
SCENE = {"G": "Gm"}


def job(args):
    side, fwd, sh, wd, seed = args
    wy = math.radians(wd) * (1 if side == "right" else -1)
    pl = Placement(fwd=fwd, lat=0.0, shoulder=sh, side=side, waist_yaw=wy)
    rng = np.random.default_rng(seed)
    out = {}
    for name in TASKS:
        x, y, z, yaws, gh = LINES[name]
        m = mujoco.MjModel.from_xml_string(build_xml(SCENE.get(name, name), pl))
        ik = ArmIK(m, home=home_q(side)); ik.set_fingers(0.02)
        # the task's own fixture and part are not obstacles (the held part sits in the fixture)
        ign = np.zeros(m.ngeom, bool)
        for b in ("fixture", "part"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if bid >= 0:
                ign |= m.geom_bodyid == bid
        yl = range(0, 360, 30) if yaws == "round" else [yaws + 90 * k for k in range(4)]
        res = []
        for dz in DZ:
            p = np.array([x, y, z + gh + dz])
            best = "-"
            for yd in yl:
                seeds = P.seeds_for(ik, rng, (), 20)
                if ik.solve(p, P.down_R(math.radians(yd)), seeds, ign) is not None:
                    best = "S"; break
                for lvl, tmax in (("T45", 45), ("T75", 75)):
                    if best in ("T45",) and lvl == "T75":
                        break
                    if ik.solve_tilt(p, math.radians(yd), seeds, ign, math.radians(tmax)) is not None:
                        if best == "-" or (best == "T75" and lvl == "T45"):
                            best = lvl
                        break
            res.append(best)
        out[name] = res
    return dict(side=side, fwd=fwd, shoulder=sh, waist_deg=wd, lines=out)


RANK = {"S": 3, "T45": 2, "T75": 1, "-": 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd", type=float, nargs="+", default=[0.21, 0.24, 0.27, 0.30, 0.33])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="results/reach_diag.json")
    a = ap.parse_args(argv)
    jobs = [(s, f, sh, wd, i) for i, (f, s, sh, wd) in
            enumerate(itertools.product(a.fwd, ("right", "left"), SHOULDERS, WAISTS))]
    with Pool(a.workers) as pool:
        res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open(a.out, "w"), indent=0)
    for f in a.fwd:
        print(f"fwd {f:.2f}")
        for side in ("right", "left"):
            rows = [r for r in res if r["fwd"] == f and r["side"] == side]
            line = []
            for name in TASKS:
                best = []
                for k in range(len(DZ)):
                    b = max((r["lines"][name][k] for r in rows), key=RANK.get)
                    best.append(b)
                # settings with the whole line at >= T45
                full = [(r["shoulder"], r["waist_deg"]) for r in rows
                        if all(RANK[v] >= 2 for v in r["lines"][name])]
                line.append(f"{name} {'/'.join(best)} ({len(full)})")
            print(f"  {side:5s} " + "  ".join(line))


if __name__ == "__main__":
    main()
