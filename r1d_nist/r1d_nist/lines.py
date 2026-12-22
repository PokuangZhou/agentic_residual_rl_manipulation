"""Insertion lines of every rod / peg / gear task for the centred two-arm R1D at one board distance: per arm, the
(shoulder height, waist) settings at which the whole line (seated grasp height to 10 cm above) is reachable.

Round parts (rods, gears) can be grasped at any closing-axis yaw (the full circle: yaw and yaw + 180 deg are
different arm postures, the R1D wrist is not symmetric); rectangular pegs at the socket yaw + k * 90 deg.
TCP heights: rods and pegs are 50 mm long, held 15 mm below the top (as placement.py); gears are held at the hub,
20 mm above the seat. Straight down first, then tilted <= 45 deg about the closing axis.

python -m r1d_nist.lines --fwd 0.27 --workers 22 --out results/lines_27cm.json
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
from .robot import Placement, build_xml, home_q

# (x, y, seat z, yaws in deg, grasp height above the seat) from the AssembleNIST task scenes
LINES = {
    "R4": (0.3447, 0.0002, 0.0091, "round", 0.035), "R8": (0.3447, 0.0756, 0.0125, "round", 0.035),
    "R12": (0.5694, 0.1498, 0.0091, "round", 0.035), "R16": (0.5699, -0.0745, 0.0091, "round", 0.035),
    "P4": (0.4949, 0.0005, 0.0093, -90.0, 0.035), "P8": (0.4203, -0.0739, 0.0093, -90.0, 0.035),
    "P12": (0.4949, 0.1507, 0.0093, 0.0, 0.035), "P16": (0.3448, 0.1507, 0.0093, 90.0, 0.035),
    "G": (0.6446, 0.0207, 0.0092, "round", 0.020),
}
SHOULDERS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
WAISTS = (-20, 0, 20, 40)


def job(args):
    side, fwd, sh, wd, seed = args
    wy = math.radians(wd) * (1 if side == "right" else -1)
    pl = Placement(fwd=fwd, lat=0.0, shoulder=sh, side=side, waist_yaw=wy)
    m = mujoco.MjModel.from_xml_string(build_xml("P16", pl))
    ik = ArmIK(m, home=home_q(side)); ik.set_fingers(0.02)
    rng = np.random.default_rng(seed)
    out = {}
    for name, (x, y, z, yaws, gh) in LINES.items():
        yl = range(0, 360, 15) if yaws == "round" else [yaws + 90 * k for k in range(4)]
        best = ""
        for yd in yl:
            kinds, warm = [], []
            for dz in P.INSERT_DZ:
                q, kind = P._solve(ik, np.array([x, y, z + gh + dz]), math.radians(yd), rng, warm)
                if q is None:
                    break
                kinds.append(kind); warm = [q]
            if len(kinds) == len(P.INSERT_DZ):
                best = "S" if all(k == "S" for k in kinds) else "T"
                if best == "S":
                    break
        out[name] = best
    return dict(side=side, fwd=fwd, shoulder=sh, waist_deg=wd, lift=round(pl.lift, 3), lines=out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd", type=float, default=0.27)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="results/lines_27cm.json")
    a = ap.parse_args(argv)
    jobs = [(s, a.fwd, sh, wd, i) for i, (s, sh, wd) in enumerate(itertools.product(("right", "left"), SHOULDERS, WAISTS))]
    with Pool(a.workers) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(a.out, "w"), indent=0)
    for side in ("right", "left"):
        print(side)
        for name in LINES:
            ok = [(r["shoulder"], r["waist_deg"], r["lines"][name]) for r in res if r["side"] == side and r["lines"][name]]
            print(f"  {name}: {len(ok)} of {len(SHOULDERS) * len(WAISTS)} settings", ok[:6])


if __name__ == "__main__":
    main()
