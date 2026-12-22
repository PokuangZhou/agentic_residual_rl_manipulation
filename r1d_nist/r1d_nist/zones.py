"""Two-arm zones of the R1D centred on the board for the peg task: per arm, lift height and waist yaw, which
loose-peg grasps and which socket insertion lines are reachable.

The robot stands centred on the board (lat 0). The right arm works the right half of the loose area, the left arm
the left half; each zone reaches 4 cm across the centre line (y <= +0.04 for the right arm, y >= -0.04 for the left,
board frame). The lift (shoulder height above the table) and the waist yaw are DoFs of the robot: each value is a
separate model with the joint locked there, so a target counts as reachable "with the lift free" when some height
reaches it. Waist angles are signed per arm: + turns the torso so the working shoulder comes forward (right arm:
torso to the robot's left).

Per evaluation (arm, fwd, shoulder, waist), with the IK and the reachability rules of placement.py:
  pickup   10 x 7 grid (x 0.32..0.68 every 4 cm; y from 4 cm across the centre line to 20 cm out, every 4 cm), TCP
           12 mm (peg lying) and 40 mm (peg standing) above the board, peg yaw residues 0..75 deg (mod 90) in 15 deg
           steps: 'S' straight down, 'T' tilted <= 45 deg about the closing axis, '.' none
  sockets  the four insertion lines of placement.py: the grasp families k (closing axis at socket yaw + k * 90 deg)
           that reach the whole line, 'S' / 'T' as above

python -m r1d_nist.zones --workers 22 --out results/zones.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from . import placement as P
from .ik import ArmIK, down_R
from .robot import BASE_FRONT, LIFT_MAX, Placement, build_xml, home_q

ZX = np.round(np.arange(0.32, 0.681, 0.04), 3)                       # 10 rows, near -> far
ZY_RIGHT = np.round(np.arange(0.04, -0.201, -0.04), 3)               # 7 columns, centre line -> outside
FWDS = (0.24, 0.27, 0.30, 0.33)
SHOULDERS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
WAISTS_DEG = (-20, 0, 20, 40)


def zone_y(side: str) -> np.ndarray:
    return ZY_RIGHT if side == "right" else -ZY_RIGHT


def evaluate(side: str, fwd: float, shoulder: float, waist_deg: float, seed: int = 0) -> dict:
    t0 = time.time()
    wy = math.radians(waist_deg) * (1.0 if side == "right" else -1.0)
    pl = Placement(fwd=fwd, lat=0.0, shoulder=shoulder, side=side, waist_yaw=wy)
    rec = dict(side=side, fwd=fwd, shoulder=shoulder, waist_deg=waist_deg, lift=round(pl.lift, 3))
    if not 0.0 <= pl.lift <= LIFT_MAX:
        return dict(rec, valid=0, note="lift out of range")
    m = mujoco.MjModel.from_xml_string(build_xml("P16", pl))
    ik = ArmIK(m, home=home_q(side))
    ik.set_fingers(0.02)
    rng = np.random.default_rng(seed)
    d = ik.d
    mujoco.mj_kinematics(m, d)
    table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    base_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r1d_base")
    static = [g for g in range(m.ngeom) if not ik.arm_geom[g] and ik._descends(m.geom_bodyid[g], base_b)]
    fromto = np.zeros(6)
    clear = min(mujoco.mj_geomDistance(m, d, g, table, 0.2, fromto) for g in static)
    rec["body_table_clear"] = round(float(clear), 4)
    rec["base_under_table"] = round(float(pl.base_pos[0] + BASE_FRONT - pl.table_edge_x), 3)
    if clear < -0.001:
        return dict(rec, valid=0, note="robot body hits the table")
    # sockets
    sockets = {}
    for name, (sx, sy, syaw) in P.SOCKETS.items():
        codes = ""
        for k in range(4):
            yaw = math.radians(syaw + 90 * k)
            warm, kinds = [], []
            for dz in P.INSERT_DZ:
                p = np.array([sx, sy, P.BOARD_TOP + P.PEG_H - P.GRASP_BELOW_TOP + dz])
                q, kind = P._solve(ik, p, yaw, rng, warm)
                if q is None:
                    break
                kinds.append(kind); warm = [q]
            if len(kinds) == len(P.INSERT_DZ):
                codes += f"{k}{'S' if all(c == 'S' for c in kinds) else 'T'}"
        sockets[name] = codes
    rec["sockets"] = sockets
    # pickup grid (fixtures ignored, as placement.py)
    ign = np.zeros(m.ngeom, bool)
    fix_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fixture")
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("obst_") or m.geom_bodyid[g] == fix_b:
            ign[g] = True
    pick, prev = {}, None
    for x, y in itertools.product(ZX, zone_y(side)):
        cell = ""
        for dz in P.PICK_DZ:
            res = ["."] * 6
            p = np.array([x, y, P.BOARD_TOP + dz])
            for yawd in P.PICK_YAWS:
                r = int((yawd % 90) // 15)
                if res[r] == "S":
                    continue
                yaw = math.radians(yawd)
                q = ik.solve(p, down_R(yaw), P.seeds_for(ik, rng, [prev] if prev is not None else []), ign)
                if q is not None:
                    res[r] = "S"; prev = q
                    continue
                if res[r] == "T":
                    continue
                q = ik.solve_tilt(p, yaw, P.seeds_for(ik, rng, [prev] if prev is not None else []), ign, P.MAX_TILT)
                if q is not None:
                    res[r] = "T"; prev = q
            cell += "".join(res)
        pick[f"{x:.2f},{y:.2f}"] = cell
    rec.update(pick=pick, valid=1, secs=round(time.time() - t0, 1))
    return rec


def _job(args):
    i, (side, fwd, sh, wd) = args
    return evaluate(side, fwd, sh, wd, seed=i)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="results/zones.jsonl")
    ap.add_argument("--sides", nargs="*", default=["right", "left"])
    ap.add_argument("--fwd", type=float, nargs="*", default=list(FWDS))
    ap.add_argument("--shoulder", type=float, nargs="*", default=list(SHOULDERS))
    ap.add_argument("--waist", type=float, nargs="*", default=list(WAISTS_DEG))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    jobs = list(itertools.product(a.sides, a.fwd, a.shoulder, a.waist))
    jobs.sort(key=lambda j: (j[3] != 0, j[3], j[1], j[2], j[0]))       # waist 0 first: usable partial results
    if a.limit:
        jobs = jobs[:a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():                                                   # resume: skip finished evaluations
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["side"], r["fwd"], r["shoulder"], r["waist_deg"]))
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(f"{len(todo)} evaluations ({len(jobs) - len(todo)} already in {out})", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(out, "a") as f:
        for k, r in enumerate(pool.imap_unordered(_job, list(enumerate(todo)))):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"{k + 1}/{len(todo)} evaluations, {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
