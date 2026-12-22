"""Board placements for the one-arm R1D peg task: a reachability sweep.

A placement (robot.Placement) is where the board sits relative to the robot: the board centre `fwd` ahead of the
waist axis and `lat` to its left (the right arm works at lat < 0), and the table top `shoulder` below the active
shoulder axis (set with the lift; any table height in [0.51 - shoulder, 1.36 - shoulder] m reaches it). For each
placement of the grid, IK (ik.ArmIK) on the TCP poses the peg task needs, the gripper pointing straight down:

  insertion  each socket (P4, P8, P12, P16): TCP at the seated grasp height (35 mm above the board: 50 mm pegs held
             15 mm below the top) and 30 / 60 / 100 mm above it, closing axis at the socket yaw + k * 90 deg
             (k = 0..3: either grasp axis of the peg, either finger order). A socket is insertable when one k reaches
             the whole line; "both" when both grasp axes do (no regrasp needed whichever way the peg was picked up).
  pickup     5 x 5 grid over the loose-start area of the resets (x 0.32..0.68, |y| <= 0.20 in the board frame), TCP
             12 mm (peg lying) and 40 mm (peg standing) above the board, closing axis at 0..345 deg in 15 deg steps.
             A position is covered when every peg yaw (mod 90 deg: a rectangular peg can be grasped across either
             side, a parallel gripper is symmetric) has a reachable grasp at both heights.

Two levels: "strict" (S), the gripper straight down; "tilt" (T), the approach tilted up to 45 deg about the closing
axis (the peg stays vertical between the flat pads; the original resets include such grasps), used where no strict
solution is found. A pose is reachable when IK converges (1 mm, 0.01 rad) within the joint limits and the arm and gripper are
collision-free (> 1 mm penetration) with the table, the board, the robot's own body and, for insertion, every board
fixture (pickup poses ignore the fixtures: no loose peg lies under one). Static check: the robot's body (base,
lift, torso, head, parked left arm) must not intersect the table.

python -m r1d_nist.placement --workers 16 --out results/placements.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from .ik import ArmIK, down_R
from .robot import BASE_FRONT, HOME_Q, LIFT_MAX, SHOULDER_ABOVE_FLOOR_L0, WAIST_XY, Placement, build_xml

BOARD_TOP = 0.0093
SOCKETS = {"P4": (0.4949, 0.0005, -90.0), "P8": (0.4203, -0.0739, -90.0), "P12": (0.4949, 0.1507, 0.0),
           "P16": (0.3448, 0.1507, 90.0)}            # board frame (x, y, yaw deg), from the task scenes
PEG_H, GRASP_BELOW_TOP = 0.050, 0.015
INSERT_DZ = (0.0, 0.03, 0.06, 0.10)
PICK_X, PICK_Y = np.linspace(0.32, 0.68, 5), np.linspace(-0.20, 0.20, 5)
PICK_DZ = (0.012, 0.040)
PICK_YAWS = np.arange(0, 360, 15)
N_RANDOM_SEEDS = 10                  # pickup poses (many); insertion poses get more
N_INSERT_SEEDS = 30
MAX_TILT = math.radians(45)


def seeds_for(ik: ArmIK, rng, warm=(), n=None):
    return list(warm) + [ik.home] + [rng.uniform(ik.lo, ik.hi) for _ in range(N_RANDOM_SEEDS if n is None else n)]


def _solve(ik, p, yaw, rng, warm, ignore=None):
    """(q, 'S' straight down | 'T' tilted <= MAX_TILT about the closing axis) or (None, '')."""
    seeds = seeds_for(ik, rng, warm, N_INSERT_SEEDS)
    q = ik.solve(p, down_R(yaw), seeds, ignore)
    if q is not None:
        return q, "S"
    q = ik.solve_tilt(p, yaw, seeds, ignore, MAX_TILT)
    return (q, "T") if q is not None else (None, "")


def evaluate(pl: Placement, seed: int = 0) -> dict:
    t0 = time.time()
    rec = dict(fwd=pl.fwd, lat=pl.lat, shoulder=pl.shoulder, table_height=pl.table_height, lift=round(pl.lift, 3))
    if not 0.0 <= pl.lift <= LIFT_MAX:
        return dict(rec, valid=0, note="lift out of range")
    m = mujoco.MjModel.from_xml_string(build_xml("P16", pl))
    ik = ArmIK(m)
    ik.set_fingers(0.02)
    rng = np.random.default_rng(seed)
    # static robot body vs table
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
    # insertion: per socket and yaw family k, the whole line strict (S) or with tilt allowed (T)
    ins = {"S": [0, 0], "T": [0, 0]}                      # level -> [sockets ok, sockets ok with both grasp axes]
    margins, tilts = [], []
    for name, (sx, sy, syaw) in SOCKETS.items():
        ks = {"S": set(), "T": set()}
        for k in range(4):
            yaw = math.radians(syaw + 90 * k)
            warm, kinds, line = [], [], []
            for dz in INSERT_DZ:
                p = np.array([sx, sy, BOARD_TOP + PEG_H - GRASP_BELOW_TOP + dz])
                q, kind = _solve(ik, p, yaw, rng, warm)
                if q is None:
                    break
                line.append(q); kinds.append(kind); warm = [q]
            if len(line) == len(INSERT_DZ):
                ks["T"].add(k)
                if all(c == "S" for c in kinds):
                    ks["S"].add(k)
                margins += [ik.margin(q) for q in line]; tilts += [ik.tilt(q) for q in line]
        for lvl in ("S", "T"):
            ins[lvl][0] += bool(ks[lvl]); ins[lvl][1] += bool({k % 2 for k in ks[lvl]} == {0, 1})
        rec[f"ins_{name}"] = "".join(f"{k}{'S' if k in ks['S'] else 'T'}" for k in sorted(ks["T"]))
    rec.update(ins_strict=ins["S"][0], ins_strict_both=ins["S"][1], ins_tilt=ins["T"][0], ins_tilt_both=ins["T"][1])
    rec["ins_margin"] = round(min(margins), 3) if margins else float("nan")
    rec["ins_max_tilt"] = round(max(tilts), 1) if tilts else float("nan")
    # pickup (fixtures ignored)
    ign = np.zeros(m.ngeom, bool)
    fix_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fixture")
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("obst_") or m.geom_bodyid[g] == fix_b:
            ign[g] = True
    full = {"S": 0, "T": 0}; some = {"S": 0, "T": 0}; n = 0
    prev = None
    cells = {}
    for x, y in itertools.product(PICK_X, PICK_Y):
        n += 1
        f_pos = {"S": True, "T": True}; s_pos = {"S": False, "T": False}
        for dz in PICK_DZ:
            res = {"S": np.zeros(6, bool), "T": np.zeros(6, bool)}       # peg yaw residues 0, 15, ..., 75 (mod 90)
            p = np.array([x, y, BOARD_TOP + dz])
            for yawd in PICK_YAWS:
                r = (yawd % 90) // 15
                if res["S"][r]:
                    continue
                yaw = math.radians(yawd)
                q = ik.solve(p, down_R(yaw), seeds_for(ik, rng, [prev] if prev is not None else []), ign)
                if q is not None:
                    res["S"][r] = res["T"][r] = True; prev = q
                    continue
                if res["T"][r]:
                    continue
                q = ik.solve_tilt(p, yaw, seeds_for(ik, rng, [prev] if prev is not None else []), ign, MAX_TILT)
                if q is not None:
                    res["T"][r] = True; prev = q
            for lvl in ("S", "T"):
                f_pos[lvl] &= bool(res[lvl].all()); s_pos[lvl] |= bool(res[lvl].any())
        for lvl in ("S", "T"):
            full[lvl] += f_pos[lvl]; some[lvl] += s_pos[lvl]
        cells[(x, y)] = "#" if f_pos["T"] else ("+" if s_pos["T"] else ".")
    # map of the loose area (tilted level): rows far (x 0.68) -> near (x 0.32), columns robot-left (y +0.20) ->
    # robot-right (y -0.20); '#' every peg yaw, '+' some yaws, '.' none
    rec["pick_map"] = "/".join("".join(cells[(x, y)] for y in PICK_Y[::-1]) for x in PICK_X[::-1])
    rec.update(pick_strict_full=round(full["S"] / n, 3), pick_strict_any=round(some["S"] / n, 3),
               pick_tilt_full=round(full["T"] / n, 3), pick_tilt_any=round(some["T"] / n, 3), valid=1,
               secs=round(time.time() - t0, 1))
    return rec


def grid(fwds=np.arange(0.25, 0.551, 0.05), lats=np.arange(-0.35, 0.051, 0.05), shs=np.arange(0.30, 0.601, 0.05)):
    for sh in np.round(shs, 3):
        for fwd in np.round(fwds, 3):
            for lat in np.round(lats, 3):
                yield Placement(fwd=float(fwd), lat=float(lat), shoulder=float(sh))


def _job(args):
    i, pl = args
    return evaluate(pl, seed=i)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/placements.csv")
    ap.add_argument("--limit", type=int, default=0, help="first N placements only (timing)")
    ap.add_argument("--fwd", type=float, nargs="*", help="override the grid's fwd values")
    ap.add_argument("--only", nargs="*", help="explicit placements fwd,lat,shoulder")
    ap.add_argument("--pick-seeds", type=int, default=N_RANDOM_SEEDS, help="random IK seeds per pickup pose")
    a = ap.parse_args(argv)
    globals()["N_RANDOM_SEEDS"] = a.pick_seeds          # forked workers inherit it
    if a.only:
        pls = [Placement(*map(float, s.split(","))) for s in a.only]
    else:
        pls = list(grid(fwds=np.array(a.fwd)) if a.fwd else grid())
    if a.limit:
        pls = pls[:a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, list(enumerate(pls)))):
            rows.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(pls):
                print(f"{k + 1}/{len(pls)} placements, {time.time() - t0:.0f}s", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows.sort(key=lambda r: (r["shoulder"], r["fwd"], r["lat"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
