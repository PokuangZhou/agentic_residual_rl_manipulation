"""Report of the two-arm zone sweep (zones.py): results/zones.jsonl -> results/ZONES.md.

DoF assumptions, from the per-target records (a grasp is one peg pose: position, lying / standing, yaw mod 90):
  fixed      one lift height for the whole task (shared by both arms), waist 0
  lift       the lift moves between grasps: a grasp is reachable when some height reaches it, waist 0
  lift+waist the lift and the waist yaw both free per grasp
A board cell is covered when every peg pose there (both heights, every yaw) has a grasp by the arm of its zone
(either arm on the centre strip).

python -m r1d_nist.zones_report [--src results/zones.jsonl] [--out results/ZONES.md]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .placement import SOCKETS
from .zones import ZX

BOARD_Y = np.round(np.arange(0.20, -0.201, -0.04), 3)              # 11 columns, robot-left -> robot-right
SEAM = 0.04 + 1e-6
TORSO_FRONT = 0.071                                                # torso front ahead of the waist axis (m)


def load(src):
    R = {}
    for line in Path(src).read_text().splitlines():
        r = json.loads(line)
        R[(r["side"], r["fwd"], r["shoulder"], float(r["waist_deg"]))] = r
    return R


def merge(cells):
    """Per-pose best of several records' cell strings ('S' > 'T' > '.')."""
    out = []
    for chars in zip(*cells):
        out.append("S" if "S" in chars else ("T" if "T" in chars else "."))
    return "".join(out)


def arm_cells(R, side, fwd, configs):
    """{(x, y): merged string} of one arm over the (shoulder, waist) configs that exist and are valid."""
    recs = [R[(side, fwd, sh, wd)] for sh, wd in configs if (side, fwd, sh, wd) in R and R[(side, fwd, sh, wd)]["valid"]]
    if not recs:
        return {}, []
    keys = recs[0]["pick"].keys()
    out = {}
    for k in keys:
        x, y = map(float, k.split(","))
        out[(round(x, 2), round(y, 2))] = merge([r["pick"][k] for r in recs])
    return out, recs


def board_map(R, fwd, configs):
    """{(x, y): '#' covered | '+' some poses | '.' none} over the whole loose area, two arms."""
    cells = {}
    for side in ("right", "left"):
        c, _ = arm_cells(R, side, fwd, configs)
        cells[side] = c
    out = {}
    for x in ZX:
        for y in BOARD_Y:
            ss = [cells[s].get((round(float(x), 2), round(float(y), 2))) for s in
                  (["right"] if y <= SEAM else []) + (["left"] if y >= -SEAM else [])]
            ss = [s for s in ss if s is not None]
            if not ss:
                out[(x, y)] = "?"
                continue
            m = merge(ss)
            out[(x, y)] = "#" if "." not in m else ("+" if m != "." * len(m) else ".")
    return out


def sockets(R, side, fwd, configs):
    best = {}
    for sh, wd in configs:
        r = R.get((side, fwd, sh, wd))
        if not r or not r["valid"]:
            continue
        for name, codes in r["sockets"].items():
            for i in range(0, len(codes), 2):
                k, kind = codes[i], codes[i + 1]
                cur = best.setdefault(name, {})
                if cur.get(k) != "S":
                    cur[k] = kind
    return {n: "".join(f"{k}{v}" for k, v in sorted(best.get(n, {}).items())) for n in SOCKETS}


def coverage(bm):
    return sum(v == "#" for v in bm.values()) / len(bm)


def row_cov(bm, x):
    row = [bm[(x, y)] for y in BOARD_Y]
    return sum(v == "#" for v in row), len(row)


def map_text(bm):
    lines = ["          " + " ".join(f"{y:+.2f}"[0:5].rjust(5) for y in BOARD_Y)]
    for x in ZX[::-1]:
        lines.append(f"x {x:.2f}   " + " ".join(bm[(x, y)].rjust(5) for y in BOARD_Y))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/zones.jsonl")
    ap.add_argument("--out", default="results/ZONES.md")
    a = ap.parse_args(argv)
    R = load(a.src)
    fwds = sorted({k[1] for k in R})
    shs = sorted({k[2] for k in R})
    wds = sorted({k[3] for k in R})
    n_valid = sum(r["valid"] for r in R.values())
    L = []
    L.append("# R1D, two arms, centred: zone reachability for the peg task\n")
    L.append(f"{len(R)} evaluations ({n_valid} valid) from `{a.src}`: arm (right / left) x board distance "
             f"{fwds} m (board centre ahead of the waist axis) x shoulder above the table {shs} m x waist "
             f"{wds} deg (+ brings the working shoulder forward). Robot centred on the board; the right arm works "
             "y <= +0.04, the left arm y >= -0.04 (board frame). Table 0.75 m: lift = shoulder + 0.24 m.\n")
    L.append("Grid: 10 rows x 11 columns over the loose area (x 0.32..0.68 near -> far, y +0.20..-0.20 robot-left -> "
             "right, 4 cm steps). A cell is covered (`#`) when every peg pose there (lying and standing, every yaw "
             "mod 90 in 15 deg steps) has a collision-free grasp, straight down or tilted <= 45 deg about the "
             "closing axis; `+` some poses, `.` none.\n")
    L.append("DoF assumptions: **fixed** one lift height for the whole task, waist 0; **lift** the lift may move "
             "between grasps (some height reaches the grasp), waist 0; **lift+waist** both free per grasp.\n")
    # summary table
    L.append("## Coverage by distance\n")
    L.append("| board centre ahead of waist | near row ahead of torso | fixed: best shoulder | fixed | lift | "
             "lift+waist | rows fully covered (lift+waist) |")
    L.append("|---|---|---|---|---|---|---|")
    summary = {}
    for fwd in fwds:
        best_sh, best_c = None, -1
        for sh in shs:
            c = coverage(board_map(R, fwd, [(sh, 0.0)]))
            if c > best_c:
                best_sh, best_c = sh, c
        lift = board_map(R, fwd, [(sh, 0.0) for sh in shs])
        both = board_map(R, fwd, [(sh, wd) for sh in shs for wd in wds])
        full_rows = [x for x in ZX if row_cov(both, x)[0] == len(BOARD_Y)]
        summary[fwd] = dict(best_sh=best_sh, fixed=best_c, lift=lift, both=both)
        near_gap = fwd - 0.18 - TORSO_FRONT
        L.append(f"| {fwd:.2f} m | {near_gap * 100:+.0f} cm | {best_sh:.2f} m | {best_c * 100:.0f} % | "
                 f"{coverage(lift) * 100:.0f} % | {coverage(both) * 100:.0f} % | "
                 f"{', '.join(f'{x:.2f}' for x in full_rows) or 'none'} |")
    L.append("")
    # per-row table
    L.append("## Cells covered per row (of 11), lift+waist free\n")
    L.append("| row x | ahead of waist at each distance | " + " | ".join(f"fwd {f:.2f}" for f in fwds) + " |")
    L.append("|---|---|" + "---|" * len(fwds))
    for x in ZX[::-1]:
        ahead = ", ".join(f"{(x - 0.5 + f) * 100:.0f}" for f in fwds)
        L.append(f"| {x:.2f} | {ahead} cm | " + " | ".join(
            f"{row_cov(summary[f]['both'], x)[0]}" for f in fwds) + " |")
    L.append("")
    # heights that reach each row (lift free, waist 0), per distance
    L.append("## Which lift heights reach each row (waist 0)\n")
    L.append("Shoulder heights above the table at which the arm of the zone covers the whole row (every cell `#`):\n")
    L.append("| row x | " + " | ".join(f"fwd {f:.2f}" for f in fwds) + " |")
    L.append("|---|" + "---|" * len(fwds))
    for x in ZX[::-1]:
        cells = []
        for f in fwds:
            ok = []
            for sh in shs:
                bm = board_map(R, f, [(sh, 0.0)])
                if row_cov(bm, x)[0] == len(BOARD_Y):
                    ok.append(f"{sh:.2f}")
            cells.append(", ".join(ok) or "-")
        L.append(f"| {x:.2f} | " + " | ".join(cells) + " |")
    L.append("")
    # maps
    for fwd in fwds:
        s = summary[fwd]
        L.append(f"## Board map, distance {fwd:.2f} m\n")
        L.append(f"lift fixed at {s['best_sh']:.2f} m (shoulder above table), waist 0:\n")
        L.append("```\n" + map_text(board_map(R, fwd, [(s['best_sh'], 0.0)])) + "\n```\n")
        L.append("lift free, waist 0:\n")
        L.append("```\n" + map_text(s["lift"]) + "\n```\n")
        L.append("lift and waist free:\n")
        L.append("```\n" + map_text(s["both"]) + "\n```\n")
    # sockets
    L.append("## Socket insertion lines per arm\n")
    L.append("Grasp families k (closing axis at the socket yaw + k * 90 deg) whose whole line (seated to 10 cm "
             "above) is reachable; S straight down, T tilted. Sockets: P4 centre (y 0.00), P8 right (y -0.07), "
             "P12 / P16 left (y +0.15).\n")
    L.append("| distance | arm | DoF | " + " | ".join(SOCKETS) + " |")
    L.append("|---|---|---|" + "---|" * len(SOCKETS))
    for fwd in fwds:
        for side in ("right", "left"):
            for label, cfgs in (("fixed", [(summary[fwd]["best_sh"], 0.0)]), ("lift", [(sh, 0.0) for sh in shs]),
                                ("lift+waist", [(sh, wd) for sh in shs for wd in wds])):
                sk = sockets(R, side, fwd, cfgs)
                L.append(f"| {fwd:.2f} | {side} | {label} | " + " | ".join(sk[n] or "-" for n in SOCKETS) + " |")
    L.append("")
    invalid = defaultdict(list)
    for k, r in R.items():
        if not r["valid"]:
            invalid[r.get("note", "")].append(k)
    if invalid:
        L.append("## Invalid evaluations\n")
        for note, ks in invalid.items():
            L.append(f"- {note}: " + ", ".join(f"{s} fwd {f} sh {sh} waist {wd:+.0f}" for s, f, sh, wd in sorted(ks)))
        L.append("")
    Path(a.out).write_text("\n".join(L))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
