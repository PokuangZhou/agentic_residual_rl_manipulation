"""Validation gallery: tactile maps of the real Franka / reBot finger for controlled contacts, as PNG figures.

python -m simple_tactile.gallery --robot franka rebot --out results/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bench import Bench, Scenario, quat_axis_angle, quat_mul

Z, X, Y = [0, 0, 1], [1, 0, 0], [0, 1, 0]


def lying(theta):        # cylinder / capsule axis in the pad plane at theta degrees from the image columns
    return tuple(quat_mul(quat_axis_angle(Z, theta), quat_axis_angle(Y, 90)))


def scenarios():
    q = lambda ax, a: tuple(quat_axis_angle(ax, a))
    return [
        Scenario("no contact (box 5 mm away)", "box", depth=-5e-3),
        Scenario("near: 0.5 mm gap", "box", depth=-5e-4),
        Scenario("within tolerance: 0.1 mm gap", "box", depth=-1e-4),
        Scenario("flat plate, whole pad", "plate"),
        Scenario("flat box face 20x12 mm", "box"),
        Scenario("box face, shifted (+4, +3) mm", "box", u=4e-3, v=3e-3),
        Scenario("box face, rotated 30 deg", "box", quat=q(Z, 30)),
        Scenario("box face tilted 5 deg", "box", quat=q(X, 5)),
        Scenario("edge (box 45 deg)", "box", quat=q(X, 45)),
        Scenario("edge, rotated 60 deg", "box", quat=tuple(quat_mul(quat_axis_angle(Z, 60), quat_axis_angle(X, 45)))),
        Scenario("corner", "box", quat=tuple(quat_mul(quat_axis_angle(X, 35), quat_axis_angle(Y, 45)))),
        Scenario("cylinder r4, 0 deg", "cylinder", quat=lying(0)),
        Scenario("cylinder r4, 45 deg", "cylinder", quat=lying(45)),
        Scenario("cylinder r4, 90 deg", "cylinder", quat=lying(90)),
        Scenario("cylinder end-on (disk)", "cylinder"),
        Scenario("sphere r6", "sphere"),
        Scenario("hexagonal prism face", "hexprism"),
        Scenario("ellipsoid, rotated 20 deg", "ellipsoid", quat=q(Z, 20), depth=6e-4),
        Scenario("capsule, 120 deg", "capsule", quat=lying(120)),
        Scenario("gripper closed, no object", None, finger_q=0.0),
    ]


def render(robot, out_dir, device="cuda:0", cols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .viz import draw_map

    sc = scenarios()
    b = Bench(robot, nworld=len(sc), device=device)
    maps = b.run(sc).cpu().numpy()[:, 0]
    s = b.sensor
    mask = s.mask.cpu().numpy()
    rows = int(np.ceil(len(sc) / cols))
    W, H = s.size
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6 * min(1.0, W / H) + 1, rows * 2.9))
    for ax, scn, im in zip(axs.ravel(), sc, maps):
        draw_map(ax, im, mask, s.size, f"{scn.name}\n{int(im.sum())} taxels")
    for ax in axs.ravel()[len(sc):]:
        ax.axis("off")
    d = s.describe()
    fig.suptitle(f"{robot} {d['finger']}: {d['resolution'][0]}x{d['resolution'][1]} taxels, {d['size_mm'][0]:.1f} x "
                 f"{d['size_mm'][1]:.1f} mm, pitch {d['pitch_mm'][0]:.2f} x {d['pitch_mm'][1]:.2f} mm, tolerance "
                 f"{d['tolerance_mm']:.1f} mm\nwhite = contact, black = none, grey = off pad; axes in mm, fingertip "
                 f"at the top, seen from inside the finger; penetration 0.3 mm unless noted", fontsize=10)
    fig.tight_layout()
    out = Path(out_dir) / f"gallery_{robot}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out, maps, sc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", nargs="+", default=["franka", "rebot"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    for r in a.robot:
        out, maps, sc = render(r, a.out, a.device)
        print(out, {s.name: int(m.sum()) for s, m in zip(sc, maps)})


if __name__ == "__main__":
    main()
