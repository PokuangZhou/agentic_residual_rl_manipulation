"""Build the reset banks of one robot (CPU, multiprocess): the original AssembleNIST bank builder
(scripts/build_banks.py: same families, sizes, seeds, file format and train/eval disjointness check) with the
robot-aware reset generator (nist_mjlab.robots.resets).

python -m nist_mjlab.build_banks --robot rebot --tasks pegs+rods+gears --workers 20
Output: <robot bank dir>/<task>_{train,eval}.npz (+ .json statistics); the Franka banks are in data/banks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from assembly_policy.sim.env import EnvConfig
from assembly_policy.sim.scene import PhysicsConfig

from .robots import get_robot
from .tasks import resolve_tasks, with_arms

FAMILIES = ("loose", "pickup", "inhand", "partial", "near")


def seed_for(*keys):
    return int.from_bytes(hashlib.sha256("/".join(map(str, keys)).encode()).digest()[:8], "little")


def work(args):
    from .robots.resets import RobotResetGenerator
    robot, task, split, fam, worker, n, fine = args
    # the Franka keeps the original seed namespace; other robots get their own
    ns = "assemblenist_v1" if robot == "franka" else f"assemblenist_v1/{robot}"
    g = RobotResetGenerator(task, robot, PhysicsConfig(fine_families=fine), seed=seed_for(ns, task, split, fam, worker))
    t0 = time.time()
    S, tries = g.generate(fam, n)
    return fam, worker, S, np.asarray(g.levels), tries, time.time() - t0


def row_hashes(S):
    return {hashlib.sha1(np.round(s[1:], 9).tobytes()).hexdigest() for s in S}


def build(robot, task, split, per_family, pool, workers, out, fine):
    jobs = []
    for fam in FAMILIES:
        per = [per_family // workers + (i < per_family % workers) for i in range(workers)]
        jobs += [(robot, task, split, fam, w, n, fine) for w, n in enumerate(per) if n > 0]
    t0 = time.time()
    res = pool.map(work, jobs, chunksize=1)
    states, fams, levels, stats = [], [], [], {}
    for fam, w, S, lv, tries, el in sorted(res, key=lambda r: (FAMILIES.index(r[0]), r[1])):
        states.append(S); fams.append(np.full(len(S), FAMILIES.index(fam))); levels.append(lv)
        st = stats.setdefault(fam, dict(n=0, attempts=0, cpu_s=0.0))
        st["n"] += len(S); st["attempts"] += tries; st["cpu_s"] += round(el, 1)
    S, F, Lv = np.concatenate(states), np.concatenate(fams), np.concatenate(levels)
    if split == "eval" and (out / f"{task}_train.npz").exists():
        overlap = len(row_hashes(S) & row_hashes(np.load(out / f"{task}_train.npz")["states"]))
        assert overlap == 0, f"{overlap} eval states identical to training states"
    np.savez_compressed(out / f"{task}_{split}.npz", states=S, family=F, level=Lv)
    meta = dict(robot=robot, task=task, split=split, per_family=per_family, families=FAMILIES, fine_families=fine,
                stats=stats, wall_s=round(time.time() - t0, 1), workers=workers)
    (out / f"{task}_{split}.json").write_text(json.dumps(meta, indent=1))
    print(f"{robot} {task} {split}: {len(S)} states in {meta['wall_s']:.0f} s "
          f"(attempts per state: " + ", ".join(f"{f} {v['attempts'] / max(v['n'], 1):.1f}" for f, v in stats.items()) + ")",
          flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="franka", help="franka, rebot or rebot@X (base at x = X m)")
    ap.add_argument("--tasks", default="pegs+rods+gears")
    ap.add_argument("--per-family", type=int, default=640, help="training states per (task, family)")
    ap.add_argument("--eval-per-family", type=int, default=128, help="evaluation states per (task, family)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default=None, help="default: the robot's bank directory")
    ap.add_argument("--fine-families", default=EnvConfig.fine_families)
    a = ap.parse_args(argv)
    out = Path(a.out or get_robot(a.robot).bank_dir)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        for task in with_arms(resolve_tasks(a.tasks), get_robot(a.robot)):
            build(a.robot, task, "train", a.per_family, pool, a.workers, out, a.fine_families)
            build(a.robot, task, "eval", a.eval_per_family, pool, a.workers, out, a.fine_families)


if __name__ == "__main__":
    main()
