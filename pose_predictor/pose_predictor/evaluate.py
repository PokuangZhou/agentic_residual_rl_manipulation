"""Closed-loop evaluation: the frozen RL policy acting on predicted part poses only (no privileged pose).

Same protocol and episodes as nist_mjlab.evaluate (eval reset bank, 5 seeds x 32 trials per task, sampled actions,
symmetric success criterion), with the part pose the policy sees replaced by the predictor's canonical estimate. Also
reports the estimation errors along the closed-loop episodes (every step of every still-running episode), by start
family, and the same episodes with the true pose as the reference (--reference).

python -m pose_predictor.evaluate --predictor runs/pp_pilot/predictor.pt --out runs/pp_pilot/eval.json --reference
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from assembly_policy.evaluate import env_config
from assembly_policy.sim.resets import FAMILIES
from nist_mjlab.env import NistGpuEnv
from nist_mjlab.evaluate import evaluate
from nist_mjlab.robots.learner import make_policy

from .cameras import CameraRigCfg
from .model import PosePredictor
from .rollout import PredictedPosePolicy
from .symmetry import task_symmetry


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    tasks = a["tasks"]
    pol = make_policy(a["policy"], tasks, device)
    model = PosePredictor(a["cameras"], len(tasks), pol.model.norm.mean.numel(), tactile=a["tactile"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    syms = [task_symmetry(pol.robot, t, pol.pts.part[int(pol.remap[k])].cpu().numpy()) for k, t in enumerate(tasks)]
    return ck, a, tasks, pol, model, syms


def summarize(wrapper, env, fam, n_tasks):
    """Estimation errors over all logged (step, world) pairs: median / p90 / mean by family, and by phase."""
    if not wrapper.log:
        return {}
    task = torch.cat([x[1] for x in wrapper.log]).numpy()
    pt, ce, ang = (torch.cat([x[i] for x in wrapper.log]).numpy() for i in (2, 3, 4))
    world = torch.cat([x[5] for x in wrapper.log]).numpy()
    f = fam[world]
    stat = lambda v: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(np.mean(v)))
    out = dict(all=dict(point_mm=stat(1e3 * pt), centre_mm=stat(1e3 * ce), rot_deg=stat(ang), n=int(len(pt))))
    for i, name in enumerate(FAMILIES):
        m = f == i
        if m.any():
            out[name] = dict(point_mm=stat(1e3 * pt[m]), centre_mm=stat(1e3 * ce[m]), rot_deg=stat(ang[m]), n=int(m.sum()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--reference", action="store_true", help="also run the same episodes on the true pose")
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args(argv)
    ck, args, tasks, pol, model, syms = load(a.predictor, a.device)
    cfg = env_config(pol.args, 1)
    N = a.seeds * a.trials * len(tasks)
    tac = None
    if args["tactile"]:
        from simple_tactile import TactileSensorCfg
        tac = TactileSensorCfg()
    env = NistGpuEnv(tasks, N, cfg, device=a.device, robot=pol.robot.name, cameras=CameraRigCfg(active=args["cameras"]),
                     tactile=tac)
    bank_dir = pol.robot.bank_dir
    res = dict(meta=dict(predictor=str(a.predictor), step=ck.get("step"), cameras=args["cameras"], tactile=args["tactile"],
                         tasks=tasks, policy=args["policy"], robot=pol.robot.name, deterministic=a.deterministic))
    modes = ["predicted"] + (["true"] if a.reference else [])
    for mode in modes:
        w = PredictedPosePolicy(model, pol, syms, env, mode=mode, deterministic=a.deterministic)
        step0 = env.step

        def step(action, step0=step0, w=w):
            r, done, info = step0(action)
            w.track_done(done)
            return r, done, info
        env.step = step
        t = time.time()
        r = evaluate(w, tasks, bank_dir, cfg, seeds=tuple(range(a.seeds)), trials=a.trials, device=a.device, env=env)
        env.step = step0
        # family of every world: the evaluation's entry order (seed, task, index), as nist_mjlab.evaluate builds it
        banks = [np.load(Path(bank_dir) / f"{t}_eval.npz") for t in tasks]
        fam = []
        for s in range(a.seeds):
            rng = np.random.default_rng(10_000 + s)
            for k, b in enumerate(banks):
                fam += [int(b["family"][i]) for i in rng.integers(0, len(b["states"]), a.trials)]
        fam = np.asarray(fam)
        res[mode] = dict(overall=r["overall"], per_family=r["per_family"], per_task=r["per_task"], wall_s=time.time() - t,
                         errors=summarize(w, env, fam, len(tasks)) if mode == "predicted" else None)
        o = r["overall"]
        print(f"[{mode}] success {100 * o['mean']:.1f}% (+-{100 * o['std']:.1f} over seeds), safety {o['safety']:.3f}, "
              f"by family " + " ".join(f"{k}={100 * v['mean']:.0f}" for k, v in r["per_family"].items() if v["mean"] is not None)
              + f" | {time.time() - t:.0f}s", flush=True)
        if mode == "predicted" and res[mode]["errors"]:
            e = res[mode]["errors"]
            print("  estimation (median / p90): " + "  ".join(
                f"{k}: {v['centre_mm']['median']:.2f}/{v['centre_mm']['p90']:.2f} mm, {v['rot_deg']['median']:.1f}/"
                f"{v['rot_deg']['p90']:.1f} deg" for k, v in e.items()), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
