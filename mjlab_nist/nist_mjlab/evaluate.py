"""Evaluation on the GPU with the original AssembleNIST protocol (AlphaNIST paper, Fig. 7).

Frozen evaluation bank, uniform within each task, 5 seeds x 32 trials per task; success = full assembly (all
keypoints within 1 mm) within 15 s without a simultaneous safety failure. By default the keypoint test accepts the
part's symmetric poses (env.part_symmetries: a rod or peg seated upside down is assembled); --original-success uses
the original criterion (the part's own keypoints only). Actions are sampled from the policy (as in
the paper) or, with --deterministic, the policy mean. All episodes of an evaluation run in parallel worlds.

python -m nist_mjlab.evaluate --policy runs/pegs_pilot/model_001000.pt --out runs/pegs_pilot/eval/model_001000.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from assembly_policy.evaluate import env_config, wilson
from assembly_policy.sim.resets import FAMILIES

from .env import NistGpuEnv
from .robots import get_robot
from .robots.learner import make_policy
from .tasks import BANK_DIR, resolve_tasks, with_arms


def default_bank_dir(robot: str) -> str:
    return str(BANK_DIR if robot == "franka" else get_robot(robot).bank_dir)


def evaluate(policy, tasks, bank_dir, cfg, seeds=(0, 1, 2, 3, 4), trials=32, device="cuda:0", env=None, **env_kw):
    """Same entries, outcome bookkeeping and result layout as assembly_policy.evaluate.evaluate."""
    banks = [np.load(Path(bank_dir) / f"{t}_eval.npz") for t in tasks]
    entries = []  # (seed, task, idx)
    for s in seeds:
        rng = np.random.default_rng(10_000 + s)
        for k, b in enumerate(banks):
            for i in rng.integers(0, len(b["states"]), trials):
                entries.append((s, k, i))
    E = np.array(entries)
    N = len(E)
    if env is None:
        env = NistGpuEnv(tasks, N, cfg, device=device, **env_kw)
    assert env.N == N
    env.set_states(np.arange(N), np.stack([banks[k]["states"][i] for _, k, i in E]), E[:, 1])
    fam = np.array([banks[k]["family"][i] for _, k, i in E])
    done_at = np.full(N, -1); success = np.zeros(N, bool); safety = np.zeros(N, bool); unstable = np.zeros(N, bool)
    torch.manual_seed(0)
    t0 = time.time()
    for t in range(env.horizon):
        _, done, info = env.step(policy(env))
        done = done.cpu().numpy()
        newly = (done_at < 0) & done          # finished episodes keep stepping but their outcome is frozen
        done_at[newly] = t
        success[newly] = info["success"].cpu().numpy()[newly]
        safety[newly] = info["safety"].cpu().numpy()[newly]
        unstable[newly] = info["unstable"].cpu().numpy()[newly]
        if (done_at >= 0).all():
            break
    wall = time.time() - t0
    per_seed = [success[E[:, 0] == s].mean() for s in seeds]
    res = dict(overall=dict(mean=float(np.mean(per_seed)), std=float(np.std(per_seed)), per_seed=[float(x) for x in per_seed],
                            wilson95=wilson(int(success.sum()), N), n=N, safety=float(safety.mean()),
                            unstable=float(unstable.mean()),
                            mean_len_success=float((done_at[success] + 1).mean()) if success.any() else None),
               per_task={}, per_family={}, wall_s=wall, sim=dict(env.contact_stats(), buffers=env.buffers))
    for k, t in enumerate(tasks):
        m = E[:, 1] == k
        ps = [success[m & (E[:, 0] == s)].mean() for s in seeds]
        res["per_task"][t] = dict(mean=float(np.mean(ps)), std=float(np.std(ps)), per_seed=[float(x) for x in ps],
                                  n=int(m.sum()), safety=float(safety[m].mean()),
                                  by_family={f: float(success[m & (fam == i)].mean()) if (m & (fam == i)).any() else None
                                             for i, f in enumerate(FAMILIES)})
    for i, f in enumerate(FAMILIES):
        m = fam == i
        res["per_family"][f] = dict(mean=float(success[m].mean()) if m.any() else None, n=int(m.sum()))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint (model_*.pt of this project or of AssembleNIST)")
    ap.add_argument("--tasks", default=None, help="task set / '+' list (default: the checkpoint's training tasks)")
    ap.add_argument("--bank-dir", default=None, help="default: the checkpoint robot's banks (data/banks[_rebot])")
    ap.add_argument("--robot", default=None, help="run the policy on this robot variant (e.g. rebot@0.14; default: the checkpoint's)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--deterministic", action="store_true", help="mean actions (default: sampled, as in the paper)")
    ap.add_argument("--original-success", action="store_true",
                    help="the original success test: no upside-down (symmetric) part poses accepted")
    for k in ("nconmax", "njmax", "nccdmax"):
        ap.add_argument(f"--{k}", type=int, default=None, help="buffer size per world (default: env.BUFFERS)")
    a = ap.parse_args(argv)
    ck = torch.load(a.policy, map_location="cpu", weights_only=False)
    robot = a.robot or ck["args"].get("robot", "franka")
    tasks = with_arms(resolve_tasks(a.tasks or ck["args"].get("tasks", "pegs")), get_robot(robot))
    a.bank_dir = a.bank_dir or default_bank_dir(robot)
    pol = make_policy(a.policy, tasks, a.device, deterministic=a.deterministic)
    cfg = env_config(pol.args, 1)
    res = evaluate(pol, tasks, a.bank_dir, cfg, seeds=tuple(range(a.seeds)), trials=a.trials, device=a.device,
                   nconmax=a.nconmax, njmax=a.njmax, nccdmax=a.nccdmax, robot=robot,
                   symmetric_success=not a.original_success)
    res["meta"] = dict(policy=str(a.policy), tasks=tasks, robot=robot, bank_dir=str(a.bank_dir), deterministic=a.deterministic,
                       iteration=pol.it, transitions=pol.transitions, backend="mjlab/mujoco_warp",
                       success_criterion="original" if a.original_success else "symmetric",
                       env={k: v for k, v in dataclasses.asdict(cfg).items() if k != "nthread"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(overall=res["overall"], per_task={t: v["mean"] for t, v in res["per_task"].items()},
                          per_family=res["per_family"], wall_s=res["wall_s"])))


if __name__ == "__main__":
    main()
