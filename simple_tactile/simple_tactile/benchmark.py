"""Throughput of the NIST GPU env with and without the tactile sensor.

python -m simple_tactile.benchmark                       # Franka + reBot pegs, 4,096 and 8,192 envs
python -m simple_tactile.benchmark --robot rebot --tasks gears --envs 4096

Every configuration runs in a fresh subprocess (clean GPU memory). Worlds start from evaluation-bank states (parts
on the board, in the hand, at the fixture) and hold zero actions, so the pad is in contact in a realistic share of
worlds. Timed: env.step + env.observe (the policy's observation, including the tactile clone) per control step.
Also timed: one tactile frame on its own (sensor.cast()).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODES = {"off": None, "30hz": 30.0, "every_substep": 0.0}


def run_one(robot, tasks_s, n, mode, steps, device="cuda:0"):
    import numpy as np
    import torch
    from nist_mjlab.env import NistGpuEnv
    from nist_mjlab.evaluate import default_bank_dir
    from nist_mjlab.tasks import resolve_tasks
    from simple_tactile import TactileSensorCfg

    tasks = resolve_tasks(tasks_s)
    cfg = None if mode == "off" else TactileSensorCfg(update_hz=MODES[mode] or None)
    env = NistGpuEnv(tasks, n, robot=robot, validate=False, device=device, tactile=cfg)
    banks = [np.load(Path(default_bank_dir(robot)) / f"{t}_eval.npz") for t in tasks]
    rng = np.random.default_rng(0)
    tk = rng.integers(0, len(tasks), n)
    S = np.stack([banks[k]["states"][rng.integers(0, len(banks[k]["states"]))] for k in tk])
    env.set_states(np.arange(n), S, tk)
    act = torch.zeros(n, env.robot.act_dim, device=device)
    for _ in range(5):
        env.step(act); env.observe()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(steps):
        env.step(act); env.observe()
    t1.record(); torch.cuda.synchronize()
    ms = t0.elapsed_time(t1) / steps
    out = dict(robot=robot, tasks=tasks_s, envs=n, mode=mode, ms_per_step=ms, env_steps_per_s=n / ms * 1e3,
               gpu_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if env.tactile is not None:
        s = env.tactile
        for _ in range(3):
            s.cast()
        t0.record()
        for _ in range(20):
            s.cast()
        t1.record(); torch.cuda.synchronize()
        f = t0.elapsed_time(t1) / 20
        img = s.image.flatten(1).sum(1)
        out.update(frame_ms=f, rays_per_s=n * s._pixel.shape[0] / f * 1e3, contact_worlds=float((img > 0).float().mean()),
                   frames=s.frames, sim_s=env.steps_done * env.ecfg.control_dt)
    print("RESULT " + json.dumps(out), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", nargs="+", default=["franka", "rebot"])
    ap.add_argument("--tasks", default="pegs")
    ap.add_argument("--envs", nargs="+", type=int, default=[4096, 8192])
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "benchmark.json"))
    ap.add_argument("--one", nargs=4, metavar=("ROBOT", "TASKS", "ENVS", "MODE"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:
        r, t, n, m = a.one
        run_one(r, t, int(n), m, a.steps)
        return
    res = []
    for r in a.robot:
        for n in a.envs:
            for m in a.modes:
                p = subprocess.run([sys.executable, "-m", "simple_tactile.benchmark", "--one", r, a.tasks, str(n), m,
                                    "--steps", str(a.steps)], capture_output=True, text=True)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if not line:
                    print(p.stdout[-2000:], p.stderr[-2000:])
                    continue
                res.append(json.loads(line[0][7:]))
                x = res[-1]
                print(f"{r:7s} {a.tasks:6s} {n:6d} {m:14s} {x['ms_per_step']:7.2f} ms/step {x['env_steps_per_s']:9.0f} "
                      f"env-steps/s" + (f"  frame {x['frame_ms']:.2f} ms ({x['rays_per_s'] / 1e9:.2f} G rays/s, "
                                        f"{100 * x['contact_worlds']:.0f}% worlds in contact)" if "frame_ms" in x else ""),
                      flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else []
    keep = [o for o in old if (o["robot"], o["tasks"], o["envs"], o["mode"]) not in
            {(x["robot"], x["tasks"], x["envs"], x["mode"]) for x in res}]
    Path(a.out).write_text(json.dumps(keep + res, indent=1))


if __name__ == "__main__":
    main()
