"""PPO training of one shared policy on the GPU (mjlab + MuJoCo Warp) with the original AssembleNIST learner.

Unchanged from AssembleNIST (`assembly_policy.train.Trainer`, imported, not copied): the rollout / GAE code
(`collect`), the PPO update with the adaptive-KL learning rate (`update`), the SimBa actor-critic with the
point-cloud encoder, the reward (success bonus - control cost, action-rate term from --action-rate-start), time-out
bootstrapping, desynchronized episode clocks, the pooled reset bank and Success Guided Sampling (beta sampler),
checkpointing and resuming. Replaced: the simulator (NistGpuEnv / GpuVecEnv instead of CPU MuJoCo workers), the
task registry (rods, pegs, gears), and the evaluation backend (background GPU evaluation). Added: TensorBoard.

python -m nist_mjlab.train --run-dir runs/pegs_pilot --tasks pegs --envs 4096 --iters 1000      # pilot
python -m nist_mjlab.train --run-dir runs/pegs --tasks pegs --envs 8192 --iters 10000           # full scale
python -m nist_mjlab.train --run-dir runs/rebot_pegs --robot rebot --tasks pegs ...            # reBot B601-DM
tensorboard --logdir runs

--robot rebot replaces the Franka by the reBot (nist_mjlab.robots): its scene, 6 + 1 actions, 28-number proprio
frames, gripper points and reset banks (data/banks_rebot); everything else is the same.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from assembly_policy.rl.nets import ActorCritic
from assembly_policy.rl.sampler import ResetSampler
from assembly_policy.sim.env import HISTORY, EnvConfig
from assembly_policy.sim.resets import FAMILIES
from assembly_policy.train import Trainer, load_banks

from .env import OVERFLOW_NAMES, GpuVecEnv
from .robots import get_robot, parse_scales
from .robots.learner import RobotPointTables, prev_arm_slice, robot_collect
from .tasks import BANK_DIR, PROJECT_ROOT, resolve_tasks, with_arms


def parse(argv=None):
    """The original trainer's options (same names and defaults) plus the GPU simulator's."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tasks", default="pegs", help="pegs (default), rods, ins8, gears, or a '+'-separated list")
    ap.add_argument("--robot", default="franka", help="franka (the original), rebot (B601-DM) or rebot@X (base at x = X m)")
    ap.add_argument("--bank-dir", default=None, help="reset banks (default: data/banks, data/banks_rebot for rebot)")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=10000)
    # PPO (AssembleNIST defaults)
    ap.add_argument("--steps", type=int, default=32, help="rollout steps per environment and iteration")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4, help="initial learning rate (adaptive-KL schedule)")
    ap.add_argument("--desired-kl", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--vf-coef", type=float, default=1.0)
    ap.add_argument("--max-grad", type=float, default=1.0)
    ap.add_argument("--init-std", type=float, default=1.0)
    ap.add_argument("--min-std", type=float, default=1e-3)
    ap.add_argument("--max-std", type=float, default=2.0)
    # reset bank and sampler
    ap.add_argument("--sampler", default="beta", choices=["beta", "uniform"])
    ap.add_argument("--eps-q", type=float, default=1e-4, help="beta sampler floor")
    ap.add_argument("--history", type=int, default=50, help="outcomes kept per bank entry (L)")
    ap.add_argument("--bank-per-family", type=int, default=640, help="training entries per (task, reset family)")
    # environment / reward
    ap.add_argument("--action-scale-joints", default=None,
                    help="per-joint action scales, '+'-separated (default: the robot's; Franka "
                         "0.05+0.05+0.05+0.06+0.07+0.1+0.17)")
    ap.add_argument("--cost-coef", type=float, default=2e-5, help="control cost c (actions, joint speeds, torques)")
    ap.add_argument("--action-rate-coef", type=float, default=1e-4)
    ap.add_argument("--action-rate-start", type=int, default=5000)
    ap.add_argument("--n-part", type=int, default=128)
    ap.add_argument("--n-fix", type=int, default=128)
    ap.add_argument("--n-grip", type=int, default=64)
    # GPU simulator
    ap.add_argument("--nconmax", type=int, default=None,
                    help="contacts allocated per world, pooled over worlds (default: per task family, env.BUFFERS)")
    ap.add_argument("--njmax", type=int, default=None, help="constraint rows per world (default: env.BUFFERS)")
    ap.add_argument("--nccdmax", type=int, default=None,
                    help="convex-collision contacts per world, pooled (default: env.BUFFERS; gears need a budget)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--micro-batch", type=int, default=65536, help="samples per forward/backward chunk")
    ap.add_argument("--seed", type=int, default=0)
    # checkpoints / evaluation / logging
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--keep-every", type=int, default=500, help="keep model_<it>.pt (and evaluate it) every N iterations")
    ap.add_argument("--no-eval", action="store_true", help="do not evaluate kept checkpoints in the background")
    ap.add_argument("--eval-device", default=None, help="GPU for the background evaluations (default: --device)")
    ap.add_argument("--no-tensorboard", action="store_true")
    ap.add_argument("--max-hours", type=float, default=1e9, help="save and exit after this wall time")
    a = ap.parse_args(argv)
    robot = get_robot(a.robot)
    if a.bank_dir is None:
        a.bank_dir = str(BANK_DIR if robot.name == "franka" else robot.bank_dir)
    if a.action_scale_joints is None:
        a.action_scale_joints = "+".join(f"{x:g}" for x in robot.action_scale_joints)
    return a


class GpuTrainer(Trainer):
    """assembly_policy.train.Trainer with the GPU vector env; collect() / update() / save() are inherited."""

    def __init__(self, a):    # mirrors Trainer.__init__ (simulator and task registry replaced)
        self.a = a
        self.dev = torch.device(a.device)
        self.tasks = with_arms(resolve_tasks(a.tasks), get_robot(a.robot))    # two-arm robots: each task per arm
        self.run = Path(a.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.bank_S, self.bank_T, self.bank_F = load_banks(self.tasks, a.bank_dir, a.bank_per_family)
        print(f"[train] {len(self.tasks)} tasks {self.tasks}, {len(self.bank_S)} reset-bank entries", flush=True)
        np.random.seed(a.seed); torch.manual_seed(a.seed)
        self.sampler = ResetSampler(len(self.bank_S), a.sampler, a.eps_q, a.history, seed=a.seed)
        self.robot = get_robot(a.robot)
        self.prev_arm = prev_arm_slice(self.robot)
        self.pts = RobotPointTables(self.tasks, a.n_part, a.n_fix, a.n_grip, device=self.dev, robot=self.robot)
        self.model = ActorCritic(self.pts.n_pts, proprio_dim=HISTORY * self.robot.proprio_dim,
                                 act_dim=self.robot.act_dim, init_std=a.init_std, max_std=a.max_std,
                                 min_std=a.min_std).to(self.dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=a.lr)
        self.lr, self.it, self.transitions = a.lr, 0, 0
        self._children = []
        self.ecfg = EnvConfig(nthread=1, cost_coef=a.cost_coef,
                              action_scale_joints=parse_scales(a.action_scale_joints, self.robot.arm_dof))
        # tasks stored as an explicit list so that the original TorchPolicy / evaluate can resolve it too
        self.args = dict(vars(a), tasks="+".join(self.tasks), backend="mjlab/mujoco_warp",
                         env={k: v for k, v in dataclasses.asdict(self.ecfg).items() if k != "nthread"})
        (self.run / "config.json").write_text(json.dumps(self.args, indent=1))
        self._maybe_resume()
        horizon = int(round(self.ecfg.horizon_s / self.ecfg.control_dt))
        t0 = np.random.default_rng(a.seed + 7).integers(0, horizon, a.envs)   # desynchronized episode clocks
        t = time.time()
        self.env = GpuVecEnv(self.tasks, a.envs, self.ecfg, self._provider, t0, device=a.device,
                             nconmax=a.nconmax, njmax=a.njmax, nccdmax=a.nccdmax, robot=self.robot.name)
        print(f"[train] GPU environment ({a.envs} worlds, {self.env.env.substeps} substeps / control step) "
              f"ready in {time.time() - t:.1f}s", flush=True)
        self.tb = None
        if not a.no_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.run / "tb"), purge_step=self.it + 1 if self.it else None)
        self._logged_evals: set[str] = set()

    def collect(self):
        """The original rollout; for robots other than the Franka with the action layout bound to the robot."""
        if self.robot.name == "franka":
            return Trainer.collect(self)
        return robot_collect(self)

    # ------------------------------------------------------------------ background evaluation on the GPU
    def _evaluate(self, ck):
        out = self.run / "eval" / f"{ck.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        log = open(out.with_suffix(".log"), "w")
        self._children.append(subprocess.Popen(
            [sys.executable, "-m", "nist_mjlab.evaluate", "--policy", str(ck), "--tasks", "+".join(self.tasks),
             "--bank-dir", str(self.a.bank_dir), "--out", str(out), "--device", self.a.eval_device or self.a.device]
            + [f"--{k}={v}" for k in ("nconmax", "njmax", "nccdmax") if (v := getattr(self.a, k)) is not None],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT)))

    def _log_evals(self):
        """Put finished background evaluations into TensorBoard (at the checkpoint's iteration)."""
        if self.tb is None:
            return
        for f in sorted((self.run / "eval").glob("model_*.json")):
            if f.name in self._logged_evals:
                continue
            try:
                r = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue          # still being written
            it = int(r.get("meta", {}).get("iteration") or int(f.stem.split("_")[1]))
            self.tb.add_scalar("eval/success", r["overall"]["mean"], it)
            self.tb.add_scalar("eval/safety", r["overall"]["safety"], it)
            for t, v in r["per_task"].items():
                self.tb.add_scalar(f"eval_task/{t}", v["mean"], it)
            for fam, v in r["per_family"].items():
                if v["mean"] is not None:
                    self.tb.add_scalar(f"eval_family/{fam}", v["mean"], it)
            self.tb.flush()
            self._logged_evals.add(f.name)

    def _log_tb(self, rec):
        if self.tb is None:
            return
        it, w = rec["it"], self.tb
        for k in ("success", "safety", "ep_len", "episodes"):
            w.add_scalar(f"train/{k}", rec[k], it)
        for k in ("pi", "vf", "ent", "kl"):
            w.add_scalar(f"loss/{k}", rec[k], it)
        for k in ("lr", "std"):
            w.add_scalar(f"policy/{k}", rec[k], it)
        w.add_scalar("perf/fps", rec["fps"], it)
        w.add_scalar("perf/t_sim", rec["t_sim"], it)
        w.add_scalar("perf/t_update", rec["t_update"], it)
        w.add_scalar("perf/transitions", rec["transitions"], it)
        w.add_scalar("sampler/visited", rec["visited"], it)
        w.add_scalar("sampler/entropy_ratio", rec["sampler_entropy"], it)
        w.add_scalar("sampler/mean_p_hat", rec["sampler_p_mean"], it)
        for f, v in rec["fam_success"].items():
            if v is not None:
                w.add_scalar(f"train_family/{f}", v, it)
        for t, v in rec["task_success"].items():
            if v is not None:
                w.add_scalar(f"train_task/{t}", v, it)
        w.add_scalar("sim/unstable", rec["unstable"], it)
        for k in ("nacon_frac", "max_nefc_frac", "peak_nacon_frac", "peak_nefc_frac", "overflow_total"):
            w.add_scalar(f"sim/{k}", rec[k], it)

    # ------------------------------------------------------------------ loop (Trainer.train + TensorBoard / GPU stats)
    def train(self):
        a = self.a
        log_f = open(self.run / "log.jsonl", "a")
        t_start = time.time()
        env = self.env.env
        while self.it < a.iters:
            t0 = time.time()
            n_unstable0 = int(env.unstable_total)
            batch, st = self.collect()
            t1 = time.time()
            losses = self.update(batch)
            self.it += 1
            n_ep = max(st["done"], 1)
            visited = self.sampler.cnt > 0
            rec = dict(it=self.it, transitions=self.transitions, fps=a.envs * a.steps / (time.time() - t0),
                       t_sim=st["sim"], t_update=time.time() - t1, lr=self.lr, std=float(self.model.std().detach().mean()),
                       episodes=st["done"], success=st["success"] / n_ep, safety=st["safety"] / n_ep,
                       ep_len=float(np.mean(st["ep_len"])) if st["ep_len"] else 0.0,
                       fam_success={f: (st["fam_s"][i] / st["fam_n"][i] if st["fam_n"][i] else None) for i, f in enumerate(FAMILIES)},
                       task_success={t: (st["task_s"][i] / st["task_n"][i] if st["task_n"][i] else None) for i, t in enumerate(self.tasks)},
                       visited=float(visited.mean()), sampler_entropy=self.sampler.entropy_ratio(),
                       sampler_p_mean=float(self.sampler.p_hat()[visited].mean()) if visited.any() else 0.0,
                       unstable=(int(env.unstable_total) - n_unstable0) / n_ep, **self._sim_stats(), **losses)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            self._log_tb(rec)
            if self.it % 10 == 0 or self.it <= 3:
                fam = " ".join(f"{f[:4]}={v:.2f}" for f, v in rec["fam_success"].items() if v is not None)
                print(f"it {self.it} T={self.transitions / 1e6:.1f}M fps={rec['fps']:.0f} train_success={rec['success']:.3f} "
                      f"[{fam}] safety={rec['safety']:.3f} len={rec['ep_len']:.0f} kl={losses['kl']:.4f} lr={self.lr:.1e} "
                      f"std={rec['std']:.3f} sim={st['sim']:.1f}s update={rec['t_update']:.1f}s", flush=True)
                self._log_evals()
            if self.it % a.save_every == 0 or self.it == a.iters:
                self.save(keep=self.it % a.keep_every == 0 or self.it == a.iters)
            if (time.time() - t_start) / 3600 > a.max_hours:
                self.save()
                break

    def _sim_stats(self):
        cs = self.env.env.contact_stats()
        if cs["overflow_total"] and not getattr(self, "_warned_overflow", False):
            bits = cs["overflow_bits"]
            names = [n for i, n in enumerate(OVERFLOW_NAMES) if bits >> i & 1]
            fix = {"NEFC": "--njmax", "NARROWPHASE": "--nconmax", "CCD": "--nccdmax"}
            hint = sorted({fix[n] for n in names if n in fix})
            print(f"[train] WARNING: {cs['overflow_total']} world-steps overflowed in MuJoCo Warp "
                  f"({'/'.join(names)}, bits {bits:#x}); those worlds are ended as unstable"
                  + (f"; increase {' / '.join(hint)}" if hint else
                     " (EPA_HORIZON is a fixed MuJoCo Warp limit, not a buffer option)"), flush=True)
            self._warned_overflow = True
        return dict(nacon_frac=cs["nacon"] / cs["naconmax"], max_nefc_frac=cs["max_nefc"] / cs["njmax"],
                    peak_nacon_frac=cs["peak_nacon"] / cs["naconmax"], peak_nefc_frac=cs["peak_nefc"] / cs["njmax"],
                    overflow_total=cs["overflow_total"], overflow_bits=cs["overflow_bits"])

    def finish(self):
        for p in self._children:    # let the background evaluations of the last kept checkpoints finish
            p.wait()
        self._log_evals()
        if self.tb is not None:
            self.tb.close()


def main(argv=None):
    tr = GpuTrainer(parse(argv))
    tr.train()
    tr.finish()


if __name__ == "__main__":
    main()
