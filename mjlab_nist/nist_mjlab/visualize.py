"""Visualization: policy rollout videos and learning curves.

video   roll out a checkpoint on the GPU (all episodes in parallel), record the state of every control step, then
        render the episodes on the CPU with the original AssembleNIST visual scene (build_xml(task, visual=True):
        original part / fixture meshes, lights) at 25 fps (real time), with a caption per episode.
showcase  polished 1080p / 50 fps film of trained policies: per clip a real-time wide shot and a slow-motion
        close-up of the insertion, studio lighting, captions (nist_mjlab/showcase.py).
curves  learning curves of a run (training success per family / task, safety, episode length, PPO statistics,
        throughput, and the background GPU evaluations) as one PNG.

MUJOCO_GL=egl python -m nist_mjlab.visualize video --policy runs/pegs_pilot_e4096/model_001000.pt --family loose \
    --episodes 2 --out runs/pegs_pilot_e4096/videos/loose.mp4
python -m nist_mjlab.visualize curves --run-dir runs/pegs_pilot_e4096
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")


# ----------------------------------------------------------------------------------------------------- video
def record(policy_path, tasks, bank_dir, family, episodes, seed, deterministic, device):
    """Run `episodes` starts per task (eval bank, chosen family) in parallel GPU worlds; returns per-episode
    qpos trajectories (until done) and outcomes."""
    import torch
    from assembly_policy.evaluate import env_config
    from assembly_policy.sim.resets import FAMILIES
    from .env import NistGpuEnv
    from .robots.learner import make_policy

    rng = np.random.default_rng(seed)
    S, T, F = [], [], []
    for k, t in enumerate(tasks):
        z = np.load(Path(bank_dir) / f"{t}_eval.npz")
        pool = np.arange(len(z["states"])) if family == "all" else np.nonzero(z["family"] == FAMILIES.index(family))[0]
        idx = rng.choice(pool, episodes, replace=len(pool) < episodes)
        S.append(z["states"][idx]); T += [k] * episodes; F += list(z["family"][idx])
    S, T = np.concatenate(S), np.asarray(T)
    pol = make_policy(policy_path, tasks, device, deterministic=deterministic)
    robot = pol.args.get("robot", "franka")
    env = NistGpuEnv(tasks, len(S), env_config(pol.args, 1), device=device, robot=robot)
    env.set_states(np.arange(len(S)), S, T)
    torch.manual_seed(seed)
    traj = [env.qpos.double().cpu().numpy()]
    done_at = np.full(len(S), -1); success = np.zeros(len(S), bool); safety = np.zeros(len(S), bool)
    for t in range(env.horizon):
        _, done, info = env.step(pol(env))
        traj.append(env.qpos.double().cpu().numpy())
        done = done.cpu().numpy()
        newly = (done_at < 0) & done
        done_at[newly] = t
        success[newly] = info["success"].cpu().numpy()[newly]; safety[newly] = info["safety"].cpu().numpy()[newly]
        if (done_at >= 0).all():
            break
    traj = np.stack(traj, 1)                   # (episodes, steps + 1, nq)
    out = []
    for i in range(len(S)):
        end = (done_at[i] + 1) if done_at[i] >= 0 else traj.shape[1] - 1
        out.append(dict(task=tasks[T[i]], family=FAMILIES[F[i]], qpos=traj[i, :end + 1], success=bool(success[i]),
                        safety=bool(safety[i]), steps=int(end), robot=robot, part_qpos=env.pq))
    return out, env.ecfg.control_dt


def render(episodes, out, control_dt, width=960, height=720, hold_s=1.0):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw
    from assembly_policy.sim.tasks import TASKS, scene_pose
    from .robots import get_robot

    fps = int(round(1.0 / control_dt))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    models = {}
    for ep in episodes:
        t, robot = ep["task"], ep.get("robot", "franka")
        if (t, robot) not in models:
            m = mujoco.MjModel.from_xml_string(get_robot(robot).build_xml(t, visual=True))
            m.vis.global_.offwidth, m.vis.global_.offheight = max(width, 640), max(height, 480)
            models[(t, robot)] = (m, mujoco.MjData(m), mujoco.Renderer(m, height, width))
        m, d, r = models[(t, robot)]
        cam = mujoco.MjvCamera()
        fix = scene_pose(TASKS[t].fixture_scene)[0]
        pq = ep.get("part_qpos", 9)
        part0 = ep["qpos"][0, pq:pq + 3]
        cam.lookat[:] = 0.5 * (part0 + fix) + [0.0, 0.0, 0.02]
        cam.distance = float(np.clip(1.3 * np.linalg.norm(part0 - fix) + 0.3, 0.35, 0.95))
        cam.azimuth, cam.elevation = 150.0, -35.0
        outcome = "SUCCESS" if ep["success"] else ("SAFETY STOP" if ep["safety"] else "time-out")
        frames = list(ep["qpos"]) + [ep["qpos"][-1]] * int(hold_s * fps)
        for k, q in enumerate(frames):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            tt = min(k, ep["steps"]) * control_dt
            draw.rectangle([0, 0, width, 28], fill=(0, 0, 0))
            draw.text((10, 7), f"{t}  |  {ep['family']} start  |  t = {tt:5.2f} s  |  "
                               f"{outcome if k >= ep['steps'] else '...'}", fill=(255, 255, 255))
            writer.append_data(np.asarray(img))
    writer.close()
    for _, _, r in models.values():
        r.close()


def cmd_video(a):
    import torch
    from .evaluate import default_bank_dir
    from .tasks import resolve_tasks
    ck = torch.load(a.policy, map_location="cpu", weights_only=False)
    tasks = resolve_tasks(a.tasks or ck["args"].get("tasks", "pegs"))
    bank_dir = a.bank_dir or default_bank_dir(ck["args"].get("robot", "franka"))
    eps, dt = record(a.policy, tasks, bank_dir, a.family, a.episodes, a.seed, a.deterministic, a.device)
    if a.only_success:
        eps = [e for e in eps if e["success"]] or eps
    render(eps, a.out, dt, a.width, a.height)
    n = len(eps)
    print(json.dumps(dict(out=str(a.out), episodes=n, success=sum(e["success"] for e in eps),
                          per_episode=[(e["task"], e["family"], e["success"], round(e["steps"] * dt, 2)) for e in eps])))


# ----------------------------------------------------------------------------------------------------- curves
def cmd_curves(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run_dir)
    recs = [json.loads(l) for l in open(run / "log.jsonl")]
    it = np.array([r["it"] for r in recs])
    sm = lambda x, k=a.smooth: np.convolve(np.asarray(x, float), np.ones(k) / k, mode="valid") if len(x) >= k else np.asarray(x, float)
    its = lambda k=a.smooth: it[k - 1:] if len(it) >= k else it
    evals = []
    for f in sorted((run / "eval").glob("model_*.json")):
        try:
            evals.append(json.loads(f.read_text()))
        except json.JSONDecodeError:
            pass
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    a0 = ax[0, 0]
    a0.plot(its(), sm([r["success"] for r in recs]), label="train (SGS-sampled starts)", color="k")
    if evals:
        ei = [e["meta"]["iteration"] for e in evals]
        a0.errorbar(ei, [e["overall"]["mean"] for e in evals], yerr=[e["overall"]["std"] for e in evals], marker="o",
                    color="tab:red", label="evaluation (uniform eval bank, 5x32 per task)")
    a0.set(title="success rate", xlabel="iteration", ylim=(0, 1)); a0.legend(); a0.grid(alpha=.3)
    a1 = ax[0, 1]
    fams = list(recs[-1]["fam_success"])
    for f in fams:
        x = [(r["it"], r["fam_success"][f]) for r in recs if r["fam_success"][f] is not None]
        if len(x) >= a.smooth:
            a1.plot(np.array(x)[a.smooth - 1:, 0], sm([v for _, v in x]), label=f)
    a1.set(title="train success by reset family", xlabel="iteration", ylim=(0, 1)); a1.legend(); a1.grid(alpha=.3)
    a2 = ax[0, 2]
    if evals:
        for t in evals[-1]["per_task"]:
            a2.plot(ei, [e["per_task"][t]["mean"] for e in evals], marker="o", label=t)
        for f in evals[-1]["per_family"]:
            a2.plot(ei, [e["per_family"][f]["mean"] for e in evals], ls="--", alpha=.6, label=f"{f} (family)")
    a2.set(title="evaluation success by task / family", xlabel="iteration", ylim=(0, 1)); a2.legend(fontsize=8); a2.grid(alpha=.3)
    a3 = ax[1, 0]
    a3.plot(its(), sm([r["safety"] for r in recs]), label="safety failures / episode")
    a3.plot(its(), sm([r.get("unstable", 0) for r in recs]), label="numerically unstable / episode")
    a3b = a3.twinx(); a3b.plot(its(), sm([r["ep_len"] for r in recs]), color="tab:green", label="episode length")
    a3b.set_ylabel("episode length (control steps)")
    a3.set(title="safety and episode length", xlabel="iteration"); a3.legend(loc="upper left"); a3b.legend(loc="upper right"); a3.grid(alpha=.3)
    a4 = ax[1, 1]
    a4.plot(it, [r["std"] for r in recs], label="policy std"); a4.plot(it, np.array([r["lr"] for r in recs]) * 1e3, label="lr x 1e3")
    a4.plot(its(), sm([r["kl"] for r in recs]) * 100, label="KL x 100")
    a4.set(title="PPO", xlabel="iteration"); a4.legend(); a4.grid(alpha=.3)
    a5 = ax[1, 2]
    a5.plot(it, [r["fps"] for r in recs], label="env steps / s (incl. update)")
    a5.set(title=f"throughput ({recs[-1]['transitions'] / 1e6:.0f} M transitions)", xlabel="iteration"); a5.legend(); a5.grid(alpha=.3)
    fig.suptitle(f"{run.name}")
    fig.tight_layout()
    out = Path(a.out or run / "curves.png")
    fig.savefig(out, dpi=110)
    print(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("video", help="rollout video of a checkpoint")
    v.add_argument("--policy", required=True)
    v.add_argument("--tasks", default=None, help="default: the checkpoint's training tasks")
    v.add_argument("--bank-dir", default=None)
    v.add_argument("--family", default="loose", help="reset family of the starts (loose / pickup / inhand / partial / near / all)")
    v.add_argument("--episodes", type=int, default=2, help="episodes per task")
    v.add_argument("--only-success", action="store_true", help="keep only successful episodes (if any)")
    v.add_argument("--deterministic", action="store_true")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--device", default="cuda:0")
    v.add_argument("--width", type=int, default=960)
    v.add_argument("--height", type=int, default=720)
    v.add_argument("--out", required=True)
    from .showcase import add_parser as add_showcase, cmd_showcase
    add_showcase(sub)
    c = sub.add_parser("curves", help="learning curves of a run")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--smooth", type=int, default=10)
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    {"video": cmd_video, "showcase": cmd_showcase, "curves": cmd_curves}[a.cmd](a)


if __name__ == "__main__":
    main()
