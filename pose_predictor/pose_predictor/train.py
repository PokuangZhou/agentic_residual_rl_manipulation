"""Online supervised training of the pose predictor in the GPU env (DAgger).

Every control step, all worlds are rendered; a random subset of (images, proprio, task, true pose) samples goes into a
GPU replay buffer, and the predictor takes `--updates-per-step` gradient steps on minibatches from it. The frozen RL
policy drives the worlds: per episode, either on the true part pose (teacher) or on the predictor's canonical
estimate (student, DAgger). The student share ramps from 0 at --dagger-start to --student-max at --dagger-end, so
the data come to include the states the predictor's own errors lead to; labels are always the true pose.
Episodes start from the training reset banks (uniform); evaluation (pose_predictor.evaluate) uses the eval banks.

python -m pose_predictor.train --run-dir runs/pp_pilot --tasks pegs --cameras wrist+closeup --updates 30000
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
from nist_mjlab.env import GpuVecEnv
from nist_mjlab.robots.learner import make_policy
from nist_mjlab.tasks import resolve_tasks

from .cameras import CameraRigCfg
from .model import PosePredictor
from .rollout import Buffer, cosine_lr, policy_act, pose_errors, tcp_relative, to_world
from .symmetry import Canonicalizer, PoseLoss, task_symmetry
from nist_mjlab.fk import mat_to_quat, quat_to_mat_t

DEFAULT_POLICY = {"pegs": "runs/rebot_pegs_e8192/model_010000.pt", "rods": "runs/rebot_rods_e8192/model_010000.pt",
                  "gears": "runs/rebot_gears_e4096/model_010000.pt"}
NIST_ROOT = Path(__file__).resolve().parents[2] / "mjlab_nist"
# reachable workspace of the parts (world, m): starts lie in x 0.19..0.75, |y| <= 0.36, on or above the table
LOST_X, LOST_Y, LOST_Z = (0.0, 1.0), 0.6, -0.05
LOSS_CAP = 0.3                    # per-sample point error cap (m)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tasks", default="pegs")
    ap.add_argument("--policy", default=None, help="frozen RL checkpoint (default: the reBot 10k checkpoint of the set)")
    ap.add_argument("--cameras", default="wrist+closeup", help="'+'-separated: wrist, closeup, global")
    ap.add_argument("--tactile", action="store_true", help="add the simple_tactile map (left finger, 32 x 32)")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--buffer", type=int, default=65536)
    ap.add_argument("--store-per-step", type=int, default=512, help="samples added to the buffer per control step")
    ap.add_argument("--updates-per-step", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--updates", type=int, default=30000, help="gradient steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--min-fill", type=int, default=8192)
    ap.add_argument("--dagger-start", type=int, default=3000, help="gradient step at which student episodes begin")
    ap.add_argument("--dagger-end", type=int, default=12000, help="gradient step at which the student share peaks")
    ap.add_argument("--student-max", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--grad-checkpoint", default="auto", choices=("auto", "on", "off"),
                    help="checkpoint the camera encoders' residual blocks (same update, less memory, slower); auto: on when a camera is larger than 128 x 128")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.cameras = tuple(c for c in a.cameras.replace(",", "+").split("+") if c)
    return a


def make_provider(tasks, bank_dir, seed):
    S, T, F = [], [], []
    for k, t in enumerate(tasks):
        z = np.load(Path(bank_dir) / f"{t}_train.npz")
        S.append(z["states"]); T.append(np.full(len(z["states"]), k)); F.append(z["family"])
    S, T, F = np.concatenate(S), np.concatenate(T), np.concatenate(F)
    rng = np.random.default_rng(seed)

    def provider(n, finished=None, success=None):
        i = rng.integers(0, len(S), n)
        return i, S[i], T[i].copy()
    return provider, F


def build(a):
    dev = torch.device(a.device)
    tasks = resolve_tasks(a.tasks)
    pol_path = a.policy or str(NIST_ROOT / DEFAULT_POLICY[a.tasks])
    pol = make_policy(pol_path, tasks, a.device)
    rb = pol.robot
    syms = [task_symmetry(rb, t, pol.pts.part[int(pol.remap[k])].cpu().numpy()) for k, t in enumerate(tasks)]
    model = PosePredictor(a.cameras, len(tasks), pol.model.norm.mean.numel(), tactile=a.tactile).to(dev)
    model.set_proprio_stats(pol.model.norm.mean, pol.model.norm.var)
    return dev, tasks, pol_path, pol, rb, syms, model


def main(argv=None):
    a = parse(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
    dev, tasks, pol_path, pol, rb, syms, model = build(a)
    cfg = env_config(pol.args, 1)
    provider, fam_of_entry = make_provider(tasks, rb.bank_dir, a.seed)
    rig = CameraRigCfg(active=a.cameras)
    if a.grad_checkpoint == "auto":
        a.grad_checkpoint = "on" if any(rig.resolution[c][0] * rig.resolution[c][1] > 128 * 128 for c in a.cameras) else "off"
    for e in model.enc.values():
        e.grad_checkpoint = a.grad_checkpoint == "on"
    tac = None
    if a.tactile:
        from simple_tactile import TactileSensorCfg
        tac = TactileSensorCfg()
    horizon = int(round(cfg.horizon_s / cfg.control_dt))
    t0 = np.random.default_rng(a.seed + 7).integers(0, horizon, a.envs)
    t = time.time()
    venv = GpuVecEnv(tasks, a.envs, cfg, provider, t0, device=a.device, robot=rb.name, cameras=rig, tactile=tac)
    env = venv.env
    print(f"[pp] {len(tasks)} tasks {tasks}, cameras {env.cameras.describe()}, tactile {a.tactile}, "
          f"env ready in {time.time() - t:.1f}s", flush=True)
    for s in syms:
        print("[pp] symmetry", s.describe(), flush=True)
    loss_fn = PoseLoss(syms, dev)
    canon = Canonicalizer(syms, a.envs, dev)
    N = a.envs
    specs = {c: ((3,) + tuple(env.cameras.res[c][::-1]), torch.uint8) for c in a.cameras}
    specs.update(proprio=((pol.model.norm.mean.numel(),), torch.float32), task=((), torch.long), t=((3,), torch.float32),
                 R=((3, 3), torch.float32), fam=((), torch.long), student=((), torch.bool))
    if a.tactile:
        specs["tactile"] = ((1,) + tuple(env.tactile.image.shape[2:]), torch.uint8)
    buf = Buffer(a.buffer, specs, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    cfg_out = dict(vars(a), tasks=tasks, policy=pol_path, robot=rb.name, cameras=list(a.cameras),
                   camera_rig=env.cameras.describe(), symmetries=[s.describe() for s in syms])
    (run / "config.json").write_text(json.dumps(cfg_out, indent=1))
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run / "tb"))
    log_f = open(run / "log.jsonl", "a")
    student = torch.zeros(N, dtype=torch.bool, device=dev)
    fam_t = torch.as_tensor(fam_of_entry, device=dev)
    nf = len(FAMILIES)
    ep_stats = torch.zeros(2, nf, 2, device=dev)              # [teacher/student, family, (episodes, successes)]
    err_acc = torch.zeros(2, nf, 4, device=dev)               # [teacher/student, family, (n, point, centre, rot)]
    loss_acc, n_loss = 0.0, 0
    step, it = 0, 0
    tm = dict(render=0.0, predict=0.0, sim=0.0, train=0.0)
    t_start = time.time()
    while step < a.updates:
        # ---------------------------------------------------------------- act
        tt = time.time()
        obs = env.observe()
        imgs = env.cameras.render()
        torch.cuda.synchronize(); tm["render"] += time.time() - tt; tt = time.time()
        task = obs["task"]
        tac_img = obs.get("tactile")
        t_rel, R_rel = tcp_relative(obs)
        canon.reset(env.t == 0)
        fam = fam_t[torch.as_tensor(venv.entry, device=dev)]
        # a part pushed out of the reachable workspace (the table is unbounded: misled policies can fling parts
        # metres away) gives no useful label: not stored, not logged, and its episode is ended
        pp = obs["part_p"]
        lost = (pp[:, 0] < LOST_X[0]) | (pp[:, 0] > LOST_X[1]) | (pp[:, 1].abs() > LOST_Y) | (pp[:, 2] < LOST_Z)
        part_p, part_q = obs["part_p"].float().clone(), obs["part_q"].float().clone()
        # predict for the student worlds (they act on it), and for all worlds every 5th step (online error log)
        log_now = it % 5 == 0
        ids = torch.arange(N, device=dev) if log_now else student.nonzero()[:, 0]
        if len(ids):
            sub = lambda x: None if x is None else x[ids]
            o = {k: obs[k][ids] for k in ("tcp_p", "tcp_R")}
            tp, Rp = model.predict({c: imgs[c][ids] for c in a.cameras}, obs["proprio"][ids], task[ids], sub(tac_img))
            pw, Rw = to_world(o, tp, Rp)
            Rc, pc = canon(task[ids], Rw, pw, ids, tcp=o["tcp_p"].float())
            st = student[ids]
            part_p[ids] = torch.where(st[:, None], pc, part_p[ids])
            part_q[ids] = torch.where(st[:, None], mat_to_quat(Rc), part_q[ids])
            if log_now:                       # online estimation errors of the canonical world estimate
                pt, ce, ang = pose_errors(canon, task, Rc, pc, quat_to_mat_t(obs["part_q"].float()),
                                          obs["part_p"].float())
                ok = ~lost
                err_acc.view(-1, 4).index_add_(0, (student.long() * nf + fam)[ok],
                                               torch.stack([torch.ones_like(pt), pt, ce, ang], 1)[ok])
        act = policy_act(pol, obs, part_p, part_q)
        torch.cuda.synchronize(); tm["predict"] += time.time() - tt; tt = time.time()
        # ---------------------------------------------------------------- store
        sel = torch.randperm(N, device=dev)[:a.store_per_step]
        sel = sel[~lost[sel]]
        item = {c: imgs[c][sel] for c in a.cameras}
        item.update(proprio=obs["proprio"][sel], task=task[sel], t=t_rel[sel], R=R_rel[sel], fam=fam[sel],
                    student=student[sel])
        if a.tactile:
            item["tactile"] = tac_img[sel].to(torch.uint8)
        buf.add(item)
        # ---------------------------------------------------------------- step
        if lost.any():
            env.t[lost] = venv.horizon - 1          # times out at this step (no success: the part is far away)
        _, done, info, _, _ = venv.step(act)
        done_t = torch.as_tensor(done, device=dev)
        if done.any():
            succ = torch.as_tensor(info["success"], device=dev)
            d = done_t.nonzero()[:, 0]
            ep_stats.view(-1, 2).index_add_(0, student[d].long() * nf + fam[d],
                                            torch.stack([torch.ones(len(d), device=dev), succ[d].float()], 1))
            # target share of worlds in student episodes; failing student episodes last longer than teacher ones, so
            # the per-episode probability is steered by the current share (proportional control)
            target = 0.0 if step < a.dagger_start else a.student_max * min(1.0, (step - a.dagger_start) /
                                                                         max(1, a.dagger_end - a.dagger_start))
            p_new = min(1.0, max(0.0, 2 * target - float(student.float().mean()))) if target > 0 else 0.0
            student[d] = torch.rand(len(d), device=dev) < p_new
        it += 1
        torch.cuda.synchronize(); tm["sim"] += time.time() - tt; tt = time.time()
        # ---------------------------------------------------------------- learn
        if buf.n < a.min_fill:
            continue
        tt = time.time()
        model.train()
        for _ in range(a.updates_per_step):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, a.updates, a.lr)
            b = buf.sample(a.batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tp, Rp = model({c: b[c] for c in a.cameras}, b["proprio"], b["task"], b.get("tactile"))
            loss = loss_fn(b["task"], Rp, tp, b["R"], b["t"]).clamp(max=LOSS_CAP).mean() * 1000.0   # mm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_acc += float(loss.detach()); n_loss += 1
            step += 1
            if step % 100 == 0:
                rec = dict(step=step, it=it, wall=time.time() - t_start, loss_mm=loss_acc / n_loss,
                           lr=opt.param_groups[0]["lr"], student_frac=float(student.float().mean()),
                           buffer=buf.n, time={k: round(v, 1) for k, v in tm.items()})
                for s, sname in ((0, "teacher"), (1, "student")):
                    e = err_acc[s].cpu().numpy(); ep = ep_stats[s].cpu().numpy()
                    rec[sname] = {FAMILIES[f]: dict(n=int(e[f, 0]), point_mm=float(1e3 * e[f, 1] / max(e[f, 0], 1)),
                                                    centre_mm=float(1e3 * e[f, 2] / max(e[f, 0], 1)),
                                                    rot_deg=float(e[f, 3] / max(e[f, 0], 1)),
                                                    episodes=int(ep[f, 0]), success=float(ep[f, 1] / max(ep[f, 0], 1)))
                                  for f in range(nf)}
                    n_all = e[:, 0].sum()
                    if n_all:
                        rec[f"{sname}_point_mm"] = float(1e3 * e[:, 1].sum() / n_all)
                        rec[f"{sname}_centre_mm"] = float(1e3 * e[:, 2].sum() / n_all)
                        rec[f"{sname}_rot_deg"] = float(e[:, 3].sum() / n_all)
                    if ep[:, 0].sum():
                        rec[f"{sname}_success"] = float(ep[:, 1].sum() / ep[:, 0].sum())
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                tb.add_scalar("train/loss_mm", rec["loss_mm"], step)
                tb.add_scalar("train/lr", rec["lr"], step)
                tb.add_scalar("train/student_frac", rec["student_frac"], step)
                for k in ("teacher_point_mm", "teacher_centre_mm", "teacher_rot_deg", "student_point_mm",
                          "student_centre_mm", "student_rot_deg", "teacher_success", "student_success"):
                    if k in rec:
                        tb.add_scalar(f"online/{k}", rec[k], step)
                for f in range(nf):
                    if rec["teacher"][FAMILIES[f]]["n"]:
                        tb.add_scalar(f"online_family/{FAMILIES[f]}_centre_mm", rec["teacher"][FAMILIES[f]]["centre_mm"], step)
                if step % 500 == 0:
                    print(f"step {step} it {it} loss {rec['loss_mm']:.2f}mm "
                          f"teacher centre {rec.get('teacher_centre_mm', float('nan')):.2f}mm rot "
                          f"{rec.get('teacher_rot_deg', float('nan')):.2f}deg | student "
                          f"{rec.get('student_centre_mm', float('nan')):.2f}mm success "
                          f"{rec.get('student_success', float('nan')):.3f} (teacher {rec.get('teacher_success', float('nan')):.3f}) "
                          f"frac {rec['student_frac']:.2f} | {rec['wall'] / 60:.1f} min {rec['time']}", flush=True)
                loss_acc, n_loss = 0.0, 0
                err_acc.zero_(); ep_stats.zero_()
            if step % a.save_every == 0 or step == a.updates:
                torch.save(dict(model=model.state_dict(), step=step, args=cfg_out), run / "predictor.pt")
                if step % (5 * a.save_every) == 0 or step == a.updates:
                    torch.save(dict(model=model.state_dict(), step=step, args=cfg_out), run / f"predictor_{step:06d}.pt")
            if step >= a.updates:
                break
        torch.cuda.synchronize(); tm["train"] += time.time() - tt
    tb.close()
    print(f"[pp] done: {step} updates, {it} control steps, {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
