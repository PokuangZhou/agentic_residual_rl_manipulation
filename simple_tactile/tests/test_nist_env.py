"""Integration with the NIST GPU env (nist_mjlab.env): observations, resets, no effect on the simulation, and
agreement with MuJoCo Warp's own contacts during trained-policy rollouts (Franka and reBot, pegs)."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from assembly_policy.evaluate import env_config
from nist_mjlab.env import OBS_KEYS, GpuVecEnv, NistGpuEnv
from nist_mjlab.evaluate import default_bank_dir
from nist_mjlab.robots.learner import make_policy
from nist_mjlab.tasks import PROJECT_ROOT, resolve_tasks
from simple_tactile import TactileSensorCfg

N = 256
POLICY = {"franka": "runs/pegs_e8192/model_010000.pt", "rebot": "runs/rebot_pegs_e8192/model_010000.pt"}
TASKS = resolve_tasks("pegs")


def bank_states(robot, n, seed=0, family=None):
    from assembly_policy.sim.resets import FAMILIES
    banks = [np.load(Path(default_bank_dir(robot)) / f"{t}_eval.npz") for t in TASKS]
    rng = np.random.default_rng(seed)
    tk = rng.integers(0, len(TASKS), n)
    idx = []
    for k in tk:
        pool = np.arange(len(banks[k]["states"])) if family is None else \
            np.nonzero(banks[k]["family"] == FAMILIES.index(family))[0]
        idx.append(rng.choice(pool))
    return np.stack([banks[k]["states"][i] for k, i in zip(tk, idx)]), tk


@pytest.fixture(scope="module", params=["franka", "rebot"])
def setup(request):
    robot = request.param
    pol = make_policy(str(PROJECT_ROOT / POLICY[robot]), TASKS, "cuda:0", deterministic=True)
    env = NistGpuEnv(TASKS, N, env_config(pol.args, 1), robot=robot, validate=False,
                     tactile=TactileSensorCfg(update_hz=None))       # a frame after every substep
    return robot, pol, env


def test_disabled_is_the_original_env():
    env = NistGpuEnv(TASKS, 8, validate=False)
    assert env.tactile is None and env.obs_keys == OBS_KEYS
    S, tk = bank_states("franka", 8)
    env.set_states(np.arange(8), S, tk)
    assert set(env.observe()) == set(OBS_KEYS)


def test_observation_and_reset_frame(setup):
    robot, _, env = setup
    S, tk = bank_states(robot, N, family="inhand")
    env.set_states(np.arange(N), S, tk)
    o = env.observe()
    assert set(o) == set(OBS_KEYS) | {"tactile"} and env.obs_keys == OBS_KEYS + ("tactile",)
    tac = o["tactile"]
    assert tac.shape == (N, 1, 32, 32) and tac.dtype == torch.float32 and set(tac.unique().tolist()) <= {0.0, 1.0}
    held = (tac.flatten(1).sum(1) > 0).float().mean().item()
    assert held > 0.5, held                       # in-hand starts: most parts touch the left pad at reset
    # the reset frame is the frame of the reset state
    again = env.tactile.cast(kinematics=True).clone()
    assert torch.equal(again, tac)
    # resetting a subset refreshes exactly those worlds
    ids = np.arange(0, N, 4)
    S2, tk2 = bank_states(robot, len(ids), seed=1, family="loose")
    before = env.observe()["tactile"]
    env.set_states(ids, S2, tk2)
    after = env.observe()["tactile"]
    keep = np.setdiff1d(np.arange(N), ids)
    assert torch.equal(after[keep], before[keep])
    assert torch.equal(after, env.tactile.cast(kinematics=True))


def test_sensor_never_writes_simulation_state(setup):
    _, _, env = setup
    d = env.sim.wp_data
    snap = lambda: {f.name: wp.to_torch(getattr(d, f.name)).clone() for f in dataclasses.fields(d)
                    if isinstance(getattr(d, f.name), wp.array) and getattr(d, f.name).dtype != wp.uint64}
    before = snap()
    env.tactile.cast(); env.tactile.update(env.pcfg.timestep); env.tactile.cast(np.arange(0, N, 3))
    torch.cuda.synchronize()
    after = snap()
    assert len(before) > 100 and not [k for k in before if not torch.equal(before[k], after[k])]


def _gap(env, w, pads, cand, gx, gm, distmax=0.01):
    """Exact smallest signed distance (CPU MuJoCo, collision geometry) between the pad and any candidate geom of
    world w, from the GPU geom poses."""
    import mujoco
    m = env.tables.task_models[int(env.task[w])]
    d = mujoco.MjData(m)
    d.geom_xpos[:] = gx[w]
    d.geom_xmat[:] = gm[w].reshape(-1, 9)
    best = distmax
    for p in pads:
        for o in cand:
            if m.geom_rbound[o] > 0 and np.linalg.norm(d.geom_xpos[o] - d.geom_xpos[p]) > \
                    m.geom_rbound[o] + m.geom_rbound[p] + distmax:
                continue
            best = min(best, mujoco.mj_geomDistance(m, d, int(p), int(o), distmax, np.zeros(6)))
    return best


def test_agrees_with_mujoco_contacts(setup):
    """Trained-policy rollouts from pickup starts. After each control step the frame and MuJoCo Warp's contact
    list come from the same (last-substep) kinematics. Every pad contact penetrating >= 0.1 mm must show in the
    map (within 3%: patches smaller than a taxel can fall between taxel centres), and a map with contact where
    MuJoCo lists no pad contact must be explained by the geometry: the exact pad-object distance is within the
    contact tolerance (MuJoCo lists contacts only from distance 0). Finished episodes are not counted."""
    robot, pol, env = setup
    S, tk = bank_states(robot, N, seed=2, family="pickup")
    env.set_states(np.arange(N), S, tk)
    s = env.tactile
    pads = np.asarray(s.pad.geom_ids)
    cand = set(s.candidates.tolist())
    c = env.sim.wp_data.contact
    n_pen = n_pen_hit = n_free = n_free_hit = 0
    gaps, loc_err = [], []
    ended = np.zeros(N, bool)
    for t in range(60):
        _, done, _ = env.step(pol(env))
        live = ~ended
        ended |= done.cpu().numpy()
        k = int(env.sim.wp_data.nacon.numpy()[0])
        g, dist, wid, pos = c.geom.numpy()[:k], c.dist.numpy()[:k], c.worldid.numpy()[:k], c.pos.numpy()[:k]
        on_pad = np.isin(g, pads)
        sel = on_pad.any(1) & np.array([(gg[1] if p[0] else gg[0]) in cand for gg, p in zip(g, on_pad)], bool) \
            if k else np.zeros(0, bool)
        img = s.image[:, 0].cpu().numpy()
        any_hit = img.reshape(N, -1).sum(1) > 0
        pen_worlds = set(wid[sel & (dist <= -1e-4)].tolist())
        touch_worlds = set(wid[sel].tolist())
        gx, gm = env.sim.wp_data.geom_xpos.numpy(), env.sim.wp_data.geom_xmat.numpy()
        for w in np.nonzero(live)[0]:
            if w in pen_worlds:
                n_pen += 1; n_pen_hit += any_hit[w]
            elif w not in touch_worlds:
                n_free += 1; n_free_hit += any_hit[w]
                if any_hit[w] and len(gaps) < 150:
                    gaps.append(_gap(env, w, pads, cand, gx, gm))
        # location: the deepest pad contact of a world lies on its contact region
        xp, xm = env.sim.wp_data.xpos.numpy(), env.sim.wp_data.xmat.numpy()
        for w in [w for w in pen_worlds if live[w]][:16]:
            j = np.nonzero(sel & (wid == w))[0]
            j = j[np.argmin(dist[j])]
            R = xm[w, s.pad.body_id].reshape(3, 3)
            p_body = R.T @ (pos[j] - xp[w, s.pad.body_id])
            uv = (p_body - s.pad.center) @ s.pad.rot[:, :2] * 1e3
            r, cc = np.nonzero(img[w] > 0.5)
            if len(r):
                tax = np.c_[(cc + 0.5) * s.pitch[0] - s.size[0] / 2, (r + 0.5) * s.pitch[1] - s.size[1] / 2] * 1e3
                loc_err.append(np.min(np.linalg.norm(tax - uv, axis=1)))
    gaps = np.asarray(gaps)
    print(f"\n{robot}: penetrating pad contacts {n_pen}, felt {n_pen_hit / max(n_pen, 1):.3f}; no listed pad contact "
          f"{n_free}, map non-empty {n_free_hit / max(n_free, 1):.4f} (exact gap of {len(gaps)} checked: max "
          f"{1e3 * gaps.max() if len(gaps) else 0:.3f} mm); MuJoCo contact point to nearest active taxel: median "
          f"{np.median(loc_err):.2f} mm, p95 {np.percentile(loc_err, 95):.2f} mm")
    assert n_pen > 200 and n_free > 200
    assert n_pen_hit / n_pen > 0.97
    assert (gaps <= s.cfg.tolerance + 1e-5).all()
    assert np.percentile(loc_err, 95) < 1.5 * max(s.pitch) * 1e3


def test_vec_env_final_obs_has_tactile():
    S, tk = bank_states("franka", 64, family="near")
    pol = make_policy(str(PROJECT_ROOT / POLICY["franka"]), TASKS, "cuda:0", deterministic=True)

    def provider(k, finished=None, outcomes=None):
        i = np.random.default_rng(len(finished) if finished is not None else 0).integers(0, len(S), k)
        return i, S[i], tk[i]

    venv = GpuVecEnv(TASKS, 64, env_config(pol.args, 1), provider, validate=False, tactile=TactileSensorCfg())
    for _ in range(60):
        _, done, _, final_obs, _ = venv.step(np.asarray(pol(venv.env)))
        if done.any():
            assert final_obs["tactile"].shape == (int(done.sum()), 1, 32, 32)
            return
    pytest.fail("no episode ended")
