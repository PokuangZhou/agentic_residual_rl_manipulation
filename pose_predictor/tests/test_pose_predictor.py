"""pose_predictor: symmetry groups, the symmetric loss, canonicalization, cameras (needs a CUDA GPU and the reBot banks).

python -m pytest -q tests
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from nist_mjlab.robots import get_robot
from nist_mjlab.fk import quat_to_mat_t
from pose_predictor.symmetry import Canonicalizer, PoseLoss, task_symmetry, RX_PI, _rz

DEV = "cuda:0"
ROBOT = get_robot("rebot")


def _pts(seed=0):
    return np.random.default_rng(seed).normal(size=(128, 3)) * [0.004, 0.004, 0.02] + [0, 0, 0.025]


@pytest.fixture(scope="module")
def syms():
    return {t: task_symmetry(ROBOT, t, _pts()) for t in ("R8", "P4", "P16", "Gs", "Gm")}


def test_groups(syms):
    assert syms["R8"].kind == "axis" and len(syms["R8"].elems) == 2
    assert len(syms["P4"].elems) == 8 and len(syms["P16"].elems) == 4          # square / rectangular box
    assert len(syms["Gs"].elems) == 4 and len(syms["Gm"].elems) == 2           # exact turns of the gear meshes
    for s in syms.values():
        assert np.allclose(s.elems[0][0], np.eye(3))
        for R, c in s.elems:                                                    # proper rotations fixing the centre
            assert np.isclose(np.linalg.det(R), 1) and np.allclose(R @ (s.centre - c) + c, s.centre)


def _rand_rot(n, g):
    q = torch.randn(n, 4, generator=g, device="cpu")
    return quat_to_mat_t((q / q.norm(dim=1, keepdim=True)).to(DEV))


def test_loss_invariance(syms):
    """The loss is zero for every symmetric equivalent of the true pose (rods: also any axial angle) and positive
    otherwise."""
    tasks = ["R8", "P4", "P16", "Gs"]
    lf = PoseLoss([syms[t] for t in tasks], DEV)
    g = torch.Generator().manual_seed(0)
    B = 64
    task = torch.arange(B, device=DEV) % len(tasks)
    Rt, tt = _rand_rot(B, g), torch.randn(B, 3, generator=g).to(DEV) * 0.1
    assert lf(task, Rt, tt, Rt, tt).max() < 1e-6
    for k, t in enumerate(tasks):
        m = task == k
        for R, c in syms[t].elems:
            Rg = torch.tensor(R, dtype=torch.float32, device=DEV); cg = torch.tensor(c, dtype=torch.float32, device=DEV)
            # pose T o g: x -> Rt (R (x - c) + c) + tt
            R2 = Rt[m] @ Rg
            t2 = tt[m] + torch.einsum("nij,j->ni", Rt[m], cg - Rg @ cg)
            assert lf(task[m], R2, t2, Rt[m], tt[m]).max() < 1e-5, t
    # rods: any turn about the axis is free
    m = task == 0
    Rz = torch.tensor(_rz(0.7), dtype=torch.float32, device=DEV)
    assert lf(task[m], Rt[m] @ Rz, tt[m], Rt[m], tt[m]).max() < 1e-6
    # a non-symmetric error costs: 1 mm shift -> 1 mm; 20 deg off-axis tilt -> > 0
    assert torch.allclose(lf(task, Rt, tt + torch.tensor([1e-3, 0, 0], device=DEV), Rt, tt),
                          torch.full((B,), 1e-3, device=DEV), atol=1e-6)
    Rx = torch.tensor([[1, 0, 0], [0, np.cos(0.35), -np.sin(0.35)], [0, np.sin(0.35), np.cos(0.35)]],
                      dtype=torch.float32, device=DEV)
    assert lf(task, Rt @ Rx, tt, Rt, tt).min() > 1e-4


def test_canonicalizer_continuity(syms):
    """Equivalent predictions map to one canonical pose, which stays put from step to step."""
    tasks = ["R8", "P16"]
    can = Canonicalizer([syms[t] for t in tasks], 2, DEV)
    task = torch.tensor([0, 1], device=DEV)
    g = torch.Generator().manual_seed(1)
    R0, t0 = _rand_rot(2, g), torch.randn(2, 3, generator=g).to(DEV) * 0.1
    Rc0, tc0 = can(task, R0, t0)
    for k in range(1, 4):                 # flipped / turned equivalents of the same physical pose
        R1, t1 = R0.clone(), t0.clone()
        for i, t in enumerate(tasks):
            R, c = syms[t].elems[k % len(syms[t].elems)]
            Rg = torch.tensor(R, dtype=torch.float32, device=DEV); cg = torch.tensor(c, dtype=torch.float32, device=DEV)
            R1[i] = R0[i] @ Rg
            t1[i] = t0[i] + R0[i] @ (cg - Rg @ cg)
        if k == 3:                        # rods: also an arbitrary axial angle
            R1[0] = R1[0] @ torch.tensor(_rz(1.1), dtype=torch.float32, device=DEV)
        Rc, tc = can(task, R1, t1)
        assert torch.allclose(Rc, Rc0, atol=1e-4) and torch.allclose(tc, tc0, atol=1e-5)


def test_canonicalizer_stable_rods(syms):
    """The rod frame is carried from step to step: it must stay a rotation however wild the predictions are (an
    untrained predictor once drove it to 1e26 and NaN within 70 steps)."""
    n = 256
    can = Canonicalizer([syms["R8"]], n, DEV)
    task = torch.zeros(n, dtype=torch.long, device=DEV)
    g = torch.Generator().manual_seed(2)
    for _ in range(2000):
        Rc, tc = can(task, _rand_rot(n, g), torch.randn(n, 3, generator=g).to(DEV) * 0.1)
    I = torch.eye(3, device=DEV)
    assert torch.isfinite(Rc).all()
    assert (Rc.transpose(1, 2) @ Rc - I).abs().max() < 1e-5 and (torch.linalg.det(Rc) - 1).abs().max() < 1e-5


def test_canonicalizer_rod_end_follows_gripper(syms):
    """Rods: the end labelled +z is the gripper's half; within the margin the previous label is kept."""
    can = Canonicalizer([syms["R8"]], 1, DEV)
    task = torch.zeros(1, dtype=torch.long, device=DEV)
    c = can.centre[0]
    R = torch.tensor(_rz(0.3), dtype=torch.float32, device=DEV) @ torch.tensor(
        [[1.0, 0, 0], [0, 0, -1], [0, 1, 0]], device=DEV)                    # lying rod, axis along world -y turned
    R = R[None]
    t = torch.tensor([[0.5, 0.0, 0.01]], device=DEV)
    cw = t + R[:, :, 2] * c[2]
    def centre_axis(Rc, tc):
        return tc + torch.einsum("nij,j->ni", Rc, c), Rc[:, :, 2]
    for side, expect in ((+1, +1), (-1, -1)):             # gripper 2 cm along +-axis from the centre
        can.reset(torch.ones(1, dtype=torch.bool, device=DEV))
        Rc, tc = can(task, R, t, tcp=cw + side * 0.02 * R[:, :, 2])
        cc, z = centre_axis(Rc, tc)
        assert torch.allclose(cc, cw, atol=1e-6)                             # same physical rod
        assert float((z * R[:, :, 2]).sum()) * expect > 0.99                 # +z points to the gripper
        assert float((z * (cw + side * 0.02 * R[:, :, 2] - cc)).sum()) > 0
        # inside the margin on the other side: the label is kept
        Rc2, _ = can(task, R, t, tcp=cw - side * 0.003 * R[:, :, 2])
        assert torch.allclose(Rc2, Rc, atol=1e-5)
    assert (Rc.transpose(1, 2) @ Rc - torch.eye(3, device=DEV)).abs().max() < 1e-5


def test_grad_checkpoint_exact():
    """Checkpointing changes memory, not the update: same loss, gradients and BatchNorm running statistics."""
    import copy
    from pose_predictor.model import CameraEncoder
    torch.manual_seed(0)
    a = CameraEncoder().to(DEV).train()
    b = copy.deepcopy(a)
    b.grad_checkpoint = True
    x = torch.randint(0, 255, (8, 3, 64, 64), dtype=torch.uint8, device=DEV)
    for _ in range(2):                                   # twice: the flag must reset between steps
        for m in (a, b):
            m.zero_grad()
            m(x).square().mean().backward()
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-6), n
    for (n, s), t in zip(a.named_buffers(), b.buffers()):
        assert torch.allclose(s.float(), t.float(), rtol=1e-5, atol=1e-6), n
    assert a.state_dict().keys() == b.state_dict().keys()


@pytest.mark.parametrize("active", [("wrist", "closeup"), ("global",)])
def test_camera_rig(active):
    from nist_mjlab.env import NistGpuEnv
    from nist_mjlab.tasks import resolve_tasks
    from pose_predictor import CameraRigCfg
    tasks = resolve_tasks("pegs")
    env = NistGpuEnv(tasks, 8, robot="rebot", cameras=CameraRigCfg(active=active))
    S, T = [], []
    for k, t in enumerate(tasks):
        b = np.load(ROBOT.bank_dir / f"{t}_eval.npz")
        S += [b["states"][0], b["states"][1]]; T += [k, k]
    env.set_states(np.arange(8), np.array(S), np.array(T))
    q0 = env.qpos.clone()
    imgs = env.cameras.render()
    assert set(imgs) == set(active)
    for c, x in imgs.items():
        w, h = env.cameras.res[c]
        assert x.shape == (8, 3, h, w) and x.dtype == torch.uint8 and x.float().std() > 5
    assert torch.equal(env.qpos, q0)                     # rendering does not touch the state
    if "closeup" in active:                              # per-task close-up poses differ between tasks
        k = env.cameras.cam_id["closeup"]
        import warp as wp
        xp = wp.to_torch(env.sim.wp_data.cam_xpos)[:, k]
        assert (xp[0] - xp[2]).norm() > 1e-3 and torch.allclose(xp[0], xp[1])
    # the same state renders the same image
    again = env.cameras.render()
    for c in imgs:
        assert torch.equal(imgs[c], again[c])
