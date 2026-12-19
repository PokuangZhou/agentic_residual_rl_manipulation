"""Make MuJoCo Warp's `implicitfast` integrator match CPU MuJoCo for free bodies.

Root cause of the GPU divergences found in the feasibility study
----------------------------------------------------------------
CPU MuJoCo (3.11) `implicitfast` drops the Coriolis/centrifugal velocity derivatives of hinge chains, but for a
free-joint body it integrates the *full* velocity derivative of its bias force implicitly (verified to 1e-12 against
`implicit`, and against a finite-difference derivative of qfrc_bias). MuJoCo Warp 3.11 `implicitfast` omits that
term, so the gyroscopic torque w x (I w) of the part is integrated explicitly. For the thin, dense NIST pegs
(50 g, axial inertia 1.3e-7 kg m^2) any spin above ~20 rad/s then grows exponentially (|L| x20 per second at
50 rad/s, NaN at 150 rad/s), while CPU MuJoCo damps it. (MuJoCo Warp's full `IMPLICIT` integrator has the term but
with the wrong sign and diverges as well.)

The fix
-------
A free body that is a leaf of the kinematic tree has 6 dofs whose mass-matrix rows are decoupled from all other dofs,
so its implicit update can be solved per world as a 6x6 block, exactly as CPU MuJoCo does:

    (M66 + dt D + dt dbias/dqvel) qacc6 = (M qacc)6        (linear dofs: world frame, angular dofs: body frame)

with the analytic Newton-Euler derivative (COM offset c and COM inertia I in the body frame, w = body angular vel):

    f_lin = R m w x (w x c),     f_rot = w x (I w) + m c x (w x (w x c))
    d/dw[w x (w x c)] = w c^T + (w.c) Id - 2 c w^T,      d/dw[w x (I w)] = [w]x I - [I w]x

`apply()` wraps mujoco_warp's internal `_advance` so the correction runs inside `mjwarp.step` (and therefore inside
the CUDA graphs that mjlab captures). Free joints are found inside the kernel (no host reads), so the patch is safe
to capture. Call it before the first `Simulation` is created (importing `nist_mjlab` does).

Validation (pretrained CPU policy, ins8, 2560 episodes; see feasibility/README.md): CPU MuJoCo 97.3 % success,
0 divergences; MuJoCo Warp with box-box primitive collisions (scene.mujoco_cfg) and this patch 97.3 %, 2 divergences
(both R4); without the patch 97.7 %, 6 divergences. Without the box-box primitive the patch interacts with the
chattering single-contact box grasps and is harmful (89.6 %), so the two fixes go together.
"""
from __future__ import annotations

import warp as wp
from mujoco_warp._src import forward as _fwd
from mujoco_warp._src import math as _mjmath
from mujoco_warp._src.types import IntegratorType

_APPLIED = False


@wp.func
def _skew(v: wp.vec3) -> wp.mat33:
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.kernel
def _free_body_implicit(
    opt_timestep: wp.array(dtype=float),
    nbody: int,
    jnt_type: wp.array(dtype=int),
    body_rootid: wp.array(dtype=int),
    body_dofnum: wp.array(dtype=int),
    jnt_bodyid: wp.array(dtype=int),
    jnt_dofadr: wp.array(dtype=int),
    body_mass: wp.array2d(dtype=float),
    body_ipos: wp.array2d(dtype=wp.vec3),
    body_iquat: wp.array2d(dtype=wp.quat),
    body_inertia: wp.array2d(dtype=wp.vec3),
    dof_armature: wp.array2d(dtype=float),
    dof_damping: wp.array2d(dtype=float),
    xmat: wp.array2d(dtype=wp.mat33),
    qvel: wp.array2d(dtype=float),
    Ma: wp.array2d(dtype=float),
    qacc: wp.array2d(dtype=float),
):
    worldid, j = wp.tid()
    if jnt_type[j] != 0:          # mjJNT_FREE
        return
    b = jnt_bodyid[j]
    if body_dofnum[b] != 6:
        return
    # the 6x6 block is decoupled only if no descendant of this (root) body has dofs
    for b2 in range(nbody):
        if b2 != b and body_rootid[b2] == b and body_dofnum[b2] > 0:
            return
    a = jnt_dofadr[j]
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    m = body_mass[worldid % body_mass.shape[0], b]
    c = body_ipos[worldid % body_ipos.shape[0], b]
    Ri = _mjmath.quat_to_mat(body_iquat[worldid % body_iquat.shape[0], b])
    Id = body_inertia[worldid % body_inertia.shape[0], b]
    I = Ri @ wp.diag(Id) @ wp.transpose(Ri)
    R = xmat[worldid, b]
    w = wp.vec3(qvel[worldid, a + 3], qvel[worldid, a + 4], qvel[worldid, a + 5])
    eye = wp.identity(3, dtype=float)
    Sc = _skew(c)
    Dw = wp.outer(w, c) + wp.dot(w, c) * eye - 2.0 * wp.outer(c, w)
    aw = worldid % dof_armature.shape[0]
    dw = worldid % dof_damping.shape[0]
    dl = wp.vec3(dof_armature[aw, a] + dt * dof_damping[dw, a], dof_armature[aw, a + 1] + dt * dof_damping[dw, a + 1],
                 dof_armature[aw, a + 2] + dt * dof_damping[dw, a + 2])
    da = wp.vec3(dof_armature[aw, a + 3] + dt * dof_damping[dw, a + 3],
                 dof_armature[aw, a + 4] + dt * dof_damping[dw, a + 4],
                 dof_armature[aw, a + 5] + dt * dof_damping[dw, a + 5])
    A11 = m * eye + wp.diag(dl)
    A12 = -m * (R @ Sc) + dt * m * (R @ Dw)
    A21 = m * (Sc @ wp.transpose(R))
    A22 = I + m * (wp.dot(c, c) * eye - wp.outer(c, c)) + wp.diag(da) \
        + dt * (_skew(w) @ I - _skew(I @ w) + m * (Sc @ Dw))
    r1 = wp.vec3(Ma[worldid, a], Ma[worldid, a + 1], Ma[worldid, a + 2])
    r2 = wp.vec3(Ma[worldid, a + 3], Ma[worldid, a + 4], Ma[worldid, a + 5])
    A11i = wp.inverse(A11)
    S = A22 - A21 @ A11i @ A12
    x2 = wp.inverse(S) @ (r2 - A21 @ (A11i @ r1))
    x1 = A11i @ (r1 - A12 @ x2)
    for i in range(3):
        qacc[worldid, a + i] = x1[i]
        qacc[worldid, a + 3 + i] = x2[i]


def _advance_patched(m, d, qacc, qvel=None):
    if m.opt.integrator == IntegratorType.IMPLICITFAST:
        if m.njnt:
            wp.launch(_free_body_implicit, dim=(d.nworld, m.njnt),
                      inputs=[m.opt.timestep, m.nbody, m.jnt_type, m.body_rootid, m.body_dofnum, m.jnt_bodyid,
                              m.jnt_dofadr, m.body_mass, m.body_ipos, m.body_iquat, m.body_inertia, m.dof_armature,
                              m.dof_damping, d.xmat, d.qvel, d.efc.Ma],
                      outputs=[qacc])
    return _ORIG_ADVANCE(m, d, qacc, qvel)


_ORIG_ADVANCE = _fwd._advance


def apply() -> None:
    """Install the patch (idempotent). Must run before any CUDA graph of mjwarp.step is captured."""
    global _APPLIED
    if not _APPLIED:
        _fwd._advance = _advance_patched
        _APPLIED = True
