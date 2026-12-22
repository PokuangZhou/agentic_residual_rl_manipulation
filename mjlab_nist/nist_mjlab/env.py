"""GPU-parallel AssembleNIST environment on mjlab + MuJoCo Warp, with the original MDP.

`NistGpuEnv` is a drop-in replacement for `assembly_policy.sim.env.BatchedAssemblyEnv` (same observation dict,
action semantics, reward, terminations and safety checks); `GpuVecEnv` replaces `assembly_policy.rl.vecenv.LocalVecEnv`
(same auto-reset protocol with a learner-side reset provider), so the original Trainer runs on it unchanged.

One control step (25 Hz) = 16 MuJoCo Warp substeps of 2.5 ms with the joint targets held, captured as one CUDA graph
together with a per-substep kernel that accumulates what the original reads from the rollout states:
  - arm joint-speed violation at any substep (safety failure),
  - the clamped implicit-PD joint torques, averaged over the substeps (control cost),
  - numerical instability: any non-finite or > 1e10 qvel / qacc (CPU MuJoCo's mj_checkVel / mj_checkAcc).
An unstable world is reset to qpos0 as CPU MuJoCo does on divergence and the step counts as a safety failure.
"""
from __future__ import annotations

import contextlib
import copy
import functools

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from assembly_policy.sim.env import HISTORY, EnvConfig
from assembly_policy.sim.robot import quat_to_mat
from assembly_policy.sim.tasks import TASKS, scene_pose
from mjlab.sim import Simulation

from . import warp_patches
from .fk import make_fk, mat_to_quat, quat_to_mat_t
from .robots import get_robot
from .scene import TaskTables, build_scene, compile_template, simulation_cfg

warp_patches.apply()

OBS_KEYS = ("proprio", "task", "tcp_p", "tcp_R", "part_p", "part_q", "finger")
INFO_KEYS = ("success", "safety", "timeout", "d_asm", "cost", "unstable")
MAXVAL = 1e10   # mjMAXVAL


@wp.kernel
def _zero_acc(n_arm: int, viol: wp.array(dtype=int), bad: wp.array(dtype=int), tau_sum: wp.array2d(dtype=float)):
    w = wp.tid()
    viol[w] = 0
    bad[w] = 0
    for i in range(n_arm):
        tau_sum[w, i] = 0.0


@wp.kernel
def _accumulate(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), qacc: wp.array2d(dtype=float),
                ctrl: wp.array2d(dtype=float), arm_q: wp.array(dtype=int), arm_d: wp.array(dtype=int),
                arm_c: wp.array(dtype=int),
                kp: wp.array(dtype=float), kd: wp.array(dtype=float), tlim: wp.array(dtype=float),
                vlim: wp.array(dtype=float), nv: int, n_arm: int,
                viol: wp.array(dtype=int), bad: wp.array(dtype=int), tau_sum: wp.array2d(dtype=float)):
    w = wp.tid()
    for i in range(n_arm):
        q = qpos[w, arm_q[i]]
        qd = qvel[w, arm_d[i]]
        if wp.abs(qd) > vlim[i]:
            viol[w] = 1
        tau = wp.clamp(kp[i] * (ctrl[w, arm_c[i]] - q) - kd[i] * qd, -tlim[i], tlim[i])
        if wp.isfinite(tau):
            tau_sum[w, i] = tau_sum[w, i] + tau
    for j in range(nv):
        v = qvel[w, j]
        a = qacc[w, j]
        if not (wp.isfinite(v) and wp.isfinite(a)):
            bad[w] = 1
        elif wp.abs(v) > 1.0e10 or wp.abs(a) > 1.0e10:
            bad[w] = 1


def share_warp_stream(device: str) -> None:
    """Run torch on MuJoCo Warp's CUDA stream, so env tensors, graph launches and learner ops are ordered."""
    stream = wp.get_stream(device)
    torch.cuda.synchronize(device)          # work queued on torch's previous stream must not race the switch
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.cuda_stream, device=torch.device(device)))


# Contact / constraint buffers per world (contacts are pooled over worlds, constraint rows are not). Rods and pegs:
# peak use in training was 9% of nconmax; peak constraint rows were 32% of 600 for pegs, but a few rod world-steps
# needed up to 661 (9 overflows in 2.6e9 world-steps at njmax 600), so njmax is 800 (no measurable step time,
# +25 MiB per 1024 worlds). Gears (mesh gear pieces against shafts, the base and the
# neighbouring gears, at 80 substeps) need more of both and a CCD budget (see _ccd_budget). Measured peaks for gears:
# ~40 contacts per world (pooled average, eval of a trained policy) and 641 constraint rows in one world (untrained
# policy); a larger njmax costs no measurable step time.
GEAR_NCONMAX, GEAR_NJMAX, GEAR_NCCDMAX = 192, 1200, 96
# names of MuJoCo Warp's OverflowType bits, by bit index (bit 8, EPA_HORIZON, is a fixed 24-edge limit in EPA, not a
# buffer option: when it trips, that one convex query is abandoned and the world is ended as unstable here)
OVERFLOW_NAMES = ("NEFC", "NJMAX_NNZ", "BROADPHASE", "NARROWPHASE", "CCD", "HFIELD", "CONTACT_MATCH", "NVMAX",
                  "EPA_HORIZON", "BIT9")
BUFFERS = {
    "default": dict(nconmax=96, njmax=800, nccdmax=None),
    "gear": dict(nconmax=GEAR_NCONMAX, njmax=GEAR_NJMAX, nccdmax=GEAR_NCCDMAX),
}


def default_buffers(task_names) -> dict:
    fams = {TASKS[t].family for t in task_names}
    return dict(BUFFERS["gear" if "gear" in fams else "default"])


_HALF_TURNS = {"x": np.diag([1.0, -1.0, -1.0]), "y": np.diag([-1.0, 1.0, -1.0]), "z": np.diag([-1.0, -1.0, 1.0])}


def _collision_points(m: mujoco.MjModel, body: int):
    """Points that pin down the collision geometry of one body (body frame): box corners, mesh (hull source)
    vertices, cylinder end rings at 45 deg steps. None if the body has a geom type this does not cover."""
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R, p0, s = quat_to_mat(m.geom_quat[g]), m.geom_pos[g], m.geom_size[g]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array([[x * s[0], y * s[1], z * s[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        elif t == mujoco.mjtGeom.mjGEOM_MESH:          # mesh_vert is relative to the mesh frame; geom pos/quat place it
            mid = m.geom_dataid[g]
            local = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            a = np.radians(np.arange(0, 360, 45))
            ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.zeros_like(a)], 1)
            local = np.concatenate([ring + [0, 0, s[1]], ring - [0, 0, s[1]]])
        else:
            return None
        pts.append(local @ R.T + p0)
    return np.concatenate(pts) if pts else None


def part_symmetries(m: mujoco.MjModel, body: str = "part", tol: float = 2e-5) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Half turns about the part's x, y and z axes, through the centre of its collision bounds, that map the part's
    collision geometry onto itself (to `tol` m): [(axis, R, c)], the transform being x -> R (x - c) + c.

    The physics only sees the collision geometry, so a part posed with such a transform applied occupies exactly the
    same volume. Rods (cylinder meshes) and pegs (boxes) are end-symmetric: seated upside down, the insertion is
    complete. Gears are not end-symmetric (the hub is on one side).
    """
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    P = _collision_points(m, b) if b >= 0 else None
    if P is None:
        return []
    c = 0.5 * (P.min(0) + P.max(0))

    def farthest(A, B):          # max over A of the distance to the nearest point of B (chunked: gears have ~2k points)
        return max(np.sqrt(((A[i:i + 256, None] - B[None]) ** 2).sum(-1)).min(1).max() for i in range(0, len(A), 256))

    out = []
    for ax, R in _HALF_TURNS.items():
        Q = (P - c) @ R.T + c
        if farthest(Q, P) <= tol and farthest(P, Q) <= tol:     # the point sets coincide both ways
            out.append((ax, R, c))
    return out


@contextlib.contextmanager
def _ccd_budget(nccdmax):
    """Pass `nccdmax` (convex-collision contacts per world, pooled over worlds) to MuJoCo Warp's put_data.

    mjlab's SimulationCfg does not expose it; MuJoCo Warp then sizes its convex-collision scratch arrays (EPA and
    multi-contact polygons) for the whole contact pool. For mesh-heavy scenes (gears) this does not fit in memory
    at 8,192 worlds. Exceeding the budget raises MuJoCo Warp's CCD overflow bit; the env treats that world as unstable.
    """
    if nccdmax is None:
        yield
        return
    orig = mjwarp.put_data
    mjwarp.put_data = functools.partial(orig, nccdmax=int(nccdmax))
    try:
        yield
    finally:
        mjwarp.put_data = orig


class NistGpuEnv:
    """Batched multi-task assembly environment; one world per environment, any task per world (set at reset)."""

    def __init__(self, task_names, n_envs: int, ecfg: EnvConfig | None = None, device: str = "cuda:0",
                 nconmax: int | None = None, njmax: int | None = None, nccdmax: int | None = None,
                 validate: bool = True, robot: str = "franka", tactile=None, symmetric_success: bool = True,
                 cameras=None):
        """tactile: optional `simple_tactile.TactileSensorCfg`. When given, a binary tactile map of one finger is
        updated inside the control-step graph and returned by observe() as "tactile" (num_envs, 1, rows, cols).
        None (default): no sensor, and the env is exactly the original one.

        symmetric_success (default): the assembly distance (success, info["d_asm"]) is the minimum over the part's
        end-over-end symmetries (part_symmetries), so a rod or peg seated upside down counts as assembled. False: the
        original criterion (the keypoints of the part's own frame only).

        cameras: optional camera rig configuration (`pose_predictor.CameraRigCfg`): its cameras are added to the scene
        before it is compiled (cameras do not touch the physics) and `self.cameras` renders them on request
        (`env.cameras.render()`, outside the control-step graph). None (default): no cameras."""
        self.robot = get_robot(robot)
        n = self.n_arm = self.robot.arm_dof
        self.ecfg = ecfg or EnvConfig(action_scale_joints=self.robot.action_scale_joints)
        self.task_names = list(task_names)
        buf = default_buffers(self.task_names)
        nconmax = buf["nconmax"] if nconmax is None else nconmax
        njmax = buf["njmax"] if njmax is None else njmax
        nccdmax = buf["nccdmax"] if nccdmax is None else nccdmax
        self.buffers = dict(nconmax=nconmax, njmax=njmax, nccdmax=nccdmax)
        self.N, self.device = int(n_envs), device
        dev = self.dev = torch.device(device)
        wp.init()
        share_warp_stream(device)
        # ---- mjlab scene + per-world task tables
        self.scene, self.pcfg, slots = build_scene(self.task_names, self.N, device, robot_xml=self.robot.build_xml)
        if cameras is not None:          # camera bodies / sites are not touched: only <camera> elements are added
            cameras.add_to_spec(self.scene.spec, self.robot)
        template = compile_template(self.scene, self.pcfg)
        self.tables = TaskTables(self.task_names, template, self.pcfg, slots, robot_xml=self.robot.build_xml)
        if validate:
            probs = self.tables.validate()
            if probs:
                raise RuntimeError("slot scene differs from the original task models:\n  " + "\n  ".join(probs[:20]))
        model0 = copy.deepcopy(self.tables.task_models[0])
        # host task models disable the CPU mid-phase (stale BVHs of moved slots); MuJoCo Warp has none and rejects it
        model0.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        with _ccd_budget(nccdmax):
            self.sim = Simulation(num_envs=self.N, cfg=simulation_cfg(self.pcfg, nconmax, njmax), model=model0,
                                  device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.tables.expand(self.sim)
        m = self.mj_model = self.sim.mj_model
        jid = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        rb = self.robot
        self.dual = rb.dual
        if self.dual:
            if tactile is not None or cameras is not None:
                raise NotImplementedError("tactile / cameras are not wired for two-arm robots yet")
            self._init_dual(m, jid)
        # ---- indices (same layout as the original: n arm + 2 finger + free part; n = 7 for the Franka)
        self.arm_q = [int(m.jnt_qposadr[jid(f"robot/joint{i + 1}")]) for i in range(n)]
        self.arm_d = [int(m.jnt_dofadr[jid(f"robot/joint{i + 1}")]) for i in range(n)]
        self.fing_q = [int(m.jnt_qposadr[jid(f"robot/finger_joint{i + 1}")]) for i in range(2)]
        pq, pd = int(m.jnt_qposadr[jid("part/part_free")]), int(m.jnt_dofadr[jid("part/part_free")])
        if self.dual:     # + the other arm (7) and its fingers (2), before the part
            assert self.arm_q == list(range(n)) and self.fing_q == [n, n + 1] and pq == n + 11 and pd == n + 11 \
                and m.nq == n + 18 and m.nv == n + 17 and m.nu == n + 9
        else:
            assert self.arm_q == list(range(n)) and self.fing_q == [n, n + 1] and pq == n + 2 and pd == n + 2 \
                and m.nq == n + 9 and m.nv == n + 8 and m.nu == n + 1
        self.pq = pq                      # part position qpos[pq:pq+3], quaternion qpos[pq+3:pq+7]
        self.nq, self.nv = m.nq, m.nv
        self.jlo = torch.as_tensor(m.jnt_range[[jid(f"robot/joint{i + 1}") for i in range(n)], 0], device=dev)
        self.jhi = torch.as_tensor(m.jnt_range[[jid(f"robot/joint{i + 1}") for i in range(n)], 1], device=dev)
        self.qpos0 = torch.as_tensor(m.qpos0, dtype=torch.float32, device=dev)
        # ---- control constants
        self.substeps = int(round(self.ecfg.control_dt / self.pcfg.timestep))
        self.horizon = int(round(self.ecfg.horizon_s / self.ecfg.control_dt))
        sc = self.ecfg.action_scale_joints
        if len(sc) and len(sc) != n:
            raise ValueError(f"action_scale_joints has {len(sc)} values; the {self.robot.name} arm has {n} joints")
        self.scale = torch.as_tensor(np.asarray(sc, float) if len(sc) else np.full(n, self.ecfg.action_scale), device=dev)
        self.vlim = torch.as_tensor(np.asarray(rb.velocity_limit) * self.ecfg.velocity_limit_scale, device=dev)
        self.act_clip = torch.as_tensor(np.asarray(rb.action_clip, float) if len(rb.action_clip) else np.full(n, np.inf),
                                        device=dev)
        self.tlim = torch.as_tensor(np.asarray(rb.torque_limit, float), device=dev)
        # the servo gains of the compiled model are the ones the torque bookkeeping assumes
        assert np.allclose(m.actuator_gainprm[:n, 0], rb.kp) and np.allclose(-m.actuator_biasprm[:n, 2], rb.kd)
        f32 = lambda x: wp.array(np.asarray(x, np.float32), dtype=float, device=device)
        i32 = lambda x: wp.array(np.asarray(x, np.int32), dtype=int, device=device)
        if self.dual:     # bookkeeping over both arms' chains: lift, waist, right arm 7, left arm 7
            acc = self._acc
            self._w_const = dict(arm_q=i32(acc["q"]), arm_d=i32(acc["d"]), arm_c=i32(acc["c"]), kp=f32(acc["kp"]),
                                 kd=f32(acc["kd"]), tlim=f32(acc["tlim"]), vlim=f32(acc["vlim"]))
        else:
            self._w_const = dict(arm_q=i32(self.arm_q), arm_d=i32(self.arm_d), arm_c=i32(range(n)),
                                 kp=f32(rb.kp), kd=f32(rb.kd), tlim=f32(rb.torque_limit),
                                 vlim=f32(self.vlim.cpu().numpy()))
        self.n_acc = len(self._w_const["arm_q"])
        self._viol = wp.zeros(self.N, dtype=int, device=device)
        self._bad = wp.zeros(self.N, dtype=int, device=device)
        self._tau = wp.zeros((self.N, self.n_acc), dtype=float, device=device)
        # ---- task geometry for success; keypoint sets of the part's symmetric poses (set 0: the part's own frame)
        kp_l, goal = [], []
        nk = max(len(TASKS[t].keypoints) for t in self.task_names)
        self.part_sym = [part_symmetries(ref) for ref in self.tables.refs]
        ns = 1 + max(len(s) for s in self.part_sym)
        for t, sym in zip(self.task_names, self.part_sym):
            k = np.asarray(TASKS[t].keypoints, float)
            k = np.vstack([k, np.repeat(k[-1:], nk - len(k), 0)])
            ppos, pquat = scene_pose(TASKS[t].part_scene)
            sets = [k] + [(k - c) @ R.T + c for _, R, c in sym]        # a half turn is its own inverse
            kp_l.append(np.stack(sets + [k] * (ns - len(sets)))); goal.append(ppos + k @ quat_to_mat(pquat).T)
        self.symmetric_success = bool(symmetric_success)
        self.kp_sym = torch.as_tensor(np.stack(kp_l), device=dev)      # (tasks, sets, keypoints, 3)
        self.kp_local = self.kp_sym[:, 0]
        self.kp_goal = torch.as_tensor(np.stack(goal), device=dev)
        self.fk = make_fk(m, rb.name, n, device=dev)
        self.fk_l = make_fk(m, rb.name, n, device=dev, arm_prefix="l_") if self.dual else None
        self.finger_open = rb.finger_open
        # ---- torch views of the simulation state (zero copy)
        d = self.sim.wp_data
        self.qpos, self.qvel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        self.ctrl, self.warm = wp.to_torch(d.ctrl), wp.to_torch(d.qacc_warmstart)
        self.viol_t, self.bad_t, self.tau_t = wp.to_torch(self._viol), wp.to_torch(self._bad), wp.to_torch(self._tau)
        self.overflow_t = wp.to_torch(d.overflow)      # sticky MuJoCo Warp overflow bits (cleared after each step)
        self.nacon_t, self.nefc_t = wp.to_torch(d.nacon), wp.to_torch(d.nefc)
        # ---- per-env MDP state
        self.task = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.side = torch.zeros(self.N, dtype=torch.long, device=dev)       # two-arm robots: 0 right, 1 left
        self.t = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.prev_action = torch.zeros(self.N, rb.act_dim, device=dev)
        self.grip_cmd = torch.zeros(self.N, dtype=torch.float64, device=dev)
        self.hist = torch.zeros(self.N, HISTORY, rb.proprio_dim, device=dev)
        self.steps_done = 0
        self.unstable_total = torch.zeros((), dtype=torch.long, device=dev)   # numerically unstable world-steps
        self.overflow_total = torch.zeros((), dtype=torch.long, device=dev)   # world-steps with a buffer overflow
        self.overflow_bits = torch.zeros((), dtype=torch.int32, device=dev)   # OR of the MuJoCo Warp overflow types seen
        self._bit = 1 << torch.arange(10, dtype=self.overflow_t.dtype, device=dev)
        self.peak_nacon = torch.zeros((), dtype=torch.int32, device=dev)     # peak contacts (all worlds), end of step
        self.peak_nefc = torch.zeros((), dtype=torch.int32, device=dev)      # peak constraint rows of one world
        # ---- optional tactile sensor (simple_tactile); it only reads the simulation state
        self.tactile = None
        if tactile is not None:
            from simple_tactile import TactileSensor
            self.tactile = TactileSensor(tactile, m, self.sim.wp_model, self.sim.wp_data, device=device)
        self.obs_keys = OBS_KEYS + (("tactile",) if self.tactile is not None else ())
        self.cameras = cameras.build(self) if cameras is not None else None
        if self.dual:
            # the model's zero pose has the lift down and both arms through the table: the default state (graph
            # warm-up, worlds reset after a divergence) is the right arm at home and the left arm at its hold pose
            q0 = self.qpos0.clone()
            home = torch.as_tensor(np.asarray(rb.home_q, np.float32), device=dev)
            hold = torch.as_tensor(np.asarray(get_robot(f"{rb.name}:right").hold_q, np.float32), device=dev)
            q0[self.chain_q[0]] = home
            q0[self.other_q[0]] = hold
            self.qpos0 = q0
            self.qpos[:] = q0
            self.ctrl[:, self.chain_c[0]] = home
            self.ctrl[:, self.other_c[0]] = hold
            self.ctrl[:, self.grip_c] = 0.0
        self._capture()
        self.overflow_t.zero_()          # the warm-up / capture steps are not episodes

    # --------------------------------------------------------------------------------------------- two arms
    def _init_dual(self, m, jid):
        """Index tables of a two-arm robot (nist_mjlab.robots.r1d, right view): per side (0 right, 1 left) the policy
        chain (lift, waist, arm), the fingers, the chain's and gripper's actuators and the per-side joint limits; the
        bookkeeping set of the substep kernel (both arms); per task its side ("@L": left)."""
        from .robots.r1d import side_of_task, waist_range
        n, dev, rb = self.n_arm, self.dev, self.robot
        aid = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        chain = [[f"joint{i + 1}" for i in range(n)], ["joint1", "joint2"] + [f"l_joint{i + 3}" for i in range(n - 2)]]
        acts = [[f"actuator{i + 1}" for i in range(n)], ["actuator1", "actuator2"] + [f"l_actuator{i + 3}"
                                                                                       for i in range(n - 2)]]
        fing = [["finger_joint1", "finger_joint2"], ["l_finger_joint1", "l_finger_joint2"]]
        grips = ["actuator10", "l_actuator10"]
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=dev)
        self.chain_q = T([[m.jnt_qposadr[jid("robot/" + j)] for j in c] for c in chain])          # (2, n)
        self.chain_d = T([[m.jnt_dofadr[jid("robot/" + j)] for j in c] for c in chain])
        self.chain_c = T([[aid("robot/" + a) for a in c] for c in acts])
        self.fing_qi = T([[m.jnt_qposadr[jid("robot/" + j)] for j in f] for f in fing])            # (2, 2)
        self.grip_c = T([aid("robot/" + g) for g in grips])                                         # (2,)
        assert (self.chain_c >= 0).all() and (self.grip_c >= 0).all()
        # the other arm of each side: its 7 joints and actuators, its gripper actuator
        self.other_q = self.chain_q.flip(0)[:, 2:]
        self.other_c = self.chain_c.flip(0)[:, 2:]
        self.other_grip_c = self.grip_c.flip(0)
        lo = np.array([[m.jnt_range[jid("robot/" + j)][0] for j in c] for c in chain])
        hi = np.array([[m.jnt_range[jid("robot/" + j)][1] for j in c] for c in chain])
        for k, side in enumerate(("right", "left")):       # the working arm's waist range (robots.r1d.waist_range)
            lo[k, 1], hi[k, 1] = waist_range(side)
        self.jlo_side = torch.as_tensor(lo, device=dev)
        self.jhi_side = torch.as_tensor(hi, device=dev)
        for c in self.chain_c.cpu().numpy():
            assert np.allclose(m.actuator_gainprm[c, 0], rb.kp) and np.allclose(-m.actuator_biasprm[c, 2], rb.kd)
        # substep bookkeeping over lift, waist, right arm, left arm (16 joints); per side the chain's columns
        cq = self.chain_q.cpu().numpy()
        acc_q = list(cq[0]) + list(cq[1, 2:])
        self.acc_cols = T([list(range(n)), [0, 1] + list(range(n, n + n - 2))])
        kp, kd, tl, vl = (np.r_[np.asarray(x, float), np.asarray(x, float)[2:]] for x in
                          (rb.kp, rb.kd, rb.torque_limit, np.asarray(rb.velocity_limit) * self.ecfg.velocity_limit_scale))
        self._acc = dict(q=acc_q, d=list(self.chain_d.cpu().numpy()[0]) + list(self.chain_d.cpu().numpy()[1, 2:]),
                         c=list(self.chain_c.cpu().numpy()[0]) + list(self.chain_c.cpu().numpy()[1, 2:]),
                         kp=kp, kd=kd, tlim=tl, vlim=vl)
        self.side_of_task = T([1 if side_of_task(t) == "left" else 0 for t in self.task_names])

    def _chain(self, x, idx, side):
        """Columns idx[side] of x per row: (N, k)."""
        return x.gather(1, idx[side])

    def _fk_sel(self, q, side):
        """FK of the working arm's chain per row (q: chain values, side: 0 / 1)."""
        fr = self.fk.forward(q)
        if not self.dual:
            return fr
        fl = self.fk_l.forward(q)
        left = side == 1
        out = {}
        for k in fr:
            w = left.view(-1, *([1] * (fr[k].dim() - 1)))
            out[k] = torch.where(w, fl[k], fr[k])
        return out

    def _twist(self, fk, qd):
        return self.fk.tcp_twist(fk, qd)

    # --------------------------------------------------------------------------------------------- graph
    def _capture(self):
        m, d, c = self.sim.wp_model, self.sim.wp_data, self._w_const

        def control_step():
            wp.launch(_zero_acc, dim=self.N, inputs=[self.n_acc, self._viol, self._bad, self._tau])
            for _ in range(self.substeps):
                mjwarp.step(m, d)
                wp.launch(_accumulate, dim=self.N,
                          inputs=[d.qpos, d.qvel, d.qacc, d.ctrl, c["arm_q"], c["arm_d"], c["arm_c"], c["kp"], c["kd"],
                                  c["tlim"], c["vlim"], self.nv, self.n_acc, self._viol, self._bad, self._tau])
                if self.tactile is not None:     # sensor clock + a cast when a frame is due (update_hz)
                    self.tactile.update(self.pcfg.timestep)

        self._control_step = control_step
        self.graph = None
        if self.sim.use_cuda_graph:
            with wp.ScopedDevice(self.device):
                control_step()           # warm-up: compile / load every kernel outside the capture
                with wp.ScopedCapture() as cap:
                    control_step()
            self.graph = cap.graph

    def close(self):
        pass

    # --------------------------------------------------------------------------------------------- state
    def set_states(self, env_ids, states, task_ids=None):
        """states: full physics states (time, qpos, qvel) of the original model, as in BatchedAssemblyEnv."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.dev)
        if len(ids) == 0:
            return
        s = torch.as_tensor(states, dtype=torch.float64, device=self.dev)
        if task_ids is not None:
            tk = torch.as_tensor(task_ids, dtype=torch.long, device=self.dev)
            self.task[ids] = tk
            self.tables.apply(self.sim, ids, tk)
            if self.dual:
                self.side[ids] = self.side_of_task[tk]
        self.qpos[ids] = s[:, 1:1 + self.nq].float()
        self.qvel[ids] = s[:, 1 + self.nq:1 + self.nq + self.nv].float()
        self.warm[ids] = 0.0
        self.t[ids] = 0
        self.prev_action[ids] = 0.0
        # latch starts consistent with the reset state: closed unless the fingers are (nearly) open (> 90 %)
        n, fo = self.n_arm, self.finger_open
        if self.dual:
            sd = self.side[ids]
            fing = s[:, 1:].gather(1, self.fing_qi[sd])
            # the other arm holds its reset pose, its gripper closed
            rows = ids[:, None]
            self.ctrl[rows, self.other_c[sd]] = s[:, 1:].gather(1, self.other_q[sd]).float()
            self.ctrl[ids, self.other_grip_c[sd]] = 0.0
        else:
            fing = s[:, 1 + n:1 + n + 2]
        self.grip_cmd[ids] = torch.where(fing.mean(1) > round(0.9 * fo, 6), fo, self.ecfg.grip_close).double()
        self.hist[ids] = self._proprio(ids)[:, None, :]
        if self.tactile is not None:    # a fresh frame of the reset state (kinematics only writes pose fields)
            self.tactile.cast(ids, kinematics=True)

    def _proprio(self, ids=None):
        qpos = self.qpos if ids is None else self.qpos[ids]
        qvel = self.qvel if ids is None else self.qvel[ids]
        prev = self.prev_action if ids is None else self.prev_action[ids]
        n = self.n_arm
        if self.dual:
            sd = self.side if ids is None else self.side[ids]
            q, qd = self._chain(qpos, self.chain_q, sd).double(), self._chain(qvel, self.chain_d, sd).double()
            fing = self._chain(qpos, self.fing_qi, sd).double()
        else:
            sd = None
            q, qd = qpos[:, :n].double(), qvel[:, :n].double()
            fing = qpos[:, n:n + 2].double()
        fk = self._fk_sel(q, sd)
        lin, ang = self._twist(fk, qd)
        quat = mat_to_quat(fk["tcp_R"])
        # sign relative to the gripper-down orientation (0,1,0,0), as the original
        quat = quat * torch.where(quat[:, 1:2] < 0, -1.0, 1.0)
        prop = torch.cat([fk["tcp_p"], quat, lin, ang, q, fing, prev.double()], 1)
        return prop.float()

    def observe(self):
        """Compact observation dict (torch tensors on the device); point clouds are built on the learner."""
        n, pq = self.n_arm, self.pq
        if self.dual:
            fk = self._fk_sel(self._chain(self.qpos, self.chain_q, self.side), self.side)
            finger = self._chain(self.qpos, self.fing_qi, self.side).clone()
        else:
            fk = self.fk.forward(self.qpos[:, :n])
            finger = self.qpos[:, n:n + 2].clone()
        obs = dict(proprio=self.hist.reshape(self.N, -1).clone(), task=self.task.clone(),
                   tcp_p=fk["tcp_p"].float(), tcp_R=fk["tcp_R"].float(),
                   part_p=self.qpos[:, pq:pq + 3].clone(), part_q=self.qpos[:, pq + 3:pq + 7].clone(),
                   finger=finger)
        if self.tactile is not None:    # latest frame (sample-and-hold between frames)
            obs["tactile"] = self.tactile.image.clone()
        return obs

    # --------------------------------------------------------------------------------------------- dynamics
    def step(self, action):
        a = torch.as_tensor(action, dtype=torch.float64, device=self.dev)
        n = self.n_arm
        a_arm = torch.clamp(a[:, :n], -self.act_clip, self.act_clip)
        g = self.ecfg.grip_deadband
        self.grip_cmd = torch.where(a[:, n] > g, self.finger_open,
                                    torch.where(a[:, n] < -g, self.ecfg.grip_close, self.grip_cmd))
        if self.dual:
            sd = self.side
            q = self._chain(self.qpos, self.chain_q, sd).double()
            tgt = torch.clamp(q + self.scale * a_arm, self.jlo_side[sd], self.jhi_side[sd]).float()
            self.ctrl.scatter_(1, self.chain_c[sd], tgt)
            self.ctrl.scatter_(1, self.grip_c[sd][:, None], self.grip_cmd.float()[:, None])
        else:
            q = self.qpos[:, :n].double()
            self.ctrl[:, :n] = torch.clamp(q + self.scale * a_arm, self.jlo, self.jhi).float()
            self.ctrl[:, n] = self.grip_cmd.float()
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            with wp.ScopedDevice(self.device):
                self._control_step()
        self.t += 1
        self.steps_done += 1
        viol = self.viol_t.bool()
        unstable = self.bad_t.bool() | ~torch.isfinite(self.qpos).all(1) | (self.qpos.abs() > MAXVAL).any(1)
        # contact / constraint buffer overflow (nconmax, njmax too small): physics of that world is invalid, so it is
        # handled like a divergence; raise --nconmax / --njmax if this is ever non-zero
        overflow = self.overflow_t != 0
        self.overflow_bits |= (((self.overflow_t.unsqueeze(-1) & self._bit) != 0).any(0) * self._bit).sum().to(torch.int32)
        self.overflow_t.zero_()
        self.peak_nacon = torch.maximum(self.peak_nacon, self.nacon_t[0].to(torch.int32))
        self.peak_nefc = torch.maximum(self.peak_nefc, self.nefc_t.max().to(torch.int32))
        unstable = unstable | overflow
        self.overflow_total += overflow.sum()
        self.unstable_total += unstable.sum()
        if unstable.any():          # CPU MuJoCo resets mjData on divergence; mirror that
            u = unstable.nonzero()[:, 0]
            self.qpos[u] = self.qpos0
            self.qvel[u] = 0.0
            self.warm[u] = 0.0
        tau = self.tau_t.double() / self.substeps
        if self.dual:
            tau = tau.gather(1, self.acc_cols[self.side])
            qd = self._chain(self.qvel, self.chain_d, self.side).double()
        else:
            qd = self.qvel[:, :self.n_arm].double()
        cost = self.ecfg.cost_coef * ((a ** 2).sum(1) + ((qd / self.vlim) ** 2).sum(1) + ((tau / self.tlim) ** 2).sum(1))
        d_asm = self.assembly_distance()
        safety = viol | unstable
        success = (d_asm < self.ecfg.success_threshold) & ~safety
        timeout = (self.t >= self.horizon) & ~success & ~safety
        reward = success.double() - cost
        self.prev_action = a.float()
        self.hist = torch.cat([self.hist[:, 1:], self._proprio()[:, None]], 1)
        info = dict(success=success, safety=safety, timeout=timeout, d_asm=d_asm, cost=cost, unstable=unstable)
        return reward.float(), success | safety | timeout, info

    def assembly_distance(self, symmetric: bool | None = None):
        """Largest keypoint distance from the assembled pose (m). symmetric (default: the env's symmetric_success):
        the minimum of that over the part's symmetric poses; False: the original (part frame keypoints only)."""
        sym = self.symmetric_success if symmetric is None else symmetric
        pp, pq = self.qpos[:, self.pq:self.pq + 3].double(), self.qpos[:, self.pq + 3:self.pq + 7].double()
        R = quat_to_mat_t(pq)
        kl = self.kp_sym[self.task] if sym else self.kp_sym[self.task][:, :1]              # (N, sets, K, 3)
        kp = pp[:, None, None, :] + torch.einsum("nij,nskj->nski", R, kl)
        return (kp - self.kp_goal[self.task][:, None]).norm(dim=3).max(2).values.min(1).values

    # --------------------------------------------------------------------------------------------- checks
    def check_geometry(self, worlds=None, atol=2e-5) -> list[str]:
        """GPU forward kinematics vs the host model of each world's task in the same state: world pose, size and
        bounds of every collision geom must agree (catches any per-world field MuJoCo Warp does not pick up)."""
        worlds = np.arange(min(self.N, 64)) if worlds is None else np.asarray(worlds)
        self.sim.forward()
        d, mw = self.sim.wp_data, self.sim.wp_model
        gx, gm = wp.to_torch(d.geom_xpos).cpu().numpy(), wp.to_torch(d.geom_xmat).cpu().numpy()
        size, rb = wp.to_torch(mw.geom_size).cpu().numpy(), wp.to_torch(mw.geom_rbound).cpu().numpy()
        qpos, task = self.qpos.cpu().numpy().astype(np.float64), self.task.cpu().numpy()
        probs = []
        for w in worlds:
            m = self.tables.task_models[task[w]]
            dd = mujoco.MjData(m)
            dd.qpos[:] = qpos[w]
            mujoco.mj_kinematics(m, dd)
            col = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
            ex = np.abs(gx[w % gx.shape[0]] - dd.geom_xpos)[col].max()
            em = np.abs(gm[w % gm.shape[0]].reshape(-1, 9) - dd.geom_xmat)[col].max()
            es = np.abs(size[w % size.shape[0]] - m.geom_size)[col].max()
            er = np.abs(rb[w % rb.shape[0]] - m.geom_rbound)[col].max()
            if max(ex, em, es, er) > atol:
                probs.append(f"world {w} ({self.task_names[task[w]]}): |dxpos| {ex:.2e} |dxmat| {em:.2e} "
                             f"|dsize| {es:.2e} |drbound| {er:.2e}")
        return probs

    # --------------------------------------------------------------------------------------------- stats
    def contact_stats(self):
        d = self.sim.wp_data
        return dict(nacon=int(d.nacon.numpy()[0]), naconmax=int(d.naconmax), max_nefc=int(d.nefc.numpy().max()),
                    njmax=int(d.njmax), naccdmax=int(d.naccdmax), peak_nacon=int(self.peak_nacon),
                    peak_nefc=int(self.peak_nefc), overflow_bits=int(self.overflow_bits),
                    overflow_total=int(self.overflow_total), unstable_total=int(self.unstable_total))


class GpuVecEnv:
    """Auto-resetting vector env with the original reset-provider protocol (assembly_policy.rl.vecenv.LocalVecEnv).

    step() takes and returns numpy (as the original), observations are torch tensors on the device (the original
    Trainer's `_obs` uses torch.as_tensor, which is a no-op on them).
    """

    def __init__(self, task_names, n_envs, ecfg: EnvConfig, provider, t0=None, device="cuda:0", **env_kw):
        self.provider = provider
        self.env = NistGpuEnv(task_names, n_envs, ecfg, device=device, **env_kw)
        self.N, self.horizon = n_envs, self.env.horizon
        e, s, t = provider(n_envs)
        self.entry = np.asarray(e)
        self.env.set_states(np.arange(n_envs), s, t)
        self.next_entry, self.next_state, self.next_task = (np.asarray(x) for x in provider(n_envs))
        if t0 is not None:
            self.env.t[:] = torch.as_tensor(t0, device=self.env.dev)

    def observe(self):
        return self.env.observe()

    def step(self, action):
        ep_len = (self.env.t + 1).cpu().numpy()
        r, done, info = self.env.step(action)
        done_np = done.cpu().numpy()
        ids = np.nonzero(done_np)[0]
        final_obs = None
        finished = self.entry[ids].copy()
        info = {k: v.cpu().numpy() for k, v in info.items()}
        if len(ids):
            o = self.env.observe()
            tid = torch.as_tensor(ids, device=self.env.dev)
            final_obs = {k: o[k][tid] for k in self.env.obs_keys}
            self.env.set_states(ids, self.next_state[ids], self.next_task[ids])
            self.entry[ids] = self.next_entry[ids]
            e, s, t = self.provider(len(ids), finished, info["success"][ids])
            self.next_entry[ids], self.next_state[ids], self.next_task[ids] = e, s, t
        info["ep_len"] = ep_len
        info["valid"] = np.ones(self.N, bool)
        return r.cpu().numpy(), done_np, info, final_obs, finished

    def alive_mask(self):
        return np.ones(self.N, bool)

    def close(self):
        self.env.close()
