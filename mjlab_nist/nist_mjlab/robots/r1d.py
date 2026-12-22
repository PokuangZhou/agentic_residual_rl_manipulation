"""Unitree R1D (wheeled base, lift, waist, two 7-DoF arms with Dex1 grippers) in the AssembleNIST task scenes.

Layout (r1d_nist zone study, r1d_nist/results/ZONES.md): the robot stands centred in front of the board, the board
centre FWD = 0.27 m ahead of the waist axis, the table top 0.75 m above the floor. The right arm works the right half
of the board, the left arm the left half; with the lift and the waist moving, the two arms together reach every peg
pose of the loose-start area and every socket. A task name with the suffix "@L" (e.g. "P16@L") is the task done by
the left arm; plain names ("P16") are done by the right arm.

The policy chain has 9 joints (arm_dof = 9), named as the rest of the port expects:
  joint1       lift (the second lift stage, slide along z; the first stage is locked at LIFT_STAGE1)
  joint2       waist yaw
  joint3..9    the working arm: shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw
  finger_joint1/2, bodies hand / left_finger / right_finger, site tcp: the working arm's Dex1 gripper
The other arm is actuated as well and holds its HOLD pose with its gripper closed: stretched out sideways, the hand
beside the board (16 cm outside its edge), every part of the arm at least 8 cm above the table at the lowest lift.
Its names carry the prefix "l_" (the left arm, right view) or "r_" (the right arm, left view).

Two views of one model. The bodies and their order are the same (the right arm's subtree comes first), so the qpos
and qvel layouts agree; only names, collision bits and the actuator order differ:
  right view  the right arm is the policy chain; the environment always uses this view (it routes the policy to
              the working arm of each world)
  left view   the left arm is the policy chain and its actuators come first: reset generation of the "@L" tasks
qpos: joint1, joint2, right arm 7, right fingers 2, left arm 7, left fingers 2, part 7 (27 numbers).
ctrl (right view): lift, waist, right arm 7, right gripper, left arm 7, left gripper (18).

Modelling choices on top of r1d_nist/robot.py (URDF import, Dex1 finger boxes and pads, TCP):
  * lift: one actuated stage with the speed of both stages together (LIFT_SPEED; the policy's lift action is capped
    below it); the range puts the shoulder axis 0.24-0.52 m above the table top (zone study at this distance: 0.25-0.50
    reach every row);
  * waist yaw within +-WAIST_LIMIT; the working arm may turn it toward its own shoulder's forward side up to the limit
    and the other way up to WAIST_BACK (a per-world action clamp in the environment, the joint range in the reset
    views): turning away only swings the held arm over the board (zone study: 20 deg forward suffice, 40 tested);
  * the base below the table (wheels, casters, lift mount, first stage) has no collision geometry: nothing can reach
    it under the table plane; the second lift stage, pelvis, torso and head are ENV for the arms and the part;
  * the arms collide with each other: the second arm and its gripper use their own contact bits (ARM2, GRIP2);
  * gravity compensation on every body the lift carries except the fingers (the real lift is a non-backdrivable
    screw drive); PD servos from the joint-space inertia at HOME_Q (OMEGA 20 rad/s, ZETA 1, `servo_gains`), force /
    torque limits from the URDF efforts.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from assembly_policy.sim.robot import mat_to_quat, quat_to_mat
from assembly_policy.sim.scene import ARM, ENV, GRIP, PART, PhysicsConfig, _add
from assembly_policy.sim.scene import build_xml as _franka_build_xml
from r1d_nist import robot as R1

NAME = "r1d"
LEFT_SUFFIX = "@L"
ARM2, GRIP2 = 16, 32                  # contact bits of the second arm / gripper (ENV, PART, GRIP, ARM = 1, 2, 4, 8)
ARM_DOF = 9
FWD = 0.27                            # board centre ahead of the waist axis (m)
TABLE_HEIGHT = 0.75                   # table top above the floor (m): only sets the lift values
BASE_POS = (0.5 - FWD - R1.WAIST_XY[0], 0.0, -TABLE_HEIGHT + R1.FLOOR_BELOW_BASE)
LIFT_STAGE1 = 0.40                    # first lift stage, locked (URDF stage range 0-0.425 m)
SHOULDER_RANGE = (0.24, 0.52)         # shoulder axis above the table top over the joint1 range
SHOULDER_HOME = 0.40
LIFT_SPEED = 0.08                     # m/s, both stages (URDF 0.04 m/s per stage): safety limit of joint1
LIFT_ACTION_SPEED = 0.04              # m/s per unit action, nominal (kp * scale / kd); measured held-action speed
                                      # 0.028 m/s per unit (the stiff lift servo settles within ~2 control steps)
LIFT_ACTION_CAP = 2.2                 # |action| cap -> at most ~0.06 m/s measured (75 % of LIFT_SPEED)
LIFT_FORCE = 3000.0                   # N (URDF effort per stage)
WAIST_LIMIT = 0.70                    # rad
WAIST_BACK = 0.35                     # rad: the working arm's waist range is [-WAIST_BACK, WAIST_LIMIT] (right arm; the
                                      # left arm mirrored)
WAIST_TORQUE = 60.0
WAIST_SPEED_PER_ACTION = 0.3          # rad/s per unit action (the arm joints: 0.59)
ARM_SPEED_PER_ACTION = 0.59
# The lift is a screw drive: contact forces must not back-drive it. Reflected screw / motor inertia (armature) and a
# stiff critically damped servo: ~1 kN to push it at LIFT_SPEED (with armature 1 kg and omega 20, ~60 N did, and
# pressing a part onto the board raised the body past the safety limit).
LIFT_DAMPING, LIFT_ARMATURE = 20.0, 200.0
LIFT_OMEGA = 30.0
JOINT_DAMPING, JOINT_ARMATURE = R1.JOINT_DAMPING, R1.JOINT_ARMATURE
OMEGA, ZETA = 20.0, 1.0


def lift_q(shoulder: float) -> float:
    """joint1 value that puts the shoulder axis `shoulder` m above the table top."""
    return TABLE_HEIGHT + shoulder - R1.SHOULDER_ABOVE_FLOOR_L0 - LIFT_STAGE1


LIFT_RANGE = (lift_q(SHOULDER_RANGE[0]), lift_q(SHOULDER_RANGE[1]))
assert 0.0 <= LIFT_RANGE[0] and LIFT_RANGE[1] <= 0.425

# arm postures (right arm joint order; the left arm uses them times R1.MIRROR), at joint1 = lift_q(SHOULDER_HOME) and
# waist 0. HOME (IK seed, null-space target, gripper-point reference): TCP 0.15 m above the right half's centre
# (0.45, -0.10), gripper 3 deg from straight down, the solution farthest from the joint limits (`postures`; straight
# down only, the wrist ends at its limits). HOLD: a grid search over arm postures, the one farthest from the joint
# limits with the hand outside the board (TCP (0.52, -0.34, 0.26)) and every arm part >= 0.24 m above the table at
# SHOULDER_HOME (>= 0.08 m at the lowest lift)
HOME_ARM = np.array([-1.1884, -1.266, 1.4709, -0.5986, -0.1064, 0.0768, 1.2552])
HOLD_ARM = np.array([0.0, -1.9, 0.3, 0.3, 1.0, 0.0, 1.2])


def home_q(side: str = "right") -> np.ndarray:
    arm = HOME_ARM if side == "right" else HOME_ARM * R1.MIRROR
    return np.r_[lift_q(SHOULDER_HOME), 0.0, arm]


def hold_q(side: str) -> np.ndarray:
    """HOLD pose of the arm `side` when it is not working (its own joint order)."""
    return HOLD_ARM.copy() if side == "right" else HOLD_ARM * R1.MIRROR


# PD gains (servo_gains(): joint-space inertia at HOME_Q, right view, other arm at HOLD) and action scales (a held
# action moves joint i at speed_i = kp_i * scale_i / (kd_i + damping_i) per unit action)
KP = (195228.3, 298.1, 49.959, 49.768, 29.188, 29.066, 6.238, 4.516, 6.389)
KD = (13015.2197, 29.8056, 4.9959, 4.9768, 2.9188, 2.9066, 0.6238, 0.4516, 0.6389)
TORQUE_LIMIT = (LIFT_FORCE, WAIST_TORQUE) + R1.TORQUE_LIMIT
VELOCITY_LIMIT = (LIFT_SPEED, 2.175) + R1.VELOCITY_LIMIT


def _scales(kp=KP, kd=KD):
    damp = (LIFT_DAMPING,) + (JOINT_DAMPING,) * 8
    speed = (LIFT_ACTION_SPEED, WAIST_SPEED_PER_ACTION) + (ARM_SPEED_PER_ACTION,) * 7
    return tuple(round(v * (d + c) / p, 5) for v, p, d, c in zip(speed, kp, kd, damp))


ACTION_SCALE_JOINTS = _scales()
ACTION_CLIP = (LIFT_ACTION_CAP,) + (math.inf,) * 8


def base_task(name: str) -> str:
    return name[:-len(LEFT_SUFFIX)] if name.endswith(LEFT_SUFFIX) else name


def side_of_task(name: str) -> str:
    return "left" if name.endswith(LEFT_SUFFIX) else "right"


# ------------------------------------------------------------------------------------------------ model
def _other(side):
    return "left" if side == "right" else "right"


def _prefix(side):
    return side[0] + "_"


def _robot_elements(cfg: PhysicsConfig, visual: bool, view: str, waist_rng=(-WAIST_LIMIT, WAIST_LIMIT)):
    """(asset elements, base body, tendon, equality, actuator, contact) of the R1D for one scene and view."""
    act, oth = view, _other(view)
    src = R1.source_mjcf()
    world = src.find("worldbody")
    base = ET.Element("body", name="r1d_base", pos=R1._fmt(BASE_POS))
    for el in list(world):
        base.append(el)
    bodies = {b.get("name"): b for b in base.iter("body")}
    # the right arm's subtree first under the waist: the same qpos order in both views
    waist = bodies["waist_yaw_link"]
    rs, ls = bodies["right_shoulder_pitch_Link"], bodies["left_shoulder_pitch_Link"]
    waist.remove(rs)
    waist.insert(list(waist).index(ls), rs)
    for side in ("right", "left"):     # the "left" finger (finger_joint1) before the "right" one in qpos
        f1, f2 = bodies[f"{side}_dex1_finger_link_1"], bodies[f"{side}_dex1_finger_link_2"]
        parent = bodies[f"{side}_dex1_base_link"]
        parent.remove(f2)
        parent.insert(list(parent).index(f1), f2)
    keep = {"lift_stage2_joint", "waist_yaw_joint"} | set(R1.arm_joints("right")) | set(R1.arm_joints("left")) | {
        f"{s}_dex1_finger_joint_{i}" for s in ("right", "left") for i in (1, 2)}
    locked = dict(R1.HEAD, lift_stage1_joint=LIFT_STAGE1)
    for name, b in list(bodies.items()):
        j = b.find("joint")
        if j is not None and j.get("name") not in keep:
            R1._bake(b, locked.get(j.get("name"), 0.0))
    # names: the policy chain and the other arm (prefixed)
    names = {"lift_stage2_joint": "joint1", "waist_yaw_joint": "joint2"}
    body_names = {}
    for side, pre in ((act, ""), (oth, _prefix(oth))):
        for k, jn in enumerate(R1.arm_joints(side)):
            names[jn] = f"{pre}joint{k + 3}"
        names[f"{side}_dex1_finger_joint_2"] = f"{pre}finger_joint1"       # opens along +y: "left" finger
        names[f"{side}_dex1_finger_joint_1"] = f"{pre}finger_joint2"
        body_names.update({f"{side}_wrist_yaw_link": f"{pre}hand", f"{side}_dex1_finger_link_2": f"{pre}left_finger",
                           f"{side}_dex1_finger_link_1": f"{pre}right_finger"})
    lift_body = bodies["lift_stage2_link"]
    carried = {b.get("name") for b in lift_body.iter("body")}
    arm_of = {}
    for side in ("right", "left"):
        for b in bodies[f"{side}_shoulder_pitch_Link"].iter("body"):
            arm_of[b.get("name")] = side
    for b in base.iter("body"):
        j = b.find("joint")
        if j is not None:
            jn = j.get("name")
            j.set("name", names[jn])
            if jn == "lift_stage2_joint":
                j.set("range", R1._fmt(LIFT_RANGE)); j.set("damping", f"{LIFT_DAMPING}")
                j.set("armature", f"{LIFT_ARMATURE}")
            elif jn == "waist_yaw_joint":
                j.set("range", R1._fmt(waist_rng))
            if "dex1_finger" not in jn:
                j.set("damping", j.get("damping") if jn == "lift_stage2_joint" else f"{JOINT_DAMPING}")
                if jn != "lift_stage2_joint":
                    j.set("armature", f"{JOINT_ARMATURE}")
                j.attrib.pop("actuatorfrcrange", None)
        if b.get("name") in carried and "dex1_finger_link" not in b.get("name"):
            b.set("gravcomp", "1")
    # geoms
    fr = cfg.env_friction
    cls = {
        "env": dict(contype=str(ENV), conaffinity=str(ARM | GRIP | PART | ARM2 | GRIP2), condim="3", friction=fr),
        ("arm", act): dict(contype=str(ARM), conaffinity=str(ENV | PART), condim="3", friction=fr),
        ("grip", act): dict(contype=str(GRIP), conaffinity=str(ENV | PART), condim="3", friction=fr),
        ("arm", oth): dict(contype=str(ARM2), conaffinity=str(ENV | PART | ARM | GRIP), condim="3", friction=fr),
        ("grip", oth): dict(contype=str(GRIP2), conaffinity=str(ENV | PART | ARM | GRIP), condim="3", friction=fr),
    }
    assets, used = [], set()
    for b in [base] + list(base.iter("body"))[1:]:
        bname = b.get("name")
        side = arm_of.get(bname)
        for g in list(b.findall("geom")):
            mesh = g.get("mesh")
            if side and "dex1_finger_link" in bname:
                b.remove(g)                                   # finger boxes below (visual copy if visual)
                if visual:
                    _add(b, "geom", type="mesh", mesh="r1d_" + mesh, rgba=g.get("rgba"), contype="0",
                         conaffinity="0", group="2", density="0")
                    used.add(mesh)
                continue
            if bname not in carried:                          # under the table plane: no collision geometry
                if not visual:
                    b.remove(g); continue
                g.attrib.update(name=f"r1d_{bname}_{mesh}", mesh="r1d_" + mesh, contype="0", conaffinity="0",
                                group="2")
                used.add(mesh); continue
            if side is None:
                c = cls["env"]
            elif "dex1" in bname:
                c = cls[("grip", side)]
            else:
                c = cls[("arm", side)]
            g.attrib.update(name=f"r1d_{bname}_{mesh}", mesh="r1d_" + mesh, group="0" if visual else "3", **c)
            used.add(mesh)
    for m in src.find("asset").findall("mesh"):
        if m.get("name") in used:
            assets.append(ET.Element("mesh", name="r1d_" + m.get("name"), file=m.get("file"), maxhullvert="48"))
    # TCP sites, fingers (slide joints, pads, finger boxes)
    tendon, equality, contact = ET.Element("tendon"), ET.Element("equality"), ET.Element("contact")
    for side in (act, oth):
        pre = "" if side == act else _prefix(oth)
        gcls = cls[("grip", side)]
        hand = bodies[f"{side}_wrist_yaw_link"]
        in_hand = R1.DEX1_IN_HAND if side == "right" else R1.DEX1_IN_HAND_LEFT
        _add(hand, "site", name=f"{pre}tcp", pos=list(in_hand + [R1.TCP_X, 0, 0]), quat=R1.TCP_QUAT, size=[0.002],
             group="4")
        pad = dict(contype=gcls["contype"], conaffinity=gcls["conaffinity"], condim="4", priority="2",
                   friction=cfg.finger_friction, solref=cfg.solref, solimp=cfg.solimp, group="3")
        for fside, sign, jsrc in (("left", 1.0, 2), ("right", -1.0, 1)):
            fb = bodies[f"{side}_dex1_finger_link_{jsrc}"]
            j = fb.find("joint")
            jname = j.get("name")
            j.attrib.clear()
            j.attrib.update(name=jname, type="slide", axis=f"0 {sign:g} 0", range=f"0 {R1.FINGER_RANGE}",
                            damping=f"{cfg.finger_damping}", armature="0.1", solreflimit="0.005 1",
                            solimplimit="0.99 0.9999 0.001")
            o = R1._vec(fb.get("pos"))
            x0, x1 = R1.PAD_X
            _add(fb, "geom", name=f"{pre}{fside}_pad", type="box", size=[(x1 - x0) / 2, R1.PAD_THICKNESS / 2,
                                                                         R1.PAD_HALF_Z],
                 pos=[(x0 + x1) / 2 - o[0], sign * R1.PAD_THICKNESS / 2 - o[1], -o[2]], **pad)
            bx0, by0, by1, bhz = R1.FINGER_BODY
            _add(fb, "geom", name=f"{pre}{fside}_finger_c", type="box", size=[(x1 - bx0) / 2, (by1 - by0) / 2, bhz],
                 pos=[(x1 + bx0) / 2 - o[0], sign * (by0 + by1) / 2 - o[1], -o[2]], **gcls, group="3")
        fx = _add(tendon, "fixed", name=f"{pre}split")
        _add(fx, "joint", joint=f"{pre}finger_joint1", coef="0.5"); _add(fx, "joint", joint=f"{pre}finger_joint2",
                                                                         coef="0.5")
        _add(equality, "joint", joint1=f"{pre}finger_joint1", joint2=f"{pre}finger_joint2", solimp="0.95 0.99 0.001",
             solref="0.005 1")
        _add(contact, "exclude", body1=f"{side}_dex1_finger_link_2", body2=f"{side}_dex1_finger_link_1")
        for k in (0, 1):     # the waist is the shoulder pitch link's parent, not the roll link's: exclude both
            _add(contact, "exclude", body1="waist_yaw_link", body2=R1.arm_bodies(side)[k])
    for b in base.iter("body"):
        b.set("name", body_names.get(b.get("name"), b.get("name")))
    # exclusions reference bodies by their final names
    for e in contact:
        for k in ("body1", "body2"):
            e.set(k, body_names.get(e.get(k), e.get(k)))
    # actuators: the policy chain (+ its gripper) first, then the other arm (+ its gripper)
    actuator = ET.Element("actuator")
    jr = {j.get("name"): j.get("range") for j in base.iter("joint")}
    arm_kp, arm_kd = KP[2:], KD[2:]
    for i in range(ARM_DOF):
        _add(actuator, "general", name=f"actuator{i + 1}", joint=f"joint{i + 1}", gainprm=f"{KP[i]}",
             biasprm=f"0 {-KP[i]} {-KD[i]}", forcerange=f"{-TORQUE_LIMIT[i]} {TORQUE_LIMIT[i]}",
             ctrlrange=jr[f"joint{i + 1}"], biastype="affine")
    for pre, side in (("", act), (_prefix(oth), oth)):
        if pre:
            for i in range(7):
                _add(actuator, "general", name=f"{pre}actuator{i + 3}", joint=f"{pre}joint{i + 3}",
                     gainprm=f"{arm_kp[i]}", biasprm=f"0 {-arm_kp[i]} {-arm_kd[i]}",
                     forcerange=f"{-R1.TORQUE_LIMIT[i]} {R1.TORQUE_LIMIT[i]}", ctrlrange=jr[f"{pre}joint{i + 3}"],
                     biastype="affine")
        _add(actuator, "general", name=f"{pre}actuator{ARM_DOF + 1}", tendon=f"{pre}split",
             ctrlrange=f"-0.01 {R1.FINGER_OPEN}", gainprm=f"{cfg.gripper_kp}",
             biasprm=f"0 {-cfg.gripper_kp} {-cfg.gripper_kv}", forcerange=f"{-cfg.gripper_force} {cfg.gripper_force}",
             biastype="affine")
    return assets, base, tendon, equality, actuator, contact


def waist_range(side: str | None) -> tuple:
    """Waist range of the working arm `side` (None: the full joint range)."""
    if side is None:
        return (-WAIST_LIMIT, WAIST_LIMIT)
    return (-WAIST_BACK, WAIST_LIMIT) if side == "right" else (-WAIST_LIMIT, WAIST_BACK)


def build_xml(task_name: str, cfg: PhysicsConfig | None = None, visual: bool = False, view: str = "right",
              reset_view: bool = False) -> str:
    """The original task scene of `task_name` (suffix "@L" ignored: both arms share the scene) with the Franka
    replaced by the R1D, in the given view (see the module docstring). reset_view: the waist joint range is the
    working arm's (`waist_range`), as the reset generator must see it; the environment model has the full range."""
    from assembly_policy.sim.scene import task_physics
    task = base_task(task_name)
    cfg_task = task_physics(task, cfg or PhysicsConfig())
    root = ET.fromstring(_franka_build_xml(task, cfg, visual))
    root.set("model", f"assemblenist_r1d_{task}")
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='link0']"))
    for m in list(asset.findall("mesh")):          # Franka meshes are file meshes; task meshes carry vertices
        if m.get("file") is not None:
            asset.remove(m)
    for tag in ("tendon", "equality", "actuator", "contact"):
        e = root.find(tag)
        if e is not None:
            root.remove(e)
    assets, base, tendon, equality, actuator, contact = _robot_elements(cfg_task, visual, view,
                                                                         waist_range(view if reset_view else None))
    for a in assets:
        asset.append(a)
    world.insert(0, base)
    for e in (tendon, equality, actuator, contact):
        root.append(e)
    return ET.tostring(root, encoding="unicode")


def build_xml_reset(side: str):
    """build_xml(task, pcfg=None, visual=False) of the reset generator for the working arm `side`."""
    def fn(task_name: str, cfg: PhysicsConfig | None = None, visual: bool = False) -> str:
        return build_xml(task_name, cfg, visual, view=side, reset_view=True)
    return fn


# ------------------------------------------------------------------------------------------------ IK (resets)
def make_r1d_ik(home, side="right", iters_extra=80):
    """solve_ik with the original signature for the 9-joint chain: damped least squares with an active set at the
    joint limits (a joint at a limit whose step points outward is frozen and the step re-solved: plain clamping
    stalls there, r1d_nist/ik.py) and a null-space pull toward `home`. Seeds: q_init, home at three lift heights x
    three waist angles, then `restarts` uniform random seeds; the first seed gets `iters`, the others `iters_extra`,
    and a seed is abandoned once its error stalls."""
    home = np.asarray(home, float)
    s = 1.0 if side == "right" else -1.0
    seeds0 = [np.r_[lift_q(sh), s * w, home[2:]] for sh in (0.40, 0.30, 0.48) for w in (0.0, 0.35, -0.25)]

    def dls(m, d, idx, q, p_t, R_t, iters, tol_pos, tol_rot, damping, null_gain, stall=20):
        lo, hi = idx.jnt_range[:, 0], idx.jnt_range[:, 1]
        n = len(q)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        best, best_it, err = np.inf, 0, np.inf
        for it in range(iters):
            d.qpos[idx.arm_qpos] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e_p = p_t - d.site_xpos[idx.tcp_site]
            R = d.site_xmat[idx.tcp_site].reshape(3, 3)
            e_r = np.zeros(3); mujoco.mju_quat2Vel(e_r, mat_to_quat((R_t @ R.T)[None])[0], 1.0)
            if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
                return q, True, 0.0
            err = np.linalg.norm(e_p) + 0.05 * np.linalg.norm(e_r)
            if err < 0.99 * best:
                best, best_it = err, it
            elif it - best_it >= stall:
                break
            mujoco.mj_jacSite(m, d, jp, jr, idx.tcp_site)
            J0 = np.vstack([jp[:, idx.arm_dof], jr[:, idx.arm_dof]])
            e = np.r_[e_p, e_r]
            free = np.ones(n, bool)
            for _ in range(3):
                J = J0 * free
                A = J @ J.T + damping * np.eye(6)
                dq = J.T @ np.linalg.solve(A, e)
                dq += ((np.eye(n) - J.T @ np.linalg.solve(A, J)) @ (null_gain * (home - q))) * free
                out = ((q <= lo + 2e-3) & (dq < 0)) | ((q >= hi - 2e-3) & (dq > 0))
                if not (out & free).any():
                    break
                free &= ~out
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 1e-3, hi - 1e-3)
        return q, False, err

    def solve_ik(m, d, idx, target_pos, target_quat, q_init=None, iters=200, tol_pos=5e-4, tol_rot=5e-3,
                 damping=1e-3, null_gain=0.05, rng=None, restarts=4):
        """(q_arm, success) as the original solve_ik; d.qpos arm entries are left at q_arm."""
        rng = rng or np.random.default_rng(0)
        lo, hi = idx.jnt_range[:, 0], idx.jnt_range[:, 1]
        R_t = quat_to_mat(target_quat)
        seeds = ([] if q_init is None else [np.asarray(q_init, float)]) + seeds0
        seeds += [rng.uniform(lo + 0.05, hi - 0.05) for _ in range(restarts)]
        best = (None, np.inf)
        for k, q0 in enumerate(seeds):
            q, ok, err = dls(m, d, idx, np.clip(q0, lo + 1e-3, hi - 1e-3), target_pos, R_t,
                             iters if k == 0 else min(iters, iters_extra), tol_pos, tol_rot, damping, null_gain)
            if ok:
                d.qpos[idx.arm_qpos] = q
                return q, True
            if err < best[1]:
                best = (q, err)
        d.qpos[idx.arm_qpos] = best[0]
        return best[0], False

    return solve_ik


# ------------------------------------------------------------------------------------------------ tools
def servo_gains(omega=OMEGA, zeta=ZETA, lift_omega=LIFT_OMEGA):
    """(kp, kd) of the 9 chain joints from the diagonal joint-space inertia at HOME_Q (right view, the left arm at
    its HOLD pose; the lift at lift_omega): how KP / KD are computed."""
    m = mujoco.MjModel.from_xml_string(build_xml("P16")); d = mujoco.MjData(m)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    d.qpos[[m.jnt_qposadr[jid(f"joint{i + 1}")] for i in range(ARM_DOF)]] = home_q("right")
    d.qpos[[m.jnt_qposadr[jid(f"l_joint{i + 3}")] for i in range(7)]] = hold_q("left")
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
    Mi = np.diag(M)[[m.jnt_dofadr[jid(f"joint{i + 1}")] for i in range(ARM_DOF)]]
    w = np.r_[lift_omega, np.full(ARM_DOF - 1, omega)]
    return Mi * w ** 2, 2 * zeta * Mi * w


def postures():
    """IK of HOME_ARM / HOLD_ARM (right arm, right view, joint1 at SHOULDER_HOME, waist 0): see their comment."""
    from r1d_nist.ik import ArmIK, down_R
    from r1d_nist.robot import Placement, build_xml as one_arm_xml
    pl = R1.Placement(fwd=FWD, lat=0.0, shoulder=SHOULDER_HOME)
    ik = ArmIK(mujoco.MjModel.from_xml_string(one_arm_xml("P16", pl)))
    rng = np.random.default_rng(0)
    out = []
    for p in ((0.45, -0.10, 0.15), (0.36, -0.24, SHOULDER_HOME - 0.10)):
        # gripper within 30 deg of straight down, any closing-axis yaw (15 deg steps): the collision-free solution
        # farthest from the joint limits (straight down only, the wrist ends at its limits)
        best = None
        for yd in range(0, 360, 15):
            for s in [R1.HOME_Q] + [rng.uniform(ik.lo, ik.hi) for _ in range(12)]:
                q, ok = ik.dls_tilt(np.clip(s, ik.lo, ik.hi), np.array(p),
                                    np.array([math.cos(math.radians(yd)), math.sin(math.radians(yd)), 0.0]),
                                    max_tilt=math.radians(30))
                if ok and not ik.collides(q) and (best is None or ik.margin(q) > ik.margin(best)):
                    best = q
        out.append(None if best is None else np.round(best, 4))
    return out
