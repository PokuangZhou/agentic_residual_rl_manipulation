"""Unitree R1D (wheeled dual-arm robot) with ONE active arm in the AssembleNIST peg scenes.

`build_xml(task, placement)` returns the original AssembleNIST scene of `task` (board, exact fixture, the other
board fixtures as convex-hull obstacles, free part: `assembly_policy.sim.scene.build_xml`) with the Franka replaced
by the R1D standing on the floor in front of a table. The active arm follows the conventions the rest of the code
relies on (see mjlab_nist/nist_mjlab/robots/rebot.py):

  joints   joint1..joint7 (right arm: shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw),
           finger_joint1 / finger_joint2 (opening of the left / right Dex1 finger, metres, >= 0)
  bodies   hand (right_wrist_yaw_link; children right_dex1_base_link, right_dex1_camera_link), left_finger,
           right_finger (children of the Dex1 base)
  site     tcp: on the gripper axis 10 mm behind the fingertips; z = approach (palm -> fingertips), y = finger
           closing axis (the left finger opens along +y)
  control  ctrl[0:7] joint-position targets (implicit PD servos, torque-limited), ctrl[7] target opening per
           finger of the tendon-coupled gripper (the original Franka gripper servo)

Source: assets/r1d_description/r1d.urdf (unitree_ros, BSD-3), compiled by MuJoCo's URDF importer (fusestatic off);
kinematics, joint ranges, inertials and meshes taken verbatim. Local choices:
  * one active arm: every other joint is locked at a fixed value and baked into its body's pose (no DoF): the
    wheels and casters, the two lift stages (half the lift each; the lift sets the shoulder height above the
    table), the waist (Placement.waist_yaw, default 0), the head (looking down at the board) and the other arm
    (PARK_LEFT / PARK_RIGHT, hanging beside the body, behind the shoulder); Placement.side picks the active arm
    (default right; the left arm is its mirror image);
  * placement (`Placement`): the board centre lies `fwd` ahead of the waist axis and `lat` to its left; the active
    shoulder axis lies `shoulder` above the table top; the table top (z = 0 of the task scene) is `table_height`
    above the floor. The robot base, lift and table edge follow; the task scene (world frame, board, fixtures,
    assembled poses) is unchanged;
  * table: the original infinite table plane becomes a 0.8 x 1.2 m box whose near edge is `edge_margin` in front
    of the board, plus a floor plane;
  * collision: arm links and the Dex1 housing are convex hulls of the URDF meshes (ARM / GRIP classes); the Dex1
    fingers are boxes (the finger meshes include the rack inside the housing, whose hull would fill the gap
    between the fingers), with thin pad boxes on the inner faces as the reBot / Franka pads; the static body
    (base, lift, torso, head, parked arm) is ENV for the arm and the part;
  * actuation (the URDF has none): PD gains from the joint-space inertia at HOME_Q (OMEGA, ZETA as the reBot),
    torque limits = URDF efforts, gravity compensation on the arm.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from assembly_policy.sim.scene import ARM, ENV, GRIP, PART, PhysicsConfig, _add
from assembly_policy.sim.scene import build_xml as _franka_build_xml

ROOT = Path(__file__).resolve().parents[1]
DESC = ROOT / "assets/r1d_description"
URDF = DESC / "r1d.urdf"

NAME = "r1d"
SIDE = "right"                       # the default active arm (Placement.side)
ARM_DOF = 7


def arm_joints(side: str) -> tuple:
    return tuple(f"{side}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                               "wrist_roll", "wrist_pitch", "wrist_yaw"))


def arm_bodies(side: str) -> tuple:
    return tuple(f"{side}_{n}" for n in ("shoulder_pitch_Link", "shoulder_roll_link", "shoulder_yaw_link",
                                         "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link"))


ARM_JOINTS, ARM_BODIES = arm_joints(SIDE), arm_bodies(SIDE)
# the left arm is the right arm mirrored in the xz plane: joints about y (shoulder pitch, elbow, wrist pitch) keep
# their sign, joints about x or z flip it (the URDF limits are mirrored the same way)
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
# geometry of the URDF at zero joint values (base_link frame), measured from the model
FLOOR_BELOW_BASE = 0.155             # wheel / caster bottoms below the base_link origin
WAIST_XY = (0.05922, 0.0)            # waist yaw axis (lift mount + stage offsets)
SHOULDER_Y = -0.085688               # right shoulder pitch axis, lateral offset from the waist axis
SHOULDER_ABOVE_FLOOR_L0 = 0.51249    # right shoulder pitch axis above the floor at zero lift
LIFT_MAX = 0.85                      # two stages of 0.425 m
BASE_FRONT = 0.227                   # front of the wheeled base (x, base frame), 0.168 m ahead of the waist axis

# Dex1 gripper (the URDF finger joint value is the opening per finger: the pad faces are q from the gripper axis)
DEX1_IN_HAND = np.array([0.0485, 0.003, 0.02])      # right_dex1_base_joint origin in the wrist yaw link
DEX1_IN_HAND_LEFT = np.array([0.0485, -0.003, 0.02])
FINGER_TIP_X = 0.1433                # fingertip end along the approach axis (Dex1 base frame)
TCP_X = FINGER_TIP_X - 0.010         # TCP 10 mm behind the fingertips (as the reBot / Franka TCPs)
FINGER_RANGE = 0.041                 # URDF travel per finger
FINGER_OPEN = 0.04                   # "open" command per finger (the original's)
PAD_OFFSET = 0.0                     # the pad faces meet on the gripper axis at zero opening
PAD_THICKNESS = 0.002
PAD_X = (0.100, FINGER_TIP_X)        # flat inner face (Dex1 base frame), ray-cast on the finger meshes
PAD_HALF_Z = 0.008
FINGER_BODY = (0.070, 0.004, 0.015, 0.011)          # box behind the pad: x0, y0 (behind the face), y1, half z

TORQUE_LIMIT = (60.0, 60.0, 33.0, 33.0, 33.0, 10.0, 10.0)      # URDF efforts
VELOCITY_LIMIT = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)  # the original Franka limits (safety)
JOINT_DAMPING, JOINT_ARMATURE = 0.8, 0.01            # the reBot defaults
OMEGA, ZETA = 20.0, 1.0

# locked joints
PARK_LEFT = {"left_shoulder_pitch_joint": 0.35, "left_shoulder_roll_joint": 0.25, "left_shoulder_yaw_joint": 0.0,
             "left_elbow_joint": 1.45, "left_wrist_roll_joint": 0.0, "left_wrist_pitch_joint": 0.0,
             "left_wrist_yaw_joint": 0.0}
PARK_RIGHT = {k.replace("left_", "right_"): v * m for (k, v), m in zip(PARK_LEFT.items(), MIRROR)}
HEAD = {"head_pitch_joint": 0.55, "head_yaw_joint": 0.0}

# right arm posture (IK seed and null-space target): the joint-wise median of random collision-free configurations
# with the gripper within 14 deg of straight down and the TCP 0-0.2 m above the board area (Placement() default)
HOME_Q = np.array([-1.00, -1.03, -0.04, 0.87, 0.14, -0.06, 1.22])


def home_q(side: str = SIDE) -> np.ndarray:
    return HOME_Q.copy() if side == "right" else HOME_Q * MIRROR


@dataclass(frozen=True)
class Placement:
    fwd: float = 0.45                # board centre ahead of the waist axis (m)
    lat: float = -0.15               # board centre left of the waist axis (m); the right arm works at lat < 0
    shoulder: float = 0.35           # active shoulder pitch axis above the table top (m)
    table_height: float = 0.75       # table top above the floor (m)
    edge_margin: float = 0.03        # table near edge in front of the board's near edge (m)
    side: str = SIDE                 # the active arm; the other one is parked
    waist_yaw: float = 0.0           # waist yaw (rad, + turns the torso to the robot's left)

    @property
    def lift(self) -> float:
        return self.table_height + self.shoulder - SHOULDER_ABOVE_FLOOR_L0

    @property
    def base_pos(self):
        """base_link origin in the task (world) frame; the board centre is at (0.5, 0)."""
        return (0.5 - self.fwd - WAIST_XY[0], -self.lat, -self.table_height + FLOOR_BELOW_BASE)

    @property
    def table_edge_x(self) -> float:
        return 0.5 - 0.192 - self.edge_margin

    def check(self):
        if not 0.0 <= self.lift <= LIFT_MAX:
            raise ValueError(f"{self}: lift {self.lift:.3f} m outside [0, {LIFT_MAX}] (table {self.table_height} m)")


# ------------------------------------------------------------------------------------------------- MJCF helpers
def _vec(s, n=3, default=0.0):
    return np.array(s.split(), float) if s else np.full(n, default)


def _quat_mul(a, b):
    import mujoco
    r = np.empty(4); mujoco.mju_mulQuat(r, np.asarray(a, float), np.asarray(b, float)); return r


def _quat_mat(q):
    import mujoco
    R = np.empty(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def _axis_quat(axis, angle):
    import mujoco
    q = np.empty(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), float(angle)); return q


def _fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def _bake(body: ET.Element, q: float):
    """Remove the body's (single) joint, moving the body to joint value q."""
    j = body.find("joint")
    axis, jp = _vec(j.get("axis"), default=0.0), _vec(j.get("pos"))
    pos, quat = _vec(body.get("pos")), _vec(body.get("quat"), 4) if body.get("quat") else np.array([1.0, 0, 0, 0])
    R = _quat_mat(quat)
    if j.get("type") == "slide":
        pos = pos + R @ (axis * q)
    else:
        dq = _axis_quat(axis, q)
        pos = pos + R @ (jp - _quat_mat(dq) @ jp)
        quat = _quat_mul(quat, dq)
    body.set("pos", _fmt(pos)); body.set("quat", _fmt(quat))
    body.remove(j)


def _quat_from_mat(R) -> list[float]:
    import mujoco
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return list(q)


# TCP frame in the hand body: z_tcp = +x (approach), y_tcp = +y (closing axis, left finger), x_tcp = y x z = -z
TCP_QUAT = _quat_from_mat(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))


def source_mjcf() -> ET.Element:
    """The URDF as MuJoCo compiles it, mesh files absolute. Fixed links stay bodies (fusestatic off: the exported
    XML of a fused spec loses the fixed-joint offsets, e.g. the lift mount)."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.fusestatic = False
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    for m in root.find("asset").findall("mesh"):
        m.set("file", str(DESC / m.get("file")))
    return root


def _robot_elements(cfg: PhysicsConfig, visual: bool, pl: Placement):
    """(asset elements, base body element, tendon, equality, actuator, contact) of the R1D for one scene."""
    pl.check()
    src = source_mjcf()
    world = src.find("worldbody")
    base = ET.Element("body", name="r1d_base", pos=_fmt(pl.base_pos))
    for el in list(world):
        base.append(el)
    bodies = {b.get("name"): b for b in base.iter("body")}
    # lock every joint but the active arm and its fingers
    side = pl.side
    joints, arm_b = arm_joints(side), arm_bodies(side)
    park = PARK_LEFT if side == "right" else PARK_RIGHT
    locked = dict(park, **HEAD, waist_yaw_joint=pl.waist_yaw, lift_stage1_joint=pl.lift / 2,
                  lift_stage2_joint=pl.lift / 2)
    finger_src = {f"{side}_dex1_finger_joint_2": "finger_joint1", f"{side}_dex1_finger_joint_1": "finger_joint2"}
    for name, b in bodies.items():
        j = b.find("joint")
        if j is None:
            continue
        jn = j.get("name")
        if jn in joints or jn in finger_src:
            continue
        _bake(b, locked.get(jn, 0.0))
    # rename the active chain
    rename = {f"{side}_wrist_yaw_link": "hand", f"{side}_dex1_finger_link_2": "left_finger",
              f"{side}_dex1_finger_link_1": "right_finger"}
    for b in base.iter("body"):
        j = b.find("joint")
        if j is not None and j.get("name") in joints:
            k = joints.index(j.get("name"))
            j.set("name", f"joint{k + 1}")
            j.set("damping", f"{JOINT_DAMPING}"); j.set("armature", f"{JOINT_ARMATURE}")
            j.attrib.pop("actuatorfrcrange", None)
            b.set("gravcomp", "1")
        b.set("name", rename.get(b.get("name"), b.get("name")))
    bodies = {b.get("name"): b for b in base.iter("body")}
    grip_names = {f"{side}_dex1_base_link", f"{side}_dex1_camera_link"}
    arm_names = set(arm_b[:-1]) | {"hand"} | grip_names
    # geoms: static body -> ENV, arm -> ARM, Dex1 housing / camera (hand) -> GRIP; meshes are convex hulls
    assets, used = [], set()
    arm_geom = dict(contype=str(ARM), conaffinity=str(ENV | PART), condim="3", friction=cfg.env_friction)
    grip_geom = dict(contype=str(GRIP), conaffinity=str(ENV | PART), condim="3", friction=cfg.env_friction)
    env_geom = dict(contype=str(ENV), conaffinity=str(ARM | GRIP | PART), condim="3", friction=cfg.env_friction)
    for b in [base] + list(base.iter("body"))[1:]:
        bname = b.get("name")
        for g in list(b.findall("geom")):
            mesh = g.get("mesh")
            if bname in ("left_finger", "right_finger"):
                b.remove(g)                       # boxes below (visual copy if visual)
                if visual:
                    _add(b, "geom", type="mesh", mesh="r1d_" + mesh, rgba=g.get("rgba"), contype="0",
                         conaffinity="0", group="2", density="0")
                    used.add(mesh)
                continue
            cls = (grip_geom if bname in grip_names else arm_geom) if bname in arm_names else env_geom
            g.attrib.update(name=f"r1d_{bname}_{mesh}", mesh="r1d_" + mesh, group="3" if not visual else "0", **cls)
            used.add(mesh)
    for m in src.find("asset").findall("mesh"):
        if m.get("name") in used:
            assets.append(ET.Element("mesh", name="r1d_" + m.get("name"), file=m.get("file"), maxhullvert="48"))
    # TCP
    hand = bodies["hand"]
    _add(hand, "site", name="tcp", pos=list((DEX1_IN_HAND if side == "right" else DEX1_IN_HAND_LEFT) + [TCP_X, 0, 0]), quat=TCP_QUAT, size=[0.002], group="4")
    # fingers: slide joints (opening >= 0), pad + body boxes in the finger frame
    pad = dict(contype=str(GRIP), conaffinity=str(ENV | PART), condim="4", priority="2", friction=cfg.finger_friction,
               solref=cfg.solref, solimp=cfg.solimp, group="3")
    for side, sign in (("left", 1.0), ("right", -1.0)):
        fb = bodies[f"{side}_finger"]
        j = fb.find("joint")
        jname = "finger_joint1" if side == "left" else "finger_joint2"
        j.attrib.clear()
        j.attrib.update(name=jname, type="slide", axis=f"0 {sign:g} 0", range=f"0 {FINGER_RANGE}",
                        damping=f"{cfg.finger_damping}", armature="0.1", solreflimit="0.005 1",
                        solimplimit="0.99 0.9999 0.001")
        o = _vec(fb.get("pos"))            # finger frame in the Dex1 base frame at zero opening (URDF joint origin)
        x0, x1 = PAD_X
        _add(fb, "geom", name=f"{side}_pad", type="box", size=[(x1 - x0) / 2, PAD_THICKNESS / 2, PAD_HALF_Z],
             pos=[(x0 + x1) / 2 - o[0], sign * PAD_THICKNESS / 2 - o[1], -o[2]], **pad)
        bx0, by0, by1, bhz = FINGER_BODY
        _add(fb, "geom", name=f"{side}_finger_c", type="box", size=[(x1 - bx0) / 2, (by1 - by0) / 2, bhz],
             pos=[(x1 + bx0) / 2 - o[0], sign * (by0 + by1) / 2 - o[1], -o[2]], **grip_geom, group="3")
    tendon = ET.Element("tendon")
    fx = _add(tendon, "fixed", name="split")
    _add(fx, "joint", joint="finger_joint1", coef="0.5"); _add(fx, "joint", joint="finger_joint2", coef="0.5")
    equality = ET.Element("equality")
    _add(equality, "joint", joint1="finger_joint1", joint2="finger_joint2", solimp="0.95 0.99 0.001", solref="0.005 1")
    actuator = ET.Element("actuator")
    kp, kd = ARM_KP, ARM_KD
    for i in range(ARM_DOF):
        rng = next(b.find("joint").get("range") for b in base.iter("body")
                   if b.find("joint") is not None and b.find("joint").get("name") == f"joint{i + 1}")
        _add(actuator, "general", name=f"actuator{i + 1}", joint=f"joint{i + 1}", gainprm=f"{kp[i]}",
             biasprm=f"0 {-kp[i]} {-kd[i]}", forcerange=f"{-TORQUE_LIMIT[i]} {TORQUE_LIMIT[i]}", ctrlrange=rng,
             biastype="affine")
    _add(actuator, "general", name=f"actuator{ARM_DOF + 1}", tendon="split", ctrlrange=f"-0.01 {FINGER_OPEN}",
         gainprm=f"{cfg.gripper_kp}", biasprm=f"0 {-cfg.gripper_kp} {-cfg.gripper_kv}",
         forcerange=f"{-cfg.gripper_force} {cfg.gripper_force}", biastype="affine")
    contact = ET.Element("contact")
    _add(contact, "exclude", body1="left_finger", body2="right_finger")
    # the waist is welded to the world after locking, so MuJoCo's parent-child filter no longer applies to it
    _add(contact, "exclude", body1="waist_yaw_link", body2=arm_b[0])
    _add(contact, "exclude", body1="waist_yaw_link", body2=arm_b[1])
    return assets, base, tendon, equality, actuator, contact


# PD gains from the joint-space inertia at HOME_Q (servo_gains(): OMEGA 20 rad/s, ZETA 1, diagonal with armature)
ARM_KP = (85.7, 97.8, 19.3, 29.2, 6.19, 4.58, 6.39)
ARM_KD = (8.57, 9.78, 1.93, 2.92, 0.619, 0.458, 0.639)
# per-joint action scales: a held action moves every joint at 0.59 rad/s per unit (the reBot / Franka rule)
ACTION_SCALE_JOINTS = (0.065, 0.064, 0.084, 0.075, 0.135, 0.162, 0.133)


def build_xml(task_name: str, placement: Placement = Placement(), cfg: PhysicsConfig | None = None,
              visual: bool = False, table_size=(0.8, 1.2)) -> str:
    """The original task scene of `task_name` with the Franka replaced by the R1D (see the module docstring)."""
    from assembly_policy.sim.scene import task_physics
    cfg_task = task_physics(task_name, cfg or PhysicsConfig())
    root = ET.fromstring(_franka_build_xml(task_name, cfg, visual))
    root.set("model", f"assemblenist_r1d_{task_name}")
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='link0']"))
    for m in list(asset.findall("mesh")):          # Franka meshes are file meshes; task meshes carry vertices
        if m.get("file") is not None:
            asset.remove(m)
    for tag in ("tendon", "equality", "actuator", "contact"):
        e = root.find(tag)
        if e is not None:
            root.remove(e)
    # finite table (top at z = 0) and a floor
    table = world.find("geom[@name='table']")
    x0, (lx, ly) = placement.table_edge_x, table_size
    table.attrib.update(type="box", size=_fmt([lx / 2, ly / 2, 0.02]), pos=_fmt([x0 + lx / 2, 0.0, -0.02]))
    floor = ET.Element("geom", name="floor", type="plane", size="3 3 0.1", pos=_fmt([0, 0, -placement.table_height]),
                       contype=str(ENV), conaffinity=str(ARM | GRIP | PART), rgba="0.55 0.55 0.57 1")
    world.insert(list(world).index(table) + 1, floor)
    assets, base, tendon, equality, actuator, contact = _robot_elements(cfg_task, visual, placement)
    for a in assets:
        asset.append(a)
    world.insert(0, base)
    for e in (tendon, equality, actuator, contact):
        root.append(e)
    return ET.tostring(root, encoding="unicode")


def servo_gains(omega=OMEGA, zeta=ZETA, q=HOME_Q, placement: Placement = Placement()):
    """(kp, kd) per arm joint from the diagonal joint-space inertia at q (how ARM_KP / ARM_KD are computed)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(build_xml("P16", placement)); d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")] for i in range(ARM_DOF)]
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")] for i in range(ARM_DOF)]
    d.qpos[adr] = q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    Mi = np.diag(M)[dof]
    return Mi * omega ** 2, 2 * zeta * Mi * omega
