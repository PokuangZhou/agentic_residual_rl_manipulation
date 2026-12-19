"""reBot Arm B601-DM (Seeed reBot-DevArm, 6 DoF + parallel gripper) in the AssembleNIST task scenes.

`build_xml(task)` returns the original AssembleNIST scene of `task` (table, board, exact fixture, the other board
fixtures as convex-hull obstacles, free part: `assembly_policy.sim.scene.build_xml`, unchanged) with the Franka
replaced by the reBot. The robot follows the conventions the rest of the code relies on:

  joints   joint1..joint6 (arm), finger_joint1 / finger_joint2 (opening of the left / right finger, metres, >= 0)
  bodies   link1..link6, hand (the gripper body, `end_link` of the reBot model), left_finger, right_finger
  site     tcp: between the finger pads; z = approach (palm -> fingertips), y = finger closing axis (left finger
           moves along +y), as the Franka TCP of the original
  control  ctrl[0:6] joint-position targets (implicit PD servos, torque-limited), ctrl[6] target opening per
           finger of the tendon-coupled gripper (35 N per finger, as the original Franka gripper)

Source model: `Rebot_Arm_description/DM/mjcf/rebotarm_b601_colored.xml` (kinematics, joint ranges, inertials and
visual meshes taken verbatim). Changes for the assembly tasks, all local choices:
  * placement: the reBot base stands on the table at BASE_POS, closer to the board than the Franka base (the
    reBot reaches 767 mm, the Franka 855 mm, and the board was laid out for the Franka); the task scene itself
    (world frame, board, fixtures, assembled poses) is unchanged;
  * collision: the source model has collision geometry only on the gripper. Arm links get the convex hulls of
    the reBot collision meshes; the fingers get the convex hulls of their segments, recessed 1 mm, plus thin box
    pads on the flat inner faces (as the Franka pads of the original: primitive box contacts hold box pegs
    stably in MuJoCo Warp, see mujoco_cfg in nist_mjlab/scene.py);
  * actuation (the source model has no actuators): PD gains from the joint-space inertia at HOME_Q
    (natural frequency OMEGA, damping ratio ZETA), torque limits from the URDF (DM4340P 27 Nm on joints 1-3,
    DM4310 7 Nm on joints 4-6), gravity compensation on the arm (as the original Franka model);
  * gripper: the two slide joints are coupled by a tendon and an equality (the real gripper is one motor with a
    crossed rack), with the original gripper servo (kp, kv, 70 N tendon force), finger damping and stiff travel
    limits; the travel is the real 50 mm per finger, the "open" command stays the original 40 mm;
  * the source `tcp` site (105 mm behind the fingertips, inside the palm) is replaced by a TCP between the pads;
  * visual model only: the source materials carry no colour (the vendor loader takes the RGBA from the URDF), so
    each gets the colour of the URDF material of the same name (`_urdf_palette`).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from assembly_policy.sim.scene import ARM, ENV, GRIP, PART, PhysicsConfig, _add
from assembly_policy.sim.scene import build_xml as _franka_build_xml

REBOT_ROOT = Path(__file__).resolve().parents[3] / "thirdparty/reBot-DevArm/Rebot_Arm_description/DM"
SOURCE_XML = REBOT_ROOT / "mjcf/rebotarm_b601_colored.xml"
SOURCE_URDF = REBOT_ROOT / "urdf/ReBot_Arm_DM.urdf"
MESH_DIR = REBOT_ROOT / "meshes"

NAME = "rebot"
ARM_DOF = 6
BASE_POS = (0.24, 0.0, 0.0)          # robot base on the table, in the world (board) frame (reachability study)
# TCP between the finger pads, on the gripper axis, 10 mm behind the fingertip end (the Franka TCP of the original
# sits 9 mm behind its fingertips); the gripper body's x axis points from the palm to the fingertips
TCP_X = -0.010
FINGER_RANGE = 0.05                  # real travel per finger
FINGER_OPEN = 0.04                   # "open" command per finger (the original's)
PAD_OFFSET = 0.0                     # the pad faces meet on the gripper axis at zero opening
PAD_THICKNESS = 0.002
HULL_RECESS = 0.001                  # finger segment hulls sit this far behind the pad faces
MAXHULLVERT = 48                     # cap on collision hull vertices (MuJoCo Warp sizes CCD scratch by polygon size)

# TCP 0.15 m above the board centre (0.45, 0), gripper pointing down (the Franka home of the original is 0.41 m
# high; straight-down poses of the reBot end near 0.20 m, where joint 4 reaches its 1.57 rad limit)
HOME_Q = np.array([0.0, -1.36, -1.15, 1.37, 0.0, 0.0])
TORQUE_LIMIT = (27.0, 27.0, 27.0, 7.0, 7.0, 7.0)          # URDF effort limits (DM4340P / DM4310 peak torque)
# safety limit on joint speed: the original Franka limits; both are below 70 % of the DM motor no-load speeds
# (URDF "velocity" 50 / 200 rpm = 5.2 / 20.9 rad/s; the reBot performance notes recommend < 70 % of max speed)
VELOCITY_LIMIT = (2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
JOINT_DAMPING, JOINT_ARMATURE = 0.8, 0.01                  # source model joint defaults
# implicit PD servos: natural frequency OMEGA and damping ratio ZETA for the joint-space inertia at HOME_Q (diagonal,
# with armature; `servo_gains`). The Franka servos of the original run at 17-24 rad/s, damping ratio 0.7-1.0, on the
# big joints.
OMEGA, ZETA = 20.0, 1.0
# per-joint action scales (target = q + scale * a): a held action moves a joint at kp * scale / (kd + damping); the
# original scales give every Franka joint 0.53-0.71 rad/s (median 0.59) per unit action, and these give every reBot
# joint 0.59 rad/s (the TCP moves ~30 % slower: shorter links)
ACTION_SCALE_JOINTS = (0.07, 0.065, 0.065, 0.085, 0.12, 0.17)
ARM_KP = (48.1, 98.9, 75.5, 17.9, 7.95, 4.21)
ARM_KD = (4.81, 9.89, 7.55, 1.79, 0.795, 0.421)

_ARM_BODIES = ("link1", "link2", "link3", "link4", "link5", "link6")
_LINK_COLLISION = {"link1": "link1.STL", "link2": "link2.STL", "link3": "link3.STL", "link4": "link4.STL",
                   "link5": "link5.STL", "link6": "link6.STL"}
# finger segments: (source mesh, pad box (x0, x1, half-height z)) in the finger body frame at zero opening
_FINGER_SEGMENTS = (("front", "mujoco_collision/{side}_finger_front.stl", (-0.0300, 0.0, 0.0105)),
                    ("mid", "mujoco_collision/{side}_finger_mid.stl", (-0.0490, -0.0300, 0.0165)),
                    ("rear", "mujoco_collision/{side}_finger_rear.stl", (-0.0648, -0.0490, 0.0196)))
_FINGER_BOXES = ("shared/colored_{side}_finger_carriage_grey.stl", "shared/colored_{side}_finger_travel_stop_yellow.stl")


def _quat_from_mat(R) -> list[float]:
    import mujoco
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return list(q)


# TCP frame in the gripper body: z_tcp = +x (approach), y_tcp = +y (closing axis, left finger), x_tcp = y x z = -z
TCP_QUAT = _quat_from_mat(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))


def _mesh_bounds(path: Path):
    import mujoco
    spec = mujoco.MjSpec()
    spec.add_mesh(name="m", file=str(path))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
    m = spec.compile()
    # compiled vertices are centred on the mesh's inertial frame; the geom pose maps them back to the file frame
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[0])
    v = m.mesh_vert[:m.mesh_vertnum[0]] @ R.reshape(3, 3).T + m.geom_pos[0]
    return v.min(0), v.max(0)


def _urdf_palette() -> dict[str, str]:
    """URDF material name -> "r g b a" (the colours the vendor applies to the MJCF materials `<name>_mat`)."""
    return {m.get("name"): c.get("rgba") for m in ET.parse(SOURCE_URDF).getroot().findall("material")
            if (c := m.find("color")) is not None}


def _robot_elements(cfg: PhysicsConfig, visual: bool, base_pos=BASE_POS):
    """(asset elements, base body element, tendon, equality, actuator, contact) of the reBot for one scene."""
    src = ET.parse(SOURCE_XML).getroot()
    assets: list[ET.Element] = []
    used_mat: set[str] = set()
    base = src.find(".//body[@name='base_link']")
    base = ET.fromstring(ET.tostring(base))                     # detached copy
    base.set("name", "rebot_base")
    base.set("pos", " ".join(f"{x:g}" for x in base_pos))
    rename = {"end_link": "hand", "finger_left_link": "left_finger", "finger_right_link": "right_finger"}
    for body in base.iter("body"):
        name = body.get("name")
        body.set("name", rename.get(name, name))
        j = body.find("joint")
        if j is not None and j.get("type") == "hinge":
            j.set("damping", f"{JOINT_DAMPING}"); j.set("armature", f"{JOINT_ARMATURE}")
        for el in list(body):
            if el.tag == "site" or (el.tag == "geom" and not visual):
                body.remove(el)
            elif el.tag == "geom":
                if el.get("name", "").endswith("_collision"):
                    body.remove(el)
                else:                                           # visual mesh: no contact, no mass, group 2
                    el.attrib.update(contype="0", conaffinity="0", group="2", density="0")
                    el.attrib.pop("mass", None)
                    used_mat.add(el.get("material", ""))
                    el.set("mesh", "rv_" + el.get("mesh"))
    if visual:
        for m in src.find("asset").findall("mesh"):
            if any(g.get("mesh") == "rv_" + m.get("name") for g in base.iter("geom")):
                assets.append(ET.Element("mesh", name="rv_" + m.get("name"), file=str(MESH_DIR / m.get("file"))))
        palette = _urdf_palette()
        for mat in src.find("asset").findall("material"):
            if mat.get("name") in used_mat:
                e = ET.fromstring(ET.tostring(mat)); e.set("name", "rv_" + mat.get("name"))
                if not e.get("rgba") and (rgba := palette.get(mat.get("name").removesuffix("_mat"))):
                    e.set("rgba", rgba)
                assets.append(e)
        for g in base.iter("geom"):
            if g.get("material"):
                g.set("material", "rv_" + g.get("material"))
    bodies = {b.get("name"): b for b in base.iter("body")}

    def mesh(name, file):
        assets.append(ET.Element("mesh", name=name, file=str(MESH_DIR / file), maxhullvert=str(MAXHULLVERT)))
        return name

    arm_geom = dict(contype=str(ARM), conaffinity=str(ENV | PART), condim="3", friction=cfg.env_friction, group="3")
    grip_geom = dict(contype=str(GRIP), conaffinity=str(ENV | PART), condim="3", friction=cfg.env_friction, group="3")
    # base and arm links: convex hulls of the reBot collision meshes
    _add(base, "geom", name="rebot_base_c", type="mesh", mesh=mesh("rc_base_link", "collision/base_link.STL"), **arm_geom)
    for b in _ARM_BODIES:
        _add(bodies[b], "geom", name=f"{b}_c", type="mesh", mesh=mesh(f"rc_{b}", "collision/" + _LINK_COLLISION[b]),
             **arm_geom)
        bodies[b].set("gravcomp", "1")
    hand = bodies["hand"]
    hand.set("gravcomp", "1")
    _add(hand, "geom", name="palm_c", type="mesh", mesh=mesh("rc_palm", "collision/gripper_base.stl"), **grip_geom)
    _add(hand, "site", name="tcp", pos=[TCP_X, 0, 0], quat=TCP_QUAT, size=[0.002], group="4")
    pad = dict(contype=str(GRIP), conaffinity=str(ENV | PART), condim="4", priority="2", friction=cfg.finger_friction,
               solref=cfg.solref, solimp=cfg.solimp, group="3")
    for side, sign, jname in (("left", 1.0, "finger_joint1"), ("right", -1.0, "finger_joint2")):
        fb = bodies[f"{side}_finger"]
        j = fb.find("joint")
        j.attrib.clear()
        # opening coordinate >= 0 for both fingers: the right finger slides along -y
        j.attrib.update(name=jname, type="slide", axis=f"0 {sign:g} 0", range=f"0 {FINGER_RANGE}",
                        damping=f"{cfg.finger_damping}", armature="0.1", solreflimit="0.005 1",
                        solimplimit="0.99 0.9999 0.001")
        for seg, file, (x0, x1, hz) in _FINGER_SEGMENTS:
            _add(fb, "geom", name=f"{side}_{seg}_c", type="mesh", pos=[0, sign * HULL_RECESS, 0],
                 mesh=mesh(f"rc_{side}_{seg}", file.format(side=side)), **grip_geom)
            _add(fb, "geom", name=f"{side}_{seg}_pad", type="box", size=[(x1 - x0) / 2, PAD_THICKNESS / 2, hz],
                 pos=[(x0 + x1) / 2, sign * PAD_THICKNESS / 2, 0], **pad)
        for k, file in enumerate(_FINGER_BOXES):
            lo, hi = _mesh_bounds(MESH_DIR / file.format(side=side))
            _add(fb, "geom", name=f"{side}_box{k}_c", type="box", size=(hi - lo) / 2, pos=(hi + lo) / 2, **grip_geom)
    # gripper: tendon-coupled fingers, one position servo (the original Franka gripper servo)
    tendon = ET.Element("tendon")
    fx = _add(tendon, "fixed", name="split")
    _add(fx, "joint", joint="finger_joint1", coef="0.5"); _add(fx, "joint", joint="finger_joint2", coef="0.5")
    equality = ET.Element("equality")
    _add(equality, "joint", joint1="finger_joint1", joint2="finger_joint2", solimp="0.95 0.99 0.001", solref="0.005 1")
    actuator = ET.Element("actuator")
    for i in range(ARM_DOF):
        j = bodies[_ARM_BODIES[i]].find("joint")
        _add(actuator, "general", name=f"actuator{i + 1}", joint=f"joint{i + 1}", gainprm=f"{ARM_KP[i]}",
             biasprm=f"0 {-ARM_KP[i]} {-ARM_KD[i]}", forcerange=f"{-TORQUE_LIMIT[i]} {TORQUE_LIMIT[i]}",
             ctrlrange=j.get("range"), biastype="affine")
    _add(actuator, "general", name="actuator7", tendon="split", ctrlrange=f"-0.01 {FINGER_OPEN}",
         gainprm=f"{cfg.gripper_kp}", biasprm=f"0 {-cfg.gripper_kp} {-cfg.gripper_kv}",
         forcerange=f"{-cfg.gripper_force} {cfg.gripper_force}", biastype="affine")
    contact = ET.Element("contact")
    _add(contact, "exclude", body1="rebot_base", body2="link1")
    _add(contact, "exclude", body1="left_finger", body2="right_finger")
    return assets, base, tendon, equality, actuator, contact


def build_xml(task_name: str, cfg: PhysicsConfig | None = None, visual: bool = False, base_pos=BASE_POS) -> str:
    """The original task scene of `task_name` with the Franka replaced by the reBot (see the module docstring)."""
    from assembly_policy.sim.scene import task_physics
    cfg_task = task_physics(task_name, cfg or PhysicsConfig())
    root = ET.fromstring(_franka_build_xml(task_name, cfg, visual))
    root.set("model", f"assemblenist_rebot_{task_name}")
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='link0']"))
    for m in list(asset.findall("mesh")):          # Franka meshes are file meshes; task meshes carry vertices
        if m.get("file") is not None:
            asset.remove(m)
    for tag in ("tendon", "equality", "actuator", "contact"):
        e = root.find(tag)
        if e is not None:
            root.remove(e)
    assets, base, tendon, equality, actuator, contact = _robot_elements(cfg_task, visual, base_pos)
    for a in assets:
        asset.append(a)
    world.insert(0, base)
    for e in (tendon, equality, actuator, contact):
        root.append(e)
    return ET.tostring(root, encoding="unicode")


def servo_gains(omega=OMEGA, zeta=ZETA, q=HOME_Q):
    """(kp, kd) per arm joint from the diagonal joint-space inertia at q (how ARM_KP / ARM_KD were computed)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(build_xml("P8")); d = mujoco.MjData(m)
    d.qpos[:ARM_DOF] = q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    Mi = np.diag(M)[:ARM_DOF]
    return Mi * omega ** 2, 2 * zeta * Mi * omega
