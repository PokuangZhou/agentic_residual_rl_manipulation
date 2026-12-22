"""Validated antipodal grasp libraries for the reBot gripper and the R1D's Dex1 gripper (non-prismatic parts: the
gears).

The original builder (assembly_policy.sim.grasps.GraspSampler, tools/build_grasps.py) samples antipodal candidates
on the part with ray casts and validates each with a floating Franka hand (close, gravity, 2 g shakes along +-x,
+-y, +-z; both fingers must touch, the part must stay within 4 mm). Here the same sampler and validation run with a
floating reBot gripper. Its mocap body is the TCP frame, so the original code applies with TCP_OFFSET = 0 and the
reBot pad offset (0).

python -m nist_mjlab.robots.grasps --robot rebot --tasks gears --workers 20
python -m nist_mjlab.robots.grasps --robot r1d --tasks gears --workers 20

R1D: the right arm's Dex1 gripper (the left one is its mirror image and the same in its TCP frame, so one library
serves both arms).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np

from assembly_policy.sim import grasps as _orig
from assembly_policy.sim.robot import quat_to_mat
from assembly_policy.sim.scene import PhysicsConfig, _add

from . import get_robot


def rebot_floating_hand_xml(task_name, cfg: PhysicsConfig | None = None):
    from . import rebot as R
    cfg = cfg or PhysicsConfig()
    root = ET.fromstring(_orig._franka_floating_hand_xml(task_name, cfg))
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='hand']"))
    for m in list(asset.findall("mesh")):
        if m.get("file") is not None:
            asset.remove(m)
    assets, base, *_ = R._robot_elements(cfg, visual=False)
    for a in assets:
        if a.get("name", "").startswith(("rc_left", "rc_right", "rc_palm")):
            asset.append(a)
    src = base.find(".//body[@name='hand']")
    hand = ET.SubElement(world, "body", name="hand", mocap="true", pos="0 0 0.5")     # mocap frame = TCP frame
    Rt = quat_to_mat(np.asarray(R.TCP_QUAT))                                         # TCP axes in the gripper body
    p_tcp = np.array([R.TCP_X, 0.0, 0.0])
    q_inv = R._quat_from_mat(Rt.T)
    frame = ET.SubElement(hand, "frame", pos=" ".join(f"{x:.9g}" for x in -Rt.T @ p_tcp),
                          quat=" ".join(f"{x:.9g}" for x in q_inv))
    for el in src:
        if el.tag == "inertial" or el.tag == "site":
            continue
        frame.append(el)
    for g in hand.iter("geom"):
        g.set("contype", "2"); g.set("conaffinity", "1")
    _add(hand, "site", name="tcp", pos=[0, 0, 0], size=[0.002])
    return ET.tostring(root, encoding="unicode")


def r1d_floating_hand_xml(task_name, cfg: PhysicsConfig | None = None):
    """The original floating-hand scene with the R1D's right Dex1 gripper (wrist yaw link, Dex1 base, fingers,
    camera; joint9 and the arm removed) on a mocap body whose frame is the TCP frame."""
    from . import r1d as D
    cfg = cfg or PhysicsConfig()
    root = ET.fromstring(_orig._franka_floating_hand_xml(task_name, cfg))
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='hand']"))
    for m in list(asset.findall("mesh")):
        if m.get("file") is not None:
            asset.remove(m)
    assets, base, *_ = D._robot_elements(cfg, visual=False, view="right")
    src = base.find(".//body[@name='hand']")
    used = {g.get("mesh") for g in src.iter("geom") if g.get("mesh")}
    for a in assets:
        if a.get("name") in used:
            asset.append(a)
    tcp = src.find("site[@name='tcp']")
    p_tcp = np.array([float(x) for x in tcp.get("pos").split()])
    Rt = quat_to_mat(np.array([float(x) for x in tcp.get("quat").split()]))        # TCP axes in the wrist frame
    hand = ET.SubElement(world, "body", name="hand", mocap="true", pos="0 0 0.5")     # mocap frame = TCP frame
    frame = ET.SubElement(hand, "frame", pos=" ".join(f"{x:.9g}" for x in -Rt.T @ p_tcp),
                          quat=" ".join(f"{x:.9g}" for x in D.R1._quat_from_mat(Rt.T)))
    for el in src:
        if el.tag in ("inertial", "site", "joint"):
            continue
        frame.append(el)
    for g in hand.iter("geom"):
        if g.get("contype", "1") != "0" or g.get("conaffinity", "1") != "0":
            g.set("contype", "2"); g.set("conaffinity", "1")
    for b in hand.iter("body"):
        b.attrib.pop("gravcomp", None)
    _add(hand, "site", name="tcp", pos=[0, 0, 0], size=[0.002])
    return ET.tostring(root, encoding="unicode")


FLOATING_HAND = {"rebot": rebot_floating_hand_xml, "r1d": r1d_floating_hand_xml}


def use_gripper(name: str = "rebot"):
    """Point the original grasp sampler at the floating gripper of robot `name` (call once per process)."""
    robot = get_robot(name)
    if not hasattr(_orig, "_franka_floating_hand_xml"):
        _orig._franka_floating_hand_xml = _orig.floating_hand_xml
    _orig.floating_hand_xml = FLOATING_HAND[name]
    _orig.TCP_OFFSET = 0.0
    _orig.PAD_OFFSET = robot.pad_offset
    _orig.MAX_HALF = robot.finger_open + robot.pad_offset - 0.001
    _orig.library_path = lambda part_asset: robot.grasp_dir / f"{part_asset}.npz"


def use_rebot_gripper():
    use_gripper("rebot")


def work(args):
    task, seed, n, max_tries, name = args
    use_gripper(name)
    return _orig.GraspSampler(task, seed=seed).build(n, max_tries=max_tries)


def main(argv=None):
    from ..tasks import TASKS, resolve_tasks
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="rebot", choices=sorted(FLOATING_HAND))
    ap.add_argument("--tasks", default="gears")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--max-tries-per-worker", type=int, default=40000)
    a = ap.parse_args(argv)
    use_gripper(a.robot)
    for task in resolve_tasks(a.tasks):
        per = -(-a.n // a.workers)
        t0 = time.time()
        with Pool(a.workers) as pool:
            res = pool.map(work, [(task, 1000 + i, per, a.max_tries_per_worker, a.robot) for i in range(a.workers)])
        P = np.concatenate([r[0] for r in res if len(r[0])]); Q = np.concatenate([r[1] for r in res if len(r[1])])
        H = np.concatenate([r[2] for r in res if len(r[2])]); tries = sum(r[3] for r in res)
        out = _orig.library_path(TASKS[task].part_asset)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, pos=P, quat=Q, half=H)
        print(json.dumps(dict(robot=a.robot, task=task, part=TASKS[task].part_asset, grasps=len(P), candidates=tries,
                              acceptance=round(len(P) / max(tries, 1), 4), wall_s=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
