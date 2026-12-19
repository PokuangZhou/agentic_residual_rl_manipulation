"""Robots of the GPU port: the original Franka Panda (default) and the reBot Arm B601-DM.

A `RobotSpec` holds everything robot-specific that the environment, reset generation, observations and trainer
need. The MDP is the original one for every robot: an action is `arm_dof` relative joint-position increments plus
the binary gripper command, and the proprioceptive frame is TCP pose (7), TCP twist (6), arm joints (arm_dof),
finger openings (2) and the previous action (arm_dof + 1) -- 30 numbers for the Franka, 28 for the reBot.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    arm_dof: int
    home_q: tuple
    finger_open: float                 # "open" command (m per finger)
    pad_offset: float                  # pad face inboard of the finger joint origin (finger_q_for of the resets)
    kp: tuple
    kd: tuple
    torque_limit: tuple
    velocity_limit: tuple
    action_scale_joints: tuple
    build_xml: Callable                # build_xml(task, pcfg=None, visual=False) -> MJCF of the task scene
    bank_dir: Path                     # reset banks of this robot
    grasp_dir: Path                    # validated grasp libraries (non-prismatic parts) of this robot's gripper
    reset_overrides: dict = dataclasses.field(default_factory=dict)   # ResetConfig fields that differ

    @property
    def proprio_dim(self) -> int:
        return 7 + 6 + self.arm_dof + 2 + self.arm_dof + 1

    @property
    def act_dim(self) -> int:
        return self.arm_dof + 1

    def solve_ik(self):
        if self.name == "franka":
            from assembly_policy.sim.robot import solve_ik
            return solve_ik
        from .ik import make_rebot_ik
        return make_rebot_ik()


@functools.lru_cache(None)
def get_robot(name: str = "franka") -> RobotSpec:
    if name == "franka":
        from assembly_policy.sim import resets
        from assembly_policy.sim.env import EnvConfig
        from assembly_policy.sim.robot import FINGER_OPEN, HOME_Q
        from assembly_policy.sim.scene import ARM_KD, ARM_KP, TORQUE_LIMIT, VELOCITY_LIMIT, build_xml
        from assembly_policy.sim.tasks import ROOT
        from ..tasks import BANK_DIR
        pad = _ORIGINAL.get("PAD_OFFSET", resets.PAD_OFFSET)     # the original value, even after a reBot patch
        return RobotSpec("franka", 7, tuple(HOME_Q), FINGER_OPEN, pad, ARM_KP, ARM_KD, TORQUE_LIMIT,
                         VELOCITY_LIMIT, EnvConfig().action_scale_joints, build_xml, BANK_DIR, ROOT / "assets/grasps")
    if name == "rebot":
        from . import rebot as R
        return RobotSpec(
            "rebot", R.ARM_DOF, tuple(R.HOME_Q), R.FINGER_OPEN, R.PAD_OFFSET, R.ARM_KP, R.ARM_KD, R.TORQUE_LIMIT,
            R.VELOCITY_LIMIT, R.ACTION_SCALE_JOINTS, R.build_xml, PROJECT_ROOT / "data/banks_rebot",
            PROJECT_ROOT / "data/grasps_rebot",
            # the Franka-sized reset workspace reaches 0.40 m (EE) / 0.30 m (held part) above the table; straight-down
            # reBot poses end near 0.20 m (joint 4 limit), so its random EE / transport poses stay lower
            reset_overrides=dict(ee_lo=(0.30, -0.30, 0.04), ee_hi=(0.70, 0.30, 0.25),
                                 inhand_lo=(0.32, -0.22, 0.06), inhand_hi=(0.68, 0.22, 0.20)))
    raise ValueError(f"unknown robot {name!r} (franka, rebot)")


ROBOTS = ("franka", "rebot")


def parse_scales(s, arm_dof: int):
    """'0.05+0.05+...' (arm_dof values) -> tuple; '' or None -> ()."""
    if not s:
        return ()
    if not isinstance(s, str):
        return tuple(float(x) for x in s)
    v = tuple(float(x) for x in s.replace("+", ",").replace(":", ",").split(","))
    if len(v) != arm_dof:
        raise ValueError(f"--action-scale-joints needs {arm_dof} values for this robot, got {s!r}")
    return v


def use_robot_for_resets(robot: RobotSpec) -> None:
    """Point the original reset generator (assembly_policy.sim.resets) and grasp-library loader at `robot`.

    The original module reads these names as globals at call time; for the Franka the original values are (re)set.
    RobotResetGenerator calls this on construction; generators of different robots must not be interleaved."""
    from assembly_policy.sim import grasps, resets
    names = ("HOME_Q", "FINGER_OPEN", "PAD_OFFSET", "solve_ik", "build_xml", "Indices")
    if not _ORIGINAL:
        _ORIGINAL.update({n: getattr(resets, n) for n in names}, load_library=grasps.load_library)
    resets._LIBS.clear()
    if robot.name == "franka":
        for n in names:
            setattr(resets, n, _ORIGINAL[n])
        grasps.load_library = _ORIGINAL["load_library"]
        return
    from .common import Indices
    resets.HOME_Q = np.asarray(robot.home_q)
    resets.FINGER_OPEN = robot.finger_open
    resets.PAD_OFFSET = robot.pad_offset
    resets.solve_ik = robot.solve_ik()
    resets.build_xml = robot.build_xml
    resets.Indices = lambda m: Indices(m, robot.arm_dof)
    grasps.load_library = lambda part_asset: _load_library(robot.grasp_dir / f"{part_asset}.npz")


_ORIGINAL: dict = {}     # the original module globals (Franka), restored by use_robot_for_resets(franka)


def _load_library(path: Path):
    z = np.load(path)
    return z["pos"], z["quat"], z["half"]
