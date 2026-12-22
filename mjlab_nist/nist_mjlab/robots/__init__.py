"""Robots of the GPU port: the original Franka Panda (default), the reBot Arm B601-DM and the Unitree R1D.

A `RobotSpec` holds everything robot-specific that the environment, reset generation, observations and trainer
need. The MDP is the original one for every robot: an action is `arm_dof` relative joint-position increments plus
the binary gripper command, and the proprioceptive frame is TCP pose (7), TCP twist (6), arm joints (arm_dof),
finger openings (2) and the previous action (arm_dof + 1) -- 30 numbers for the Franka, 28 for the reBot.

The R1D ("r1d", nist_mjlab.robots.r1d) is a two-arm robot (`dual`): its policy chain is lift + waist + one arm (9),
and each world works with one arm, the right one for plain task names and the left one for "<task>@L". The
environment routes the chain per world; reset generation uses one spec per arm ("r1d:right", "r1d:left": `for_task`).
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
    ik: Callable | None = None         # IK factory of the reset generator (None: the original / reBot solver)
    dual: bool = False                 # two arms: the chain is routed per world (tasks "<name>@L": left arm)
    side: str = ""                     # dual, reset specs: the working arm ("right" / "left")
    hold_q: tuple = ()                 # dual, reset specs: joint targets of the arm that is not working
    action_clip: tuple = ()            # per chain joint |action| caps (empty: none)

    @property
    def proprio_dim(self) -> int:
        return 7 + 6 + self.arm_dof + 2 + self.arm_dof + 1

    @property
    def act_dim(self) -> int:
        return self.arm_dof + 1

    def solve_ik(self):
        if self.ik is not None:
            return self.ik()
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
    if name == "rebot" or name.startswith("rebot@"):
        from . import rebot as R
        # "rebot@X": the same robot with its base at x = X m in the world (board) frame instead of BASE_POS (e.g.
        # rebot@0.14 stands 10 cm farther from the board); own reset banks, everything else unchanged
        build, banks = R.build_xml, PROJECT_ROOT / "data/banks_rebot"
        if name != "rebot":
            x = float(name.split("@", 1)[1])
            build = functools.partial(R.build_xml, base_pos=(x, R.BASE_POS[1], R.BASE_POS[2]))
            banks = PROJECT_ROOT / f"data/banks_rebot_x{x:g}"
        return RobotSpec(
            name, R.ARM_DOF, tuple(R.HOME_Q), R.FINGER_OPEN, R.PAD_OFFSET, R.ARM_KP, R.ARM_KD, R.TORQUE_LIMIT,
            R.VELOCITY_LIMIT, R.ACTION_SCALE_JOINTS, build, banks, PROJECT_ROOT / "data/grasps_rebot",
            # the Franka-sized reset workspace reaches 0.40 m (EE) / 0.30 m (held part) above the table; straight-down
            # reBot poses end near 0.20 m (joint 4 limit), so its random EE / transport poses stay lower
            reset_overrides=dict(ee_lo=(0.30, -0.30, 0.04), ee_hi=(0.70, 0.30, 0.25),
                                 inhand_lo=(0.32, -0.22, 0.06), inhand_hi=(0.68, 0.22, 0.20)))
    if name in ("r1d", "r1d:right", "r1d:left"):
        from . import r1d as D
        side = name.split(":")[1] if ":" in name else ""
        s = side or "right"
        sign = 1.0 if s == "right" else -1.0
        # the working arm's half of the board (+ 4 cm across the centre line) for loose parts and random gripper
        # poses (above the board); held parts may be anywhere the arm reaches (the sockets of the other half too)
        y_zone = (-0.20, 0.04) if s == "right" else (-0.04, 0.20)
        y_hand = (-0.24, 0.06) if s == "right" else (-0.06, 0.24)
        y_held = (-0.22, 0.17) if s == "right" else (-0.17, 0.22)
        overrides = dict(part_xy_lo=(0.32, y_zone[0]), part_xy_hi=(0.68, y_zone[1]),
                         ee_lo=(0.32, y_hand[0], 0.06), ee_hi=(0.66, y_hand[1], 0.25),
                         inhand_lo=(0.32, y_held[0], 0.06), inhand_hi=(0.66, y_held[1], 0.22))
        home = D.home_q(s)
        return RobotSpec(
            name, D.ARM_DOF, tuple(home), D.R1.FINGER_OPEN, D.R1.PAD_OFFSET, D.KP, D.KD, D.TORQUE_LIMIT,
            D.VELOCITY_LIMIT, D.ACTION_SCALE_JOINTS,
            D.build_xml if not side else D.build_xml_reset(side),
            PROJECT_ROOT / "data/banks_r1d", PROJECT_ROOT / "data/grasps_r1d", reset_overrides=overrides,
            ik=functools.partial(D.make_r1d_ik, home, s), dual=True, side=side,
            hold_q=tuple(D.hold_q("left" if s == "right" else "right")) if side else (),
            action_clip=D.ACTION_CLIP)
    raise ValueError(f"unknown robot {name!r} (franka, rebot, rebot@<base x in m>, r1d)")


ROBOTS = ("franka", "rebot", "r1d")


def for_task(robot: RobotSpec, task: str) -> RobotSpec:
    """The spec that generates `task`'s reset states: for a two-arm robot the working arm's ("@L": left)."""
    if not robot.dual or robot.side:
        return robot
    from .r1d import side_of_task
    return get_robot(f"{robot.name}:{side_of_task(task)}")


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
