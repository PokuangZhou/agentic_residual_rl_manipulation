"""Task registry of the GPU port: rod, peg and gear tasks of the NIST board (nuts and connectors are excluded).

Task definitions, assembled poses, keypoints and collision models are the original AssembleNIST ones
(`assembly_policy.sim.tasks` / `assembly_policy.sim.scene`); this module only restricts and names the sets.
"""
from __future__ import annotations

import os
from pathlib import Path

from assembly_policy.sim.tasks import TASKS as _ALL_TASKS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROD_TASKS = ("R4", "R8", "R12", "R16")
PEG_TASKS = ("P4", "P8", "P12", "P16")
GEAR_TASKS = ("Gs", "Gm", "Gl")
SUPPORTED_FAMILIES = ("rod", "peg", "gear")

TASKS = {n: t for n, t in _ALL_TASKS.items() if t.family in SUPPORTED_FAMILIES}
TASK_SETS = {
    "pegs": PEG_TASKS,
    "rods": ROD_TASKS,
    "ins8": ROD_TASKS + PEG_TASKS,
    "gears": GEAR_TASKS,
}

# where the reset banks of this project live (override with $NIST_MJLAB_BANKS)
BANK_DIR = Path(os.environ.get("NIST_MJLAB_BANKS", PROJECT_ROOT / "data/banks"))


LEFT_SUFFIX = "@L"      # two-arm robots (R1D): "<task>@L" is the task done by the left arm


def register_left(name: str) -> None:
    """Make "<task>@L" resolve to <task>'s definition (both registries: this one and the original's)."""
    base = name[:-len(LEFT_SUFFIX)]
    if base in TASKS:
        TASKS.setdefault(name, TASKS[base])
        _ALL_TASKS.setdefault(name, _ALL_TASKS[base])


def with_arms(names, robot) -> list[str]:
    """For a two-arm robot, every task once per arm (right: the plain names, then left: "@L"); else unchanged."""
    if not getattr(robot, "dual", False) or any(n.endswith(LEFT_SUFFIX) for n in names):
        return list(names)          # one-arm robot, or the arms already given explicitly
    left = [n + LEFT_SUFFIX for n in names if not n.endswith(LEFT_SUFFIX)]
    for n in left:
        register_left(n)
    return [n for n in names if not n.endswith(LEFT_SUFFIX)] + left


def resolve_tasks(spec: str) -> list[str]:
    """'pegs' / 'rods' / 'ins8' / 'gears' or a '+' / ',' separated list -> validated task names ("<task>@L": the
    task done by the left arm of a two-arm robot)."""
    names: list[str] = []
    for part in spec.replace("+", ",").split(","):
        if part.endswith(LEFT_SUFFIX) and part[:-len(LEFT_SUFFIX)] in TASK_SETS:      # e.g. "pegs@L"
            names += [n + LEFT_SUFFIX for n in TASK_SETS[part[:-len(LEFT_SUFFIX)]]]
        else:
            names += list(TASK_SETS.get(part, (part,)))
    for n in names:
        if n.endswith(LEFT_SUFFIX):
            register_left(n)
    for n in names:
        if n not in TASKS:
            fam = _ALL_TASKS[n].family if n in _ALL_TASKS else None
            why = f"family {fam!r} is excluded from the GPU port" if fam else "unknown task"
            raise ValueError(f"task {n!r} in {spec!r}: {why}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate task in {spec!r}")
    return names
