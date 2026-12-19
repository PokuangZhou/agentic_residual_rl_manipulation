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


def resolve_tasks(spec: str) -> list[str]:
    """'pegs' / 'rods' / 'ins8' / 'gears' or a '+' / ',' separated list -> validated task names."""
    names: list[str] = []
    for part in spec.replace("+", ",").split(","):
        names += list(TASK_SETS.get(part, (part,)))
    for n in names:
        if n not in TASKS:
            fam = _ALL_TASKS[n].family if n in _ALL_TASKS else None
            why = f"family {fam!r} is excluded from the GPU port" if fam else "unknown task"
            raise ValueError(f"task {n!r} in {spec!r}: {why}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate task in {spec!r}")
    return names
