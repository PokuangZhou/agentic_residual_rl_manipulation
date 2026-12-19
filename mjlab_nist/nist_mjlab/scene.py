"""One mjlab scene per task set, with task-dependent geometry stored as per-world model fields.

The original AssembleNIST compiles one MjModel per task (`build_xml(task)`): Franka + table + board + the exact
collision model of the task's fixture + convex-hull obstacles for the other 19 board fixtures + the free part.
Every per-task model has the same kinematic structure (9 robot dofs + 1 free part), so all tasks of a set are
expressed here as ONE mjlab scene whose task-dependent parts live in geom *slots*:

  robot  entity  the original robot (libfranka gains, gravity compensation, finger pads, tendon gripper),
                 taken verbatim from build_xml
  board  entity  table, board, the 20 convex-hull obstacles and a static "fixture" body holding fixture slots
  part   entity  the free part body holding part slots

Slots are grouped by geom type (box / cylinder / mesh); a set has as many slots of each type as its most
demanding task. Per world, `TaskTables.apply` writes the task's values into the per-world MuJoCo Warp model
fields (geom size/pos/quat/mesh id/bounds, fixture pose, part inertia, derived constants). Unused slots are made
inert: static ones (fixture, the obstacle hull that the active fixture replaces) are moved 10 m under the table
(static-static pairs are never collided); unused part slots shrink to a 0.1 mm geom buried inside the part.
Because the task lives in model fields rather than in the compiled structure, a world can switch task at
every reset, which keeps the original pooled reset bank and Success Guided Sampling unchanged.

`TaskTables` also keeps, per task, a host MjModel equal to the world's model (`task_models[k]`); `validate()`
checks it field by field against the original `build_xml(task)` model. Another robot (nist_mjlab.robots) replaces
the Franka through its own `build_xml`, which keeps everything else of the original task scenes.
"""
from __future__ import annotations

import copy
import dataclasses
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import warp as wp

from assembly_policy.sim.scene import (ARM, ENV, GRIP, PART, PhysicsConfig, _add, _add_geom, build_xml,
                                       fixture_geoms, hull_vertices, part_geoms_with_mass, task_physics)
from assembly_policy.sim.tasks import (BOARD_CENTER_WORLD_X, BOARD_FIXTURES, BOARD_HALF, BOARD_TOP_WORLD_Z, TASKS,
                                       scene_pose)
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg

HIDDEN_DEPTH = -10.0          # unused static slots / replaced obstacle: 10 m under the table
HIDDEN_SIZE = 1e-4            # unused part slots: 0.1 mm geoms buried inside the part
_GENERIC_QUAT = [0.9, 0.1, 0.2, 0.3]   # normalized by the compiler
SLOT_TYPES = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
              int(mujoco.mjtGeom.mjGEOM_MESH): "mesh"}
# per-world model fields that may differ between the tasks of a set (all are batched in MuJoCo Warp)
PER_WORLD_FIELDS = ("geom_size", "geom_rbound", "geom_aabb", "geom_pos", "geom_quat", "geom_dataid",
                    "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "body_iquat",
                    "body_subtreemass", "body_invweight0", "dof_invweight0", "tendon_invweight0", "actuator_acc0")
# compiled fields that legitimately differ between a task model and its slot model (structure / bookkeeping)
_IGNORED_FIELDS = {"name_bodyadr", "name_geomadr", "name_meshadr", "name_siteadr", "names", "names_map",
                   "geom_matid", "geom_rgba", "geom_group", "mesh_vertadr", "mesh_faceadr", "mesh_normaladr",
                   "mesh_texcoordadr", "mesh_graphadr", "mesh_polyadr", "mesh_polyvertadr", "mesh_polymapadr",
                   "mesh_bvhadr", "mesh_octadr", "mesh_pathadr", "paths", "name_jntadr", "name_actuatoradr",
                   "name_tendonadr", "name_eqadr", "name_keyadr", "name_lightadr", "name_matadr", "name_texadr",
                   "name_numericadr", "name_textadr", "name_tupleadr", "name_sensoradr", "name_pluginadr",
                   # not read by the MuJoCo Warp step: dof_length only weights sleeping (disabled), dof_M0 only
                   # resolves actuator dampratio at put_model time (unused here)
                   "dof_length", "dof_M0",
                   # cameras (optional, pose_predictor): offset to the subtree centre of mass (it includes the part,
                   # whose mass is per task); read only by trackcom / targetbodycom cameras, the cameras here are fixed
                   "cam_poscom0",
                   # frame shortcuts of CPU MuJoCo (recomputed per host model by mj_setConst); MuJoCo Warp always
                   # applies the general body / geom transforms, so per-world geom_pos / quat and ipos / iquat hold
                   "body_sameframe", "geom_sameframe"}


def set_physics(tasks) -> PhysicsConfig:
    """The physics configuration of a task set (all tasks of one set must share it: one CUDA graph per set)."""
    cfgs = {dataclasses.astuple(task_physics(t, PhysicsConfig(fine_families="gear+nut"))) for t in tasks}
    if len(cfgs) != 1:
        raise ValueError(f"tasks {tasks} need different physics (e.g. gears use a 0.5 ms step); train them as "
                         "separate sets")
    return task_physics(tasks[0], PhysicsConfig(fine_families="gear+nut"))


def mujoco_cfg(pcfg: PhysicsConfig) -> MujocoCfg:
    """Solver options of the original scene. `nativeccd` is disabled so that MuJoCo Warp collides box pairs with
    its primitive box-box routine (up to 8 contacts, as CPU MuJoCo's mjc_BoxBox) instead of GJK/EPA, which returns
    one contact per box pair and makes grasped / half-inserted box pegs chatter."""
    return MujocoCfg(timestep=pcfg.timestep, integrator=pcfg.integrator, cone=pcfg.cone, iterations=pcfg.iterations,
                     ls_iterations=pcfg.ls_iterations, tolerance=pcfg.tolerance, impratio=1.0, ccd_iterations=35,
                     disableflags=("nativeccd",))


# ------------------------------------------------------------------------------------------------ entity specs
def _robot_spec(task0: str, pcfg: PhysicsConfig, robot_xml=build_xml):
    def fn() -> mujoco.MjSpec:
        s = mujoco.MjSpec.from_string(robot_xml(task0, pcfg))
        for b in ("part", "fixture"):
            s.delete(s.body(b))
        for g in list(s.worldbody.geoms):
            s.delete(g)
        for li in list(s.worldbody.lights):
            s.delete(li)
        for m in list(s.meshes):
            if m.name.startswith(("hull_", "part", "fix", "sdf_", "vis_")):
                s.delete(m)
        _default_options(s)
        return s
    return fn


def _default_options(s: mujoco.MjSpec) -> None:
    """Entity specs carry default options (the scene's options come from MujocoCfg)."""
    d = mujoco.MjSpec().option
    for f in ("timestep", "integrator", "cone", "iterations", "ls_iterations", "tolerance", "impratio"):
        setattr(s.option, f, getattr(d, f))


@dataclass
class Slot:
    body: str        # "fixture" | "part"
    kind: str        # "box" | "cylinder" | "mesh"
    index: int       # ordinal within (body, kind)

    @property
    def name(self):
        return f"{self.body}_{self.kind}{self.index}"


def _geom_dicts(task: str, pcfg: PhysicsConfig):
    t = TASKS[task]
    return fixture_geoms(t, pcfg), part_geoms_with_mass(t, pcfg)


def _slots(tasks, pcfg) -> list[Slot]:
    need: dict[tuple[str, str], int] = {}
    for t in tasks:
        fix, part = _geom_dicts(t, pcfg)
        for body, geoms in (("fixture", fix), ("part", part)):
            cnt: dict[str, int] = {}
            for g in geoms:
                if g["type"] not in ("box", "cylinder", "mesh"):
                    raise NotImplementedError(f"{t}: geom type {g['type']} has no slot")
                cnt[g["type"]] = cnt.get(g["type"], 0) + 1
            for k, n in cnt.items():
                need[(body, k)] = max(need.get((body, k), 0), n)
    return [Slot(b, k, i) for (b, k), n in sorted(need.items()) for i in range(n)]


def _hidden_attrs(kind):
    h = HIDDEN_SIZE
    if kind == "box":
        return dict(type="box", size=[h, h, h])
    if kind == "cylinder":
        return dict(type="cylinder", size=[h, h])
    return dict(type="mesh", mesh="hidden_tet")


def _board_spec(tasks, pcfg, slots):
    def fn() -> mujoco.MjSpec:
        root = ET.Element("mujoco", model="board")
        asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
        _add(asset, "mesh", name="hidden_tet", vertex=0.5 * HIDDEN_SIZE * np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float).ravel())
        env = dict(contype=ENV, conaffinity=PART | GRIP | ARM, friction=pcfg.env_friction)
        # same attributes (and attribute formatting) as build_xml
        _add(world, "geom", name="table", type="plane", size=[1.5, 1.5, 0.1], pos=[0, 0, 0],
             rgba=[0.3, 0.32, 0.36, 1], **env)
        _add(world, "geom", name="board", type="box", size=[BOARD_HALF, BOARD_HALF, BOARD_TOP_WORLD_Z / 2],
             pos=[BOARD_CENTER_WORLD_X, 0, BOARD_TOP_WORLD_Z / 2], rgba=[0.78, 0.79, 0.81, 1], **env)
        for prim, stem in sorted(BOARD_FIXTURES.items()):
            mname = f"hull_{stem}"
            if asset.find(f"mesh[@name='{mname}']") is None:
                _add(asset, "mesh", name=mname, vertex=hull_vertices(stem).ravel())
            pos, quat = scene_pose(prim)
            _add(world, "geom", name=f"obst_{prim}", type="mesh", mesh=mname, pos=pos, quat=quat,
                 rgba=[0.5, 0.52, 0.56, 1], **env)
        # every mesh any task places in a fixture slot (selected per world through geom_dataid)
        for t in tasks:
            for k, g in enumerate(_geom_dicts(t, pcfg)[0]):
                if g["type"] == "mesh":
                    _add(asset, "mesh", name=f"{t}_fix{k}_mesh", vertex=np.asarray(g["vertex"]).ravel())
        fpos, fquat = scene_pose(TASKS[tasks[0]].fixture_scene)
        fix_body = _add(world, "body", name="fixture", pos=fpos, quat=fquat)
        # placeholder inertia (static body; the per-task values are written from the original model). Its frame
        # is generic on purpose: body_sameframe must be NONE when ipos / iquat are rewritten per world.
        _add(fix_body, "inertial", pos=[1e-3, 2e-3, 3e-3], quat=_GENERIC_QUAT, mass=0.1, diaginertia=[1e-5, 2e-5, 3e-5])
        for s in slots:
            if s.body == "fixture":
                _add(fix_body, "geom", name=s.name, pos=[0, 0, HIDDEN_DEPTH], **_hidden_attrs(s.kind), **env,
                     solref=pcfg.solref, solimp=pcfg.solimp, rgba=[0.15, 0.35, 0.85, 1])
        _add(fix_body, "site", name="fixture_frame", size=[0.002], group="4")
        return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    return fn


def _part_spec(tasks, pcfg, slots):
    def fn() -> mujoco.MjSpec:
        root = ET.Element("mujoco", model="part")
        asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
        _add(asset, "mesh", name="hidden_tet", vertex=0.5 * HIDDEN_SIZE * np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float).ravel())
        for t in tasks:
            for k, g in enumerate(_geom_dicts(t, pcfg)[1]):
                if g["type"] == "mesh":
                    _add(asset, "mesh", name=f"{t}_part{k}_mesh", vertex=np.asarray(g["vertex"]).ravel())
        body = _add(world, "body", name="part", pos=[BOARD_CENTER_WORLD_X, 0.0, 1.0], quat=[1, 0, 0, 0])
        _add(body, "freejoint", name="part_free")
        # placeholder inertia; the per-task mass / inertia of the original compile is written per world. Generic
        # frame on purpose: body_sameframe must be NONE so that per-world ipos / iquat are always used.
        _add(body, "inertial", pos=[1e-3, 2e-3, 0.025], quat=_GENERIC_QUAT, mass=0.05, diaginertia=[2e-5, 3e-5, 4e-5])
        for s in slots:
            if s.body == "part":
                _add(body, "geom", name=s.name, pos=[0, 0, 0.0], **_hidden_attrs(s.kind), contype=PART,
                     conaffinity=ENV | GRIP | ARM, condim="4", friction=pcfg.part_friction, solref=pcfg.solref,
                     solimp=pcfg.solimp, priority="1", density=1000.0, rgba=[1.0, 0.5, 0.05, 1])
        _add(body, "site", name="part_frame", size=[0.002], group="4")
        return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    return fn


def _unwrap_mocap(spec: mujoco.MjSpec) -> None:
    """mjlab wraps fixed-base entities in a mocap body (to place them per env). Here robot and board are welded
    to the world as in the original scene: static-static pairs (robot base vs table) are then never collided."""
    for b in spec.bodies:
        if b.name.endswith("mocap_base"):
            b.mocap = False


def build_scene(tasks, num_envs: int = 1, device: str = "cuda:0",
                robot_xml=build_xml) -> tuple[Scene, PhysicsConfig, list[Slot]]:
    """robot_xml: the task-scene builder of the robot (default: the original Franka build_xml)."""
    pcfg = set_physics(tasks)
    slots = _slots(tasks, pcfg)
    cfg = SceneCfg(num_envs=num_envs, env_spacing=0.0, spec_fn=_unwrap_mocap, entities={
        "robot": EntityCfg(spec_fn=_robot_spec(tasks[0], pcfg, robot_xml)),
        "board": EntityCfg(spec_fn=_board_spec(tasks, pcfg, slots)),
        "part": EntityCfg(spec_fn=_part_spec(tasks, pcfg, slots)),
    })
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-default <option>.*")
        scene = Scene(cfg, device=device)
    return scene, pcfg, slots


# ------------------------------------------------------------------------------------------------ task tables
def _name(m, obj, i):
    return mujoco.mj_id2name(m, obj, i) or ""


class TaskTables:
    """Per-task values of the per-world model fields (+ a host MjModel per task, equal to that world's model)."""

    def __init__(self, tasks, template: mujoco.MjModel, pcfg: PhysicsConfig, slots: list[Slot], robot_xml=build_xml):
        self.tasks, self.pcfg, self.slots = list(tasks), pcfg, slots
        self.template = template
        T = template
        gid = lambda n: mujoco.mj_name2id(T, mujoco.mjtObj.mjOBJ_GEOM, n)
        bid = lambda n: mujoco.mj_name2id(T, mujoco.mjtObj.mjOBJ_BODY, n)
        self.fixture_body, self.part_body = bid("board/fixture"), bid("part/part")
        self.slot_geom = {s.name: gid(f"{'board' if s.body == 'fixture' else 'part'}/{s.name}") for s in slots}
        assert all(g >= 0 for g in self.slot_geom.values())
        self.obst_geom = {prim: gid(f"board/obst_{prim}") for prim in BOARD_FIXTURES}
        self.refs: list[mujoco.MjModel] = []
        self.task_models: list[mujoco.MjModel] = []
        self.geom_map: list[dict[int, int]] = []        # per task: ref geom id -> slot-model geom id
        for t in self.tasks:
            ref = mujoco.MjModel.from_xml_string(robot_xml(t, pcfg))
            m, gmap = self._task_model(t, ref)
            self.refs.append(ref); self.task_models.append(m); self.geom_map.append(gmap)
        self.fields = {f: np.stack([np.asarray(getattr(m, f)).copy() for m in self.task_models])
                       for f in PER_WORLD_FIELDS}
        self.varying = [f for f in PER_WORLD_FIELDS if not (self.fields[f] == self.fields[f][:1]).all()]
        self._check_other_fields()
        # MuJoCo Warp computes the world poses of static geoms (bodies welded to the world: board, obstacles, fixture)
        # once in put_data and never again, so per-world geom_pos / body_pos do not move them: their world poses
        # are written into Data directly (geom_xpos / geom_xmat), per task.
        w = template.body_weldid[template.geom_bodyid]
        self.static_geoms = np.nonzero((w == 0) & (template.body_mocapid[template.body_rootid[template.geom_bodyid]] < 0))[0]
        xp, xm = [], []
        for m in self.task_models:
            dd = mujoco.MjData(m)
            mujoco.mj_kinematics(m, dd)
            xp.append(dd.geom_xpos[self.static_geoms].copy()); xm.append(dd.geom_xmat[self.static_geoms].copy())
        self.static_xpos, self.static_xmat = np.stack(xp), np.stack(xm).reshape(len(xm), -1, 3, 3)
        self._torch: dict[str, torch.Tensor] = {}

    # -------------------------------------------------------------------------------------------------
    def _task_model(self, t: str, ref: mujoco.MjModel):
        m = copy.deepcopy(self.template)
        T = self.template
        gmap: dict[int, int] = {}
        rid = lambda n: mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_BODY, n)
        rfix, rpart = rid("fixture"), rid("part")
        # fixture pose
        m.body_pos[self.fixture_body] = ref.body_pos[rfix]
        m.body_quat[self.fixture_body] = ref.body_quat[rfix]
        # part (and static fixture) inertia from the original compile
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
            getattr(m, f)[self.part_body] = getattr(ref, f)[rpart]
            getattr(m, f)[self.fixture_body] = getattr(ref, f)[rfix]
        # slots
        for body, rb in (("fixture", rfix), ("part", rpart)):
            ref_geoms = [g for g in range(ref.ngeom) if ref.geom_bodyid[g] == rb]
            used: dict[str, int] = {}
            for g in ref_geoms:
                kind = SLOT_TYPES[int(ref.geom_type[g])]
                k = used.get(kind, 0); used[kind] = k + 1
                sg = self.slot_geom[Slot(body, kind, k).name]
                gmap[g] = sg
                for f in ("geom_size", "geom_rbound", "geom_aabb", "geom_pos", "geom_quat"):
                    getattr(m, f)[sg] = getattr(ref, f)[g]
                if kind == "mesh":
                    rname = _name(ref, mujoco.mjtObj.mjOBJ_MESH, ref.geom_dataid[g])      # fix<k>_mesh / part<k>_mesh
                    m.geom_dataid[sg] = mujoco.mj_name2id(
                        T, mujoco.mjtObj.mjOBJ_MESH, f"{'board' if body == 'fixture' else 'part'}/{t}_{rname}")
                    assert m.geom_dataid[sg] >= 0, (t, rname)
            # unused slots of this body: hidden
            if body == "part":   # buried at the centre of the thickest part geom
                thick = max(ref_geoms, key=lambda g: ref.geom_aabb[g, 3:].min())
                inside = ref.geom_pos[thick]
            for s in self.slots:
                if s.body == body and s.index >= used.get(s.kind, 0):
                    sg = self.slot_geom[s.name]
                    for f in ("geom_size", "geom_rbound", "geom_aabb", "geom_quat", "geom_dataid"):
                        getattr(m, f)[sg] = getattr(T, f)[sg]
                    m.geom_pos[sg] = inside if body == "part" else [0.0, 0.0, HIDDEN_DEPTH]
        # obstacles: the one replaced by this task's exact fixture is hidden
        for prim, og in self.obst_geom.items():
            if prim == TASKS[t].fixture_scene:
                m.geom_pos[og] = [0.0, 0.0, HIDDEN_DEPTH]
            else:
                m.geom_pos[og] = T.geom_pos[og]
                gmap[mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_GEOM, f"obst_{prim}")] = og
        # derived constants (subtree masses, invweights, acc0, ...) for this configuration
        mujoco.mj_setConst(m, mujoco.MjData(m))
        # CPU MuJoCo's collision mid-phase uses per-body BVHs built at compile time (from the template's slot poses);
        # they are stale once slots move, so host-side CPU stepping of this model must skip the mid-phase (an
        # acceleration structure only). MuJoCo Warp has no mid-phase: its broadphase tests per-geom bounds.
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        return m, gmap

    def _check_other_fields(self):
        """Every compiled field outside PER_WORLD_FIELDS must be identical across the task models."""
        bad = []
        m0 = self.task_models[0]
        for f in dir(m0):
            if f.startswith("_") or f in PER_WORLD_FIELDS or f in _IGNORED_FIELDS:
                continue
            v0 = getattr(m0, f)
            if not isinstance(v0, np.ndarray):
                continue
            for m in self.task_models[1:]:
                if not np.array_equal(v0, getattr(m, f), equal_nan=True):
                    bad.append(f); break
        if bad:
            raise RuntimeError(f"fields differ between task models but are not per-world: {bad}")

    # -------------------------------------------------------------------------------------------------
    def expand(self, sim) -> None:
        """Make the varying fields per-world in the mjlab Simulation (re-captures its CUDA graphs)."""
        sim.expand_model_fields(tuple(self.varying))
        for f in self.varying:
            arr = wp.to_torch(getattr(sim.wp_model, f))
            self._torch[f] = torch.as_tensor(self.fields[f], device=arr.device).to(arr.dtype).reshape(
                (len(self.tasks),) + tuple(arr.shape[1:]))
        dev = wp.to_torch(sim.wp_data.geom_xpos).device
        self._static_ids = torch.as_tensor(self.static_geoms, dtype=torch.long, device=dev)
        self._static_xpos = torch.as_tensor(self.static_xpos, dtype=torch.float32, device=dev)
        self._static_xmat = torch.as_tensor(self.static_xmat, dtype=torch.float32, device=dev)

    def apply(self, sim, env_ids: torch.Tensor, task_ids: torch.Tensor) -> None:
        """Write task `task_ids[i]`'s model fields into world `env_ids[i]` (in place: CUDA graphs stay valid)."""
        for f in self.varying:
            wp.to_torch(getattr(sim.wp_model, f))[env_ids] = self._torch[f][task_ids]
        e, g = env_ids[:, None], self._static_ids[None, :]
        wp.to_torch(sim.wp_data.geom_xpos)[e, g] = self._static_xpos[task_ids]
        wp.to_torch(sim.wp_data.geom_xmat)[e, g] = self._static_xmat[task_ids]

    # -------------------------------------------------------------------------------------------------
    def validate(self, verbose=False) -> list[str]:
        """Compare every task's slot model with the original build_xml(task) model. Returns a list of problems."""
        probs = []
        geom_f = ("geom_type", "geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "geom_solmix",
                  "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "geom_friction", "geom_size", "geom_rbound",
                  "geom_aabb", "geom_pos", "geom_quat")
        for k, (t, ref, m, gmap) in enumerate(zip(self.tasks, self.refs, self.task_models, self.geom_map)):
            # every collision geom of the original model has an equal counterpart (same body frame)
            rmap = {}
            for g in range(ref.ngeom):
                if not (ref.geom_contype[g] or ref.geom_conaffinity[g]):
                    continue
                name = _name(ref, mujoco.mjtObj.mjOBJ_GEOM, g)
                bname = _name(ref, mujoco.mjtObj.mjOBJ_BODY, ref.geom_bodyid[g])
                if g in gmap:
                    sg = gmap[g]
                elif name in ("table", "board"):
                    sg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"board/{name}")
                else:   # robot geom: match by body and order
                    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{bname}")
                    rg = [x for x in range(ref.ngeom) if ref.geom_bodyid[x] == ref.geom_bodyid[g]]
                    sgl = [x for x in range(m.ngeom) if m.geom_bodyid[x] == sb]
                    sg = sgl[rg.index(g)] if len(rg) == len(sgl) else -1
                if sg < 0:
                    probs.append(f"{t}: no counterpart for geom {name or g} of body {bname}"); continue
                rmap[g] = sg
                for f in geom_f:
                    a, b = getattr(ref, f)[g], getattr(m, f)[sg]
                    if not np.allclose(a, b, rtol=0, atol=1e-12):
                        probs.append(f"{t}: {f} of geom {name or g} ({bname}): {a} vs {b}")
                if ref.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    ra, sa = ref.geom_dataid[g], m.geom_dataid[sg]
                    rv = ref.mesh_vert[ref.mesh_vertadr[ra]:ref.mesh_vertadr[ra] + ref.mesh_vertnum[ra]]
                    sv = m.mesh_vert[m.mesh_vertadr[sa]:m.mesh_vertadr[sa] + m.mesh_vertnum[sa]]
                    if rv.shape != sv.shape or not np.array_equal(rv, sv):
                        probs.append(f"{t}: mesh of geom {name or g} differs")
            # every other collision geom of the slot model is inert
            for sg in range(m.ngeom):
                if sg in rmap.values() or not (m.geom_contype[sg] or m.geom_conaffinity[sg]):
                    continue
                if m.geom_bodyid[sg] == self.part_body:
                    if m.geom_rbound[sg] > 2 * HIDDEN_SIZE:
                        probs.append(f"{t}: extra part geom {sg} is not tiny")
                elif m.geom_pos[sg][2] > HIDDEN_DEPTH / 2:
                    probs.append(f"{t}: extra static geom {_name(m, mujoco.mjtObj.mjOBJ_GEOM, sg)} not hidden")
            # bodies (by name), inertia and derived constants
            for b in range(1, ref.nbody):
                bn = _name(ref, mujoco.mjtObj.mjOBJ_BODY, b)
                sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                       {"fixture": "board/fixture", "part": "part/part"}.get(bn, f"robot/{bn}"))
                for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_gravcomp", "body_invweight0",
                          "body_subtreemass"):
                    a, b2 = getattr(ref, f)[b], getattr(m, f)[sb]
                    if not np.allclose(a, b2, rtol=1e-9, atol=1e-12):
                        probs.append(f"{t}: {f} of body {bn}: {a} vs {b2}")
                if bn in ("fixture",):
                    for f in ("body_pos", "body_quat"):
                        if not np.allclose(getattr(ref, f)[b], getattr(m, f)[sb], atol=1e-12):
                            probs.append(f"{t}: {f} of {bn}")
            for f in ("dof_invweight0", "dof_armature", "dof_damping", "dof_frictionloss", "qpos0", "jnt_range",
                      "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange",
                      "actuator_acc0", "tendon_invweight0", "eq_data", "jnt_solref", "jnt_solimp"):
                a, b2 = getattr(ref, f), getattr(m, f)
                if a.shape != b2.shape or not np.allclose(a, b2, rtol=1e-6, atol=1e-12):
                    probs.append(f"{t}: {f} differs")
            for f in ("timestep", "integrator", "cone", "iterations", "ls_iterations", "tolerance", "impratio"):
                if getattr(ref.opt, f) != getattr(m.opt, f):
                    probs.append(f"{t}: opt.{f}: {getattr(ref.opt, f)} vs {getattr(m.opt, f)}")
            if verbose:
                print(f"[validate] {t}: {len(rmap)} collision geoms matched")
        return probs


def compile_template(scene: Scene, pcfg: PhysicsConfig) -> mujoco.MjModel:
    m = scene.spec.compile()
    mujoco_cfg(pcfg).apply(m)
    return m


def simulation_cfg(pcfg: PhysicsConfig, nconmax: int, njmax: int) -> SimulationCfg:
    return SimulationCfg(nconmax=nconmax, njmax=njmax, mujoco=mujoco_cfg(pcfg))
