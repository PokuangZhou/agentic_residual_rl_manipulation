"""Scripted pick-and-insert check of a robot on the real task models (CPU MuJoCo, training physics).

Not a policy: a test that the robot model can do the tasks at all, i.e. that its kinematics reach the parts and
fixtures, the gripper holds each part through a transport, and an insertion along the fixture axis succeeds with
the success criterion of the environment (all part keypoints within 1 mm of the assembled pose).

Per episode: the part is put on the table next to the board (rods / pegs standing upright, gears lying flat) and
settles; the gripper approaches from above (an axial top grasp for rods / pegs, a downward library grasp for
gears), closes, lifts, carries the part above its fixture and lowers it along the fixture axis. Commands go
through the same interface as the policy: joint position targets held for one 25 Hz control step (from IK of a
Cartesian waypoint path), and the binary gripper command.

python -m nist_mjlab.robots.scripted --robot rebot --tasks pegs+rods+gears --episodes 4
"""
from __future__ import annotations

import argparse
import json
import math
import time

import mujoco
import numpy as np

from assembly_policy.sim import resets as _orig
from assembly_policy.sim.env import EnvConfig
from assembly_policy.sim.robot import axis_angle_quat, mat_to_quat, quat_mul, quat_to_mat
from assembly_policy.sim.scene import ARM, GRIP, PhysicsConfig

from . import get_robot
from .resets import RobotResetGenerator

SPOTS = ((0.45, 0.25), (0.45, -0.25), (0.36, 0.24), (0.36, -0.24))     # beside the board (|y| > 0.192)


def _slerp(q0, q1, t):
    return _orig.quat_slerp(q0, q1, t)


class Scripted:
    def __init__(self, task, robot="rebot", seed=0):
        self.robot = get_robot(robot)
        self.g = RobotResetGenerator(task, robot, PhysicsConfig(fine_families=EnvConfig.fine_families), seed=seed)
        self.m, self.d, self.ix = self.g.m, self.g.d, self.g.ix
        self.n = self.robot.arm_dof
        self.ecfg = EnvConfig()
        self.substeps = int(round(self.ecfg.control_dt / self.m.opt.timestep))
        self.solve_ik = self.robot.solve_ik()
        self.ik_d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.q_cmd = np.asarray(self.robot.home_q, float)
        self.grip = self.robot.finger_open
        self.min_dasm = np.inf
        self.t = 0

    # ---------------------------------------------------------------------------------------- low level
    def tcp(self):
        return self.d.site_xpos[self.ix.tcp_site].copy(), mat_to_quat(self.d.site_xmat[self.ix.tcp_site].reshape(1, 3, 3))[0]

    def part(self):
        pq = self.ix.part_qpos
        return self.d.qpos[pq:pq + 3].copy(), self.d.qpos[pq + 3:pq + 7].copy()

    def step(self, steps=1):
        for _ in range(steps):
            self.d.ctrl[:self.n] = self.q_cmd
            self.d.ctrl[self.n] = self.grip
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
            self.t += 1
            self.min_dasm = min(self.min_dasm, self.g._assembly_distance())
            if not np.isfinite(self.d.qpos).all():
                raise FloatingPointError("simulation diverged")

    def ik(self, pos, quat):
        q, ok = self.solve_ik(self.m, self.ik_d, self.ix, pos, quat, q_init=self.q_cmd, rng=self.rng, restarts=2)
        return q, ok

    def move(self, pos, quat, speed=0.10, min_steps=4):
        """Straight-line TCP path (slerped orientation) from the current command pose to (pos, quat)."""
        p0, q0 = self.cmd_pose
        n = max(min_steps, int(math.ceil(np.linalg.norm(pos - p0) / (speed * self.ecfg.control_dt))))
        for k in range(1, n + 1):
            w = k / n
            q, ok = self.ik(p0 + w * (pos - p0), _slerp(q0, quat, w))
            if not ok:
                return False
            self.q_cmd = q
            self.step()
        self.cmd_pose = (pos.copy(), quat.copy())
        return True

    # ---------------------------------------------------------------------------------------- episode
    def place_part(self, spot):
        """Part on the table at `spot`: rods / pegs upright, gears flat (their assembled orientation)."""
        g = self.g
        quat = quat_mul(axis_angle_quat([0, 0, 1], self.rng.uniform(-np.pi, np.pi)), g.goal_quat)
        g._set(np.asarray(self.robot.home_q), self.robot.finger_open, np.r_[spot, 0.002], quat, self.robot.finger_open)
        mujoco.mj_forward(self.m, self.d)
        # lift the part until it no longer penetrates the table, then let it settle
        for _ in range(200):
            mujoco.mj_forward(self.m, self.d)
            if g._max_penetration() <= 0:
                break
            self.d.qpos[self.ix.part_qpos + 2] += 0.0005
        self.q_cmd = np.asarray(self.robot.home_q, float)
        self.grip = self.robot.finger_open
        self.step(25)
        self.cmd_pose = self.tcp()

    def _seated_ok(self, gr):
        """The grasp also works at the assembled pose: IK-feasible and no robot geom penetrating the fixture, board or
        table with the part seated (e.g. fingertips below the fixture top for a grasp too deep on the part)."""
        g = self.g
        tp, tq, half = g._world_grasp(g.goal_pos, g.goal_quat, gr)
        q, ok = self.ik(tp, tq)
        if not ok:
            return False
        d = self.ik_d
        d.qpos[self.ix.arm_qpos] = q
        d.qpos[self.ix.finger_qpos] = _orig.finger_q_for(half)
        d.qpos[self.ix.part_qpos:self.ix.part_qpos + 3] = g.goal_pos
        d.qpos[self.ix.part_qpos + 3:self.ix.part_qpos + 7] = g.goal_quat
        mujoco.mj_forward(self.m, d)
        for c in d.contact[:d.ncon]:
            robot = (self.m.geom_contype[c.geom1] | self.m.geom_contype[c.geom2]) & (ARM | GRIP)
            part = c.geom1 in g.part_geoms or c.geom2 in g.part_geoms
            if robot and not part and c.dist < 0:
                return False
        return True

    def grasp(self):
        """A grasp of the settled part with the approach within 15 deg of straight down that is also feasible with
        the part seated (what a planner would choose; the scripted insertion does not regrasp)."""
        part_pos, part_quat = self.part()
        kind = "axial_top" if self.g.task.part_asset in _orig.PRISM else None
        for _ in range(400):
            gr = self.g._down_grasp(part_pos, part_quat, kind=kind, cone=math.radians(15))
            if gr is None:
                continue
            tp, tq, half = self.g._world_grasp(part_pos, part_quat, gr)
            if self.ik(tp, tq)[1] and self.ik(tp - quat_to_mat(tq)[:, 2] * 0.06, tq)[1] and self._seated_ok(gr):
                return tp, tq, half
        return None

    def _held(self):
        """Part pose in the TCP frame (position, rotation)."""
        pp, pq = self.part()
        tcp_p, tcp_q = self.tcp()
        Rt = quat_to_mat(tcp_q)
        return Rt.T @ (pp - tcp_p), Rt.T @ quat_to_mat(pq)

    def run(self, spot):
        g, out = self.g, dict(spot=list(spot))
        self.place_part(spot)
        gr = self.grasp()
        if gr is None:
            return dict(out, stage="grasp_ik", success=False)
        tp, tq, half = gr
        approach = quat_to_mat(tq)[:, 2]
        if not self.move(tp - approach * 0.06, tq) or not self.move(tp, tq, speed=0.04):
            return dict(out, stage="approach_ik", success=False)
        self.grip = self.ecfg.grip_close
        self.step(15)
        p0, R0 = self._held()
        lift = tp + np.array([0, 0, 0.10])
        if not self.move(lift, tq, speed=0.06):
            return dict(out, stage="lift_ik", success=False)
        self.step(5)
        p1, R1 = self._held()
        slip = float(np.linalg.norm(p1 - p0))
        turn = math.degrees(math.acos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
        if len(self.g._contacts()) < 2 or slip > 0.01 or turn > 10:
            return dict(out, stage="lost_in_lift", slip=round(slip, 4), turn_deg=round(turn, 1), success=False)
        # in-hand part pose -> TCP pose that puts the part at its assembled pose
        pp, pq = self.part()
        tcp_p, tcp_q = self.tcp()
        Rp, Rt = quat_to_mat(pq), quat_to_mat(tcp_q)
        rel_p, rel_R = Rp.T @ (tcp_p - pp), Rp.T @ Rt
        goal_R = quat_to_mat(g.goal_quat)
        axis = quat_to_mat(g.fix_quat)[:, 2]
        goal_tcp_p = g.goal_pos + goal_R @ rel_p
        goal_tcp_q = mat_to_quat((goal_R @ rel_R)[None])[0]
        # the gripper's yaw about the fixture axis is free for round parts; keep the measured one otherwise
        above = goal_tcp_p + axis * (g.depth + 0.04)
        if not self.move(np.r_[above[:2], max(above[2], lift[2])], goal_tcp_q, speed=0.10):
            return dict(out, stage="transport_ik", slip=slip, success=False)
        if not self.move(above, goal_tcp_q, speed=0.05):
            return dict(out, stage="transport_ik", slip=slip, success=False)
        self.step(10)
        # insertion, closed loop on the true part pose: each step the TCP target is the one that puts the part (as
        # it is held now) at height h above its assembled pose; an integral term on the part's lateral error
        # removes the servo offset. h decreases while the part is aligned with the fixture axis: at 10 mm/s within
        # 0.5 mm down to 3 mm above the entry, then at 4 mm/s within 0.2 mm; if the part is pushed but has not sunk
        # for 1 s (jammed on the entry), h goes back up to 3 mm above the part to realign
        h, I, t_ins = g.depth + 0.04, np.zeros(3), self.t
        dt = self.ecfg.control_dt
        best_z, t_best = np.inf, self.t
        while self.t - t_ins < int(12.0 / dt):
            pp, pq = self.part()
            tcp_p, tcp_q = self.tcp()
            Rp = quat_to_mat(pq)
            rel_p, rel_R = Rp.T @ (tcp_p - pp), Rp.T @ quat_to_mat(tcp_q)
            part_des = g.goal_pos + axis * h
            lat = part_des - pp
            lat -= axis * (lat @ axis)
            I = I + 0.3 * lat
            z = float((pp - g.goal_pos) @ axis)
            if z < best_z - 0.0005:
                best_z, t_best = z, self.t
            near = z < g.depth + 0.003
            if near and h < z - 0.001 and self.t - t_best > int(1.0 / dt) and z > 0.002:
                h, best_z, t_best = z + 0.003, z, self.t
            elif np.linalg.norm(lat) < (0.0002 if near else 0.0005):
                h = max(h - (0.004 if near else 0.010) * dt, -0.003)
            q, ok = self.ik(part_des + goal_R @ rel_p + I, mat_to_quat((goal_R @ rel_R)[None])[0])
            if not ok:
                return dict(out, stage="insert_ik", slip=slip, success=False)
            self.q_cmd = q
            self.step()
            if self.min_dasm < self.ecfg.success_threshold:
                break
        d_final = float(g._assembly_distance())
        return dict(out, stage="done", slip=round(slip, 4), d_asm_mm=round(1e3 * d_final, 2),
                    min_d_asm_mm=round(1e3 * self.min_dasm, 2), success=bool(self.min_dasm < self.ecfg.success_threshold),
                    insert_s=round((self.t - t_ins) * self.ecfg.control_dt, 2), sim_s=round(self.t * self.ecfg.control_dt, 2))


def check(task, robot="rebot", episodes=4, seed=0):
    res = []
    for e in range(episodes):
        s = Scripted(task, robot, seed=seed + e)
        t0 = time.time()
        try:
            r = s.run(SPOTS[e % len(SPOTS)])
        except FloatingPointError as ex:
            r = dict(stage="diverged", success=False, error=str(ex))
        r["wall_s"] = round(time.time() - t0, 1)
        res.append(r)
    return res


def main(argv=None):
    from ..tasks import resolve_tasks
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="rebot")
    ap.add_argument("--tasks", default="pegs+rods+gears")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from multiprocessing import Pool
    tasks = resolve_tasks(a.tasks)
    with Pool(min(len(tasks), 12)) as p:
        out = p.starmap(check, [(t, a.robot, a.episodes, a.seed) for t in tasks])
    for t, r in zip(tasks, out):
        ok = sum(x["success"] for x in r)
        print(json.dumps(dict(task=t, success=f"{ok}/{len(r)}", episodes=r)), flush=True)


if __name__ == "__main__":
    main()
