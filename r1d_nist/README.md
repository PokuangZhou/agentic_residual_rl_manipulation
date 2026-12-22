# r1d_nist — Unitree R1D, one arm, AssembleNIST peg task

The Unitree R1D (wheeled base, two-stage lift, waist, two 7-DoF arms with Dex1 parallel grippers, pan/tilt head)
set up for the peg-insertion task with one active arm, and two reachability studies: where to put the board for
**one arm** (the right; `placement.py`), and **two arms** with the robot centred on the board, each arm working its
half, the lift and the waist used as DoFs (`zones.py`).

```
assets/r1d_description/   URDF + STL meshes from unitree_ros (BSD-3, SOURCE.md: commit, date)
r1d_nist/robot.py         MJCF of the task scene with the R1D (build_xml(task, Placement(...)))
r1d_nist/ik.py            7-DoF DLS IK (active-set joint limits), straight-down and tilted grasps, collision check
r1d_nist/placement.py     reachability sweep over board placements -> results/placements.csv
r1d_nist/merge.py         merge sweep CSVs (later rows replace earlier ones)
r1d_nist/make_table.py    results/placements_all.csv (+ placements_refined.csv) -> results/PLACEMENTS.md
r1d_nist/preview.py       render a placement (P16 seated + a pickup pose)
r1d_nist/zones.py         two-arm zone sweep (arm x distance x lift x waist) -> results/zones.jsonl
r1d_nist/zones_report.py  results/zones.jsonl -> results/ZONES.md
r1d_nist/lines.py         insertion lines of every rod / peg / gear socket per arm (in the P16 scene)
r1d_nist/reach_diag.py    the same in each task's own scene, straight / tilted <= 45 / 75 deg -> results/reach_27cm.*
results/                  placements.csv, PLACEMENTS.md, zones.jsonl, ZONES.md, reach_27cm.*, preview images
```

Run in the `mjlab-nist` conda env from this folder (it uses `assembly_policy` for the task scenes). What produced
`results/` (2026-12-21, ~35 min on 18 cores in total):

```bash
python -m r1d_nist.placement --workers 18 --out results/placements.csv            # grid: 441 placements
python -m r1d_nist.placement --workers 18 --fwd 0.15 0.20 --out results/placements_close.csv
python -m r1d_nist.placement --workers 16 --only <16 best fwd,lat,shoulder> --out results/placements_top_maps.csv
python -m r1d_nist.merge results/placements.csv results/placements_close.csv results/placements_top_maps.csv \
    --out results/placements_all.csv
python -m r1d_nist.placement --workers 18 --pick-seeds 30 --only <18 practical candidates> \
    --out results/placements_refined.csv                                           # re-check with more IK seeds
python -m r1d_nist.make_table                                                      # -> results/PLACEMENTS.md
MUJOCO_GL=egl python -m r1d_nist.preview --fwd 0.30 --lat -0.20 --shoulder 0.35 --pick 0.41 -0.10 \
    --out results/preview_placement1.png
# two-arm zones (2026-12-22, 18 min on 22 cores): 224 evaluations
python -m r1d_nist.zones --workers 22 --out results/zones.jsonl
python -m r1d_nist.zones_report                                                    # -> results/ZONES.md
```

## Robot model (robot.py)

* Kinematics, joint ranges, inertials and meshes from `r1d.urdf`, compiled by MuJoCo with `fusestatic` off
  (MuJoCo's XML export of a fused spec drops the fixed-joint offsets: the lift mount ended up 0.13 m off).
* Active: `joint1..joint7` = shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw of the arm
  `Placement.side` (default right; the left arm is its exact mirror image: `MIRROR`, `home_q(side)`), plus the Dex1
  fingers (`finger_joint1/2`, opening per finger in metres; the pad faces sit exactly at ±opening from the gripper
  axis, measured by ray casts on the finger meshes). Names follow `mjlab_nist/nist_mjlab/robots` (reBot, Franka).
* Locked and baked into the body poses: wheels, casters, lift (half per stage, from `Placement.shoulder`), waist
  (`Placement.waist_yaw`, default 0), head (0.55 rad down), the other arm (hanging beside the body, behind the
  shoulder). The lift and the waist are real DoFs of the robot (lift 2 x 0.425 m at 0.04 m/s per stage, waist
  ±150°); the studies treat each value as a separate model.
* TCP on the gripper axis 10 mm behind the fingertips (as the reBot and Franka TCPs).
* Collision: convex hulls of the URDF meshes for the arm and the Dex1 housing; boxes for the fingers (the finger
  meshes include the rack inside the housing, whose hull would fill the gap between the fingers) with thin pads on
  the inner faces; the static body is ENV for the arm. The waist is welded to the world after locking, so MuJoCo's
  parent–child filter no longer separates it from the shoulder: explicit excludes.
* Table: the original infinite table plane becomes a 0.8 × 1.2 m box (no legs), plus a floor.
* PD servos from the joint-space inertia (20 rad/s, damping ratio 1; `servo_gains`), torque limits from the URDF,
  gravity compensation on the arm; gripper servo as the original.

## Placement study

Full table: `results/PLACEMENTS.md`; picture of the best one: `results/preview_placement1.png`.

* Best practical placement: board centre **30 cm ahead** of the waist axis (board edge 4 cm in front of the chest),
  **20 cm to the right**, table top **35 cm below the right shoulder** (lift 0.59 m at a 0.75 m table). All four peg
  sockets are reached with the gripper straight down, and a peg at any yaw can be picked up over 72 % of the
  loose-start area with the approach tilted up to 45° (52 % strictly vertical): the near rows; the far row, 18 cm
  beyond the board centre, is out of reach.
* No placement covers the whole loose area at every peg yaw (max ~72 %), and each socket accepts the peg with only
  one grasp direction. The cause is the wrist: pitch is only ±30°, so near-vertical grasps cover a narrow band of
  gripper yaws. Tilting the approach about the closing axis (the peg stays vertical) widens it: pickup coverage
  rises by up to ~30 points at the lower table drops (30–35 cm).
* Moving the board closer (edge under the chest) reaches more, but is impractical: the torso hangs 0–2 cm above the
  table and the head camera loses the near board.

## Two-arm zone study

Full report: `results/ZONES.md`; picture: `results/zones_check_27cm.png`. Robot centred on the board (lat 0); the
right arm works y <= +0.04, the left arm y >= -0.04; 10 x 11 grid (4 cm) over the loose area; every peg pose
(lying / standing, every yaw) must have a grasp; all four socket lines per arm.

* Front-to-back is reachable when the lift moves between grasps and the waist turns up to 20°: 100 % of the loose
  area at board distances 24, 27 and 30 cm (board centre ahead of the waist axis; 33 cm needs 40°). With the lift
  fixed at one height the best is 87 % (24 cm) / 82 % (27 cm) / 79 % (30 cm); with the lift free and the waist
  straight 100 % / 90 % / 87 %: the far row (x 0.68) needs the waist turn beyond 24 cm.
* The lift must travel: near rows want the shoulder 40–50 cm above the table, the far rows 20–35 cm (15–25 cm of
  lift, 2–6 s at the URDF speed).
* Each arm reaches all four socket lines (with the lift free), so the arm on the peg's side can carry it to any
  socket: no hand-over. Several sockets accept only one grasp family per arm; whether the pickup grasp can always
  match it (rectangular pegs) is not checked yet.
* The other arm is parked beside the body in these models; a training scene would hold it above its own zone.
* Rod and gear sockets at 27 cm (`reach_diag.py`, each task's own scene): both arms reach every rod, peg and gear
  insertion line straight down, from the seated grasp to 10 cm above, at 10–23 of the 24 lift x waist settings.
  Round parts need the gripper yaw searched over the full circle: yaw and yaw + 180° are different arm postures
  (the wrist is not symmetric). A first check over 0–180° only wrongly showed rods and the gear unreachable.

The RL training scene built from this (board 27 cm ahead of the waist, both arms, lift and waist as policy joints)
is the `r1d` robot of `nist_mjlab` (`nist_mjlab/robots/r1d.py`, which uses this package's model).
