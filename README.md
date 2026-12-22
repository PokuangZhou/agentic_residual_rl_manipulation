# agentic_residual_rl_manipulation

Pose predictors for the reBot B601-DM NIST assembly policies (pegs, rods, gears). The RL policies were trained with the
part's true pose (`part_p`, `part_q`) as input; a predictor estimates that pose from RGB cameras (optionally plus a
finger tactile map), the gripper state and the task id, and the frozen policies then run on the predicted pose only.

Also: RL training of the same tasks with the two-arm **Unitree R1D** (privileged part pose), see
[Unitree R1D](#unitree-r1d-two-arm-rl-training).

## Layout

| Folder | What it is |
|---|---|
| `mjlab_nist/` | GPU (mjlab + MuJoCo Warp) port of the NIST assembly tasks: environment, task scenes, reBot model (`nist_mjlab/`), reBot start states and grasps (`data/`), and the three frozen reBot policies (`runs/*/model_010000.pt`) |
| `pose_predictor/` | The predictor: cameras, model, symmetry-aware loss and pose canonicalizer, online DAgger training, closed-loop evaluation, tests, `run_queue.sh` |
| `simple_tactile/` | Binary 32 × 32 raycast tactile map on one gripper finger |
| `r1d_nist/` | Unitree R1D model (URDF + meshes from unitree_ros, BSD-3, `assets/r1d_description/`), IK and the reach studies that chose the board placement (`results/`) |
| `thirdparty/` | Not in git: created by `setup.sh` from two unmodified upstream repos at pinned commits ([assembly-nist](https://github.com/suniique/assembly-nist) `eb5d15e`, [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) `c692697`) |

## Requirements

- Linux with an NVIDIA GPU and a driver that supports **CUDA 13** (driver 580 or newer; check `nvidia-smi`).
- GPU memory per run at the default 1,024 simulated worlds: about 29.4 GB with the global camera, about 18 GB with
  wrist + close-up.
- About 6 GB host RAM and one CPU core per run.
- Internet access during setup (GitHub, PyPI).

## Setup

```bash
bash setup.sh                 # thirdparty/ clones, .venv (Python 3.12, pinned packages), editable installs
source .venv/bin/activate
pytest pose_predictor/tests   # quick check of the predictor (GPU needed)
```

`requirements-lock.txt` pins every package to the versions the results were produced with (torch 2.15.0,
mujoco / mujoco-warp 3.11.0, warp-lang 1.20.1, mjlab 1.6.1).

## Running

```bash
cd pose_predictor
./run_queue.sh rods:wrist+global+tactile rods:wrist+closeup+tactile
```

Each run trains for 30k updates into `runs/FAMILY_CAMERAS/`, then evaluates the frozen policy on 20 seeds × 32 trials
per task with the predicted pose and, on the same episodes, with the true pose (`runs/FAMILY_CAMERAS/eval.json`).
Runs that already have `eval.json` are skipped, so a stopped queue can be restarted with the same command.

On a machine with several GPUs, run one queue per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 nohup ./run_queue.sh rods:wrist+global+tactile  > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup ./run_queue.sh gears:wrist+global+tactile > /dev/null 2>&1 &
```

Progress:

```bash
cat runs/queue.log                       # start / done lines of every queue
tail -1 runs/rods_wrist+global+tactile/log.jsonl
tensorboard --logdir runs
```

Extra training options go through `TRAIN_ARGS`, for example `TRAIN_ARGS="--envs 512"`. Gradient checkpointing turns
on automatically for cameras above 128 px (the global camera); it gives identical gradients and only saves memory.

## Results to copy back

For each run: `runs/NAME/eval.json`, `runs/NAME/config.json`, `runs/NAME/log.jsonl`, `runs/NAME.log` and, to keep the
trained predictor, `runs/NAME/predictor.pt`.

## Unitree R1D (two-arm RL training)

The R1D stands centred behind the board, board centre 27 cm ahead of its waist axis. A part starting on the right
half is handled by the right arm, on the left half by the left arm. Each arm's policy chain is the lift, the waist
and its 7 arm joints, plus the Dex1 gripper; the idle arm holds a pose beside the body. One policy learns both arms:
every task also runs as `<task>@L` (left arm). The policy sees the part's true pose (privileged), as the reBot
policies did. The robot model is `mjlab_nist/nist_mjlab/robots/r1d.py` (robot name `r1d`).

Reset banks (pegs, gears, rods, both arms) and the gear grasp library are in `mjlab_nist/data/banks_r1d` and
`mjlab_nist/data/grasps_r1d`; the script rebuilds any that are missing.

```bash
source .venv/bin/activate
cd mjlab_nist
nohup ./train_r1d.sh gears > /dev/null 2>&1 &          # or: pegs, rods, or several in a row
cat runs/queue_r1d.log                                 # start / done lines
grep '^it' runs/r1d_gears_e4096.log | tail -3          # training progress
```

| Family | Worlds | Iterations | Time on an RTX 5090 (estimate) |
|---|---|---|---|
| Pegs | 8,192 | 10,000 | ~7.5 h |
| Rods | 8,192 | 10,000 | ~8 h |
| Gears | 4,096 | 10,000 | ~33 h (gears simulate 6–8x slower: 80 substeps per control step) |

On an RTX 6000 Ada / L40S expect about 1.4–1.6x these times. Every 500 iterations a checkpoint is kept and
evaluated (`runs/r1d_FAMILY_eENVS/eval/model_*.json`). A stopped run resumes from its last checkpoint when the
script is started again.

Results to copy back per family: `runs/r1d_FAMILY_eENVS/` (`model_010000.pt`, `eval/`, `log.jsonl`, `config.json`)
and `runs/r1d_FAMILY_eENVS.log`.

