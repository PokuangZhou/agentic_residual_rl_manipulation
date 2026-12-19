# agentic_residual_rl_manipulation

Pose predictors for the reBot B601-DM NIST assembly policies (pegs, rods, gears). The RL policies were trained with the
part's true pose (`part_p`, `part_q`) as input; a predictor estimates that pose from RGB cameras (optionally plus a
finger tactile map), the gripper state and the task id, and the frozen policies then run on the predicted pose only.

## Layout

| Folder | What it is |
|---|---|
| `mjlab_nist/` | GPU (mjlab + MuJoCo Warp) port of the NIST assembly tasks: environment, task scenes, reBot model (`nist_mjlab/`), reBot start states and grasps (`data/`), and the three frozen reBot policies (`runs/*/model_010000.pt`) |
| `pose_predictor/` | The predictor: cameras, model, symmetry-aware loss and pose canonicalizer, online DAgger training, closed-loop evaluation, tests, `run_queue.sh` |
| `simple_tactile/` | Binary 32 × 32 raycast tactile map on one gripper finger |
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
