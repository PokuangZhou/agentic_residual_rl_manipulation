#!/bin/bash
# Train and evaluate pose predictors one after another.
#
#   ./run_queue.sh FAMILY:CAMERAS ...
#
# FAMILY is pegs, rods or gears; CAMERAS is wrist, closeup and/or global joined by '+', optionally followed by
# '+tactile'. Examples:
#   ./run_queue.sh rods:wrist+global+tactile rods:wrist+closeup+tactile
#   CUDA_VISIBLE_DEVICES=1 ./run_queue.sh gears:wrist+global+tactile      # one queue per GPU
#   TRAIN_ARGS="--grad-checkpoint off" ./run_queue.sh ...                 # extra options for pose_predictor.train
#
# Each run trains for 30k updates into runs/FAMILY_CAMERAS/ (log: runs/FAMILY_CAMERAS.log), then runs the closed-loop
# evaluation on 20 seeds x 32 trials per task, with the true-pose reference on the same episodes
# (runs/FAMILY_CAMERAS/eval.json). Runs that already have eval.json are skipped. Status lines go to runs/queue.log.
# Activate the environment first (source ../.venv/bin/activate).
set -u
cd "$(dirname "$0")"
mkdir -p runs
Q=runs/queue.log
gpu=${CUDA_VISIBLE_DEVICES:-all}

for spec in "$@"; do
  fam=${spec%%:*}; cams=${spec#*:}; tac=""
  case $cams in *+tactile) cams=${cams%+tactile}; tac="--tactile" ;; esac
  case $fam in pegs|rods|gears) ;; *) echo "unknown family in '$spec'" >&2; exit 1 ;; esac
  for c in ${cams//+/ }; do
    case $c in wrist|closeup|global) ;; *) echo "unknown camera '$c' in '$spec'" >&2; exit 1 ;; esac
  done
  name=${fam}_${cams}${tac:++tactile}; R=runs/$name
  if [ -f "$R/eval.json" ]; then echo "$(date +%F_%T) [gpu $gpu] skip  $name (done)" >> $Q; continue; fi
  echo "$(date +%F_%T) [gpu $gpu] start $name" >> $Q
  # shellcheck disable=SC2086
  python -m pose_predictor.train --run-dir "$R" --tasks "$fam" --cameras "$cams" $tac --updates 30000 ${TRAIN_ARGS:-} \
      > "$R.log" 2>&1 \
    && python -m pose_predictor.evaluate --predictor "$R/predictor.pt" --out "$R/eval.json" --seeds 20 --reference \
      >> "$R.log" 2>&1
  echo "$(date +%F_%T) [gpu $gpu] done  $name exit $?" >> $Q
done
echo "$(date +%F_%T) [gpu $gpu] QUEUE_DONE" >> $Q
