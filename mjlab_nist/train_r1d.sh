#!/bin/bash
# Train the two-arm Unitree R1D NIST assembly policies (privileged part pose), one family after another.
#
#   ./train_r1d.sh FAMILY ...          FAMILY: pegs, gears or rods
#   ./train_r1d.sh gears               # e.g. gears only
#   CUDA_VISIBLE_DEVICES=1 ./train_r1d.sh rods
#
# Each family trains for 10,000 PPO iterations into runs/r1d_FAMILY_eENVS/ (log: runs/r1d_FAMILY_eENVS.log;
# 8,192 worlds for pegs and rods, 4,096 for gears). Both arms are trained by one policy: every task also runs as
# "<task>@L" (left arm). Reset banks (data/banks_r1d) and the gear grasp library (data/grasps_r1d) are built first
# if missing (CPU, all cores). A stopped run resumes from its last checkpoint when started again. Status lines go
# to runs/queue_r1d.log. Activate the environment first (source ../.venv/bin/activate).
set -u
cd "$(dirname "$0")"
mkdir -p runs
Q=runs/queue_r1d.log
B=data/banks_r1d
W=${WORKERS:-$(nproc)}
gpu=${CUDA_VISIBLE_DEVICES:-all}
log() { echo "$(date +%F_%T) [gpu $gpu] $*" >> "$Q"; }

for fam in "$@"; do
  case $fam in
    pegs)  envs=8192; last=P16@L_eval.npz ;;
    rods)  envs=8192; last=R16@L_eval.npz ;;
    gears) envs=4096; last=Gl@L_eval.npz ;;
    *) echo "unknown family '$fam' (pegs, gears, rods)" >&2; exit 1 ;;
  esac
  if [ "$fam" = gears ] && [ ! -f data/grasps_r1d/gear_large.npz ]; then
    log "build grasps gears"
    python -m nist_mjlab.robots.grasps --robot r1d --tasks gears --workers "$W" >> "$B/build_grasps.log" 2>&1 < /dev/null
    rc=$?; log "grasps gears exit $rc"
  fi
  if [ ! -f "$B/$last" ]; then
    log "build banks $fam ($W workers)"
    python -m nist_mjlab.build_banks --robot r1d --tasks "$fam" --workers "$W" >> "$B/build_$fam.log" 2>&1 < /dev/null
    rc=$?; log "banks $fam exit $rc"
  fi
  name=r1d_${fam}_e$envs
  log "start $name ($envs envs)"
  python -m nist_mjlab.train --robot r1d --run-dir "runs/$name" --tasks "$fam" --envs "$envs" --iters 10000 \
      --keep-every 500 --save-every 50 >> "runs/$name.log" 2>&1 < /dev/null
  rc=$?; log "done  $name exit $rc"
done
log "QUEUE_DONE"
