#!/bin/bash
# One-time setup on a fresh Linux GPU machine, run from anywhere:  bash setup.sh
#   1. checks that the NVIDIA driver supports CUDA 13 (torch 2.15 and warp-lang 1.20.1 are CUDA 13 builds)
#   2. clones the two upstream repos the simulator needs into thirdparty/, at the pinned commits
#   3. creates a Python 3.12 virtual environment in .venv (with uv) and installs the pinned packages
#   4. installs the five local packages in editable mode and checks that everything imports
# Activate the environment afterwards with:  source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

# 1. driver
cuda=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}')
if [ "${cuda%%.*}" -lt 13 ]; then
  echo "The NVIDIA driver supports CUDA $cuda, but this setup needs CUDA 13 or newer (driver 580+)." >&2
  exit 1
fi
echo "NVIDIA driver: CUDA $cuda"

# 2. upstream repos (unmodified). reBot-DevArm is large; only its robot description is checked out.
mkdir -p thirdparty
if [ ! -d thirdparty/assembly-nist/.git ]; then
  git clone https://github.com/suniique/assembly-nist.git thirdparty/assembly-nist
fi
git -C thirdparty/assembly-nist checkout -q eb5d15e
if [ ! -d thirdparty/reBot-DevArm/.git ]; then
  git clone --filter=blob:none --no-checkout https://github.com/Seeed-Projects/reBot-DevArm.git thirdparty/reBot-DevArm
  git -C thirdparty/reBot-DevArm sparse-checkout set Rebot_Arm_description/DM
fi
git -C thirdparty/reBot-DevArm checkout -q c692697

# 3. Python environment
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -r requirements-lock.txt

# 4. local packages
uv pip install --no-deps -e thirdparty/assembly-nist -e mjlab_nist -e simple_tactile -e pose_predictor -e r1d_nist
python - <<'EOF'
import torch, warp, mujoco, mujoco_warp, mjlab
import assembly_policy, nist_mjlab, simple_tactile, pose_predictor, r1d_nist
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, "
      f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
print("setup OK")
EOF
