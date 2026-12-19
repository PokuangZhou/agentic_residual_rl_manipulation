"""AssembleNIST rod / peg / gear tasks on GPU with mjlab + MuJoCo Warp."""
from . import warp_patches as _warp_patches

_warp_patches.apply()   # CPU-MuJoCo-equivalent implicitfast for free bodies (see warp_patches.py)
