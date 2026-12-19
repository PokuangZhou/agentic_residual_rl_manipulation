"""pose_predictor: estimate the part pose from RGB cameras (and tactile) for the frozen NIST assembly policies."""
from .cameras import CAMERAS, CameraRig, CameraRigCfg

__all__ = ["CAMERAS", "CameraRig", "CameraRigCfg"]
