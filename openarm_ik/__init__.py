"""
openarm_ik — SMPL → OpenArm retargeting package.

package entry

Pipeline:  Meta Quest 3 → SMPL params → [this package] → ROS2 joint commands
"""

from .retargeter import OpenArmRetargeter
from .smpl_loader import load_smplx, convert_quest_recording
from .config import OPENARM_BETAS, DEFAULT_ARM_SCALE

__all__ = [
    "OpenArmRetargeter",
    "load_smplx",
    "convert_quest_recording",
    "OPENARM_BETAS",
    "DEFAULT_ARM_SCALE",
]
