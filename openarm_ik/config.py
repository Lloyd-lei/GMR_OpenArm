"""
Robot-specific constants and tunable IK parameters.

See docs/TECHNICAL.md for derivation details.

Supports both OpenArm (original) and OpenArmX (v10 hardware upgrade).
Default: OpenArmX with optimized parameters.
"""

import numpy as np
from pathlib import Path

# ─── paths ────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GMR_DIR = PROJECT_ROOT / "third_party" / "GMR"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BODY_MODEL_DIR = str(GMR_DIR / "assets" / "body_models")

# Robot model paths
OPENARM_XML = str(GMR_DIR / "assets" / "openarm" / "openarm_bimanual.xml")
OPENARMX_XML = str(ASSETS_DIR / "openarmx_bimanual.xml")

# Default robot model
DEFAULT_ROBOT = "openarmx"


# ═══════════════════════════════════════════════════════════════════════
# Robot-specific configurations
# ═══════════════════════════════════════════════════════════════════════

ROBOT_CONFIGS = {
    "openarm": {
        "xml": OPENARM_XML,
        "arm_scale": 1.10,
        "prefix": "openarm",
        # OpenArm: shoulder_width=0.186m, arm_length=0.440m
    },
    "openarmx": {
        "xml": OPENARMX_XML,
        "arm_scale": 1.20,
        "prefix": "openarmx",
        # OpenArmX: shoulder_width=0.178m, arm_length=0.578m (max extension)
        # ARM_SCALE=1.20 optimized for:
        #   - Average wrist error: 12.5cm
        #   - Initial J4 (elbow): ~6° left, ~3° right
        #   - Clapping minimum distance: 11.8cm
    },
}


def get_robot_xml(robot: str = None) -> str:
    """Get the MuJoCo XML path for the specified robot."""
    robot = robot or DEFAULT_ROBOT
    if robot not in ROBOT_CONFIGS:
        raise ValueError(f"Unknown robot: {robot}. Use 'openarm' or 'openarmx'.")
    return ROBOT_CONFIGS[robot]["xml"]


def get_arm_scale(robot: str = None) -> float:
    """Get the optimal ARM_SCALE for the specified robot."""
    robot = robot or DEFAULT_ROBOT
    return ROBOT_CONFIGS.get(robot, {}).get("arm_scale", 1.10)


def get_ik_targets(robot: str = None) -> dict:
    """Get IK target mapping for the specified robot."""
    robot = robot or DEFAULT_ROBOT
    prefix = ROBOT_CONFIGS.get(robot, {}).get("prefix", "openarmx")
    return {
        "left_wrist":  (f"{prefix}_left_link7",  100.0),
        "left_elbow":  (f"{prefix}_left_link4",   20.0),
        "right_wrist": (f"{prefix}_right_link7", 100.0),
        "right_elbow": (f"{prefix}_right_link4",  20.0),
    }


def get_shoulder_bodies(robot: str = None) -> tuple:
    """Get shoulder body names for the specified robot."""
    robot = robot or DEFAULT_ROBOT
    prefix = ROBOT_CONFIGS.get(robot, {}).get("prefix", "openarmx")
    return f"{prefix}_left_link1", f"{prefix}_right_link1"


# ─── SMPL body shape override ────────────────────────────────────────
# Reshapes SMPL-X to narrow shoulders and short arms.
# This allows ARM_SCALE to stretch targets to robot's reachable space.
#
# Default SMPL-X: shoulder_width=0.316m, arm_length=0.510m
# With these betas: shoulder_width=0.187m, arm_length=0.445m
#
# Works well for both OpenArm and OpenArmX.

OPENARM_BETAS = np.array(
    [-2.6, -3.7, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32
)

# ─── arm scaling (legacy, use get_arm_scale() instead) ───────────────
# For OpenArmX: 1.20 is optimal
# For OpenArm: 1.10 is optimal

DEFAULT_ARM_SCALE = 1.20  # Default for OpenArmX

# ─── IK target mapping (legacy, use get_ik_targets() instead) ───────

IK_TARGETS = {
    "left_wrist":  ("openarmx_left_link7",  100.0),
    "left_elbow":  ("openarmx_left_link4",   20.0),
    "right_wrist": ("openarmx_right_link7", 100.0),
    "right_elbow": ("openarmx_right_link4",  20.0),
}

# ─── joint regularization ───────────────────────────────────────────
# (qpos_index, neutral_value, weight)
# Soft constraints pulling rotation joints toward neutral.
# Prevents unnatural upper-arm and forearm twisting.

JOINT_REGULARIZATION = [
    (2,  0.0, 1.5),    # left  J3 — upper arm rotation
    (11, 0.0, 1.5),    # right J3 — upper arm rotation
    (4,  0.0, 1.0),    # left  J5 — forearm rotation
    (13, 0.0, 1.0),    # right J5 — forearm rotation
]

# ─── IK solver parameters ───────────────────────────────────────────

IK_STEP_SIZE = 0.05        # gradient step multiplier (alpha)
IK_DAMPING = 0.01          # damped least-squares regularization
IK_MAX_DQ = 0.15           # per-iteration joint angle clamp (rad)
IK_MAX_ITER = 600          # warm-start iterations
IK_MAX_ITER_MULTISTART = 800
IK_CONVERGENCE = 1e-6      # weighted squared error threshold
IK_MULTISTART_THRESHOLD = 0.06  # wrist error (m) that triggers multi-start

# ─── multi-start seed configurations ────────────────────────────────
# (J1_left, J2_left, J4_left) — right arm is mirrored automatically.

SEED_CONFIGS = [
    ( 1.05, -3.3,  1.6),   # arms forward, elbow bent
    ( 0.0,   0.0,  0.0),   # default / arms outward
    ( 1.05, -3.3,  0.0),   # arms forward, straight
    (-1.0,  -1.5,  1.2),   # arms down-ish
    ( 0.5,  -2.0,  2.0),   # arms forward, elbow more bent
]

# ─── robot shoulder body names (legacy, use get_shoulder_bodies()) ───

LEFT_SHOULDER_BODY = "openarm_left_link1"
RIGHT_SHOULDER_BODY = "openarm_right_link1"
