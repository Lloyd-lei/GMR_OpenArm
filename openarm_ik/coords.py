"""
Coordinate system transforms between SMPL-X, MuJoCo, and Meta Quest.

Convention summary
------------------
  SMPL-X :  X = right,   Y = up,       Z = forward
  MuJoCo :  X = forward,  Y = left,    Z = up
  Quest  :  X = right,   Y = up,       Z = backward   (OpenGL)

Mapping (SMPL → MuJoCo):
  mj_x = smpl_z,  mj_y = smpl_x,  mj_z = smpl_y
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Pre-computed rotation: Y-up (SMPL) → Z-up (MuJoCo)
_R_YUP_TO_ZUP = Rot.from_matrix(np.array([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
], dtype=np.float64))


def smpl_to_mujoco(pos: np.ndarray) -> np.ndarray:
    """Convert a single 3D position from SMPL Y-up to MuJoCo Z-up."""
    return _R_YUP_TO_ZUP.apply(np.asarray(pos, dtype=np.float64))


def smpl_to_mujoco_batch(positions: np.ndarray) -> np.ndarray:
    """Convert an (N, 3) array from SMPL Y-up to MuJoCo Z-up."""
    return _R_YUP_TO_ZUP.apply(np.asarray(positions, dtype=np.float64))


def shoulder_local_targets(
    keypoints_yup: dict,
    robot_left_shoulder: np.ndarray,
    robot_right_shoulder: np.ndarray,
    arm_scale: float,
) -> dict:
    """
    Shoulder-local mapping for arm keypoints.

    Computes each arm target as a scaled offset from the SMPL shoulder,
    then applies it from the corresponding robot shoulder position.
    This eliminates torso-proportion mismatch between human and robot.

    Parameters
    ----------
    keypoints_yup : dict
        SMPL joint positions in Y-up frame. Must include
        ``left_shoulder``, ``right_shoulder``, and at least one of
        ``left_wrist``, ``left_elbow``, ``right_wrist``, ``right_elbow``.
    robot_left_shoulder, robot_right_shoulder : (3,) arrays
        Robot shoulder positions in MuJoCo Z-up frame.
    arm_scale : float
        Multiplier applied to each arm offset vector.

    Returns
    -------
    dict : {joint_name: target_position_zup}
    """
    kp_zup = {
        name: smpl_to_mujoco(pos)
        for name, pos in keypoints_yup.items()
    }

    l_sh = kp_zup["left_shoulder"]
    r_sh = kp_zup["right_shoulder"]

    targets = {}

    for name in ("left_wrist", "left_elbow"):
        if name in kp_zup:
            offset = (kp_zup[name] - l_sh) * arm_scale
            targets[name] = robot_left_shoulder + offset

    for name in ("right_wrist", "right_elbow"):
        if name in kp_zup:
            offset = (kp_zup[name] - r_sh) * arm_scale
            targets[name] = robot_right_shoulder + offset

    return targets
