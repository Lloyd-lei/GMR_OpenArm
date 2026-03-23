"""
SMPL / SMPL-X data loading and format conversion.

Handles:
  - Standard SMPL-X .npz files (from GMR pipeline)
  - Meta Quest SMPL recordings (72-dim poses → SMPL-X conversion)
  - Optional body-shape override (custom betas)
"""

import sys
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot

from . import config as cfg

# GMR utilities are needed for keypoint extraction
sys.path.insert(0, str(cfg.GMR_DIR))


def load_smplx(
    npz_path: str,
    body_model_dir: str = cfg.BODY_MODEL_DIR,
    tgt_fps: int = 30,
    custom_betas: np.ndarray | None = None,
) -> tuple[list, float, float]:
    """
    Load an SMPL-X motion file and extract per-frame keypoints.

    Parameters
    ----------
    npz_path : str
        Path to ``.npz`` with keys ``pose_body``, ``root_orient``,
        ``trans``, ``betas``, ``gender``.
    body_model_dir : str
        Directory containing SMPL-X body model files.
    tgt_fps : int
        Target output framerate (resamples if source differs).
    custom_betas : (10,) array, optional
        Override body shape.  When provided, joint rotations are preserved
        but joint **positions** are recomputed with the new body.

    Returns
    -------
    frames : list of dict
        Per-frame body keypoints ``{name: (position, quaternion)}``.
    fps : float
        Actual output framerate.
    human_height : float
        Estimated human height in meters.
    """
    import torch
    import smplx as smplx_lib
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast

    data = np.load(npz_path, allow_pickle=True)
    body_model = smplx_lib.create(
        body_model_dir, "smplx",
        gender=str(data["gender"]),
        use_pca=False,
    )

    num_frames = data["pose_body"].shape[0]
    n_model = body_model.num_betas

    betas_tensor = _prepare_betas(
        custom_betas if custom_betas is not None else data["betas"],
        n_model,
    )

    smplx_output = body_model(
        betas=betas_tensor,
        global_orient=torch.tensor(data["root_orient"]).float(),
        body_pose=torch.tensor(data["pose_body"]).float(),
        transl=torch.tensor(data["trans"]).float(),
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        return_full_pose=True,
    )

    beta_0 = (custom_betas[0] if custom_betas is not None
              else float(np.ravel(data["betas"])[0]))
    human_height = 1.66 + 0.1 * beta_0

    frames, fps = get_smplx_data_offline_fast(
        data, body_model, smplx_output, tgt_fps=tgt_fps
    )
    return frames, fps, human_height


def convert_quest_recording(
    npz_path: str,
    output_path: str | None = None,
) -> str:
    """
    Convert a Meta Quest SMPL recording to SMPL-X format.

    Meta Quest captures use SMPL (72-dim ``poses``) with Z pointing backward.
    This function:
      1. Splits ``poses`` → ``root_orient`` (3) + ``pose_body`` (63, padded to 63)
      2. Applies 180° Y-rotation to fix Z-backward → Z-forward
      3. Saves as SMPL-X compatible ``.npz``

    Parameters
    ----------
    npz_path : str
        Path to Quest recording ``.npz``.
    output_path : str, optional
        Where to save the converted file.  Defaults to
        ``<parent>/smplx_motion.npz``.

    Returns
    -------
    str : path to the saved SMPL-X ``.npz``.
    """
    data = np.load(npz_path, allow_pickle=True)
    poses = data["poses"]         # (T, 72) — SMPL format
    trans = data["trans"]         # (T, 3)
    num_frames = poses.shape[0]

    root_orient = poses[:, :3]    # first 3 dims
    body_pose_63 = poses[:, 3:66] # next 63 dims (21 joints × 3)

    # Fix coordinate system: Quest Z is backward
    Ry_180 = Rot.from_euler("y", 180, degrees=True)
    for i in range(num_frames):
        r = Rot.from_rotvec(root_orient[i])
        root_orient[i] = (Ry_180 * r).as_rotvec()
        trans[i] = Ry_180.apply(trans[i])

    fps_val = _infer_fps(data, num_frames)

    if output_path is None:
        output_path = str(Path(npz_path).parent / "smplx_motion.npz")

    np.savez(
        output_path,
        pose_body=body_pose_63.astype(np.float32),
        root_orient=root_orient.astype(np.float32),
        trans=trans.astype(np.float32),
        betas=np.zeros(10, dtype=np.float32),
        gender="neutral",
        fps=fps_val,
    )

    print(f"[Quest→SMPLX] {num_frames} frames @ {fps_val}fps → {output_path}")
    return output_path


# ── internal helpers ──────────────────────────────────────────────────

def _prepare_betas(betas_raw, n_model: int):
    """Ensure betas is a (1, n_model) torch tensor, padding if needed."""
    import torch
    t = torch.tensor(np.ravel(betas_raw), dtype=torch.float32).view(1, -1)
    if t.shape[1] < n_model:
        t = torch.nn.functional.pad(t, (0, n_model - t.shape[1]))
    return t


def _infer_fps(data, num_frames: int) -> float:
    """Try to extract FPS from the npz metadata; fall back to 30."""
    if "fps" in data:
        return float(data["fps"])
    if "timestamps" in data and len(data["timestamps"]) >= 2:
        ts = data["timestamps"]
        dt = (ts[-1] - ts[0]) / (len(ts) - 1)
        return round(1.0 / dt) if dt > 0 else 30.0
    if "mocap_frame_rate" in data:
        return float(data["mocap_frame_rate"])
    return 30.0
