"""
Command-line interface for offline SMPL → OpenArm/OpenArmX retargeting.

Usage examples
--------------
Retarget a pre-generated motion (default: OpenArmX):
    python -m openarm_ik --motion clap

Use original OpenArm robot:
    python -m openarm_ik --motion clap --robot openarm

Retarget a Meta Quest recording (auto-converts format):
    python -m openarm_ik --quest smpl_recording_20260317_184607.npz

Retarget with adaptive arm scale for a specific operator:
    python -m openarm_ik --motion clap --operator-arm-length 0.58

Skip video rendering:
    python -m openarm_ik --motion clap --no-video
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from . import config as cfg
from .retargeter import OpenArmRetargeter
from .smpl_loader import load_smplx, convert_quest_recording
from .renderer import render_video


def compute_adaptive_arm_scale(operator_arm_length: float, robot: str = None) -> float:
    """
    Compute ARM_SCALE that maps an operator's arm length to the robot's.

    For OpenArmX: baseline uses arm_length=0.578m with scale=1.20
    For OpenArm: baseline uses arm_length=0.440m with scale=1.10
    """
    robot = robot or cfg.DEFAULT_ROBOT
    if robot == "openarmx":
        ROBOT_ARM_LENGTH = 0.578
    else:
        ROBOT_ARM_LENGTH = 0.440
    BASELINE_SCALE = cfg.get_arm_scale(robot)
    return (ROBOT_ARM_LENGTH / operator_arm_length) * BASELINE_SCALE


def retarget_motion(
    npz_path: str,
    robot: str = None,
    arm_scale: float = None,
    fps: int = 30,
) -> tuple[np.ndarray, float]:
    """
    Full offline retargeting pipeline: load SMPL-X → IK → joint trajectory.

    Returns (qpos_array, actual_fps).
    """
    frames, actual_fps, height = load_smplx(
        npz_path, tgt_fps=fps, custom_betas=cfg.OPENARM_BETAS)
    print(f"Loaded {len(frames)} frames, height={height:.3f}m, fps={actual_fps}")

    retargeter = OpenArmRetargeter(robot=robot, arm_scale=arm_scale)
    qpos_arr = retargeter.retarget_sequence(frames)
    return qpos_arr, actual_fps


def save_motion_pkl(qpos_arr: np.ndarray, fps: float, path: str):
    """Save retargeted motion as a pickle file."""
    motion = {
        "fps": fps,
        "dof_pos": qpos_arr.astype(np.float32),
        "root_pos": np.zeros((len(qpos_arr), 3), dtype=np.float32),
        "root_rot": np.tile(
            np.array([0, 0, 0, 1], dtype=np.float32),
            (len(qpos_arr), 1),
        ),
    }
    with open(path, "wb") as f:
        pickle.dump(motion, f)
    print(f"[PKL] {path}")


def main():
    parser = argparse.ArgumentParser(
        description="SMPL → OpenArm retargeting CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--motion",
        help="Motion name in smpl_data_2_eric/ (e.g. 'clap')")
    source.add_argument(
        "--quest",
        help="Path to a Meta Quest SMPL recording .npz")

    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--robot", choices=["openarm", "openarmx"], default=None,
        help="Robot model: 'openarm' (original) or 'openarmx' (v10). Default: openarmx")
    parser.add_argument(
        "--operator-arm-length", type=float, default=None,
        help="Operator arm length in meters (enables adaptive scaling)")

    args = parser.parse_args()

    robot = args.robot or cfg.DEFAULT_ROBOT
    arm_scale = None  # Let retargeter use robot-specific default
    if args.operator_arm_length:
        arm_scale = compute_adaptive_arm_scale(args.operator_arm_length, robot)
        print(f"[Adaptive] operator_arm={args.operator_arm_length:.3f}m "
              f"→ arm_scale={arm_scale:.3f}")

    if args.quest:
        quest_path = Path(args.quest)
        motion_name = quest_path.stem
        out_dir = cfg.PROJECT_ROOT / "smpl_data_2_eric" / motion_name
        out_dir.mkdir(parents=True, exist_ok=True)

        npz_path = str(out_dir / "smplx_motion.npz")
        convert_quest_recording(str(quest_path), npz_path)
    else:
        motion_name = args.motion
        out_dir = cfg.PROJECT_ROOT / "smpl_data_2_eric" / motion_name
        npz_path = str(out_dir / "smplx_motion.npz")

    print(f"=== Retarget: {motion_name} (robot={robot}) ===")

    qpos_arr, fps = retarget_motion(
        npz_path, robot=robot, arm_scale=arm_scale, fps=args.fps)

    pkl_path = str(out_dir / f"{robot}_motion.pkl")
    save_motion_pkl(qpos_arr, fps, pkl_path)

    if not args.no_video:
        video_dir = cfg.PROJECT_ROOT / "smpl_data_2_eric" / f"_{robot}_videos"
        video_dir.mkdir(exist_ok=True)
        video_path = str(video_dir / f"{motion_name}_{robot}.mp4")
        render_video(cfg.get_robot_xml(robot), qpos_arr, fps, video_path)


if __name__ == "__main__":
    main()
