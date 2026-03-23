"""
OpenArmRetargeter — the main interface between SMPL motions and OpenArm joints.

Typical usage
-------------
Offline (batch):
    retargeter = OpenArmRetargeter()
    qpos_seq = retargeter.retarget_sequence(smplx_frames)

Real-time (single frame from Meta Quest):
    retargeter = OpenArmRetargeter()
    qpos = retargeter.retarget_frame(smpl_keypoints)

Supports both OpenArm and OpenArmX robots:
    retargeter = OpenArmRetargeter(robot="openarmx")
"""

import numpy as np
import mujoco

from . import config as cfg
from .coords import shoulder_local_targets
from .solver import JacobianIKSolver


class OpenArmRetargeter:
    """
    Retarget SMPL body keypoints to OpenArm/OpenArmX joint angles.

    Parameters
    ----------
    robot : str, optional
        Robot type: "openarm" or "openarmx". Defaults to config.DEFAULT_ROBOT.
    xml_path : str, optional
        Path to the MuJoCo XML. If provided, overrides the robot parameter.
    arm_scale : float, optional
        Arm offset multiplier. Defaults to config value (1.10).
    verbose : bool
        Print progress information.
    """

    def __init__(
        self,
        robot: str = None,
        xml_path: str = None,
        arm_scale: float = None,
        verbose: bool = True,
    ):
        self.robot = robot or cfg.DEFAULT_ROBOT
        xml_path = xml_path or cfg.get_robot_xml(self.robot)
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.arm_scale = arm_scale if arm_scale is not None else cfg.get_arm_scale(self.robot)
        self.verbose = verbose
        
        self.ik_targets = cfg.get_ik_targets(self.robot)

        self._resolve_body_ids()
        self._build_pose_bank()
        self._compute_shoulder_positions()

        self.solver = JacobianIKSolver(
            self.model, self.data,
            regularization=cfg.JOINT_REGULARIZATION,
        )

    # ── initialization helpers ────────────────────────────────────────

    def _resolve_body_ids(self):
        """Map SMPL joint names → MuJoCo body IDs."""
        self.body_ids: dict[str, int] = {}
        for human_name, (robot_name, _) in self.ik_targets.items():
            self.body_ids[human_name] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, robot_name
            )

    def _build_pose_bank(self):
        """Create a bank of diverse seed poses for multi-start IK."""
        qmin = self.model.jnt_range[:, 0]
        qmax = self.model.jnt_range[:, 1]
        nq = self.model.nq

        self.pose_bank: list[np.ndarray] = []
        for j1, j2, j4 in cfg.SEED_CONFIGS:
            q = np.zeros(nq)
            q[0], q[1], q[3] = j1, j2, j4
            q[9], q[10], q[12] = -j1, -j2, j4
            self.pose_bank.append(np.clip(q, qmin, qmax))

        self.initial_qpos = self.pose_bank[0]

    def _compute_shoulder_positions(self):
        """Read robot shoulder positions via FK at the initial pose."""
        self.data.qpos[:] = self.initial_qpos.copy()
        mujoco.mj_forward(self.model, self.data)

        left_shoulder_body, right_shoulder_body = cfg.get_shoulder_bodies(self.robot)
        l_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, left_shoulder_body)
        r_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, right_shoulder_body)

        self.robot_left_shoulder = self.data.xpos[l_id].copy()
        self.robot_right_shoulder = self.data.xpos[r_id].copy()

        if self.verbose:
            print(f"[OpenArmRetargeter] robot={self.robot}")
            print(f"  shoulders: L={np.round(self.robot_left_shoulder, 3)}, "
                  f"R={np.round(self.robot_right_shoulder, 3)}")
            print(f"  arm_scale={self.arm_scale}, seed_poses={len(self.pose_bank)}")

    # ── coordinate mapping ────────────────────────────────────────────

    def _map_targets(self, smpl_keypoints_yup: dict) -> list:
        """
        Convert SMPL keypoints → IK target list for the solver.

        Returns list of (body_id, target_pos_zup, weight).
        """
        targets_zup = shoulder_local_targets(
            smpl_keypoints_yup,
            self.robot_left_shoulder,
            self.robot_right_shoulder,
            self.arm_scale,
        )
        return [
            (self.body_ids[name], targets_zup[name], self.ik_targets[name][1])
            for name in self.ik_targets
            if name in targets_zup
        ]

    def _map_gmr_frame(self, frame: dict) -> list:
        """Convert a GMR-format frame {name: (pos, quat)} to IK target list."""
        flat = {
            name: np.asarray(pos, dtype=np.float64)
            for name, (pos, _quat) in frame.items()
        }
        return self._map_targets(flat)

    # ── wrist error diagnostic ────────────────────────────────────────

    def wrist_error(self, targets: list) -> float:
        """Max unweighted wrist position error in meters."""
        mujoco.mj_forward(self.model, self.data)
        max_err = 0.0
        for name in ("left_wrist", "right_wrist"):
            if name not in self.body_ids:
                continue
            bid = self.body_ids[name]
            for (target_bid, target_pos, _w) in targets:
                if target_bid == bid:
                    err = np.linalg.norm(self.data.xpos[bid] - target_pos)
                    max_err = max(max_err, err)
        return max_err

    # ── single-frame API (real-time) ──────────────────────────────────

    def retarget_frame(self, smpl_keypoints: dict) -> np.ndarray:
        """
        Retarget one SMPL frame to OpenArm joint angles.

        Warm-starts from the previous solution. Falls back to multi-start
        if the wrist error exceeds 8 cm (sudden large motion).

        Parameters
        ----------
        smpl_keypoints : dict
            ``{joint_name: np.array([x, y, z])}`` in SMPL Y-up frame.
            Required keys: ``left_shoulder``, ``right_shoulder``,
            ``left_wrist``, ``right_wrist``.  ``left_elbow``,
            ``right_elbow`` optional but recommended.

        Returns
        -------
        np.ndarray of shape (nq,) — joint angles.
        """
        targets = self._map_targets(smpl_keypoints)
        qpos, _ = self.solver.solve(targets, max_iter=100)

        if self.wrist_error(targets) > 0.08:
            qpos, _ = self.solver.solve_multistart(
                targets, self.pose_bank, max_iter=400)

        return qpos

    # ── batch API (offline) ───────────────────────────────────────────

    def retarget_sequence(self, frames: list) -> np.ndarray:
        """
        Retarget a sequence of GMR-format SMPL-X frames.

        Parameters
        ----------
        frames : list of dict
            Each dict maps body names to ``(position, quaternion)`` tuples
            in SMPL Y-up frame (as produced by ``smpl_loader.load_smplx``).

        Returns
        -------
        np.ndarray of shape (T, nq) — joint trajectory.
        """
        qpos_list = []

        for i, frame in enumerate(frames):
            targets = self._map_gmr_frame(frame)

            if i == 0:
                qpos, _ = self.solver.solve_multistart(
                    targets, self.pose_bank, max_iter=800)
            else:
                qpos, _ = self.solver.solve(targets)
                if self.wrist_error(targets) > cfg.IK_MULTISTART_THRESHOLD:
                    qpos, _ = self.solver.solve_multistart(
                        targets, self.pose_bank, max_iter=400)

            qpos_list.append(qpos.copy())

            if self.verbose and i % 30 == 0:
                werr = self.wrist_error(targets)
                print(f"  frame {i:4d}: max_wrist_err={werr:.4f}m")

        return np.array(qpos_list)

    def reset(self):
        """Reset to initial pose (call before starting a new sequence)."""
        self.data.qpos[:] = self.initial_qpos.copy()
