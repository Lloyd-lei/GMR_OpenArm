#!/usr/bin/env python3
"""
retarget_openarm.py — SMPL → OpenArm retargeting via Jacobian IK.

The core retargeting layer between SMPL and OpenArm hardware.
Input:  SMPL body keypoints (wrist, elbow positions in Y-up frame)
Output: OpenArm joint angles (18 DoF)

Pipeline:  Meta Quest 3 → SMPL params → [this module] → ROS2 joint commands

Uses MuJoCo only for forward-kinematics / Jacobian computation, NOT rendering.
"""

import sys, os, pickle, argparse
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GMR_DIR = PROJECT_ROOT / "third_party" / "GMR"
sys.path.insert(0, str(GMR_DIR))

# ─── coordinate conversion ─────────────────────────────────────────────
# SMPL-X: X=right, Y=up, Z=forward
# MuJoCo: X=forward, Y=left, Z=up
# Mapping: mj_x=smpl_z, mj_y=smpl_x, mj_z=smpl_y
R_YUP_TO_ZUP = R.from_matrix(np.array([[0, 0, 1],
                                        [1, 0, 0],
                                        [0, 1, 0]], dtype=np.float64))

# OpenArm arm base midpoint height (Z-up), from MuJoCo model
ARM_BASE_Z = 0.698


class OpenArmRetargeter:
    """
    Retarget SMPL body keypoints → OpenArm joint angles.

    Supports two modes:
      1. retarget_sequence(frames)  — offline batch (from .npz files)
      2. retarget_frame(smpl_keypoints) — single-frame real-time (for Meta Quest)

    Input keypoints are in SMPL Y-up coordinate frame.
    """

    TARGETS = {
        "left_wrist":  ("openarm_left_link7",  100.0),
        "left_elbow":  ("openarm_left_link4",   20.0),
        "right_wrist": ("openarm_right_link7", 100.0),
        "right_elbow": ("openarm_right_link4",  20.0),
    }

    ARM_SCALE = 1.10  # balanced: symmetry <1°, motion fidelity preserved

    # Joint regularization: (qpos_index, neutral_value, weight)
    # Penalizes deviation from neutral to prevent unnatural arm twisting.
    # Weights are soft — guide but don't override position tracking.
    JOINT_REG = [
        (2,  0.0, 1.5),   # left J3 (upper arm rotation)
        (11, 0.0, 1.5),   # right J3 (upper arm rotation)
        (4,  0.0, 1.0),   # left J5 (forearm rotation)
        (13, 0.0, 1.0),   # right J5 (forearm rotation)
    ]

    def __init__(self, xml_path: str, verbose: bool = True):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.nv = self.model.nv
        self.nq = self.model.nq
        self.verbose = verbose

        self.body_ids = {}
        for human_name, (robot_name, _) in self.TARGETS.items():
            self.body_ids[human_name] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, robot_name
            )

        self.qmin = self.model.jnt_range[:, 0].copy()
        self.qmax = self.model.jnt_range[:, 1].copy()

        self._set_initial_pose()
        self._compute_shoulder_positions()

    # ─── initial poses for multi-start ────────────────────────────────
    def _set_initial_pose(self):
        """Build a bank of diverse starting configurations for multi-start IK."""
        self.pose_bank = []

        configs = [
            # (J1L, J2L, J4L) — right arm is mirrored
            ( 1.05, -3.3,  1.6),   # arms forward, elbow bent
            ( 0.0,   0.0,  0.0),   # default / arms outward
            ( 1.05, -3.3,  0.0),   # arms forward, straight
            (-1.0,  -1.5,  1.2),   # arms down-ish
            ( 0.5,  -2.0,  2.0),   # arms forward, elbow more bent
        ]
        for j1, j2, j4 in configs:
            q = np.zeros(self.nq)
            q[0] = j1;  q[1] = j2;  q[3] = j4
            q[9] = -j1; q[10] = -j2; q[12] = j4
            self.pose_bank.append(np.clip(q, self.qmin, self.qmax))

        self.initial_qpos = self.pose_bank[0]

        if self.verbose:
            self.data.qpos[:] = self.initial_qpos
            mujoco.mj_forward(self.model, self.data)
            lw = self.data.xpos[self.body_ids["left_wrist"]]
            rw = self.data.xpos[self.body_ids["right_wrist"]]
            print(f"[Init] Lw={np.round(lw, 3)}, Rw={np.round(rw, 3)} ({len(self.pose_bank)} seed poses)")

    # ─── robot shoulder positions ─────────────────────────────────────
    def _compute_shoulder_positions(self):
        """Get robot shoulder (link1) positions from the model."""
        self.data.qpos[:] = self.initial_qpos.copy()
        mujoco.mj_forward(self.model, self.data)
        l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "openarm_left_link1")
        r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "openarm_right_link1")
        self.robot_left_shoulder = self.data.xpos[l_id].copy()
        self.robot_right_shoulder = self.data.xpos[r_id].copy()
        if self.verbose:
            print(f"  robot shoulders: L={np.round(self.robot_left_shoulder, 3)}, "
                  f"R={np.round(self.robot_right_shoulder, 3)}")

    # ─── coordinate transform (shoulder-local) ────────────────────────
    def smpl_to_robot_coords(self, keypoints_yup: dict) -> dict:
        """
        Shoulder-local mapping: each arm's keypoints are computed as offsets
        from the SMPL shoulder, scaled, then applied from the robot shoulder.

        target = robot_shoulder + (smpl_joint - smpl_shoulder) * ARM_SCALE

        This eliminates shoulder-width mismatch (equivalent to adjusting
        SMPL body shape to match OpenArm proportions).
        """
        kp_zup = {}
        for bname, pos in keypoints_yup.items():
            kp_zup[bname] = R_YUP_TO_ZUP.apply(np.asarray(pos, dtype=np.float64))

        l_sh = kp_zup["left_shoulder"]
        r_sh = kp_zup["right_shoulder"]

        out = {}
        for bname in ["left_wrist", "left_elbow"]:
            if bname in kp_zup:
                offset = (kp_zup[bname] - l_sh) * self.ARM_SCALE
                out[bname] = self.robot_left_shoulder + offset
        for bname in ["right_wrist", "right_elbow"]:
            if bname in kp_zup:
                offset = (kp_zup[bname] - r_sh) * self.ARM_SCALE
                out[bname] = self.robot_right_shoulder + offset

        return out

    def _transform_gmr_frame(self, frame: dict) -> dict:
        """Transform a GMR-style frame {name: (pos, quat)} → IK targets."""
        flat = {bname: np.asarray(pos, dtype=np.float64)
                for bname, (pos, _quat) in frame.items()}
        return self.smpl_to_robot_coords(flat)

    # ─── Jacobian IK with joint regularization ──────────────────────
    def _ik_step(self, targets: dict, n_targets: int, target_list: list,
                 alpha=0.05, damping=0.01):
        """One IK iteration with position targets + joint regularization.
        Returns weighted squared position error (excludes regularization)."""
        mujoco.mj_forward(self.model, self.data)

        n_reg = len(self.JOINT_REG)
        total_rows = 3 * n_targets + n_reg

        J_stack = np.zeros((total_rows, self.nv))
        e_stack = np.zeros(total_rows)

        # Position targets
        for i, (human_name, target_pos) in enumerate(target_list):
            body_id = self.body_ids[human_name]
            w = self.TARGETS[human_name][1]
            err = target_pos - self.data.xpos[body_id]
            jacp = np.zeros((3, self.nv))
            mujoco.mj_jacBody(self.model, self.data, jacp, None, body_id)
            J_stack[3*i:3*i+3] = w * jacp
            e_stack[3*i:3*i+3] = w * err

        # Joint regularization (soft constraint pulling J3/J5 toward neutral)
        pos_rows = 3 * n_targets
        for j, (joint_idx, neutral, w_reg) in enumerate(self.JOINT_REG):
            row = pos_rows + j
            J_stack[row, joint_idx] = w_reg
            e_stack[row] = w_reg * (neutral - self.data.qpos[joint_idx])

        JJt = J_stack @ J_stack.T + damping * np.eye(total_rows)
        dq = J_stack.T @ np.linalg.solve(JJt, e_stack)

        max_dq = np.max(np.abs(dq))
        if max_dq > 0.15:
            dq *= 0.15 / max_dq

        self.data.qpos[:] += alpha * dq
        self.data.qpos[:] = np.clip(self.data.qpos, self.qmin, self.qmax)

        return np.sum(e_stack[:pos_rows] ** 2)

    def solve_ik(self, targets: dict, max_iter=600, alpha=0.05, damping=0.01):
        """Stacked weighted damped-least-squares Jacobian IK."""
        n_targets = len(targets)
        target_list = list(targets.items())
        for _ in range(max_iter):
            err = self._ik_step(targets, n_targets, target_list, alpha, damping)
            if err < 1e-6:
                break
        return self.data.qpos.copy()

    def solve_ik_multistart(self, targets: dict, max_iter=800):
        """Try from multiple seed poses, return the best solution."""
        n_targets = len(targets)
        target_list = list(targets.items())
        best_qpos = None
        best_err = np.inf

        prev_qpos = self.data.qpos.copy()
        candidates = [prev_qpos] + self.pose_bank

        for seed in candidates:
            self.data.qpos[:] = seed.copy()
            for _ in range(max_iter):
                err = self._ik_step(targets, n_targets, target_list)
                if err < 1e-6:
                    break
            if err < best_err:
                best_err = err
                best_qpos = self.data.qpos.copy()

        self.data.qpos[:] = best_qpos
        return best_qpos

    def _compute_wrist_error(self, targets: dict) -> float:
        """Unweighted max wrist position error in meters."""
        mujoco.mj_forward(self.model, self.data)
        max_err = 0.0
        for name in ["left_wrist", "right_wrist"]:
            if name in targets:
                err = np.linalg.norm(
                    self.data.xpos[self.body_ids[name]] - targets[name])
                max_err = max(max_err, err)
        return max_err

    # ─── single-frame retarget (real-time API) ───────────────────────
    def retarget_frame(self, smpl_keypoints: dict) -> np.ndarray:
        """
        Retarget a single SMPL frame → OpenArm joint angles.
        Warm-starts from the previous solution. If error is high (sudden motion),
        automatically falls back to multi-start search.

        Args:
            smpl_keypoints: {body_name: np.array([x, y, z])} in SMPL Y-up frame.
                Must include: pelvis, left_shoulder, right_shoulder,
                              left_elbow, right_elbow, left_wrist, right_wrist.
        Returns:
            np.ndarray of shape (nq,) — joint angles for OpenArm.
        """
        targets_zup = self.smpl_to_robot_coords(smpl_keypoints)
        ik_targets = {k: targets_zup[k] for k in self.TARGETS if k in targets_zup}

        qpos = self.solve_ik(ik_targets, max_iter=100)
        wrist_err = self._compute_wrist_error(ik_targets)

        if wrist_err > 0.08:
            qpos = self.solve_ik_multistart(ik_targets, max_iter=400)

        return qpos

    # ─── batch retarget (offline) ────────────────────────────────────
    def retarget_sequence(self, frames: list) -> np.ndarray:
        """Retarget a sequence of GMR-format frames (from .npz SMPL-X files)."""
        qpos_list = []

        for i, frame in enumerate(frames):
            targets = self._transform_gmr_frame(frame)
            ik_targets = {k: targets[k] for k in self.TARGETS if k in targets}

            if i == 0:
                qpos = self.solve_ik_multistart(ik_targets, max_iter=800)
            else:
                qpos = self.solve_ik(ik_targets)
                wrist_err = self._compute_wrist_error(ik_targets)
                if wrist_err > 0.06:
                    qpos = self.solve_ik_multistart(ik_targets, max_iter=400)

            qpos_list.append(qpos.copy())

            if self.verbose and i % 30 == 0:
                werr = self._compute_wrist_error(ik_targets)
                print(f"  frame {i:4d}: max_wrist_err={werr:.4f}m")

        return np.array(qpos_list)

    def reset(self):
        """Reset to initial pose (call before a new sequence)."""
        self.data.qpos[:] = self.initial_qpos.copy()


# ─── SMPL-X body shape matching OpenArm proportions ─────────────────
# Solved analytically to match: shoulder_width=0.187m, arm_length=0.440m
# Default SMPL-X: shoulder_width=0.316m, arm_length=0.510m
OPENARM_BETAS = np.array([-2.6, -3.7, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)


def load_smplx(npz_path: str, body_model_dir: str, tgt_fps=30,
               custom_betas=None):
    """Load SMPL-X motion, optionally overriding body shape (betas).

    When custom_betas is provided, the motion's joint rotations are preserved
    but joint *positions* are recomputed with the new body shape.  This makes
    the virtual human's proportions match the robot, so ARM_SCALE ≈ 1.0.
    """
    import torch, smplx as smplx_lib
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast

    smplx_data = np.load(npz_path, allow_pickle=True)

    body_model = smplx_lib.create(
        body_model_dir, "smplx",
        gender=str(smplx_data["gender"]),
        use_pca=False,
    )

    num_frames = smplx_data["pose_body"].shape[0]
    betas_raw = smplx_data["betas"]

    if custom_betas is not None:
        betas_tensor = torch.tensor(custom_betas, dtype=torch.float32).view(1, -1)
        n_model = body_model.num_betas
        if betas_tensor.shape[1] < n_model:
            betas_tensor = torch.nn.functional.pad(
                betas_tensor, (0, n_model - betas_tensor.shape[1]))
    else:
        betas_tensor = torch.tensor(betas_raw).float().view(1, -1)
        n_model = body_model.num_betas
        if betas_tensor.shape[1] < n_model:
            betas_tensor = torch.nn.functional.pad(
                betas_tensor, (0, n_model - betas_tensor.shape[1]))

    smplx_output = body_model(
        betas=betas_tensor,
        global_orient=torch.tensor(smplx_data["root_orient"]).float(),
        body_pose=torch.tensor(smplx_data["pose_body"]).float(),
        transl=torch.tensor(smplx_data["trans"]).float(),
        left_hand_pose=torch.zeros(num_frames, 45).float(),
        right_hand_pose=torch.zeros(num_frames, 45).float(),
        jaw_pose=torch.zeros(num_frames, 3).float(),
        leye_pose=torch.zeros(num_frames, 3).float(),
        reye_pose=torch.zeros(num_frames, 3).float(),
        return_full_pose=True,
    )

    if custom_betas is not None:
        human_height = 1.66 + 0.1 * custom_betas[0]
    elif len(betas_raw.shape) == 1:
        human_height = 1.66 + 0.1 * betas_raw[0]
    else:
        human_height = 1.66 + 0.1 * betas_raw[0, 0]

    frames, fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=tgt_fps
    )
    return frames, fps, human_height


# ─── pyrender visualization ─────────────────────────────────────────
def render_with_pyrender(xml_path, qpos_arr, fps, out_path, width=1280, height=720):
    """Render the robot motion using pyrender + EGL (no MuJoCo renderer)."""
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    import trimesh
    import pyrender
    import imageio

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Build a pyrender scene with the robot meshes
    # We'll update mesh transforms per frame
    scene = pyrender.Scene(bg_color=[0.15, 0.15, 0.15, 1.0],
                           ambient_light=[0.3, 0.3, 0.3])

    cam = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    # Z-up → Y-up: pyrender_y = mj_z (up), pyrender_z = -mj_y, pyrender_x = mj_x
    zup_to_yup = np.array([[1, 0, 0, 0],
                            [0, 0, 1, 0],
                            [0, -1, 0, 0],
                            [0, 0, 0, 1]], dtype=float)

    # Auto-track: compute robot center from middle frame
    mid = len(qpos_arr) // 2
    data.qpos[:len(qpos_arr[mid])] = qpos_arr[mid]
    mujoco.mj_forward(model, data)
    center_zup = data.xpos[1:].mean(axis=0)
    center_yup = np.array([center_zup[0], center_zup[2], -center_zup[1]])

    cam_eye_yup = center_yup + np.array([0.8, 0.15, 0.6])
    cam_look_yup = center_yup
    cam_pose = _look_at_matrix(cam_eye_yup, cam_look_yup, np.array([0., 1., 0.]))
    scene.add(cam, pose=cam_pose)

    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=cam_pose)

    renderer = pyrender.OffscreenRenderer(width, height)

    # For each geom in MuJoCo, create a pyrender mesh node
    geom_nodes = []
    for g in range(model.ngeom):
        geom_type = model.geom_type[g]
        geom_size = model.geom_size[g]
        rgba = model.geom_rgba[g]

        mesh = None
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[g]
            if mesh_id < 0:
                geom_nodes.append(None)
                continue
            vert_start = model.mesh_vertadr[mesh_id]
            vert_count = model.mesh_vertnum[mesh_id]
            face_start = model.mesh_faceadr[mesh_id]
            face_count = model.mesh_facenum[mesh_id]
            verts = model.mesh_vert[vert_start:vert_start + vert_count].copy()
            faces = model.mesh_face[face_start:face_start + face_count].copy()
            tm = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh = pyrender.Mesh.from_trimesh(
                tm, smooth=True,
                material=pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[rgba[0], rgba[1], rgba[2], rgba[3]],
                    metallicFactor=0.2, roughnessFactor=0.6
                )
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            tm = trimesh.creation.box(extents=geom_size * 2)
            mesh = pyrender.Mesh.from_trimesh(
                tm, smooth=False,
                material=pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[rgba[0], rgba[1], rgba[2], rgba[3]],
                    metallicFactor=0.2, roughnessFactor=0.6
                )
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            tm = trimesh.creation.cylinder(radius=geom_size[0], height=geom_size[1] * 2)
            mesh = pyrender.Mesh.from_trimesh(
                tm, smooth=True,
                material=pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[rgba[0], rgba[1], rgba[2], rgba[3]],
                    metallicFactor=0.2, roughnessFactor=0.6
                )
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            tm = trimesh.creation.icosphere(radius=geom_size[0])
            mesh = pyrender.Mesh.from_trimesh(
                tm, smooth=True,
                material=pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[rgba[0], rgba[1], rgba[2], rgba[3]],
                    metallicFactor=0.2, roughnessFactor=0.6
                )
            )
        else:
            geom_nodes.append(None)
            continue

        if mesh is not None:
            node = scene.add(mesh, pose=np.eye(4))
            geom_nodes.append(node)
        else:
            geom_nodes.append(None)

    # Render each frame
    video_frames = []
    for fi, qpos in enumerate(qpos_arr):
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)

        # Update geom poses
        for g in range(model.ngeom):
            if geom_nodes[g] is None:
                continue
            pos = data.geom_xpos[g]
            mat = data.geom_xmat[g].reshape(3, 3)
            T = np.eye(4)
            T[:3, :3] = mat
            T[:3, 3] = pos
            # Z-up → Y-up for pyrender
            T = zup_to_yup @ T
            scene.set_pose(geom_nodes[g], T)

        color, _ = renderer.render(scene)
        video_frames.append(color.copy())

    renderer.delete()

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8)
    for vf in video_frames:
        writer.append_data(vf)
    writer.close()
    print(f"[Video] {out_path} ({len(video_frames)} frames, {os.path.getsize(out_path) // 1024} KB)")


def _look_at_matrix(eye, target, up):
    """Construct a 4x4 camera pose matrix (OpenGL convention)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    mat = np.eye(4)
    mat[:3, 0] = s
    mat[:3, 1] = u
    mat[:3, 2] = -f
    mat[:3, 3] = eye
    return mat


# ─── main ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", required=True, help="Motion name in smpl_data_2_eric/")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "smpl_data_2_eric" / args.motion
    npz_path = data_dir / "smplx_motion.npz"
    xml_path = str(GMR_DIR / "assets" / "openarm" / "openarm_bimanual.xml")
    body_model_dir = str(GMR_DIR / "assets" / "body_models")

    print(f"=== Retarget: {args.motion} ===")

    # Load SMPL-X with OpenArm-matched body shape
    frames, fps, height = load_smplx(
        str(npz_path), body_model_dir, tgt_fps=args.fps,
        custom_betas=OPENARM_BETAS)
    print(f"Loaded {len(frames)} frames, height={height:.3f}m, fps={fps}")

    # Retarget
    retargeter = OpenArmRetargeter(xml_path)
    qpos_arr = retargeter.retarget_sequence(frames)

    # Save pkl
    pkl_path = data_dir / "openarm_motion.pkl"
    motion_data = {
        "fps": fps,
        "dof_pos": qpos_arr.astype(np.float32),
        "root_pos": np.zeros((len(qpos_arr), 3), dtype=np.float32),
        "root_rot": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(qpos_arr), 1)),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(motion_data, f)
    print(f"[PKL] {pkl_path}")

    # Render
    if not args.no_video:
        video_dir = PROJECT_ROOT / "smpl_data_2_eric" / "_openarm_videos"
        video_dir.mkdir(exist_ok=True)
        out_path = video_dir / f"{args.motion}_openarm.mp4"
        render_with_pyrender(xml_path, qpos_arr, fps, out_path)


if __name__ == "__main__":
    main()
