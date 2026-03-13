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

    # ─── coordinate transform ────────────────────────────────────────
    @staticmethod
    def smpl_to_robot_coords(keypoints_yup: dict) -> dict:
        """
        Convert SMPL Y-up keypoint dict → MuJoCo Z-up, aligned with robot.

        Args:
            keypoints_yup: {body_name: np.array([x, y, z])} in SMPL Y-up frame.
                           Must contain 'pelvis', 'left_shoulder', 'right_shoulder'.
        Returns:
            {body_name: np.array([x, y, z])} in MuJoCo Z-up frame, shoulder-aligned.
        """
        pelvis_zup = R_YUP_TO_ZUP.apply(np.asarray(keypoints_yup["pelvis"]))
        l_sh = R_YUP_TO_ZUP.apply(np.asarray(keypoints_yup["left_shoulder"]))
        r_sh = R_YUP_TO_ZUP.apply(np.asarray(keypoints_yup["right_shoulder"]))
        shoulder_above_pelvis = ((l_sh[2] + r_sh[2]) / 2.0) - pelvis_zup[2]
        translation = np.array([0.0, 0.0, ARM_BASE_Z - shoulder_above_pelvis]) - pelvis_zup

        out = {}
        for bname, pos in keypoints_yup.items():
            out[bname] = R_YUP_TO_ZUP.apply(np.asarray(pos, dtype=np.float64)) + translation
        return out

    # --- METHOD B (offset-based) kept commented for future use -----------
    # def _compute_robot_rest(self):
    #     self.data.qpos[:] = self.initial_qpos.copy()
    #     mujoco.mj_forward(self.model, self.data)
    #     self.robot_rest = {}
    #     for human_name in self.TARGETS:
    #         bid = self.body_ids[human_name]
    #         self.robot_rest[human_name] = self.data.xpos[bid].copy()
    #
    # def set_human_rest(self, keypoints_yup: dict):
    #     self.human_rest_zup = {}
    #     for bname in self.TARGETS:
    #         if bname not in keypoints_yup: continue
    #         v = keypoints_yup[bname]
    #         pos = np.asarray(v[0] if isinstance(v, (list, tuple)) and len(v)==2
    #                          and np.asarray(v[0]).shape==(3,) else v, dtype=np.float64)
    #         self.human_rest_zup[bname] = R_YUP_TO_ZUP.apply(pos)
    #
    # def smpl_to_robot_coords_offset(self, keypoints_yup: dict) -> dict:
    #     out = {}
    #     for bname in self.TARGETS:
    #         if bname not in keypoints_yup: continue
    #         v = keypoints_yup[bname]
    #         pos = np.asarray(v[0] if isinstance(v, (list, tuple)) and len(v)==2
    #                          and np.asarray(v[0]).shape==(3,) else v, dtype=np.float64)
    #         current_zup = R_YUP_TO_ZUP.apply(pos)
    #         delta = current_zup - self.human_rest_zup[bname]
    #         out[bname] = self.robot_rest[bname] + delta
    #     return out

    def _transform_gmr_frame(self, frame: dict) -> dict:
        """Transform a GMR-style frame {name: (pos, quat)} → flat keypoint dict."""
        flat = {bname: np.asarray(pos, dtype=np.float64)
                for bname, (pos, _quat) in frame.items()}
        return self.smpl_to_robot_coords(flat)

    # ─── Jacobian IK ─────────────────────────────────────────────────
    def _ik_step(self, targets: dict, n_targets: int, target_list: list,
                 alpha=0.05, damping=0.01):
        """One IK iteration. Returns weighted squared error."""
        mujoco.mj_forward(self.model, self.data)

        J_stack = np.zeros((3 * n_targets, self.nv))
        e_stack = np.zeros(3 * n_targets)

        for i, (human_name, target_pos) in enumerate(target_list):
            body_id = self.body_ids[human_name]
            w = self.TARGETS[human_name][1]
            err = target_pos - self.data.xpos[body_id]
            jacp = np.zeros((3, self.nv))
            mujoco.mj_jacBody(self.model, self.data, jacp, None, body_id)
            J_stack[3*i:3*i+3] = w * jacp
            e_stack[3*i:3*i+3] = w * err

        JJt = J_stack @ J_stack.T + damping * np.eye(3 * n_targets)
        dq = J_stack.T @ np.linalg.solve(JJt, e_stack)

        max_dq = np.max(np.abs(dq))
        if max_dq > 0.15:
            dq *= 0.15 / max_dq

        self.data.qpos[:] += alpha * dq
        self.data.qpos[:] = np.clip(self.data.qpos, self.qmin, self.qmax)

        return np.sum(e_stack ** 2)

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


# ─── SMPL-X loading (reuse GMR utilities) ───────────────────────────
def load_smplx(npz_path: str, body_model_dir: str, tgt_fps=30):
    from general_motion_retargeting.utils.smpl import (
        load_smplx_file, get_smplx_data_offline_fast
    )
    smplx_data, body_model, smplx_output, height = load_smplx_file(
        npz_path, body_model_dir
    )
    frames, fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=tgt_fps
    )
    return frames, fps, height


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
    # Robot center in Z-up ≈ (0.15, 0, 0.55) → Y-up (0.15, 0.55, 0)
    cam_eye_yup = np.array([0.9, 0.6, 0.5])
    cam_look_yup = np.array([0.15, 0.55, 0.0])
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

    # Load SMPL-X
    frames, fps, height = load_smplx(str(npz_path), body_model_dir, tgt_fps=args.fps)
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
