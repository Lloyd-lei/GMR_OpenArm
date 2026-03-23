"""
Headless pyrender-based video renderer for OpenArm joint trajectories.

Renders the MuJoCo model using pyrender + EGL (no display required).
Supports mesh, box, cylinder, and sphere MuJoCo geom types.
"""

import os
import numpy as np
import mujoco


def render_video(
    xml_path: str,
    qpos_arr: np.ndarray,
    fps: float,
    out_path: str,
    width: int = 1280,
    height: int = 720,
):
    """
    Render a joint trajectory to an MP4 video.

    Parameters
    ----------
    xml_path : str
        Path to the OpenArm MuJoCo XML model.
    qpos_arr : (T, nq) array
        Joint angle trajectory.
    fps : float
        Output video framerate.
    out_path : str
        Destination ``.mp4`` path.
    width, height : int
        Video resolution.
    """
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    import trimesh
    import pyrender
    import imageio

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    scene = pyrender.Scene(
        bg_color=[0.15, 0.15, 0.15, 1.0],
        ambient_light=[0.3, 0.3, 0.3],
    )

    cam_pose = _auto_camera_pose(model, data, qpos_arr)
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    scene.add(cam, pose=cam_pose)

    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=cam_pose)

    geom_nodes = _build_geom_nodes(model, scene, trimesh, pyrender)

    renderer = pyrender.OffscreenRenderer(width, height)
    zup_to_yup = np.array([
        [1,  0, 0, 0],
        [0,  0, 1, 0],
        [0, -1, 0, 0],
        [0,  0, 0, 1],
    ], dtype=float)

    video_frames = []
    for qpos in qpos_arr:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)

        for g in range(model.ngeom):
            if geom_nodes[g] is None:
                continue
            T = np.eye(4)
            T[:3, :3] = data.geom_xmat[g].reshape(3, 3)
            T[:3, 3] = data.geom_xpos[g]
            scene.set_pose(geom_nodes[g], zup_to_yup @ T)

        color, _ = renderer.render(scene)
        video_frames.append(color.copy())

    renderer.delete()

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8)
    for frame in video_frames:
        writer.append_data(frame)
    writer.close()

    size_kb = os.path.getsize(out_path) // 1024
    print(f"[Video] {out_path} ({len(video_frames)} frames, {size_kb} KB)")


# ── internal helpers ──────────────────────────────────────────────────

def _auto_camera_pose(model, data, qpos_arr):
    """Compute a camera pose that tracks the robot center at the middle frame."""
    mid = len(qpos_arr) // 2
    data.qpos[:len(qpos_arr[mid])] = qpos_arr[mid]
    mujoco.mj_forward(model, data)

    center_zup = data.xpos[1:].mean(axis=0)
    center_yup = np.array([center_zup[0], center_zup[2], -center_zup[1]])

    eye = center_yup + np.array([0.8, 0.15, 0.6])
    return _look_at(eye, center_yup, np.array([0.0, 1.0, 0.0]))


def _look_at(eye, target, up):
    """OpenGL-convention look-at camera matrix."""
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    mat = np.eye(4)
    mat[:3, 0] = s
    mat[:3, 1] = u
    mat[:3, 2] = -f
    mat[:3, 3] = eye
    return mat


def _build_geom_nodes(model, scene, trimesh, pyrender):
    """Create a pyrender mesh node for each MuJoCo geom."""
    nodes = []
    for g in range(model.ngeom):
        mesh = _geom_to_trimesh(model, g, trimesh)
        if mesh is None:
            nodes.append(None)
            continue

        rgba = model.geom_rgba[g]
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[rgba[0], rgba[1], rgba[2], rgba[3]],
            metallicFactor=0.2,
            roughnessFactor=0.6,
        )
        pr_mesh = pyrender.Mesh.from_trimesh(
            mesh, smooth=True, material=material)
        node = scene.add(pr_mesh, pose=np.eye(4))
        nodes.append(node)

    return nodes


def _geom_to_trimesh(model, geom_idx, trimesh):
    """Convert a single MuJoCo geom to a trimesh object (or None)."""
    gtype = model.geom_type[geom_idx]
    gsize = model.geom_size[geom_idx]

    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_idx]
        if mesh_id < 0:
            return None
        va = model.mesh_vertadr[mesh_id]
        vn = model.mesh_vertnum[mesh_id]
        fa = model.mesh_faceadr[mesh_id]
        fn = model.mesh_facenum[mesh_id]
        return trimesh.Trimesh(
            vertices=model.mesh_vert[va:va + vn].copy(),
            faces=model.mesh_face[fa:fa + fn].copy(),
        )
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=gsize * 2)
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=gsize[0], height=gsize[1] * 2)
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(radius=gsize[0])
    else:
        return None
