#!/usr/bin/env python3
"""
批量录制动作视频脚本
将 outputs 目录下的所有动作录制为 MP4 视频
"""

import sys
import pickle
import argparse
from pathlib import Path
from typing import Optional, List, Tuple
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import trimesh
import pyrender
import imageio
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import PROJECT_ROOT, GMR_BODY_MODELS_DIR, ROBOT_XML_DICT

# 尝试导入 SMPLX
try:
    import torch
    import smplx
    HAS_SMPLX = True
except ImportError:
    HAS_SMPLX = False
    print("⚠️  SMPLX not available, will only render robot")


# ========================
# Robot Rendering Utils
# ========================

def quat_wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)


def parse_floats(s, n, default):
    if s is None:
        return np.asarray(default, dtype=np.float32)
    arr = np.fromstring(s, sep=" ", dtype=np.float32)
    assert arr.size == n
    return arr


T_ZUP_TO_YUP = np.array(
    [[1, 0, 0],
     [0, 1, 0],
     [0, 0, 1]],
    dtype=np.float32
)


def load_robot_visual_geoms(xml_path: Path):
    """加载机器人视觉几何体"""
    import xml.etree.ElementTree as ET
    
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    compiler = root.find("compiler")
    meshdir = compiler.attrib.get("meshdir", "") if compiler is not None else ""
    mesh_base = (xml_path.parent / meshdir).resolve()

    asset_mesh = {}
    asset = root.find("asset")
    for m in asset.findall("mesh"):
        name = m.attrib["name"]
        file = m.attrib["file"]
        scale = parse_floats(m.attrib.get("scale"), 3, (1, 1, 1))
        asset_mesh[name] = (mesh_base / file, scale)

    body_geoms = {}

    def visit(body):
        name = body.attrib.get("name", "")
        geoms = []

        for g in body.findall("geom"):
            if g.attrib.get("type") != "mesh":
                continue

            mesh_name = g.attrib["mesh"]
            path, scale = asset_mesh[mesh_name]
            mesh = trimesh.load(path, force="mesh")
            mesh.vertices *= scale
            mesh.fix_normals()

            pos = parse_floats(g.attrib.get("pos"), 3, (0, 0, 0))
            quat = quat_wxyz_to_xyzw(
                parse_floats(g.attrib.get("quat"), 4, (1, 0, 0, 0))
            )

            T = np.eye(4)
            T[:3, :3] = R.from_quat(quat).as_matrix()
            T[:3, 3] = pos
            mesh.apply_transform(T)

            rgba = parse_floats(g.attrib.get("rgba"), 4, (0.7, 0.7, 0.7, 1))
            color = tuple((rgba[:3] * 255).astype(int))
            mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=[*color, 255])

            geoms.append(mesh)

        if geoms:
            body_geoms[name] = geoms

        for c in body.findall("body"):
            visit(c)

    worldbody = root.find("worldbody")
    visit(worldbody.find("body"))
    return body_geoms


class KinematicsModelLite:
    """轻量级运动学模型"""
    
    def __init__(self, xml_path):
        import xml.etree.ElementTree as ET
        
        self.body_names = []
        self.parents = []
        self.local_pos = []
        self.local_quat = []
        self.joint_axes = []
        self.joint_dofs = []

        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        world = root.find("worldbody")
        body0 = world.find("body")

        def dfs(body, parent):
            idx = len(self.body_names)
            self.body_names.append(body.attrib.get("name", f"body_{idx}"))
            self.parents.append(parent)

            self.local_pos.append(parse_floats(body.attrib.get("pos"), 3, (0, 0, 0)))
            self.local_quat.append(
                quat_wxyz_to_xyzw(
                    parse_floats(body.attrib.get("quat"), 4, (1, 0, 0, 0))
                )
            )

            joints = body.findall("joint")
            if len(joints) == 1:
                axis = parse_floats(joints[0].attrib.get("axis"), 3, (0, 0, 1))
                self.joint_axes.append(axis)
                self.joint_dofs.append(1)
            else:
                self.joint_axes.append(None)
                self.joint_dofs.append(0)

            for c in body.findall("body"):
                dfs(c, idx)

        dfs(body0, -1)
        self.num_dof = sum(self.joint_dofs)

    def forward(self, root_pos, root_rot, dof):
        N = root_pos.shape[0]
        B = len(self.body_names)

        pos = np.zeros((N, B, 3))
        rot = np.zeros((N, B, 4))
        pos[:, 0] = root_pos
        rot[:, 0] = root_rot

        di = 0
        for i in range(1, B):
            p = self.parents[i]
            lp = self.local_pos[i]
            lq = self.local_quat[i]

            if self.joint_dofs[i] == 1:
                axis = self.joint_axes[i]
                ang = dof[:, di]
                di += 1
                dq = R.from_rotvec(axis * ang[:, None]).as_quat()
            else:
                dq = np.tile([0, 0, 0, 1], (N, 1))

            rot[:, i] = (
                R.from_quat(rot[:, p]) *
                R.from_quat(lq) *
                R.from_quat(dq)
            ).as_quat()

            pos[:, i] = pos[:, p] + R.from_quat(rot[:, p]).apply(lp)

        return pos, rot


class RobotRenderer:
    """机器人离线渲染器"""
    
    def __init__(self, xml_path: Path):
        self.xml_path = xml_path
        self.kin = KinematicsModelLite(xml_path)
        self.body_geoms = load_robot_visual_geoms(xml_path)
        
        self.pos = None
        self.rot = None
        self.T = 0
        self.fps = 30
        
    def load_motion(self, motion_pkl: Path):
        """加载动作数据"""
        with open(motion_pkl, "rb") as f:
            motion = pickle.load(f)

        root_pos = motion["root_pos"]
        root_rot = motion["root_rot"]
        dof = motion["dof_pos"]
        self.fps = motion.get("fps", 30)

        pos, rot = self.kin.forward(root_pos, root_rot, dof)

        pos = pos @ T_ZUP_TO_YUP
        rot = R.from_quat(rot.reshape(-1, 4)).as_matrix()
        rot = np.einsum("ij,njk->nik", T_ZUP_TO_YUP.T, rot)
        rot = R.from_matrix(rot).as_quat().reshape(pos.shape[0], -1, 4)

        self.pos = pos
        self.rot = rot
        self.T = pos.shape[0]
        
    def get_meshes_at_frame(self, frame: int, offset: np.ndarray = np.array([0, 0, 0])) -> List[trimesh.Trimesh]:
        """获取指定帧的所有网格"""
        meshes = []
        
        for i, name in enumerate(self.kin.body_names):
            if name not in self.body_geoms:
                continue
                
            body_pos = self.pos[frame, i] + offset
            body_rot = self.rot[frame, i]
            
            T = np.eye(4)
            T[:3, :3] = R.from_quat(body_rot).as_matrix()
            T[:3, 3] = body_pos
            
            for geom in self.body_geoms[name]:
                mesh_copy = geom.copy()
                mesh_copy.apply_transform(T)
                meshes.append(mesh_copy)
                
        return meshes


class SMPLXRenderer:
    """SMPLX 离线渲染器"""
    
    def __init__(self, model_path: Path):
        if not HAS_SMPLX:
            raise RuntimeError("SMPLX not available")
            
        self.device = torch.device("cpu")
        self.model = smplx.create(
            model_path=str(model_path.parent),
            model_type="smplx",
            gender="neutral",
            use_pca=False,
            batch_size=1,
        ).to(self.device)
        
        self.betas = None
        self.root_orient = None
        self.pose_body = None
        self.pose_hand = None
        self.pose_jaw = None
        self.pose_eye = None
        self.trans = None
        self.T = 0
        self.fps = 30
        
    def load_motion(self, motion_npz: Path):
        """加载动作数据"""
        data = np.load(motion_npz, allow_pickle=True)

        self.fps = int(data["mocap_frame_rate"])
        self.T = data["root_orient"].shape[0]

        self.betas = torch.tensor(data["betas"], device=self.device).float()
        self.root_orient = torch.tensor(data["root_orient"], device=self.device).float()
        self.pose_body = torch.tensor(data["pose_body"], device=self.device).float()
        self.pose_hand = torch.tensor(data["pose_hand"], device=self.device).float()
        self.pose_jaw = torch.tensor(data["pose_jaw"], device=self.device).float()
        self.pose_eye = torch.tensor(data["pose_eye"], device=self.device).float()
        self.trans = torch.tensor(data["trans"], device=self.device).float()
        
    def get_mesh_at_frame(self, frame: int, offset: np.ndarray = np.array([0, 0, 0])) -> trimesh.Trimesh:
        """获取指定帧的网格"""
        with torch.no_grad():
            out = self.model(
                betas=self.betas.unsqueeze(0),
                global_orient=self.root_orient[frame].unsqueeze(0),
                body_pose=self.pose_body[frame].unsqueeze(0),
                left_hand_pose=self.pose_hand[frame, :45].unsqueeze(0),
                right_hand_pose=self.pose_hand[frame, 45:].unsqueeze(0),
                jaw_pose=self.pose_jaw[frame].unsqueeze(0),
                leye_pose=self.pose_eye[frame, :3].unsqueeze(0),
                reye_pose=self.pose_eye[frame, 3:].unsqueeze(0),
                transl=self.trans[frame].unsqueeze(0),
            )

        vertices = out.vertices[0].cpu().numpy() + offset
        faces = self.model.faces
        
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=[180, 200, 255, 255])
        
        return mesh


def create_scene_with_lighting():
    """创建带光照的场景"""
    scene = pyrender.Scene(ambient_light=[0.3, 0.3, 0.3], bg_color=[0.95, 0.95, 0.95, 1.0])
    
    # 添加地面网格 (放在 y=-1.0 的位置，确保机器人完全在地面上方)
    ground_size = 20.0
    ground = trimesh.creation.box(extents=[ground_size, 0.01, ground_size])
    ground.visual = trimesh.visual.ColorVisuals(ground, face_colors=[180, 180, 180, 255])
    ground_mesh = pyrender.Mesh.from_trimesh(ground, smooth=False)
    ground_pose = np.eye(4)
    ground_pose[1, 3] = -1.0  # 地面大幅下移
    scene.add(ground_mesh, pose=ground_pose)
    
    # 添加方向光
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    light_pose = np.eye(4)
    light_pose[:3, :3] = R.from_euler('xyz', [-45, 30, 0], degrees=True).as_matrix()
    scene.add(light, pose=light_pose)
    
    # 添加填充光
    fill_light = pyrender.DirectionalLight(color=[0.8, 0.8, 1.0], intensity=1.5)
    fill_pose = np.eye(4)
    fill_pose[:3, :3] = R.from_euler('xyz', [-30, -60, 0], degrees=True).as_matrix()
    scene.add(fill_light, pose=fill_pose)
    
    return scene


def setup_camera(scene, distance: float = 4.0, height: float = 1.0, angle: float = 30):
    """设置相机"""
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.5)
    
    # 相机位置
    cam_x = distance * np.sin(np.radians(angle))
    cam_z = distance * np.cos(np.radians(angle))
    cam_y = height
    
    # 相机朝向目标点 (机器人躯干中心位置)
    cam_pos = np.array([cam_x, cam_y, cam_z])
    target = np.array([0, 0.5, 0])  # 看向机器人中心
    
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    
    up = np.array([0, 1, 0])
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    
    up = np.cross(right, forward)
    
    cam_pose = np.eye(4)
    cam_pose[:3, 0] = right
    cam_pose[:3, 1] = up
    cam_pose[:3, 2] = -forward
    cam_pose[:3, 3] = cam_pos
    
    scene.add(camera, pose=cam_pose)
    
    return camera


def render_motion_to_video(
    output_path: Path,
    robot_renderer: Optional[RobotRenderer] = None,
    smplx_renderer: Optional[SMPLXRenderer] = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    show_progress: bool = True
):
    """渲染动作到视频"""
    
    # 确定帧数
    num_frames = 0
    if robot_renderer and robot_renderer.T > 0:
        num_frames = robot_renderer.T
        fps = robot_renderer.fps
    elif smplx_renderer and smplx_renderer.T > 0:
        num_frames = smplx_renderer.T
        fps = smplx_renderer.fps
    else:
        raise ValueError("No motion data loaded")
    
    # 创建渲染器
    renderer = pyrender.OffscreenRenderer(width, height)
    
    # 准备视频写入
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output_path), fps=fps, quality=8)
    
    # 渲染每一帧
    frame_iter = range(num_frames)
    if show_progress:
        frame_iter = tqdm(frame_iter, desc=f"Rendering {output_path.name}")
    
    for frame_idx in frame_iter:
        # 创建新场景
        scene = create_scene_with_lighting()
        setup_camera(scene, distance=4.5, height=1.0, angle=30)
        
        # 添加机器人网格 (居中显示)
        if robot_renderer and robot_renderer.T > 0:
            robot_frame = min(frame_idx, robot_renderer.T - 1)
            robot_meshes = robot_renderer.get_meshes_at_frame(robot_frame, offset=np.array([0, 0, 0]))
            for mesh in robot_meshes:
                pyrender_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
                scene.add(pyrender_mesh)
        
        # 添加 SMPLX 网格
        if smplx_renderer and smplx_renderer.T > 0:
            smplx_frame = min(frame_idx, smplx_renderer.T - 1)
            smplx_mesh = smplx_renderer.get_mesh_at_frame(smplx_frame, offset=np.array([-1.5, 0, 0]))
            pyrender_mesh = pyrender.Mesh.from_trimesh(smplx_mesh, smooth=False)
            scene.add(pyrender_mesh)
        
        # 渲染
        color, _ = renderer.render(scene)
        writer.append_data(color)
    
    writer.close()
    renderer.delete()
    
    return num_frames


def render_single_motion(motion: dict, video_dir: Path, width: int, height: int, 
                         robot_only: bool, smplx_only: bool, all_variants: bool) -> Tuple[str, bool, str]:
    """渲染单个动作到视频 (用于并行处理)
    
    Returns:
        (motion_name, success, message)
    """
    try:
        # 确定输出路径
        if all_variants:
            video_name = f"{motion['name']}_{motion['motion_id']}.mp4"
        else:
            video_name = f"{motion['name']}.mp4"
        video_path = video_dir / video_name
        
        # 创建机器人渲染器
        robot_renderer = None
        if not smplx_only:
            robot_xml = ROBOT_XML_DICT.get(motion["robot_type"])
            if robot_xml and robot_xml.exists():
                robot_renderer = RobotRenderer(robot_xml)
                robot_renderer.load_motion(motion["robot_file"])
        
        # SMPLX 渲染器
        smplx_renderer = None
        if HAS_SMPLX and not robot_only and motion["smplx_file"]:
            try:
                smplx_renderer = SMPLXRenderer(GMR_BODY_MODELS_DIR)
                smplx_renderer.load_motion(motion["smplx_file"])
            except Exception:
                smplx_renderer = None
        
        # 渲染
        num_frames = render_motion_to_video(
            video_path,
            robot_renderer=robot_renderer if not smplx_only else None,
            smplx_renderer=smplx_renderer,
            width=width,
            height=height,
            show_progress=False,  # 并行时不显示进度条
        )
        
        return (motion['name'], True, f"✅ {video_name} ({num_frames} 帧)")
        
    except Exception as e:
        return (motion['name'], False, f"❌ {motion['name']}: {e}")


def get_all_motions(outputs_dir: Path, first_only: bool = True) -> List[dict]:
    """获取所有动作
    
    Args:
        outputs_dir: 动作输出目录
        first_only: 是否只获取每个文件夹中的第一个动作 (index 0)
    """
    motions = []
    
    for motion_dir in sorted(outputs_dir.iterdir()):
        if not motion_dir.is_dir():
            continue
        
        gmr_dir = motion_dir / "gmr"
        cvt_dir = motion_dir / "cvt"
        
        if not gmr_dir.exists():
            continue
        
        # 读取 meta.json
        meta_file = motion_dir / "meta.json"
        meta = {}
        if meta_file.exists():
            with open(meta_file, "r") as f:
                meta = json.load(f)
        
        # 获取机器人类型
        robot_type = meta.get("robot", "unitree_g1")
        
        # 遍历动作文件
        pkl_files = sorted(gmr_dir.glob("*.pkl"))
        
        # 如果 first_only 为 True，只取第一个 (通常是 *_000.pkl)
        if first_only and pkl_files:
            pkl_files = [pkl_files[0]]
        
        for pkl_file in pkl_files:
            motion_id = pkl_file.stem
            npz_file = cvt_dir / f"{motion_id}.npz"
            
            motions.append({
                "name": motion_dir.name,
                "motion_id": motion_id,
                "robot_file": pkl_file,
                "smplx_file": npz_file if npz_file.exists() else None,
                "robot_type": robot_type,
                "prompt": meta.get("prompt", motion_dir.name),
            })
    
    return motions


def main():
    parser = argparse.ArgumentParser(description="批量录制动作视频")
    parser.add_argument("--outputs_dir", type=Path, default=PROJECT_ROOT / "outputs",
                        help="动作输出目录")
    parser.add_argument("--video_dir", type=Path, default=PROJECT_ROOT / "video",
                        help="视频保存目录")
    parser.add_argument("--width", type=int, default=1280, help="视频宽度")
    parser.add_argument("--height", type=int, default=720, help="视频高度")
    parser.add_argument("--robot_only", action="store_true", help="仅渲染机器人")
    parser.add_argument("--smplx_only", action="store_true", help="仅渲染 SMPLX")
    parser.add_argument("--motion", type=str, default=None, help="指定动作名称 (可选)")
    parser.add_argument("--all_variants", action="store_true", 
                        help="处理每个prompt的所有变体 (默认只处理第一个)")
    parser.add_argument("--workers", type=int, default=1, 
                        help="并行处理的工作进程数 (默认为1)")
    
    args = parser.parse_args()
    
    # 创建视频目录
    args.video_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取动作 (默认只取每个文件夹的第一个动作)
    motions = get_all_motions(args.outputs_dir, first_only=not args.all_variants)
    
    if args.motion:
        motions = [m for m in motions if m["name"] == args.motion or m["motion_id"] == args.motion]
    
    if not motions:
        print("❌ 没有找到动作")
        return
    
    print(f"\n📹 准备录制 {len(motions)} 个动作视频")
    print(f"📂 保存目录: {args.video_dir}")
    print(f"🔧 并行进程数: {args.workers}\n")
    
    success_count = 0
    
    if args.workers > 1:
        # 并行处理
        print("🚀 开始并行录制...\n")
        
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            # 提交所有任务
            futures = {
                executor.submit(
                    render_single_motion, 
                    motion, 
                    args.video_dir, 
                    args.width, 
                    args.height,
                    args.robot_only,
                    args.smplx_only,
                    args.all_variants
                ): motion for motion in motions
            }
            
            # 使用 tqdm 显示总体进度
            with tqdm(total=len(motions), desc="录制进度") as pbar:
                for future in as_completed(futures):
                    motion_name, success, message = future.result()
                    if success:
                        success_count += 1
                    tqdm.write(message)
                    pbar.update(1)
    else:
        # 串行处理 (原有逻辑)
        # SMPLX 渲染器 (共享)
        smplx_renderer = None
        if HAS_SMPLX and not args.robot_only:
            try:
                smplx_renderer = SMPLXRenderer(GMR_BODY_MODELS_DIR)
                print("✅ SMPLX 渲染器已初始化")
            except Exception as e:
                print(f"⚠️  SMPLX 渲染器初始化失败: {e}")
                smplx_renderer = None
        
        # 录制每个动作
        for motion in motions:
            print(f"\n🎬 录制: {motion['name']}/{motion['motion_id']}")
            print(f"   提示词: {motion['prompt']}")
            
            try:
                # 创建机器人渲染器
                robot_renderer = None
                if not args.smplx_only:
                    robot_xml = ROBOT_XML_DICT.get(motion["robot_type"])
                    if robot_xml and robot_xml.exists():
                        robot_renderer = RobotRenderer(robot_xml)
                        robot_renderer.load_motion(motion["robot_file"])
                    else:
                        print(f"   ⚠️  找不到机器人配置: {motion['robot_type']}")
                
                # 加载 SMPLX 动作
                if smplx_renderer and motion["smplx_file"] and not args.robot_only:
                    smplx_renderer.load_motion(motion["smplx_file"])
                
                # 确定输出路径
                if args.all_variants:
                    video_name = f"{motion['name']}_{motion['motion_id']}.mp4"
                else:
                    video_name = f"{motion['name']}.mp4"
                video_path = args.video_dir / video_name
                
                # 渲染
                smplx_for_render = None
                if not args.robot_only and smplx_renderer and motion["smplx_file"]:
                    smplx_for_render = smplx_renderer
                    
                num_frames = render_motion_to_video(
                    video_path,
                    robot_renderer=robot_renderer if not args.smplx_only else None,
                    smplx_renderer=smplx_for_render,
                    width=args.width,
                    height=args.height,
                )
                
                print(f"   ✅ 已保存: {video_path} ({num_frames} 帧)")
                success_count += 1
                
            except Exception as e:
                print(f"   ❌ 录制失败: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\n🎉 完成! 成功录制 {success_count}/{len(motions)} 个视频")
    print(f"📂 视频保存在: {args.video_dir}")


if __name__ == "__main__":
    main()

