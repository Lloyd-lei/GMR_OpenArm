#!/usr/bin/env python3
"""
从 SMPL-X 动作数据中提取手臂关键点
用于映射到 OpenArm 双臂机器人

输出格式：
{
    "fps": 30,
    "num_frames": N,
    "left_shoulder": (N, 3),   # 左肩位置
    "left_elbow": (N, 3),      # 左肘位置
    "left_wrist": (N, 3),      # 左腕位置
    "right_shoulder": (N, 3),  # 右肩位置
    "right_elbow": (N, 3),     # 右肘位置
    "right_wrist": (N, 3),     # 右腕位置
    "left_shoulder_rot": (N, 4),   # 左肩旋转 (quaternion wxyz)
    "left_elbow_rot": (N, 4),
    "left_wrist_rot": (N, 4),
    "right_shoulder_rot": (N, 4),
    "right_elbow_rot": (N, 4),
    "right_wrist_rot": (N, 4),
}
"""

import argparse
import numpy as np
import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import smplx
    import torch
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False
    print("Warning: smplx not available, using simplified extraction")

# SMPL-X 关节索引 (参考 SMPL-X 文档)
# https://meshcapade.wiki/SMPL#skeleton-layout
SMPLX_JOINT_NAMES = {
    'left_shoulder': 16,
    'left_elbow': 18,
    'left_wrist': 20,
    'right_shoulder': 17,
    'right_elbow': 19,
    'right_wrist': 21,
    'left_hand': 22,
    'right_hand': 23,
}

def load_smplx_motion(npz_path: Path) -> dict:
    """加载 SMPL-X 格式的动作数据"""
    data = np.load(npz_path)
    return {
        'poses': data['poses'],      # (N, 165) 或 (N, 63) body pose
        'trans': data['trans'],      # (N, 3) 全局位移
        'betas': data.get('betas', np.zeros(10)),  # 体型参数
    }


def extract_arm_keypoints_simple(motion_data: dict) -> dict:
    """
    简化版：从 pose 参数估算关节位置
    假设标准体型，使用固定的骨骼长度
    """
    poses = motion_data['poses']
    trans = motion_data['trans']
    num_frames = poses.shape[0]
    
    # 标准人体骨骼长度 (米)
    UPPER_ARM_LENGTH = 0.28
    FOREARM_LENGTH = 0.25
    
    # 肩膀相对于身体中心的偏移
    SHOULDER_OFFSET_Y = 0.18  # 肩宽的一半
    SHOULDER_OFFSET_Z = 0.15  # 肩膀高度
    
    # 从 pose 参数提取关节旋转
    # SMPL-X pose: 全局旋转(3) + 身体关节(21*3=63) + 手(30) + 下颌+眼睛(9)...
    # body pose 索引: 0=pelvis, 1=left_hip, ..., 16=left_shoulder, 17=right_shoulder, 18=left_elbow, 19=right_elbow, 20=left_wrist, 21=right_wrist
    
    def axis_angle_to_rotation_matrix(axis_angle):
        """轴角转旋转矩阵"""
        angle = np.linalg.norm(axis_angle)
        if angle < 1e-6:
            return np.eye(3)
        axis = axis_angle / angle
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    def rotation_matrix_to_quaternion(R):
        """旋转矩阵转四元数 (wxyz)"""
        trace = np.trace(R)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        return np.array([w, x, y, z])
    
    # 输出数组
    result = {
        'fps': 30,
        'num_frames': num_frames,
        'left_shoulder': np.zeros((num_frames, 3)),
        'left_elbow': np.zeros((num_frames, 3)),
        'left_wrist': np.zeros((num_frames, 3)),
        'right_shoulder': np.zeros((num_frames, 3)),
        'right_elbow': np.zeros((num_frames, 3)),
        'right_wrist': np.zeros((num_frames, 3)),
        'left_shoulder_rot': np.zeros((num_frames, 4)),
        'left_elbow_rot': np.zeros((num_frames, 4)),
        'left_wrist_rot': np.zeros((num_frames, 4)),
        'right_shoulder_rot': np.zeros((num_frames, 4)),
        'right_elbow_rot': np.zeros((num_frames, 4)),
        'right_wrist_rot': np.zeros((num_frames, 4)),
    }
    
    for i in range(num_frames):
        # 全局旋转
        global_rot = axis_angle_to_rotation_matrix(poses[i, :3])
        
        # 肩膀位置 (相对于身体中心)
        body_center = trans[i]
        
        # 左肩
        left_shoulder_local = np.array([0, SHOULDER_OFFSET_Y, SHOULDER_OFFSET_Z])
        result['left_shoulder'][i] = body_center + global_rot @ left_shoulder_local
        
        # 右肩
        right_shoulder_local = np.array([0, -SHOULDER_OFFSET_Y, SHOULDER_OFFSET_Z])
        result['right_shoulder'][i] = body_center + global_rot @ right_shoulder_local
        
        # 从 pose 提取关节旋转
        # body pose 从索引 3 开始，每个关节 3 个参数
        left_shoulder_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 16*3 : 3 + 17*3])
        right_shoulder_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 17*3 : 3 + 18*3])
        left_elbow_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 18*3 : 3 + 19*3])
        right_elbow_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 19*3 : 3 + 20*3])
        left_wrist_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 20*3 : 3 + 21*3])
        right_wrist_rot = axis_angle_to_rotation_matrix(poses[i, 3 + 21*3 : 3 + 22*3])
        
        # 计算肘部位置 (沿上臂方向)
        left_upper_arm_dir = global_rot @ left_shoulder_rot @ np.array([0, 0, -1])
        result['left_elbow'][i] = result['left_shoulder'][i] + left_upper_arm_dir * UPPER_ARM_LENGTH
        
        right_upper_arm_dir = global_rot @ right_shoulder_rot @ np.array([0, 0, -1])
        result['right_elbow'][i] = result['right_shoulder'][i] + right_upper_arm_dir * UPPER_ARM_LENGTH
        
        # 计算腕部位置 (沿前臂方向)
        left_forearm_dir = global_rot @ left_shoulder_rot @ left_elbow_rot @ np.array([0, 0, -1])
        result['left_wrist'][i] = result['left_elbow'][i] + left_forearm_dir * FOREARM_LENGTH
        
        right_forearm_dir = global_rot @ right_shoulder_rot @ right_elbow_rot @ np.array([0, 0, -1])
        result['right_wrist'][i] = result['right_elbow'][i] + right_forearm_dir * FOREARM_LENGTH
        
        # 保存旋转（四元数）
        result['left_shoulder_rot'][i] = rotation_matrix_to_quaternion(global_rot @ left_shoulder_rot)
        result['right_shoulder_rot'][i] = rotation_matrix_to_quaternion(global_rot @ right_shoulder_rot)
        result['left_elbow_rot'][i] = rotation_matrix_to_quaternion(global_rot @ left_shoulder_rot @ left_elbow_rot)
        result['right_elbow_rot'][i] = rotation_matrix_to_quaternion(global_rot @ right_shoulder_rot @ right_elbow_rot)
        result['left_wrist_rot'][i] = rotation_matrix_to_quaternion(global_rot @ left_shoulder_rot @ left_elbow_rot @ left_wrist_rot)
        result['right_wrist_rot'][i] = rotation_matrix_to_quaternion(global_rot @ right_shoulder_rot @ right_elbow_rot @ right_wrist_rot)
    
    return result


def extract_arm_keypoints_smplx(motion_data: dict, smplx_model_path: str) -> dict:
    """
    使用 SMPL-X 模型精确计算关节位置
    """
    if not SMPLX_AVAILABLE:
        print("SMPL-X not available, falling back to simple extraction")
        return extract_arm_keypoints_simple(motion_data)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载 SMPL-X 模型
    model = smplx.create(
        smplx_model_path,
        model_type='smplx',
        gender='neutral',
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)
    
    poses = torch.tensor(motion_data['poses'], dtype=torch.float32, device=device)
    trans = torch.tensor(motion_data['trans'], dtype=torch.float32, device=device)
    
    num_frames = poses.shape[0]
    
    # 准备输出
    result = {
        'fps': 30,
        'num_frames': num_frames,
    }
    
    # 分批处理避免 OOM
    batch_size = 32
    all_joints = []
    
    for start in range(0, num_frames, batch_size):
        end = min(start + batch_size, num_frames)
        batch_poses = poses[start:end]
        batch_trans = trans[start:end]
        
        # 分解 pose 参数
        global_orient = batch_poses[:, :3]
        body_pose = batch_poses[:, 3:66]
        
        with torch.no_grad():
            output = model(
                global_orient=global_orient,
                body_pose=body_pose,
                transl=batch_trans,
            )
            all_joints.append(output.joints.cpu().numpy())
    
    joints = np.concatenate(all_joints, axis=0)  # (N, 127, 3)
    
    # 提取手臂关键点
    for name, idx in SMPLX_JOINT_NAMES.items():
        result[name] = joints[:, idx, :]
    
    return result


def save_arm_motion(arm_data: dict, output_path: Path):
    """保存手臂动作数据"""
    with open(output_path, 'wb') as f:
        pickle.dump(arm_data, f)
    print(f"Saved arm motion to: {output_path}")


def visualize_arm_motion(arm_data: dict):
    """简单可视化手臂轨迹"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("matplotlib not available for visualization")
        return
    
    fig = plt.figure(figsize=(12, 5))
    
    # 左手轨迹
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(arm_data['left_wrist'][:, 0], 
             arm_data['left_wrist'][:, 1], 
             arm_data['left_wrist'][:, 2], 'b-', label='Left Wrist')
    ax1.plot(arm_data['left_elbow'][:, 0], 
             arm_data['left_elbow'][:, 1], 
             arm_data['left_elbow'][:, 2], 'b--', alpha=0.5, label='Left Elbow')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Left Arm Trajectory')
    ax1.legend()
    
    # 右手轨迹
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot(arm_data['right_wrist'][:, 0], 
             arm_data['right_wrist'][:, 1], 
             arm_data['right_wrist'][:, 2], 'r-', label='Right Wrist')
    ax2.plot(arm_data['right_elbow'][:, 0], 
             arm_data['right_elbow'][:, 1], 
             arm_data['right_elbow'][:, 2], 'r--', alpha=0.5, label='Right Elbow')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Right Arm Trajectory')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('arm_trajectory.png', dpi=150)
    print("Saved visualization to: arm_trajectory.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='从 SMPL-X 提取手臂动作')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入的 SMPL-X npz 文件路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出的 pickle 文件路径')
    parser.add_argument('--smplx-model', type=str, default=None,
                        help='SMPL-X 模型路径 (可选，用于精确计算)')
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='可视化手臂轨迹')
    parser.add_argument('--info', action='store_true',
                        help='只显示动作信息')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    # 加载动作数据
    print(f"Loading motion from: {input_path}")
    motion_data = load_smplx_motion(input_path)
    
    print(f"  Poses shape: {motion_data['poses'].shape}")
    print(f"  Trans shape: {motion_data['trans'].shape}")
    print(f"  Num frames: {motion_data['poses'].shape[0]}")
    print(f"  Duration: {motion_data['poses'].shape[0] / 30:.2f}s @ 30fps")
    
    if args.info:
        return
    
    # 提取手臂关键点
    print("\nExtracting arm keypoints...")
    if args.smplx_model:
        arm_data = extract_arm_keypoints_smplx(motion_data, args.smplx_model)
    else:
        arm_data = extract_arm_keypoints_simple(motion_data)
    
    print(f"  Left wrist range: {arm_data['left_wrist'].min(axis=0)} to {arm_data['left_wrist'].max(axis=0)}")
    print(f"  Right wrist range: {arm_data['right_wrist'].min(axis=0)} to {arm_data['right_wrist'].max(axis=0)}")
    
    # 保存
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_suffix('.arm.pkl')
    
    save_arm_motion(arm_data, output_path)
    
    # 可视化
    if args.visualize:
        visualize_arm_motion(arm_data)


if __name__ == '__main__':
    main()
