#!/usr/bin/env python3
"""
将 SMPL 手臂轨迹转换为 OpenArm 关节角度

使用数值 IK 求解，输出可以直接播放的轨迹

输入: arm_motion.pkl (extract_arm_motion.py 的输出)
输出: openarm_trajectory.pkl
"""

import argparse
import numpy as np
import pickle
from pathlib import Path
import sys

# 添加 OpenArm 控制器路径
OPENARM_PATH = Path("/home/arenalabs/Desktop/openarm_hardware/mujoco")
sys.path.insert(0, str(OPENARM_PATH))

from src.controller import OpenArmController


def simple_ik(ctrl: OpenArmController, 
              target_pos: np.ndarray, 
              arm: str = 'left',
              max_iter: int = 50,
              tolerance: float = 0.005) -> np.ndarray:
    """
    简单的数值 IK 求解器
    
    Args:
        ctrl: OpenArm 控制器
        target_pos: 目标末端位置 (3,)
        arm: 'left' 或 'right'
        max_iter: 最大迭代次数
        tolerance: 位置误差容忍度 (米)
        
    Returns:
        关节角度 (7,)
    """
    # 获取当前关节位置作为初始值
    if arm == 'left':
        qpos = ctrl.get_left_arm()
    else:
        qpos = ctrl.get_right_arm()
    
    for _ in range(max_iter):
        # 设置当前关节位置
        if arm == 'left':
            ctrl.set_left_arm_target(qpos)
        else:
            ctrl.set_right_arm_target(qpos)
        ctrl.forward()
        
        # 获取当前末端位置和误差
        ee = ctrl.get_ee_pose(arm)
        error = target_pos - ee['position']
        
        if np.linalg.norm(error) < tolerance:
            break
        
        # 获取雅可比矩阵
        jacp, _ = ctrl.get_jacobian(arm)
        
        # 伪逆求解
        # dq = J^+ @ error
        dq = np.linalg.pinv(jacp) @ error
        
        # 更新关节角度（带阻尼）
        qpos = qpos + 0.5 * dq
        
        # 裁剪到关节限位
        if arm == 'left':
            for i in range(7):
                limits = ctrl._ctrl_limits[ctrl.CTRL_LEFT_J1 + i]
                qpos[i] = np.clip(qpos[i], limits[0], limits[1])
        else:
            for i in range(7):
                limits = ctrl._ctrl_limits[ctrl.CTRL_RIGHT_J1 + i]
                qpos[i] = np.clip(qpos[i], limits[0], limits[1])
    
    return qpos


def transform_smpl_to_openarm(pos: np.ndarray) -> np.ndarray:
    """
    将 SMPL 坐标系转换到 OpenArm 坐标系
    
    SMPL: X-前, Y-左, Z-上 (人面向 X 轴正方向)
    OpenArm: 假设机器人面向 X 轴正方向，肩膀位于原点附近
    
    需要：
    1. 平移：将 SMPL 肩膀位置对齐到 OpenArm 肩膀位置
    2. 缩放：人类手臂长度 -> 机器人手臂长度
    """
    # OpenArm 的肩膀大约在 y=±0.15 的位置
    # SMPL 数据中心在身体中心，需要偏移
    
    # 简单起见，先做一个线性变换
    # 这里需要根据实际标定调整
    
    transformed = pos.copy()
    
    # SMPL 的 Y 是左右方向，Z 是上下方向
    # 假设 OpenArm 坐标系一致
    
    # 缩放系数（人类手臂 vs OpenArm 手臂）
    # 人类手臂总长约 0.6m，OpenArm 手臂总长需要从模型获取
    # 暂时假设 1:1
    scale = 0.8  # 可调整
    
    transformed *= scale
    
    return transformed


def convert_arm_motion_to_openarm(arm_data: dict, 
                                   ctrl: OpenArmController,
                                   use_ik: bool = True) -> dict:
    """
    将手臂动作数据转换为 OpenArm 关节轨迹
    
    Args:
        arm_data: extract_arm_motion.py 的输出
        ctrl: OpenArm 控制器
        use_ik: 是否使用 IK 求解，False 则只输出末端轨迹
        
    Returns:
        {
            'fps': 30,
            'num_frames': N,
            'left_arm': (N, 7),   # 左臂关节角度
            'right_arm': (N, 7),  # 右臂关节角度
            'left_wrist_target': (N, 3),  # 左腕目标位置（用于调试）
            'right_wrist_target': (N, 3), # 右腕目标位置（用于调试）
        }
    """
    num_frames = arm_data['num_frames']
    
    result = {
        'fps': arm_data['fps'],
        'num_frames': num_frames,
        'left_arm': np.zeros((num_frames, 7)),
        'right_arm': np.zeros((num_frames, 7)),
        'left_wrist_target': np.zeros((num_frames, 3)),
        'right_wrist_target': np.zeros((num_frames, 3)),
        'left_gripper': np.zeros(num_frames),
        'right_gripper': np.zeros(num_frames),
    }
    
    # 获取 OpenArm 末端在初始状态的位置
    ctrl.reset()
    ctrl.forward()
    left_ee_init = ctrl.get_ee_pose('left')['position']
    right_ee_init = ctrl.get_ee_pose('right')['position']
    
    print(f"OpenArm 初始末端位置:")
    print(f"  Left:  {left_ee_init}")
    print(f"  Right: {right_ee_init}")
    
    # 计算 SMPL 手腕的初始位置和偏移
    smpl_left_wrist_init = arm_data['left_wrist'][0]
    smpl_right_wrist_init = arm_data['right_wrist'][0]
    
    print(f"SMPL 初始手腕位置:")
    print(f"  Left:  {smpl_left_wrist_init}")
    print(f"  Right: {smpl_right_wrist_init}")
    
    # 计算偏移（将 SMPL 坐标系对齐到 OpenArm）
    # 使用第一帧对齐
    left_offset = left_ee_init - transform_smpl_to_openarm(smpl_left_wrist_init)
    right_offset = right_ee_init - transform_smpl_to_openarm(smpl_right_wrist_init)
    
    print(f"\n开始转换 {num_frames} 帧...")
    
    for i in range(num_frames):
        # 转换目标位置
        left_target = transform_smpl_to_openarm(arm_data['left_wrist'][i]) + left_offset
        right_target = transform_smpl_to_openarm(arm_data['right_wrist'][i]) + right_offset
        
        result['left_wrist_target'][i] = left_target
        result['right_wrist_target'][i] = right_target
        
        if use_ik:
            # 使用 IK 求解关节角度
            # 用上一帧的解作为初始值（连续性）
            if i > 0:
                ctrl.set_left_arm_target(result['left_arm'][i-1])
                ctrl.set_right_arm_target(result['right_arm'][i-1])
                ctrl.forward()
            
            result['left_arm'][i] = simple_ik(ctrl, left_target, 'left')
            result['right_arm'][i] = simple_ik(ctrl, right_target, 'right')
        
        # 夹爪保持打开
        result['left_gripper'][i] = 0.02
        result['right_gripper'][i] = 0.02
        
        if (i + 1) % 30 == 0:
            print(f"  已处理 {i+1}/{num_frames} 帧")
    
    print("转换完成!")
    return result


def save_openarm_trajectory(traj: dict, output_path: Path):
    """保存 OpenArm 轨迹"""
    with open(output_path, 'wb') as f:
        pickle.dump(traj, f)
    print(f"Saved trajectory to: {output_path}")


def play_trajectory(ctrl: OpenArmController, traj: dict, speed: float = 1.0):
    """
    在 MuJoCo 中播放轨迹
    
    Args:
        ctrl: OpenArm 控制器
        traj: openarm_trajectory.pkl 的内容
        speed: 播放速度倍数
    """
    import time
    
    fps = traj['fps'] * speed
    frame_time = 1.0 / fps
    
    num_frames = traj['num_frames']
    
    print(f"播放轨迹: {num_frames} 帧 @ {fps:.1f} fps")
    
    with ctrl.launch_passive_viewer() as viewer:
        for i in range(num_frames):
            if not viewer.is_running():
                break
            
            # 设置目标
            ctrl.set_left_arm_target(traj['left_arm'][i])
            ctrl.set_right_arm_target(traj['right_arm'][i])
            ctrl.set_left_gripper(traj['left_gripper'][i])
            ctrl.set_right_gripper(traj['right_gripper'][i])
            
            # 仿真步进
            ctrl.step(10)  # 10步仿真
            viewer.sync()
            
            time.sleep(frame_time)
        
        print("播放完成")
        # 保持窗口打开
        while viewer.is_running():
            ctrl.step()
            viewer.sync()
            time.sleep(0.01)


def main():
    parser = argparse.ArgumentParser(description='将 SMPL 手臂动作转换为 OpenArm 轨迹')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入的 arm_motion.pkl 文件')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出的 openarm_trajectory.pkl 文件')
    parser.add_argument('--play', '-p', action='store_true',
                        help='转换后播放轨迹')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='播放速度')
    parser.add_argument('--no-ik', action='store_true',
                        help='跳过 IK 求解，只输出末端目标位置')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    # 加载手臂数据
    print(f"Loading arm motion from: {input_path}")
    with open(input_path, 'rb') as f:
        arm_data = pickle.load(f)
    
    print(f"  Num frames: {arm_data['num_frames']}")
    print(f"  FPS: {arm_data['fps']}")
    
    # 初始化 OpenArm 控制器
    print("\nInitializing OpenArm controller...")
    ctrl = OpenArmController()
    
    # 转换
    print("\nConverting to OpenArm trajectory...")
    traj = convert_arm_motion_to_openarm(arm_data, ctrl, use_ik=not args.no_ik)
    
    # 保存
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_suffix('.openarm.pkl')
    
    save_openarm_trajectory(traj, output_path)
    
    # 播放
    if args.play:
        print("\n开始播放轨迹...")
        play_trajectory(ctrl, traj, args.speed)


if __name__ == '__main__':
    main()
