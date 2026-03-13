#!/usr/bin/env python3
"""
简单的动作生成 CLI
输入 prompt 生成动作，然后可选启动 Viser 可视化
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import (
    PROJECT_ROOT, 
    HYM_DIR, 
    GMR_DIR, 
    HYM_CHECKPOINT_DIR,
    GMR_BODY_MODELS_DIR,
    ROBOT_XML_DICT
)
from g2h.convert_smpl import convert_to_smplx
from g2h.visualise import play

T2M_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "t2m"
CVT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cvt"
GMR_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gmr"


def generate_motion_id():
    """生成唯一的数字 ID"""
    # 扫描现有的最大 ID
    max_id = 0
    for subset_dir in GMR_OUTPUT_DIR.iterdir():
        if not subset_dir.is_dir():
            continue
        for pkl_file in subset_dir.glob("*.pkl"):
            try:
                base_id = int(pkl_file.stem.split('_')[0])
                max_id = max(max_id, base_id)
            except:
                pass
    return max_id + 1


def run_t2m(prompt: str, duration: float, num_seeds: int = 4, motion_id: int = None):
    """运行 Text-to-Motion 生成"""
    if motion_id is None:
        motion_id = generate_motion_id()
    
    # 创建临时 prompt 文件
    subset_name = "cli_generation"
    prompt_file = T2M_OUTPUT_DIR / "cli_temp" / f"{motion_id:08d}.json"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 计算帧数 (30fps)
    frames = int(duration * 30)
    
    prompt_data = {
        subset_name: [
            f"{prompt}#{frames}#{motion_id:08d}"
        ]
    }
    
    with open(prompt_file, 'w') as f:
        json.dump(prompt_data, f)
    
    print(f"\n🎯 开始生成动作...")
    print(f"   Prompt: {prompt}")
    print(f"   时长: {duration}s ({frames} 帧)")
    print(f"   Motion ID: {motion_id:08d}")
    print(f"   生成数量: {num_seeds}")
    
    # 运行 HY-Motion
    script_path = HYM_DIR / "local_infer.py"
    model_path = HYM_CHECKPOINT_DIR / "HY-Motion-1.0"
    
    argv = [
        sys.executable,
        str(script_path),
        "--model_path", str(model_path),
        "--input_text_dir", str(prompt_file),
        "--output_dir", str(T2M_OUTPUT_DIR),
        "--num_seeds", str(num_seeds),
        "--prompt_engineering_model_path", str(PROJECT_ROOT / "ckpts" / "Qwen3-8B")
    ]
    
    print(f"\n📦 运行 HY-Motion...")
    result = subprocess.run(
        argv,
        cwd=str(HYM_DIR)
    )
    
    if result.returncode != 0:
        print(f"❌ T2M 生成失败")
        return None, None
    
    return motion_id, T2M_OUTPUT_DIR / subset_name


def run_convert(t2m_output_dir: Path, subset_name: str):
    """转换为 SMPLX 格式"""
    print(f"\n🔄 转换为 SMPLX 格式...")
    
    output_dir = CVT_OUTPUT_DIR / subset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    npz_files = list(t2m_output_dir.rglob("*.npz"))
    
    for npz_file in npz_files:
        output_file = output_dir / npz_file.name
        convert_to_smplx(npz_file, output_file)
        print(f"   ✓ {npz_file.name}")
    
    return output_dir


def run_retarget(cvt_output_dir: Path, subset_name: str, robot_type: str):
    """运行机器人重定向"""
    print(f"\n🤖 重定向到 {robot_type}...")
    
    output_dir = GMR_OUTPUT_DIR / subset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    script_path = GMR_DIR / "scripts" / "smplx_to_robot_dataset.py"
    
    argv = [
        sys.executable,
        str(script_path),
        "--src_folder", str(cvt_output_dir),
        "--robot", robot_type,
        "--tgt_folder", str(output_dir)
    ]
    
    result = subprocess.run(
        argv,
        cwd=str(GMR_DIR)
    )
    
    if result.returncode != 0:
        print(f"❌ 重定向失败")
        return None
    
    return output_dir


def view_motion(gmr_output_dir: Path, motion_id: int, robot_type: str):
    """启动 Viser 查看动作"""
    # 查找生成的 pkl 文件
    pkl_files = list(gmr_output_dir.glob(f"{motion_id:08d}_*.pkl"))
    
    if not pkl_files:
        print(f"❌ 找不到生成的动作文件")
        return
    
    # 使用第一个变体
    robot_file = pkl_files[0]
    motion_name = robot_file.stem
    
    # 查找对应的 SMPLX 文件
    smplx_file = CVT_OUTPUT_DIR / gmr_output_dir.name / f"{motion_name}.npz"
    
    robot_xml = ROBOT_XML_DICT.get(robot_type)
    
    print(f"\n🚀 启动 Viser 可视化...")
    print(f"   动作: {motion_name}")
    print(f"   机器人: {robot_type}")
    print(f"   🌐 请在浏览器中打开: http://localhost:8080")
    print(f"   按 Ctrl+C 停止\n")
    
    try:
        if smplx_file.exists():
            play(
                fps=30,
                smplx_path=GMR_BODY_MODELS_DIR,
                smplx_motion=str(smplx_file),
                robot_path=robot_xml,
                robot_motion=str(robot_file)
            )
        else:
            play(
                fps=30,
                smplx_path=None,
                smplx_motion=None,
                robot_path=robot_xml,
                robot_motion=str(robot_file)
            )
    except KeyboardInterrupt:
        print("\n\n✅ 已停止 Viser 服务器")


def main():
    parser = argparse.ArgumentParser(
        description="动作生成 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 生成动作并查看
  python scripts/generate_motion.py --prompt "A person waves goodbye" --duration 3 --view

  # 只生成动作
  python scripts/generate_motion.py --prompt "A person jumps up" --duration 2

  # 指定机器人类型
  python scripts/generate_motion.py --prompt "A person walks forward" --robot unitree_h1 --view
"""
    )
    parser.add_argument("--prompt", "-p", type=str, required=True, help="动作描述")
    parser.add_argument("--duration", "-d", type=float, default=3.0, help="动作时长 (秒)")
    parser.add_argument("--num-seeds", "-n", type=int, default=4, help="生成变体数量")
    parser.add_argument("--robot", "-r", default="unitree_g1", help="机器人类型")
    parser.add_argument("--view", "-v", action="store_true", help="生成后启动 Viser 查看")
    parser.add_argument("--skip-retarget", action="store_true", help="跳过机器人重定向")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🤖 Gen2Humanoid 动作生成器")
    print("=" * 60)
    
    # Step 1: T2M 生成
    motion_id, t2m_dir = run_t2m(args.prompt, args.duration, args.num_seeds)
    
    if motion_id is None:
        return 1
    
    subset_name = "cli_generation"
    
    # Step 2: SMPLX 转换
    cvt_dir = run_convert(t2m_dir, subset_name)
    
    if args.skip_retarget:
        print("\n✅ 生成完成 (跳过机器人重定向)")
        return 0
    
    # Step 3: 机器人重定向
    gmr_dir = run_retarget(cvt_dir, subset_name, args.robot)
    
    if gmr_dir is None:
        return 1
    
    print(f"\n✅ 动作生成完成!")
    print(f"   T2M 输出: {t2m_dir}")
    print(f"   SMPLX 输出: {cvt_dir}")
    print(f"   机器人动作: {gmr_dir}")
    
    # Step 4: 可选查看
    if args.view:
        view_motion(gmr_dir, motion_id, args.robot)
    else:
        print(f"\n提示: 使用以下命令查看动作:")
        print(f"  python scripts/view_motion.py --motion-id {motion_id:08d}_000 --subset {subset_name}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

