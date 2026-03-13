#!/usr/bin/env python3
"""
简单的动作查看器 CLI
用于浏览已生成的动作并启动 Viser 可视化
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import GMR_BODY_MODELS_DIR, ROBOT_XML_DICT, PROJECT_ROOT
from g2h.visualise import play

GMR_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gmr"
CVT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cvt"


def get_all_motions():
    """扫描所有已生成的动作"""
    motions = []
    
    if not GMR_OUTPUT_DIR.exists():
        return motions
    
    for subset_dir in sorted(GMR_OUTPUT_DIR.iterdir()):
        if not subset_dir.is_dir():
            continue
        
        subset_name = subset_dir.name
        
        for pkl_file in sorted(subset_dir.glob("*.pkl")):
            motion_id = pkl_file.stem
            smplx_file = CVT_OUTPUT_DIR / subset_name / f"{motion_id}.npz"
            
            motions.append({
                'id': motion_id,
                'subset': subset_name,
                'robot_file': str(pkl_file),
                'smplx_file': str(smplx_file) if smplx_file.exists() else None,
            })
    
    return motions


def list_motions():
    """列出所有动作"""
    motions = get_all_motions()
    
    if not motions:
        print("❌ 没有找到已生成的动作")
        return []
    
    print("\n📂 已生成的动作列表:")
    print("=" * 60)
    
    for i, m in enumerate(motions, 1):
        has_smplx = "✓" if m['smplx_file'] else "✗"
        print(f"  {i:2d}. [{m['subset']}] {m['id']} (SMPLX: {has_smplx})")
    
    print("=" * 60)
    print(f"总计: {len(motions)} 个动作\n")
    
    return motions


def view_motion(motion, robot_type="unitree_g1"):
    """启动 Viser 查看动作"""
    robot_file = motion['robot_file']
    smplx_file = motion['smplx_file']
    robot_xml = ROBOT_XML_DICT.get(robot_type)
    
    if not robot_xml:
        print(f"❌ 不支持的机器人类型: {robot_type}")
        return
    
    print(f"\n🚀 启动 Viser 可视化服务器...")
    print(f"   机器人: {robot_type}")
    print(f"   动作: {motion['id']}")
    print(f"   🌐 请在浏览器中打开: http://localhost:8080")
    print(f"   按 Ctrl+C 停止\n")
    
    try:
        if smplx_file:
            play(
                fps=30,
                smplx_path=GMR_BODY_MODELS_DIR,
                smplx_motion=smplx_file,
                robot_path=robot_xml,
                robot_motion=robot_file
            )
        else:
            play(
                fps=30,
                smplx_path=None,
                smplx_motion=None,
                robot_path=robot_xml,
                robot_motion=robot_file
            )
    except KeyboardInterrupt:
        print("\n\n✅ 已停止 Viser 服务器")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="动作查看器 CLI")
    parser.add_argument("--list", "-l", action="store_true", help="列出所有动作")
    parser.add_argument("--view", "-v", type=int, help="查看指定编号的动作")
    parser.add_argument("--robot", "-r", default="unitree_g1", help="机器人类型")
    parser.add_argument("--motion-id", "-m", type=str, help="直接指定动作ID (如 00000001_000)")
    parser.add_argument("--subset", "-s", type=str, help="指定子集 (如 test_prompts_subset)")
    
    args = parser.parse_args()
    
    if args.list or (not args.view and not args.motion_id):
        motions = list_motions()
        
        if motions and not args.view and not args.motion_id:
            print("使用方法:")
            print("  python scripts/view_motion.py --view <编号>")
            print("  python scripts/view_motion.py --motion-id 00000001_000 --subset test_prompts_subset")
            print(f"  可用机器人: {', '.join(ROBOT_XML_DICT.keys())}")
        return
    
    motions = get_all_motions()
    
    if args.view:
        if args.view < 1 or args.view > len(motions):
            print(f"❌ 无效的编号: {args.view} (有效范围: 1-{len(motions)})")
            return
        motion = motions[args.view - 1]
    elif args.motion_id:
        subset = args.subset or "test_prompts_subset"
        motion = None
        for m in motions:
            if m['id'] == args.motion_id and m['subset'] == subset:
                motion = m
                break
        if not motion:
            print(f"❌ 找不到动作: {args.motion_id} (子集: {subset})")
            return
    else:
        print("❌ 请指定要查看的动作")
        return
    
    view_motion(motion, args.robot)


if __name__ == "__main__":
    main()

