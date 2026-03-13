#!/usr/bin/env python3
"""
Motion Generation Backend CLI (Persistent Model Loading)

回合制动作生成后端：
- 模型只加载一次，保持常驻内存
- 使用 Qwen3-8B 进行 prompt engineering
- 输入 prompt 生成动作
- 使用进度条显示各阶段进度
- 生成完成后通过 Socket 发送给前端
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

# 添加 HY-Motion 路径
HYM_PATH = Path(__file__).parent.parent / "third_party" / "HY-Motion-1.0"
sys.path.insert(0, str(HYM_PATH))

from g2h.config import (
    PROJECT_ROOT,
    HYM_DIR,
    GMR_DIR,
    HYM_CHECKPOINT_DIR,
    ROBOT_XML_DICT
)
from g2h.convert_smpl import convert_to_smplx


# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Model paths
HYM_MODEL_PATH = HYM_CHECKPOINT_DIR / "HY-Motion-1.0"
QWEN3_MODEL_PATH = PROJECT_ROOT / "ckpts" / "Qwen3-8B"


def sanitize_dirname(prompt: str) -> str:
    """将 prompt 转换为合法的目录名"""
    name = prompt.lower().strip()
    name = re.sub(r'[^a-z0-9_\u4e00-\u9fff]', '_', name)
    name = re.sub(r'_+', '_', name)
    name = name.strip('_')
    return name[:50] if name else "motion"


def get_unique_output_dir(base_name: str) -> Path:
    """获取唯一的输出目录，如果存在则添加递增编号"""
    output_dir = OUTPUTS_DIR / base_name
    
    if not output_dir.exists():
        return output_dir
    
    # 查找已存在的同名目录，计算下一个编号
    index = 0
    existing_dirs = list(OUTPUTS_DIR.glob(f"{base_name}_*"))
    
    for d in existing_dirs:
        match = re.match(rf"{re.escape(base_name)}_(\d+)$", d.name)
        if match:
            index = max(index, int(match.group(1)) + 1)
    
    # 如果基础目录存在，从 0 开始
    if index == 0:
        index = 0
    
    return OUTPUTS_DIR / f"{base_name}_{index}"


def send_to_frontend(motion_dir: str, prompt: str, socket_port: int = 9999) -> bool:
    """通过 Socket 发送动作信息给前端"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(('localhost', socket_port))
        
        msg = json.dumps({
            'action': 'load',
            'dir': str(motion_dir),
            'prompt': prompt
        })
        
        sock.send(msg.encode('utf-8'))
        sock.close()
        return True
    except ConnectionRefusedError:
        return False
    except Exception as e:
        print(f"   ⚠️ 发送失败: {e}")
        return False


class MotionGenerator:
    """动作生成器 - 模型常驻内存"""
    
    def __init__(
        self,
        robot_type: str = "unitree_g1",
        socket_port: int = 9999,
        use_prompt_engineering: bool = True
    ):
        self.robot_type = robot_type
        self.socket_port = socket_port
        self.use_prompt_engineering = use_prompt_engineering
        
        # 模型实例
        self.runtime = None
        self._loaded = False
        
    def load_models(self):
        """一次性加载所有模型"""
        if self._loaded:
            return
        
        print("\n" + "=" * 60)
        print("🔄 正在加载模型 (只需加载一次)...")
        print("=" * 60)
        
        # 设置环境变量 - 使用本地模型而不是从 HuggingFace 下载
        os.environ["USE_HF_MODELS"] = "0"
        
        # 导入 T2MRuntime
        from hymotion.utils.t2m_runtime import T2MRuntime
        
        config_path = HYM_MODEL_PATH / "config.yml"
        ckpt_path = HYM_MODEL_PATH / "latest.ckpt"
        
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"模型权重不存在: {ckpt_path}")
        
        # 确定 prompt engineering 模型路径
        prompt_model_path = None
        if self.use_prompt_engineering and QWEN3_MODEL_PATH.exists():
            prompt_model_path = str(QWEN3_MODEL_PATH)
            print(f"   📝 Prompt Engineering: Qwen3-8B")
        else:
            print(f"   📝 Prompt Engineering: 禁用")
        
        # 初始化 T2MRuntime
        print(f"   🎯 HY-Motion: {HYM_MODEL_PATH.name}")
        
        with tqdm(total=100, desc="加载模型", bar_format='{l_bar}{bar}| {elapsed}') as pbar:
            pbar.update(10)
            
            # 切换到 HY-Motion 目录以解决相对路径问题
            original_cwd = os.getcwd()
            os.chdir(str(HYM_PATH))
            
            try:
                self.runtime = T2MRuntime(
                    config_path=str(config_path),
                    ckpt_name=str(ckpt_path),
                    device_ids=None,  # 自动检测 GPU
                    disable_prompt_engineering=(prompt_model_path is None),
                    prompt_engineering_model_path=prompt_model_path,
                )
            finally:
                os.chdir(original_cwd)
            
            pbar.update(90)
        
        self._loaded = True
        print("\n✅ 模型加载完成！后续生成将非常快速。")
        print("=" * 60)
    
    def generate(
        self,
        prompt: str,
        duration: float = 3.0,
        num_seeds: int = 1
    ) -> Optional[Path]:
        """生成动作"""
        if not self._loaded:
            self.load_models()
        
        # 创建输出目录
        dir_name = sanitize_dirname(prompt)
        output_dir = get_unique_output_dir(dir_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n📁 输出目录: {output_dir.name}")
        
        # Step 1: T2M 生成
        t2m_output = output_dir / "t2m"
        t2m_output.mkdir(parents=True, exist_ok=True)
        
        if not self._run_t2m(prompt, duration, num_seeds, t2m_output):
            print("❌ T2M 生成失败")
            return None
        
        # Step 2: SMPLX 转换
        cvt_output = output_dir / "cvt"
        if not self._run_convert(t2m_output, cvt_output):
            print("❌ SMPLX 转换失败")
            return None
        
        # Step 3: 机器人重定向
        gmr_output = output_dir / "gmr"
        if not self._run_retarget(cvt_output, gmr_output):
            print("❌ GMR 重定向失败")
            return None
        
        # 保存元数据
        self._save_meta(output_dir, prompt, duration)
        
        print(f"\n✅ 动作生成完成!")
        
        # 发送给前端
        if send_to_frontend(str(output_dir), prompt, self.socket_port):
            print(f"📡 已发送到前端")
        else:
            print(f"⚠️ 前端未连接，请先启动 motion_frontend.py")
            print(f"   动作已保存到: {output_dir}")
        
        return output_dir
    
    def _run_t2m(
        self,
        prompt: str,
        duration: float,
        num_seeds: int,
        output_dir: Path
    ) -> bool:
        """运行 Text-to-Motion 生成"""
        import random
        
        print()
        try:
            # Step 1: Prompt engineering (如果启用)
            if self.runtime.prompt_rewriter is not None:
                print("📝 Prompt Engineering...", end=" ", flush=True)
                predicted_duration, rewritten_text = self.runtime.rewrite_text_and_infer_time(prompt)
                if predicted_duration > 0:
                    duration = predicted_duration
                print(f"✓ ({duration:.1f}s)")
                print(f"   重写后: {rewritten_text[:60]}{'...' if len(rewritten_text) > 60 else ''}")
            else:
                rewritten_text = prompt
            
            # 生成随机种子
            seeds = [random.randint(0, 999) for _ in range(num_seeds)]
            seeds_csv = ",".join(map(str, seeds))
            
            # Step 2: 生成动作
            with tqdm(total=100, desc="生成动作", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}') as pbar:
                pbar.update(10)
                
                html, fbx_files, motion_data = self.runtime.generate_motion(
                    text=rewritten_text,
                    seeds_csv=seeds_csv,
                    duration=duration,
                    cfg_scale=5.0,
                    output_format="dict",
                    original_text=prompt,
                    output_dir=str(output_dir),
                    output_filename="00000001",
                )
                
                pbar.update(90)
            
            return True
            
        except Exception as e:
            print(f"\n   ❌ T2M 错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _run_convert(self, t2m_dir: Path, cvt_dir: Path) -> bool:
        """转换为 SMPLX 格式"""
        cvt_dir.mkdir(parents=True, exist_ok=True)
        
        npz_files = list(t2m_dir.rglob("*.npz"))
        
        if not npz_files:
            print("   ⚠️ 未找到 T2M 输出文件")
            return False
        
        with tqdm(total=len(npz_files), desc="SMPLX 转换", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}') as pbar:
            for npz_file in npz_files:
                output_file = cvt_dir / npz_file.name
                try:
                    convert_to_smplx(npz_file, output_file)
                except Exception as e:
                    print(f"   ⚠️ 转换失败 {npz_file.name}: {e}")
                pbar.update(1)
        
        return True
    
    def _run_retarget(self, cvt_dir: Path, gmr_dir: Path) -> bool:
        """运行机器人重定向"""
        gmr_dir.mkdir(parents=True, exist_ok=True)
        
        script_path = GMR_DIR / "scripts" / "smplx_to_robot_dataset.py"
        
        cmd = [
            sys.executable,
            str(script_path),
            "--src_folder", str(cvt_dir),
            "--robot", self.robot_type,
            "--tgt_folder", str(gmr_dir)
        ]
        
        with tqdm(total=100, desc="GMR 重定向", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}') as pbar:
            process = subprocess.Popen(
                cmd,
                cwd=str(GMR_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                if "Processing" in line or "Retargeting" in line:
                    pbar.update(20)
                elif "Saving" in line or "saving" in line:
                    pbar.update(10)
            
            process.wait()
            pbar.n = 100
            pbar.refresh()
        
        return process.returncode == 0
    
    def _save_meta(self, output_dir: Path, prompt: str, duration: float):
        """保存元数据"""
        meta = {
            "prompt": prompt,
            "duration": duration,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "robot": self.robot_type
        }
        
        meta_file = output_dir / "meta.json"
        with open(meta_file, 'w') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Motion Generation Backend CLI (Persistent Model)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/motion_backend.py
  
  然后在交互模式中输入:
  > spinning kick
  > wave goodbye
  > walk forward
  
  输入 'q' 或 'quit' 退出
"""
    )
    parser.add_argument("--duration", "-d", type=float, default=3.0, help="默认动作时长 (秒)")
    parser.add_argument("--num-seeds", "-n", type=int, default=1, help="生成变体数量")
    parser.add_argument("--robot", "-r", type=str, default="unitree_g1", help="机器人类型")
    parser.add_argument("--socket-port", type=int, default=9999, help="前端 Socket 端口")
    parser.add_argument("--no-prompt-engineering", action="store_true", help="禁用 prompt engineering")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🤖 Motion Generation Backend (Persistent Model)")
    print("=" * 60)
    print(f"   机器人: {args.robot}")
    print(f"   默认时长: {args.duration}s")
    print(f"   变体数量: {args.num_seeds}")
    print(f"   前端端口: {args.socket_port}")
    print(f"   Prompt Engineering: {'禁用' if args.no_prompt_engineering else 'Qwen3-8B'}")
    
    # 创建生成器并预加载模型
    generator = MotionGenerator(
        robot_type=args.robot,
        socket_port=args.socket_port,
        use_prompt_engineering=not args.no_prompt_engineering
    )
    
    # 预加载模型
    try:
        generator.load_models()
    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        return 1
    
    print("\n输入动作描述开始生成，输入 'q' 退出")
    print("格式: <prompt> 或 <prompt>:<duration>")
    print("例如: 'spinning kick' 或 'wave goodbye:5'")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ('q', 'quit', 'exit'):
                print("\n👋 再见!")
                break
            
            # 解析输入
            if ':' in user_input:
                parts = user_input.rsplit(':', 1)
                prompt = parts[0].strip()
                try:
                    duration = float(parts[1])
                except ValueError:
                    prompt = user_input
                    duration = args.duration
            else:
                prompt = user_input
                duration = args.duration
            
            print(f"\n🎯 生成动作: \"{prompt}\" (时长: {duration}s)")
            
            generator.generate(
                prompt=prompt,
                duration=duration,
                num_seeds=args.num_seeds
            )
            
        except EOFError:
            print("\n\n👋 输入结束，退出")
            break
        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")
            import traceback
            traceback.print_exc()

    return 0


if __name__ == "__main__":
    sys.exit(main())
