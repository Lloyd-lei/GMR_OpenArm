#!/usr/bin/env python3
"""
Gen2Humanoid Gradio Application

功能：
1. 浏览已生成的动作（人体 + 机器人）
2. 使用 prompt 生成新动作
3. 可视化预览
"""

import argparse
import json
import os
import sys
import subprocess
import threading
import time
import random
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import gradio as gr
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import (
    PROJECT_ROOT, 
    HYM_DIR, 
    GMR_DIR, 
    HYM_CHECKPOINT_DIR,
    GMR_BODY_MODELS_DIR,
    ROBOT_XML_DICT
)
from g2h.utils import run_subprocess
from g2h.convert_smpl import convert_to_smplx

# 输出目录配置
T2M_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "t2m"
CVT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cvt"
GMR_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gmr"

# 可用机器人列表
AVAILABLE_ROBOTS = list(ROBOT_XML_DICT.keys())

# 全局 viser 进程管理
_viser_process = None
_viser_lock = threading.Lock()


# ============== 工具函数 ==============

def get_all_motions() -> List[Dict]:
    """扫描所有已生成的动作"""
    motions = []
    
    # 扫描 GMR 输出目录
    if not GMR_OUTPUT_DIR.exists():
        return motions
        
    for subset_dir in GMR_OUTPUT_DIR.iterdir():
        if not subset_dir.is_dir():
            continue
        
        subset_name = subset_dir.name
        t2m_subset_dir = T2M_OUTPUT_DIR / subset_name
        cvt_subset_dir = CVT_OUTPUT_DIR / subset_name
        
        for pkl_file in sorted(subset_dir.glob("*.pkl")):
            motion_id = pkl_file.stem  # e.g., "00000001_000"
            base_id = motion_id.rsplit('_', 1)[0]  # e.g., "00000001"
            
            # 查找对应的 SMPLX 文件
            smplx_file = cvt_subset_dir / f"{motion_id}.npz"
            
            # 尝试读取 prompt 信息
            prompt = "Unknown"
            
            # 1. 尝试从 meta.json 读取
            meta_file = t2m_subset_dir / f"{base_id}_meta.json"
            if meta_file.exists():
                try:
                    with open(meta_file, 'r') as f:
                        meta = json.load(f)
                        prompt = meta.get('text', meta.get('original_text', 'Unknown'))
                except:
                    pass
            
            # 2. 如果还没找到，从 txt 文件读取
            if prompt == "Unknown":
                txt_file = t2m_subset_dir / f"{motion_id}.txt"
                if txt_file.exists():
                    try:
                        with open(txt_file, 'r') as f:
                            prompt = f.read().strip()
                    except:
                        pass
            
            motions.append({
                'id': motion_id,
                'subset': subset_name,
                'prompt': prompt[:100] + '...' if len(prompt) > 100 else prompt,
                'full_prompt': prompt,
                'robot_file': str(pkl_file),
                'smplx_file': str(smplx_file) if smplx_file.exists() else None,
                't2m_subset_dir': str(t2m_subset_dir) if t2m_subset_dir.exists() else None,
                'display': f"[{subset_name}] {motion_id}: {prompt[:50]}..."
            })
    
    return motions


def get_motion_choices() -> List[str]:
    """获取动作选择列表"""
    motions = get_all_motions()
    return [m['display'] for m in motions]


def find_motion_by_display(display: str, motions: List[Dict]) -> Optional[Dict]:
    """根据显示名称查找动作"""
    for m in motions:
        if m['display'] == display:
            return m
    return None


def generate_human_preview_html(motion: Dict) -> str:
    """生成人体动作预览 HTML"""
    if not motion:
        return "<div style='padding: 20px; text-align: center;'>请选择一个动作</div>"
    
    t2m_subset_dir = motion.get('t2m_subset_dir')
    motion_id = motion['id']
    
    if not t2m_subset_dir:
        return f"<div style='padding: 20px; text-align: center;'>动作 {motion_id} 的 T2M 数据不可用</div>"
    
    # 尝试使用 HY-Motion 的 HTML 生成
    try:
        sys.path.insert(0, str(HYM_DIR))
        from hymotion.utils.visualize_mesh_web import generate_static_html_content
        
        html_content = generate_static_html_content(
            folder_name=str(t2m_subset_dir),
            file_name=motion_id,
            hide_captions=False
        )
        
        # 转义 HTML 用于 srcdoc
        escaped_html = html_content.replace('"', '&quot;')
        return f'''
            <iframe
                srcdoc="{escaped_html}"
                width="100%"
                height="600px"
                style="border: none; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);"
            ></iframe>
        '''
    except Exception as e:
        # 如果 HTML 生成失败，显示基本信息
        return f'''
            <div style='padding: 20px; background: #1e293b; border-radius: 12px;'>
                <h3 style='color: #f1f5f9;'>📹 动作: {motion_id}</h3>
                <p style='color: #94a3b8;'>Prompt: {motion.get('full_prompt', 'Unknown')}</p>
                <p style='color: #ef4444;'>HTML 预览不可用: {str(e)}</p>
                <p style='color: #64748b;'>请使用 Viser 可视化查看机器人动作</p>
            </div>
        '''


def start_viser_visualization(motion: Dict, robot_type: str = "unitree_g1") -> str:
    """启动 viser 可视化服务器"""
    global _viser_process
    
    if not motion:
        return "请先选择一个动作"
    
    robot_file = motion.get('robot_file')
    smplx_file = motion.get('smplx_file')
    
    if not robot_file or not os.path.exists(robot_file):
        return f"机器人动作文件不存在: {robot_file}"
    
    # 停止之前的 viser 进程
    with _viser_lock:
        if _viser_process and _viser_process.poll() is None:
            _viser_process.terminate()
            _viser_process.wait(timeout=5)
    
    # 构建命令
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "visualise.py"),
        "--robot", robot_type,
        "--robot_motion", robot_file,
        "--fps", "30"
    ]
    
    if smplx_file and os.path.exists(smplx_file):
        cmd.extend(["--show_smplx", "smplx", "--smplx_motion", smplx_file])
    
    # 启动新进程
    try:
        with _viser_lock:
            _viser_process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "PYTHONUNBUFFERED": "1"}
            )
        
        # 等待服务器启动
        time.sleep(3)
        
        # 检查进程是否仍在运行
        if _viser_process.poll() is not None:
            stderr = _viser_process.stderr.read().decode() if _viser_process.stderr else ""
            return f"❌ Viser 启动失败: {stderr[:200]}"
        
        return f"""✅ Viser 可视化服务器已启动！
        
🌐 请在浏览器中打开: http://localhost:8081

📋 动作信息:
  - 机器人: {robot_type}
  - 动作文件: {Path(robot_file).name}
"""
    except Exception as e:
        return f"❌ Viser 启动失败: {str(e)}"


def stop_viser_visualization() -> str:
    """停止 viser 可视化服务器"""
    global _viser_process
    
    with _viser_lock:
        if _viser_process and _viser_process.poll() is None:
            _viser_process.terminate()
            _viser_process.wait(timeout=5)
            _viser_process = None
            return "✅ Viser 服务器已停止"
    
    return "Viser 服务器未运行"


# ============== Pipeline 函数 ==============

def run_t2m_generation(
    prompt: str,
    duration: float,
    num_seeds: int,
    model_type: str = "HY-Motion-1.0"
) -> Tuple[str, str]:
    """运行 Text-to-Motion 生成"""
    
    # 生成唯一 ID
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    motion_id = f"gradio_{timestamp}"
    
    # 创建临时 prompt 文件
    prompt_file = T2M_OUTPUT_DIR / "gradio_temp" / f"{motion_id}.json"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 计算帧数 (30fps)
    frames = int(duration * 30)
    
    prompt_data = {
        "gradio_generation": [
            f"{prompt}#{frames}#{motion_id}"
        ]
    }
    
    with open(prompt_file, 'w') as f:
        json.dump(prompt_data, f)
    
    # 运行 HY-Motion
    script_path = HYM_DIR / "local_infer.py"
    model_path = HYM_CHECKPOINT_DIR / model_type
    output_dir = T2M_OUTPUT_DIR
    
    argv = [
        sys.executable,
        str(script_path),
        "--model_path", str(model_path),
        "--input_text_dir", str(prompt_file),
        "--output_dir", str(output_dir),
        "--num_seeds", str(num_seeds),
        "--prompt_engineering_model_path", str(PROJECT_ROOT / "ckpts" / "Qwen3-8B")
    ]
    
    result = subprocess.run(
        argv,
        cwd=str(HYM_DIR),
        capture_output=True,
        text=True
    )
    
    # 检查是否有真正的错误（不是警告）
    if result.returncode != 0:
        # 过滤掉常见警告，只显示真正的错误
        stderr_lines = result.stderr.split('\n') if result.stderr else []
        error_lines = [l for l in stderr_lines if l.strip() and 
                       'deprecated' not in l.lower() and 
                       'warning' not in l.lower() and
                       'Loading weights' not in l]
        if error_lines:
            raise RuntimeError(f"T2M 生成失败: {chr(10).join(error_lines)}")
    
    # 验证输出文件是否生成
    output_path = output_dir / "gradio_generation"
    if not output_path.exists():
        raise RuntimeError(f"T2M 输出目录未创建: {output_path}")
    
    return motion_id, str(output_path)


def run_smplx_conversion(t2m_output_dir: str, motion_id: str) -> str:
    """运行 SMPLX 格式转换"""
    input_dir = Path(t2m_output_dir)
    output_dir = CVT_OUTPUT_DIR / "gradio_generation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找并转换所有 npz 文件
    npz_files = list(input_dir.rglob("*.npz"))
    
    for npz_file in npz_files:
        output_file = output_dir / npz_file.name
        convert_to_smplx(npz_file, output_file)
    
    return str(output_dir)


def run_robot_retargeting(cvt_output_dir: str, robot_type: str) -> str:
    """运行机器人重定向"""
    output_dir = GMR_OUTPUT_DIR / "gradio_generation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    script_path = GMR_DIR / "scripts" / "smplx_to_robot_dataset.py"
    
    argv = [
        sys.executable,
        str(script_path),
        "--src_folder", cvt_output_dir,
        "--robot", robot_type,
        "--tgt_folder", str(output_dir)
    ]
    
    result = subprocess.run(
        argv,
        cwd=str(GMR_DIR),
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"重定向失败: {result.stderr}")
    
    return str(output_dir)


def generate_motion_pipeline(
    prompt: str,
    duration: float,
    num_seeds: int,
    robot_type: str,
    progress=gr.Progress()
) -> Tuple[str, str, gr.update]:
    """完整的动作生成 pipeline"""
    
    if not prompt.strip():
        return "❌ 请输入 Prompt", "", gr.update(choices=get_motion_choices())
    
    try:
        # Step 1: T2M 生成
        progress(0.1, desc="正在生成人体动作...")
        motion_id, t2m_dir = run_t2m_generation(prompt, duration, num_seeds)
        
        # Step 2: SMPLX 转换
        progress(0.5, desc="正在转换 SMPLX 格式...")
        cvt_dir = run_smplx_conversion(t2m_dir, motion_id)
        
        # Step 3: 机器人重定向
        progress(0.8, desc="正在重定向到机器人...")
        gmr_dir = run_robot_retargeting(cvt_dir, robot_type)
        
        progress(1.0, desc="完成!")
        
        # 更新动作列表
        new_choices = get_motion_choices()
        
        return (
            f"✅ 动作生成成功！\n\n"
            f"Motion ID: {motion_id}\n"
            f"T2M 输出: {t2m_dir}\n"
            f"SMPLX 输出: {cvt_dir}\n"
            f"机器人动作: {gmr_dir}",
            "",
            gr.update(choices=new_choices, value=new_choices[-1] if new_choices else None)
        )
        
    except Exception as e:
        import traceback
        error_msg = f"❌ 生成失败: {str(e)}\n\n{traceback.format_exc()}"
        return error_msg, "", gr.update(choices=get_motion_choices())


# ============== Gradio UI ==============

APP_CSS = """
:root {
    --primary-color: #2563eb;
    --secondary-color: #7c3aed;
    --accent-color: #06b6d4;
    --bg-gradient: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1e3a5f 100%);
    --card-bg: rgba(255, 255, 255, 0.05);
    --text-color: #f1f5f9;
}

.gradio-container {
    background: var(--bg-gradient) !important;
    min-height: 100vh !important;
}

.main-header {
    text-align: center !important;
    padding: 20px !important;
    background: transparent !important;
    border: none !important;
}

.main-header h1 {
    color: #f1f5f9 !important;
    font-size: 2.5rem !important;
    font-weight: 700 !important;
    text-shadow: 0 2px 10px rgba(0,0,0,0.3) !important;
}

.main-header p {
    color: #94a3b8 !important;
}

.tab-panel {
    background: var(--card-bg) !important;
    border-radius: 16px !important;
    padding: 24px !important;
    backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
}

.generate-btn {
    background: linear-gradient(45deg, var(--primary-color), var(--secondary-color)) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    border-radius: 8px !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
}

.generate-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(37, 99, 235, 0.4) !important;
}

.viser-btn {
    background: linear-gradient(45deg, #059669, #10b981) !important;
    border: none !important;
    color: white !important;
}

.stop-btn {
    background: linear-gradient(45deg, #dc2626, #ef4444) !important;
    border: none !important;
    color: white !important;
}

.motion-list {
    max-height: 400px !important;
    overflow-y: auto !important;
}

.preview-container {
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.2) !important;
}

.status-box {
    background: rgba(0,0,0,0.2) !important;
    border-radius: 8px !important;
    padding: 16px !important;
    font-family: 'JetBrains Mono', monospace !important;
}
"""

HEADER_MD = """
# 🤖 Gen2Humanoid Motion Studio

**文本驱动的人形机器人动作生成与可视化平台**

基于 HY-Motion + GMR 技术栈，支持从自然语言描述生成人体动作并重定向到机器人
"""


def create_browse_tab():
    """创建浏览动作标签页"""
    with gr.Column():
        gr.Markdown("### 📂 已生成的动作")
        
        with gr.Row():
            with gr.Column(scale=1):
                motion_dropdown = gr.Dropdown(
                    choices=get_motion_choices(),
                    label="选择动作",
                    interactive=True,
                    elem_classes=["motion-list"]
                )
                
                refresh_btn = gr.Button("🔄 刷新列表", variant="secondary")
                
                gr.Markdown("### 🤖 机器人可视化")
                robot_select = gr.Dropdown(
                    choices=AVAILABLE_ROBOTS,
                    value="unitree_g1",
                    label="选择机器人类型"
                )
                
                with gr.Row():
                    viser_btn = gr.Button("▶️ 启动 Viser", variant="primary", elem_classes=["viser-btn"])
                    stop_btn = gr.Button("⏹️ 停止", variant="stop", elem_classes=["stop-btn"])
                
                viser_status = gr.Textbox(
                    label="Viser 状态",
                    value="未启动",
                    interactive=False,
                    elem_classes=["status-box"]
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### 👤 人体动作预览")
                preview_html = gr.HTML(
                    value="<div style='padding: 40px; text-align: center; color: #64748b;'>选择一个动作以预览</div>",
                    elem_classes=["preview-container"]
                )
                
                motion_info = gr.Textbox(
                    label="动作信息",
                    lines=3,
                    interactive=False
                )
    
    # 状态存储
    current_motion = gr.State(None)
    all_motions = gr.State([])
    
    # 事件绑定
    def on_refresh():
        motions = get_all_motions()
        choices = [m['display'] for m in motions]
        return gr.update(choices=choices), motions
    
    def on_motion_select(display, motions):
        if not display or not motions:
            return (
                "<div style='padding: 40px; text-align: center;'>选择一个动作以预览</div>",
                "",
                None
            )
        
        motion = find_motion_by_display(display, motions)
        if not motion:
            return (
                "<div style='padding: 40px; text-align: center;'>动作未找到</div>",
                "",
                None
            )
        
        html = generate_human_preview_html(motion)
        info = f"ID: {motion['id']}\n子集: {motion['subset']}\nPrompt: {motion['full_prompt']}"
        
        return html, info, motion
    
    def on_viser_start(motion, robot):
        if not motion:
            return "请先选择一个动作"
        return start_viser_visualization(motion, robot)
    
    refresh_btn.click(
        fn=on_refresh,
        outputs=[motion_dropdown, all_motions]
    )
    
    motion_dropdown.change(
        fn=on_motion_select,
        inputs=[motion_dropdown, all_motions],
        outputs=[preview_html, motion_info, current_motion]
    )
    
    viser_btn.click(
        fn=on_viser_start,
        inputs=[current_motion, robot_select],
        outputs=[viser_status]
    )
    
    stop_btn.click(
        fn=stop_viser_visualization,
        outputs=[viser_status]
    )
    
    # 初始加载
    demo_load_outputs = [motion_dropdown, all_motions]
    
    return motion_dropdown, all_motions, demo_load_outputs, on_refresh


def create_generate_tab():
    """创建生成动作标签页"""
    with gr.Column():
        gr.Markdown("### ✨ 生成新动作")
        
        with gr.Row():
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(
                    label="📝 动作描述 (Prompt)",
                    placeholder="例如: A person waves goodbye with their right hand.",
                    lines=3
                )
                
                with gr.Row():
                    duration_slider = gr.Slider(
                        minimum=1.0,
                        maximum=10.0,
                        value=3.0,
                        step=0.5,
                        label="⏱️ 动作时长 (秒)"
                    )
                    
                    seeds_slider = gr.Slider(
                        minimum=1,
                        maximum=8,
                        value=4,
                        step=1,
                        label="🎲 生成数量"
                    )
                
                robot_dropdown = gr.Dropdown(
                    choices=AVAILABLE_ROBOTS,
                    value="unitree_g1",
                    label="🤖 目标机器人"
                )
                
                generate_btn = gr.Button(
                    "🚀 开始生成",
                    variant="primary",
                    elem_classes=["generate-btn"]
                )
                
                # 示例 prompts
                gr.Markdown("### 💡 示例 Prompts")
                examples = gr.Examples(
                    examples=[
                        ["A person waves goodbye with their right hand.", 3.0],
                        ["A person assumes a boxing stance.", 2.0],
                        ["A person walks forward and extends their hand for a handshake.", 4.0],
                        ["A person performs a squat.", 3.0],
                        ["A person jumps up with both legs.", 3.0],
                        ["A person practices tai chi with slow movements.", 5.0],
                    ],
                    inputs=[prompt_input, duration_slider],
                    label=""
                )
            
            with gr.Column(scale=1):
                status_output = gr.Textbox(
                    label="📊 生成状态",
                    lines=10,
                    interactive=False,
                    elem_classes=["status-box"]
                )
                
                result_preview = gr.HTML(
                    value="<div style='padding: 20px; text-align: center; color: #64748b;'>生成完成后将显示预览</div>"
                )
    
    return prompt_input, duration_slider, seeds_slider, robot_dropdown, generate_btn, status_output, result_preview


MANIPULATION_MOTIONS = [
    {"name": "wave_goodbye", "label": "Wave Goodbye", "desc": "挥手告别"},
    {"name": "show_love", "label": "Show Love", "desc": "比爱心"},
    {"name": "grab_an_apple_on_the_table", "label": "Grab Apple", "desc": "抓苹果"},
    {"name": "try_to_pick_up_oranges", "label": "Pick Up Oranges", "desc": "捡橘子"},
    {"name": "surender", "label": "Surrender", "desc": "举手投降"},
    {"name": "wavehand_goodbye", "label": "Wave Hand", "desc": "挥手"},
    {"name": "boxing_combo", "label": "Boxing Combo", "desc": "拳击组合"},
    {"name": "boxing_left_hook", "label": "Left Hook", "desc": "左勾拳"},
    {"name": "bruce_lee_side_kick", "label": "Side Kick", "desc": "侧踢"},
]

VIDEO_DIR = PROJECT_ROOT / "video"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def get_manip_motion_list():
    """获取所有有数据的 manipulation 动作"""
    motions = []
    for m in MANIPULATION_MOTIONS:
        video_path = VIDEO_DIR / f"{m['name']}.mp4"
        arm_pkl = OUTPUTS_DIR / m['name'] / "arm_motion.pkl"
        openarm_pkl = OUTPUTS_DIR / m['name'] / "openarm_trajectory.pkl"
        smplx_path = OUTPUTS_DIR / m['name'] / "cvt" / "00000001_000.npz"
        t2m_dir = OUTPUTS_DIR / m['name'] / "t2m"

        has_video = video_path.exists()
        has_arm = arm_pkl.exists()
        has_openarm = openarm_pkl.exists()
        has_smplx = smplx_path.exists()

        if has_video or has_smplx:
            motions.append({
                **m,
                "video": str(video_path) if has_video else None,
                "arm_pkl": str(arm_pkl) if has_arm else None,
                "openarm_pkl": str(openarm_pkl) if has_openarm else None,
                "smplx_path": str(smplx_path) if has_smplx else None,
                "t2m_dir": str(t2m_dir) if t2m_dir.exists() else None,
            })
    return motions


def load_manip_motion_detail(motion_name: str):
    """加载动作详细信息"""
    motions = get_manip_motion_list()
    m = next((x for x in motions if x["name"] == motion_name), None)
    if not m:
        return None, "<p>未找到动作</p>", "无数据"

    video_path = m.get("video")

    # 3D 人体预览 (HTML)
    html_preview = ""
    if m.get("t2m_dir"):
        try:
            sys.path.insert(0, str(HYM_DIR))
            from hymotion.utils.visualize_mesh_web import generate_static_html_content
            html_content = generate_static_html_content(
                folder_name=m["t2m_dir"],
                file_name="00000001_000",
                hide_captions=False,
            )
            escaped = html_content.replace('"', '&quot;')
            html_preview = f'<iframe srcdoc="{escaped}" width="100%" height="500px" style="border:none;border-radius:12px;"></iframe>'
        except Exception as e:
            html_preview = f"<p style='color:#ef4444;'>3D 预览加载失败: {e}</p>"

    # 轨迹数据摘要
    data_summary_lines = [f"**{m['label']}** — {m['desc']}\n"]
    if m.get("arm_pkl"):
        try:
            with open(m["arm_pkl"], "rb") as f:
                arm = pickle.load(f)
            nf = arm["num_frames"]
            dur = nf / arm["fps"]
            lw = arm["left_wrist"]
            rw = arm["right_wrist"]
            lw_range = np.linalg.norm(lw.max(axis=0) - lw.min(axis=0))
            rw_range = np.linalg.norm(rw.max(axis=0) - rw.min(axis=0))
            data_summary_lines.append(f"- Frames: **{nf}** ({dur:.1f}s @ {arm['fps']}fps)")
            data_summary_lines.append(f"- Left wrist travel: **{lw_range:.3f}m**")
            data_summary_lines.append(f"- Right wrist travel: **{rw_range:.3f}m**")
        except Exception:
            pass

    if m.get("openarm_pkl"):
        try:
            with open(m["openarm_pkl"], "rb") as f:
                traj = pickle.load(f)
            la = traj["left_arm"]
            ra = traj["right_arm"]
            data_summary_lines.append(f"- OpenArm Left  range (rad): [{la.min():.2f}, {la.max():.2f}]")
            data_summary_lines.append(f"- OpenArm Right range (rad): [{ra.min():.2f}, {ra.max():.2f}]")
        except Exception:
            pass

    files_available = []
    if m.get("video"):
        files_available.append(f"`video/{m['name']}.mp4`")
    if m.get("arm_pkl"):
        files_available.append(f"`outputs/{m['name']}/arm_motion.pkl`")
    if m.get("openarm_pkl"):
        files_available.append(f"`outputs/{m['name']}/openarm_trajectory.pkl`")
    if m.get("smplx_path"):
        files_available.append(f"`outputs/{m['name']}/cvt/00000001_000.npz`")
    if files_available:
        data_summary_lines.append("\n**Files:**\n" + "\n".join(f"  - {f}" for f in files_available))

    data_summary = "\n".join(data_summary_lines)

    return video_path, html_preview, data_summary


def create_manipulation_tab():
    """创建 Manipulation 动作展示标签页"""
    with gr.Column():
        gr.Markdown("### Manipulation Priors — SMPL → OpenArm")
        gr.Markdown("从文本生成的 SMPL-X 人体动作，提取手臂关键点并映射到 OpenArm 16-DOF 双臂机器人。")

        motions = get_manip_motion_list()
        choices = [f"{m['label']} ({m['name']})" for m in motions]
        name_map = {f"{m['label']} ({m['name']})": m["name"] for m in motions}

        # preload first
        init_video, init_html, init_summary = None, "", "选择动作查看详情"
        if choices:
            init_video, init_html, init_summary = load_manip_motion_detail(
                name_map[choices[0]]
            )

        with gr.Row():
            with gr.Column(scale=1):
                motion_select = gr.Dropdown(
                    choices=choices,
                    value=choices[0] if choices else None,
                    label="Select Motion",
                    interactive=True,
                )
                data_info = gr.Markdown(init_summary)

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("Video"):
                        video_player = gr.Video(
                            label="Motion Video",
                            height=480,
                            value=init_video,
                        )
                    with gr.TabItem("3D SMPL-X"):
                        smplx_html = gr.HTML(
                            init_html if init_html else "<div style='height:500px;display:flex;align-items:center;justify-content:center;color:#64748b;'>选择动作查看 3D 预览</div>"
                        )

        def on_select(choice):
            if not choice:
                return None, "", "无数据"
            motion_name = name_map.get(choice)
            video, html, summary = load_manip_motion_detail(motion_name)
            return video, html, summary

        motion_select.change(
            fn=on_select,
            inputs=[motion_select],
            outputs=[video_player, smplx_html, data_info],
        )


def build_ui():
    """构建完整的 Gradio UI"""
    with gr.Blocks(title="Gen2Humanoid Motion Studio") as demo:
        gr.Markdown(HEADER_MD, elem_classes=["main-header"])
        
        with gr.Tabs():
            with gr.TabItem("Manipulation Priors", elem_classes=["tab-panel"]):
                create_manipulation_tab()

            with gr.TabItem("Browse All", elem_classes=["tab-panel"]):
                motion_dropdown, all_motions, demo_load_outputs, on_refresh = create_browse_tab()
            
            with gr.TabItem("Generate", elem_classes=["tab-panel"]):
                (prompt_input, duration_slider, seeds_slider, 
                 robot_dropdown, generate_btn, status_output, result_preview) = create_generate_tab()
        
        # 生成事件绑定
        def on_generate(prompt, duration, num_seeds, robot):
            return generate_motion_pipeline(prompt, duration, int(num_seeds), robot)
        
        generate_btn.click(
            fn=on_generate,
            inputs=[prompt_input, duration_slider, seeds_slider, robot_dropdown],
            outputs=[status_output, result_preview, motion_dropdown]
        )
        
        # 初始加载
        demo.load(
            fn=on_refresh,
            outputs=demo_load_outputs
        )
        
        # Footer
        gr.Markdown(
            """
            ---
            **Gen2Humanoid** | 基于 [HY-Motion](https://github.com/Tencent/HunyuanMotion) 和 [GMR](https://github.com/YanjieZe/GMR) | MIT License
            """,
            elem_classes=["footer"]
        )
    
    return demo


def main():
    parser = argparse.ArgumentParser(description="Gen2Humanoid Gradio Application")
    parser.add_argument("--port", type=int, default=7860, help="服务端口")
    parser.add_argument("--share", action="store_true", help="创建公开链接")
    parser.add_argument("--server_name", type=str, default="0.0.0.0", help="服务器地址")
    args = parser.parse_args()
    
    demo = build_ui()
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share
    )


if __name__ == "__main__":
    main()

