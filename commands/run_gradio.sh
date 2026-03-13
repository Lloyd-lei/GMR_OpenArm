#!/usr/bin/env bash
# Gen2Humanoid Gradio Motion Studio 启动脚本

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate g2h

# 默认端口
PORT=${1:-7860}

echo "================================================"
echo "   🤖 Gen2Humanoid Motion Studio"
echo "   基于 HY-Motion + GMR 的动作生成与可视化平台"
echo "================================================"
echo ""
echo "启动 Gradio 服务器..."
echo "端口: $PORT"
echo ""

# 启动 Gradio 应用
cd /home/arenalabs/Desktop/Gen2Humanoid
python scripts/gradio_app.py --port $PORT









