#!/usr/bin/env bash

# 获取项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=========================================="
echo "Gen2Humanoid 动作可视化"
echo "=========================================="
echo ""
echo "可用动作列表:"
echo "  001: A person jumps up (跳跃)"
echo "  002: A person walks forward (走路)"  
echo "  003: A person performs a squat (深蹲)"
echo ""
echo "每个动作有 4 个变体 (不同 seed): _000, _001, _002, _003"
echo ""
echo "=========================================="

# 所有动作文件
MOTIONS=(
    "00000001_000:跳跃 - 变体1"
    "00000001_001:跳跃 - 变体2"
    "00000001_002:跳跃 - 变体3"
    "00000001_003:跳跃 - 变体4"
    "00000002_000:走路 - 变体1"
    "00000002_001:走路 - 变体2"
    "00000002_002:走路 - 变体3"
    "00000002_003:走路 - 变体4"
    "00000003_000:深蹲 - 变体1"
    "00000003_001:深蹲 - 变体2"
    "00000003_002:深蹲 - 变体3"
    "00000003_003:深蹲 - 变体4"
)

for i in "${!MOTIONS[@]}"; do
    IFS=':' read -r MOTION_ID DESC <<< "${MOTIONS[$i]}"
    echo "[$((i+1))/${#MOTIONS[@]}] $DESC"
done

echo ""
echo "请选择要查看的动作编号 (1-12)，或输入 'q' 退出:"

while true; do
    read -p "> " choice
    
    if [[ "$choice" == "q" || "$choice" == "Q" ]]; then
        echo "退出可视化"
        exit 0
    fi
    
    if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le 12 ]; then
        idx=$((choice - 1))
        IFS=':' read -r MOTION_ID DESC <<< "${MOTIONS[$idx]}"
        
        echo ""
        echo "正在加载: $DESC ($MOTION_ID)"
        echo "浏览器打开: http://localhost:8080"
        echo "按 Ctrl+C 停止并选择下一个动作"
        echo ""
        
        python scripts/visualise.py \
            --show_smplx smplx \
            --robot unitree_g1 \
            --robot_motion "${PROJECT_ROOT}/outputs/gmr/test_prompts_subset/${MOTION_ID}.pkl" \
            --smplx_motion "${PROJECT_ROOT}/outputs/cvt/test_prompts_subset/${MOTION_ID}.npz"
        
        echo ""
        echo "请选择下一个动作 (1-12)，或输入 'q' 退出:"
    else
        echo "无效输入，请输入 1-12 或 'q'"
    fi
done








