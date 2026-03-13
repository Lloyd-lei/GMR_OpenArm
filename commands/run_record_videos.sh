#!/bin/bash
# 批量录制动作视频脚本
# 将 outputs 目录下的所有动作录制为 MP4 视频

cd "$(dirname "$0")/.."

echo "🎬 开始批量录制动作视频..."
echo ""

# 默认参数
WIDTH=1280
HEIGHT=720
WORKERS=6
OUTPUTS_DIR="outputs"
VIDEO_DIR="video"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --width)
            WIDTH="$2"
            shift 2
            ;;
        --height)
            HEIGHT="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --motion)
            MOTION="--motion $2"
            shift 2
            ;;
        --robot-only)
            ROBOT_ONLY="--robot_only"
            shift
            ;;
        --smplx-only)
            SMPLX_ONLY="--smplx_only"
            shift
            ;;
        --all-variants)
            ALL_VARIANTS="--all_variants"
            shift
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

python scripts/record_videos.py \
    --outputs_dir "$OUTPUTS_DIR" \
    --video_dir "$VIDEO_DIR" \
    --width $WIDTH \
    --height $HEIGHT \
    --workers $WORKERS \
    $MOTION $ROBOT_ONLY $SMPLX_ONLY $ALL_VARIANTS

echo ""
echo "✅ 录制完成！视频保存在 $VIDEO_DIR 目录下"

