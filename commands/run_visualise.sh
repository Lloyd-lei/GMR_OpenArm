#!/usr/bin/env bash

# 获取项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 默认显示第一个动作，可以通过参数指定
MOTION_ID=${1:-00000001_000}

python scripts/visualise.py \
    --show_smplx smplx \
    --robot unitree_g1 \
    --robot_motion "${PROJECT_ROOT}/outputs/gmr/test_prompts_subset/${MOTION_ID}.pkl" \
    --smplx_motion "${PROJECT_ROOT}/outputs/cvt/test_prompts_subset/${MOTION_ID}.npz"
