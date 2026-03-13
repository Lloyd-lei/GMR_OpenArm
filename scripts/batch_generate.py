#!/usr/bin/env python3
"""
批量生成 manipulation prior 动作
每个 prompt 独立目录，走完整 pipeline + 录 G1 视频
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import PROJECT_ROOT, HYM_DIR, GMR_DIR, HYM_CHECKPOINT_DIR, ROBOT_XML_DICT
from g2h.convert_smpl import convert_to_smplx

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIDEO_DIR = PROJECT_ROOT / "video"

PROMPTS = [
    ("clapping_hands",        "A person claps their hands together several times.", 3),
    ("thumbs_up",             "A person gives a thumbs up with their right hand.", 2),
    ("pointing_forward",      "A person points forward with their right index finger.", 2),
    ("raise_both_hands",      "A person raises both hands up in celebration.", 3),
    ("fold_arms",             "A person folds their arms across their chest.", 3),
    ("reach_and_grab",        "A person reaches forward with their right hand to grab something from a table.", 3),
    ("put_object_down",       "A person carefully puts an object down on the table with both hands.", 3),
    ("handshake",             "A person extends their right hand for a handshake.", 3),
]


def generate_one(name: str, prompt: str, duration: float, robot: str = "unitree_g1"):
    """生成单个动作的完整 pipeline"""
    out_dir = OUTPUTS_DIR / name
    t2m_dir = out_dir / "t2m"
    cvt_dir = out_dir / "cvt"
    gmr_dir = out_dir / "gmr"

    if gmr_dir.exists() and list(gmr_dir.glob("*.pkl")):
        print(f"  [SKIP] {name} — G1 data already exists")
        return True

    t2m_dir.mkdir(parents=True, exist_ok=True)
    cvt_dir.mkdir(parents=True, exist_ok=True)
    gmr_dir.mkdir(parents=True, exist_ok=True)

    frames = int(duration * 30)
    motion_id = "00000001"

    # write prompt json
    prompt_file = out_dir / "temp" / "prompt.json"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    with open(prompt_file, "w") as f:
        json.dump({"generation": [f"{prompt}#{frames}#{motion_id}"]}, f)

    # save meta
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"prompt": prompt, "duration": duration, "robot": robot}, f)

    # --- Step 1: HY-Motion ---
    print(f"  [1/3] HY-Motion ...")
    argv = [
        sys.executable,
        str(HYM_DIR / "local_infer.py"),
        "--model_path", str(HYM_CHECKPOINT_DIR / "HY-Motion-1.0"),
        "--input_text_dir", str(prompt_file),
        "--output_dir", str(t2m_dir),
        "--num_seeds", "1",
        "--prompt_engineering_model_path", str(PROJECT_ROOT / "ckpts" / "Qwen3-8B"),
    ]
    r = subprocess.run(argv, cwd=str(HYM_DIR), capture_output=True)
    if r.returncode != 0:
        print(f"  [FAIL] HY-Motion: {r.stderr[-300:] if r.stderr else 'unknown'}")
        return False

    # --- Step 2: Convert ---
    print(f"  [2/3] SMPL-X convert ...")
    for npz in t2m_dir.rglob("*.npz"):
        convert_to_smplx(npz, cvt_dir / npz.name)

    if not list(cvt_dir.glob("*.npz")):
        print(f"  [FAIL] No SMPL-X files produced")
        return False

    # --- Step 3: GMR retarget ---
    print(f"  [3/3] GMR retarget → {robot} ...")
    argv = [
        sys.executable,
        str(GMR_DIR / "scripts" / "smplx_to_robot_dataset.py"),
        "--src_folder", str(cvt_dir),
        "--robot", robot,
        "--tgt_folder", str(gmr_dir),
    ]
    r = subprocess.run(argv, cwd=str(GMR_DIR), capture_output=True)
    if r.returncode != 0:
        print(f"  [FAIL] GMR: {r.stderr[-300:] if r.stderr else 'unknown'}")
        return False

    print(f"  [OK] {name}")
    return True


def record_video(name: str, robot: str = "unitree_g1"):
    """用 pyrender 离线录制 G1 视频（不依赖 MuJoCo）"""
    gmr_dir = OUTPUTS_DIR / name / "gmr"
    pkl = gmr_dir / "00000001_000.pkl"
    cvt_dir = OUTPUTS_DIR / name / "cvt"
    npz = cvt_dir / "00000001_000.npz"
    video_path = VIDEO_DIR / f"{name}.mp4"

    if video_path.exists():
        print(f"  [SKIP] {name}.mp4 already exists")
        return True

    if not pkl.exists():
        print(f"  [SKIP] no G1 data for {name}")
        return False

    print(f"  Recording {name}.mp4 via pyrender ...")
    import os
    os.environ["PYOPENGL_PLATFORM"] = "egl"

    argv = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "record_videos.py"),
        "--motion", name,
        "--robot_only",
        "--width", "1280",
        "--height", "720",
    ]
    r = subprocess.run(argv, cwd=str(PROJECT_ROOT), capture_output=True, timeout=300,
                       env={**os.environ, "PYOPENGL_PLATFORM": "egl"})
    if r.returncode != 0:
        stderr = r.stderr.decode("utf-8", errors="replace") if r.stderr else ""
        print(f"  [FAIL] video: {stderr[-300:]}")
        return False

    print(f"  [OK] {video_path.name} ({video_path.stat().st_size // 1024} KB)")
    return True


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    # Generate new motions
    print("=" * 50)
    print("Generating manipulation priors")
    print("=" * 50)
    for name, prompt, dur in PROMPTS:
        print(f"\n>>> {name}: {prompt}")
        generate_one(name, prompt, dur)

    # Record videos for ALL motions that have G1 data but no video
    print("\n" + "=" * 50)
    print("Recording missing videos")
    print("=" * 50)
    for d in sorted(OUTPUTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        gmr_pkl = d / "gmr" / "00000001_000.pkl"
        vid = VIDEO_DIR / f"{name}.mp4"
        if gmr_pkl.exists() and not vid.exists():
            record_video(name)

    # Summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    total = 0
    for d in sorted(OUTPUTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        has_gmr = (d / "gmr" / "00000001_000.pkl").exists()
        has_vid = (VIDEO_DIR / f"{name}.mp4").exists()
        if has_gmr:
            total += 1
            status = "✅ video" if has_vid else "⚠️  no video"
            print(f"  {status}  {name}")
    print(f"\nTotal: {total} motions")


if __name__ == "__main__":
    main()
