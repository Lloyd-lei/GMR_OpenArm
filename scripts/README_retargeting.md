# SMPL → OpenArm Retargeting Pipeline

Retargets human motion (SMPL/SMPL-X format) to the OpenArm bimanual robot using Jacobian IK.

## Architecture

```
Meta Quest 3               OpenArm Host
─────────────              ──────────────────────────────────────
                           ┌─────────────────────────────────┐
SMPL capture ──────────→   │  1. Coordinate fix              │
(poses, trans, betas)      │     Quest Z-back → SMPL Z-fwd   │
                           │                                 │
                           │  2. SMPL-X Forward Pass          │
                           │     Override betas → robot shape │
                           │     Output: 3D joint positions   │
                           │                                 │
                           │  3. Shoulder-Local Mapping       │
                           │     target = robot_shoulder +    │
                           │     (smpl - smpl_shoulder)*SCALE │
                           │                                 │
                           │  4. Jacobian IK                  │
                           │     Damped least-squares solver  │
                           │     + J3/J5 regularization       │
                           │     + multi-start fallback       │
                           │                                 │
                           │  5. Output: 18 joint angles      │
                           └──────────┬──────────────────────┘
                                      │
                                      ▼
                                   ROS2 / Render
```

## Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `OPENARM_BETAS` | `[-2.6, -3.7, 0, ...]` | Reshapes SMPL virtual human to match OpenArm proportions (shoulder width 0.187m, arm length 0.445m) |
| `ARM_SCALE` | `1.10` | Scales arm offsets from shoulder. Compensates for natural elbow bend in rest pose. Makes left/right elbow symmetric (<1° diff) |
| `J3 regularization` | weight 1.5 | Soft constraint pulling upper arm rotation toward neutral, prevents unnatural twisting |
| `J5 regularization` | weight 1.0 | Same for forearm rotation |
| Wrist IK weight | 100.0 | Primary tracking target |
| Elbow IK weight | 20.0 | Secondary guide for arm configuration |

### How OPENARM_BETAS were derived

SMPL-X `betas` is a 10-dim PCA vector controlling body shape. We solved a linear system matching two targets:

```
0.0257 × β₀ + 0.0167 × β₁ = ΔShoulder = (0.187 - 0.316)m
0.0294 × β₀ - 0.0017 × β₁ = ΔArm      = (0.440 - 0.510)m
```

Result: `β₀ = -2.6, β₁ = -3.7` → shoulder width error 0.3mm, arm length error 4.5mm.

### How ARM_SCALE was derived

With beta-corrected SMPL, the "arms at sides" rest pose places the wrist 0.431m from the shoulder. The robot arm fully extended is 0.440m. Without scaling, the IK must bend the elbow ~30° to shorten the arm. `ARM_SCALE = 1.10` stretches this to ~0.474m, reducing elbow bend to ~2° and achieving left/right symmetry.

Sweep results (frame 0 elbow angles):

| ARM_SCALE | Left J4 | Right J4 | Symmetry |
|-----------|---------|----------|----------|
| 0.99 | +30.6° | +17.0° | 13.6° |
| 1.05 | +5.7° | +2.5° | 3.2° |
| **1.10** | **+2.3°** | **+1.4°** | **0.9°** |
| 1.15 | +1.4° | +1.0° | 0.4° |

## Usage

### Offline: retarget a generated motion

```bash
python scripts/retarget_openarm.py --motion clapping_hands
```

Input: `smpl_data_2_eric/<motion>/smplx_motion.npz`
Output: `smpl_data_2_eric/<motion>/openarm_motion.pkl` + video

### Offline: retarget a Meta Quest recording

Meta Quest outputs SMPL format (72-dim poses). Convert first:

```python
from scipy.spatial.transform import Rotation as R
import numpy as np

raw = np.load('recording.npz')
poses = raw['poses']          # (N, 72)
timestamps = raw['timestamps']
fps = round((len(timestamps) - 1) / (timestamps[-1] - timestamps[0]))

# Fix Quest coordinate system (Z-backward → Z-forward)
R_180y = R.from_rotvec([0, np.pi, 0])
root_orient = R_180y * R.from_rotvec(poses[:, :3])

np.savez('smplx_motion.npz',
    root_orient=root_orient.as_rotvec().astype(np.float32),
    pose_body=poses[:, 3:66].astype(np.float32),
    trans=(R_180y.apply(raw['trans'])).astype(np.float32),
    betas=raw['betas'].flatten()[:10],
    gender='neutral',
    mocap_frame_rate=np.array(fps))
```

### Real-time: single-frame API

```python
from scripts.retarget_openarm import OpenArmRetargeter

retargeter = OpenArmRetargeter('path/to/openarm_bimanual.xml')

# Each frame: pass SMPL keypoints in Y-up coordinates
joint_angles = retargeter.retarget_frame({
    'pelvis': np.array([x, y, z]),
    'left_shoulder': ...,
    'right_shoulder': ...,
    'left_elbow': ...,
    'right_elbow': ...,
    'left_wrist': ...,
    'right_wrist': ...,
})
# joint_angles: np.ndarray of shape (18,) → send to ROS2
```

## Adaptive Calibration for Different Operators

The pipeline adapts to any operator's body shape. Before first use, the operator provides their arm span (or does a T-pose for measurement):

```python
operator_arm_length = operator_armspan / 2  # half armspan ≈ shoulder-to-wrist
retargeter.ARM_SCALE = (0.440 / operator_arm_length) * 1.10
```

The shoulder-local mapping automatically handles shoulder width differences. Only `ARM_SCALE` needs adjustment.

## Workspace Analysis

The robot's IK is stable (condition number < 20) for **87.9%** of the reachable workspace. Danger zones:

| Region | Risk | % of unstable points |
|--------|------|---------------------|
| Extreme lateral extension (Y > 0.45m from center) | High | 59% |
| Extreme overhead (Z > 0.95m) | Medium | 14% |
| Extreme downward reach (Z < 0.35m) | Low | 7% |

Rule of thumb: if the SMPL target is > 0.40m from the shoulder (91% of arm length), IK stability degrades.

See `smpl_data_2_eric/workspace_stability.png` for the full heatmap.

## Files

| File | Description |
|------|-------------|
| `scripts/retarget_openarm.py` | Core retargeting module (IK solver + renderer) |
| `third_party/GMR/assets/openarm/openarm_bimanual.xml` | OpenArm MuJoCo model |
| `smpl_data_2_eric/*/smplx_motion.npz` | Input SMPL-X motion data |
| `smpl_data_2_eric/*/openarm_motion.pkl` | Output robot joint trajectories |
| `smpl_data_2_eric/_openarm_videos/*.mp4` | Rendered visualizations |
| `smpl_data_2_eric/workspace_stability.png` | IK stability heatmap |
