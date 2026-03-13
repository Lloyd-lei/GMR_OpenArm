# Outputs 数据格式说明

本目录包含由 Gen2Humanoid 流水线生成的动作数据。

## 📁 目录结构

```
outputs/
├── boxing_combo/              # 动作名称
│   ├── meta.json              # 元数据
│   ├── t2m/                   # Text-to-Motion 原始输出
│   │   └── generation/
│   │       ├── 00000001_000.npz   # SMPL 格式动作
│   │       ├── 00000001_000.fbx   # FBX 格式 (可导入 Blender)
│   │       └── 00000001_000.txt   # 动作描述
│   ├── cvt/                   # 转换后的 SMPLX 格式
│   │   └── 00000001_000.npz
│   └── gmr/                   # 机器人关节数据
│       └── 00000001_000.pkl
├── boxing_left_hook/
├── ...
└── README.md
```

---

## 📄 文件格式详解

### 1. `meta.json` - 元数据

```json
{
  "prompt": "boxing combo",
  "duration": 3.0,
  "timestamp": "2026-01-29 03:16:34",
  "robot": "unitree_g1"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `prompt` | string | 生成动作的文本描述 |
| `duration` | float | 动作时长 (秒) |
| `timestamp` | string | 生成时间 |
| `robot` | string | 目标机器人类型 |

---

### 2. `t2m/generation/*.npz` - HYMotion 原始输出

这是 Text-to-Motion 模型 (HYMotion) 的原始输出，使用 SMPL 格式。

```python
import numpy as np
data = np.load("t2m/generation/00000001_000.npz", allow_pickle=True)
```

| 字段 | 形状 | 类型 | 说明 |
|------|------|------|------|
| `gender` | (1,) | string | 性别 ('neutral', 'male', 'female') |
| `Rh` | (T, 3) | float32 | 根节点旋转 (axis-angle 格式) |
| `trans` | (T, 3) | float32 | 根节点世界坐标位移 |
| `poses` | (T, 156) | float32 | SMPL 姿态参数 (52 joints × 3) |
| `betas` | (1, 16) | float64 | 身体形状参数 |

**注意**: `T` 表示帧数，帧率为 30 FPS。

---

### 3. `cvt/*.npz` - SMPLX 格式

转换后的 SMPLX 格式，适用于 GMR 动作重定向。

```python
import numpy as np
data = np.load("cvt/00000001_000.npz", allow_pickle=True)
```

| 字段 | 形状 | 类型 | 说明 |
|------|------|------|------|
| `root_orient` | (T, 3) | float64 | 根节点旋转 (axis-angle) |
| `trans` | (T, 3) | float64 | 根节点位移 |
| `pose_body` | (T, 63) | float64 | 身体姿态 (21 joints × 3) |
| `pose_hand` | (T, 90) | float64 | 手部姿态 (左手 45 + 右手 45) |
| `pose_jaw` | (T, 3) | float64 | 下巴姿态 |
| `pose_eye` | (T, 6) | float64 | 眼睛姿态 (左眼 3 + 右眼 3) |
| `betas` | (16,) | float64 | 身体形状参数 |
| `gender` | scalar | string | 性别 |
| `mocap_frame_rate` | (1,) | float64 | 帧率 (30) |
| `mocap_time_length` | scalar | int64 | 帧数 |

#### SMPLX Body 关节顺序 (21 joints)

```
Index  Joint Name
-----  ----------
0      pelvis
1      left_hip
2      right_hip
3      spine1
4      left_knee
5      right_knee
6      spine2
7      left_ankle
8      right_ankle
9      spine3
10     left_foot
11     right_foot
12     neck
13     left_collar
14     right_collar
15     head
16     left_shoulder
17     right_shoulder
18     left_elbow
19     right_elbow
20     left_wrist
21     right_wrist
```

---

### 4. `gmr/*.pkl` - 机器人关节数据

机器人关节角度数据，可直接用于 MuJoCo 仿真或实机控制。

```python
import pickle
with open("gmr/00000001_000.pkl", "rb") as f:
    data = pickle.load(f)
```

| 字段 | 形状 | 类型 | 说明 |
|------|------|------|------|
| `fps` | scalar | int | 帧率 (30) |
| `root_pos` | (T, 3) | float64 | 根节点位置 (x, y, z) |
| `root_rot` | (T, 4) | float64 | 根节点旋转 (四元数 xyzw) |
| `dof_pos` | (T, N) | float64 | 关节角度 (弧度) |
| `local_body_pos` | (T, M, 3) | float32 | 各 link 局部位置 |
| `link_body_list` | list | string | link 名称列表 |

#### Unitree G1 关节顺序 (29 DOF)

```
Index  Joint Name              部位
-----  ----------              ----
0      left_hip_pitch          左腿
1      left_hip_roll
2      left_hip_yaw
3      left_knee
4      left_ankle_pitch
5      left_ankle_roll

6      right_hip_pitch         右腿
7      right_hip_roll
8      right_hip_yaw
9      right_knee
10     right_ankle_pitch
11     right_ankle_roll

12     waist_yaw               腰部
13     waist_roll

14     left_shoulder_pitch     左臂
15     left_shoulder_roll
16     left_shoulder_yaw
17     left_elbow
18     left_wrist_roll
19     left_wrist_pitch
20     left_wrist_yaw

21     right_shoulder_pitch    右臂
22     right_shoulder_roll
23     right_shoulder_yaw
24     right_elbow
25     right_wrist_roll
26     right_wrist_pitch
27     right_wrist_yaw
```

---

## 🔧 使用示例

### 读取机器人动作数据

```python
import pickle
import numpy as np

# 加载数据
with open("outputs/boxing_combo/gmr/00000001_000.pkl", "rb") as f:
    motion = pickle.load(f)

fps = motion["fps"]
root_pos = motion["root_pos"]      # (T, 3)
root_rot = motion["root_rot"]      # (T, 4) - xyzw 四元数
dof_pos = motion["dof_pos"]        # (T, 29)

print(f"帧数: {len(root_pos)}")
print(f"时长: {len(root_pos) / fps:.2f} 秒")
```

### 提取上半身关节

```python
# 上半身关节索引 (14-27)
upper_body_joints = {
    "left_shoulder_pitch": 14,
    "left_shoulder_roll": 15,
    "left_shoulder_yaw": 16,
    "left_elbow": 17,
    "left_wrist_roll": 18,
    "left_wrist_pitch": 19,
    "left_wrist_yaw": 20,
    "right_shoulder_pitch": 21,
    "right_shoulder_roll": 22,
    "right_shoulder_yaw": 23,
    "right_elbow": 24,
    "right_wrist_roll": 25,
    "right_wrist_pitch": 26,
    "right_wrist_yaw": 27,
}

# 提取上半身动作
upper_body_motion = dof_pos[:, 14:28]  # (T, 14)
```

### 在 MuJoCo 中回放动作

```python
import mujoco
import mujoco.viewer

# 加载模型
model = mujoco.MjModel.from_xml_path("path/to/robot.xml")
data = mujoco.MjData(model)

# 加载动作
with open("outputs/boxing_combo/gmr/00000001_000.pkl", "rb") as f:
    motion = pickle.load(f)

# 回放
for i in range(len(motion["root_pos"])):
    # 设置根节点位置和旋转
    data.qpos[:3] = motion["root_pos"][i]
    data.qpos[3:7] = motion["root_rot"][i][[3, 0, 1, 2]]  # xyzw -> wxyz
    
    # 设置关节角度
    data.qpos[7:] = motion["dof_pos"][i]
    
    mujoco.mj_forward(model, data)
    # ... 渲染
```

### 读取 SMPLX 数据

```python
import numpy as np

data = np.load("outputs/boxing_combo/cvt/00000001_000.npz", allow_pickle=True)

root_orient = data["root_orient"]  # (T, 3) axis-angle
trans = data["trans"]              # (T, 3)
pose_body = data["pose_body"]      # (T, 63)
pose_hand = data["pose_hand"]      # (T, 90)

# 使用 SMPLX 模型
import smplx
import torch

body_model = smplx.create(
    model_path="path/to/smplx",
    model_type="smplx",
    gender="neutral",
)

output = body_model(
    global_orient=torch.tensor(root_orient[0:1]),
    body_pose=torch.tensor(pose_body[0:1]),
    transl=torch.tensor(trans[0:1]),
)

vertices = output.vertices[0].numpy()
```

---

## 🤖 支持的机器人

| 机器人 | DOF | 说明 |
|--------|-----|------|
| unitree_g1 | 29 | Unitree G1 人形机器人 |
| unitree_g1_with_hands | 43 | G1 + 灵巧手 |
| unitree_h1 | - | Unitree H1 |
| booster_t1 | - | Booster T1 |
| fourier_n1 | - | Fourier N1 |
| stanford_toddy | - | Stanford ToddlerBot |
| ... | | |

完整列表见 `third_party/GMR/general_motion_retargeting/params.py`

---

## 📹 录制视频

使用内置脚本录制动作视频:

```bash
# 录制所有动作 (6 并行进程)
python scripts/record_videos.py --robot_only --workers 6

# 录制指定动作
python scripts/record_videos.py --motion boxing_combo --robot_only

# 录制所有变体
python scripts/record_videos.py --robot_only --all_variants
```

视频保存在 `video/` 目录。

---

## 🔗 相关资源

- [GMR (General Motion Retargeting)](../third_party/GMR/README.md)
- [HYMotion](../third_party/HY-Motion-1.0/README.md)
- [SMPL-X](https://smpl-x.is.tue.mpg.de/)

