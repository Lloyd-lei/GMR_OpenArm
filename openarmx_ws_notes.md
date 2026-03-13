# OpenArmX Workspace 文件分析 — GMR 集成评估

## 1. 工作区总览

**路径**: `/home/arenalabs/Desktop/Gen2Humanoid/openarmx_ws/`

这是 OpenArm V10 双臂机器人的 ROS2 工作区，由 **Enactic, Inc.** 开发。

### src 目录结构

| 包名 | 功能 |
|------|------|
| `openarmx_can` | CAN 总线底层驱动，控制 Robstride 电机 |
| `openarmx_motor_manager` | 电机管理 GUI + 脚本工具 |
| `openarmx_ros2/` | ROS2 核心包 (bringup, hardware, MoveIt config) |
| `openarmx_teleop_leader` | 遥操作主臂（leader-follower 模式） |
| `openarmx_tools/` | RViz 插件（夹爪面板、KP/KD 面板、示教工具） |
| `使用说明书/` | 完整中文用户手册（安全、环境、MoveIt、控制器等） |

---

## 2. 机器人描述文件（URDF / Mesh）

**描述文件包位置**: `/home/arenalabs/Desktop/openarmx_description/`（独立 git repo）

### URDF 层级

```
urdf/
├── robot/
│   ├── v10.urdf.xacro          ← 顶层入口（bimanual=true 时双臂）
│   ├── openarm_robot.xacro     ← 组装 body + arm + hand + ros2_control
│   ├── openarm_bimanual_sim_.urdf   ← 已展开的双臂仿真 URDF
│   └── openarm_mujoco_new.urdf      ← MuJoCo 用的 URDF（绝对路径 mesh）
├── arm/
│   ├── openarm_arm.xacro       ← 单臂定义（7 revolute joints）
│   └── openarm_macro.xacro     ← 宏工具（link/joint/inertial 生成）
├── body/
│   ├── openarm_body.xacro      ← 躯体（body_link0，固定在 world）
│   └── openarm_body_macro.xacro
├── ee/
│   ├── openarm_hand.xacro      ← 夹爪（1 prismatic + 1 mimic joint）
│   └── openarm_hand_macro.xacro
└── ros2_control/
    ├── openarm.ros2_control.xacro
    └── openarm.bimanual.ros2_control.xacro
```

### 运动学链（单臂 7-DOF）

从 xacro 和 kinematics.yaml 提取：

| Joint | 名称 | 轴 | 范围 (rad) | 力矩 | 电机 | DH offset |
|-------|------|----|-----------|------|------|-----------|
| J1 | `openarmx_{side}_joint1` | Z | [-1.25, 3.0] (right) | 120 Nm | DM8009 | z=0.058 |
| J2 | `openarmx_{side}_joint2` | -X | [-1.70, 1.70] (right +π/2 offset) | 120 Nm | DM8009 | x=-0.0205, z=0.081 |
| J3 | `openarmx_{side}_joint3` | Z | [-1.57, 1.57] | 60 Nm | DM4340 | x=0.02, z=0.099 |
| J4 | `openarmx_{side}_joint4` | Y | [0.0, 1.8] | 60 Nm | DM4340 | y=0.031, z=0.14181 |
| J5 | `openarmx_{side}_joint5` | Z | [-1.50, 1.50] | 14 Nm | DM4310 | y=-0.0309, z=0.126 |
| J6 | `openarmx_{side}_joint6` | X | [-0.75, 0.75] | 14 Nm | DM4310 | x=0.037426, z=0.131 |
| J7 | `openarmx_{side}_joint7` | Y×reflect | [-1.40, 1.40] | 14 Nm | DM4310 | x=-0.0375 |

**注意**: left arm 的 reflect=-1，right arm 的 reflect=1，影响 J2 的 limit offset 和 J7 的轴方向。

### 双臂安装

- **body_link0**: 躯体，固定在 world，质量 13.89 kg
- **left arm base**: 从 body_link0 出发，`xyz="0.0 0.031 0.698"` `rpy="-π/2 0 0"`
- **right arm base**: 从 body_link0 出发，`xyz="0.0 -0.031 0.698"` `rpy="π/2 0 0"`
- 两臂通过 ±90° 绕 X 轴旋转安装，所以实际上是"倒挂"在躯体两侧

### 夹爪

- 每只手 1 DOF prismatic（finger_joint1, range 0~0.044m）+ 1 mimic joint
- End effector link: `openarmx_{side}_hand`
- TCP link: `openarmx_{side}_hand_tcp`

### Mesh 文件

```
meshes/
├── arm/v10/
│   ├── visual/   link0~link7.dae + link0~link7.stl
│   └── collision/ link0~link7_symp.stl
├── body/v10/
│   ├── visual/   body_link0.dae + .stl
│   └── collision/ body_link0_symp.stl
└── ee/openarm_hand/
    ├── visual/   hand.dae, finger.dae + .stl
    └── collision/ hand.stl, finger.stl
```

**mesh 单位**:
- body mesh: scale `0.001 0.001 0.001` (即 mesh 文件以 mm 为单位)
- arm mesh: scale `1.0 1.0 1.0` (即 mesh 文件以 m 为单位)
- hand mesh: scale `0.001 0.001 0.001`

---

## 3. MuJoCo 模型（已有！）

**路径**: `/home/arenalabs/Desktop/openarm_hardware/mujoco/models/v1/`

```
models/v1/
├── openarm_bimanual.xml   ← 双臂完整 MJCF（含 body, collision, visual, actuator）
├── openarm.xml            ← 单臂版本
├── scene.xml              ← 场景包装（地面 + 灯光 + include bimanual.xml）
└── meshes/
    ├── collision/         (body/, arm/, gripper/ 下的 .stl)
    └── visual/            (body/, arm/, gripper/ 下的 .obj)
```

### MuJoCo XML 关键内容

- **actuator**: 14 个 motor (7 per arm) + 4 个 position actuator (夹爪)
- **motor classes**: DM8009 (J1-J2, ±40Nm), DM4340 (J3-J4, ±27Nm), DM4310 (J5-J7, ±7Nm)
- **joint ranges**: 与 URDF 一致，但有双臂的 limit offset 已展开
- **body hierarchy**: `openarm_body_link0 → left/right_link0 → link1 → ... → link7 → hand → fingers`
- **meshdir**: `meshes`（相对路径）

---

## 4. ROS2 控制器配置

**文件**: `openarmx_bringup/config/v10_controllers/openarm_v10_bimanual_controllers.yaml`

- **update_rate**: 100 Hz
- **每臂控制器**:
  - `forward_position_controller`: 8 DOF (7 arm + 1 gripper)
  - `forward_velocity_controller`: 7 DOF
  - `joint_trajectory_controller`: 7 DOF
  - `gripper_controller`: 1 DOF (GripperActionController)
- **命名格式**: `openarmx_{left/right}_joint{1-7}`, `openarmx_{left/right}_finger_joint1`

### 硬件接口

- CAN 通信：left=can1, right=can0
- 电机类型：Robstride 系列（DM8009, DM4340, DM4310）
- 控制模式：MIT mode (torque/position/velocity)

### MoveIt 配置

- **kinematics solver**: KDL (KDLKinematicsPlugin)
- **planning groups**: `left_arm` (7 DOF), `right_arm` (7 DOF), `left_gripper`, `right_gripper`
- **velocity scaling**: 0.1 (默认保守)

---

## 5. Pico Controller Frame

在 `openarm_arm.xacro` 末尾有一个额外的固定 frame:
```xml
<link name="${prefix}link7_pico"/>
<joint name="${prefix}link7_pico_joint" type="fixed">
  <origin rpy="0 3.1416 4.7124" xyz="0 0 0.115"/>
  <parent link="${prefix}link7"/>
  <child link="${prefix}link7_pico"/>
</joint>
```
这是给 Pico VR 控制器用的坐标系，说明已经有 VR 遥操作的基础设施。

---

## 6. GMR 集成评估

### 已有的文件 ✅

| 需要 | 状态 | 文件 |
|------|------|------|
| MuJoCo XML | ✅ 已有 | `openarm_hardware/mujoco/models/v1/openarm_bimanual.xml` |
| Mesh 文件 | ✅ 已有 | `openarm_hardware/mujoco/models/v1/meshes/` (43 个文件) |
| URDF | ✅ 已有 | 多个版本 (xacro + 展开的 .urdf) |
| Joint limits | ✅ 已有 | YAML + URDF/MJCF 中均有 |
| Inertial data | ✅ 已有 | URDF/MJCF 中均有 |

### 还需要创建 ❌

| 需要 | 说明 |
|------|------|
| IK Config JSON | SMPL-X body → OpenArm body 的映射表。OpenArm 没有腿和躯干运动，只需映射手臂部分 |
| GMR params.py 注册 | 添加 `openarm` 到 `ROBOT_XML_DICT`, `IK_CONFIG_DICT`, `ROBOT_BASE_DICT`, `VIEWER_CAM_DISTANCE_DICT` |
| Mesh 目录整理 | 可能需要把 mesh 拷贝到 GMR 的 `assets/openarm/` 下 |

### 映射方案初步思路

OpenArm 是纯手臂（无腿、无腰），所以 IK config 只需要关注：

```
SMPL-X               →    OpenArm
─────────────────────────────────────
pelvis (root)        →    openarm_body_link0 (固定)
left_shoulder        →    openarm_left_link1 or link2
left_elbow           →    openarm_left_link4
left_wrist           →    openarm_left_link7 or hand
right_shoulder       →    openarm_right_link1 or link2
right_elbow          →    openarm_right_link4
right_wrist          →    openarm_right_link7 or hand
```

**特殊考虑**:
- body_link0 是固定的（不像人类 humanoid 有腿带动躯干运动），所以 root position/rotation tracking 权重应设为 0
- 两臂安装有 ±90° 旋转偏移，IK config 里的 rotation quaternion 需要考虑这个
- joint4 range 是 [0, 1.8]（只有正向），对应人类肘关节的弯曲方向

### DOF 总结

| | Left Arm | Right Arm | Total |
|---|---|---|---|
| Arm joints | 7 | 7 | 14 |
| Gripper | 1 | 1 | 2 |
| **Total actuated** | **8** | **8** | **16** |

---

## 7. 其他重要文件

- **使用说明书**: 完整的中文文档，涵盖安全、环境、硬件连接、电机调试、MoveIt、示教录制、控制器配置、高级应用、故障排查
- **Motor Manager**: Python GUI 工具，可直接测试单个电机
- **Teleop Leader**: 支持单臂和双臂遥操作（leader-follower + 重力补偿）
- **openarmx_teach**: ROS2 示教录制回放工具
