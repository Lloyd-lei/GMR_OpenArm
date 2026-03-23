# OpenArm IK 技术文档

本文档详细描述 SMPL → OpenArm 运动重定向的数学原理，包括坐标系变换、关键点映射策略、以及 Jacobian IK 求解器的优化公式。

---

## 1. 坐标系定义与变换

### 1.1 三个坐标系

| 坐标系 | X 轴 | Y 轴 | Z 轴 | 来源 |
|--------|------|------|------|------|
| **SMPL-X** | 右 (right) | 上 (up) | 前 (forward) | 人体模型标准 |
| **MuJoCo** | 前 (forward) | 左 (left) | 上 (up) | 机器人仿真 |
| **Meta Quest** | 右 (right) | 上 (up) | 后 (backward) | OpenGL 惯例 |

### 1.2 SMPL-X → MuJoCo 变换

设 SMPL-X 坐标为 $\mathbf{p}_s = (x_s, y_s, z_s)^\top$，MuJoCo 坐标为 $\mathbf{p}_m = (x_m, y_m, z_m)^\top$。

变换关系：

$$
\begin{cases}
x_m = z_s & \text{(SMPL 前 → MuJoCo 前)} \\
y_m = x_s & \text{(SMPL 右 → MuJoCo 左，但实际是正方向)} \\
z_m = y_s & \text{(SMPL 上 → MuJoCo 上)}
\end{cases}
$$

写成矩阵形式：

$$
\mathbf{p}_m = \mathbf{R}_{Y \to Z} \, \mathbf{p}_s, \quad
\mathbf{R}_{Y \to Z} = \begin{pmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix}
$$

该矩阵是正交阵（$\det = 1$），表示纯旋转。

### 1.3 Meta Quest → SMPL-X 修正

Quest 使用 OpenGL 惯例，Z 轴指向观察者（即"后"）。需要绕 Y 轴旋转 180°：

$$
\mathbf{R}_{\text{Quest} \to \text{SMPL}} = \mathbf{R}_y(180°) = \begin{pmatrix} -1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & -1 \end{pmatrix}
$$

对于轴角（axis-angle）形式的旋转 $\boldsymbol{\omega} \in \mathbb{R}^3$，转换为旋转矩阵后左乘 $\mathbf{R}_y(180°)$，再转回轴角：

$$
\boldsymbol{\omega}' = \text{axisangle}\bigl(\mathbf{R}_y(180°) \cdot \text{rotmat}(\boldsymbol{\omega})\bigr)
$$

---

## 2. 关键点映射策略

### 2.1 问题背景

人体与机器人的身体比例不同：

| 参数 | SMPL-X 默认 | OpenArm |
|------|-------------|---------|
| 肩宽 | 0.316 m | 0.187 m |
| 臂长 | 0.510 m | 0.440 m |

直接使用全局坐标会导致目标位置落在机器人工作空间之外。

### 2.2 Shoulder-Local Mapping

核心思想：**将手臂关键点表示为相对于肩膀的偏移量，然后缩放后应用到机器人肩膀**。

设：
- $\mathbf{s}_h$：SMPL 肩膀位置（Y-up 坐标系）
- $\mathbf{w}_h$：SMPL 手腕位置
- $\mathbf{s}_r$：机器人肩膀位置（Z-up 坐标系）
- $\alpha$：ARM_SCALE 缩放因子

目标手腕位置计算：

$$
\mathbf{w}_r = \mathbf{s}_r + \alpha \cdot \mathbf{R}_{Y \to Z} \bigl(\mathbf{w}_h - \mathbf{s}_h\bigr)
$$

展开为分量形式：

$$
\mathbf{w}_r = \mathbf{s}_r + \alpha \begin{pmatrix}
(w_h^z - s_h^z) \\
(w_h^x - s_h^x) \\
(w_h^y - s_h^y)
\end{pmatrix}
$$

### 2.3 ARM_SCALE 的推导

#### 2.3.1 基本约束

机器人手臂全长 $L_r = 0.440$ m。当 SMPL 人体处于"双臂自然下垂"姿态时，手腕到肩膀的距离约为：

$$
d_h = \|\mathbf{w}_h - \mathbf{s}_h\| \approx 0.431 \text{ m}
$$

若 $\alpha \cdot d_h < L_r$，机器人需要弯曲肘部才能到达目标；若 $\alpha \cdot d_h > L_r$，目标不可达。

#### 2.3.2 最优 $\alpha$ 选择

我们希望在"自然下垂"姿态下肘部角度（J4）接近 0（手臂伸直），同时保留动作空间给"拍手"等需要弯曲的动作。

令初始帧的目标距离略大于臂长的一半：

$$
\alpha^* = \arg\min_\alpha \bigl| \alpha \cdot d_h - L_r \cdot \gamma \bigr|
$$

其中 $\gamma \approx 1.08$ 是一个稍大于 1 的系数，使目标距离在手臂的末端附近。

实验标定得到 **$\alpha = 1.10$**，此时：
- 初始帧 J4 角度 < 3°（几乎伸直）
- 左右对称性误差 < 1°
- 拍手精度在 ±2 cm 内

### 2.4 SMPL Body Shape Override

为了进一步减少对 ARM_SCALE 的依赖，我们可以直接修改 SMPL 的 $\boldsymbol{\beta}$ 参数使虚拟人体比例匹配机器人。

SMPL 的 $\boldsymbol{\beta} \in \mathbb{R}^{10}$ 是 PCA 形状空间的系数。前两个分量主要控制：
- $\beta_0$：整体身高/体型
- $\beta_1$：胖瘦/肩宽

通过线性回归得到肩宽和臂长对 $\beta_0, \beta_1$ 的灵敏度：

$$
\begin{aligned}
\text{shoulder\_width} &= 0.316 + 0.0257 \beta_0 + 0.0167 \beta_1 \\
\text{arm\_length} &= 0.510 + 0.0294 \beta_0 - 0.0017 \beta_1
\end{aligned}
$$

求解线性方程组：

$$
\begin{pmatrix} 0.0257 & 0.0167 \\ 0.0294 & -0.0017 \end{pmatrix}
\begin{pmatrix} \beta_0 \\ \beta_1 \end{pmatrix}
= \begin{pmatrix} 0.187 - 0.316 \\ 0.440 - 0.510 \end{pmatrix}
= \begin{pmatrix} -0.129 \\ -0.070 \end{pmatrix}
$$

解得：

$$
\boldsymbol{\beta}^* = (-2.6, -3.7, 0, \ldots, 0)^\top
$$

---

## 3. Jacobian IK 求解器

### 3.1 问题形式化

给定：
- 当前关节角 $\mathbf{q} \in \mathbb{R}^{n_q}$
- 目标末端位置 $\{\mathbf{p}_i^*\}_{i=1}^{N_t}$（例如左/右手腕、肘部）
- 对应权重 $\{w_i\}_{i=1}^{N_t}$

求：使机器人末端到达目标的关节角增量 $\Delta\mathbf{q}$。

### 3.2 位置误差

第 $i$ 个目标的位置误差：

$$
\mathbf{e}_i = \mathbf{p}_i^* - \mathbf{p}_i(\mathbf{q}) \in \mathbb{R}^3
$$

其中 $\mathbf{p}_i(\mathbf{q})$ 是正运动学（FK）计算的当前位置。

### 3.3 Jacobian 矩阵

末端位置对关节角的导数（位置 Jacobian）：

$$
\mathbf{J}_i = \frac{\partial \mathbf{p}_i}{\partial \mathbf{q}} \in \mathbb{R}^{3 \times n_q}
$$

MuJoCo 通过 `mj_jacBody` 提供高效计算。

### 3.4 加权堆叠系统

将所有目标堆叠为一个大的线性系统：

$$
\underbrace{\begin{pmatrix}
w_1 \mathbf{J}_1 \\
w_2 \mathbf{J}_2 \\
\vdots \\
w_{N_t} \mathbf{J}_{N_t}
\end{pmatrix}}_{\mathbf{J}_{\text{stack}} \in \mathbb{R}^{3N_t \times n_q}}
\Delta\mathbf{q}
=
\underbrace{\begin{pmatrix}
w_1 \mathbf{e}_1 \\
w_2 \mathbf{e}_2 \\
\vdots \\
w_{N_t} \mathbf{e}_{N_t}
\end{pmatrix}}_{\mathbf{e}_{\text{stack}} \in \mathbb{R}^{3N_t}}
$$

### 3.5 Damped Least Squares (DLS)

直接求解最小二乘会在奇异点附近不稳定。引入阻尼项（Tikhonov 正则化）：

$$
\Delta\mathbf{q} = \mathbf{J}^\top \bigl(\mathbf{J}\mathbf{J}^\top + \lambda^2 \mathbf{I}\bigr)^{-1} \mathbf{e}
$$

其中 $\lambda$ 是阻尼系数（代码中 `damping = 0.01`）。

等价于求解：

$$
\min_{\Delta\mathbf{q}} \|\mathbf{J}\Delta\mathbf{q} - \mathbf{e}\|^2 + \lambda^2 \|\Delta\mathbf{q}\|^2
$$

### 3.6 关节正则化

为防止上臂和前臂旋转轴（J3, J5）进入不自然的角度，添加软约束：

$$
\mathbf{J}_{\text{aug}} = \begin{pmatrix} \mathbf{J}_{\text{stack}} \\ \mathbf{J}_{\text{reg}} \end{pmatrix}, \quad
\mathbf{e}_{\text{aug}} = \begin{pmatrix} \mathbf{e}_{\text{stack}} \\ \mathbf{e}_{\text{reg}} \end{pmatrix}
$$

其中正则化项为：

$$
[\mathbf{J}_{\text{reg}}]_{j,k} = \begin{cases}
w_j^{\text{reg}} & \text{if } k = q_j \\
0 & \text{otherwise}
\end{cases}
$$

$$
[\mathbf{e}_{\text{reg}}]_j = w_j^{\text{reg}} \cdot (\bar{q}_j - q_j)
$$

这里 $\bar{q}_j$ 是关节 $j$ 的"中性"角度（通常为 0），$w_j^{\text{reg}}$ 是正则化权重。

当前配置：

| 关节 | 索引 | 中性值 | 权重 |
|------|------|--------|------|
| L-J3 | 2 | 0 | 1.5 |
| R-J3 | 11 | 0 | 1.5 |
| L-J5 | 4 | 0 | 1.0 |
| R-J5 | 13 | 0 | 1.0 |

### 3.7 完整迭代步骤

**Algorithm: IK Step**

```
Input: current q, targets {(body_id, p*, w)}
Output: updated q

1. mj_forward(model, data)  // 更新 FK
2. for each target i:
       e_i = p_i* - xpos[body_id_i]
       J_i = mj_jacBody(body_id_i)
3. Stack weighted J and e
4. Append regularization rows
5. Solve: Δq = J^T (JJ^T + λ²I)^{-1} e
6. Clamp: Δq ← clip(Δq, -Δq_max, Δq_max)
7. Update: q ← q + α·Δq
8. Enforce limits: q ← clip(q, q_min, q_max)
9. return Σ ||e_pos||²  // position error only
```

参数：
- $\alpha = 0.05$（步长）
- $\lambda = 0.01$（阻尼）
- $\Delta q_{\max} = 0.15$ rad（单步上限）
- 收敛阈值：$\|\mathbf{e}_{\text{pos}}\|^2 < 10^{-6}$

### 3.8 Multi-Start 策略

单次 IK 可能陷入局部最优。对于大幅度运动或首帧，使用多起点搜索：

```
seeds = [current_q, seed_1, seed_2, ..., seed_K]
best_q, best_err = None, ∞
for seed in seeds:
    q ← seed
    run IK until convergence
    if final_err < best_err:
        best_q, best_err = q, final_err
return best_q
```

种子配置（5 个）覆盖：
1. 手臂前伸 + 肘弯
2. 手臂外展（默认）
3. 手臂前伸 + 直臂
4. 手臂下垂
5. 手臂前伸 + 大幅肘弯

---

## 4. 实时 vs 离线模式

### 4.1 离线批处理

```python
for frame_idx, smpl_frame in enumerate(frames):
    targets = shoulder_local_mapping(smpl_frame)
    if frame_idx == 0:
        q = solve_ik_multistart(targets, max_iter=800)
    else:
        q = solve_ik_warmstart(targets, max_iter=600)
        if wrist_error > 6cm:
            q = solve_ik_multistart(targets, max_iter=400)
    trajectory.append(q)
```

### 4.2 实时单帧（Meta Quest）

```python
q = solve_ik_warmstart(targets, max_iter=100)
if wrist_error > 8cm:
    q = solve_ik_multistart(targets, max_iter=400)
return q
```

Warm-start 利用上一帧的解作为初始值，大幅减少迭代次数。

---

## 5. 自适应操作者标定

不同操作者的臂长不同。设操作者臂长为 $L_{\text{op}}$，则自适应 ARM_SCALE：

$$
\alpha_{\text{adaptive}} = \frac{L_r}{L_{\text{op}}} \cdot \alpha_{\text{base}}
$$

其中 $\alpha_{\text{base}} = 1.10$，$L_r = 0.440$ m。

**标定流程：**
1. 操作者在 Quest 中做 T-pose
2. 测量左肩到左腕距离 → $L_{\text{op}}$
3. 计算 $\alpha_{\text{adaptive}}$ 并传给 retargeter

---

## 6. 工作空间分析

### 6.1 Jacobian 条件数

条件数衡量 IK 的数值稳定性：

$$
\kappa(\mathbf{J}) = \frac{\sigma_{\max}(\mathbf{J})}{\sigma_{\min}(\mathbf{J})}
$$

- $\kappa < 10$：稳定区域
- $\kappa \in [10, 50]$：边缘区域
- $\kappa > 50$：危险区域（接近奇异）

### 6.2 可操作度

Yoshikawa 可操作度：

$$
w = \sqrt{\det(\mathbf{J}\mathbf{J}^\top)}
$$

$w \to 0$ 表示接近奇异配置。

### 6.3 危险区域

基于采样分析，以下区域 IK 易不稳定：
- 手腕距肩膀 > 0.40 m（接近臂长极限）
- 手腕高于肩膀 > 0.35 m
- 手腕在身体正后方

---

## 附录 A: 符号表

| 符号 | 含义 |
|------|------|
| $\mathbf{q}$ | 关节角向量 $\in \mathbb{R}^{18}$ |
| $\mathbf{p}$ | 末端位置 $\in \mathbb{R}^3$ |
| $\mathbf{J}$ | Jacobian 矩阵 |
| $\mathbf{e}$ | 位置误差 |
| $\alpha$ | IK 步长 / ARM_SCALE（根据上下文） |
| $\lambda$ | DLS 阻尼系数 |
| $\boldsymbol{\beta}$ | SMPL 形状参数 |
| $w$ | 目标权重 / 可操作度 |
| $\kappa$ | 条件数 |

## 附录 B: 代码-数学对应

| 代码 (`config.py`) | 数学符号 | 值 |
|-------------------|----------|-----|
| `DEFAULT_ARM_SCALE` | $\alpha$ | 1.10 |
| `IK_STEP_SIZE` | $\alpha_{\text{IK}}$ | 0.05 |
| `IK_DAMPING` | $\lambda$ | 0.01 |
| `IK_MAX_DQ` | $\Delta q_{\max}$ | 0.15 rad |
| `IK_CONVERGENCE` | $\epsilon$ | $10^{-6}$ |
| `OPENARM_BETAS` | $\boldsymbol{\beta}^*$ | $(-2.6, -3.7, 0, \ldots)$ |
