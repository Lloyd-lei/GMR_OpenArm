Munipulation 神经网络review

VLA是基于VLM的骨干训练过来的。通常采用 1D CNN 构建 Chunk Action Diffusion。这种架构通常能够在短程任务中体现出令人惊讶的协调性。简单的从Latent Space原理分析一下VLA是如何工作的。VL骨干利用VLM的视觉和自然语言encoder理解视频和任务指令，并且将数据的视频，文字和动作做联合训练，使得机械臂动作可以在embedding层中被自然语言的 Latent Space 所理解。我们认为大部分 Munipulation 的 Action Space 在动力学上都是足够简单且能够被自然语言所理解的。例如折衣服和 Stack Cube，在动力学上我们都可以理解为机械臂锁定一个简单物体表面并且执行抓取。我们可以还原一个泛函的动力学公式：

$$\mathcal{A}_{chunk} = \mathcal{D}_\theta \left( \mathbf{z}_{vis}, \mathbf{z}_{txt} \right) \approx \arg \min_{\mathbf{a}_{t:t+k}} \int_{t}^{t+k} \left( \underbrace{E_{geo}(\mathbf{x}(\tau), \mathbf{g}_{vis})}_{\text{Geometric Error}} + \lambda \cdot \underbrace{\mathcal{L}_{semantic}(\mathbf{x}(\tau), \mathbf{l}_{txt})}_{\text{Semantic Alignment}} \right) d\tau$$

在这里：

$\mathcal{D}_\theta$ 是 Diffusion Policy

这里的动力学不再是单纯的 $F=ma$的牛顿力学受力分析，而是被视为在最小化两种势能（物理上更习惯归属到 Analysis Mechanics 和拉格朗日函数的范畴）：

- 几何势能 ($E_{geo}$)：机械臂末端与物体表面（视觉特征 $\mathbf{g}_{vis}$）的空间距离。语义势能 ($\mathcal{L}_{semantic}$)：当前的轨迹 $\mathbf{x}(\tau)$ 是否符合语言指令 $\mathbf{l}_{txt}$（例如 "Pick up" 意味着高度 $z$ 必须增加）。因此，对于单臂，VLA 实际上是学会了将高维像素映射为一个简单的吸附动作，语言只是开启这个吸附过程的“开关”和定义“吸附点”。

- 涉及到双手协同的工作则是一种联合交叉的动力学任务。如果我们试图还原这样一个双臂协同的动力学公式：

流形上的约束优化 (Constrained Optimization on Manifold)双手协同（Bimanual）不是两个单臂任务的简单叠加。在动力学上，它涉及闭链运动链（Closed Kinematic Chain）。如果左手拿着毛巾一端，右手必须配合左手的运动，否则毛巾会撕裂或松脱。双臂协同的动力学公式应补充为一种相对状态空间的耦合：

$$\begin{bmatrix} \mathbf{a}_L \\ \mathbf{a}_R \end{bmatrix} = \Phi \left( \mathbf{z}_{global} \right) \quad \text{s.t.} \quad \| \mathcal{T}_L(\mathbf{x}_L) - \mathcal{T}_R(\mathbf{x}_R) \|_{\mathcal{M}} \le \epsilon_{compliance}$$

更具体地，从 Diffusion 生成的角度，这是一个联合分布的条件概率：

$$\mathbf{a}_{joint} \sim p_\theta \left( \mathbf{a}_L, \mathbf{a}_R \mid \mathbf{z}_{vis}, \mathbf{z}_{txt}, \underbrace{\mathcal{C}_{relative}(\mathbf{x}_L, \mathbf{x}_R)}_{\text{Coordination Term}} \right)$$

在 Latent Space 中，VLA 必须学习到一个相对姿态流形 (Relative Pose Manifold)。例如折叠毛巾，模型预测的不是绝对坐标 $(x_L, x_R)$，而是预测中心点 $x_{center}$ 和相对张量 $\Delta x_{rel}$。公式补充： 动力学退化为控制主任务空间（Object Manipulation）和零空间（Null Space，即双臂如何在不破坏物体状态的情况下移动）。

因此如果我们希望统一semantic layer和action layer，我们就需要在语义层将动作层作嵌入联合。让我们用最原始的MPC的方法论在语义和符号上尝试理解 Munipulation 在 Semantic Latent Space 的动力学表征。


一、 单臂任务建模 (Single-Arm MPC)单臂任务相对“解耦”，主要是处理非线性的刚体动力学。

1. 物理公式：状态空间方程机械臂的动力学方程（Lagrangian Dynamics）标准形式是：

$$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = \tau + J^T f_{ext}$$

在 MPC 中，我们需要将其转化为一阶微分方程 $\dot{x} = f(x, u)$。

状态 (State) $x$: 定义为 $[q, \dot{q}]^T$，即关节角度和角速度。控制输入 (Control) $u$: 定义为力矩 $\tau$。转化后的离散时间状态方程（用于计算机求解）：

$$x_{k+1} = f(x_k, u_k) = \begin{bmatrix} q_k + \dot{q}_k \Delta t \\ \dot{q}_k + M^{-1}(q_k)(\tau_k - C\dot{q}_k - g(q_k)) \Delta t \end{bmatrix}$$

2. 优化目标 (Cost Function)如何让 MPC 听 VLA 的话？VLA 输出的 Latent Embedding 或者生成的 Waypoints 会变成 MPC 的参考轨迹 ($x_{ref}$)。我们需要最小化以下代价函数 

$$J = \sum_{k=0}^{N-1} \left( \underbrace{\| x_k - x_{ref, k} \|^2_Q}_{\text{Tracking Error}} + \underbrace{\| u_k \|^2_R}_{\text{Energy/Effort}} \right) + \| x_N - x_{ref, N} \|^2_{Q_N}$$

3. 如何解 (Solver)这是一个非线性优化问题。直接用梯度下降太慢，工业界和学术界（如 MIT Cheetah, DeepMind Robotics）通常用 iLQR (Iterative Linear Quadratic Regulator) 或 DDP (Differential Dynamic Programming)。解法逻辑：先猜一条初始控制序列 $U$。前向传播 (Forward Pass)：用动力学模型推演一遍，得到预测轨迹。线性化：在当前轨迹附近，把非线性的 $f(x,u)$ 泰勒展开成线性的 $A x + B u$。后向传播 (Backward Pass)：解一个局部的 LQR 问题，计算出为了降低 Cost，控制量 $u$ 应该怎么改（计算梯度 $k$ 和海森矩阵 $K$）。更新 $U$，重复直到收敛。

-----------------------------------

二、 双臂协同任务建模 (Dual-Arm MPC)双臂任务的难点在于闭链约束 (Closed Kinematic Chain)。当你双手搬一个箱子时，左手和右手不是独立的，它们通过箱子“锁”在了一起。1. 物理公式：带约束的动力学系统状态变为 $x = [q_L, q_R, \dot{q}_L, \dot{q}_R]^T$。

除了各自的动力学方程外，必须引入一个完整约束 (Holonomic Constraint)：$$\Phi(q_L, q_R) = 0$$例如，如果双手刚性抓持一个箱子，左右手末端执行器 ($EE_L, EE_R$) 的相对距离和姿态必须保持不变：

$$\| P_{EE_L}(q_L) - P_{EE_R}(q_R) \|^2 - L_{box}^2 = 0$$

----------------------------------

2. 建模策略：如何处理这个约束？解这个约束有三种主流流派，难度递增：

- 流派 A：软约束 (Soft Constraint / Penalty Method) —— 最简单，适合 VLA 对接做法：不把约束当成物理铁律，而是写进 Cost Function 里。公式：$$J_{constraint} = w \cdot \| \Phi(q_L, q_R) \|^2$$如果两手距离不对，Cost 就爆炸。优点：可以直接套用单臂的 iLQR 求解器。缺点：箱子可能会“看起来”像橡皮做的（有点软），精度不够高。

- 流派 B：虚拟物体法 (Virtual Object / Task Space Dynamics) —— 物理最直观做法：不直接控制双臂，而是控制“箱子”。公式：建立箱子的动力学 $\dot{x}_{box} = f(x_{box}, F_{total})$。双臂被视为施加在箱子上的两个力源 $F_L, F_R$。求解：MPC 算出箱子怎么动最优，然后通过雅可比矩阵逆解（Inverse Kinematics）反推双臂关节力矩。

- 流派 C：硬约束求解 (Constrained DDP / Augmented Lagrangian) —— 数学最严谨做法：引入拉格朗日乘子 $\lambda$，求解 KKT 条件。公式：在动力学方程中显式加入约束力 $J_{constraint}^T \lambda$。求解：需要专门的 Constrained iLQR 求解器。计算量大，但能保证物理上绝对不脱手。

---------------------------------

3. 对于双臂动力学模型，一般使用 SQP (Sequential Quadratic Programming) 或者 AL-iLQR (Augmented Lagrangian iLQR)。追求实时性（如 50Hz+），通常会采用 OSC (Operational Space Control) 作为底层，MPC 只做上层规划。

---------------------------------

我在这里作出一个假设。如果说我们想要在VLM的基础之上构建一个范化的VLA，那我们应该认识到 Sparse 的 Semantic Latent Space 与 Dense 的 Action 在语义空间上无法统一。我们应该寄希望于联合 Semantic Latent Space 与 Action Latent Space 通过一种联合建立起来的“通道”嵌入彼此。

- 让 $\phi: \mathbb{R}^d \rightarrow \mathbb{R}^d$ 是一个连续可微函数，它变换元素 $\mathbb{R}^d$ 具有连续可微的逆函数 $\phi^{-1}: \mathbb{R}^d \rightarrow \mathbb{R}^d$。让 $q_0(x)$ 密度 $\mathbb{R}^d$ 并让 $p_1(\cdot)$ 设密度为以下采样过程引起的密度

$$\begin{aligned}
x_{LLM} &\sim q_0 \\
y_{Action} &= \phi(x),
\end{aligned}$$

这相当于对样本进行转换 $q_0$ 通过映射 $\phi$ 利用变量替换规则，我们可以计算密度函数。 $p_1$ 作为

$$\begin{aligned}
p_1(y) &= q_0(\phi^{-1}(y)) \left| \det \left[ \frac{\partial \phi^{-1}}{\partial y}(y) \right] \right| & (1) \\
&= \frac{q_0(x)}{\left| \det \left[ \frac{\partial \phi}{\partial x}(x) \right] \right|} \quad \text{with } x = \phi^{-1}(y) & (2)
\end{aligned}$$

最后一个等式可以从以下事实看出： $\phi \circ \phi^{-1} = \text{Id}$ 以及链式法则的简单应用。数量 $\frac{\partial \phi^{-1}}{\partial y}$ 是逆映射的雅可比矩阵。它是一个大小为 的矩阵。 $d \times d$ 包含 $J_{ij} = \frac{d\phi_i^{-1}}{dx_j}$ 根据手头的任务（例如评估可能性或抽样）。

1. 宏观结构：纤维丛 (The Fiber Bundle)。这应当是一个高纬的Manifold，它由**"底空间" (Base Space)** 和 "纤维" (Fiber) 组成。底空间 (Base Space) —— 语义意图 ($Z_{semantic}$)：这是由 VLM 构成的基础地形。在这个面上，每一个点代表一个具体的意图（例如：“把红色的积木叠在蓝色的上”）。这个面是离散且有拓扑结构的（"叠积木"和"倒水"是两个不同的山头）。纤维 (Fiber) —— 动作空间 ($Z_{action}$)：在底空间的每一个语义点上，都“竖立”着一根纤维。这根纤维不是一条线，而是一个低维的动力学流形（正如我们之前讨论的“管道”）。

2. 微观几何：拓扑形变 (Topological Deformation)这个联合流形最迷人的地方在于，当你沿着语义底空间移动时，动作纤维会发生平滑的形变。长什么样？想象一个由无数根弹性管子紧密排列组成的复杂结构。不变性 (Invariance)： 当你在语义上从“把红积木叠起来”移动到“把绿积木叠起来”时（语义微扰），那根动作“管子”的形状几乎不变，只是在空间坐标上做了一个刚体平移（SE(3) 变换）。这叫等变性 (Equivariance)。相变 (Phase Transition)： 当你在语义上从“叠积木”移动到“推积木”时，动作管子的拓扑结构会发生撕裂和重组。原本闭合的抓取轨迹（环状）会断开变成推的轨迹（线状）。

3. 能量景观：势能漏斗 (Energy Funnels)。如果你在这个流形上撒一把“水”（随机初始化的动作噪声），水会怎么流？这就是 Diffusion Process 在流形上的表现。长什么样？语义 Embedding 实际上定义了流形上的重力场。当你输入指令“倒水”时，流形上代表“倒水”的那个区域会突然向下塌陷，形成一个巨大的引力漏斗。而代表“扔杯子”的区域会隆起，形成高势能壁垒。VLA 的泛化能力： 就在于这个漏斗的边缘非常宽广且平滑。即使机器人没见过某个具体的杯子，只要它在“倒水”的语义漏斗范围内，它就会顺着漏斗壁滑落到正确的动作轨迹中心。

举个直觉化的比喻，我们假设存有一颗米 $r_i$ 静静地躺在米缸里的米堆（初始噪声空间，$r_i \in R_{sparse}^{d}$。每一颗米都均匀离散的分布的（$q_0(r)$）。现在你舀了一勺米缸里的米（流形语义约束，一个连续可微的变换函数 $\phi: \mathbb{R_{sparse}}^d \rightarrow \mathbb{R_{dense}}^d$），煮成了稀饭（连续向量空间，$R_{dense} ^d$），此时你在这一碗粥里找到这颗米的概率就是 $\mathbb{P}$($r_i \in R_{dense} ^d$ | $r_i \in R_{sparse}^d$; $\mathbb{R_{sparse}}^d \rightarrow \mathbb{R_{dense}}^d$)的概率，就是 VLA 运作的原理。因此，VLA 的核心计算便是：熟米的密度 = 生米的密度 $\times$ 烹饪导致的体积变化率。这正是 Flow Matching 模型在数学上严格保证生成轨迹既符合语义约束（$\phi$ 的方向），又符合物理分布（$p_1$ 的密度）的根本原理。

![Manifold约束空间（PCA）](image.png)


-----------------------------------
