---
id: "COD-006"
title: "手撕代码——纯 PyTorch 实现 Flow Matching（流匹配）动作生成策略"
companies: ["字节跳动"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-006｜手撕代码——纯 PyTorch 实现 Flow Matching（流匹配）动作生成策略

`字节跳动`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

字节跳动 Robotics / 智元机器人 / 银河通用具身算法岗手撕代码（2026 年 $\pi_0$ 等顶流 VLA 全面转向 Flow Matching 替代传统 DDPM）。

**情境、约束与附加信息**

在机器人动作块（Action Chunk）生成中，**Conditional Flow Matching（Rectified Flow / 线性插值流匹配）** 因为轨迹笔直、推理只需 5–10 步 ODE 求解（比 DDPM 快 10 倍）而成为事实标准。要求用纯 PyTorch 写出其**训练 Loss 计算**与**欧拉法（Euler ODE）推理采样**。

**具体题目**

给定观测条件 `cond`（形状 `[B, D_cond]`）和专家动作块 `x1`（形状 `[B, T, D_act]`），手写一个 `FlowMatchingActionPolicy` 类，包含 `compute_loss` 和 `sample` 方法，并解释为何 Flow Matching 比传统 DDPM 推理步数少得多。

**参考答案**

* **核心数学原理**：定义从标准高斯噪声 $x_0 \sim \mathcal{N}(0, I)$ 到目标专家动作 $x_1$ 的**直线插值路径**：$x_t = (1 - t)x_0 + t x_1$（$t \in [0, 1]$）。该路径的真实瞬时速度场是一个与 $t$ 无关的常数向量：$u_t = \frac{dx_t}{dt} = x_1 - x_0$。神经网络 $v_\theta(x_t, t, \text{cond})$ 只需用简单的 MSE Loss 拟合这个恒定速度场；由于采样轨迹几乎是直线，极低步数（5–10 步）的欧拉数值积分就能精准到达 $x_1$，极大满足机器人高频实时控制要求。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FlowMatchingActionPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, chunk_size: int, hidden_dim: int = 256):
        super().__init__()
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        # 轻量级速度场预测网络 v_theta(x_t, t, obs_cond)
        in_dim = chunk_size * act_dim + obs_dim + 1
        out_dim = chunk_size * act_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        # x_t: [B, T, D_act], t: [B, 1], obs_cond: [B, D_obs]
        B = x_t.shape[0]
        x_flat = x_t.reshape(B, -1)
        inp = torch.cat([x_flat, obs_cond, t], dim=-1)
        v_flat = self.net(inp)
        return v_flat.reshape(B, self.chunk_size, self.act_dim)

    def compute_loss(self, obs_cond: torch.Tensor, target_actions: torch.Tensor) -> torch.Tensor:
        """
        target_actions (x1): [B, T, D_act]
        """
        B = target_actions.shape[0]
        device = target_actions.device

        # 1. 采样标准高斯噪声 x0 与时间步 t ~ U(0, 1)
        x0 = torch.randn_like(target_actions)
        t = torch.rand(B, 1, device=device)  # [B, 1]
        t_view = t.unsqueeze(-1)             # [B, 1, 1] 用于广播

        # 2. 线性插值构造中间状态 x_t 与目标速度场 u_t = x1 - x0
        x_t = (1.0 - t_view) * x0 + t_view * target_actions
        target_velocity = target_actions - x0

        # 3. 预测速度场并计算 MSE 损失
        pred_velocity = self.predict_velocity(x_t, t, obs_cond)
        return F.mse_loss(pred_velocity, target_velocity)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, num_steps: int = 10) -> torch.Tensor:
        """使用一阶欧拉法沿预测速度场从 t=0 积分至 t=1"""
        B = obs_cond.shape[0]
        device = obs_cond.device
        x = torch.randn(B, self.chunk_size, self.act_dim, device=device)
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t_val = torch.full((B, 1), i * dt, device=device)
            v = self.predict_velocity(x, t_val, obs_cond)
            x = x + v * dt  # Euler step: x_{t+dt} = x_t + v_theta * dt

        return x
```

---

## 解析

读者基础：知道 DDPM 的加噪去噪流程，听过“Flow Matching / 流匹配”这个词，没自己写过训练 loss 和采样循环。

### 一、这题在问什么

机器人动作块（Action Chunk）生成里，**Conditional Flow Matching（Rectified Flow / 线性插值流匹配）** 因为轨迹笔直、推理只需 5–10 步 ODE 求解（比 DDPM 快约 10 倍）成了事实标准——\(\pi_0\) 这类 VLA 已转向它。

题目要求：给定观测条件 `cond`（形状 `[B, D_cond]`）和专家动作块 `x1`（形状 `[B, T, D_act]`），用纯 PyTorch 写 `FlowMatchingActionPolicy`，含 `compute_loss` 与 `sample`，并解释为什么 Flow Matching 比传统 DDPM 推理步数少得多。

它真正想问的是：<mark>生成模型不一定非要“加噪去噪”，也可以直接“学一个速度场，沿它走”</mark>；而且路径越直，走得越快。

> 💡 **一句话看懂**：把噪声到动作之间连一条直线，网络只管学“这一步往哪走、走多快”；学好了，从噪声出发几步就走到动作。

这题考的是对“连续时间生成模型”的理解，和把数学式落成几行 PyTorch 的能力。

*小结：Loss 就是拟合常数速度场的 MSE；采样就是欧拉积分 5–10 步。*

---

### 二、先看一个场景

这一节用“从随机噪音里雕出动作”的图像说明 DDPM 和 Flow Matching 的差别。

**DDPM 的视角**：先有一个干净的动作，一步步往上加噪声，加到纯高斯；再训练模型一步步去噪。去噪是一条弯曲的路径——每一步都要预测“往回退一点”，退的方向随当前噪声水平变化。你想从纯噪声走到干净动作，就要把这条弯路一步步走完，通常几十到上千步。

**Flow Matching 的视角**：不让你在弯路上走，而是在“噪声 x₀”和“动作 x₁”之间硬连一条直线 \(x_t=(1-t)x_0+t x_1\)。这条线上任意一点的“速度”都是常数向量 \(x_1-x_0\)。网络不用学“每一步怎么退”，只需要学“这个位置的速度往哪指”。训练好之后，从随机噪声出发，沿着预测的速度走 5–10 步，就到动作了。

机器人控制要 100Hz 甚至更高，10 步采样和 1000 步采样的差距是“能不能实时”。

*小结：DDPM 走弯路，Flow Matching 走直路——步数差就来自“路线有多弯”。*

---

### 三、一步步推出方案

这一节按“定义路径 → 定义目标 → 训练 → 采样 → 为什么快”推。

**第 1 步 · 现在怎么做：先定义一条从噪声到动作的路径。**

取 \(x_0 \sim \mathcal{N}(0, I)\)，\(x_1\) 是专家动作块；\(t\sim U(0,1)\)；定义

\[
x_t = (1-t)x_0 + t x_1
\]

哪里会出问题：没有“目的”无法训练。

所以要加：这条路径的瞬时速度——对 t 求导得到 \(u_t = x_1 - x_0\)，**与 t 无关的常数向量**。

---

**第 2 步 · 现在怎么做：训练——让网络在任意 (x_t, t, cond) 上回归 u_t。**

`compute_loss`：

1. 采 `x0 = randn_like(x1)`，`t = rand(B,1)` 展成可广播形状；
2. `x_t = (1-t)*x0 + t*x1`；
3. `target = x1 - x0`；
4. `pred = predict_velocity(x_t, t, cond)`；
5. `loss = mse(pred, target)`。

哪里会出问题：t 作为标量要参与网络输入，形状要与 batch 广播一致。

所以要加：显式 reshape——`t.unsqueeze(-1)` 得到 `[B,1,1]` 用于与 `[B,T,D]` 广播；送进网络时用 `[B,1]`。

---

**第 3 步 · 现在怎么做：采样——从 x0 积分到 x1。**

从 `x = randn(B,T,D)` 出发，做 `num_steps` 步欧拉：\(x \leftarrow x + v_\theta(x, t, cond)\cdot \Delta t\)，`dt = 1/num_steps`，`t` 从 0 走到 1−dt。

哪里会出问题：步长太大会有离散误差；步数太少精度不够。

所以要加：5–10 步通常足够（因为路径接近直线），这是“快”的来源。

---

**第 4 步 · 现在怎么做：解释为什么比 DDPM 少很多步。**

- DDPM 的逆向是闭合形式 \(\frac{d x}{d t}=f(x,t)\)，其轨迹是弯曲的——曲率越大，离散积分需要越细的步长。
- Flow Matching 的回归目标是一个**常数速度场**；如果网络完美拟合，ODE 就是直线，理论上一步就能到（\(x_1 = x_0 + u\cdot 1\)）。
- 现实中网络只能近似，轨迹有轻微弯曲，所以用 5–10 步欧拉补偿。
- 一句话：**路径的直度决定了可以用多粗的步长。**

```mermaid
flowchart LR
  subgraph 训练
    X1[x1 专家动作块] --> XT["x_t = (1-t)x0 + t·x1"]
    X0[x0 ~ N(0,I)] --> XT
    T["t ~ U(0,1)"] --> XT
    XT --> V["v_θ(x_t, t, cond)"]
    TG["目标 u_t = x1 − x0"] --> L["MSE Loss"]
    V --> L
  end
  subgraph 推理
    N["x ~ N(0,I)"] --> E1["Euler: x ← x + v·dt<br/>t = 0 → 1，5–10 步"]
    E1 --> A[动作块 x1]
  end
```

*小结：四步是“定路径、定目标、拟合、积分”，再补一句“为什么直就能快”。*

---

### 四、关键概念讲透

这一节把流程匹配相关概念讲清，并给两组对比。

**Flow Matching**：通过学习一个时间相关的速度场，把简单分布（高斯）输运到数据分布。

**Conditional Flow Matching**：速度场以条件（观测、语言指令）为条件。

**Rectified Flow（线性插值流）**：路径选直线 \(x_t=(1-t)x_0+t x_1\)，目标速度 \(x_1-x_0\)。

**速度场 \(v_\theta\)**：网络预测的瞬时速度。

**欧拉法**：一阶数值积分，\(x_{t+\Delta t}=x_t+v(x_t,t)\Delta t\)。

**ODE**：常微分方程；采样即解 ODE。

**DDPM**：扩散模型，训练预测噪声，采样需要多步迭代去噪。

| 对比项 | DDPM | Flow Matching |
|---|---|---|
| 训练目标 | 预测噪声 \(\epsilon\) | 回归速度场 \(x_1-x_0\) |
| 采样 | 多步去噪（数十到上千） | 5–10 步欧拉 |
| 路径 | 弯曲 | 接近直线 |
| 推理速度 | 慢 | 快 |
| 数学形式 | SDE/DDIM ODE | ODE |

| 对比项 | 一步到位（1 步） | 5–10 步 |
|---|---|---|
| 假设 | 完美直线 | 允许轻微弯曲 |
| 精度 | 差 | 好 |
| 典型用途 | 蒸馏后的模型 | 标准训练模型 |

> 📌 **取决于**：具体需要几步取决于数据分布、网络容量与训练程度；论文里“5–10 步”是经验值。路径弯曲程度大时就得多走几步，或做 reflow 让它更直。

*小结：Flow Matching 改变的是“预测什么”和“路径形状”，所以采样能粗。*

---

### 五、举例走一遍

这一节用三个例子：正常、反例、边界。

**例 1（正常）：一个 2 维 toy 例子。**

- x1 = (1, 2)，x0 = (0, 0)（随机采样得到），t=0.5。
- x_t = (0.5, 1)，u_t = (1, 2)。
- 网络在 (0.5,1)、t=0.5 上预测，MSE 向 (1,2) 靠。
- 采样：x=(0,0)，10 步，每步 dt=0.1，一个完美模型走 10 次就是 (1,2)。

**例 2（反例）：DDPM 用 10 步会怎样。**

- DDPM 的去噪路径弯曲，10 步积分误差大，生成模糊/不准确。
- ❌ 少量步数下，DDPM 往往要配 DDIM/dpm-solver 才勉强可用。
- ✅ Flow Matching 天然学接近直线的速度场，5–10 步就行。

**例 3（边界）：网络没完全拟合时走 1 步。**

- 理论上 1 步 = \(x_0 + v_\theta(x_0,0)\cdot 1\)。
- 实际网络有误差，一次跳到头会偏；再走 1 步时也会在错误位置上继续。
- 多走几步（5–10）等于用更多次“局部修正”抵消误差，让结果更准。
- 边界在于：步数不能无限减；如果用了 reflow / distillation 让路径更直，步数可以继续压。

*小结：正常靠直线得速，反例说明 DDPM 不能照减步，边界说明“为什么 5–10 而不是 1”。*

---

### 六、代码

这一节给出核心两段。

```python
def compute_loss(self, cond, x1):
    B = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(B, 1, device=x1.device)        # [B,1] 给网络
    tv = t.unsqueeze(-1)                           # [B,1,1] 与 [B,T,D] 广播
    x_t = (1 - tv) * x0 + tv * x1                  # 直线插值
    u_t = x1 - x0                                  # 目标速度，与 t 无关
    v = self.predict_velocity(x_t, t, cond)        # 网络预测
    return F.mse_loss(v, u_t)
```

```python
@torch.no_grad()
def sample(self, cond, num_steps=10):
    B = cond.shape[0]
    x = torch.randn(B, self.chunk_size, self.act_dim)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((B, 1), i * dt)
        v = self.predict_velocity(x, t, cond)
        x = x + v * dt                             # 欧拉步
    return x
```

三段说明。

`t` 有两个形状：给网络的是 `[B,1]`，参与广播的是 `tv`。这是 PyTorch 里最常见的形状 bug 来源——直接拿 `[B,1]` 乘 `[B,T,D]` 会有广播问题（broadcast 到 `[B,B,...]` 或报错），显式 `unsqueeze(-1)` 最清楚。

`u_t = x1 - x0` 不依赖 t，所以不需要把 t 塞进目标；但网络必须知道 t，因为 `x_t` 在路径上的位置不同，速度场要预测的是“同一方向但不同位置”的对应关系——虽然目标与 t 无关，输入 `x_t` 本身已经隐含了 t 的信息，喂 t 给网络是让函数更“好学”的常见做法。

`sample` 里 `t` 从 0 到 `1-dt`，共 num_steps 步，最后一步到达 t≈1。注意 `i*dt` 是这类离散化里最简单的时间表；精度要求高时也可以做中点或 RK2。

*小结：代码核心就是“插值—差—MSE”和“起步—沿速度加—重复”。*

---

### 七、面试时怎么答

这一节给一个“路径-目标-采样-为什么”的答法。

> 🎯 **面试落点**：写出 \(x_t\) 与 \(u_t\)，说清 Euler 循环，解释“直路→粗步长”。

**答题骨架，五句话**

1. 定义路径：x0~N(0,I)，x1 为专家动作块，t~U(0,1)，\(x_t=(1-t)x_0+t x_1\)。
2. 目标速度：\(u_t = dx_t/dt = x_1 - x_0\)，与 t 无关的常数向量。
3. 训练：网络输入 (x_t, t, cond) 预测速度，MSE 回归 u_t。
4. 采样：从 x=x0 出发，欧拉积分 \(x\leftarrow x+v_\theta(x,t,cond)\Delta t\)，t 从 0 到 1，5–10 步。
5. 为什么快：DDPM 的去噪路径弯曲，步长要细；Flow Matching 的速度场在拟合好时对应直线，理论上一步可达，5–10 步是为了补偿近似误差。

一分钟口述参考：

“Flow Matching 的思路是直接学一个速度场。训练时先定义一条直线路径：采样标准高斯噪声 x0，取专家动作块 x1，采样 t 服从 0 到 1 的均匀分布，中间点 x_t 等于 1 减 t 乘 x0 加 t 乘 x1。这条直线对 t 求导，速度就是 x1 减 x0，而且和 t 无关。网络输入 x_t、t 和观测条件 cond，预测速度，loss 就是预测值和 x1 减 x0 的均方误差。采样时从高斯噪声开始，用欧拉法走 5 到 10 步，x 每次加上预测速度乘以 dt，dt 是 step 分之一，t 从 0 走到 1 就得到动作块。为什么比 DDPM 少？因为 DDPM 的逆向去噪是一条弯曲的轨迹，弯曲就得用很细的步长积分；Flow Matching 的回归目标对应的是近似直线的路径，完美拟合时走一步就能到终点，现实中网络有误差，所以用 5 到 10 步来补偿。这就是它在机器人高频控制里的价值。”

加分项：说 \(u_t\) 与 t 无关；说“步数取决于路径曲率”；说“完美时一步可达但仍要几步补偿近似”；说可以 reflow/蒸馏进一步减步。

听着不扎实的说法：说“Flow Matching 就是另一种扩散”；说“步数少是因为模型小”；讲不清目标是什么。

**追问 1：为什么 Flow Matching 的训练和 DDPM 不一样但都属于扩散家族？**

思路：它属于连续时间生成建模，可看作在概率流 ODE 框架下的一种特殊路径设计（线性插值）；DDPM 对应另一种前向过程（VP 等）。

**追问 2：既然目标是常数，为什么不直接用 x1−x0 回归而不用网络？**

思路：采样时不知道 x1；网络从 (x_t,t,cond) 预测速度，训练里用 x1−x0 提供监督。

**追问 3：有没有缺点？**

思路：条件强时可能过拟合/模式坍缩；速度场学不好时多步会漂；数据耦合不同使路径不一定直。

**追问 4：怎么让路径更直？**

思路：Rectified Flow 迭代重耦合（reflow）或者蒸馏，把训练好的多步模型压成更少步。

*小结：答好的标志是：写出路径与目标、说清 Euler、解释“直→粗步”。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：Flow Matching 是“扩散的加速版”。**

实际是：它训练目标不同（速度场而非噪声），理论框架是 ODE 输运。

**误区二：t 是时间步离散编号。**

实际是：t 是连续时间 \(\in[0,1]\)，采样里 K 步只是离散化。

**误区三：x_t 的插值权重应该对称。**

实际是 \((1-t)x_0+t x_1\) 就是对称线性；但要知道它在 t=0 是噪声，t=1 是数据。

**误区四：1 步就能采样。**

实际是：理论上的直线完美拟合才一步，实际网络误差需要 5–10 步。

*小结：四个误区都源于把“直”当成无条件成立，而它只是训练目标。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`01.2.01 生成式 AI 基础`（[KA-N-000043](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000043)）

**前置节点**

- `01.2.01 生成式 AI 基础`（[KA-N-000043](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000043)）：扩散模型与生成建模。
- `03.1.08 操作与灵巧交互`（[KA-N-000101](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000101)）：动作块与操作策略。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.2.01 生成式 AI 基础 | [KA-N-000043](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000043) | Flow Matching 与 DDPM 对比 |
| 03.1.10 视觉语言动作模型 | [KA-N-000103](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000103) | 动作块生成的策略形态 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | 欧拉积分与步长 |
| 03.1.08 操作与灵巧交互 | [KA-N-000101](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000101) | 高频控制对采样步数的要求 |

**相邻节点**

- `EMB-002` 模仿学习中的多模态动作平均：Flow Matching 解决双峰分布的背景。
- `01.2.12 世界模型`（[KA-N-000054](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000054)）：生成式建模在机器人里的另一处应用。

**相关题**

- [`EMB-001`](<../EMB/EMB-001_VLA 模型中的 Action Chunking 与快慢系统架构权衡.md>) Action Chunking 与快慢系统：动作块为什么要分块生成。
- [`EMB-002`](<../EMB/EMB-002_模仿学习的多模态动作平均陷阱与误差累积破局.md>) 扩散 / 流匹配与 CVAE 对比：为什么选生成式策略。
- [`COD-005`](<../COD/COD-005_RoPE PyTorch 实现与 YaRN 长文本外推原理.md>) RoPE：同样是“手撕 + 原理”的题。
