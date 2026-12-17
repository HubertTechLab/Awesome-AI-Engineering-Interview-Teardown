---
id: "COD-013"
title: "手撕代码——支持高斯不确定性传播的 Kalman Filter（卡尔曼滤波器）核心实现"
companies: ["特斯拉", "Figure AI"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-013｜手撕代码——支持高斯不确定性传播的 Kalman Filter（卡尔曼滤波器）核心实现

`特斯拉`　`Figure AI`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

Tesla / Figure AI / Waymo 机器人状态估计与传感器融合编程面（2026 年经典必考）。

**情境、约束与附加信息**

机器人在二维平面移动，状态向量为 $x = [p_x, p_y, v_x, v_y]^T$（位置与速度）。高频运动学里程计每 $\Delta t$ 秒做一次状态预测，但存在过程噪声；低频视觉/GPS 传感器偶尔给出带噪声的位置观测 $z = [z_x, z_y]^T$。面试官要求手写标准线性卡尔曼滤波器的 **`predict`（预测步）** 与 **`update`（观测更新步）**，并重点考察协方差矩阵对称正定性维护（Joseph Form）。

**具体题目**

用纯 NumPy 实现 `KalmanFilter2D`，并解释为什么在工程实践中更新协方差时常采用 **Joseph Form** $P = (I - KH)P(I - KH)^T + K R K^T$ 而不是教科书上的简写 $P = (I - KH)P$。

**参考答案**

* **Joseph Form 数值稳定性原理**：教科书公式 $P = (I - KH)P$ 在浮点舍入误差下，经过成千上万次迭代容易破坏 $P$ 的对称性，甚至导致特征值出现微小负数（失去半正定性），进而引发后续 Cholesky 分解或矩阵求逆崩溃；而 **Joseph Form** 由两个对称半正定矩阵相加构成，从代数结构上严格保证了 $P$ 在任意浮点误差下始终保持**对称且半正定**！

```python
import numpy as np

class KalmanFilter2D:
    def __init__(self, dt: float, process_noise_std: float, meas_noise_std: float):
        self.dt = dt
        # 状态向量 x = [px, py, vx, vy]^T
        self.x = np.zeros((4, 1), dtype=np.float64)
        # 初始状态协方差矩阵 P
        self.P = np.eye(4, dtype=np.float64) * 10.0

        # 状态转移矩阵 F (恒速模型)
        self.F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # 过程噪声协方差 Q (离散白噪声加速度模型)
        q = process_noise_std ** 2
        dt2, dt3, dt4 = dt**2, dt**3, dt**4
        self.Q = q * np.array([
            [dt4/4, 0.0,   dt3/2, 0.0  ],
            [0.0,   dt4/4, 0.0,   dt3/2],
            [dt3/2, 0.0,   dt2,   0.0  ],
            [0.0,   dt3/2, 0.0,   dt2  ],
        ], dtype=np.float64)

        # 观测矩阵 H (仅观测位置 px, py)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

        # 观测噪声协方差 R
        r = meas_noise_std ** 2
        self.R = np.eye(2, dtype=np.float64) * r
        self._I = np.eye(4, dtype=np.float64)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """
        z: 观测位置 [2, 1] 或 [2,]
        """
        z = z.reshape(2, 1)
        # 1. 计算新息（Innovation / 残差）及其协方差 S
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R

        # 2. 计算最优卡尔曼增益 K = P H^T S^-1 (用 solve 替代显式求逆更稳)
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T

        # 3. 更新后验状态估计
        self.x = self.x + K @ y

        # 4. 使用 Joseph Form 更新协方差，保证长期运行对称正定不发散
        I_KH = self._I - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy()
```

---

## 解析

读者基础：学过概率论里的高斯分布和协方差，知道“卡尔曼滤波 = 预测 + 更新”。但说不清联合协方差为什么这样算，也没见过 Joseph Form 的写法。

### 一、这题在问什么

机器人在二维平面移动，状态 \(x=[p_x,p_y,v_x,v_y]^T\)。高频里程计每 \(\Delta t\) 秒预测一次，带过程噪声；低频视觉/GPS 偶尔给带噪声的位置 \(z=[z_x,z_y]^T\)。

题面要求用 NumPy 写 `KalmanFilter2D` 的 `predict` 和 `update`，并解释：为什么工程上常用 **Joseph Form** \(P=(I-KH)P(I-KH)^T+KRK^T\)，而不是教科书的 \(P=(I-KH)P\)。

说穿了，<mark>卡尔曼滤波是把“带噪的预测”和“带噪的观测”按各自不确定度加权融合</mark>。Joseph Form 要回答的是：公式在纸上等价，为什么代码里非得这么写。

> 💡 **一句话看懂**：预测步让协方差变大（更不确定），更新步用观测把不确定度压小；Joseph Form 是为了让协方差矩阵在成千上万次迭代后仍保持对称半正定。

面试官想看你能否把矩阵公式和工程数值问题连起来。

*小结：两个循环体（predict/update），一个数值稳定性问题。*

---

### 二、先看一个场景

这一节用“轮子打滑”说明为什么需要融合。

一辆清洁机器人沿走廊直行。轮式编码器每秒积分一次速度和朝向，短时间很准，但地面打滑就会累积误差——这是**过程噪声**。视觉传感器偶尔（比如每 0.5 秒）给一次绝对位置，但本身有噪声——这是**观测噪声**。

只信编码器：一分钟后位置漂了半米。只信视觉：噪声大、抖动明显、还偶尔丢帧。

融合的正确姿势：按“谁更不确定”分权重。编码器刚预测完，位置不确定度小，就多信预测；时间拉长，预测不确定度变大，视觉一来就能大幅纠正。卡尔曼滤波正是让这个权重随时间自动变化。

*小结：预测越久越不确定、观测相对更可信时，滤波器就多信观测——这是它的核心行为。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：状态预测。**

`x = F @ x`，`P = F @ P @ F.T + Q`。F 是恒速模型：位置 += 速度 × dt。Q 由白噪声加速度模型给出，含 `dt^4/4, dt^3/2, dt^2` 这些项。

哪里会出问题：只给 x，不给不确定性——不知道这次预测可信度多少。所以要把 P 一并推。

Q 为什么要 `dt^4/4` 这种项？假设每步有未知加速度 a（方差 q），那么位移误差 \(\frac12 a\, dt^2\)，方差 \(q\,dt^4/4\)；速度误差 \(a\, dt\)，方差 \(q\,dt^2\)；两者协方差 \(q\,dt^3/2\)。所以 P 的每个块都是这样推出来的。

---

**第 2 步 · 现在怎么做：算“预测的观测”与残差。**

`y = z - H @ x`（新息/残差）；`S = H P H^T + R`（残差的协方差）。

哪里会出问题：直接拿残差改多少？改多了噪声大、改少了跟不上。我们的融合矩阵（增益）要依据双方不确定度。

所以要算：`K = P H^T S^-1`。它把“残差的每个单位”映射成“状态要改多少”。

---

**第 3 步 · 现在怎么做：更新状态与协方差。**

`x = x + K y`；`P = (I - K H) P`。

哪里会出问题：这个简写公式在浮点下会破坏 P 的对称性，特征值可能出现负数，之后 Cholesky 分解失败、滤波发散。

所以改写成 Joseph Form：`P = (I-KH) P (I-KH)^T + K R K^T`。它由两个对称半正定矩阵相加构成，代数上与简写等价（当 K 取最优时），数值上稳定得多。

```mermaid
flowchart LR
  A["先验 x, P"] --> B["predict: x←Fx<br/>P←FPFᵀ+Q"]
  B --> C["新息 y = z − Hx<br/>S = HPHᵀ+R"]
  C --> D["增益 K = PHᵀS⁻¹"]
  D --> E["x ← x + Ky"]
  E --> F["P ← (I−KH)P(I−KH)ᵀ + KRKᵀ<br/>(Joseph Form)"]
  F --> G["后验 x, P"]
```

*小结：predict 涨不确定度、update 缩不确定度；Joseph 只是把 update 中的协方差算式写得数值上更安全。*

---

### 四、关键概念讲透

这一节讲清六个概念。

**状态向量**：描述系统至少需要的那组量，这里是位置和速度共 4 个。

**协方差矩阵 P**：每个状态量的方差与两两协方差，对角越大越不确定，非对角表示相关。

**过程噪声 Q**：对“运动模型不完美、有未知加速度”的建模。

**观测矩阵 H**：把状态投影到观测空间。这里 H 只取位置两行。

**新息（残差）y**：观测与预测观测之差，是滤波器“纠正”的唯一来源。

**卡尔曼增益 K**：决定新息被信多少比例。

**对称半正定**：P 的特征值 ≥0，任何方向的方差 = u^T P u ≥0。

| 写法 | 表达式 | 对称性 | 半正定 |
|---|---|---|---|
| 简写 | \((I-KH)P\) | 浮点下可能不对称 | 可能出现负特征值 |
| Joseph | \((I-KH)P(I-KH)^T + KRK^T\) | 形式上对称 | 两个 PSD 矩阵之和，严格 PSD |

| 对比项 | 过程噪声 Q | 观测噪声 R |
|---|---|---|
| 作用对象 | 运动模型 | 传感器读数 |
| 进入公式的位置 | predict | update 的 S 与 Joseph |
| 影响 | 预测不确定度 | 新息可信度 |

> ⚠️ **这里会翻车**：一次两次迭代差异看不出来，长跑才暴露。工程上要么 Joseph，要么每步 `P=(P+P.T)/2` 并做特征值检查——后者治标不治本。

*小结：P 的“几何含义”是每个方向的不确定椭球；Joseph 保证椭球始终合法。*

---

### 五、举例走一遍

这一节用三个例子：正常、无 Joseph 的反例、初始化边界。

**例 1（正常）：一次预测 + 一次更新，看 P 怎么变。**

取代码里的初值 \(P=10I\)、\(dt=0.1\)、过程噪声标准差 0.5（\(q=0.25\)）、观测噪声标准差 0.2（\(R=0.04I\)）：

- 预测：位置方差从 10 变成 \(10 + dt^2\times 10 + q\,dt^4/4 = 10.10000625\)——注意是**速度方差乘以 \(dt^2\)**（0.01）传到位置，而速度方差本身还是约 10（还加了 \(q\,dt^2=0.0025\)）。
- 更新：\(S = P_{pos} + R = 10.10000625 + 0.04 = 10.14000625\)，\(K = P_{pos}/S \approx 0.996\)。
- 因为预测位置的不确定度（10.10）远大于观测（0.04），滤波器几乎全听观测：更新后位置方差变成 \((1-K)P_{pos}\approx 0.0398\)。
- 反过来，若预测位置方差很小（比如 0.01）、观测方差 0.04，则 \(K\approx 0.2\)，更信预测。这就是“按不确定度加权”的定量含义。

**例 2（反例）：没有 Joseph 的长期漂移。**

- 循环 10 万步，每步 `P = (I-KH)P`，FP32。
- 因为乘法舍入，非对角元素不对称（P[0,2] 与 P[2,0] 差一点点）。
- 再过几万步，某个特征值降到 −1e-9，Cholesky 或 `np.linalg.inv` 直接报错或输出离谱 K。
- ❌ 整条轨迹位置发散。
- ✅ Joseph Form：\(A P A^T\) 结构天然对称，加上的 \(KRK^T\) 也是 PSD，特征值不会掉到负。

**例 3（边界）：K 用 solve 而不是 inv。**

- 代码用 `np.linalg.solve(S.T, (P H^T).T).T` 等价于 \(PH^TS^{-1}\)。
- S 是对称矩阵，solve 比显式 inv 稳定；另外当某些步的观测缺失时，直接不调用 update，也等价于 K=0。

*小结：随机抽取三个点——增益行为、数值崩坏、求逆方式——都指向“稳定性”。*

---

### 六、代码

```python
# 预测步
def predict(self):
    self.x = self.F @ self.x
    self.P = self.F @ self.P @ self.F.T + self.Q
    return self.x.copy()

# 更新步
def update(self, z):
    z = z.reshape(2, 1)
    y = z - self.H @ self.x
    S = self.H @ self.P @ self.H.T + self.R
    K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T   # K = P H^T S^{-1}
    self.x = self.x + K @ y
    I_KH = self.I - K @ self.H
    self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T   # Joseph Form
    return self.x.copy()
```

解释两段。

预测段第一行把状态推一行，第二行把不确定度按 F 传播并加上 Q。

更新段先算残差 y 与它的协方差 S。K 的写法用 `solve` 而非 `inv` 省掉一次显式求逆；`S.T` 的转置只是把右侧项摆到正确形状。x 加 K y 是后验；P 用 Joseph 形式避免前文所述的不对称。

*小结：这几行每行都对应上节的一条“为什么”。*

---

### 七、面试时怎么答

这一节给一个“两行公式 + Joseph 动机”的答法。

> 🎯 **面试落点**：能说出 Q 的三块来源（\(\tfrac12 a\,dt^2\)、\(a\,dt\)、两者协方差）；能说出 \(APA^T\) 与 \(KRK^T\) 各自为什么是对称半正定的。

**答题骨架，五句话**

1. `predict`：x=FX；P=FPFᵀ+Q，Q 用白噪声加速度模型。
2. `update`：y=z−Hx；S=HPHᵀ+R；K=PHᵀS⁻¹；x=x+Ky。
3. P：Joseph Form 写。
4. 为什么：一次两次没差，长跑浮点误差会破坏对称性，特征值变负，导致 Cholesky 或求逆失败。
5. 另外两点加分：K 用 solve 不用 inv；缺失观测跳过 update。

一分钟口述：

“预测步就两行：状态 Fx 乘以，协方差 FPF 转置加 Q。Q 是按白噪声加速度建模的：每时刻有个未知加速度 a，方差 q，那么位移误差是二分之一 a dt 平方，方差是 q dt 四次方除以 4；速度误差是 a dt，方差 q dt 平方；两者协方差是 q dt 三次方除以 2。所以 Q 的块是 dt⁴/4、dt³/2、dt²。更新步先算残差 y 等于 z 减 Hx，残差协方差 S 等于 HPH 转置加 R，增益 K 等于 P H 转置 S 逆——实现上用 solve 不用 inv。然后 x 加 K y。协方差不用教科书的 I 减 KH 乘 P，而用 Joseph Form：A P A 转置加 K R K 转置，A 是 I 减 KH。因为前者在浮点舍入下会失去对称性、甚至特征值出现负数，后面积累下去 Cholesky 或求逆就直接炸了；Joseph 是两个对称半正定矩阵相加，永远保持对称半正定。”

加分项：提到“若用简写，可以事后 P=(P+Pᵀ)/2，但治标”；提到 S 对称，只需一次分解；提到 d²H 维度是 2×4。

听着不扎实的说法：只背公式说不出 Q 的来历；不会用 `solve`；说“Joseph 更准”（其实是一次迭代代数上等价，差在数值稳定）。

**追问 1：过程噪声 q 怎么定？**

思路：取决于系统执行器精度和建模误差，是可调超参，常通过实验（调残差协方差一致性 NIS）来校。

**追问 2：如果我有一个带偏差的传感器怎么办？**

思路：把偏差作为状态向量的一部分扩维，或者做偏差估计/零偏校准。

**追问 3：EKF 和线性 KF 的区别？**

思路：非线性时用雅可比矩阵做局部线性化，F、H 换成各自雅可比；协方差更新形式不变。

**追问 4：为什么更新用求解而不是直接算逆？**

思路：inv 精度差、慢；solve 解线性方程更稳定。S 通常条件数尚可；还可用 Cholesky。

*小结：好答案的标志是把“Q 的物理来源”和“Joseph 的代数结构”都讲得具体。*

---

### 八、常见误区

**误区一：Joseph Form 算出来的 P 与 P=(I−KH)P 不一样。**

实际是：当 K 是最优增益时两者每步代数等价；差别只在舍入。

**误区二：协方差矩阵的对角线就够了，不用看非对角。**

实际是：位置和速度的误差是相关的（速度误差会随时间转成位置误差），非对角项必须保存；Q 里的 \(dt^3/2\) 正是这对相关性的来源。

**误区三：只用残差 y 去更新 x，不用协方差。**

实际是：没有 P、Q、R 就没有最优增益，无法按信赖度分配权重。

**误区四：Q 可以随便填小常数。**

实际是：Q 要匹配运动模型的不确定度；太大会过度信任观测、噪声大，太小会滤波滞后、发散。

*小结：四个误区的共同点是把“数值细节”当“花架子”。*

---

### 九、知识索引

**所属位置**：Track `手撕·算法与实现`；Module `03.1.05 定位与建图`（[KA-N-000098](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000098)）/ `03.1.04 传感器融合`（[KA-N-000097](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000097)）。

**前置节点**：`00.01 数学与统计`（[KA-N-000009](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000009)）；`00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 03.1.04 传感器融合 | [KA-N-000097](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000097) | 预测+观测的融合 |
| 03.1.05 定位与建图 | [KA-N-000098](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000098) | 状态估计 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | Joseph Form 的数值稳定性 |

**相邻节点**：`03.1.07 机器人控制`（[KA-N-000100](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000100)）；`03.1.03 机器人感知`（[KA-N-000096](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000096)）。

**相关题**：[`EMB-009`](<../EMB/EMB-009_机器人多传感器硬件时间戳对齐与无锁环形队列.md>) SPSC 与时序对齐；[`EMB-007`](<../EMB/EMB-007_3D 占据栅格网络与室内动态长尾避障规划.md>) 3D 语义占据栅格。
