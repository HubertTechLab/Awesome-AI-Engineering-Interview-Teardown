---
id: "COD-002"
title: "手写 DPO Loss 并扩展支持 Preference Ties（平局样本）"
companies: ["OpenAI"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-002｜手写 DPO Loss 并扩展支持 Preference Ties（平局样本）

`OpenAI`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

OpenAI Research Scientist / ML Engineer 编码面（2026 高频）。

**情境、约束与附加信息**

标准 DPO 假设每一对偏好数据都存在严格的胜负关系（$y_w \succ y_l$）。但在真实人类标注中，大量样本是“旗鼓相当（Tie）”的。直接丢弃平局数据会浪费大量高质量标注信号。

**具体题目**

1. 用 PyTorch 实现标准 DPO Loss（输入为策略模型与参考模型在 $y_w, y_l$ 上的 log-probabilities）。
2. 如何扩展该公式以优雅地支持平局样本（Tie），并避免数值溢出？

**参考答案**

* **数学推导与扩展（Davidson / Rao-Kupper 思想或软标签交叉熵视角）**：
    标准 DPO 本质上是在隐式奖励差 $\Delta = \beta \left[ (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l)) \right]$ 上做二元交叉熵（标签 $t = 1$）。
    当引入平局样本时，最优雅且无额外超参的扩展是**广义软标签 DPO（Soft-Label DPO）**：
    * 严格胜出（$y_w \succ y_l$）：目标概率 $t = 1.0$
    * 平局（$y_w \approx y_l$）：目标概率 $t = 0.5$（此时最优解推动 $\Delta \to 0$，即两个优质回答获得同等隐式奖励，起到强正则化作用，防止模型过度拉大微小差异的 Margin）。
    * 对应的通用损失函数（等价于 `BCEWithLogitsLoss`，天然数值稳定）：
      $$\mathcal{L} = -\left[ t \log \sigma(\Delta) + (1 - t) \log \sigma(-\Delta) \right]$$

```python
import torch
import torch.nn.functional as F

def dpo_loss_with_ties(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    is_tie: torch.Tensor,  # bool tensor: True 表示平局样本
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    所有 logps 形状均为 [B]，表示整条回复的 token log-prob 之和（或均值）。
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    # 胜出样本目标为 1 - eps，平局样本目标为 0.5
    targets = torch.where(
        is_tie,
        torch.full_like(logits, 0.5),
        torch.full_like(logits, 1.0 - label_smoothing),
    )

    # 使用 logsigmoid 保证数值稳定性，避免 exp 溢出
    loss = -(
        targets * F.logsigmoid(logits)
        + (1.0 - targets) * F.logsigmoid(-logits)
    )
    return loss.mean()
```
  * **进阶追问应对**：如果面试官追问“如果两个平局回答都**很差**（Double-Bad Tie）怎么办？”，需指出：纯相对损失（$\Delta \to 0$）无法区分“都很棒”和“都很烂”，此时应引入类似 **KTO** 或 **NLL 负样本惩罚项**，结合绝对质量标签对双差样本施加整体概率压低。

---

## 解析

读者基础：知道 DPO 的公式长什么样，知道 Bradley-Terry 模型，没自己写过带平局样本的损失函数。

### 一、这题在问什么

标准 DPO 假设每一对偏好数据都有严格胜负（\(y_w \succ y_l\)）。但真实人类标注里大量样本是“旗鼓相当”的。直接丢平局会浪费高质量标注。

两问：用 PyTorch 实现标准 DPO Loss（输入是策略模型与参考模型在 \(y_w, y_l\) 上的 log-probabilities）；怎么扩展这个公式优雅地支持平局样本（Tie），并避免数值溢出。

它真正想问的是：<mark>DPO 的损失函数本质上是什么</mark>——很多人背公式背不出它其实是“在隐式奖励差上做二元交叉熵”。

> 💡 **一句话看懂**：DPO 拿“策略和参考的 log-ratio 之差”当 logit，做二分类；平局就是把标签从 1 改成 0.5。

这题考“理解公式的骨架”，不只是抄代码。理解了 BCE 视角，扩展平局就一行。

*小结：答案是一行代码 + 一个视角——把 DPO 看成 BCE，Tie 就是软标签 0.5。*

---

### 二、先看一个场景

这一节用标注员的日常说明为什么平局很常见。

让标注员看两个回答，问“哪个更好”。有些对张飞打岳飞：一个更长但空泛，一个更短但具体。标注员在心里犹豫：“俩各有各的好，差不多吧。” 这时候系统要他选，他只有两个按钮。

如果平台强迫选，就制造出虚假的强弱信号；如果标“平”，很多团队又把它当脏数据丢掉。可这些“差不多”恰恰是训练里最有价值的信息之一：**它告诉模型“这两者不该拉开太大差距”**。

反过来，如果只用胜样本训练，模型会学会“把那些微小差别放大”——本来两个都不错的回答，被硬拉出一个很大的 margin，结果是过拟合标注噪声。

*小结：平局样本提供的不是“谁胜”的信息，而是“别硬分胜负”的约束。*

---

### 三、一步步推出方案

这一节从 DPO 的标准形式推到平局扩展，再到数值稳定。

**第 1 步 · 现在怎么做：从人类偏好到 Bradley-Terry 概率。**

BT 模型说：两个回答的偏好概率由隐式奖励差 \(\Delta\) 决定：\(P(y_w \succ y_l) = \sigma(\Delta)\)。DPO 把隐式奖励设为 \(\beta\) 乘“策略与参考的 log-ratio 之差”：

\[
\Delta = \beta\left[(\log\pi_\theta(y_w)-\log\pi_{\text{ref}}(y_w))-(\log\pi_\theta(y_l)-\log\pi_{\text{ref}}(y_l))\right]
\]

哪里会出问题：公式一长就容易记混符号、丢 beta。

所以要加：记住它的骨架——**在 \(\Delta\) 上做二元交叉熵，标签 \(t=1\)**：

\[
\mathcal{L} = -[t\log\sigma(\Delta)+(1-t)\log\sigma(-\Delta)]
\]

---

**第 2 步 · 现在怎么做：实现标准 DPO（t=1）。**

按内容实现：`pi_logratios = policy_chosen - policy_rejected`，`ref_logratios = ref_chosen - ref_rejected`，`logits = beta * (pi_logratios - ref_logratios)`，loss 就是 `-F.logsigmoid(logits)`。

哪里会出问题：直接写 `-log(sigmoid(logits))` 或 `-log(1 + e^{-logits})` 在 logits 为很大的负数时会溢出（`exp` 上溢成 inf，然后 log 或除法得 NaN）。

所以要加：**用 `F.logsigmoid` 系列**。`logsigmoid(x) = -log(1+e^{-x})` 内部有稳定实现，不会溢出。

---

**第 3 步 · 现在怎么做：遇到平局样本。**

哪里会出问题：t=1 强行要求拉大 \(\Delta\)，会把平局强行拉出一个大 margin。

所以要加：**软标签**。严格胜出 \(t=1.0\)；平局 \(t=0.5\)。当 \(t=0.5\) 时，最优解推动 \(\Delta \to 0\)——两个优质回答获得同等隐式奖励，起正则作用，防模型过度拉大微小差异的间距。这就是广义软标签 DPO（Soft-Label DPO），等价于 BCEWithLogits，天然数值稳定。

---

**第 4 步 · 现在怎么做：统一实现。**

用 `torch.where(is_tie, 0.5, 1.0 - label_smoothing)` 生成目标 \(t\)，然后算：

\[
\text{loss} = -(t \log\sigma(\Delta) + (1-t)\log\sigma(-\Delta))
\]

即 `-(t * F.logsigmoid(logits) + (1-t) * F.logsigmoid(-logits))`。

这一步还顺带支持了 `label_smoothing`：把胜出目标从 1 改成 \(1-\varepsilon\)，与平局样本的 0.5 之间只是数值不同，公式完全一样。

```mermaid
flowchart LR
  A[policy_chosen / policy_rejected<br/>ref_chosen / ref_rejected] --> B[pi_logratio<br/>ref_logratio]
  B --> C[Δ = β·(pi_logratio - ref_logratio)]
  T[is_tie] --> TG["targets = where(is_tie, 0.5, 1-ε)"]
  C --> L["loss = -(t·logsigmoid(Δ)<br/>+ (1-t)·logsigmoid(-Δ))"]
  TG --> L
  L --> M[.mean()]
```

*小结：三步走——BT→BCE 视角、logsigmoid 保数值、软标签救平局。*

---

### 四、关键概念讲透

这一节把偏好优化里的几个核心概念讲清，并给两组对比。

**DPO（Direct Preference Optimization）**：不训练显式奖励模型，直接用偏好对优化策略，其损失等价于在隐式奖励差上做二分类。

**隐式奖励差 \(\Delta\)**：\(\beta\) 乘“策略相对参考模型在两回答上的 log-ratio 之差”。

**参考模型（Reference）**：通常是 SFT 模型，用来锚住策略，防止跑偏。

**β（beta）**：控制与参考模型偏离强度的系数；越大越保守。

**Bradley-Terry 模型**：用 \(\sigma(\Delta)\) 表示“\(y_w\) 胜 \(y_l\)”的概率。

**软标签交叉熵**：目标 \(t\) 取 0.5 等非 0/1 值时，同时为两边提供梯度。

**Double-Bad Tie**：两个回答都很差却被标为平局——纯相对损失分不清“都很好”和“都很烂”。

| 对比项 | 硬标签 DPO（t=1） | 软标签（平局 t=0.5） |
|---|---|---|
| 目标 | 拉大 \(\Delta\) | \(\Delta \to 0\) |
| 对微小差别 | 可能过拟合噪声 | 起正则、防拉大 margin |
| 数据利用 | 丢平局 | 用上平局 |

| 对比项 | 直接 log(sigmoid) | F.logsigmoid |
|---|---|---|
| 大负 logit | 溢出成 0 再 log → -inf/NaN | 稳定返回负值 |
| 实现 | 易错 | 一行 |

> ⚠️ **这里会翻车**：平局用软标签时不能把 \(t\) 理解成“随机的胜率”；它的正确含义是“两种结果在标签粒度上一半概率正确”。此外纯相对损失对 Double-Bad Tie 无能为力——需要 KTO 或 NLL 惩罚项来压绝对质量。

*小结：DPO 是 BCE 的换皮；Tie 是软标签；数值稳定靠 logsigmoid。*

---

### 五、举例走一遍

这一节用三个例子：正常、一个小反例、Double-Bad 边界。

**例 1（正常）：一对明确胜负样本。**

- 输入：\(\Delta = 2.0\)，\(t=1\)；loss = \(-\log\sigma(2.0) = -(-0.127) = 0.127\)，很小，说明模型已经倾向 chosen。
- 梯度：把 \(\Delta\) 继续推大，但边际递减。

**例 2（反例）：平局样本被强行设成 t=1。**

- \(\Delta\) 初始 0.2，若 \(t=1\)，loss = \(-\log\sigma(0.2)\approx0.598\)。
- 梯度继续把 \(t=1\) 朝大推，把 \(\Delta\) 拉到 3、4——这两个回答的 “微小差别” 被放大了。
- ❌ 结果是模型学会强行放大微小差异，过拟合标注噪声。
- ✅ 设 \(t=0.5\)：loss = \(0.5\log\sigma(0.2)+0.5\log\sigma(-0.2)\)，梯度会把 \(\Delta\) 拉回 0。

**例 3（边界）：两个平局回答都很差。**

- Double-Bad Tie：模型在两边都给了很低的概率（但相对差值 \(\Delta\approx0\)）。
- 软标签 DPO 只让 \(\Delta\to0\)，不会压低两边的绝对概率——它会觉得“这两都行”。
- 边界在于：纯相对损失不能区分“都很好”与“都很烂”；要结合 KTO 或 NLL 负惩罚项来压总体质量。

*小结：正常样本最直接，反例说明 t=0.5 的纠偏，边界说明相对损失的盲区。*

---

### 六、代码

这一节给出经过数值稳定处理的实现，并说它好在哪。

```python
def dpo_loss_with_ties(pi_c, pi_r, ref_c, ref_r, is_tie, beta=0.1, eps=0.0):
    # 1) 隐式奖励差：策略 log-ratio - 参考 log-ratio，乘 β
    delta = beta * ((pi_c - pi_r) - (ref_c - ref_r))

    # 2) 目标：平局 0.5，胜出 1-eps（eps 即 label smoothing）
    t = torch.where(is_tie, torch.full_like(delta, 0.5),
                    torch.full_like(delta, 1.0 - eps))

    # 3) 用 logsigmoid 而非 log(sigmoid)：大负数不溢出
    loss = -(t * F.logsigmoid(delta) + (1 - t) * F.logsigmoid(-delta))
    return loss.mean()
```

三段说明。

第一段：`delta` 就是那个“隐式奖励差”。注意两个 log-ratio 相减后乘 \(\beta\)，而不是乘完再各自相减——数学上等价，但这样写更清楚。

第二段：`torch.where` 把平局和胜出统一到一个目标张量里。`eps` 的作用是把标签从 1 拉向 0.5 一点，防过拟合噪声；`0.5` 是把平局表达成“两边各一半”。

第三段：`F.logsigmoid` 是数值稳定的关键。如果写成 `torch.log(torch.sigmoid(delta))`，当 delta = -100 时 sigmoid 是 0，log 得 -inf；而 logsigmoid 直接给出 -100。

*小结：三行代码对应三个需求——隐式奖励差、软标签、数值稳定。*

---

### 七、面试时怎么答

这一节给一个“BCE 视角 + 软标签 + logsigmoid”的答法。

> 🎯 **面试落点**：先说“DPO 是隐式奖励差上的二元交叉熵”，再给公式和 tie 扩展，最后补 Double-Bad 边界。

**答题骨架，五句话**

1. 隐式奖励差 \(\Delta = \beta[(\log\pi_\theta(y_w)-\log\pi_{\text{ref}}(y_w))-(\log\pi_\theta(y_l)-\log\pi_{\text{ref}}(y_l))]\)。
2. 标准 DPO 就是在 \(\Delta\) 上做 BCE，标签 \(t=1\)；等价于 `-F.logsigmoid(delta)`。
3. 平局扩展（Soft-Label DPO）：把 \(t\) 从 1 改成 0.5，最优解推动 \(\Delta\to0\)，两回答获同等隐式奖励，起强正则作用。
4. 数值稳定：用 `F.logsigmoid(delta)` 和 `F.logsigmoid(-delta)`，不用 `log(sigmoid())`；可选加 label smoothing 把 t 设为 1-eps。
5. 边界：纯相对损失分不清“都很爽”和“都很烂”；Double-Bad Tie 需要 KTO 或 NLL 负惩罚项压低绝对概率。

一分钟口述参考：

“DPO 本质是在隐式奖励差上做二元交叉熵。先算两个 log-ratio：策略模型的 chosen 减 rejected，参考模型的 chosen 减 rejected，两者相减再乘 beta，得到 delta。标准 DPO 的标签是 1，loss 就是负的 logsigmoid(delta)。为什么要用 logsigmoid 而不是 log sigmoid？因为 delta 很小很负的时候 sigmoid 会变 0，log 就成负无穷了，logsigmoid 有数值稳定实现。再扩展平局样本：把标签从 1 换成 0.5，通用形式是 loss 等于负的 t 乘 logsigmoid(delta) 加一减 t 乘 logsigmoid 负 delta。当 t 等于 0.5 时梯度会推着 delta 趋近 0，也就是两个回答获得同样的隐式奖励，起到正则作用，防止模型把本来差不多的两个回答硬拉出很大的 margin。实现里用 torch.where 按 is_tie 生成目标张量，胜出是 1，平局 0.5；还可以加 label smoothing，把胜出从 1 改成 1 减 eps。最后有个边界：这种相对损失分不清'两个都很好'和'两个都很差'，遇到 Double-Bad Tie 需要 KTO 或者 NLL 负惩罚项去压低绝对概率。”

加分项：说“DPO = BCE 换皮”；说“t=0.5 是最优解 Delta 趋零”；说“logsigmoid 稳定”；主动提 Double-Bad Tie 和 KTO。

听着不扎实的说法：说“丢平局就行”；说“平局样本标签取 0”；只背公式不讲它等价于 BCE。

**追问 1：为什么 t=0.5 的梯度会推 Δ 向 0？**

思路：BCE 的梯度是 \(\sigma(\Delta)-t\)。t=0.5 时，\(\Delta>0\) 梯度为正把 Δ 往下推，\(\Delta<0\) 时梯度为负把 Δ 往上推，平衡点在 Δ=0。

**追问 2：beta 起什么作用？**

思路：控制策略相对参考模型的偏离；越大越保守。它出现在 Δ 的缩放里，直接影响梯度的强弱。

**追问 3：能不能把平局处理成“两条单独的胜出样本”？**

思路：可理解为两边各自被偏好一次，与软标签效果接近但需要构造额外样本与权重，不如 soft-label 干净且等价。

**追问 4：DPO 和 PPO（RLHF）区别？**

思路：DPO 不需要显式奖励模型和在线采样，直接用偏好对做监督式损失，训练简单；PPO 需奖励模型 + 采样，昂贵但灵活。DPO 的短板是学的是相对偏好，绝对质量约束弱。

*小结：答好的标志是：能点出 BCE 本质、能推导 t=0.5 的平衡点、能说边界。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：平局样本没信息量，直接丢。**

实际是：它提供“别硬分胜负”的正则信号，丢弃等于浪费高质量标注。

**误区二：Tie 的标签应该设成 0。**

实际是：0 等于“\(y_w\) 必输”，方向反了；0.5 才是“各一半”。

**误区三：DPO 是另一个新公式不是 BCE。**

实际是：它就是隐式奖励差上的 BCE，理解这点才能扩展。

**误区四：Tie 也能解决“两个都差”。**

实际是：相对损失只约束差值，不约束绝对水平；Double-Bad 要另加损失。

*小结：四个误区分别对应丢数据、写错标签、没懂本质、忽略盲区。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`02.1.07 偏好优化`（[KA-N-000065](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000065)）

**前置节点**

- `00.04 机器学习基础`（[KA-N-000012](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000012)）：交叉熵与概率模型。
- `00.02 优化`（[KA-N-000010](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000010)）：梯度与最优点。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.1.07 偏好优化 | [KA-N-000065](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000065) | DPO 公式、软标签 Tie 扩展 |
| 02.1.10 对齐与安全训练 | [KA-N-000068](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000068) | 偏好数据的质量与噪声 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | logsigmoid 的数值稳定 |

**相邻节点**

- `02.1.08 大模型强化学习`（[KA-N-000066](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000066)）：DPO 与 PPO 的关系。
- `02.1.06 监督微调`（[KA-N-000064](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000064)）：参考模型来自 SFT。

**相关题**

- `PFT` 组偏好优化题：DPO 的变体与失败模式。
- [`COD-009`](<../COD/COD-009_纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播.md>) RMSNorm+SwiGLU：另一道手撕实现。
- `EVL` 组评测题：偏好数据的标注噪声处理。
