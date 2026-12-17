---
id: "COD-003"
title: "硬核手撕——纯 NumPy 实现 Multi-Head Self-Attention"
companies: ["字节跳动", "小米"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-003｜硬核手撕——纯 NumPy 实现 Multi-Head Self-Attention

`字节跳动`　`小米`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

字节跳动 / 小米大模型算法岗“最难手撕题”（2026 年高频）。

**情境、约束与附加信息**

**严禁使用 PyTorch / TensorFlow**，仅允许使用 `numpy`。输入张量 `X` 形状为 `(B, L, D)`，要求写出完整的前向传播，包含 Causal Mask、数值稳定的 Softmax（防 `exp` 溢出）以及多头拆分与合并。

**具体题目**

用纯 NumPy 实现一个 `MultiHeadSelfAttention` 类，并说明为什么在 Softmax 前必须减去每行最大值。

**参考答案**

* **数值稳定性原理**：计算机浮点数（如 FP32/FP16）对 `np.exp(x)` 极易上溢（`x > 88.7` 时 FP32 即变为 `inf`），导致 `inf / inf = NaN`。利用 Softmax 的平移不变性 $\text{softmax}(x) = \text{softmax}(x - \max(x))$，将指数项全部压到 $(-\infty, 0]$，彻底消除上溢风险。

```python
import numpy as np

def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

class NumpyMultiHeadAttention:
    def __init__(self, d_model: int, n_heads: int):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Xavier 初始化投影权重
        scale = np.sqrt(1.0 / d_model)
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def forward(self, x: np.ndarray, causal: bool = True) -> np.ndarray:
        B, L, D = x.shape

        # 1. 线性投影: (B, L, D)
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        # 2. 拆分多头: (B, L, D) -> (B, n_heads, L, head_dim)
        Q = Q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 3. 缩放点积注意力: (B, n_heads, L, L)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)

        # 4. 施加因果掩码（屏蔽未来 Token）
        if causal:
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            scores = np.where(mask, -1e9, scores)

        # 5. 数值稳定 Softmax 与加权求和
        attn_weights = stable_softmax(scores, axis=-1)
        out = np.matmul(attn_weights, V)  # (B, n_heads, L, head_dim)

        # 6. 合并多头并输出投影: (B, L, D)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        return out @ self.W_o
```

---

## 解析

读者基础：会写 NumPy 矩阵乘法，知道 Attention 公式，没试过不借助任何深度学习框架手写一遍。

### 一、这题在问什么

**严禁 PyTorch / TensorFlow**，只用 `numpy`。输入 `X` 形状是 `(B, L, D)`，要写出完整前向：多头拆分与合并、Causal Mask、数值稳定的 Softmax（防 `exp` 溢出）。

还要回答：为什么在 Softmax 前必须减去每行最大值。

它真正想问的是：<mark>去掉框架的自动求导和方便的算子后，你还不会不会把 Attention 的每个张量形状摆对</mark>。

> 💡 **一句话看懂**：Softmax 的分子可能上溢成无穷，而 softmax 本身具有“平移不变性”，减去每行最大值既不改结果又不溢出。

这题看起来“只是换个库写”，其实考的是对广播、转置、轴和数值范围的掌控。

*小结：代码考形状与广播，原理考“为什么减最大值不是近似而是一样”。*

---

### 二、先看一个场景

这一节用两个具体形状把“为什么要仔细”说明白。

**形状一：多头拆分。** 输入是 (B, L, D)，要变成 (B, n_heads, L, head_dim)。注意 reshape 和 transpose 的顺序：先 `reshape(B, L, n_heads, head_dim)`，再转置成 `(B, n_heads, L, head_dim)`。如果直接 `reshape(B, n_heads, L, head_dim)`，会把“位置”和“头”混在一起——数据被打乱成没有语义的排列，而且不报错。

**形状二：分数矩阵。** Q 是 (B, h, L, d)，K 转置后是 (B, h, d, L)，乘出来是 (B, h, L, L)。这 L×L 的矩阵，第 i 行是第 i 个 token 对所有 token 的相似度。

**数值问题。** 假设某行分数是 `[90, 95, 100]`——FP32 的最大值约 \(3.4\times10^{38}\)，而 `exp(88.7)` 已经顶到这个数：`np.exp(90)` 直接变成 `inf`，下一步 `inf / inf` 得到 `nan`。

*小结：场景里同时看到两件事——形状错不报错（静默错）、数值溢出不报错（变 NaN）。* 

---

### 三、一步步推出方案

这一节按“线性投影 → 拆头 → 打分 → 遮罩 → Softmax → 合并”顺序推。

**第 1 步 · 现在怎么做：用 NumPy 做线性投影。**

`Q = X @ W_q`，`K = X @ W_k`，`V = X @ W_v`。X 是 (B,L,D)，W 是 (D,D)，广播后还是 (B,L,D)。

哪里会出问题：投影后没有拆头，多个头挤在一个 D 维里；而且没有缩放。

所以要加：拆头与缩放。

---

**第 2 步 · 现在怎么做：拆多头。**

`Q.reshape(B, L, h, d).transpose(0, 2, 1, 3)` → (B, h, L, d)。K、V 同样。

哪里会出问题：分数变大会让 softmax 饱和。

所以要加：除以 \(\sqrt{d}\)（`head_dim`）。

---

**第 3 步 · 现在怎么做：算分数矩阵。**

`scores = Q @ K.swapaxes(-1,-2) / np.sqrt(d)`，形状 (B,h,L,L)。

哪里会出问题：第 i 行能看见第 j>i 的未来，因果性没了。

所以要加：**Causal Mask**。`mask = np.triu(np.ones((L,L), dtype=bool), k=1)` 是上三角 True；`scores = np.where(mask, -1e9, scores)`。

注意用 `-np.inf` 比 `-1e9` 更严格正确；用 `-1e9` 在数值上近似于 0 概率，但若某行全被遮住会出问题。实践中因为对角以下总有至少一个位置，所以不会全遮。

---

**第 4 步 · 现在怎么做：Softmax。**

朴素做法 `exp_x = np.exp(scores); exp_x / exp_x.sum(-1, keepdims=True)`。

哪里会出问题：分数大时 `exp` 溢出成 inf；inf/inf = nan。

所以要加：**减最大值**。利用 softmax 的平移不变性：

\[
\text{softmax}(x) = \text{softmax}(x - \max(x))
\]

减完之后指数项全落在 \((-\infty, 0]\)，最大是 `exp(0)=1`，绝不溢出。

---

**第 5 步 · 现在怎么做：加权求和与合并头。**

`out = attn @ V` 形状 (B,h,L,d)，然后 `transpose(0,2,1,3).reshape(B,L,D)` 拼回去，最后乘 `W_o`。

哪里会出问题：reshape 前张量因 transpose 不连续。

所以要加：`np.ascontiguousarray(out)` 或注意 NumPy 的 reshape 会自动拷贝（但性能上要小心）。

```mermaid
flowchart LR
  X["X (B,L,D)"] --> QKV["Q,K,V = X @ W"]
  QKV --> H["reshape → (B,h,L,d)<br/>每一头独立"]
  H --> S["scores = QKᵀ/√d<br/>(B,h,L,L)"]
  S --> M["causal mask 上三角"]
  M --> SM["stable_softmax<br/>减每行最大值"]
  SM --> O["attn @ V → (B,h,L,d)"]
  O --> C["合并头 → (B,L,D) → W_o"]
```

*小结：五步中第 2、3、4 步各对应一个坑——拆头顺序、因果遮罩、数值溢出。*

---

### 四、关键概念讲透

这一节把数值稳定与多头实现两组概念说清，并给对比表。

**Softmax** 是把一组实数变成概率分布：\(e^{x_i}/\sum_j e^{x_j}\)。

**平移不变性**：对所有输入加同一个常数，softmax 结果不变（分子分母同乘 \(e^c\) 约掉）。

**上溢（overflow）**：超过浮点类型最大值变成 inf；FP32 大约是 \(3.4\times10^{38}\)，`exp(88.7)` 在 FP32 已接近边界。

**NaN 传播**：`inf/inf` 产生 nan，之后整个张量被污染。

**Causal Mask**：用上三角把“未来”位置分数置为负无穷。

**head_dim 缩放**：除以 \(\sqrt{d}\)，防止点积方差随维度增大导致 softmax 饱和。

**reshape 与 transpose**：reshape 改形状不改元素顺序；transpose 换轴顺序。二者组合顺序错了不报错但结果全错。

| 对比项 | 朴素 softmax | 减最大值后 |
|---|---|---|
| `exp` 的范围 | 可能很大，溢出 | ≤1，不溢出 |
| 数学结果 | 相同 | 相同（平移不变） |
| 额外开销 | 无 | 一次 max 归约，可忽略 |

| 对比项 | `-np.inf` 遮罩 | `-1e9` 遮罩 |
|---|---|---|
| 数值严格性 | 精确 0 概率 | 近似（e^{-1e9}=0，实际也够） |
| 全遮行 | 若整行被遮 softmax 产生 nan | 仍会 nan |
| 建议 | 推荐，语义清晰 | 可接受，但要注意均分问题 |

> 📌 **取决于**：浮点精度（FP32/FP16/bf16）不同，溢出阈值不同；用 `-1e9` 还是 `-inf` 在单行至少留一个可见位置时差别不大，但若处理 padding 导致整行被遮，就要额外保护。

*小结：减最大值不是“技巧”而是利用不变性的等价变换；遮罩的细节决定数值是否干净。*

---

### 五、举例走一遍

这一节用三个例子：正常、上溢反例、边界。

**例 1（正常）：L=3, D=6, h=2, d=3。**

- X shape (1,3,6)。
- reshape+transpose → Q (1,2,3,3)。
- scores (1,2,3,3)；上三角 mask 后第 0 行只剩 j=0 可见。
- 减每行 max（对第 0 行就是只可见元素减自己 → 0 → exp=1 → 概率 1）。
- 乘 V → (1,2,3,3) → 合并 → (1,3,6) → 乘 W_o。

**例 2（反例）：不减最大值造成 NaN。**

- 某行分数 `[95, 96, 97]`。
- `np.exp(97)` 在 FP32 已经是 `inf`（FP32 最大约 3.4e38，而 exp(88.7)≈3.4e38）。
- 结果是 `[inf, inf, inf]`，sum 是 inf，`inf/inf = nan`。
- ❌ 整个输出被 nan 污染。
- ✅ 先减 97 → `[-2,-1,0]` → exp 都是小数 → 归一到概率。

**例 3（边界）：全被遮的一行（padding 场景）。**

- 如果某行所有位置都被 mask（比如全 padding 行），所有 score 都是 -inf。
- 此时 max = -inf，`-inf - (-inf)` 得到 nan → softmax 输出 nan。
- 边界在于：需要给被遮行兜一个“全 0 概率”或加小 epsilon；用 -1e9 的做法此时 max=-1e9，减完变 0，exp=1，会均匀分布而不是 NaN——但语义也不对。
- 所以正确做法是显式处理 padding 行，别让它参与。

*小结：正常路径走通，反例证明减最大值的必要性，边界提示全遮行要单独处理。*

---

### 六、代码

这一节给出完整实现，并逐段讲。

```python
import numpy as np

def stable_softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)   # ① 每行最大值
    exp_x = np.exp(x - x_max)                      # ② 平移后不溢出
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

class NumpyMultiHeadAttention:
    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d = d_model // n_heads
        s = np.sqrt(1.0 / d_model)
        self.Wq = np.random.randn(d_model, d_model) * s
        self.Wk = np.random.randn(d_model, d_model) * s
        self.Wv = np.random.randn(d_model, d_model) * s
        self.Wo = np.random.randn(d_model, d_model) * s

    def forward(self, x):
        B, L, D = x.shape
        Q = (x @ self.Wq).reshape(B, L, self.h, self.d).transpose(0, 2, 1, 3)
        K = (x @ self.Wk).reshape(B, L, self.h, self.d).transpose(0, 2, 1, 3)
        V = (x @ self.Wv).reshape(B, L, self.h, self.d).transpose(0, 2, 1, 3)
        scores = Q @ K.swapaxes(-1, -2) / np.sqrt(self.d)         # ③ 缩放
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)           # ④ 上三角
        scores = np.where(mask, -np.inf, scores)
        attn = stable_softmax(scores, axis=-1)                     # ⑤
        out = attn @ V
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        return out @ self.Wo
```

五段说明。

① `keepdims=True` 保证形状能广播回原形状；否则 `(L,)` 减 `(B,h,L,L)` 会按最后一维而不是按行减错。

② `x - x_max` 让最大值成为 0，exp 最大为 1，彻底避免上溢。

③ 除以 \(\sqrt d\) 控制点积方差；不除的话维度越大分数越大，softmax 越尖。

④ `triu(k=1)` 是“对角线右上方”，不遮自己对。

⑤ 与参考实现一致：先 mask 再 softmax，这样被遮位置的权重恰好为 0。

*小结：代码的重点不在矩阵乘法，而在这五个细节的位置不能动。*

---

### 七、面试时怎么答

这一节给一个“形状三步 + 数值一句”的答法。

> 🎯 **面试落点**：边写边报形状；写完主动解释减最大值与遮罩。

**答题骨架，五句话**

1. 投影：Q/K/V = X @ W，形状 (B,L,D)；拆头用 `reshape(B,L,h,d).transpose(0,2,1,3)` 得 (B,h,L,d)。
2. 打分：`Q @ K.swapaxes(-1,-2) / sqrt(d)` → (B,h,L,L)。
3. 因果：`np.triu(ones(L,L), k=1)` 为 True 的位置置 `-inf`。
4. Softmax：先减每行最大值再 exp 再归一；原理是 softmax 平移不变，减完指数落在 \((-∞,0]\) 不溢出。
5. 加权求和 `attn @ V`，`transpose(0,2,1,3).reshape(B,L,D)` 合并头，再乘 `W_o`。

一分钟口述参考：

“先说形状。输入 B、L、D，线性投影后 reshape 成 B、L、h、d，再 transpose 成 B、h、L、d——注意 reshape 再 transpose 的顺序，直接 reshape 成 B、h、L、d 会把位置和头打乱。然后 scores 等于 Q 乘 K 的转置再除以根号 d，形状 B、h、L、L。因果掩码用 np.triu 生成上三角，k=1 表示不含对角线，把这些位置设成负无穷。然后做数值稳定 softmax：每一行先减该行最大值，再 exp，再除以和，keepdims 要设为 True 保证广播方向对。为什么必须减最大值？因为 exp 在大数上会溢出成无穷，inf 除以 inf 变 NaN；而 softmax 有平移不变性，每个元素都减同一个常数结果不变，减完之后指数项全落在负无穷到零之间，最大是 e 的零次方等于一，不会溢出。最后 attn 乘 V 得到 B、h、L、d，transpose 回 B、L、h、d 再 reshape 成 B、L、D，最后乘输出投影。另外提一句，如果某一行被全遮，减最大值会出现负无穷减负无穷得 NaN，需要额外处理 padding 行。”

加分项：说“reshape 再 transpose 不能颠倒”；说“keepdims 保证广播方向”；说“全遮行的 NaN 边界”；说“缩放的原因”。

听着不扎实的说法：说“softmax 减最大值是为了精度”但说不清是防上溢；用 reshape 直接当转置用。

**追问 1：为什么减最大值不影响结果？**

思路：softmax 里分子分母同乘 \(e^{-M}\)，约掉了；所以减任意常数结果一样，选最大值只是让指数不溢出。

**追问 2：为什么不用 `-1e9` 而用 `-inf`？**

思路：-inf 让 exp 精确为 0；-1e9 近似为 0。但 -inf 若整行被遮会 nan；-1e9 不会 nan 但语义变均匀。要按场景处理。

**追问 3：多头为什么要拆 D？**

思路：让每个头在低维子空间独立学不同的相似度模式；合起来表达更丰富。头维度是 D/h。

**追问 4：为什么 NumPy 比 PyTorch 慢很多？**

思路：没有 GPU 加速、没有融合算子、也没有自动求导；本题只考理解前向。

*小结：答好的标志是：每一步形状都报得出来，数值稳定的理由说得清。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：reshape 成 (B,h,L,d) 效果一样。**

实际是：元素重排成不同语义，结果全错且不报错。

**误区二：减最大值是一种近似。**

实际是：精确等价，因为 softmax 平移不变。

**误区三：Mask 用 0 就行。**

实际是：softmax 里 0 不是“看不见”，而是“权重正常”；必须 -inf 或极大负数。

**误区四：不需要缩放 1/√d。**

实际是：维度大时点积变大，softmax 变尖、梯度消失。

*小结：四个误区都源于“觉得差别不大”——但在 Attention 里差别很大。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）

**前置节点**

- `00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）：数组形状与广播。
- `00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）：浮点溢出与稳定性。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.2.02 Transformer 与基础模型 | [KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044) | 多头注意力与因果掩码 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | 减最大值与上溢/NaN |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | reshape/transpose 与广播 |
| 02.2.03 算子工程 | [KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077) | 从 NumPy 到融合算子 |

**相邻节点**

- `01.2.01 生成式 AI 基础`（[KA-N-000043](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000043)）：Attention 所在模型的整体。
- `02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）：这一套计算在推理里怎么加速。

**相关题**

- [`COD-001`](<../COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) GQA + KV Cache：实际推理里的多头注意力变体。
- [`COD-010`](<../COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) Online Softmax 与 FlashAttention：同样是数值稳定 softmax 的思想。
- [`COD-009`](<../COD/COD-009_纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播.md>) RMSNorm + SwiGLU：Transformer 另一模块的手写。
