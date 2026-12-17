---
id: "COD-009"
title: "手撕代码——纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播解析"
companies: ["阿里巴巴", "字节跳动"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-009｜手撕代码——纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播解析

`阿里巴巴`　`字节跳动`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

字节跳动 / 阿里通义大模型基础架构岗一面手撕代码（2026 年高频）。

**情境、约束与附加信息**

现代主流大模型（Llama / Qwen / DeepSeek 等）几乎清一色采用 **Pre-RMSNorm + SwiGLU** 替代早期 Transformer 的 LayerNorm + ReLU/GELU。面试官要求手写完整前向代码（包含 FP16/BF16 混合精度下的数值稳定性处理），并从计算量与梯度动力学角度解释架构演进原因。

**具体题目**

1. 用纯 PyTorch 实现 `RMSNorm` 和 `SwiGLUFFN` 模块（注意：隐藏层维度通常按 $\frac{8}{3}d$ 并向 `multiple_of` 对齐以保持参数量一致）。
2. 解释为什么现代 LLM 弃用 LayerNorm 改用 RMSNorm，以及为什么 SwiGLU 在额外引入一个线性投影矩阵后依然表现更优？

**参考答案**

* **1. 架构演进第一性原理**：
    * **RMSNorm 替代 LayerNorm**：LayerNorm 同时做了“去均值（中心化，平移不变性）”和“除标准差（缩放不变性）”。大量实验表明，Transformer 稳定训练真正依赖的是**缩放不变性**而非去均值；RMSNorm 省去了计算均值和减均值的两遍归约操作，在 GPU 上减少了显存读写与同步开销，速度提升约 10%–30%，且数值稳定性极佳（注意内部求平方和时必须强转为 `torch.float32`，防止 FP16 下平方和上溢变 `inf`！）。
    * **SwiGLU 替代标准两层 FFN**：标准 FFN 为 $\text{GELU}(x W_1) W_2$（2 个权重矩阵）；SwiGLU 引入门控分支：$(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$（3 个矩阵）。为保持总参数量和计算量与原 $4d^2$ 持平，通常将中间维度设为 $\frac{2}{3} \times 4d = \frac{8}{3}d$（并向上取整为 256 的倍数以对齐 Tensor Core 分块）。门控机制通过元素级乘积引入了**二阶特征交互**，并有效缓解了梯度消失，经验上在相同算力下收敛更快、困惑度显著更低。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 关键细节：FP16/BF16 下求平方极易溢出，必须先转为 float32 计算方差！
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(orig_dtype)
        return out * self.weight

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = None, multiple_of: int = 256):
        super().__init__()
        if hidden_dim is None:
            # 保持与 4 * d_model 两层 FFN 相同的总参数量: 3 * d * hidden ≈ 2 * d * 4d => hidden = 8/3 d
            hidden_dim = int(2 * (4 * d_model) / 3)
            # 向上对齐到 multiple_of（如 256），榨干 GPU Tensor Core 矩阵分块效率
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.silu(z) = z * sigmoid(z)
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(gated)
```

---

## 解析

读者基础：知道 LayerNorm、GELU、FFN 的结构，没自己写过 RMSNorm 和 SwiGLU，也没细想过“为什么换”。

### 一、这题在问什么

现代主流大模型（Llama / Qwen / DeepSeek 等）几乎清一色用 **Pre-RMSNorm + SwiGLU** 替代早期的 LayerNorm + ReLU/GELU。

题目要你：用纯 PyTorch 实现 `RMSNorm` 和 `SwiGLUFFN`（隐藏层维度按 \(\frac{8}{3}d\) 并对齐 `multiple_of` 以保持参数量一致）；解释为什么弃用 LayerNorm 改 RMSNorm，以及 SwiGLU 多引入一个线性投影矩阵为什么反而更好。

它真正想问的是：<mark>架构演进不是“换个名字”，每个改动都有计算和梯度上的理由</mark>。

> 💡 **一句话看懂**：LayerNorm 的“减均值”被证明不是稳定训练必需的，去掉能省计算；SwiGLU 用门控乘法让特征两两相乘，用更多参数换更强表达，所以要把中间维缩到 8/3 d 保持参数量。

这题是“手撕 + 原理”的组合，面试官通常会追问数值稳定性（FP16 上溢）。

*小结：代码两个坑——RMSNorm 要先转 FP32 求平方；SwiGLU 要把隐藏维对齐 256。*

---

### 二、先看一个场景

这一节用两个具体对比让你看到“换”的意义。

**LayerNorm 做了什么？** 对每个 token 的 d 维向量：先算均值、减去；再算方差、除以标准差；最后乘可学的 γ、加 β。这两步分别提供“平移不变性”和“缩放不变性”。

**为什么能去掉减均值？** 因为在大模型里真正让训练稳定的是缩放不变性——把向量的尺度归一化；均值那一项贡献很小。而且 LayerNorm 需要两遍归约（先求均值再求方差），在 GPU 上意味着额外的访存与同步。RMSNorm 只算均方根，一遍就够。

**SwiGLU 做了什么？** 标准 FFN 是 \(W_2\cdot\text{GELU}(W_1 x)\)：升维、激活、降维。SwiGLU 多了一条“门”分支：\(W_{\text{down}}(\text{SiLU}(xW_{\text{gate}})\odot xW_{\text{up}})\)。中间那个 ⊙（逐元素乘）让两路特征互相调制——这是二阶交互，比单路激活表达力强。

代价是多一个矩阵，参数变多。所以要把中间维度从 4d 缩到 8/3 d，保证总参数量不变。

*小结：一个改动省算力（去均值），一个改动换表达力（门控），都要在“参数量预算”内算账。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：写 RMSNorm。**

先求 \(x\) 每个 token 向量的均方根：\(\text{rms}=\sqrt{\frac{1}{d}\sum x_i^2+\epsilon}\)；输出 \(x/\text{rms}\cdot \gamma\)。

哪里会出问题：FP16/BF16 下 \(x^2\) 会溢出成 inf（FP16 最大约 65504），导致 rms 变成 inf/NaN。

所以要加：**内部转 float32 计算**：`x32 = x.float()`；算完再转回原 dtype，乘 weight。

```python
def forward(self, x):
    orig = x.dtype
    x32 = x.to(torch.float32)
    rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return (x32 * rms).to(orig) * self.weight
```

---

**第 2 步 · 现在怎么做：写 SwiGLU 的维度。**

总参数：标准 FFN 两矩阵 = \(2\cdot d\cdot 4d = 8d^2\)。SwiGLU 三矩阵 = \(3\cdot d\cdot h\)。令 \(3dh=8d^2\) 得 \(h=\frac{8}{3}d\)。

哪里会出问题：\(h\) 不是整数，也不对齐 GPU 的 Tensor Core 分块尺寸（如 256），会导致效率下降。

所以要加：向上取整到 `multiple_of` 的倍数：`h = multiple_of * ceil(h / multiple_of)`。

---

**第 3 步 · 现在怎么做：写 SwiGLU 前向。**

`F.silu(self.w_gate(x)) * self.w_up(x)` 再过 `w_down`。三个 Linear 都无 bias。

哪里会出问题：`w_gate/w_up` 形状搞反，或忘记 silu 里是 `z*sigmoid(z)`。

所以要加：明确三个投影的输入输出维——gate/up：d→h；down：h→d。

---

**第 4 步 · 现在怎么做：为什么是这些改动。**

- RMSNorm：实验表明稳定训练真正依赖缩放不变性而非去均值；省去均值与减法两遍归约，减少访存与同步，通常有 10%–30% 的速度提升（取决于实现与硬件）。
- SwiGLU：门控乘法引入二阶特征交互、缓解梯度消失；在同等算力下收敛更快、困惑度更低。

```mermaid
flowchart LR
  X[x] --> LN["LayerNorm<br/>均值 + 方差两遍归约"]
  X --> RMS["RMSNorm<br/>只算均方根一遍归约"]
  RMS --> Y["x/rms × γ"]
  subgraph 标准 FFN
    A1["x·W1 → GELU"] --> A2["·W2"]
  end
  subgraph SwiGLU
    B1["x·W_gate → SiLU"] --> M["⊙ 逐元素乘<br/>（二阶交互）"]
    B2["x·W_up"] --> M
    M --> B3["·W_down"]
  end
```

*小结：四步里前两步是“坑”（FP32、对齐），后两步是“理”（为什么换）。*

---

### 四、关键概念讲透

这一节把归一化与门控 FFN 讲清。

**LayerNorm**：对一个 token 的 d 维向量去均值、除标准差，再仿射变换；有 γ、β 两个可学参数。

**RMSNorm**：只除均方根，不减均值、无 bias；只有 γ。

**SwiGLU**：带 SiLU 门控的 GLU 变体；\(\text{SiLU}(x)\cdot \dots\)。

**SiLU / Swish**：\(z\cdot\sigma(z)\)。

**门控机制**：一条分支产生 0–1 的门信号去缩放另一条分支，实现动态路由。

**中间维度对齐**：把隐藏维取整到 256 的倍数以匹配 Tensor Core 分块。

**Pre-Norm**：归一化放在残差分支之前（先 Norm 再进子层）。

| 对比项 | LayerNorm | RMSNorm |
|---|---|---|
| 是否减均值 | 是 | 否 |
| 可学参数 | γ、β | 仅 γ |
| 归约次数 | 两遍 | 一遍 |
| 数值稳定性依赖 | 中心化+缩放 | 缩放 |

| 对比项 | 标准 FFN（2 矩阵） | SwiGLU（3 矩阵） |
|---|---|---|
| 结构 | 升维→激活→降维 | 门控 + 乘法 + 降维 |
| 中间维 | 4d | 8/3 d |
| 参数 | 8d² | 8d²（对齐后略多） |
| 表达 | GELU 单路 | 二阶交互 |

> ⚠️ **这里会翻车**：RMSNorm 在 FP16 下直接 `x.pow(2).mean()` 会溢出；BF16 动态范围大但精度低，仍然要谨慎。必须转 FP32 再算。

*小结：归一化看“保留了什么不变性”，FFN 看“参数怎么花在表达力上”。*

---

### 五、举例走一遍

这一节用三个例子：正常、溢出反例、对齐边界。

**例 1（正常）：d=4096 的 RMSNorm。**

- 输入 x 形状 [B, L, 4096]，FP16。
- 转 FP32；mean(x²) 得标量；rsqrt(mean+eps) 得 rms；
- 乘回原 dtype 再乘 weight（形状 4096）。
- 输出形状同输入。全流程没有溢出。

**例 2（反例）：FP16 直接算平方和。**

- 某维数值 300，平方是 90000 > 65504（FP16 max），变 inf。
- rms 变 inf → x/inf=0 → 输出全 0（或者 inf/inf=NaN）。
- ❌ 训练不动。
- ✅ 先转 FP32：300²=90000 没问题，算完再转回。

**例 3（边界）：d=4096 的 SwiGLU 隐藏维。**

- 8/3 × 4096 = 10922.67 → int 取 10922。
- 对齐 256：10922/256=42.66 → 43×256=11008。
- 所以 hidden=11008，比理论值略大，参数也略多。
- 边界在于：这个“略多”是为 Tensor Core 效率做的权衡；不同框架的 multiple_of 可能不同。

*小结：正常验流程，反例验数值，边界验对齐。*

---

### 六、代码

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        x32 = x.float()                                   # ① FP32 计算
        rms = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * rms).to(orig) * self.weight          # ② 先转回再乘 weight

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, multiple_of=256):
        super().__init__()
        h = int(2 * (4 * d_model) / 3)                     # ③ 8/3 d
        h = multiple_of * ((h + multiple_of - 1) // multiple_of)  # ④ 对齐
        self.w_gate = nn.Linear(d_model, h, bias=False)
        self.w_up   = nn.Linear(d_model, h, bias=False)
        self.w_down = nn.Linear(h, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

三段说明。

① 转 FP32 不只是求平方安全，均值归约也需要更高精度避免误差积累。

② 为什么先转回再乘 weight：weight 是模型参数（可能 BF16），如果保持 FP32 乘会产生 FP32 输出，显存和后续算子都乱了；先回到原 dtype 再乘。

③④ 是两行计算：先按 8/3 d 算，再向上取整到 multiple_of 的倍数。

*小结：两个模块加起来不到 20 行，真正考点在每个数字和每个转换的位置。*

---

### 七、面试时怎么答

这一节给一个“实现两坑 + 演进两理”的答法。

> 🎯 **面试落点**：先写代码，再讲“去均值省归约”与“门控换表达”。

**答题骨架，五句话**

1. RMSNorm：`rsqrt(mean(x²)+eps)`，只乘 γ 不加重心化；内部转 FP32 防 FP16 平方上溢。
2. SwiGLU：`w_down(F.silu(w_gate(x)) * w_up(x))`；隐藏维取 8/3 d 并向 256 对齐，保持与 4d 两层 FFN 参数量一致。
3. RMSNorm 替代 LayerNorm：稳定训练真正依赖缩放不变性，去掉去均值省一遍归约/访存，速度提升（视实现与硬件）；只保留缩放，数值稳定。
4. SwiGLU 替代 GELU FFN：门控逐元素乘引入二阶特征交互，缓解梯度消失，同算力下收敛更快、PPL 更低。
5. 注意 Pre-Norm 放置方式与无 bias 设计。

一分钟口述参考：

“RMSNorm 是 LayerNorm 去掉减均值那一步，只除以均方根再乘 γ。实现里最关键的是先转 float32 求平方和，否则 FP16 下 x 平方会溢出成 inf；算完 rms 转回原 dtype 再乘 weight。SwiGLU 是三个线性层：w_gate 和 w_up 把 d 映到隐藏维 h，w_gate 过 SiLU 之后和 w_up 做逐元素乘，再过 w_down 映回 d。为了和标准两层 FFN 的参数量持平，h 取三分之八 d，再向上对齐到 256 的倍数，方便 Tensor Core 分块。为什么换：LayerNorm 同时去做均值和方差两次归约，实验表明 Transformer 稳定训练真正需要的是缩放不变性，减均值贡献不大；去掉它能减少访存和同步，速度能提升一些。SwiGLU 虽然多了一个矩阵，但门控乘法让两路特征相乘，引入二阶交互，也缓解梯度消失，同等算力下收敛更快、PPL 更低。”

加分项：说 FP16 上限 65504；说“对齐 256 是为 Tensor Core”；说“RMSNorm 只保留缩放不变性”；说“这是用省下的参数买表达力”。

听着不扎实的说法：说“RMSNorm 更快”但说不清省了哪一步；说“SwiGLU 因为更深更强”。

**追问 1：RMSNorm 为什么不用减均值也稳？**

思路：实践与理论分析显示稳定训练的关键是缩放不变性；且 Pre-Norm 残差结构本身对均值不敏感。

**追问 2：按 8/3 d 算，多出的参数会影响吗？**

思路：对齐后略多，但换来的表达力收益在实验上更高；具体比例取决于模型。

**追问 3：SwiGLU 的 SiLU 换 ReLU 行不行？**

思路：行，也有 ReGLU 变体；SwiGLU 是当前经验上的主流。

*小结：答好的标志是：代码两处细节对，原理两句话说得清。*

---

### 八、常见误区

**误区一：RMSNorm 只是换个名字的 LayerNorm。**

实际是：少了一步中心化，参数少一个，计算少一遍归约。

**误区二：SwiGLU 多一个矩阵所以更费。**

实际是：中间维缩到 8/3 d，总参数基本持平。

**误区三：FP16 下直接平方没事。**

实际是：会溢出变 inf。

**误区四：hidden 维就取 8/3 d 的整数。**

实际是：还要对齐到 256。

*小结：四个误区分别对应实现、参数预算、数值、硬件对齐。*

---

### 九、知识索引

**所属位置**：Track `手撕·算法与实现`；Module `01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）。

**前置节点**：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）；`00.05 深度学习基础`（[KA-N-000013](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000013)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.2.02 Transformer 与基础模型 | [KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044) | RMSNorm 与 SwiGLU 的结构位置 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | FP16 溢出与混合精度 |
| 02.2.03 算子工程 | [KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077) | 归约与 Tensor Core 对齐 |

**相邻节点**：`02.1.01 大模型架构研究`（[KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059)）；`02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）。

**相关题**：[`COD-003`](<../COD/COD-003_纯 NumPy 实现 Multi-Head Self-Attention.md>) NumPy Attention；[`COD-001`](<../COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) GQA；[`COD-010`](<../COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) FlashAttention。
