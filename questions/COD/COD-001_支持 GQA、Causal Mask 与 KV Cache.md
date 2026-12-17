---
id: "COD-001"
title: "手撕支持 GQA、Causal Mask 与 KV Cache 的 Multi-Head Attention"
companies: ["阿里巴巴", "字节跳动"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-001｜手撕支持 GQA、Causal Mask 与 KV Cache 的 Multi-Head Attention

`阿里巴巴`　`字节跳动`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

阿里通义 / 字节大模型基础架构岗一面手撕代码。

**情境、约束与附加信息**

使用纯 PyTorch 实现，要求代码可直接运行，不能调用 `F.scaled_dot_product_attention`。面试官会重点检查：**维度变换后的内存连续性、Prefill 与 Decode 阶段 Mask 的差异、以及 GQA 的头扩展方式**。

**具体题目**

手写一个支持 Grouped-Query Attention（GQA）和增量推理 KV Cache 的 `GQAAttention` 模块，并说明在 Decode 阶段（`seq_len == 1`）为什么不需要显式构造下三角 Causal Mask。

**参考答案**

* **关键原理说明**：在 Prefill 阶段，输入长度 $L$ 大于 1，需要阻止当前 Token 看到未来的 Token，因此必须施加因果掩码；而在 Decode 阶段，每次仅输入 1 个新 Token，它需要关注历史上所有已缓存的 $K, V$（以及它自身），历史缓存中不存在“未来 Token”，因此无需下三角掩码（只需注意跨样本的 Padding Mask）。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, past_kv=None):
        # x: [B, L, D]
        B, L, _ = x.shape
        q = self.wq(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 增量更新 KV Cache (在扩展 head 之前缓存，节省显存！)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        # GQA: 将 KV 头沿 head 维度重复 n_rep 次以对齐 Q
        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        # Scaled Dot-Product Attention
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 仅在 Prefill 阶段 (L > 1) 需要施加 Causal Mask
        if L > 1:
            total_len = k_exp.size(2)
            # 兼容带有历史 cache 的多轮 Prefill
            mask = torch.triu(
                torch.ones(L, total_len, device=x.device, dtype=torch.bool),
                diagonal=total_len - L + 1
            )
            scores = scores.masked_fill(mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_exp)

        # transpose 后必须 contiguous() 再 view
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.wo(out), present_kv
```
  * **加分细节**：KV Cache 必须在 `repeat_interleave` **之前**存储（存 `n_kv_heads` 而非 `n_heads`），否则 GQA 的显存红利会瞬间归零。

---

## 解析

读者基础：看得懂 Attention 公式，写过 PyTorch 的 nn.Module，没自己实现过带 KV Cache 的 GQA 推理代码。

### 一、这题在问什么

用纯 PyTorch 写一个 `GQAAttention`，支持**分组查询注意力（GQA）** 和**增量推理的 KV Cache**，不能调 `F.scaled_dot_product_attention`。面试官会盯三件事：维度变换后的内存连续性、Prefill 与 Decode 阶段 Mask 的差异、GQA 的头扩展方式。

还要说明：Decode 阶段（`seq_len == 1`）为什么不需要显式构造下三角 Causal Mask。

它真正想问的是：<mark>你有没有真的想在推理时 Attention 长什么样</mark>——不是背公式，而是知道“一批 token 一起进”和“一个一个 token 进”是两回事。

> 💡 **一句话看懂**：Prefill 是一整段一起算，必须遮住未来；Decode 是一次只来一个新 token，它要看的过去全在缓存里，“未来”根本不存在。

这道题是“手撕 + 原理”的混合题：代码要能跑，还要能口头讲清每个张量形状。

*小结：代码考三处细节，原理考一句话——“Decode 时没有未来，所以不用遮未来”。*

---

### 二、先看一个场景

这一节用“读一篇文章”的类比，把 Prefill 和 Decode 的区别说清。

**Prefill 阶段**：用户发来一段 500 token 的提示词。模型一次性把这 500 个 token 都塞进去算。如果不用 Causal Mask，第 100 个 token 就能“看到”第 500 个 token 是什么——它就知道答案了，生成就作弊了。所以必须用下三角遮罩把每个位置右上方（未来）的分数设为负无穷。

**Decode 阶段**：模型开始一个字一个字往外吐。每一步只输入一个新 token，它要看的“历史”是 KV Cache 里存的所有旧 K、V 加上它自己。这些全是“过去”，没有“未来”可言——所以不用构造下三角遮罩。你只需要关心 Padding Mask（批量推理时不同样本长度不同）。

但注意：历史有多长？如果 Decode 时也把整段历史重算一遍，成本就是 \(O(L^2)\)×步数——这就是要 KV Cache 的原因。

*小结：Prefill 是“考试做卷子不能抄后面”，Decode 是“说话不能偷看还没说出口的话”——可还没说出口的话根本不存在。*

---

### 三、一步步推出方案

这一节按“单头 → 多头 → 因果 → KV Cache → GQA”的顺序推。

**第 1 步 · 现在怎么做：单头 Attention。**

\[
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

哪里会出问题：单一头只能学一种相似度关系；而且 \(d_k\) 大时点积数值大，softmax 会饱和。

所以要加：**多头**（把 D 维切成 n_heads × head_dim，每头独立算，最后拼回）以及 **1/√d_k 缩放**。

---

**第 2 步 · 现在怎么做：多头 Attention，整段一次算。**

哪里会出问题：第 i 个位置能看到所有位置，训练和自回归生成不就漏了吗。

所以要加：**Causal Mask**。`torch.triu(ones(L, total_len), diagonal=total_len - L + 1)` 生成一个布尔上三角（含偏移），用 `masked_fill(mask, -inf)` 屏蔽。用 `total_len - L` 偏移，是为了兼容“带历史 cache 的多轮 Prefill”——这次输入 L 个新 token，但要看的完整长度是 total_len。

---

**第 3 步 · 现在怎么做：逐 token 生成，每次把整段历史重算。**

哪里会出问题：每步都要重算历史，复杂度爆炸。

所以要加：**KV Cache**。把每层算出来的 K、V 存起来；每次新输入只算新 token 的 K、V，然后 `torch.cat([past_k, k], dim=2)` 拼到历史后面。

---

**第 4 步 · 现在怎么做：普通 MHA 下每层 KV Cache 太大。**

哪里会出问题：n_heads 个头就有 n_heads 份 K、V，长上下文时显存吃不消。

所以要加：**GQA**。把 query 头分成组，每组共享一份 K、V（`n_kv_heads < n_heads` 且能被整除）。计算时把 KV 沿 head 维 `repeat_interleave(n_rep, dim=1)` 扩展成和 Q 一样多再算。

**关键细节**：KV Cache 必须在扩展**之前**存——存的是 `n_kv_heads` 份，不是 `n_heads` 份。如果在扩展后存，GQA 的显存红利瞬间归零。

---

**第 5 步 · 现在怎么做：最后拼回输出。**

哪里会出问题：`transpose` 之后张量在内存里不连续，直接 `.view(B, L, -1)` 会报错或得到错误结果。

所以要加：`out.transpose(1, 2).contiguous().view(B, L, -1)`——先让内存连续再 view。

```mermaid
flowchart LR
  X[x: B,L,D] --> Q[W_q → q: B,H,L,d]
  X --> K[W_k → k: B,Hkv,L,d]
  X --> V[W_v → v: B,Hkv,L,d]
  K --> C{有 past_kv?}
  V --> C
  C -->|有| CAT[cat 到 past 后]
  C -->|无| PASS[直接用]
  CAT --> ST[存储 present_kv<br/>形状 B,Hkv,T,d]
  PASS --> ST
  ST --> EXP[repeat_interleave n_rep<br/>对齐到 H]
  EXP --> SCORE["q·kᵀ / √d"]
  Q --> SCORE
  SCORE --> MASK{"L>1 ?"}
  MASK -->|是| CM[上三角 mask -inf]
  MASK -->|否| NOMASK[只做 softmax]
  CM --> SM[softmax → 乘 v → 拼头 → W_o]
  NOMASK --> SM
```

*小结：五步里每一步都是被一个具体问题逼出来的——表达力、因果性、算力、显存、内存布局。*

---

### 四、关键概念讲透

这一节把 GQA、KV Cache 和几处工程点讲清，并给两组对比。

**MHA（多头注意力）**：每个头都有独立的 Q、K、V。

**GQA（分组查询注意力）**：query 头分组，组内共享一份 K、V；`n_heads = n_kv_heads × n_rep`。

**MQA（多查询注意力）**：所有 query 头共享一份 K、V，是 GQA 的极端情况（n_kv_heads=1）。

**KV Cache**：推理时缓存每层历史 K、V，避免重复计算。

**Prefill / Decode**：Prefill 一次算整段提示（L>1）；Decode 一次算一个新 token（L=1）。

**repeat_interleave**：沿指定维度把每个元素重复 n_rep 次（与 repeat 的平铺不同）。

**contiguous()**：把张量在内存里整理成连续排列，之后才能用 view 改写形状。

| 对比项 | MHA | GQA | MQA |
|---|---|---|---|
| KV 头数 | = H | H/组大小 | 1 |
| KV Cache 显存 | 最大 | 中等 | 最小 |
| 质量 | 基线 | 接近 MHA | 可能略降 |
| 适用 | 小模型/训练 | 主流推理 | 极限省显存 |

| 对比项 | Prefill | Decode |
|---|---|---|
| seq_len L | >1（整段） | 1 |
| 是否需要 Causal Mask | 需要 | 不需要 |
| KV Cache | 写入初始 | 追加 |
| 瓶颈 | 计算密集 | 显存带宽密集 |

> ⚠️ **这里会翻车**：Decode 不需要 Causal Mask，但**仍然需要 Padding Mask**（批处理里每个样本的 cache 长度可能不同）。漏了它，一个样本会关注到另一个样本的 padding。

*小结：GQA 省的是 KV Cache 显存，Prefill/Decode 的差别决定“要不要上半三角遮罩”。*

---

### 五、举例走一遍

这一节用三个例子把三个关键细节跑一遍。

**例 1（正常）：Prefill 一段 4 个 token，无历史。**

- 输入 x: (B=1, L=4, D)。
- q: (1, H, 4, d)；k,v: (1, Hkv, 4, d)；无 past，present_kv 就是这 4 个。
- 扩展后 k_exp 形状 (1, H, 4, d)。
- scores: (1, H, 4, 4)；`triu(ones(4,4), diagonal=1)` 遮住右上半 -> 第 0 行只能看第 0 列。
- softmax，乘 v，拼头，输出 (1,4,D)。因果性成立。

**例 2（反例）：Decode 时还硬套一个 1×1 下三角 mask。**

- L=1，total_len = 历史长度 + 1 = 6，构造 `triu(ones(1,6), diagonal=6)`，diagonal 大于列数，mask 全 False。
- 结果其实也“没遮”，不是错，但多余；更糟的是若总长度算错（写成 diagonal=total_len-L+1 但 total_len 用了 L 而不是历史+L），可能把当前位置也遮掉，softmax 全 -inf → NaN。
- ❌ 所以正确做法是明确：L>1 才构造。
- ✅ 代码里 `if L > 1:` 才走这段。

**例 3（边界）：带历史 cache 的多轮 Prefill。**

- 上一轮已有 5 个 token 的 cache，这次又来 3 个新 token，L=3，total_len=8。
- 需要遮住每个新 token 右侧的“未来”：mask 的上三角起始斜率为 `total_len - L + 1 = 6`。
- 也就是说第 0 个新 token（全局位置 5）能看到 0..5，看不到 6、7。
- 这只是兼容情况；单轮 Prefill 时 total_len = L，偏移正好是 1，退化为标准上三角。

*小结：正常路径验证因果；反例说明 L=1 时别乱套；边界提醒偏移量要用 total_len - L + 1。*

---

### 六、代码

这一节把关键几段拎出来说，完整代码见原题参考答案。

```python
# 1) 投影：注意 k/v 只输出 n_kv_heads * head_dim
q = self.wq(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
k = self.wk(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

# 2) 先缓存，后扩展：存的是 Hkv 份，不是 H 份
if past_kv is not None:
    k = torch.cat([past_kv[0], k], dim=2)
    v = torch.cat([past_kv[1], v], dim=2)
present_kv = (k, v)

# 3) 扩展 KV 到与 Q 同头数
if self.n_rep > 1:
    k_exp = k.repeat_interleave(self.n_rep, dim=1)

# 4) 只有 L>1 才上 Causal Mask
if L > 1:
    mask = torch.triu(torch.ones(L, total_len, dtype=torch.bool), diagonal=total_len - L + 1)
    scores = scores.masked_fill(mask, float('-inf'))

# 5) 输出：transpose 后先 contiguous 再 view
out = out.transpose(1, 2).contiguous().view(B, L, -1)
return self.wo(out), present_kv
```

五段说明。

第 1 段 `k/v` 的最后一维是 `n_kv_heads * head_dim` 而不是 `n_heads * head_dim`——这是 GQA 省参数的来源；如果写错，后面 repeat 会报维度错。

第 2 段顺序不能反：“存 Hkv 份”是 GQA 显存红利成立的前提。

第 3 段 `repeat_interleave` 是“每个头连续重复 n_rep 次”，保证第 g 组的 query 头对应第 g 个 KV 头；用 `repeat` 会按块平铺，对应关系就错了。

第 4 段 `if L > 1` 是本题第二个问题在代码里的落点。

第 5 段 `.contiguous()` 是“内存连续性”那个考点——`transpose` 只改 stride 不改数据，直接 `.view` 会把数据按错误的顺序解释。

*小结：五段代码对应五个“面试官会看的地方”，每一处都有个明确理由。*

---

### 七、面试时怎么答

这一节给一个“三句原理 + 两处坑”的答法。

> 🎯 **面试落点**：讲清 GQA 的头扩展与缓存顺序，再一句话回答 Decode 为什么不用 mask。

**答题骨架，六句话**

1. 投影：Q 输出 n_heads×head_dim，K、V 输出 n_kv_heads×head_dim；拆成 (B, head, L, d)。
2. 缓存：先拼 past_kv 再存 present_kv，缓存的是 n_kv_heads 份（不能先扩展再存）。
3. 扩展：`repeat_interleave(n_rep, dim=1)` 把 KV 头对齐到 Q 头。
4. Mask：仅当 L>1 才构造上三角；偏移用 `total_len - L + 1` 兼容带 cache 的 Prefill。
5. 收尾：softmax → 乘 v → transpose → contiguous → view → 输出投影。
6. Decode（L=1）：它只看历史缓存 + 自己，全是过去，没有“未来”；只需 Padding Mask。

一分钟口述参考：

“我先说结构：Q 投影到 n_heads 乘 head_dim，K 和 V 只投影到 n_kv_heads 乘 head_dim，然后拆成 B、head、L、d。有 KV Cache 的话先 cat 到 past 后面，再把当前这份存成 present_kv，注意存的是 n_kv_heads 份，不能先扩展再存，否则 GQA 省显存的优势就没了。然后 repeat_interleave 按 n_rep 把 KV 头扩成和 Q 一样多，做缩放点积。Causal Mask 只有在 L 大于 1 才加，用 triu 生成上三角，偏移量是 total_len 减 L 加 1，这样能兼容带历史 cache 的 Prefill。输出 transpose 之后一定先 contiguous 再 view，因为 transpose 换的是 stride，内存不连续。第二问，Decode 阶段 seq_len 等于 1，新 token 需要关注的是缓存里的全部历史和它自己，这些都是过去，缓存里不存在未来 token，所以不需要下三角掩码；只需要处理批处理里不同样本的 padding mask。”

加分项：主动提“缓存必须在扩展前存”；提“contiguous 是因为 stride”；提“带历史的多轮 Prefill 用 total_len-L+1”；提“Decode 还要 padding mask”。

听着不扎实的说法：说“decode 时也加个 mask 保险”；说“repeat 和 repeat_interleave 一样”；忘记 contiguous。

**追问 1：为什么用 repeat_interleave 不用 expand？**

思路：expand 是广播视图不复制内存，算出来形状对但后续某些算子要求连续；用 expand 可以更省内存，但要确认下游算子了。repeat_interleave 是物理复制，方便。

**追问 2：KV Cache 怎么管理显存？**

思路：预分配或分页（如 PagedAttention），按实际生成长度分配块；否则 `torch.cat` 每步都复制一遍历史，显存和时间都浪费。

**追问 3：GQA 训练时怎么让共享头学不同东西？**

思路：共享 K/V 天然让组内 Q 头看到同一份内容，靠各自的 Q 权重学不同查询模式；训练不需要特殊设计。

**追问 4：为什么不用 `F.scaled_dot_product_attention`？**

思路：面试要求手写以看清实现细节；工程上当然可以用融合算子更快。

*小结：答好的标志是：说清缓存顺序、头扩展、mask 偏移和内存连续性。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：Decode 也要构造下三角 mask。**

实际是：L=1，无未来可遮；构造反而可能因偏移写错把位置遮成全 -inf。

**误区二：先把 KV 扩展再存进 cache。**

实际是：等于存了 n_heads 份，GQA 省显存的全部意义没了。

**误区三：repeat 跟 repeat_interleave 一样。**

实际是：repeat 是整块平铺，repeat_interleave 是逐元素重复；组对应关系不同。

**误区四：transpose 之后直接 view 没关系。**

实际是：transpose 只改 stride，数据非连续，view 会给出错误结果。

*小结：四个误区都来自“只背了公式没动过张量”。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）

**前置节点**

- `00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）：张量与内存布局。
- `01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）：Attention 公式。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.2.02 Transformer 与基础模型 | [KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044) | MHA/GQA 结构与因果掩码 |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | KV Cache 与 Prefill/Decode |
| 02.1.01 大模型架构研究 | [KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059) | GQA 的架构取舍 |

**相邻节点**

- `02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）：KV Cache 的显存管理。
- `02.2.03 算子工程`（[KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077)）：FlashAttention 与融合算子。

**相关题**

- [`COD-010`](<../COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) Online Softmax 与 FlashAttention：Attention 的 IO 优化视角。
- [`COD-009`](<../COD/COD-009_纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播.md>) RMSNorm + SwiGLU：同一 Transformer 里的其他模块。
- [`COD-005`](<../COD/COD-005_RoPE PyTorch 实现与 YaRN 长文本外推原理.md>) RoPE 与 YaRN：位置编码在解码阶段的处理。
- `INF` 组推理优化题：KV Cache 的工程化。
