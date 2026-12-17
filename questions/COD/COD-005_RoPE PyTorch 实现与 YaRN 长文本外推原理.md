---
id: "COD-005"
title: "手撕 RoPE（旋转位置编码）PyTorch 实现与 YaRN 长文本外推原理"
companies: ["阿里巴巴", "字节跳动"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-005｜手撕 RoPE（旋转位置编码）PyTorch 实现与 YaRN 长文本外推原理

`阿里巴巴`　`字节跳动`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

字节跳动 / 阿里通义 / 头部大模型算法岗一面、二面高频手撕题。

**情境、约束与附加信息**

使用纯 PyTorch 实现 Llama / Qwen 风格的 **Rotary Position Embedding（RoPE）**，要求必须支持 **增量推理 KV Cache 场景下的 `position_offset`（不能假设每次输入都从位置 0 开始）**，并解释其如何通过绝对位置旋转实现相对位置感知。

**具体题目**

1. 手写 `precompute_freqs_cis`（或 `cos/sin` 缓存）与 `apply_rotary_pos_emb` 函数。
2. 如果模型预训练上下文长度是 8K，推理时突然塞进 64K 文本为什么会直接崩坏？**NTK-Aware Scaling** 与 **YaRN** 是如何从“高频/低频维度”视角解决长文本外推问题的？

**参考答案**

* **1. 数学本质与增量推理实现**：
    * RoPE 将特征向量的每两维视为一个复数（或二维平面向量），对位置 $m$ 的 Query 旋转角度 $m\theta_i$，对位置 $n$ 的 Key 旋转角度 $n\theta_i$。两者做点积时，根据旋转矩阵正交性：$(R_m q)^T (R_n k) = q^T R_{n-m} k$，**注意力分数天然只依赖于相对位置差 $n-m$**。
    * **工程易错点**：推理 Decode 阶段每次只进 1 个 Token（`seq_len == 1`），必须根据当前已缓存的长度 `offset` 从预计算表中精准切片 `cos[offset : offset + seq_len]`，否则每个新 Token 都会被错误地编码在位置 `0`！

```python
import torch
from typing import Tuple

def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    # 计算各维度的旋转频率 theta_i = base^(-2i / d)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    # 位置索引 [0, 1, ..., max_seq_len - 1]
    positions = torch.arange(max_seq_len, device=device).float()
    # 外积得到角度矩阵: [max_seq_len, head_dim // 2]
    freqs = torch.outer(positions, inv_freq)
    # 拼接为 [max_seq_len, head_dim] 以匹配 Llama/HuggingFace 的 half-split 旋转布局
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将最后一维拆成前后两半 (x1, x2) -> (-x2, x1)"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)

def apply_rotary_pos_emb(
    q: torch.Tensor,  # [B, n_heads, L, head_dim]
    k: torch.Tensor,  # [B, n_kv_heads, L, head_dim]
    cos_cache: torch.Tensor,  # [max_seq_len, head_dim]
    sin_cache: torch.Tensor,  # [max_seq_len, head_dim]
    offset: int = 0,  # 关键：KV Cache 增量推理时的起始位置偏移量
) -> Tuple[torch.Tensor, torch.Tensor]:
    L = q.shape[2]
    # 切片并扩展维度以广播至 [1, 1, L, head_dim]
    cos = cos_cache[offset : offset + L].unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = sin_cache[offset : offset + L].unsqueeze(0).unsqueeze(0).to(q.dtype)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```
  * **2. 长文本外推崩坏原因与 NTK / YaRN 破局**：
    * **为什么直接外推会崩**：超出 8K 之后，旋转角度 $m\theta_i$ 进入了训练阶段从未见过的相位组合（OOD），注意力点积分布彻底失控，困惑度（PPL）瞬间爆炸。
    * **线性位置插值（PI）的缺陷**：把所有位置同比例压缩（$m \to m/s$）虽然拉回了训练区间，但等价于把相邻 Token 的距离挤扁了，严重破坏了**高频维度**（负责精细区分局部相邻词序）的分辨率。
    * **NTK-Aware 与 YaRN 的核心洞察（进制类比）**：高频维度转得极快，在 8K 里早已转过无数圈，根本不需要插值；真正没见过世面的是转得极慢的**低频维度**（负责长距离语义）。**YaRN** 按波长将维度分为高频、中频、低频三段：**高频完全不插值（保局部精度）、低频线性插值（扩远程视野）、中频平滑过渡**，并配合对 Attention 温度系数 $t$ 的缩放修正，仅用极少微调步数即可稳定外推至 128K–1M。

---

## 解析

读者基础：知道 RoPE 是“给 Q/K 旋转来编码位置”，知道 KV Cache，但没自己推过它为什么是相对的，也不清楚 YaRN 到底改了什么。

### 一、这题在问什么

用纯 PyTorch 实现 Llama / Qwen 风格的 **Rotary Position Embedding（RoPE）**，必须支持**增量推理 KV Cache 场景下的 `position_offset`**（不能假设每次输入都从位置 0 开始），并解释它如何用绝对位置的旋转实现**相对位置感知**。

第二问：预训练上下文 8K，推理时塞 64K 为什么会直接崩坏；**NTK-Aware Scaling** 与 **YaRN** 如何从“高频维度 / 低频维度”的视角解决长文本外推。

它真正想问的是：<mark>RoPE 的数学本质是“旋转角只和相对位置差有关”</mark>，以及长上下文外推不是“把位置缩一缩”这么简单。

> 💡 **一句话看懂**：RoPE 把每两维看成一个复数，按位置乘上一个旋转矩阵；两向量点积时角度只剩差，所以天然相对。外推崩，是因为某些维度转到了训练没见过的相位。

这题一手撕一原理，面试官通常连着问。

*小结：代码要会 precompute 和按 offset 切片；原理要会讲“正交性→相对位置”和“高频不插值、低频插值”。*

---

### 二、先看一个场景

这一节用一台“会转的时钟”说明为什么旋转能让注意力知道距离。

想象每对特征维度是一个钟面上的指针。位置 m 的 token 把自己的指针顺时针转 \(m\theta_i\) 度；位置 n 的 token 转 \(n\theta_i\) 度。两个指针都在转，但它们的**夹角**只等于 \((n-m)\theta_i\)——跟它们各自从 0 点转了多少无关。

所以当你计算 Q 与 K 的点积时，它取决于两者的相对夹角。这就是 RoPE：位置信息被“织”进了一个相对量，不需要额外的相对位置 bias。

现在看 8K→64K 的崩坏：某些维度的 \(\theta_i\) 很大（高频，转得快），8K 个位置里它们已经转过很多圈，64K 只是多转几圈——见过的；另一些维度 \(\theta_i\) 很小（低频，转得慢），8K 里它们只转了一小段弧，64K 会让它们转到训练时没见过的相位，点积分布变掉，注意力失控。

*小结：正是“高频快转、低频慢转”这个结构，决定了“插值该插哪些维度”。*

---

### 三、一步步推出方案

这一节先推 RoPE 的实现，再推外推。

**第 1 步 · 现在怎么做：把 head_dim 的每两维配成一对。**

对第 i 对维度，旋转角是 \(m\theta_i\)，其中 \(\theta_i = \text{base}^{-2i/d}\)，\(\text{base}\) 通常 10000（Llama 常见 500000 等变体）。

旋转矩阵作用：\((x_1, x_2) \mapsto (x_1\cos m\theta - x_2\sin m\theta,\; x_1\sin m\theta + x_2\cos m\theta)\)。

哪里会出问题：每次前向都现算 cos、sin 太慢，而且位置可能变。

所以要加：**预计算缓存**。一次性算出 `[max_seq_len, head_dim/2]` 的 cos/sin，需要时切片。

---

**第 2 步 · 现在怎么做：实现 `precompute_rope_cache`。**

```python
inv_freq = 1.0 / (base ** (np.arange(0, d, 2) / d))
freqs = outer(positions, inv_freq)          # [L, d/2]
emb = cat([freqs, freqs], dim=-1)           # 复制一份，匹配 half-split 布局
return cos(emb), sin(emb)
```

哪里会出问题：Llama 的 `rotate_half` 是“前后两半配对”而不是“奇偶配对”。所以 cos/sin 要拼成 `[freqs, freqs]`，与 `rotate_half` 的 `(-x2, x1)` 对应。

所以要加：让频率拼接方式与 `rotate_half` 的布局严格一致。

---

**第 3 步 · 现在怎么做：实现 `apply_rotary_pos_emb`。**

`q_embed = q * cos + rotate_half(q) * sin`，k 同理。cos/sin 形状从 `[L, d]` unsqueeze 成 `[1, 1, L, d]` 以广播到 `[B, H, L, d]`。

哪里会出问题：**Decode 阶段** L=1，每次只进一个新 token。如果从 0 开始取 cos/sin，新 token 会被当成位置 0——位置全错。

所以要加：**offset 切片**。`cos = cos_cache[offset : offset + L]`，其中 offset 是已缓存的长度。

---

**第 4 步 · 现在怎么做：为什么旋转就实现相对位置？**

正交矩阵性质：\(R_m^T R_n = R_{n-m}\)。所以 \((R_m q)^T(R_n k) = q^T R_{n-m} k\)，注意力分数只依赖 n−m。

这就是“用绝对位置的旋转实现相对位置感知”：编码时各旋各的，解码点积时只剩相对角度。

---

**第 5 步 · 现在怎么做：外推到 64K 为什么会崩，怎么修。**

- 直接外推：位置 m 超出 8K 后，\(m\theta_i\) 落入训练未见过的相位组合（OOD），注意力点积分布失控，PPL 爆炸。
- **线性位置插值（PI）**：把 \(m \to m/s\) 拉回训练区间。但代价是相邻 token 距离被挤扁，**高频维度**（负责精细区分相邻语序）被破坏。
- **NTK-Aware Scaling**：不是统一缩位置，而是改 base——把 base 放大（常见形式 \(\text{base}' = \text{base} \cdot s^{d/(d-2)}\)）。这样不同频率的维度被拉伸的程度不同：高频维度几乎不受影响，低频维度被拉长，相当于“低频插值、高频不动”。
- **YaRN**：按波长把维度分为高频/中频/低频三段——高频不插值（保局部精度）、低频线性插值（扩远程视野）、中频平滑过渡；再对注意力温度系数做缩放修正（补偿因上下文变长导致的 attention 熵变），配合极少步微调即可外推。

```mermaid
flowchart LR
  P["位置 m"] --> F["θ_i = base^(-2i/d)"]
  F --> C["cos/sin 缓存<br/>[max_seq_len, d]"]
  C -->|"按 offset : offset+L 切片"| A["q·cos + rotate_half(q)·sin"]
  A --> S["(R_m q)ᵀ(R_n k) = qᵀ R_{n-m} k<br/>只依赖相对距离"]
  S --> X{"位置 > 训练长度?"}
  X -->|否| OK[正常]
  X -->|是| B1[直接外推：相位 OOD → PPL 爆炸]
  B1 --> FIX1["PI：m→m/s，伤高频"]
  B1 --> FIX2["NTK-Aware：放大 base<br/>高频不动 · 低频拉长"]
  B1 --> FIX3["YaRN：高频/中频/低频分段<br/>+ 温度修正"]
```

*小结：实现两步——缓存与按 offset 切片；原理两层——正交性给相对性，频率分层给外推。*

---

### 四、关键概念讲透

这一节把位置编码与长上下文两组概念讲清，并给两组对比。

**RoPE（旋转位置编码）**：对每对维度按位置乘旋转矩阵，使注意力分数只依赖相对位置差。

**rotate_half**：把最后一维前后两半互换并取负（\((-x_2, x_1)\)），是 half-split 布局下的“旋转 90°”。

**half-split 布局**：维度分成前一半和后一半配对，而不是相邻两两配对。

**position_offset**：KV Cache 已有长度，新 token 的位置从 offset 开始。

**上下文外推（extrapolation）**：模型在超过训练长度的位置上推理。

**位置插值（PI）**：把位置索引缩小，让更大范围落回训练区间。

**NTK-Aware Scaling**：通过放大 base 改变不同频率维度的缩放比例。

**YaRN**：按波长对维度分段插值 + 注意力温度缩放的长上下文外推方法。

| 对比项 | 直接外推 | PI | NTK-Aware / YaRN |
|---|---|---|---|
| 做法 | 不动 | m→m/s | 改 base / 分段插值 |
| 高频维度 | OOD | 被压扁 | 保持不插值 |
| 长距离 | 相位没见过 | 看得到但精度降 | 扩展视野 |
| 效果 | PPL 爆炸 | 可用但短距离精度掉 | 更好，常配少量微调 |

| 对比项 | 绝对位置编码（学习式） | RoPE |
|---|---|---|
| 相对性 | 无（或需额外 bias） | 天然相对 |
| 外推 | 差 | 可通过缩放外推 |
| 实现 | 查表相加 | 旋转 Q/K |

> ⚠️ **这里会翻车**：把 RoPE 的 cos/sin 缓存按“位置 0 开始”直接喂给 Decode。看起来能跑，但生成质量会明显变差——这是 KV Cache 场景下最常见的 bug。

*小结：位置编码的三条线是“相对性、外推、KV 缓存偏移”，面试官的追问通常就在这三条里打转。*

---

### 五、举例走一遍

这一节用三个例子：正常、offset 反例、外推边界。

**例 1（正常）：Prefill 长度 4。**

- 输入 q 形状 [B, H, 4, d]。
- `cos_cache[0:4]` 形状 [4,d] → [1,1,4,d]。
- q_embed = q*cos + rotate_half(q)*sin。
- 位置 0..3 正确对应。

**例 2（反例）：Decode 忘了 offset。**

- 已经生成 10 个 token，cache 长度 10；现在输入第 11 个 token，L=1。
- ❌ 若 `cos[0:1]`，第 11 个 token 被当成位置 0 旋转，与缓存里位置 0..9 的 K 点积时相对位置全乱。
- ✅ `cos[10:11]`，位置=10，正确。

**例 3（边界）：8K 模型直接跑 64K。**

- 高频维度：8K 内转过很多圈，64K 继续转——相位分布还在训练范围。
- 低频维度：8K 只转了一小段弧，64K 转到了远未见的相位。
- 结果：注意力分数分布偏移，PPL 爆炸。
- 用 NTK-Aware 放大 base 后，低频被拉长（相当于插值），高频不动；用 YaRN 再加分段与温度修正，外推更稳。
- 边界：外推不是免费的——超过训练长度很多时通常仍需少量长文微调才能稳定。

*小结：正常路径验形状，反例验 offset，边界验频率分层的直觉。*

---

### 六、代码

这一节把实现的核心片段与坑点列出来。

```python
def precompute_rope_cache(max_seq_len, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)   # [L, d/2]
    emb = torch.cat([freqs, freqs], dim=-1)                            # [L, d]
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q, k, cos_cache, sin_cache, offset=0):
    L = q.shape[2]
    assert offset + L <= cos_cache.shape[0]       # 越界要显式报错：切片越界时 torch 会静默广播错位
    cos = cos_cache[offset:offset+L].unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = sin_cache[offset:offset+L].unsqueeze(0).unsqueeze(0).to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
```

三段说明。

`torch.outer(positions, inv_freq)` 求出 `[L, d/2]` 的角度表；`cat([freqs, freqs])` 是为了与 `rotate_half` 的“前后两半”配对方式匹配。如果改成奇偶配对（`view(..., d//2, 2)`），就得用别的 rotate 实现，两种布局不能混用。

`.to(q.dtype)` 很关键：缓存常存 FP32，而 q 可能是 BF16；不转换会在乘法时按类型提升或报错，具体取决于 PyTorch 版本——显式转换最稳。

`offset:offset+L` 是 KV Cache 场景的核心；L=1 时也照样工作。还要显式断言 `offset + L <= cos_cache.shape[0]`：切片越界不会抛错，只会返回长度不足的张量，而长度 1 的 cos 又能被 torch 静默广播成 L，结果错了却毫无提示。

*小结：代码三个要点——布局一致、dtype 一致、offset 不能丢。*

---

### 七、面试时怎么答

这一节给一个“正交性一句话 + 实现两处坑 + 外推分层”的答法。

> 🎯 **面试落点**：先写公式再讲 KV 偏移，然后按 PI→NTK→YaRN 的演进讲外推。

**答题骨架，六句话**

1. RoPE 把每对维度视为二维向量，位置 m 乘旋转矩阵 \(R_m\)；\(\theta_i = \text{base}^{-2i/d}\)。
2. 正交性：\(R_m^T R_n = R_{n-m}\)，所以 \((R_m q)^T(R_n k) = q^T R_{n-m} k\)，注意力只看相对距离。
3. 实现：预计算 `[max_seq_len, head_dim]` 的 cos/sin（复制 freqs 匹配 half-split），用 `rotate_half` 组合。
4. KV Cache：Decode 的 L=1 也必须按 `offset:offset+L` 切片，否则新 token 被当位置 0。
5. 外推崩坏：超长后低频维度相位进入训练未见区域。PI 压扁高频；NTK-Aware 放大 base（高频不动、低频拉长）；YaRN 按波长分三段 + 注意力温度修正。
6. 诚实：超长外推通常仍要少量微调。

一分钟口述参考：

“RoPE 把 head_dim 里每两维看成复数平面上的向量，对位置 m 乘一个旋转矩阵 R_m，第 i 对的旋转角是 m 乘 theta_i，theta_i 等于 base 的负 2i 除以 d 次方。因为旋转矩阵是正交的，R_m 的转置乘 R_n 等于 R_{n-m}，所以 (R_m q) 点积 (R_n k) 等于 q 点积 R_{n-m} k，注意力分数只依赖相对位置差。实现上先算 inv_freq，用 outer 和位置做外积得到 L 乘 d/2 的角度表，再 cat 成两半得到 L 乘 d，取 cos 和 sin；apply 时用 q 乘 cos 加 rotate_half(q) 乘 sin，rotate_half 是把前后两半交换并给前半取负。KV Cache 时最关键的是 offset：新 token 要从 cos_cache 的 offset 到 offset 加 L 切片，否则会被当位置 0。第二问，8K 训的模型直接跑 64K，高频维度转得快，8K 里已经转了很多圈，问题不大；低频维度转得慢，8K 只走了一小段相位，64K 会进入训练没见过的相位，点积分布失控，PPL 爆炸。PI 是把位置整体除以 scaling，拉回训练区间但把高频压扁了；NTK-Aware 是放大 base，高频几乎不变、低频被拉长；YaRN 按波长分高频、中频、低频，高频不插值、低频线性插值、中频平滑过渡，再配注意力温度修正，少量微调就能外推。”

加分项：写出 \(R_m^T R_n = R_{n-m}\)；提到 half-split 与 rotate_half 的布局一致；提 dtype 转换；说“高频不动、低频插值”的理由。

听着不扎实的说法：说“RoPE 是相对位置编码”却说不出推导；只背 YaRN 名字讲不清它改了什么。

**追问 1：为什么 base 放大就能改善外推？**

思路：base 变了，\(\theta_i = base^{-2i/d}\) 整体变小、低频维度占比变化；本质是把不同维度的旋转速度重新分配，让高频受影响小、低频被“拉长”。

**追问 2：YaRN 的温度缩放是干嘛的？**

思路：上下文变长后 attention logits 分布会变（熵变化），缩放温度以补偿，让 softmax 分布保持训练时的尖锐程度。

**追问 3：能不能直接训 64K？**

思路：能，但要长上下文数据、长序列训练成本高；外推方法是在不重训的情况下先能用，通常再配合少量继续预训练。

**追问 4：RoPE 有什么缺点？**

思路：长度外推不是天然成立；对某些长度有周期性；需要额外处理缩放。

*小结：答好的标志是：推导出相对性、写对 offset、讲清频率分层。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：RoPE 是“绝对位置编码所以不能相对”。**

实际是：它编码时用绝对位置，但内积后只依赖差；这是它精巧的地方。

**误区二：Decode 直接取 `cos[0]` 就行。**

实际是：每个新 token 都必须用它的真实位置，否则相对位置全乱。

**误区三：位置插值（PI）是万能的。**

实际是：它压扁了高频，短距离精度下降；需要分段或改 base。

**误区四：YaRN 只是把 PI 换个名字。**

实际是：它做了维度分段与温度修正，核心是“别动高频”。

*小结：四个误区分别对应没推导、没 offset、没看高频、没分清方法。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）

**前置节点**

- `01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）：注意力结构与位置编码。
- `00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）：三角与浮点精度。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.2.02 Transformer 与基础模型 | [KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044) | RoPE 的旋转与相对位置推导 |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | KV Cache 与 offset 切片 |
| 02.1.01 大模型架构研究 | [KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059) | NTK / YaRN 外推方法 |
| 02.1.09 推理与测试时扩展 | [KA-N-000067](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000067) | 长上下文推理 |

**相邻节点**

- `02.1.03 预训练`（[KA-N-000061](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000061)）：长上下文继续预训练。
- `COD-001` GQA+KV Cache：RoPE 被应用的那套注意力实现。

**相关题**

- [`COD-001`](<../COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) GQA 与 KV Cache：offset 从 cache 长度来。
- [`COD-010`](<../COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) FlashAttention：位置编码之后更快的注意力计算。
- `INF` 组长上下文推理：外推方法的工程化。
