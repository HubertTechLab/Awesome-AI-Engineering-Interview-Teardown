---
id: "COD-010"
title: "手撕代码——Online Softmax 与分块 FlashAttention 核心前向循环"
companies: ["DeepSeek", "百度", "华为"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-010｜手撕代码——Online Softmax 与分块 FlashAttention 核心前向循环

`DeepSeek`　`百度`　`华为`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

华为 / 百度智能云 / DeepSeek AI Infra 岗二面手撕题。

**情境、约束与附加信息**

标准 Attention 需要显式计算并存储 $N \times N$ 的注意力得分矩阵，序列长度为 128K 时直接 OOM。FlashAttention 的灵魂在于 **Online Softmax（在线归约算法）** 与 **分块（Tiling）**。要求用纯 Python/PyTorch 写出分块 FlashAttention 的前向核心逻辑，证明在**绝不分配 $N \times N$ 完整矩阵**的情况下，分块累加出的输出与标准全量 Attention 在数值上完全等价。

**具体题目**

实现 `tiled_flash_attention(Q, K, V, block_size_q, block_size_kv)`，并用数学递推公式解释每读入一个新的 KV 块时，历史输出累加器 `O_i` 是如何动态修正缩放比例的。

**参考答案**

* **核心数学递推（Online Softmax 修正因子）**：
    假设当前 Query 块已处理完前面的 KV 块，维护着历史局部最大值 $m_{\text{old}}$、历史指数和 $l_{\text{old}}$ 以及未归一化的输出累加器 $O_{\text{old}}$。
    当新来一块 KV，算出局部得分块 $S_{\text{blk}}$ 后：
    1. 计算当前块局部最大值 $m_{\text{blk}} = \max(S_{\text{blk}})$，更新全局新最大值 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}})$。
    2. 计算当前块指数权重 $P_{\text{blk}} = \exp(S_{\text{blk}} - m_{\text{new}})$。
    3. **关键修正**：因为基准最大值从 $m_{\text{old}}$ 抬高到了 $m_{\text{new}}$，之前所有累加的指数和与输出都多乘了一个 $\exp(m_{\text{old}} - m_{\text{new}})$ 的偏差，只需乘上该缩减因子即可无损修正：
       $$l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + \sum P_{\text{blk}}$$
       $$O_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} O_{\text{old}} + P_{\text{blk}} V_{\text{blk}}$$
    4. 所有 KV 块循环结束后，最后统一除以 $l_{\text{final}}$ 即得精确结果！

```python
import math
import torch

def tiled_flash_attention(
    Q: torch.Tensor,  # [N, d]
    K: torch.Tensor,  # [N, d]
    V: torch.Tensor,  # [N, d]
    block_size_q: int = 32,
    block_size_kv: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    """
    纯分块 FlashAttention 前向演示：内存峰值仅 O(block_size_q * block_size_kv)，
    永不构造 [N, N] 完整注意力矩阵。
    """
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.zeros_like(Q)

    # 外层循环遍历 Q 块（对应 SRAM 中的片上输出缓冲区）
    for q_start in range(0, N, block_size_q):
        q_end = min(q_start + block_size_q, N)
        Q_blk = Q[q_start:q_end]  # [Bq, d]
        Bq = q_end - q_start

        # 初始化片上统计量（使用 float32 保证累加精度）
        m_i = torch.full((Bq, 1), float("-inf"), device=Q.device, dtype=torch.float32)
        l_i = torch.zeros((Bq, 1), device=Q.device, dtype=torch.float32)
        O_i = torch.zeros((Bq, d), device=Q.device, dtype=torch.float32)

        # 内层循环流式加载 K, V 块
        kv_limit = q_end if causal else N
        for kv_start in range(0, kv_limit, block_size_kv):
            kv_end = min(kv_start + block_size_kv, N)
            K_blk = K[kv_start:kv_end]  # [Bkv, d]
            V_blk = V[kv_start:kv_end]  # [Bkv, d]

            # 1. 计算局部小块注意力分数: [Bq, Bkv]
            S_blk = (Q_blk @ K_blk.T).to(torch.float32) * scale

            # 2. 施加局部 Causal Mask
            if causal:
                q_idx = torch.arange(q_start, q_end, device=Q.device)[:, None]
                kv_idx = torch.arange(kv_start, kv_end, device=Q.device)[None, :]
                S_blk = S_blk.masked_fill(kv_idx > q_idx, float("-inf"))

            # 3. Online Softmax 增量更新
            m_blk = torch.max(S_blk, dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_blk)

            # 防止全 -inf 行产生 NaN（如被完全掩码的边界块）
            alpha = torch.where(
                torch.isinf(m_new),
                torch.zeros_like(m_new),
                torch.exp(m_i - m_new),
            )
            P_blk = torch.where(
                torch.isinf(S_blk),
                torch.zeros_like(S_blk),
                torch.exp(S_blk - m_new),
            )

            l_i = alpha * l_i + torch.sum(P_blk, dim=-1, keepdim=True)
            O_i = alpha * O_i + P_blk @ V_blk.to(torch.float32)
            m_i = m_new

        # 4. 写回当前 Q 块的最终归一化输出
        O[q_start:q_end] = (O_i / l_i).to(Q.dtype)

    return O
```

---

## 解析

读者基础：看过标准 Attention 和 softmax，做过数值稳定里的减最大值，没自己写过 online softmax 和分块循环。

### 一、这题在问什么

标准 Attention 要显式算出并存下 \(N\times N\) 的注意力矩阵，序列长到 128K 直接 OOM。FlashAttention 的核心是 **Online Softmax（在线归约）** 与**分块（Tiling）**。

要你用纯 Python/PyTorch 写分块 FlashAttention 的前向核心，证明**不分配 N×N 完整矩阵**也能得到与标准全量注意力数值等价的结果；并解释每读入一个 KV 块时，历史输出累加器 `O_i` 的缩放比例怎么修正。

它真正想问的是：<mark>softmax 需要全局的 max 和 sum，分块之后怎么一块一块地把它们“补”出来</mark>。

> 💡 **一句话看懂**：每来一个新块，最大值变大就把旧累加器按 \(e^{m_{\text{old}}-m_{\text{new}}}\) 缩一下；max、sum、输出三个量始终带着同一个基准。

这题是理解 FlashAttention 的入口：不背 IO 分析，先把“数学上怎么等价”讲透。

*小结：Online softmax 维护 m、l、O 三个量，每块修正缩放；循环完除以 l 得结果。*

---

### 二、先看一个场景

这一节用“一行数字滚动求 softmax”把问题摆出来。

你想对一行很长（比如 128K）的分数做 softmax。如果一次全读进来，需要先求全局 max，再 exp，再求和，再除。可分块读时，第一块算到一半，你并不知道后面还有没有更大的数。等后面出现一个更大的数时，前面已经 exp 过的结果都白算了（基准变了）。

Online softmax 的办法：**接受基准会变**。先用第一块的最大值当基准，算出一个局部的 exp 和；当下一块带来更大的最大值时，把已算的和与输出**整体乘一个 \(e^{m_{\text{old}}-m_{\text{new}}}\)** 即可——因为所有旧项 exp 时的基准都要从 m_old 换成 m_new，恰好就是乘这个因子。

输出 \(O\) 也是“以某个基准加权”的累加量，同样按这个因子缩放。

*小结：关键是“基准可迁移”，迁移因子 \(e^{m_{\text{old}}-m_{\text{new}}}\) 让分块和整块数学等价。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：标准的双循环，算出整块 S。**

归一化前：\(P=\exp(S-\max S)\)，\(l=\sum P\)，\(O=PV\)，最后 \(O/l\)。

哪里会出问题：S 是 N×N，显存爆炸。

所以要加：**分块**：每次只算一块 \(S_{blk}\)（Bq×Bkv）。

---

**第 2 步 · 现在怎么做：分块后，每块各自求 softmax 行不通。**

因为块内的 max 不是全局 max，块的 sum 也不是全局 sum。

所以要加：**online 更新**：维护当前已知的 \(m\)、\(l\)、\(O\)。新来一块：

1. \(m_{\text{blk}}=\max(S_{\text{blk}})\)；\(m_{\text{new}}=\max(m_{\text{old}}, m_{\text{blk}})\)
2. \(P_{\text{blk}}=\exp(S_{\text{blk}}-m_{\text{new}})\)
3. \(\alpha=e^{m_{\text{old}}-m_{\text{new}}}\)
4. \(l_{\text{new}}=\alpha l_{\text{old}}+\sum P_{\text{blk}}\)
5. \(O_{\text{new}}=\alpha O_{\text{old}}+P_{\text{blk}} V_{\text{blk}}\)

---

**第 3 步 · 现在怎么做：处理边界。**

哪里会出问题：第一块时 \(m_{\text{old}}=-\infty\)，\(e^{-\infty-\cdot}=0\) 没问题；但如果某一行在这一块里全被 mask（causal 情况下某些边界块），\(m_{\text{blk}}=-\infty\)，\(m_{\text{new}}\) 可能是 -inf，会出 NaN。

所以要加：判断 `isinf(m_new)` 时把 \(\alpha\) 置 0，对 \(P_{blk}\) 中 -inf 的位置置 0。

---

**第 4 步 · 现在怎么做：循环结束。**

所有块跑完后 \(O\) 和 \(l\) 都是以最终 \(m\) 为基准的未归一化值，输出 `O / l` 即精确结果。

```mermaid
flowchart LR
  Q[Q 块] --> LOOP
  KV["KV 块逐块流式读入<br/>不存全量 S"] --> LOOP
  LOOP["S_blk = Q·Kᵀ·scale<br/>mask → m_blk"]
  LOOP --> UPD["m_new = max(m_old, m_blk)<br/>α = exp(m_old − m_new)<br/>P_blk = exp(S_blk − m_new)"]
  UPD --> ACC["l = α·l + ΣP_blk<br/>O = α·O + P_blk·V_blk"]
  ACC -->|还有块| LOOP
  ACC -->|结束| DIV["O / l"]
```

*小结：四步实为“为什么要分块 → 怎么在线更新 → 防御 NaN → 收尾归一化”。*

---

### 四、关键概念讲透

这一节解释四个概念和两组易混。

**Online Softmax**：不预先知道全局最大值时，分块计算 softmax 的增量归约算法。

**Tiling（分块）**：把大的矩阵操作切成小块，每块能装进片上 SRAM 再计算。

**SRAM vs HBM**：GPU 的片上高速缓存（小但快）与显存（大但慢）；FlashAttention 的关键是减少 HBM 往返。

**缩放因子 α**：基准最大值变化时，旧累加量的修正倍数 \(e^{m_{\text{old}}-m_{\text{new}}}\)。

**因果分块**：causal 情况下内层循环只需到当前 Q 块末尾即可，可省一半计算。

| 对比项 | 标准 Attention | FlashAttention |
|---|---|---|
| 是否存 N×N | 是 | 否，仅 Bq×Bkv |
| 内存复杂度 | O(N²) | O(N) |
| 计算方式 | 一次算完 | 分块递推 |
| 结果 | 同 | 同（数值等价） |

| 对比项 | 先减全局 max | online 逐块更新 |
|---|---|---|
| 是否需要多次遍历 | 需要 | 单次流式 |
| 适用 | 数据在内存中 | 分块/流式 |

> ⚠️ **这里会翻车**：只维护 `l` 和 `O`，忘记在 m 变化时缩放旧值。结果会在 m 更新那一步引入错误且不报错。

*小结：FlashAttention 的数学核心，就是“三个量带同一个基准并能迁移”。*

---

### 五、举例走一遍

这一节用三个例子：正常、漏缩放反例、NaN 边界。

**例 1（正常）：两块的 softmax。**

- 行分数第一块 [1, 2]：m=2，P=[e^-1, 1]，l=1.368，O=对应加权。
- 第二块 [3]：m_new=3，α=e^{2−3}=0.368；P=[1]，l=0.368*1.368+1=1.503。
- 若全量算：max=3，exp=[e^-2,e^-1,1]=[0.135,0.368,1]，sum=1.503 ✓。

**例 2（反例）：忘了乘 α。**

- 第二块时若写成 `l = l + ΣP_blk`，则 l 少了旧项缩放（旧项应乘 0.368 却被按 1 处理）——实际旧项被高估。
- 与全量结果不符；只是数值误差看起来“不太大”，更难发现。

**例 3（边界）：causal 下整块被遮。**

- Q 块在位置 0..31，KV 块在 32..63，全部 kv>q 被 mask → S_blk 全 -inf。
- m_blk=-inf，m_new=max(m_old,-inf)=m_old（若 m_old 也 -inf 则 m_new=-inf）。
- 若 m_old=-inf 且 m_new=-inf：`exp(-inf - -inf)` = NaN。
- 所以要判断 `isinf(m_new)`：把 α 置 0、P_blk 中 -inf 置 0。
- 边界：实际代码里还可用 `kv_limit = q_end` 让内层循环只到当前 Q 块结束，根本不算全遮块，双保险。

*小结：正常验证公式，反例说明漏缩放，边界说明 NaN 防护。*

---

### 六、代码

```python
def forward_block(Q_blk, K_blk, V_blk, m_i, l_i, O_i, causal, q_idx, kv_idx, scale):
    S = (Q_blk @ K_blk.T) * scale                  # [Bq, Bkv]
    if causal:
        S = S.masked_fill(kv_idx > q_idx, float('-inf'))
    m_blk = S.max(dim=-1, keepdim=True).values     # ① 块内最大值
    m_new = torch.maximum(m_i, m_blk)              # ② 新基准
    alpha = torch.where(torch.isinf(m_new), torch.zeros_like(m_new),
                        torch.exp(m_i - m_new))    # ③ 防 NaN
    P = torch.where(torch.isinf(S), torch.zeros_like(S),
                    torch.exp(S - m_new))          # ④ 以新基准 exp
    l_i = alpha * l_i + P.sum(dim=-1, keepdim=True)
    O_i = alpha * O_i + P @ V_blk
    return O_i, l_i, m_new
```

三段说明。

①② 是“比较出新的基准”。只有新基准更大时 \(m_i-m_{new}\) 才是 0，α=1 不影响旧值；否则 α<1，旧累加被压。

③④ 是数值兜底：causal 或 padding 可能让某一块甚至整行都是 -inf，`-inf − -inf` 会得到 NaN。把 `alpha` 和 `P` 的对应位置置 0 即可。

最后除以 \(l_i\) 是在所有块跑完之后统一做。整个过程只用到 Bq×Bkv 的块，从不构造 N×N。

*小结：代码四步正好是“求块 max → 新基准 → 修正 α → exp 并累加”。*

---

### 七、面试时怎么答

这一节给一个“递推 + 三量 + 边界”的答法。

> 🎯 **面试落点**：写出 \(m_{\text{new}},\alpha\) 的公式，并说清“为什么乘 α 仍等价”。

**答题骨架，五句话**

1. 标准 Attention 要存 N×N 的 S；分块后每块只算 Bq×Bkv。
2. 维护三个量：当前最大值 m、指数和 l、未归一化输出 O。
3. 每读入 KV 块：\(m_{\text{blk}}=\max S_{blk}\)；\(m_{\text{new}}=\max(m,m_{\text{blk}})\)；\(\alpha=e^{m-m_{\text{new}}}\)；\(P=\exp(S_{blk}-m_{\text{new}})\)。
4. 更新：\(l\leftarrow\alpha l+\sum P\)；\(O\leftarrow\alpha O+PV\)；\(m\leftarrow m_{\text{new}}\)。最后输出 O/l。
5. 边界：整块被 mask 时 m 可能是 -inf，要特判防 NaN；causal 时内循环只到当前 Q 块末尾。

一分钟口述参考：

“FlashAttention 的灵魂是 online softmax。标准做法要显式算 N×N 的分数矩阵，序列长就 OOM；分块之后每块只算 Bq×Bkv。对一个 Q 块，我维护三个量：目前见过的最大值 m、以 m 为基准的指数和 l、以及未归一化输出 O。每读入一块 K、V：先算局部分数 S_blk，求块内最大值 m_blk，新的基准 m_new 取 m 和 m_blk 的较大者。因为基准从 m 变成 m_new，旧的所有 exp 项都多了一个 exp(m−m_new) 的偏差，乘上这个 α 就无损修正：l 等于 α 乘 l 加当前块的 exp(S_blk−m_new) 的和，O 等于 α 乘 O 加 P_blk 乘 V_blk。三个量始终带同一个基准。所有块跑完以后 O 除以 l 就是精确结果。边界情况：整块被 causal mask 时 m_blk 是负无穷，如果 m 也是负无穷，exp 负无穷减负无穷会 NaN，所以要特判 isinf 把 α 和 P 置 0。”

加分项：说清“基准可迁移，所以分块与整块等价”；说“最后统一除 l”；提“causal 可少算一半”；提“减少 HBM 往返”。

听着不扎实的说法：背“FlashAttention 省显存”，说不清为什么数学等价。

**追问 1：为什么省了显存和时间？**

思路：不存 N×N 的 S，省显存；通过分块把中间结果放片上 SRAM，减少 HBM 读写，时间也省（具体倍数取决于硬件与块大小）。

**追问 2：反向传播怎么处理？**

思路：同样用 online 统计量重算（重算而不是存），需要保存 m、l 等，计算代价换显存。

**追问 3：α 为什么是 exp 而不是别的？**

思路：因为 exp 函数下，基准平移 \(m\to m'\) 时每一项乘 \(e^{m-m'}\)；要还原原始尺度必须乘这个因子。

**追问 4：分块大小怎么选？**

思路：取决于 SRAM 大小；太大放不下片上缓存就退化，太小循环开销大。通常由 kernel 实现决定。

*小结：答好的标志是：写出递推、说清“基准一致”、提 NaN 边界。*

---

### 八、常见误区

**误区一：分块 softmax 就是把每块单独 softmax 再拼。**

实际是：必须用同一基准递推修正；每块各自归一化结果就错了。

**误区二：直接存 m 就够，不用缩放 O。**

实际是：O 也带基准，必须同步缩放。

**误区三：-inf 不影响计算。**

实际是：`-inf - -inf` 是 NaN，必须特判。

**误区四：online softmax 只是近似。**

实际是：数学上精确等价，不是近似。

*小结：四个误区都来自“忘了 m、l、O 是绑在同一个基准上的”。*

---

### 九、知识索引

**所属位置**：Track `手撕·算法与实现`；Module `02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）。

**前置节点**：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）；`00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | FlashAttention 与显存瓶颈 |
| 02.2.03 算子工程 | [KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077) | 分块、SRAM 与 kernel 实现 |
| 00.15 数值计算 | [KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023) | online softmax 的数值稳定性 |

**相邻节点**：`02.2.02 GPU 编程`（[KA-N-000076](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000076)）；`COD-003` NumPy Attention。

**相关题**：[`COD-003`](<../COD/COD-003_纯 NumPy 实现 Multi-Head Self-Attention.md>) 减最大值 softmax；[`COD-001`](<../COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) GQA 与 KV Cache；`INF` 组推理优化。
