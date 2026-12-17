---
id: "COD-012"
title: "手撕代码——纯 PyTorch 实现 MoE（混合专家）Routing 与负载均衡辅助损失"
companies: ["DeepSeek", "阿里巴巴", "腾讯"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-012｜手撕代码——纯 PyTorch 实现 MoE（混合专家）Routing 与负载均衡辅助损失

`DeepSeek`　`阿里巴巴`　`腾讯`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

DeepSeek / 腾讯混元 / 阿里通义大模型算法岗手撕代码（2026 年高频）。

**情境、约束与附加信息**

实现一个标准的 Top-K Sparse MoE 层的前向传播（输入 `x: [B, L, D]`，共 `E` 个专家，每个 Token 路由至 Top-`K` 个专家）。面试官要求写出完整的**门控路由、专家分发加权求和**，以及经典的 **Switch Transformer 负载均衡辅助损失（Load Balancing Auxiliary Loss）**，并口述 DeepSeek-V3 提出的 **Auxiliary-Loss-Free（无辅助损失动态偏置）** 是如何避免辅助损失干扰主语言模型梯度的。

**具体题目**

给出完整可运行的 PyTorch `SparseMoELayer` 代码实现，并解释 `aux_loss` 公式中 `f_i`（实际分配比例）与 `P_i`（路由概率均值）为什么要相乘。

**参考答案**

* **核心数学原理**：
    * 负载均衡损失定义为 $\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \cdot P_i$，其中 $f_i$ 是第 $i$ 个专家实际分到的 Token 比例（不可导的指示函数统计），$P_i$ 是门控网络输出给第 $i$ 个专家的平均概率（可导）。根据柯西-施瓦茨不等式，当且仅当所有专家负载完全均等（$f_i = P_i = 1/E$）时，点积 $\sum f_i P_i$ 取得最小值 $1/E$，从而提供平滑梯度把流量推向冷门专家。
    * **无辅助损失策略（Aux-Loss-Free）**：传统 `aux_loss` 的梯度会直接混入主干网络反向传播，当 $\alpha$ 偏大时会损害模型语言建模精度。Aux-Loss-Free 彻底去掉该损失项，改为给每个专家维护一个动态标量偏置 $b_i$（仅用于 Top-K 选路打分 $s_i + b_i$，不参与最终权重加权），每步监控各专家实际负载——过载则微调减小 $b_i$，欠载则微调增大 $b_i$，在**完全不污染主模型梯度**的前提下实现极致负载均衡！

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class ExpertMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))

class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertMLP(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_flat = x.view(-1, D)  # [N, D], N = B * L
        N = x_flat.shape[0]

        # 1. 计算路由 logits 与概率分布
        router_logits = self.gate(x_flat)                    # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)      # [N, E]

        # 2. 选择 Top-K 专家并重新归一化门控权重
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # [N, K]
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # 3. 计算负载均衡辅助损失: alpha * E * sum(f_i * P_i)
        # one_hot 统计每个专家被选中的频次比例 f_i (无梯度)
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).float()  # [N, K, E]
        tokens_per_expert = expert_mask.sum(dim=(0, 1)) / (N * self.top_k)           # [E]
        router_prob_per_expert = router_probs.mean(dim=0)                            # [E]
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)

        # 4. 分发 Token 至对应专家并累加结果
        out_flat = torch.zeros_like(x_flat)
        for expert_idx in range(self.num_experts):
            # 找出选中了当前 expert_idx 的 (token_idx, k_pos)
            token_idx, k_pos = torch.where(topk_indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat[token_idx]
            expert_out = self.experts[expert_idx](expert_in)
            weights = topk_weights[token_idx, k_pos].unsqueeze(-1)
            out_flat.index_add_(0, token_idx, expert_out * weights)

        return out_flat.view(B, L, D), aux_loss
```

---

## 解析

读者基础：知道 MoE 是“多个专家 + 门控选 Top-K”，没自己写过路由与负载均衡损失，也没细想“为什么辅助损失会伤主任务”。

### 一、这题在问什么

实现一个标准 Top-K Sparse MoE 层的前向：输入 `x: [B, L, D]`，共 E 个专家，每个 token 路由到 Top-K 个专家。要写完整的**门控路由、专家分发加权求和**，以及经典的 **Switch Transformer 负载均衡辅助损失**。

还要口述 DeepSeek-V3 的 **Auxiliary-Loss-Free（无辅助损失动态偏置）** 怎么避免辅助损失干扰主语言模型梯度；并解释 `aux_loss` 公式里 \(f_i\)（实际分配比例）与 \(P_i\)（路由概率均值）为什么要相乘。

它真正想问的是：<mark>稀疏路由会天然塌缩到少数专家，怎么用平滑的方式把流量赶回均衡</mark>，以及“不用损失也能均衡”的办法。

> 💡 **一句话看懂**：路由是“选前 K 个专家加权算”；怕大家都挤同一个专家，就加一项惩罚“实际分配比例 × 平均概率”的损失；不想污染主梯度，就改成动态调偏置。

这题是“手撕 + 机制解释”的组合，MoE 是大模型岗的高频必考。

*小结：前向三步——打分选 K 并重归一化、逐专家分发累加、算 aux loss；再补一嘴 Aux-Loss-Free。*

---

### 二、先看一个场景

这一节用“同一位专家被挤爆”说明为什么需要负载均衡。

一个 MoE 层有 8 个专家，每个 token 选 2 个。刚开始训练时，路由器的 logits 接近随机，有些专家碰巧分到更多 token，参数更新更多、变更好；下一批路由更愿意选它；更多 token 又带来更多更新……**富者愈富**，几轮之后 8 个专家里可能只有 2 个在干活，其余 6 个几乎闲置。

后果：显存和算力按“全部专家”准备的，实际只用了一小部分；而且少数专家过拟合这些 token，泛化变差。

怎么破？加一项损失：让“实际分到的比例”和“模型给出的平均概率”尽可能均匀。若某个专家被分到的比例高、平均概率也高，乘积就大，损失就大——梯度会把它压下去。

*小结：负载均衡是为了防“路由塌缩”，手段是给“分布不均”一个可导的惩罚。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：算路由概率并选 Top-K。**

`router_logits = gate(x_flat)` → softmax → `prob` [N, E]；`topk_weights, topk_indices = torch.topk(prob, k)`；再对选中的权重**重新归一化**（除以它们的和）。

哪里会出问题：选中的 K 个概率之和不一定为 1，不重归一化会缩放输出。

所以要加：`topk_weights /= topk_weights.sum(dim=-1, keepdim=True)`。

---

**第 2 步 · 现在怎么做：把 token 分发给选中专家并加权累加。**

对每个专家 i：找出所有选中它的 `(token_idx, k_pos)`；取出这些 token 过该专家；乘对应权重；`index_add_` 累加回输出。

哪里会出问题：一个 token 会被 K 个专家各写一次，必须用累加而非赋值。

所以要加：`out_flat.index_add_(0, token_idx, expert_out * weights)`。

---

**第 3 步 · 现在怎么做：算负载均衡损失。**

\[
\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i
\]

其中 \(f_i\) 是第 i 个专家实际分到的 token 比例（**不可导**，用 one-hot 统计），\(P_i\) 是门控输出给它的平均概率（**可导**）。

为什么要相乘而不是只惩罚 \(f_i\)？因为 \(f_i\) 不可导，单看它无法反传；\(P_i\) 可导。两者相乘，当 \(f_i\) 大的专家其 \(P_i\) 也大时，乘积大，梯度就会沿着可导的 \(P_i\) 把这部分概率压低，从而减少将来选它。——**用不可导的负载去“加权”可导的概率，借概率做梯度通道。**

为什么乘 E？均衡时每个 \(f_i=P_i=1/E\)，\(\sum_i f_iP_i = E\cdot\frac{1}{E^2}=\frac{1}{E}\)，乘 E 后恰好等于 1。分布向少数专家集中时（\(f_i\) 与 \(P_i\) 在同一个专家上都大），乘积和明显大于 \(1/E\)，乘 E 后变成一个大于 1 的数。参考答案说“由柯西–施瓦茨不等式，均匀时取最小值 \(1/E\)”——严格讲，\(\sum f_iP_i\ge 1/E\) 只在 \(f\) 与 \(P\) 同向时成立，一般分布可以举出反例（E=2，f=(0.9,0.1)、P=(0.1,0.9) 时和为 0.18，小于 0.5；用随机 top-k 路由模拟，最小值也曾略低于 1/E）。本题里 \(f_i\) 正是由 \(P\) 的 top-k 产生，两者同向，所以“均匀时约等于最小、越集中越大”的直觉仍然成立。乘 E 的实际作用是把均匀点归一化到 1，超参 α 的含义更好解释。

---

**第 4 步 · 现在怎么做：Aux-Loss-Free。**

哪里会出问题：aux loss 的梯度会混进主干网络的反向，α 大时会损害语言建模精度。

所以要加：**去掉这个损失**，给每个专家维护一个动态标量偏置 \(b_i\)：
- 它只用于 Top-K 选路打分 \(s_i + b_i\)，**不参与最终加权**；
- 每步监控各专家实际负载，过载就把 \(b_i\) 微调减小，欠载就微调增大。

通过这种反馈调节实现均衡，而梯度完全不经过路由器以外的损失——不污染主任务的梯度流。

```mermaid
flowchart LR
  X["x: [B,L,D] → [N,D]"] --> G["gate: Linear(D→E)"]
  G --> P["softmax → prob [N,E]"]
  P --> TK["topk(k) → weights, indices<br/>权重再归一化"]
  TK --> AUX["aux: 用 one-hot 统计 f_i<br/>P_i = prob.mean(0)<br/>L = α·E·Σ f_i·P_i"]
  TK --> D["逐专家分发: index_add_<br/>out += w · expert(x)"]
  D --> Y["[B,L,D]"]
  ALT["Aux-Loss-Free: b_i 只加到选路打分<br/>按负载反馈调 b_i"] -.不改主梯度.-> TK
```

*小结：前三步是“前向怎么算”，第四步是“不用损失怎么均衡”；关键公式解释在第三步的相乘。*

---

### 四、关键概念讲透

这一节把 MoE 相关概念讲清，并给两组对比。

**MoE（混合专家）**：把 FFN 拆成多个专家，每个 token 只走其中少数几个。

**Top-K 路由**：门控对每个 token 给每个专家打分，只取前 K 个。

**负载均衡损失**：惩罚专家负载不均的辅助损失，形如 \(\alpha E\sum f_iP_i\)。

**专家塌缩（Expert Collapse）**：少数专家占据大部分 token，其余闲置。

**开关 Transformer**：Top-1 路由 + 负载均衡损失的经典工作。

**Aux-Loss-Free**：不用辅助损失，用动态偏置调路由器选路。

**动态偏置 \(b_i\)**：只加到选路打分，不加到最终权重。

| 对比项 | 辅助损失 | Aux-Loss-Free |
|---|---|---|
| 是否改主梯度 | 是 | 否 |
| 均衡手段 | 加惩罚项 | 负载反馈调偏置 |
| 超参 | α 需调 | 偏置步长需调 |
| 对精度的潜在影响 | α 大则伤 | 小 |

| 对比项 | \(f_i\) | \(P_i\) |
|---|---|---|
| 含义 | 实际分到比例 | 平均路由概率 |
| 可导 | 否 | 是 |
| 作用 | 加权项 | 梯度通道 |

> ⚠️ **这里会翻车**：把 \(f_i\) 也当可导量去反传（用 topk_indices 的梯度或近似）——它会污染路由的梯度语义；正确做法是 \(f_i\) 只做权重，梯度走 \(P_i\)。

*小结：负载均衡的核心矛盾是“\(f_i\) 不可导但要纠偏”——乘 \(P_i\) 正是为了找个可导的代理。*

---

### 五、举例走一遍

这一节用三个例子：正常、塌缩反例、偏置边界。

**例 1（正常）：均衡时的 aux loss。**

- E=8，f_i 全为 1/8，P_i 全为 1/8。
- \(\sum f_iP_i = 8\times1/64=1/8\)。乘 E=8 得 1。
- 不均衡：比如专家 0 分到 50%（f_0=0.5），P_0=0.5，其他均摊。
- 乘积和 >1/8，损失变大，梯度把 P_0 压下去。

**例 2（反例）：没有负载均衡。**

- 8 个专家，训练几轮后 f=[0.6,0.3,0.05,...]，其余接近 0。
- 算力浪费在 6 个闲置专家上；router 的梯度越来越集中在几个 logit 上。
- ❌ 这就是专家塌缩。
- ✅ 加 aux loss 或者动态偏置把流量拉回。

**例 3（边界）：Aux-Loss-Free 的偏置只用于选路。**

- 注意 `s_i + b_i` 只决定选谁；一旦选中，加权用的还是 softmax(s) 的原始概率，不是乘完偏置后的。
- 否则输出尺度会随偏置变化——这是常见的实现错误。
- 偏置按批更新（比如每个 batch 后过载减 γ、欠载加 γ），γ 太小均衡慢，太大会震荡。

*小结：正常验公式的归一化，反例说明塌缩，边界强调偏置“只用于选路”。*

---

### 六、代码

```python
# 1) 路由与重归一化
router_probs = F.softmax(self.gate(x_flat), dim=-1)          # [N, E]
topk_w, topk_i = torch.topk(router_probs, self.top_k, dim=-1)
topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)            # 选中的 K 个权重归一

# 2) 负载均衡损失：f 不可导、P 可导，二者相乘
one_hot = F.one_hot(topk_i, num_classes=E).float()            # [N,K,E]
f = one_hot.sum(dim=(0, 1)) / (N * self.top_k)                # 实际分配比例
P = router_probs.mean(dim=0)                                   # 平均路由概率
aux_loss = E * torch.sum(f.detach() * P)                       # 注意 f 不反传

# 3) 分发与加权累加
for e in range(E):
    tok_idx, k_pos = torch.where(topk_i == e)
    if tok_idx.numel() == 0: continue
    out = self.experts[e](x_flat[tok_idx])
    out_flat.index_add_(0, tok_idx, out * topk_w[tok_idx, k_pos].unsqueeze(-1))
```

三段说明。

第一段“重归一化”是为了让权重和为 1；K=1 时它就是 1，K>1 时是相对权重。

第二段 `f.detach()*P` 与直接写 `f*P` 在结果上一样（因为 f 本身没有计算图），但 `.detach()` 明确表达“这一项不传梯度”。乘积的意义是：用不可导的负载比例当权重，把梯度作用在可导的概率上。

第三段逐专家用 `index_add_` 累加——注意不是 `out_flat[tok_idx] +=`，那样会因索引重复而丢更新。`index_add_` 对重复索引做累加。

*小结：三处分别对应——权重归一、可导通道、重复索引累加。*

---

### 七、面试时怎么答

这一节给一个“前向三步 + 为什么相乘 + Aux-Loss-Free”的答法。

> 🎯 **面试落点**：说清 \(f_i\) 不可导、\(P_i\) 可导所以相乘；说清动态偏置只进选路不进加权。

**答题骨架，五句话**

1. 前向：展平成 [N,D]；gate 出 logits → softmax → topk；选中权重再归一化。
2. 分发：对每个专家取 `torch.where` 的 token，过专家网络，`index_add_` 加权累加到输出。
3. aux loss：\(L=\alpha E\sum f_iP_i\)；\(f_i\) 是 one-hot 统计的实际分配比例（不可导），\(P_i\)=probs.mean(0)（可导）。
4. 为什么相乘：用不可导的 \(f_i\) 当权重乘可导的 \(P_i\)，才能给 \(P_i\) 传梯度；均衡时取最小，不均衡时变大。
5. Aux-Loss-Free：去掉损失，给每个专家维护标量偏置 \(b_i\)，只加到选路打分 \(s_i+b_i\) 上，不参与加权；按负载反馈调 \(b_i\)（过载减、欠载加）。

一分钟口述参考：

“路由就是 linear 算 gate，softmax 得到每个专家概率，topk 选 K 个，选中的权重再归一化。分发时用 torch.where 找出选中每个专家的 token 和 k 位置，过那个专家的 MLP，再乘权重，用 index_add_ 累加回输出——必须是 index_add，因为一个 token 会被 K 个专家写。负载均衡损失是 alpha 乘 E 乘 sum f_i 乘 P_i，f_i 是实际分到的 token 比例，是不可导的，用 one-hot 统计归一化；P_i 是路由概率的均值，是可导的。为什么要相乘？因为 f_i 没梯度，它只能当权重，乘上可导的 P_i 才能把梯度灌给路由器，让它降低那些被挤爆的专家的概率。乘 E 是为了让全均匀时约为 1。DeepSeek-V3 的 Aux-Loss-Free 是干脆把损失去掉，给每个专家维护一个标量偏置 b_i，只加进 topk 选路的打分 s_i 加 b_i，最终加权不用它；每步看负载，过载就减小 b_i，欠载就增大，这样完全不会污染主语言模型的梯度。”

加分项：说“乘 E 把均匀点归一化为 1”；说“f 不可导但作权重、P 可导作通道”；说“index_add_ 防重复覆盖”；说“b_i 不进最终权重”。

听着不扎实的说法：说“加个负载均衡就行”却说不出公式；把 f 当可导量；把偏置加到最终权重上。

**追问 1：为什么乘 E？**

思路：均衡时 \(\sum f_iP_i=1/E\)，乘 E 归一化到 1，便于超参 α 解释。

**追问 2：K 选 2 时 aux 怎么定义？**

思路：路由负载按 K 个被选位置统计；也有的做法是按 token 层面是否选中。取决于实现，注意保持“总负载”一致。

**追问 3：Top-K 路由和全专家（稠密）的区别？**

思路：稠密每个 token 过所有专家，算力大；稀疏只走 K 个，参数多但激活少。

**追问 4：Aux-Loss-Free 会不会失衡？**

思路：靠偏置反馈回归；步长影响均衡速度和稳定性。DeepSeek-V3 的做法是每批根据负载调整，细节可看论文。

*小结：答好的标志是：公式、可导性、偏置范围三处都说清。*

---

### 八、常见误区

**误区一：f_i 和 P_i 都可以直接反传。**

实际是：f_i 由不可导的 topk 索引统计来；只有 P_i 可导。

**误区二：aux loss 是必须的。**

实际是：可以不用，用动态偏置。

**误区三：偏置也应加进最终加权。**

实际是：只用于选路打分，加权仍用原概率。

**误区四：输出累加用普通索引赋值。**

实际是：重复 token 会被覆盖，必须 index_add_。

*小结：四个误区分别对应可导性、必要性、偏置作用域、累加语义。*

---

### 九、知识索引

**所属位置**：Track `手撕·算法与实现`；Module `02.1.01 大模型架构研究`（[KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059)）。

**前置节点**：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）；`00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.1.01 大模型架构研究 | [KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059) | MoE 结构与负载均衡 |
| 02.1.03 预训练 | [KA-N-000061](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000061) | 训练稳定性与路由器塌缩 |
| 02.2.06 分布式训练系统 | [KA-N-000080](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000080) | 专家并行的背景 |

**相邻节点**：`02.1.11 模型适配与压缩`（[KA-N-000069](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000069)）；`02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）。

**相关题**：[`COD-001`](<../COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) GQA；[`COD-009`](<../COD/COD-009_纯 PyTorch 实现 RMSNorm + SwiGLU FFN 及其反向传播.md>) RMSNorm+SwiGLU；`INF` 组 MoE 推理。
