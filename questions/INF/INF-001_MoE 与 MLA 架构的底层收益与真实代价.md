---
id: "INF-001"
title: "MoE 与 MLA 架构的底层收益与真实代价"
companies: ["字节跳动", "腾讯"]
track: "推理引擎与算力"
type: "系统设计"
status: "已解析"
---

# INF-001｜MoE 与 MLA 架构的底层收益与真实代价

`字节跳动`　`腾讯`　`推理引擎与算力`　`系统设计`

## 原题信息

**题目背景**

腾讯混元 / 字节 Seed 大模型算法岗一面、二面高频题。

**情境、约束与附加信息**

候选人简历提及熟悉开源大模型（如 Qwen 系列、DeepSeek 系列）。面试官不满足于背诵“激活参数少、省显存”等表层结论，要求从**显存带宽瓶颈、分布式通信开销、以及工程落地复杂度**三个维度展开对比。

**具体题目**

1. 相比 Dense 模型，MoE（混合专家）的核心收益与隐性代价分别是什么？
2. DeepSeek 提出的 MLA（Multi-head Latent Attention）相比 GQA（Grouped-Query Attention）解决了什么根本问题？它引入了什么新的计算约束？

**参考答案**

* **MoE 的收益与代价**：
    * **收益**：在相同的单 Token 推理算力（FLOPs）预算下，大幅解耦了“模型知识容量（总参数量）”与“计算量（激活参数量）”，显著拉升 Scaling Law 的性价比上限。
    * **隐性代价**：① **显存容量墙**：尽管每次只激活少量专家，但所有专家权重仍需常驻显存，导致推理部署的最小卡数门槛飙升；② **All-to-All 通信瓶颈**：跨节点专家并行（EP）时，Token 路由分发会引入高昂的集合通信延迟；③ **负载不均与路由坍塌（Routing Collapse）**：若缺乏辅助负载均衡损失（Auxiliary-Loss-Free 策略或动态偏置调节），热门专家会成为长尾延迟瓶颈，冷门专家则训练不充分。
  * **MLA 相比 GQA 的破局点与约束**：
    * **核心突破**：长文本推理的真正瓶颈不是算力，而是解码阶段反复读取 KV Cache 带来的 **HBM 显存带宽墙**。GQA 通过多个 Query 共享一组 KV 来压缩缓存，但压缩率过高会导致表达能力明显掉点。MLA 通过**低秩联合压缩（Low-Rank Joint Compression）**，将 K 和 V 共同投影到一个极低维的潜在向量 $c_t^{KV}$ 中，推理时只需缓存这个极小的潜在向量，在同等显存占用下保留了接近 MHA 的表达能力。
    * **关键工程巧思与约束**：由于 RoPE（旋转位置编码）对位置敏感，无法直接吸收到低秩投影矩阵中，MLA 采用 **Decoupled RoPE（解耦旋转位置编码）**，额外分出一小部分携带位置信息的通道。此外，在推理时利用**矩阵吸收（Weight Absorption）**把升维矩阵合并到 $W^Q$ 和 $W^O$ 中，避免了显式还原 K/V 的显存开销——但这要求推理框架（如 SGLang、vLLM）专门定制底层算子（如 FlashMLA），工程适配门槛远高于标准 GQA。

---

## 解析

读者基础：知道 Transformer 的 Attention、MHA / GQA、FFN 与 KV Cache 是什么，看过 MoE 的“路由到 Top-K 专家”这一层但没算过它的显存和通信账。

### 一、这题在问什么

两个并列的问题：

1. 相比 Dense 模型，**MoE（Mixture-of-Experts，混合专家）** 的核心收益和隐性代价分别是什么？
2. DeepSeek 的 **MLA（Multi-head Latent Attention，多头潜在注意力）** 相比 **GQA（Grouped-Query Attention，分组查询注意力）** 解决了什么根本问题，又引入了什么新的计算约束？

面试官不想要“激活参数少、省显存”这种背概念的说法，他期望你从<mark>显存带宽、分布式通信、工程复杂度</mark>三个角度把账算出来。

> 💡 **一句话看懂**：MoE 用“多存、少算”换性价比——总参数大、每 token 只算一小部分，但所有权重都得装进显存且要跨卡搬运；MLA 用“存压缩后的潜在向量”换 KV Cache 体积——把缓存压到 GQA 的三成以下、接近 MHA 的表达力，但要求定制算子并且改变了 attention 的计算形态。

*小结：两个问题问的是同一件事的两面——长上下文推理里，容量与带宽，到底谁卡脖子。*

---

### 二、先看一个场景

这一节用两个真实的部署事故把问题立起来。

**场景 A（MoE 的显存墙）**：一个 671B 总参数、37B 激活的 MoE 模型（DeepSeek-V3 的公开规格）。老板看到“每个 token 只算 37B”，以为两张 141GB 显存的 H200（282GB）就够了。实际上推理必须把 **671B 全部权重**放进去：FP8 大约 671 GB，BF16 大约 1342 GB。要 FP8 全装下，至少要 5 张 141GB 的卡（实际还要留 KV Cache 和激活的空间，通常上 8 卡）。激活参数只决定“算多快”，总参数才决定“装几卡”。

**场景 B（KV Cache 的带宽墙）**：128K 上下文的 decode 阶段，每生成一个 token，GPU 要把所有历史 token 的 K、V 从 HBM 读一遍。GPU 算力再强，也是等数据从显存搬过来。这是典型的 Memory-bound（显存带宽受限）。把 KV 每个 token 的宽度从 32768 个元素压到 576 个，读流量就降为原来的 1.76%——MLA 的思路就是这条。

*小结：场景 A 说明 MoE 的代价在容量和通信；场景 B 说明 MLA 的收益在带宽和容量。*

---

### 三、一步步推出方案

这一节把两个问题各自拆开推。

#### 3.1 MoE：为什么能省钱，代价在哪

**第 1 步 · 动机：Scaling Law 里“参数量”和“计算量”本来是绑死的。**

Dense 模型参数量翻倍，每 token 的 FLOPs 也翻倍。想多存知识就得同时多花钱算。

**第 2 步 · 做法：把 FFN 拆成 N 个专家，每个 token 只选 Top-K 个。**

一个 token 只走 K 个专家，计算量约等于 K/N 的 FFN 参数；但整体存了 N 份。于是“知识容量”和“单 token 算力”解耦了。按 DeepSeek-V3 公开配置：每个 MoE 层 256 个路由专家 + 1 个共享专家，每 token 激活 8 个路由专家。

**第 3 步 · 代价 1：显存容量墙。**

所有 N 份专家权重都得常驻。仍以 DeepSeek-V3 为例：总 671B / 激活 37B，FP8 要 ~671 GB、BF16 要 ~1342 GB。这直接抬高部署的最小卡数与成本。

**第 4 步 · 代价 2：All-to-All 通信。**

专家分布在不同卡上（**专家并行 EP，Expert Parallelism**），每个 token 要被路由到别的卡上的专家算，再送回来。这是一次“按 token 动态去重排”的集合通信，不是规整的矩阵切分，在节点内 NVLink 尚可，跨节点走 InfiniBand 时延迟很敏感。算一笔账：一个 micro-batch 4096 个 token、Top-8、hidden 7168、BF16，则每个 MoE 层单方向要搬的 token 激活是

\[ 4096 \times 8 \times 7168 \times 2\text{ B} = 469\,762\,048\text{ B} \approx 448\text{ MiB} \]

而 DeepSeek-V3 有 58 个 MoE 层，dispatch 和 combine 各一次，这笔量还要乘上去。预填充阶段 token 多、量更大。

**第 5 步 · 代价 3：负载不均与路由坍塌。**

路由是学出来的：某个专家被选得多 → 拿到更多梯度 → 更擅长 → 被选得更多，冷门专家饿死。要加负载均衡手段：早期靠辅助损失（auxiliary loss），DeepSeek-V3 用的是**无辅助损失的负载均衡**——给每个专家记一个动态偏置，只影响“选谁”不影响最终加权，按负载过载/空闲微调偏置。

#### 3.2 MLA：GQA 的问题是什么，MLA 怎么解

**第 1 步 · 先回忆 GQA 干了什么。**

MHA 每个 head 有自己的一份 K、V。GQA 把 head 分成 G 组，同组共享一份 K、V。若 \(n_h=128\) 个 query head、\(d_h=128\) 维、GQA 取 \(G=8\)，每 token 每层 KV 元素数是 \(2 \times 8 \times 128 = 2048\)，是 MHA 的 \(2 \times 128 \times 128 = 32768\) 的 1/16。

**第 2 步 · GQA 的天花板在哪。**

组数 G 是离散旋钮：压得越狠，多个 query 被迫共享同一组 K/V，表达力受限会掉点；要保表达力就得 G 大，又要多占显存。**它是“在现有结构上砍维度”，不是在“保留信息的前提下压缩”。**

**第 3 步 · MLA 的做法：低秩联合压缩。**

不再给每个 head 存 K、V，而是先把 hidden state \(h_t\) 和一个下投影矩阵相乘，压成一个很小的潜在向量

\[ c_t^{KV} = W^{DKV} h_t,\quad c_t^{KV} \in \mathbb{R}^{d_c} \]

推理时**只缓存这个 \(c_t^{KV}\)**。需要算 attention 时，可以临时升维出 K、V：

\[ k_t^{C} = W^{UK} c_t^{KV},\qquad v_t^{C} = W^{UV} c_t^{KV} \]

DeepSeek-V2/V3 公开配置里 \(d_c = 512\)。每 token 每层的 KV 缓存 = 512 维（再加下面说的 RoPE 通道 64 维，合计 576），对应 MHA 的 32768 维——**约 1.76%，约 57 倍**；对应 GQA-8 的 2048 维——**28.1%**。DeepSeek-V2 论文报告相对同门 67B 的 KV Cache 减少 93.3%、最大生成吞吐提升 5.76 倍。

**第 4 步 · 约束 1：RoPE 不能被压进去。**

旋转位置编码对 Q 和 K 的相对位置做事，位置相关的旋转不能吸收进一个与位置无关的低秩投影里。MLA 的做法是**解耦 RoPE（Decoupled RoPE）**：额外拿一小段通道（每 head 64 维）专门走 RoPE，这部分不压缩，单独缓存。所以总缓存 = \(d_c + d_h^R = 512 + 64 = 576\)。

**第 5 步 · 约束 2：矩阵吸收，以及它带来的工程门槛。**

不显式还原 K/V 也能算 attention：把 \(W^{UK}\) 吸收进 \(W^{Q}\)、\(W^{UV}\) 吸收进 \(W^{O}\)。代价是 attention 里 query 的“有效维度”变大（从 \(d_h\) 量级变成 \(d_c+\) 分量级），每个 head 的注意力计算变重，且这是非标准算子——需要对 FlashAttention 一类内核做定制（比如 FlashMLA），vLLM、SGLang 等框架要专门适配。换成 GQA，任何标准的 attention kernel 都能直接跑。

```mermaid
flowchart LR
  subgraph MOE["MoE：每 token 只算 K 个专家"]
    T["token h"] --> R["Router<br/>Top-K 选专家"]
    R --> E1["专家 1"]
    R --> E2["专家 5"]
    R --> E9["专家 ..."]
    E1 --> S["加权求和"]
    E2 --> S
    E9 --> S
    S --> OUT1["输出"]
  end
  subgraph MLA["MLA：存潜在向量，不存整份 K/V"]
    H["hidden h_t"] --> C["c_t^KV = W^DKV h_t<br/>(d_c = 512)"]
    H --> P["RoPE 通道<br/>(64 维)"]
    C --> KV["缓存 c_t^KV + RoPE 通道<br/>= 576 维/token/层"]
    KV --> AT["attention 时<br/>矩阵吸收，不显式还原 K/V"]
  end
```

*小结：MoE 三步推出收益和三条代价；MLA 三步推出它比 GQA 压得更狠，代价是 RoPE 要解耦、矩阵吸收要定制算子。*

---

### 四、关键概念讲透

这一节把六个术语讲清：MoE、EP、负载均衡、GQA、MLA、矩阵吸收。

**MoE（混合专家）**：把 FFN 换成 N 个专家加一个路由器，token 只激活 Top-K 个专家。总参数与激活参数解耦。

**专家并行 EP（Expert Parallelism）**：不同专家放在不同 GPU 上，token 经 All-to-All 通信被送到对应专家所在卡上，算完再送回来。

**路由坍塌（Routing Collapse）**：路由器的选择越来越集中到少数专家，其余专家得不到训练。

**GQA**：n 个 query head 共享 g 组 K/V，KV 缓存缩小为 MHA 的 g/n。

**MLA**：用低秩联合压缩把 K、V 压成一个潜在向量，只缓存潜在向量；解耦一小段 RoPE 通道保留位置信息；用矩阵吸收在算 attention 时不还原完整 K/V。

**矩阵吸收（Weight Absorption）**：把升维矩阵 \(W^{UK}\) 与 \(W^{Q}\) 合并、\(W^{UV}\) 与 \(W^{O}\) 合并，让乘法先做在小维度的潜在向量上，不用显式生成大 K/V。

| 对比项 | MHA | GQA（G=8） | MLA（DeepSeek-V2/V3 配置） |
|---|---|---|---|
| 每 token 每层 KV 元素数 | 32768 | 2048 | 576（512 + 64 RoPE） |
| 相对 MHA 比例 | 100% | 6.25% | 1.76% |
| 相对 MHA 倍数（压缩） | 1× | 16× | 约 57× |
| 表达能力 | 最强 | 有损共享 | 低秩压缩，接近 MHA（论文结论） |
| 推理算子 | 标准 kernel | 标准 kernel | 需定制（FlashMLA 等） |

| 对比项 | Dense 模型 | MoE 模型 |
|---|---|---|
| 每 token 算力 | 与总参数成正比 | 只与激活参数成正比 |
| 显存占用 | 与总参数成正比 | 与总参数成正比（**一样**） |
| 部署最小卡数 | 由总参数决定 | 由总参数决定，且可能受专家分布约束 |
| 通信 | 张量并行为主 | 额外引入 All-to-All 专家并行 |
| 训练稳定性 | 较稳 | 要防路由坍塌 |

> ⚠️ **这里容易说错**：说“MoE 省显存”是错的。MoE 省的是**算力**（FLOPs / 每 token 要读的激活权重），**总权重占的显存一分不少**；省显存的是 MLA。

*小结：一张表记 KV Cache 压缩比，一张表把“省算力不等于省显存”钉牢。*

---

### 五、举例走一遍

这一节用三个算例把两张表算实。

**例 1（KV Cache 体积）：1M token、128 层的模型，各方案要多少显存。**

每 token 每层按 BF16（2 字节）算，128 层、1M token：

- MHA：\(10^6 \times 128 \times 32768 \times 2\text{ B} \approx 8.39\text{ TB}\)（按十进制；约 7.63 TiB）
- GQA-8：是 MHA 的 1/16 → 约 524 GB（512 GiB）
- MLA：是 MHA 的 \(576/32768\) → 约 147 GB（约 137 GiB）

同一个 1M 请求，MHA 在物理上就放不下，GQA 仍然要 8 张 80GB 级的卡才装得下 KV；MLA 压到百 GB 量级。这就是“长上下文首先撞上的是 KV Cache 的容量与带宽”。

**例 2（MoE 的显存）：DeepSeek-V3 的 671B 要几张卡。**

- BF16：\(671\times10^9 \times 2 \approx 1342\text{ GB}\)；每张 H200 141 GB → 光权重就要 10 张，超过单机 8 卡。
- FP8：约 671 GB；单机 8×141 GB = 1128 GB → 权重占去约 60%，余下给 KV Cache、激活和碎片缓冲。

反过来看算力：每 token 只激活 37B 参数，相当于用一个 37B Dense 模型的算力在跑一个 671B 的知识容量。这就是“解耦”。

**例 3（EP 通信量）：4096 token 的微批过一个 MoE 层。**

dispatch 方向 = \(4096 \times 8 \times 7168 \times 2\text{ B} \approx 448\text{ MiB}\)；combine 方向同样量级。58 个 MoE 层 → 单微批单前向总计约 \(448 \times 2 \times 58\text{ MiB} \approx 50.7\text{ GiB}\) 的跨卡流量（实际上会被计算掩盖，但跑在跨节点网络时就会成为瓶颈）。对比 Dense 模型只做张量并行的 AllReduce，MoE 的通信是“按 token 内容动态路由”的，量级和调度复杂度都更高。

*小结：例 1 算 KV 体积，例 2 算权重体积，例 3 算通信量——三笔账正好对上三种代价。*

---

### 六、不写代码，把两条结论推到边上

这一节不用代码，而是把“MLA 矩阵吸收到底省了什么”用公式走一遍。

**不吸收**：先算 \(k_t = W^{UK} c_t^{KV}\)（512→128×128），再算 \(q_{t}^{\top} k_j\)。

**吸收**：把 \(W^{UK}\) 乘进 \(W^{Q}\)，令 \(\tilde{W}^{Q} = W^{Q} W^{UK}\)，则

\[ q_t^{\top} k_j = \left(W^{Q} h_t\right)^{\top}\!\left(W^{UK} c_j^{KV}\right) = h_t^{\top} W^{Q\top} W^{UK} c_j^{KV} = \left(\tilde{W}^{Q} h_t\right)^{\top} c_j^{KV} = \tilde{q}_t^{\top} c_j^{KV} \]

右边对每个历史 token 只读缓存里的 \(c_j^{KV}\)（512 维），不再生成 K；同理 V 侧把 \(W^{UV}\) 吸收进 \(W^{O}\)，attention 权重乘完直接得到输出部分。**这就是“缓存里存的、读取的只有潜在向量”的原因。**

代价在两处：

- **算力变大**：\(\tilde{q}_t\) 的维度是 \(d_c\) 量级（512）而不是 \(d_h\)（128），每个 head 的 \(q^{\top} c\) 内积从 128 维变成 512 维，attention 计算量增大数倍——换来的是显存读取大幅减少，在 decode 阶段（带宽受限）是划算的，在 prefill 阶段（算力受限）就未必，所以工程上常 prefill 用“临时展开”、decode 用“吸收”，或直接为它写专用 kernel。
- **RoPE 吸不进去**：RoPE 矩阵 \(R\) 作用在 K 上，\(\tilde{W}^{Q}\) 左边乘不进一个与位置有关的旋转，所以位置通道单独走 64 维的分支。

*小结：核对一遍等式，就能明白“吸收”省的是显存带宽、加的是每 head 的计算维度，以及 RoPE 为何要解耦。*

---

### 七、面试时怎么答

这一节给两问各一份答题骨架。

> 🎯 **面试落点**：MoE 说“省算力不省显存 + 通信 + 路由不均”；MLA 说“GQA 是有损共享，MLA 是低秩压缩 + RoPE 解耦 + 矩阵吸收”。

**第一问（MoE），五句话**

1. 收益：把“知识容量（总参数）”与“单 token 计算量（激活参数）”解耦，同一份推理 FLOPs 下能做更大的模型，提升 Scaling Law 性价比。
2. 代价一——显存：所有专家都要常驻，部署最小卡数由总参数决定（DeepSeek-V3：671B 总参数、37B 激活）。
3. 代价二——通信：专家并行下 token 要 All-to-All 路由分发，量随 token 数与 Top-K 放大，跨节点时成瓶颈。
4. 代价三——负载不均：热门专家成尾延迟，冷门专家训练不足，需要辅助损失或 V3 的动态偏置（无辅助损失策略）来均衡。
5. 再加一句前提：路由有随机性，同一批里不同 token 走的专家不同，批内计算不规整，kernel 和调度更复杂。

**第二问（MLA），五句话**

1. 根本问题：长上下文 decode 受 HBM 带宽限制，瓶颈在反复读 KV Cache；GQA 靠减少 KV 组数压缩，压狠了掉表达力。
2. MLA 做法：对 K、V 做低秩联合压缩，只缓存 \(d_c=512\) 的潜在向量 \(c_t^{KV}\)，需要时再升维还原，压缩后仍接近 MHA 表达力。
3. 数字：每 token 每层从 MHA 的 32768 维、GQA-8 的 2048 维，降到 512+64=576 维；V2 报告 KV Cache 减 93.3%、吞吐 ×5.76。
4. 新约束一：RoPE 无法吸收进低秩投影 → 解耦出一段独立 RoPE 通道（每 head 64 维）单独缓存与计算。
5. 新约束二：推理时用矩阵吸收把升维矩阵并进 \(W^Q\)、\(W^O\)，避免显式还原 K/V，但这使 attention 形态非标准，需要定制算子（FlashMLA 等），框架适配门槛高于 GQA。

**追问 1：MoE 和 MLA 是两个正交的优化吗？能不能一起用？**

思路：能，DeepSeek-V2/V3 就是 MoE + MLA。一个压的是 FFN 的激活计算与容量，一个压的是 attention 的 KV 缓存。

**追问 2：MLA 的 decode 读带宽为什么是 576 不是 512？**

思路：要加解耦的 RoPE 通道（每 head 64 维）；若模型用了多个 head 的 RoPE 分支共享（DeepSeek 实现中 RoPE 部分是单个 head 共享），按配置存在差异，理解成“512 潜在 + 64 位置”即可。

**追问 3：小 batch 低 QPS 时 MoE 一定更快吗？**

思路：不一定。batch 小的时候 decode 是带宽受限，每 token 只读激活的权重，MoE 有优势；但所有专家权重仍要常驻显存，且小 batch 下每个专家的 batch 更小，GPU 利用率更低，需结合 batch 大小和 EP 切分评估。

*小结：两问各五句话，落在数字和约束上，不背形容词。*

---

### 八、常见误区

**误区一：MoE 省显存。**

实际是：省的是每 token 的计算量（激活参数），总参数全部常驻显存。

**误区二：MoE 的 Top-K 越大越好。**

实际是：Top-K 越大越接近 Dense，激活算力和通信量线性上涨；它是在固定激活预算下换知识容量的手段。

**误区三：MLA 就是“更激进的 GQA”。**

实际是：GQA 是共享已有 K/V 的分组，MLA 是重新参数化为低秩潜在向量，表达力与代价都不同；且 MLA 的收益来自“缓存维度大降 + 矩阵吸收”。

**误区四：MLA 一定全面优于 GQA。**

实际是：MLA 需要定制算子并改变计算形态，在训练/小模型或短上下文场景收益不明显，适配成本高。

*小结：四个误区，分别踩在容量、Top-K、压缩方式、适用场景上。*

---

### 九、知识索引

**所属位置**：Track `推理引擎与算力`；Module `02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）。

**前置节点**：`01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）；`02.1.01 大模型架构研究`（[KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | MLA、KV Cache、批内调度 |
| 02.1.01 大模型架构研究 | [KA-N-000059](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000059) | MoE、MLA 架构设计 |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | KV Cache 压缩与带宽 |
| 02.2.05 并行计算 | [KA-N-000079](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000079) | 专家并行 All-to-All 通信 |

**相邻节点**：`01.2.01 生成式 AI 基础`（[KA-N-000043](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000043)）；`02.2.19 资源管理与成本优化`（[KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093)）。

**相关题**：[`INF-002`](<../INF/INF-002_百万级上下文推理的显存与延迟破局.md>) 百万级上下文的显存与延迟；[`INF-005`](<../INF/INF-005_vLLM PagedAttention 显存调度与高负载抢占权衡.md>) PagedAttention 显存调度；[`INF-008`](<../INF/INF-008_FP8 与 NVFP4 低比特量化及激活值离群点难题.md>) FP8 与 NVFP4 低比特量化。

**参考资料**：DeepSeek-V2 技术报告（arXiv:2405.04434）关于 MLA 与 DeepSeekMoE 的描述、DeepSeek-V3 技术报告（arXiv:2412.19437）关于 671B/37B 与无辅助损失负载均衡的描述，以及 DeepSeek-V2 模型卡公开的 93.3% KV Cache 降幅与 5.76× 吞吐数字。
