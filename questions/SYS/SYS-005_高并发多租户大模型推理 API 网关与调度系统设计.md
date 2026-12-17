---
id: "SYS-005"
title: "高并发多租户大模型推理 API 网关与调度系统设计"
companies: ["Anthropic"]
track: "平台与系统"
type: "系统设计"
status: "已解析"
---

# SYS-005｜高并发多租户大模型推理 API 网关与调度系统设计

`Anthropic`　`平台与系统`　`系统设计`

## 原题信息

**题目背景**

Anthropic — System Design（2026 年 11 月公开原题：“Design an API that serves a large model to many customers, with batching, queuing and fair limits.”）。

**情境、约束与附加信息**

面向数十万外部企业与个人开发者提供大模型推理 API，流量包含高优先级实时交互（SLA 严苛）和低优先级异步批处理。GPU 算力昂贵且有显存上限，需要端到端设计从外部接入网关到底层推理引擎的**排队、动态批处理、KV Cache 路由和公平限流**架构。

**具体题目**

请画出/描述端到端系统架构，重点拆解：**智能路由（Prefix-Aware Routing）、Continuous Batching 与排队过载保护（Load Shedding）、以及多维度公平限流**。

**参考答案**

* **1. 边缘接入与多维公平限流层（API Gateway）**：
    * 实行三维限流：**RPM（每分钟请求数）+ ITPM（输入 Token/分）+ OTPM（输出 Token/分）**，同时针对单个大客户设置最大并发在途数（In-Flight Concurrency Limit）。
    * 采用 **Token Bucket + 租户级公平队列（DRR/Priority Queue）**：在网关与调度层之间，绝不把所有客户塞进单一全局 FIFO 队列，而是按 `Tier（Enterprise / Pro / Free）+ Tenant` 分桶排队，防止单个客户突发洪峰拖垮全局 P99 延迟。
  * **2. 缓存感知智能路由层（KV-Cache-Aware Router）**：
    * 传统负载均衡（Round-Robin）会把同一个多轮对话或同一个 System Prompt 的请求打散到不同 GPU 节点，导致前缀缓存命中率暴跌。
    * 路由层维护轻量级全局前缀树索引（或基于前缀哈希的一致性哈希 + 负载加权，如 **vLLM Router / SGLang Router**），在兼顾节点负载水位的前提下，优先将共享长前缀的请求路由至已缓存对应 KV Block 的 GPU 副本，直接将 TTFT 压缩 70%+。
  * **3. 推理调度层（Continuous Batching + Chunked Prefill）**：
    * 摒弃传统静态批处理（Static Batching，必须等 Batch 里最长那条生成完才能释放整批），采用 **Iteration-Level Continuous Batching**（每步解码结束立刻踢出完成的请求并塞入新请求）。
    * 结合 **Chunked Prefill**，将超长输入切块与 Decode 请求混批调度，平衡算力利用率与尾延迟。
  * **4. 过载保护与优雅降级（Adaptive Load Shedding）**：
    * 实时追踪各队列的预估等待时间（Estimated Queueing Time）。一旦新请求预计等待超过客户设置的 `timeout` 或 SLA 阈值，**在队列入口直接快速失败返回 `429/503` + `Retry-After` 响应头**，绝不让注定超时的死请求占着 GPU 算力空跑（防止死亡螺旋）。

---

## 解析

读者基础：了解 API 网关、限流、Kubernetes 的基本概念；知道“显存里存 KV Cache”，但没串过“路由—批处理—限流—过载保护”这条推理服务链路。

### 一、这题在问什么

为数十万外部企业/个人开发者设计**多租户大模型推理 API 网关与调度系统**。流量分两类：高优实时交互（SLA 严）与低优异步批处理；后端 GPU 贵、显存有限。要求给端到端架构，并重点拆解三块：

1. **多维度公平限流**（RPM、输入/输出 TPM、在途并发数，按 Tier/Tenant 分桶）；
2. **Prefix-Aware Routing（前缀感知路由）**：把共享长前缀的多轮对话/同一 System Prompt 的请求打到已缓存该前缀 KV 的副本上；
3. **Continuous Batching 与过载保护（Load Shedding）**：迭代级调度 + 排队预估等待超 SLA 就快速失败。

<mark>这题的核心矛盾是：GPU 是稀缺且离散的资源，而限流按“请求”或“token 计数”是连续量——中间必须有一座桥，把“原子级的配额”映射到“GPU 能稳定吃下的调度单元”，同时让 KV 缓存命中率尽量高</mark>。

> 💡 **一句话看懂**：入口三维限流 + 租户级公平队列（DRR/优先级）决定“谁能进”；前缀感知路由决定“进哪个副本”；迭代级连续批处理决定“GPU 怎么把不同长度的请求混着吃”；等待时间预估 + 快速失败决定“进来也来不及时就别进”。

*小结：限流管入口公平、路由管 KV 复用、批处理管 GPU 利用率、过载保护管不崩。*

---

### 二、先看一个场景

这一节把三类故障摊开。

- **单 FIFO 限流的故障**：全平台一个队列、按到达顺序——一个客户突发 500 个 32K 请求，把整个集群堵死，其他 10 万客户的短请求全部排队超时（公平问题，参见 SYS-004 的 DRR）。
- **Round-Robin 路由打散 KV**：同一个多轮对话连续 20 轮、同一企业客户共享的 8K System Prompt——若被随机打到 16 张卡上，**每次都要重新 prefill 这 8K 前缀**；本可命中的 KV 缓存命中率骤降，TTFT 从几十毫秒涨到 130 ms 级。
- **静态批处理的浪费**：batch 内 8 个请求长度 200 到 2000 不等，静态批要等最长的跑完才收下一批，短请求的槽位全程空等；实测 8 条长度 \(200,300,500,800,1200,1500,1800,2000\)，总槽位数 \(8\times2000=16000\)，实际有效 token 8300，**空转 48.1%**。
- **过载的死亡螺旋**：GPU 被打满、队列越积越长、新请求还在进；每个请求都占着 KV 与槽位直到超时被客户端断开，但服务端可能还在算——有效算力全花在“注定超时的请求”上。

*小结：四个场景分别对应限流、路由、批处理、过载四块设计。*

---

### 三、一步步推出方案

#### 3.1 第一块：多维度公平限流

**第 1 步 · 网关按四个维度限额（缺一不可）。**

- **RPM**：每分钟请求数——防请求数过密的控制面/小包攻击；
- **ITPM**：每分钟输入 token——**prefill 成本**由它决定；
- **OTPM**：每分钟输出 token——**decode 成本**由它决定（decode 是最贵、最占显存的阶段）；
- **最大在途并发（In-Flight Concurrency Limit）**：防单个客户开 1 万个 SSE 连接把 KV 显存与连接数吃光。

**第 2 步 · 单令牌桶不够，要组合。**

每个维度一个 token bucket（容量=突发额度，补充速率=配额/60 秒），按 **Tier（Enterprise / Pro / AI）→ Tenant** 两级分桶；桶状态放集中低延迟存储（如 Redis 原子脚本/本地租约，参见 SYS-001）以支撑多网关实例的一致性。

**第 3 步 · 入口之后是租户级公平队列。**

不能全局单 FIFO：每个 Tenant 一个（或每 Tier 一个加权）队列，调度用 **DRR（赤字轮询）或加权优先级队列**，按 token 成本扣预算；Enterprise 可配更高权重与更短 SLA 队列，Pro/AI 排在低优队列——**和 SYS-004 的调度器同一套逻辑**。

**第 4 步 · 限流与调度要闭环。**

入口放行只是“记账”；调度端要在真正开始 prefill 时再次确认配额（尤其 ITPM/OTPM 预扣 prompt + `min(max_tokens, p90)`），避免排队期间配额被别的小请求花光导致“放了进不来”。

#### 3.2 第二块：Prefix-Aware Routing（前缀感知路由）

**第 5 步 · 问题本质。**

Prefill 的计算量是 \(O(n^2)\) 的注意力和 \(O(n)\) 的 MLP，**共享前缀（System Prompt、多轮对话历史、少样本示例）如果能复用 KV，就省掉整段 prefill**。Round-Robin 会把这个机会打散。

**第 6 步 · 路由层的轻量全局前缀索引。**

两种常见做法，可叠加：
- **前缀树索引**：把请求的 token 序列按块（如 16/64 token 一块，与 PagedAttention 块对齐）取前缀哈希，查“哪些副本已缓存此块”；
- **一致性哈希（按前缀哈希）**：同一前缀稳定落到同一组副本，KV 随副本局部性命中；
- 再叠加**负载加权**：候选副本里选“已有块最多 + 当前负载较低”的，防止热门前缀把单卡打爆。

工程上可参考 vLLM Router / SGLang Router 的开源思路（RadixAttention 类前缀缓存管理 + 路由）。

**第 7 步 · 命中收益怎么算（数字见第五节）。**

8K 共享前缀命中后，prefill 的 8K token 计算全免，TTFT 可压缩 70% 以上；KV 显存代价：每 token 的 KV 大小要按模型 GQA 配置算，8K token 量级是 GiB 级——因此**副本的 KV 池必须给前缀缓存区留出容量，并做 LRU 淘汰**。

#### 3.3 第三块：Continuous Batching 与过载保护

**第 8 步 · Iteration-level Continuous Batching。**

传统静态批等到“整批最长请求结束”才补新请求；连续批处理**每一步 decode 结束就检查一次**：已完成的请求立刻踢出释放槽位与 KV，新到达的请求立刻填进去——GPU 不再为短请求等长请求。

**第 9 步 · Chunked Prefill 混批。**

超长输入（32K）一次性 prefill 会长时间独占 GPU，把正在 decode 的请求的 TPOT 拉爆。把长 prefill 切成块（如 512/2048 token），与 decode 请求拼在同一批里：**大请求慢慢填、小请求持续出字**，首字延迟略升但尾延迟与吞吐都更好。

**第 10 步 · 排队过载保护（Load Shedding）。**

调度器实时统计每个队列的**预估等待时间**（队列长度 × 平均服务时间，或直接用 Little 定律 \(W=L/\lambda\)）。当新请求的**预计等待时间 > 客户 timeout / SLA** 时，**在队列入口直接快速失败**：返回 `429 Too Many Requests` 或 `503` + `Retry-After`，不再让它在队列里占名额等死。

**第 11 步 · 为什么不排队等？**

因为一个注定超时的请求在被取消前会占据队列位置与（若已分配）KV 显存；客户端超时重试又会放大流量形成死亡螺旋。**早失败让客户端去退避/换路由，比晚失败健康得多**。

```mermaid
flowchart LR
  C["客户端 SDK / API"] --> GW["API 网关集群"]
  GW --> RL["四维限流<br/>RPM / ITPM / OTPM / 在途并发"]
  RL --> Q["租户级公平队列<br/>Tier/Tenant 分桶 + DRR"]
  Q --> PK["前缀感知路由器<br/>Radix / 前缀哈希索引 + 负载加权"]
  PK --> W1["推理副本 1<br/>PagedAttention + 前缀 KV 块"]
  PK --> W2["推理副本 2"]
  PK --> W3["推理副本 N"]
  W1 --> CB["Continuous Batching 调度器<br/>迭代级踢出/补入 + Chunked Prefill"]
  Q --> LS["等待时间预估<br/>超 SLA → 429/503 + Retry-After"]
  CB --> STR["SSE / 流式回传"]
  STR --> C
  CB --> OB["KV 池 LRU + 前缀块索引上报"]
  OB --> PK
```

> ⚠️ **四维限流里最常被忽略的是 OTPM 与在途并发**：只限 RPM/ITPM，一个客户要“max_tokens=128k”就能把显存吃满；只限 token 不限并发，长连接的 SSE 能把网关连接数与 KV 吃穿。

*小结：入口四维限流、租户级 DRR、前缀感知路由、迭代级连续批处理、等待预估快速失败——三块重点其实都围绕“把 GPU 的时间花在能交付的请求上”。*

---

### 四、关键概念讲透

这一节讲清六个概念：四维限流、DRR 队列、Prefix-Aware Routing、Continuous Batching、Chunked Prefill、Load Shedding。

**四维限流（RPM/ITPM/OTPM/In-flight）**：请求控制面密度、输入算力、输出算力、以及瞬时资源占用四个维度各自独立配额，任一维超限即 429。

**DRR 租户公平队列**：按租户权重分配 token 预算的轮询调度（细节见 SYS-004），保证大租户不饿死小租户。

**Prefix-Aware Routing**：用前缀哈希/前缀树索引，把共享长前缀的请求路由到“已经缓存了对应 KV 块”的副本，用局部性换 prefill 计算。

**Continuous Batching**：以 decode step 为粒度动态管理批，请求完成即出、新请求即入。

**Chunked Prefill**：把长 prefill 切块并与 decode 混批，避免长输入打断正在出字的请求。

**Load Shedding**：根据预估排队时间，在入口拒绝“来不及服务”的请求并告知重试时间。

| 机制 | 解决什么 | 关键参数 | 失败模式（没做的后果） |
|---|---|---|---|
| 四维限流 | 谁被允许进入 | RPM/ITPM/OTPM/并发 | 单客户打满资源 |
| DRR 队列 | 进入后谁先走 | quantum/weight | 大租户饿死小租户 |
| 前缀感知路由 | 省 prefill | 前缀块/负载权重 | 缓存命中率暴跌 |
| Continuous Batching | GPU 不空等 | 批大小/step | 静态批空转约 48% |
| Chunked Prefill | 尾延迟与吞吐 | 块大小 | 长输入拖爆 TPOT |
| Load Shedding | 不进入死亡螺旋 | SLA/预估等待 | 全员超时、重试放大 |

*小结：六个概念一条链：入口管公平、路由管复用、批处理管利用率、切块管尾延迟、过载保护管不雪崩。*

---

### 五、举例走一遍

这一节用四个算例。

**例 1（四维限流怎么算速）：**

某 Enterprise 客户配额 TPM=2,000,000、RPM=1000。假设平均每条请求输入 1500 token：token 桶补充速率 \(2{,}000{,}000/60=33{,}333\) token/s，合 \(33{,}333/1500\approx22.2\) 条/s，即 1333 条/分钟——但 RPM 只有 1000，所以**实际被 RPM 卡住**；若客户请求变长到 3000 token，则 token 速率掉到 666 条/分钟，**被 ITPM 卡住**。四维限流的意义就是：不管请求长短、输出多少，总有一维在管。

**例 2（前缀命中的 TTFT 账）：**

一个 8K token 的共享 System Prompt：
- 未命中：预填充 8K token，设副本有效 prefill 吞吐 60k token/s → 仅 prefill 就是 \(8192/60000\approx136.5\) ms，加上首 token 解码与开销 TTFT 约 180–200 ms；
- 命中：跳过 8K prefill，只算剩余 prompt 与首 token，TTFT 约 40–60 ms；
- 压缩比约 \(1-50/200=75\%\)，即 70%+；若 32 个并发会话共享前缀，省下的 prefill 算力直接变成吞吐。
- KV 显存：按 GQA 配置（32 层、8 个 KV 头、head dim 128、BF16）算，每 token KV 约 \(32\times8\times128\times2\times2=131{,}072\) B = 128 KiB，8K token 就是 **1 GiB**；所以前缀缓存池要预留显存并按 LRU 淘汰。注意：KV 从 HBM 读 1 GiB 在 2 TB/s 下约 0.57 ms，**省的是 prefill 算力，不是读盘时间**。

**例 3（连续批处理 vs 静态批）：**

8 条长度 \(200+300+500+800+1200+1500+1800+2000=8300\)，静态批槽位数 \(8\times2000=16000\)，GPU 有效利用率 \(8300/16000=51.9\%\)，空转 48.1%（约 7700 个 token 槽位时长）。连续批处理下，200 的请求 200 步后就腾出槽给新请求，**同样时间能多服务近一倍请求**。

**例 4（Load Shedding 阈值）：**

SLA 要求排队等待 ≤ 2 s；当前队列有 60 个请求，到达率 \(\lambda=20\) 条/s（稳态下 Little 定律 \(W=L/\lambda=60/20=3\) s）。新请求预计要等 3 s > 2 s → **直接 429，`Retry-After: 2`**；若等到它自己超时，它会在队列里占 3 s 还失败，并触发重试。60/20=3 s 也对应当前队列若继续以 20/s 消化需要 3 s。

*小结：四例分别验证“四维限流谁在卡”“前缀命中省 70%+ TTFT、8K KV 需 1 GiB”“静态批空转 48%”“等待预估 > SLA 就快速失败”。*

---

### 六、不走代码，把“配额与等待”算一遍

这一节不写代码，用三个式子钉住参数。

**（1）可持续请求速率。**

\[
r_{\text{req}}=\min\left(\frac{\text{RPM}}{60},\ \frac{\text{ITPM}/60}{\bar n_{\text{in}}},\ \frac{\text{OTPM}/60}{\bar n_{\text{out}}},\ \frac{C_{\text{inflight}}}{\bar T_{\text{dwell}}}\right)
\]

前例 rpm=1000→16.7 条/s、ITPM 33,333/1500=22.2 条/s；若 OTPM=500,000 且平均输出 500 token，则 \(8333/500=16.7\) 条/s——**此时 RPM 与 OTPM 同时打满**。在途并发是第四道闸：若每请求平均占用 10 s、并发上限 \(C=200\)，则 \(200/10=20\) 条/s，比前两道松，就轮到前面那道卡。四维取最小值的关键含义是：**客户改请求长度会改变瓶颈维度，必须四个维度都盯住**。

**（2）token 桶的突发与预扣。**

每个请求进入时按 \(\text{prompt}+\min(\text{max\_tokens},p_{90})\) 预扣，结束时按实际用量结算差额。例：prompt 1500、`max_tokens=4096`、历史 \(p_{90}=600\) → 预扣 \(1500+600=2100\)；若客户把 `max_tokens` 写 32K 也不按其预扣，而是按 \(p_{90}\) 封顶，否则会把桶瞬间扣穿。预扣保证“已放行的请求一定还得起”，余量在完成后多退少补。

**（3）前缀命中率与路由收益。**

设平台到达速率 \(\lambda=100\) 条/s，其中 60% 的请求共享一段 8K 前缀。若路由随机打散，命中率可能只有 5%；前缀感知路由后可到 90%。命中一次省 136.5 ms 的 prefill 计算，每秒省下的 prefill 算力为 \(100\times0.6\times0.9\times0.1365\approx7.37\) GPU·秒/秒，约合 **7.4 张卡当量的 prefill 算力**（实际 prefill 与 decode 会重叠，还受非共享部分影响，这里只作量级估算）。方向很明确：**前缀复用是靠路由这个几乎零算力成本的动作，换来真金白银的 prefill 算力**。

*小结：三个式子回答“能放多少、预扣多少、前缀值多少”。*

---

### 七、面试时怎么答

这一节给可复述骨架。

> 🎯 **面试落点**：架构讲五层（网关四维限流 → 租户 DRR 队列 → 前缀感知路由 → 执行单元连续批处理/Chunked Prefill → 等待预估快速失败）；三块重点各自带一个数字（四维配额会互相卡；8K 前缀命中省 70%+ TTFT；静态批空转 48% / 等待 3s > 2s SLA 就 429）。

**主问（端到端架构与三块重点）**

1. 入口：API 网关做 RPM/ITPM/OTPM/在途并发四维 token bucket，Tier→Tenant 两级分桶；全局单 FIFO 不行，入租户级 DRR/加权优先级队列，按 token 成本扣预算（细节同 SYS-004）。
2. 路由：维护轻量前缀索引（前缀块哈希树或一致性哈希 + 负载加权），优先把共享长前缀请求发到已缓存对应 KV Block 的副本；TTFT 可压 70%+；KV 池留前缀区 + LRU。
3. 执行：Iteration-level Continuous Batching（每步结束踢完成、补新来）+ Chunked Prefill 把超长输入切块与 decode 混批，避免长输入拉爆 TPOT。
4. 过载保护：实时估计每队列等待时间（\(W=L/\lambda\)），新请求预计等待 > SLA/timeout 就在入口快速失败 429/503 + `Retry-After`，防死请求占 GPU 形成死亡螺旋。
5. 可观测：TTFT/TPOT 分位、队列等待、前缀命中率、429 率、每租户 token 消耗与单位配额成本。

**追问 1：** 400 多个网关节点怎么保证桶状态一致？

答：本地租约批量扣减（每网关向中心预领一段配额，如 50k token 租约）+ Redis 原子脚本兜底；允许少量超发（如 2%–4%），精确值以流式终态结算（见 SYS-001）。

**追问 2：** 前缀路由会不会造成热点？

答：会。要“命中块数 vs 副本当前排队/ KV 使用率”加权打分；主副本水位超阈值就只路由不在该副本的新副本，宁可牺牲一点命中换负载均衡。

**追问 3：** Chunked Prefill 会拉高 TTFT 吗？

答：会拉高长请求自己的 TTFT（分块嘛），但显著改善正在 decode 请求的 TPOT 尾延迟，总体吞吐更高；块大小可调，实时高优请求优先不切块。

**追问 4：** 为什么不把 OTPM 按 max_tokens 预扣？

答：客户常写很大 max_tokens 但实际输出短；按 `min(max_tokens, p90)` 预扣、终态多退少补，否则配额被“不敢写小”的客户误伤。

**追问 5：** 429 和 503 什么时候用哪个？

答：配额/限流类拒绝用 429（带 Retry-After 与限额维度信息）；实例后端暂时不可用/抢占/滚动重启用 503。过载保护两者都可用，一般不循环重试同一被拒请求。

*小结：五层架构 + 三块重点带数字 + 五个追问（一致性、热点、尾延迟、预扣、状态码）。*

---

### 八、常见误区

这一节列四个误区。

**误区一：只做 RPM 限流。**

一个客户用 32K 输入、128K 输出、开 500 个并发就能把 GPU 打满；必须四维一起限，且预扣口径要合理。

**误区二：路由只要 Round-Robin 就行。**

会把同前缀请求打散、KV 缓存命中率暴跌；Prefix-Aware Routing 是能直接省 prefill 算力的免费午餐，但要配负载加权防热点。

**误区三：过载了就排更长的队。**

排长队会让请求全部超时、重试放大、有效算力为 0；要按 SLA 预估等待、入口 fast-fail，客户端退避。

**误区四：连续批处理能一劳永逸。**

长 prefill 不切开会把 decode 的 TPOT 拉爆；要 Chunked Prefill，并对实时高优请求设保护阈值。

❌ 全局一个 FIFO 队列 + 只限 RPM + Round-Robin 路由　✅ 四维限流 + 租户 DRR + 前缀感知路由 + 连续批处理/Chunked Prefill + 等待预估 fast-fail

*小结：四个误区对应限流不完整、路由不感知前缀、过载不让退、批处理不分块。*

---

### 九、知识索引

**所属位置**：Track `平台与系统`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）/ `02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）。

**前置节点**：`02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）；`02.2.19 资源管理与成本优化`（[KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | API 网关、多维限流 |
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | 连续批处理、Chunked Prefill |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | 前缀 KV 缓存、TTFT |
| 02.2.16 AI 基础设施可观测性 | [KA-N-000090](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000090) | 等待时间、SLO 指标 |

**相邻节点**：`SYS-001` Token 级限流与流式计费；`SYS-004` DRR 调度器；`SYS-003` 弹性调度。

**相关题**：[`SYS-001`](<../SYS/SYS-001_全球分布式 LLM API 的 Token 级限流与流式计费系统设计.md>)、[`SYS-004`](<../SYS/SYS-004_多租户 LLM 请求的赤字轮询公平调度器.md>)、[`SYS-002`](<../SYS/SYS-002_端到端全双工实时语音与视频流交互架构.md>)（音视频流式）；[`INF-005`](<../INF/INF-005_vLLM PagedAttention 显存调度与高负载抢占权衡.md>) PagedAttention 分页块。

**参考资料**：OpenAI API 的 Rate Limits 多维口径公开文档（RPM/TPM/并发）；vLLM Continuous Batching、PagedAttention 与 chunked prefill 公开论文/文档；SGLang RadixAttention 与路由公开文档；Little 定律排队论教材。
