---
id: "INF-005"
title: "vLLM PagedAttention 显存调度与高负载抢占（Preemption）权衡"
companies: ["字节跳动", "月之暗面"]
track: "推理引擎与算力"
type: "机制追问"
status: "已解析"
---

# INF-005｜vLLM PagedAttention 显存调度与高负载抢占（Preemption）权衡

`字节跳动`　`月之暗面`　`推理引擎与算力`　`机制追问`

## 原题信息

**题目背景**

月之暗面（Kimi）/ 字节跳动 AI Infra 岗二面。

**情境、约束与附加信息**

在线大模型推理服务采用 Continuous Batching（连续批处理）+ PagedAttention。高峰期海量长上下文请求涌入，GPU 上用于存放 KV Cache 的物理 Block 池瞬间耗尽，新生成的 Token 无处安放。

**具体题目**

1. PagedAttention 是如何消除传统推理框架中显存的内部碎片与外部碎片的？它还带来了什么额外红利？
2. 当显存彻底打满触发抢占（Preemption）时，vLLM 提供的 **`Swapping`（换出至 CPU 内存）** 与 **`Recomputation`（丢弃 KV Cache 后续重算）** 两种策略该如何抉择？各自受限于什么硬件瓶颈？

**参考答案**

* **1. PagedAttention 的碎片消除与衍生红利**：
    * **传统痛点**：推理前无法预知输出长度，只能按 `max_seq_len` 一次性预分配连续显存，导致大量未用到的预留空间浪费（**内部碎片**）以及不同长度请求释放后留下的零散空洞（**外部碎片**），显存利用率常不足 40%。
    * **分页机制**：借鉴操作系统虚拟内存分页思想，将 KV Cache 切分为固定大小的 Block（如每个 Block 存 16 个 Token）。逻辑上连续的序列映射到物理上**非连续的显存块**，通过 `Block Table` 维护映射关系，且**按需动态分配**。外部碎片归零，内部碎片被严格限制在最后一个未满的 Block 内（平均仅浪费半个 Block，显存利用率提升至 96%+）。
    * **衍生红利（Copy-on-Write 显存共享）**：支持 Beam Search、Parallel Sampling（如 GRPO 一次采样 16 条回答）以及跨请求的公共系统前缀（Prefix Caching）——多个序列直接共享同一批只读物理 Block，仅在分叉生成不同 Token 时触发写时复制（CoW）。
  * **2. 抢占策略抉择：`Swapping` vs `Recomputation`**：
    * **`Swapping`（换出到 Host DRAM）**：
      * **瓶颈**：受限于 **PCIe 带宽**（PCIe Gen4 x16 双向约 32–64 GB/s）。
      * **适用场景**：当 Block Size 较大、模型参数量大但序列极长（重算成本高），且 GPU 算力已完全打满而 PCIe 带宽较宽裕（如 Grace-Hopper 的 NVLink-C2C 互联）时更划算。
    * **`Recomputation`（直接丢弃 KV Cache，等腾出显存后把已生成的 Token 拼回 Prompt 重新做一次 Prefill）**：
      * **瓶颈**：受限于 **GPU 计算算力（FLOPs）**。
      * **适用场景**：在绝大多数标准 PCIe 服务器上，**Recomputation 反而通常是默认且更快的策略**！因为把已生成的 Token 拼成序列重新 Prefill 是高度并行的计算密集型操作，现代 GPU 算力极强，重算几千个 Token 的耗时往往远低于通过慢速 PCIe 把几 GB 的 KV Cache 来回拷贝两趟的耗时。
    * **防饥饿机制**：调度器需配合 **Chunked Prefill** 与**最大等待老化权重（Aging Priority）**，防止被抢占的长请求反复让路给源源不断的新短请求而永久饿死。

---

## 解析

读者基础：知道 Continuous Batching 是什么、KV Cache 是每个请求一份的显存，知道操作系统分页的大概思想，没细想过“显存打满之后会发生什么”。

### 一、这题在问什么

在线推理服务用了 Continuous Batching + PagedAttention。高峰期长上下文请求涌入，KV Cache 的物理 Block 池瞬间耗尽，新生成 token 无处安放。两个问题：

1. PagedAttention 怎样消除传统框架的**内部碎片**与**外部碎片**？还带来什么额外红利？
2. 显存打满触发**抢占（Preemption）**时，vLLM 的 **Swapping（换出到 CPU 内存）** 和 **Recomputation（丢弃 KV，之后重算）** 该怎么选？各自被什么硬件瓶颈卡住？

考查点：<mark>把“显存分配”当操作系统分页问题来理解，把“抢占策略”当带宽与算力的取舍来算账</mark>。

> 💡 **一句话看懂**：PagedAttention 把 KV 切成固定大小的块、按需分配、用块表把逻辑连续映射到物理离散，外部碎片归零、内部碎片只剩最后半块；抢占时 Swapping 吃 PCIe 带宽、Recomputation 吃 GPU 算力，谁快要看“每 token 的 KV 字节 ÷ PCIe 带宽”与“每 token 的计算 FLOPs ÷ 有效算力”谁更小。

*小结：前半题是分页，后半题是带宽 vs 算力。*

---

### 二、先看一个场景

这一节算一笔显存账。

一个 80 层、GQA 8 组、128 维 head、BF16 的 70B 量级模型，每个 token 的 KV Cache 是 \(2\times8\times128\times80\times2\text{ B}=327\,680\text{ B}\approx320\text{ KiB}\)。

**传统预分配**：框架不知道一条请求最终会输出多少 token，只能按 `max_seq_len`（比如 4096）一次性预留：一条请求先占 4096 × 320 KiB = **1.25 GiB**，哪怕它最后只生成 200 个 token。一张 80 GB 卡扣掉权重、激活只剩二三十 GB 给 KV，结果能同时容纳的请求数被“最坏情况”绑死，**大量预留从未被用到的空间就是内部碎片**；而请求长短不一，结束后留下的空洞大小不一、又拼不回去，**就是外部碎片**。vLLM 论文的观察是：已有系统的 KV 显存里 **60%–80% 被浪费**（有效利用率只有两到四成）。

**打满之后**：Block 池耗尽，running 队列里每条序列每步都要写一个新 token 的 KV，写不进去就必须有人让出——这就是抢占。

*小结：预分配按上限占坑是碎片之源；池子空了就得有人下桌。*

---

### 三、一步步推出方案

这一节先推分页，再推抢占。

#### 3.1 PagedAttention 怎么做

**第 1 步 · 问题根源：逻辑连续被当成物理连续。**

一条序列的 KV 逻辑上是连续的（第 0~k 个 token），于是框架要求它物理上也连续放在一段显存里——这既要求“一次预留够长”，又要求“释放后能拼出大块”。

**第 2 步 · 借鉴虚拟内存：固定大小的 Block。**

把 KV Cache 切成固定大小的 Block，**每个 Block 存 16 个 token**（vLLM 默认块大小）。每条序列维护一张 **Block Table（块表）**，记录“第 i 个逻辑块 → 哪个物理块号”。逻辑块 0、1、2 可以落在物理块 7、2、19 上，**物理上不必连续**。

**第 3 步 · 按需分配 + 注意力读块表。**

生成时每满 16 个 token 才申请一个新块；注意力 kernel 按块表依次读各块（vLLM 的 PagedAttention kernel 就是按块索引在显存里跳着读）。于是：

- 外部碎片归零：任何空闲的 16-token 块都能给任何序列用；
- 内部碎片只在最后一块：最多浪费 15 个 token。平均浪费半块（8 个 token），整除长度时为零。

**第 4 步 · 额外红利：写时复制（Copy-on-Write）共享。**

块表是“逻辑 → 物理”的间接映射，就天然能多条序列指向同一物理块（引用计数）：

- **Parallel Sampling**：一条 prompt 采样 16 个回答，前 16n 个 token 的 prompt KV 全部共享，只在分叉处各自新写；
- **Beam Search**：共享前缀，分叉才复制；
- **Prefix Caching**：不同请求共享系统提示词/同一份文档的前缀，直接复用物理块。

这省的是**显存**，也是**算力**（不用重算前缀）。

#### 3.2 抢占：Swapping 还是 Recomputation

**第 1 步 · 先搞清楚抢占怎么做。**

调度器（vLLM 默认 FCFS）发现没有空闲块给当前步的某个序列分配新块时，从 running 里挑一条序列**抢占**：vLLM 默认抢占最近加入的（最大序列号）那把，把它的块全部回收，再分给剩下的序列继续跑。被抢占的序列进入 swapped（换出）或 waiting（待重算）状态。

**第 2 步 · Recomputation（重算）的代价。**

丢掉它的 KV Cache，等有显存了把它**已生成的 token 拼到 prompt 后面重新做一次 prefill**。每 token 成本 ≈ \(2P\) FLOPs（P 为模型非嵌入参数量），L 个 token 的总时间：

\[ T_{\text{recomp}} \approx \frac{2PL}{F},\quad F\text{ 为 prefill 的有效算力} \]

瓶颈是 **GPU 计算算力**；好处是不用占 CPU 内存、不碰 PCIe。

**第 3 步 · Swapping（换出）的代价。**

把这 L 个 token 的 KV 块搬到主机 DRAM，恢复时再搬回来。每 token 要搬 \(k\) 字节两次（出 + 入，\(k\) 为每 token KV 字节数）：

\[ T_{\text{swap}} \approx \frac{2kL}{B},\quad B\text{ 为有效 PCIe 带宽} \]

瓶颈是 **PCIe 带宽**：PCIe Gen4 x16 理论单向 32 GB/s、双向 64 GB/s，实际有效通常只有二十几 GB/s。它还必须配合主机内存与锁页缓冲。

**第 4 步 · 比较：谁小用谁。**

把 L 约掉，比较的是每 token 成本：

\[ \frac{2P}{F}\ \text{vs}\ \frac{2k}{B} \quad\Longleftrightarrow\quad \text{Swapping 更快当且仅当}\ \frac{kF}{PB}>1 \]

- \(F\) 取决于模型、batch 与 GPU 利用率；\(B\) 取决于 PCIe 代际与是否 Grace-Hopper 的 NVLink-C2C（高带宽互连时 \(B\) 大增，Swapping 明显有利）；
- **模型越大、KV 每 token 越大（长上下文、少 GQA 组）、\(F\) 越高，越偏向 Swapping**；**模型小、PCIe 慢，越偏向 Recomputation**。

**第 5 步 · vLLM 的实际选择与防饥饿。**

vLLM 文档明确：默认用 **Recomputation**，因为它开销更低；但**一个序列组里有多个序列（如 beam search）时不支持重算，改用 Swapping**。实践里被抢占的序列可能反复被新来的短请求挤掉——要配合 **Chunked Prefill**（把重算/新请求的 prefill 切块混排）和 **老化权重（aging priority）**，让等待越久的请求优先级越高，避免饿死。

```mermaid
flowchart TD
  A["某步需要给序列分配新 Block"] --> B{"有空闲 Block ?"}
  B -->|是| C["分配物理块，写 Block Table"]
  B -->|否| D["抢占一条 running 序列（vLLM 默认：最近加入的）"]
  D --> E{"选 Swapping 还是 Recomputation"}
  E -->|"Recomputation（vLLM 默认）"| F["丢弃 KV，放回 waiting<br/>重新 prefill 已生成 token"]
  E -->|"Swapping（beam search 等）"| G["KV 拷贝到 CPU DRAM<br/>恢复时拷回 GPU"]
  F --> H["CPU 内存 0 占用；消耗 GPU FLOPs"]
  G --> I["消耗 PCIe 带宽；占 CPU 内存"]
  C --> J["Next token"]
```

*小结：分页四步把碎片归零并解锁共享；抢占两步写出成本公式，用 \(kF/(PB)\) 判方向。*

---

### 四、关键概念讲透

这一节讲清七个概念：内部碎片与外部碎片、PagedAttention 的块表、写时复制、抢占、Swapping、Recomputation、防饥饿。

**内部碎片**：已分配但未使用的空间（预分配了 4096 个 token 的位，只用 200 个）。

**外部碎片**：空闲空间总量够但分散，拼不出需要大小的连续段。

**Block Table（块表）**：逻辑块号到物理块号的映射表，与操作系统页表同理。

**写时复制（Copy-on-Write）**：多个序列共享只读物理块，某序列要写入时才复制一份。Beam Search、并行采样、前缀缓存都靠它。

**抢占（Preemption）**：显存不足时把某些 running 序列的 KV 回收，让其余序列继续推进。

**Swapping vs Recomputation**：前者换出到 CPU 内存、受 PCIe 带宽限制；后者丢弃重算、受 GPU 算力限制。

**防饥饿（Starvation）**：被抢占的序列如果在恢复前反复被新请求挤掉，就会永远排不上；用 aging priority、chunked prefill 缓解。

| 对比项 | 传统预分配 | PagedAttention |
|---|---|---|
| 分配方式 | 按 `max_seq_len` 一次预留连续显存 | 按需申请 16-token 块，物理离散 |
| 内部碎片 | 大量（预留远超实际） | 至多最后一块的 15 个 token，平均半块 |
| 外部碎片 | 有（空洞拼不回去） | 无 |
| 跨序列共享 | 很难以显存块为单位共享 | CoW 共享（beam、并行采样、前缀缓存） |
| 显存浪费（vLLM 论文） | 60%–80% | 4% 以下 |

| 对比项 | Swapping | Recomputation |
|---|---|---|
| 瓶颈 | PCIe 带宽（~20–32 GB/s 有效） | GPU 算力（\(F\)） |
| 每 token 成本 | \(2k/B\) | \(2P/F\) |
| 额外占用 | CPU DRAM 与锁页缓冲 | 几乎无 |
| 适用 | 长序列、模型大/KV 大、高带宽互连（NVLink-C2C）、beam search | 短序列、模型小、PCIe 慢、无 CPU 内存余量 |
| vLLM 默认 | 多序列组（beam search）时用 | 单序列默认 |

> ⚠️ **容易忽略**：Swapping 的前提是**主机内存里有地方放**，且搬出搬进都要占 PCIe 带宽、会和其他通信（例如张量并行的 AllReduce）竞争。而 Recomputation 会把重算的 prefill 塞进正在跑的 batch，拉长同批其他请求的时延。两条路都会“伤及无辜”，不是免费的。

*小结：两张表把碎片与抢占的取舍钉死。*

---

### 五、举例走一遍

这一节用四个算例。

**例 1（内部碎片有多大）：块大小 16、平均浪费半块。**

按“平均浪费 8 个 token”估算浪费率 \(8/(L+8)\)：

| 序列长度 L | 平均浪费率 | 最坏浪费率（浪费 15 个） |
|---|---|---|
| 100 | 7.4% | 13.0% |
| 512 | 1.5% | 2.8% |
| 2048 | 0.39% | 0.73% |
| 8192 | 0.098% | 0.18% |

序列越长，浪费越可忽略；整体 96%+ 利用率（浪费 <4%）大致对应平均长度几百 token 的混合负载。

**例 2（并行采样省多少）：1 条 prompt 拆 16 个回答。**

prompt 有 1000 个 token，16 路并行采样生成到 256 个 token。没有 CoW：16 × (1000+256) = 20 096 个 token 的 KV。有 CoW：1000 个 token 只存一份、共享，后续 16×256 = 4096 个 token 各自新写 → 总 KV 约等于 5096 个 token，**省下 15 000 个 token 的 KV，约 75%**（不计块对齐的取整）。

**例 3（换出 vs 重算，70B GQA 模型）：**

\(k=327\,680\text{ B/token}\)，\(P\approx70\times10^9\)。

- Swapping：\(2k/B\)，\(B=32\text{ GB/s}\) 时 \(655\,360/32\times10^9\approx20.5\text{ µs/token}\)；\(B=24\text{ GB/s}\) 时约 27.3 µs/token。
- Recomputation：\(2P/F\)，\(F=400\text{ TFLOP/s}\) 时 \(140\times10^9/4\times10^{14}=350\text{ µs/token}\)；\(F=900\text{ TFLOP/s}\) 时约 156 µs/token。
- 判据 \(kF/(PB)=327680\times4\times10^{14}/(7\times10^{10}\times2.4\times10^{10})\approx0.078<1\) → **Swapping 更快**。

**例 4（换出 vs 重算，7B MHA 模型）：**

32 层、32 heads、128 维、BF16：\(k=32\times32\times128\times2\times2=524\,288\text{ B/token}\)，\(P\approx7\times10^9\)。

- Swapping：\(2k/B=1\,048\,576/2.4\times10^{10}\approx43.7\text{ µs/token}\)（\(B=24\text{ GB/s}\)）；
- Recomputation：\(2P/F=14\times10^9/4\times10^{14}=35\text{ µs/token}\)；
- 判据 \(kF/(PB)\approx1.25>1\) → **Recomputation 更快**（但很接近：若 PCIe 能跑满 32 GB/s，Swapping 约 32.8 µs，反而略快）。

这也解释了为什么 vLLM 把 Recomputation 设为默认：在早期常见的中小模型 + 标准 PCIe 机器上它往往更快；而对大模型、长序列或高带宽互连，Swapping 才扳回来。

*小结：四例分别验证内部碎片、CoW 红利、两种模型下抢占策略的方向。*

---

### 六、不走代码，把“谁更快”的判据验一遍

这一节不写代码，用公式核对一次方向。

重算与换出的每 token 成本：

\[ c_{\text{recomp}} = \frac{2P}{F},\qquad c_{\text{swap}} = \frac{2k}{B} \]

令 \(c_{\text{swap}} < c_{\text{recomp}}\)，两边同除以 2：

\[ \frac{k}{B} < \frac{P}{F} \iff \frac{kF}{PB} < 1 \iff B > \frac{kF}{P} \]

右侧 \(kF/P\) 是“换出能赢所需的最低有效带宽”，单位是 B/s。核对两个模型（\(F=400\text{ TFLOP/s}\)）：

- **70B GQA**：\(k=327\,680\text{ B}\)、\(P=7\times10^{10}\) → 临界 \(B > 327680\times4\times10^{14}/7\times10^{10}\approx1.87\times10^{9}\text{ B/s}\approx1.9\text{ GB/s}\)。PCIe 有效带宽 20–30 GB/s 远高于它，所以换出赢，与例 3 的“20.5 µs vs 350 µs”一致。
- **7B MHA**：\(k=524\,288\text{ B}\)、\(P=7\times10^{9}\) → 临界 \(B > 524288\times4\times10^{14}/7\times10^{9}\approx3.0\times10^{10}\text{ B/s}=30\text{ GB/s}\)。标准 PCIe 有效 24 GB/s 达不到，所以重算赢（但只差一成多），与例 4 一致。

两个临界值差约 **16 倍**，全部来自 \(k/P\)（每参数对应的 KV 字节数）：大模型 KV 更“厚”，PCIe 搬它相对更便宜；小模型 KV 薄、算它更快。同时也能看出：**换出能否赢还很依赖 \(F\)**（prefill 的有效算力）——\(F\) 越低（batch 小、利用率差），重算越慢，越偏向换出。

*小结：判据是一个无量纲比值 \(kF/(PB)\)，把两台机器的 PCIe 带宽、GPU 算力、模型的 \(k/P\) 放进去一比就知道该选谁。*

---

### 七、面试时怎么答

这一节给两问的答题骨架。

> 🎯 **面试落点**：分页说“固定块 + 块表 + 按需分配 + CoW”；抢占说“PCIe 带宽 vs GPU 算力，vLLM 默认重算，beam search 用换出”。

**第一问（PagedAttention），五句话**

1. 传统框架按 `max_seq_len` 预分配连续显存：预留多出来的是内部碎片，释放后零散空洞是外部碎片，vLLM 论文观察 KV 显存 60%–80% 被浪费。
2. 分页：KV 切成固定大小 Block（默认 16 token），按需分配，序列用 Block Table 把逻辑块映射到物理上非连续的块，attention kernel 按块表读。
3. 外部碎片归零；内部碎片只剩最后一块，最多 15 token、平均半块，总体浪费压到 4% 以下。
4. 额外红利：块表加引用计数支持 Copy-on-Write——Beam Search、Parallel Sampling、Prefix Caching 都能共享物理块，省显存也省重算。
5. 代价：块表查询与非连续读取增加了 kernel 复杂度；块太小则块表大、访存碎，太大则内部碎片回升。

**第二问（抢占），五句话**

1. 显存池耗尽时调度器抢占比序列（vLLM 默认 FCFS，抢占最近加入的），把它的块分给其余序列。
2. Swapping：KV 搬到 CPU DRAM、恢复再搬回，瓶颈 PCIe（Gen4 x16 理论 32 GB/s 单向，实际 20 多），每 token 成本 \(2k/B\)，还占主机内存。
3. Recomputation：丢弃 KV，把已生成 token 拼回 prompt 重做 prefill，瓶颈 GPU 算力，每 token 成本 \(2P/F\)，不占 CPU 内存也不碰 PCIe。
4. 判据：\(B > kF/P\) 时 Swapping 更快。大模型、KV 大、高带宽互连偏向换出；小模型、PCIe 慢偏向重算。vLLM 默认用 Recomputation（文档说明其开销更低），beam search 等多序列场景不能重算，用 Swapping。
5. 防饥饿：chunked prefill 混排、aging priority 让等待久的请求优先，避免反复被新请求挤掉。

**追问 1：为什么块大小取 16？**

思路：小块 → 内部碎片小但块表大、读取碎、kernel 效率低；大块 → 碎片大、共享粒度粗。16 是实测折中，可配置。

**追问 2：抢占会不会把同批其他请求也拖慢？**

思路：会。Swapping 的 PCIe 传输与计算、通信争带宽；Recomputation 的 prefill 会拉长同批 decode 步的 TPOT。所以调度要避免频繁抢占（提高 `gpu_memory_utilization`、减小 `max_num_seqs`、增 TP）。

**追问 3：vLLM v1 的抢占有什么变化？**

思路：v1 默认只做 recompute；被抢占的序列的 KV 全部丢弃，重新入队从 prefill 重算；逻辑延续 v0 的默认重算策略。

*小结：五句话各问 + 三个追问把边界堵住。*

---

### 八、常见误区

**误区一：PagedAttention 只是省显存的工程技巧。**

实际是：它把块表变成共享机制（CoW），带来 Beam Search / 并行采样 / 前缀缓存的显存与算力红利；并且是吞吐提升 2–4 倍的来源之一。

**误区二：Swapping 一定比 Recomputation 慢。**

实际是：取决于 \(kF/(PB)\)，大模型长序列时换出更快；vLLM 默认重算是工程选择而非绝对结论。

**误区三：抢占只是把一条请求暂停，不影响别人。**

实际是：换出占 PCIe、重算占算力并拉长同批时延；频繁抢占说明显存规划有问题。

**误区四：块表越大越灵活，块越小越好。**

实际是：块太小导致块表与访存开销上升、kernel 效率下降；块大小是折中。

*小结：四个误区分别对应共享红利、抢占判据、副作用、块大小权衡。*

---

### 九、知识索引

**所属位置**：Track `推理引擎与算力`；Module `02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）。

**前置节点**：`02.2.13 大模型推理优化`（[KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | PagedAttention、Continuous Batching |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | 抢占、前缀缓存、CHUNKED PREFILL |
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | KV 分层与主机内存 |
| 02.2.19 资源管理与成本优化 | [KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093) | 显存利用率与调度权衡 |

**相邻节点**：`02.2.16 AI 基础设施可观测性`（[KA-N-000090](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000090)）——显存碎片与抢占指标的监控。

**相关题**：[`INF-002`](<../INF/INF-002_百万级上下文推理的显存与延迟破局.md>) 百万级上下文的显存与延迟；[`INF-001`](<../INF/INF-001_MoE 与 MLA 架构的底层收益与真实代价.md>) MoE 与 MLA；`CONC-009` 推理缓存 LRU + 单飞。

**参考资料**：vLLM 调度器文档（`preemption_mode`：默认 recomputation，多序列组用 swapping）；vLLM PagedAttention 论文与 vLLM 论文的碎片与吞吐数字。
