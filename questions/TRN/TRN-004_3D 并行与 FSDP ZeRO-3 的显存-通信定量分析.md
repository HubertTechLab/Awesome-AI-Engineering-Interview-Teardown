---
id: "TRN-004"
title: "3D 并行与 FSDP/ZeRO-3 的显存-通信定量分析"
companies: ["阿里巴巴", "腾讯"]
track: "训练与集群"
type: "机制追问"
status: "已解析"
---

# TRN-004｜3D 并行与 FSDP/ZeRO-3 的显存-通信定量分析

`阿里巴巴`　`腾讯`　`训练与集群`　`机制追问`

## 原题信息

**题目背景**

阿里通义 / 腾讯混元大模型训练基础设施（AI Infra）二面。

**情境、约束与附加信息**

需要在 64 张 80GB GPU（8 机 8 卡，机内 NVLink 400GB/s，机间 RoCE/IB 50GB/s）上全参训练一个 70B Dense 模型（BF16 混合精度 + AdamW 优化器）。

**具体题目**

1. 不开任何切分时，70B 模型光“静态显存（权重 + 梯度 + 优化器状态）”至少需要多少 GB？**ZeRO-1 / ZeRO-2 / ZeRO-3** 分别切分了什么，各自的通信量倍率是多少？
2. 在 8 机 8 卡拓扑下，为什么工程上几乎铁律般要求 **TP（张量并行）严禁跨机（`TP <= 8`）**，而跨机优先使用 **DP/FSDP 或 PP（流水线并行）**？

**参考答案**

* **1. 70B 模型静态显存定量拆解（设参数量 $\Phi = 70\text{B}$）**：
    * 在标准混合精度 AdamW 下，每个参数需要：
      * BF16 权重：$2\Phi$（140 GB）
      * BF16 梯度：$2\Phi$（140 GB）
      * FP32 优化器状态（FP32 Master Weights $4\Phi$ + 一阶矩 $m$ $4\Phi$ + 二阶矩 $v$ $4\Phi$）：$12\Phi$（840 GB）
      * **静态总计**：$16\Phi \approx \mathbf{1120\text{ GB}}$（不含激活值 Activation 显存）。
    * **ZeRO 三个阶段的显存与通信权衡（$N$ 张卡）**：
      * **ZeRO-1（切优化器状态）**：每卡静态显存 $4\Phi + \frac{12\Phi}{N}$；通信量与标准 DDP 相同（$2\Phi$，一次 All-Reduce = Reduce-Scatter + All-Gather）。
      * **ZeRO-2（切优化器 + 梯度）**：每卡静态显存 $2\Phi + \frac{14\Phi}{N}$；通信量仍为 $2\Phi$（反向 Reduce-Scatter 梯度 + 更新后 All-Gather 权重），**几乎免费省显存**。
      * **ZeRO-3 / FSDP（切优化器 + 梯度 + 权重）**：每卡静态显存降至 $\frac{16\Phi}{N}$（64 卡下每卡仅 17.5 GB）；但前向传播需要额外做一次 All-Gather 拉取权重，反向传播还要再 All-Gather 一次权重 + Reduce-Scatter 梯度，**总通信量上升至 $3\Phi$（增加 50% 通信开销）**，需靠异步预取（Prefetch）掩盖。
  * **2. 为什么 TP 严禁跨机（通信频次与延迟敏感度分析）**：
    * **TP 的通信特征**：每一层 Transformer 的 Self-Attention 和 FFN 之后，都必须执行一次**同步阻塞的 All-Reduce**（前向 2 次、反向 2 次，80 层模型每一步就是 **320 次强同步通信**），且计算必须死等 All-Reduce 完成才能进入下一层，极难完全重叠隐藏。
    * **带宽悬崖**：机内 NVLink 带宽（400–900 GB/s）是机间网络（50 GB/s）的 **8–18 倍**。一旦 TP 跨机，320 次强同步通信瞬间把所有 GPU 拖死在等待网卡上，MFU（算力利用率）会从 45%+ 暴跌至 10% 以下。
    * **反观 PP 与 DP**：**PP（流水线并行）** 只在相邻 Stage 边界传极小的点对点激活张量（P2P Send/Recv），通信量最低，最适合跨机；**DP/ZeRO** 通信发生在反向梯度归约时，极易与反向计算高度 Overlap（重叠），因此 8 机 8 卡的标准黄金配比是 **`TP=8`（限机内）$\times$ `PP=2/4` $\times$ `DP=4/2`**。

---

## 解析

读者基础：知道数据并行 DDP、All-Reduce、ZeRO 三个阶段、张量并行 TP、流水线并行 PP 的名字与基本切分方式；但没手算过 70B 模型的显存账，也没算过一次 TP All-Reduce 到底要多少毫秒。

### 一、这题在问什么

在 **64 张 80GB GPU（8 机 8 卡，机内 NVLink 400GB/s，机间 IB/RoCE 50GB/s）** 上全参训练 **70B Dense 模型（BF16 混合精度 + AdamW）**。两问：

1. 不开任何切分时，70B 光“静态显存（权重 + 梯度 + 优化器状态）”至少多少 GB？**ZeRO-1 / ZeRO-2 / ZeRO-3** 分别切什么，通信量倍率多少？
2. 为什么工程上几乎铁律般要求 **TP 严禁跨机（TP ≤ 8）**，而跨机优先用 **DP/FSDP 或 PP**？

<mark>这题的全部结论来自两把尺子：显存尺（每个参数 16 字节）和通信尺（每步搬多少 GB ÷ 带宽多少 GB/s）；再把 TP 的“320 次强同步小消息”和 FSDP 的“可重叠大块预取”放进去，答案自然浮现</mark>。

> 💡 **一句话看懂**：70B 静态显存 \(16\Phi=1120\) GB；ZeRO-1/2 在 64 卡下每卡仍需 293/155 GB，**装不进 80GB，必须 ZeRO-3**（17.5 GB/卡）；但 ZeRO-3 通信从 \(2\Phi\) 涨到 \(3\Phi\)（+50%）。TP 每层 4 次强同步 All-Reduce，跨机 50GB/s 下单是通信就 0.75 s/步，超过整步算力时间，所以 TP 只能待在 NVLink 域内。

*小结：显存决定了必须上 ZeRO-3，通信决定了 TP 不能出机。*

---

### 二、先看一个场景

这一节先把 64 卡放 70B 的两种极端结果摆出来。

- **全 ZeRO-3**：每卡静态 \(1120/64=17.5\) GB，80 GB 卡还剩 **62.5 GB** 给激活、通信缓冲与碎片——够用且有梯度检查点余量。
- **ZeRO-2**：每卡静态 \(2\Phi + 14\Phi/64 = 140 + 15.31 = 155.31\) GB，**单是静态就超了 80 GB 近一倍**，压根跑不起来；ZeRO-1 是 293.13 GB，更不可能。
- **TP 跨机的代价**：按 8 路 TP、单序列长度 4096、hidden 8192、BF16 算，一次 All-Reduce 的消息是 67.1 MB，Ring 算法下每卡搬运 117.4 MB；一个 80 层模型前向 2 次 + 反向 2 次 = 320 次，总搬运 37.6 GB；在机内 400GB/s 下约 94 ms，跨机 50GB/s 下 **0.75 秒**——而整步计算才约 0.54 秒。

*小结：显存账把 ZeRO-1/2 直接淘汰；TP 跨机让通信 0.75 s 压过计算 0.54 s。*

---

### 三、一步步推出方案

#### 3.1 第一问：静态显存与 ZeRO 三阶段

**第 1 步 · 每个参数在混合精度 AdamW 下要多少字节。**

| 组成 | 精度 | 每参数字节 |
|---|---|---|
| 权重（Weight） | BF16 | 2 |
| 梯度（Grad） | BF16 | 2 |
| FP32 Master Weights | FP32 | 4 |
| 一阶矩 \(m\) | FP32 | 4 |
| 二阶矩 \(v\) | FP32 | 4 |
| **合计** | — | **16** |

所以 \(\Phi=70\text{B}\) 时：权重 140 GB、梯度 140 GB、优化器状态 840 GB，**静态总计 1120 GB**（不含激活）。平均到 64 卡是 17.5 GB/卡，但这是理想均分，需要 ZeRO-3 才能做到。

**第 2 步 · ZeRO-1：只切优化器状态。**

每卡保留完整权重（2Φ）与完整梯度（2Φ），优化器状态均分（12Φ/N）。每卡静态：

\[
4\Phi+\frac{12\Phi}{N}=280+\frac{840}{64}=293.13\text{ GB}>80
\]

通信：与 DDP 相同为 \(2\Phi\)（Reduce-Scatter 梯度 + All-Gather 更新后权重；或等价一次 All-Reduce 的量级）。

**第 3 步 · ZeRO-2：再切梯度。**

权重仍全量（2Φ），梯度按分片维护（每卡只存自己负责的那份 2Φ/N），优化器 12Φ/N 也分片；每卡：

\[
2\Phi+\frac{14\Phi}{N}=140+\frac{980}{64}=155.31\text{ GB}>80
\]

通信量仍为 \(2\Phi\)（反向 Reduce-Scatter 梯度 + 更新后 All-Gather 权重）——相对 DDP **几乎免费省显存**，但在 64×80G 上仍不够。

**第 4 步 · ZeRO-3 / FSDP：权重、梯度、优化器全切。**

每卡只持有 \(1/N\) 的权重、梯度、优化器状态：

\[
\frac{16\Phi}{N}=\frac{1120}{64}=17.5\text{ GB}
\]

代价是前向每层前要 All-Gather 该层权重（用完释放），反向前再 All-Gather 一次权重、反向得到梯度后 Reduce-Scatter；总通信量升到 \(3\Phi\)（相比 DDP 的 \(2\Phi\) 增加 50%），需要靠 async prefetch 预取下一层权重与计算重叠。

**第 5 步 · 64 卡配置落地结论。**

TP=8（机内）× PP=1 × DP(FSDP)=8（跨机 8 个组，每组 8 卡）；或 TP=8 × PP=2 × DP=4。Fully Sharded 的 degree 是每组内 8 或 32，取决于是否把 PP 维度也加进 FSDP 进程组——通常 FSDP shard 组取 DP 组（8 或 4），PP 组跨机。**每卡 17.5 GB + 激活 ≈ 10–20 GB（用梯度检查点）→ 80GB 内留有余量**（估算见第五节）。

#### 3.2 第二问：为什么 TP 严禁跨机

**第 6 步 · 数 TP 的通信次数。**

每层 Self-Attention 后一次 All-Reduce、FFN 后一次 All-Reduce；前向 2 次、反向 2 次（对应前向两次的梯度）→ 每层 4 次；80 层模型一步就是 **320 次强同步集合通信**。而且这 320 次是“算完必须等”，不能靠别的计算掩盖。

**第 7 步 · 算消息大小与时间（见第五节例 1）。**

每层消息 \(S=b\times s\times h\times 2\text{ B}\)；每次 All-Reduce 每卡搬运约 \(2\times\frac{n-1}{n}S\)；320 次总搬运约 37.6 GB；机内 NVLink 400GB/s ≈ 94 ms，跨机 50GB/s ≈ 752 ms，而单步计算按 8 卡分摊约 0.54 s。**跨机后通信时间大于计算时间，MFU 会从 45%+ 暴跌到 10% 以下**。

**第 8 步 · 对比 PP 与 DP/FSDP 的通信特征。**

- **PP**：只在 stage 边界传相邻 stage 的激活张量（P2P Send/Recv），量小，且可切成 micro-batch 流水线掩盖（bubble 可控）；
- **DP/FSDP**：通信是梯度/权重的大块传输，可以按层切块并用 async prefetch 与反向计算重叠——**它们对延迟敏感度远低于 TP**；
- 所以 8 机 8 卡的“黄金配比”是 **`TP=8 × PP=2/4 × DP=4/2`**，保证 TP 永远不跨机。

**第 9 步 · FSDP 跨机通信能不能被掩盖（算一下）。**

ZeRO-3 一步通信量 \(3\Phi=420\) GB；64 卡跨机 50GB/s 下若串行需要 \(420/50=8.4\) s；但全局 batch 512 条×4096 token 的一步计算量约 \(6\times70\times10^9\times2.1\times10^6\approx8.81\times10^{17}\) FLOPs，64 卡按 400 TFLOPS 有效算力需约 34.4 s——**通信只占计算约 24%，按层预取后大多能被重叠**；而 TP 的 320 次强同步无法被重叠。

```mermaid
flowchart TD
  A["70B 模型，64 卡 80GB"] --> B["静态显存 16Φ = 1120 GB"]
  B --> C["ZeRO-1：4Φ+12Φ/N = 293 GB/卡"]
  B --> D["ZeRO-2：2Φ+14Φ/N = 155 GB/卡"]
  B --> E["ZeRO-3：16Φ/N = 17.5 GB/卡 ✅"]
  C --> X["装不进 80GB"]
  D --> X
  E --> F["通信 2Φ → 3Φ（+50%），异步预取重叠"]
  F --> G["TP=8 限机内 NVLink"]
  F --> H["PP=2/4 跨机 P2P 激活"]
  F --> I["DP/FSDP=4/2 跨机 All-Gather / Reduce-Scatter"]
  G --> J["每层 4 次 All-Reduce，320 次强同步"]
  J --> K["机内 94ms vs 跨机 752ms → 严禁 TP 跨机"]
```

> ⚠️ **一个常见追问是“ZeRO-2 通信不变，为什么不用它”**：在 64×80GB 这个拓扑下，ZeRO-2 每卡静态 155 GB 根本放不下 70B；只有更小模型或更多卡时 ZeRO-2 才是“免费省显存”的优选。

*小结：静态显存公式直接淘汰 ZeRO-1/2；ZeRO-3 可行但要处理 3Φ 通信；TP 跨机用 752 ms 通信换 538 ms 计算，不划算。*

---

### 四、关键概念讲透

这一节讲清五个概念：混合精度静态显存、ZeRO 三阶段、FSDP、TP 的强同步、PP 的流水线。

**混合精度静态显存（16 字节/参数）**：BF16 权重 2 + BF16 梯度 2 + FP32 master 4 + Adam 一阶 4 + 二阶 4 = 16 字节/参数。它是“不开切分时”的下界，不含激活。

**ZeRO-1/2/3**：在数据并行副本之间切分优化器状态（1）、梯度（2）、权重（3）；切的越多每卡静态越少，但通信与重物化（All-Gather）越多。

**FSDP**：PyTorch 原生的 ZeRO-3 风格实现，按层/按块把参数 shard 到各 rank，前向/反向按需 all-gather、用完释放，支持 async prefetch 与分块。

**TP 的强同步**：张量并行把每一层的矩阵乘切到多卡，每层输出需要一次 All-Reduce 汇总；通信频次高、每次等全部卡，对带宽与延迟都极端敏感。

**PP 的流水线**：层按 stage 切到不同机器，stage 间只传激活（P2P），可用 micro-batch 流水线与 1F1B 调度减少 bubble。

| 并行/切分 | 切什么 | 每卡静态（N=64） | 通信量倍率（相对基准） | 跨机友好度 |
|---|---|---|---|---|
| DDP | 不切 | 1120 GB | \(2\Phi\) | 可（可重叠） |
| ZeRO-1 | 优化器 | 293.13 GB | \(2\Phi\) | 可 |
| ZeRO-2 | 优化器+梯度 | 155.31 GB | \(2\Phi\) | 可 |
| ZeRO-3 / FSDP | 全切 | 17.50 GB | \(3\Phi\) | 可（需预取） |
| TP（n=8） | 层内矩阵维 | 随 DP 切分下降 | 每层 4 次 All-Reduce | ❌ 强烈不推荐跨机 |
| PP（n=2/4） | 层切分 | 随 stage 下降 | P2P 激活量小 | ✅ 适合跨机 |

*小结：五个概念里“16 字节”是显存尺，“ZeRO-3 + 预取”是可行解，“TP 强同步 vs PP/FSDP 可重叠”是拓扑选择的根本依据。*

---

### 五、举例走一遍

这一节用三个算例，全部是实算。

**例 1（TP=8 一次训练的通信时间）：**

模型 80 层、hidden \(h=8192\)、序列 \(s=4096\)、BF16、TP 组 \(n=8\)。
- 单次 All-Reduce 消息量：\(S=4096\times8192\times2=67.1\) MB；
- Ring 下每卡搬运：\(2\times\frac{7}{8}\times67.1=117.4\) MB；
- 每层 4 次（前向 2 + 反向 2），80 层 → \(117.4\text{ MB}\times320=37.58\) GB；
- NVLink 400GB/s：\(37.58/400=0.094\) s（94 ms）；
- 跨机 IB 50GB/s：\(37.58/50=0.752\) s（752 ms）。
- 而单序列一步的计算：\(6\times70\times10^9\times4096=1.72\times10^{15}\) FLOPs，分到 8 卡、按有效算力 400 TFLOPS/卡计，是 \(1.72\times10^{15}/(8\times400\times10^{12})=0.538\) s。**机内通信占计算约 17%，跨机通信是计算的 1.4 倍**——这就是“TP 严禁跨机”的定量根据。

**例 2（64 卡完成一步的时间与 FSDP 通信占比）：**

全局 batch 512、seq 4096 → 一步 token 数 \(512\times4096=2.097\times10^6\)，计算量 \(6\times70\times10^9\times2.097\times10^6=8.81\times10^{17}\) FLOPs；64 卡×400 TFLOPS=\(2.56\times10^{16}\) FLOPS → 约 34.4 s。ZeRO-3 一步通信 \(3\times140=420\) GB；50GB/s 下串行 8.4 s（占 24%），按层预取与计算重叠后实际暴露的只是一小部分。

**例 3（每卡激活显存粗估）：**

单序列、无梯度检查点时激活是层数的线性倍：每层存多个中间张量；启用**梯度检查点**后，每层只存输入（约 67.1 MB 一个张量级），80 层约 \(80\times2\times67.1\text{ MB}\approx10.7\) GB 量级（粗估），加上通信缓冲/碎片，**17.5 GB 静态 + ~10–20 GB 激活 = 30–40 GB，落在 80 GB 以内**。若不使用 ZeRO-3、甚至不使用梯度检查点，激活会成倍增长直接 OOM。

*小结：三例分别验证 TP 跨机 752 ms 的不可接受、FSDP 420 GB 通信 24% 且可重叠、ZeRO-3 后每卡显存仍留有余量。*

---

### 六、不走代码，把“显存与通信”算一遍

这一节用四个式子收口。

**（1）静态显存通式。**

\[
M_{\text{static}}=\underbrace{2\Phi+2\Phi}_{\text{权重+梯度}}+\underbrace{4\Phi+4\Phi+4\Phi}_{\text{master}+m+v}=16\Phi
\]

\(\Phi=70\times10^9\) → \(1120\) GB（GB 按 \(10^9\) 字节）。

**（2）ZeRO 各阶段每卡静态与通信。**

\[
\begin{aligned}
\text{ZeRO-1}:&\quad 4\Phi+\frac{12\Phi}{N}, && \text{comm}=2\Phi\\
\text{ZeRO-2}:&\quad 2\Phi+\frac{14\Phi}{N}, && \text{comm}=2\Phi\\
\text{ZeRO-3}:&\quad \frac{16\Phi}{N}, && \text{comm}=3\Phi
\end{aligned}
\]

代入 \(N=64\)：293.13 / 155.31 / 17.5 GB。**只用 80 GB 卡，前两者连静态都放不下，必须 ZeRO-3。**

**（3）TP 通信总量与带宽门槛。**

\[
V_{\text{TP}}=4L\times 2\frac{n-1}{n}\times s h b\times 2\text{ B}
\]

\(L=80,n=8,s=4096,h=8192,b=1\) → 37.58 GB/步。要让通信时间 ≤ 计算时间的 20%，需要带宽 \(\ge V/(0.2T_{\text{comp}})=37.58/(0.108)\approx348\) GB/s——**正好只有 NVLink 级的机内互联能给到**，50GB/s 的跨机网远远不够。

**（4）64 卡能否放下 70B 的判据。**

\[
N \ge \frac{16\Phi}{M_{\text{GPU}} - M_{\text{act}} - M_{\text{overhead}}}
\]

取 \(M_{\text{GPU}}=80\) GB、激活按 12 GB、开销留 8 GB → 每卡可用 60 GB → \(N\ge1120/60=18.7\)，即 19 卡就能装下静态+激活；但通信与吞吐要求更多卡，64 卡对应每卡 17.5 GB 静态，余量充足。

*小结：四式分别给出“为什么是 16Φ”“为什么非得 ZeRO-3”“TP 需要 348 GB/s 带宽”“64 卡怎么装下”。*

---

### 七、面试时怎么答

这一节给可复述骨架。

> 🎯 **面试落点**：先写出 16 字节/参数 → 1120 GB；再写出 ZeRO 三行公式并代入 N=64 得 293.13 / 155.31 / 17.5 GB，指出前两者 80GB 放不下、必须 ZeRO-3，通信 2Φ→3Φ（+50%）用预取掩盖；第二问给“320 次强同步、单次每卡 117.4 MB、总 37.58 GB、NVLink 94 ms vs 跨机 752 ms vs 计算 538 ms”，最后给黄金配比 TP=8×PP=2/4×DP=4/2。

**主问（两问一起答）**

1. 静态显存：混合精度 AdamW 每参数 2+2+4+4+4=16 字节，\(\Phi=70\text{B}\) → 1120 GB；其中权重 140、梯度 140、优化器 840。
2. ZeRO-1：切优化器，每卡 \(4\Phi+12\Phi/N=293\) GB，通信 2Φ（≈DDP）；ZeRO-2：再切梯度，每卡 \(2\Phi+14\Phi/N=155\) GB，通信仍 2Φ；**在 64×80GB 上前两阶段都放不下**。ZeRO-3：全切，每卡 \(16\Phi/N=17.5\) GB，前向/反向各一次 All-Gather 权重 + Reduce-Scatter 梯度，通信 3Φ（+50%），靠 async prefetch 与计算重叠。
3. TP 通信特征：每层 Self-Attn 和 FFN 后各一次 All-Reduce，前向 2 反向 2 → 80 层模型每步 320 次强同步，计算必须等通信。
4. 带宽悬崖：单次消息 67.1 MB、每卡搬运 117.4 MB、全步 37.58 GB；机内 400GB/s → 94 ms，跨机 50GB/s → 752 ms，而计算才 538 ms；跨机 MFU 暴跌到 10% 以下。
5. 所以：TP≤8 锁在 NVLink 域内；跨机用 PP（只传 stage 边界 P2P 激活，量小可流水线掩盖）与 DP/FSDP（大块传输可预取重叠）。黄金配比 TP=8 × PP=2/4 × DP=4/2。

**追问 1：** 为什么 FSDP 通信是 DDP 的 1.5 倍还能接受？

答：DDP 通信 2Φ、FSDP 3Φ，多 50%；但 FSDP 把通信切到每层，能和前向/反向计算重叠，且暴露的是“未重叠部分”；算例里 420 GB、串行 8.4 s 对 34.4 s 计算仅约 24%。

**追问 2：** ZeRO-2 既然通信不变，什么时候用？

答：当每卡显存放得下“完整权重 + 1/N 梯度 + 1/N 优化器”时。70B 的情况是 \(2\Phi=140\text{ GB}\) 光权重就超过 80 GB，无论 N 多大都无解。换成 7B 模型：权重 14 GB、\(14\Phi/N=98/N\) GB，8 卡时每卡静态 \(14+12.25=26.25\) GB（权重 14 GB 每卡都有，梯度和优化器按 8 卡分片），80 GB 卡完全放得下，且通信仍为 2Φ——所以 ZeRO-2 是中小模型的首选，而非 70B 的可行解。

**追问 3：** 为什么 PP 的 bubble 不是问题？

答：用 micro-batch 流水线（如 1F1B 调度）把 bubble 比例压到与 stage 数、micro-batch 数相关；bubble 系数约 \((P-1)/(M+P-1)\)，stage 少、micro-batch 多时就小。PP=2/4 且 micro-batch 足够时 bubble 可接受。

**追问 4：** 64 卡还有没有别的摆法？

答：有，例如 TP=8 × PP=8（DP=1，FSDP 不切或切在 PP 组内）也可行，但 stage 变多流水线 bubble 与 P2P 次数上升；TP=4 × PP=2 × DP=8 会让 TP 组变小、每卡权重与 KV 切分变粗；TP×PP×DP=64 时全切静态都是 1120/64=17.5 GB/卡，差别在通信量与 MFU。工程上通常以 TP=8 × PP=2/4 × DP=4/2 为起点，用显存与 MFU 实测选定。

**追问 5：** ZeRO-2 的可行门槛怎么算？

答：条件 \(2\Phi+14\Phi/N\le M_{\text{avail}}\)（扣掉激活后的可用显存）。70B 时 \(2\Phi=140\) GB 已经超过 80 GB 卡的可用显存，不等式无解，所以 ZeRO-2 对 70B 在 80GB 卡上永远不可行；换 141GB 卡（如 H200 级）或更小模型时才有意义。

*小结：两问一条主线，关键数字 1120 GB、293/155/17.5 GB、320 次、37.58 GB、94 ms vs 752 ms vs 538 ms。*

---

### 八、常见误区

这一节列四个误区。

**误区一：ZeRO-1 就能放 64 卡。**

293 GB/卡静态就超 80 GB，必须 ZeRO-3；不要只记公式不看数字。

**误区二：TP 跨机也是 All-Reduce，跟 DP 的 All-Reduce 差不多。**

DP/FSDP 的是大块传输可重叠；TP 每层 4 次强同步、无法掩盖，且次数随层数线性放大。

**误区三：ZeRO-3 显存省了但没代价。**

通信从 2Φ 到 3Φ、前后向都要 All-Gather 权重，必须配 async prefetch 与分块（FSDP），否则暴露的通信会吃掉收益。

**误区四：激活显存可以忽略。**

17.5 GB 静态只是起点；不使用梯度检查点时激活足以把 80 GB 撑爆，必须算上激活与缓冲。

❌ “ZeRO-1 切优化器，大家分一分，64 张卡就够了”　✅ “16Φ=1120 GB → 64 卡上只有 ZeRO-3 到 17.5 GB/卡；TP 320 次强同步必须锁机内；跨机放 PP/DP”

*小结：四个误区对应“不代数字”“混淆通信语义”“忽略通信代价”“忽略激活”。*

---

### 九、知识索引

**所属位置**：Track `平台与系统`；Module `02.2.05 并行计算`（[KA-N-000079](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000079)）/ `02.2.06 分布式训练系统`（[KA-N-000080](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000080)）。

**前置节点**：`02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.05 并行计算 | [KA-N-000079](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000079) | TP/PP/DP、All-Reduce、P2P |
| 02.2.06 分布式训练系统 | [KA-N-000080](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000080) | ZeRO 三阶段、FSDP、显存与通信 |
| 02.2.09 训练框架与运行时 | [KA-N-000083](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000083) | PyTorch FSDP、预取与重叠 |
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | 权重分片、All-Gather 重物化 |

**相邻节点**：`TRN-003` 国产 NPU 通信适配；`TRN-006` 训练 Loss 尖峰；`TRN-005` 硬件静默错误。

**相关题**：[`TRN-001`](<../TRN/TRN-001_万卡训练集群 Metrics 分布式采集聚合 & Kafka 并发消费防丢消息.md>) 万卡集群监控；[`TRN-003`](<../TRN/TRN-003_国产异构算力大模型训练与推理适配实战.md>) 异构算力适配；[`INF-005`](<../INF/INF-005_vLLM PagedAttention 显存调度与高负载抢占权衡.md>) PagedAttention。

**参考资料**：ZeRO 论文（Rajbhandari et al., SC 2020）中的显存与通信表；PyTorch FSDP 官方文档（sharding、async prefetch）；Megatron-LM 关于 TP 通信与 NVLink 域的公开工程文档；1F1B pipeline 调度公开论文（PipeDream/GPipe）。
