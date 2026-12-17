---
id: "INF-004"
title: "GPU 算子优化核心——Tiling、Warp 分工与计算-访存重叠"
companies: ["DeepSeek"]
track: "推理引擎与算力"
type: "机制追问"
status: "已解析"
---

# INF-004｜GPU 算子优化核心——Tiling、Warp 分工与计算-访存重叠

`DeepSeek`　`推理引擎与算力`　`机制追问`

## 原题信息

**题目背景**

深度求索（DeepSeek）AI Infra 一面复盘。

**情境、约束与附加信息**

面向 Hopper/Blackwell 架构（如 H100/H800）上的高性能算子研发（如 FlashAttention-3 / FP8 GEMM）。面试官不满足于泛泛而谈“减少显存访问”，而是紧盯 **Tiling（分块）到底做了什么、生产者与消费者如何分工、以及硬件如何把数据搬运时间藏在计算时间里**。

**具体题目**

1. 在 FlashAttention 或大型 GEMM 算子优化中，**Tiling（分块）**与**算子融合（Kernel Fusion）**各自解决了什么本质硬件瓶颈？
2. 在 Hopper 架构下，“生产者-消费者分工（Warp Specialization）”与“计算-数据搬运重叠（Overlap）”是如何协同把 Tensor Core 利用率打满的？

**参考答案**

* **1. Tiling 与算子融合的硬件本质**：
    * **核心矛盾**：现代 GPU 的算力增长远快于显存带宽增长（即 **Roofline 模型中的 Memory Wall**）。HBM（高带宽显存）容量大但带宽相对慢（约 3 TB/s），而片上 SRAM（Shared Memory / Register）带宽极高（数十 TB/s）但容量极小（每个 SM 仅约 228 KB）。
    * **Tiling（分块）**：把原本塞不进 SRAM 的超大矩阵（如 Attention 中 $N \times N$ 的注意力分数矩阵）切成极小的块（Tile），逐块加载进片上 SRAM。其数学根基是 **Online Softmax（在线归约算法）**——每算完一块就动态维护局部最大值 $m_i$ 和归一化分母 $l_i$，算完立即累加到输出块，**永远不把 $O(N^2)$ 的中间矩阵写回 HBM**，将 HBM 访存复杂度从 $O(N^2)$ 压降至 $O(N)$。
    * **算子融合（Kernel Fusion）**：将原本拆成多个独立 Kernel 的操作（如 `MatMul -> Scale -> Mask -> Softmax -> MatMul`）合并进同一个 Kernel，避免前一个 Kernel 写回 HBM、后一个 Kernel 再从 HBM 读出的往返开销。
  * **2. 生产者-消费者分工（Warp Specialization）与计算-访存重叠**：
    * **痛点**：传统单线程束既要发指令搬数据，又要等数据到了再算，导致“搬数据时 Tensor Core 闲着，计算时访存单元闲着”。
    * **硬件级解耦（TMA + WGMMA）**：
      * **生产者 Warp（Producer）**：专门负责调用 Hopper 新增的硬件引擎 **TMA（Tensor Memory Accelerator）**，异步将下一块数据从 HBM 搬入 Shared Memory 的环形缓冲区（Multi-stage Pipeline / Double Buffering），自身几乎不消耗寄存器。
      * **消费者 Warp（Consumer）**：专门调用 **WGMMA** 异步矩阵乘指令，持续消耗缓冲区里已经就绪的当前块数据，把更多寄存器腾出来给累加器。
    * **重叠（Overlap）与 Ping-Pong 调度**：通过硬件异步屏障（`mbarrier`）同步，当消费者正在计算第 $k$ 块时，生产者已在后台悄悄把第 $k+1$ 块搬进另一片 SRAM 槽位；进一步配合 **Ping-Pong Scheduling**（两组消费者交替执行 Tensor Core 矩阵乘与 CUDA Core 指数/Softmax 运算），彻底掩盖掉 HBM 延迟与非矩阵算子延迟。

---

## 解析

读者基础：知道 GPU 有 HBM、Shared Memory、寄存器三层存储，知道 Tensor Core 是什么，看过 FlashAttention 的“分块算 attention”但没想过它和硬件流水线怎么配合。

### 一、这题在问什么

面向 Hopper / Blackwell 的高性能算子岗位，两个问题：

1. 在 FlashAttention 或大型 GEMM 优化里，**Tiling（分块）**和**算子融合（Kernel Fusion）**各自解决什么硬件瓶颈？
2. Hopper 架构下，**生产者-消费者分工（Warp Specialization）**与**计算-访存重叠（Overlap）**如何配合把 Tensor Core 利用率打满？

面试官不接受“减少显存访问”这句结论，要的是：<mark>哪一层存储、哪条指令、哪类单元在什么时候同时工作，以及数量级</mark>。

> 💡 **一句话看懂**：Tiling 把放不进 SRAM 的中间矩阵切成能放下的块、用在线归约边算边扔，把 HBM 流量从 \(O(N^2)\) 降到 \(O(Nd)\)；融合消除中间结果在 kernel 间的 HBM 往返；Warp Specialization 把“搬数据”交给生产者、把“算矩阵”交给消费者，用 TMA 环形缓冲把访存延迟藏进 WGMMA 的计算时间里。

*小结：三个工具分别对“容量墙”“往返墙”“单元空转墙”。*

---

### 二、先看一个场景

这一节把墙的高度量出来。

**墙一：带宽落差。** H100 SXM：HBM3 带宽约 3.35 TB/s；每个 SM 的 Shared Memory 带宽约 128 B/cycle，132 个 SM、~1.755 GHz 合计约 \(132\times128\times1.755\times10^9 \approx 29.7\text{ TB/s}\)——**片上比片外快约 9 倍**，但每个 SM 只有 228 KB Shared Memory（Hopper 的 L1/SMEM 合并 256 KB，可配置最多 228 KB 给 SMEM）。算力/带宽比（脊点）是 \(989\text{ TFLOP/s} \div 3.35\text{ TB/s} \approx 295\text{ FLOP/byte}\)：每读 1 字节至少要干 295 次浮点运算才不亏。

**墙二：N×N 的中间矩阵。** 标准 attention 的 \(S=QK^\top\) 大小是 \(N\times N\)。取 \(N=8192\)、\(d=128\)、BF16：

- \(S\) 一个矩阵就是 \(8192^2\times2\text{ B}=128\text{ MiB}\)，任一 SM 的 228 KB 都放不下百分之一；
- 写一次 \(S\)、读回来做 softmax、写回概率、再读回来乘 \(V\)——三趟 HBM 流量 ≈ 384 MiB，按 3.35 TB/s 需 **约 120 µs**；
- 而 Q、K、V、O 加起来只有 \(4\times8192\times128\times2\text{ B}=8\text{ MiB}\)，读一遍 **约 2.5 µs**。

中间矩阵的往返比真正有用的数据读写贵了将近 **50 倍**。这就是 FlashAttention 要解决的那堵墙。

*小结：容量差 9 倍、流量差 48 倍，两个数字把 Tiling 和融合的必要性说完了。*

---

### 三、一步步推出方案

这一节先推 Tiling 与融合，再推 Hopper 的分工与重叠。

#### 3.1 Tiling 解决什么

**第 1 步 · 问题是什么。**

attention 需要整行 softmax，而归约需要整行的局部最大值与分母——习惯上得先把整行 \(S\) 算完、写回、再归一化。但整行放不进 SRAM，只能落 HBM。

**第 2 步 · 关键数学工具：在线 softmax（Online Softmax）。**

把 K、V 按列切成块 \(K_j, V_j\)，每来一块就更新三个状态：

\[ m_{\text{new}} = \max\left(m_{\text{old}}, \operatorname{rowmax}(S^{(j)})\right) \]

\[ \ell_{\text{new}} = e^{m_{\text{old}}-m_{\text{new}}}\,\ell_{\text{old}} + \operatorname{rowsum}\!\left(e^{S^{(j)}-m_{\text{new}}}\right) \]

\[ O_{\text{new}} = \operatorname{diag}\!\left(e^{m_{\text{old}}-m_{\text{new}}}\right) O_{\text{old}} + e^{S^{(j)}-m_{\text{new}}} V_j \]

它让“分块算”结果与“整行一次算”**数值等价**：每块算完就地累加进输出块 \(O\)（\(B_r\times d\) 大小，塞得进寄存器/SRAM），旧的 \(S^{(j)}\) 立刻丢弃。

**第 3 步 · 结果：复杂度下降。**

- 中间矩阵 \(S\) 从不落 HBM，HBM 读写从 \(O(N^2)\) 降到 \(O(Nd)\)。
- 更精确的 IO 复杂度是 \(\Theta\!\left(\frac{N^2 d^2}{M}\right)\)（\(M\) 为片上存储容量）：块切得越大、SRAM 能装越多，总 IO 越少。这也解释为什么 Hopper/Blackwell 堆 SMEM 容量有收益。

#### 3.2 算子融合解决什么

**第 1 步 · 不融合时。**

`MatMul(QK^T) → Scale → Mask → Softmax → MatMul(PV)` 如果各是一个 kernel，中间张量每次都写回 HBM 再读出来——正是上面算的 120 µs。

**第 2 步 · 融合之后。**

所有步骤写进同一个 kernel：块级 \(S\) 只在寄存器/SMEM 里存在，scale、mask、softmax、再乘 \(V\) 全在同一块数据上做完。**省掉的是 kernel 之间的 HBM 往返和每层的 launch 开销**。Tiling 是“让块能放下”的前提，融合是“放下的块不再出去”的保证——两者是配套动作。

#### 3.3 为什么需要 Warp Specialization

**第 1 步 · 单线程束的困境。**

一个 warpgroup 既发 `cp.async`/加载指令、又等数据、又做矩阵乘、又做 exp。数据搬运时 Tensor Core 空转，算 GEMM 时访存单元空转；而且搬数据要算地址、占寄存器。

**第 2 步 · 拆成生产者与消费者。**

- **生产者 warp（group）**：专门调 **TMA（Tensor Memory Accelerator）** 搬运下一块 Q/K/V 进 SMEM 环形缓冲区。TMA 是硬件异步拷贝引擎，一条指令搬整块、不占线程算地址、只用一条同步事务屏障（`mbarrier`）等完成；生产者自己的寄存器可以压到很少（`setmaxnreg` 归还）。
- **消费者 warp（group）**：专门发 **WGMMA**（Hopper 的异步 warpgroup 级矩阵乘）和做 softmax，把省下的寄存器全给累加器。

**第 3 步 · 多级环形缓冲（Multi-stage Pipeline）。**

SMEM 里开 \(s\) 个槽（常见 2~4 个）：生产者在消费者算第 \(k\) 块的时候，已经把 \(k+1\) 块 TMA 进另一个槽了。消费者等 `mbarrier`（数据就绪）→ 算 → 释放槽位（arrive 另一个 barrier）→ 生产者复用。**延迟被藏在计算里**。

#### 3.4 Ping-Pong 调度：把非矩阵运算也藏进矩阵运算

**第 1 步 · 看清软肋。**

H100 SXM：FP16 矩阵乘 989 TFLOP/s，特殊函数（exp）只有约 3.9 TFLOP/s。attention 前向里 exp 的操作次数大约是矩阵乘 FLOPs 的 1/512，但吞吐低 256 倍——算下来 **exp 要吃掉约 50% 的周期**。只靠一个消费者，做 softmax 时 Tensor Core 又闲了。

**第 2 步 · 两组消费者交替。**

开两个 warpgroup，用 `bar.sync` 强制：wg1 先发 GEMM → wg2 的 softmax 与 wg1 的 GEMM 重叠；然后交换角色。**一组的 exp 跑在 CUDA Core / 特殊函数单元上，另一组的 WGMMA 跑在 Tensor Core 上。**

**第 3 步 · 实测效果（FA3 论文数字）。**

- 引入 ping-pong 调度后，FP16 前向、head dim 128、序列 8192 从约 **570 TFLOP/s 提升到 620–640 TFLOP/s**；
- FA3 整体 FP16 前向最高 **740 TFLOP/s（约 75% 利用率）**，FP8 接近 **1.2 PFLOP/s**；对比 FA2 在 H100 上只有约 **35%** 利用率；
- warpgroup 内部还能做“两级 GEMM-softmax 流水”（本迭代 softmax 与下一迭代 GEMM 重叠）。

```mermaid
flowchart TB
  subgraph T["Tiling + 融合（CTA 内）"]
    Q["Q 块 B_r×d"] --> S["S = QK_j^T<br/>只在寄存器/SMEM"]
    S --> M["在线 softmax<br/>更新 m, l"]
    M --> O["O += P̃·V_j<br/>就地累加"]
    O --> NEXT["下一块 j+1"]
  end
  subgraph W["Warp Specialization（H100）"]
    P["Producer warpgroup<br/>TMA 异步加载<br/>→ SMEM 环形缓冲 s 槽"] -->|"mbarrier: 数据就绪"| C1["Consumer wg1<br/>WGMMA"]
    C1 -->|"arrive: 槽位释放"| P
    C1 -->|"GEMM 写回 S → regs"| SF["Softmax（exp）<br/>特殊函数单元"]
    SF --> C2["Consumer wg2<br/>WGMMA 与 wg1 的 softmax<br/>乒乓交替"]
  end
```

*小结：Tiling 靠在线 softmax 做到“块进块出”；融合让块不落 HBM；分工让搬运、算矩阵、做 exp 三类单元同时忙。*

---

### 四、关键概念讲透

这一节讲清八个概念：Roofline、Tiling、在线 softmax、算子融合、TMA、WGMMA、mbarrier、ping-pong。

**Roofline / 内存墙**：算力增长快于带宽增长；算术强度低于脊点的算子吃带宽，高于脊点吃算力。attention 的 \(O(N^2)\) 中间矩阵使有效算术强度极低，直到被融合改写。

**Tiling（分块）**：把大矩阵切成能放进片上 SRAM 的块，逐块加载、逐块计算、逐块累加输出，中间结果不回 HBM。

**在线 softmax**：维护运行最大值 \(m\) 和运行分母 \(\ell\)，每块算完修正旧值，使分块结果与整行一次归约等价。

**算子融合（Kernel Fusion）**：多个相邻操作放进同一个 kernel，消灭中间张量的 HBM 写回与重读。

**TMA（Tensor Memory Accelerator）**：Hopper 的异步块拷贝引擎，单线程发指令即可搬大块数据（含地址越界填充等），用 `mbarrier` 的 `expect_tx` 记账，完成时通知；不占通用寄存器算地址。

**WGMMA**：Hopper 的异步 warpgroup 级矩阵乘指令，操作数可直接来自 SMEM，由 4 个连续 warp（128 线程）协同发出，结果在寄存器。

**mbarrier**：Hopper 的硬件事务屏障，支持“到达 + 期待字节数”，用于生产者/消费者同步。

**Ping-Pong 调度**：两个消费者 warpgroup 交替错开 GEMM 与 softmax，使特殊函数单元和 Tensor Core 同时忙。

| 对比项 | 传统 attention | FlashAttention（Tiling+融合） |
|---|---|---|
| \(S\) 矩阵是否落 HBM | 是（\(N^2\) 元素） | 否（只在片上） |
| HBM 流量 | \(O(N^2)\) | \(O(Nd)\) |
| 精确 IO 复杂度 | — | \(\Theta(N^2d^2/M)\) |
| 数值结果 | 基准 | 等价 |
| 是否需要在线 softmax | 否 | 是 |

| 对比项 | 单线程束 | Warp Specialization |
|---|---|---|
| 搬数据与计算 | 串行等待 | 生产者 TMA 异步、消费者 WGMMA 异步，重叠 |
| 寄存器 | 搬数据算地址占用多 | 生产者 `setmaxnreg` 释放、消费者拿更多给累加器 |
| 同步 | 隐式 | 显式 `mbarrier` 环形缓冲 |
| 单元利用率 | Tensor Core 经常等数据 | Tensor Core + 特殊函数单元同时忙 |

> ⚠️ **这里容易说错**：Tiling 不是“把矩阵切小就快了”，切小本身会增加块数与边界开销；它快是因为**让块放得进 SRAM 并用在线归约保证结果等价**，从而免掉中间矩阵的 HBM 往返。

*小结：概念都围绕“哪层存储装得下、哪类单元有空”。*

---

### 五、举例走一遍

这一节用四个算例走一遍。

**例 1（流量账）：\(N=8192, d=128\)，BF16。**

- 不融合：\(S=128\text{ MiB}\) 写一次，读回 softmax 再写、再读，3 趟 ≈ 384 MiB → 120 µs（3.35 TB/s）。
- 融合分块：只读 Q、K、V、O 共 8 MiB → 2.5 µs。
- 单这一项就差了 48 倍；真实场景还有 mask、scale 等 TMA 外的中间读写，差得更多。

**例 2（块的选择）：为什么块大小是 SRAM 与寄存器的平衡。**

块 \(B_r=128, B_c=64\) 时，一块 \(S\) 是 \(128\times64\times2\text{ B}=16\text{ KiB}\)；若 \(B_c=128\) 则是 32 KiB。加上 K/V 块、O 累加器（\(128\times128\times4\text{ B}=64\text{ KiB}\) 在寄存器里）以及双缓冲，228 KB SMEM 内只够开 2~4 个槽。弄大 \(B_c\) 会省 IO（\(N^2d^2/M\) 减小），但寄存器溢出反而变慢——所以实际实现有固定的几个最优配置（如 128×64、64×64）。

**例 3（时间账）：FA3 的优化逐项值多少。**

- FA2 在 H100 上约 35% 利用率（约 346 TFLOP/s）。
- FA3 warp specialization + 异步流水 ≈ 570 TFLOP/s 起步；
- ping-pong 调度 570 → 620–640 TFLOP/s（FA3 论文数据），约 +9~12%；
- 最终 FP16 最高 740 TFLOP/s（75%）、FP8 约 1.2 PFLOP/s（超过 989 TFLOP/s 的 FP16 峰值，因为 FP8 tensor core 吞吐是 2 倍）。

**例 4（exp 的账）：为什么需要 ping-pong。**

FP16 前向、head dim 128 时，matmul FLOPs 是 exp 次数的 512 倍。989 TFLOP/s ÷ 3.9 TFLOP/s ≈ 254（论文按 256 算），512 ÷ 256 = 2 → exp 的耗时大约与 matmul 相当（占一半周期）。如果不把 exp 藏进 GEMM，Tensor Core 最多只能忙一半。ping-pong 就是把这两半对齐。

*小结：例 1 是动机，例 2 是约束，例 3/4 是收益。*

---

### 六、不走代码，把在线 softmax 的“等价”验一遍

这一节不写代码，用一个小矩阵手算，核对分块 softmax 与整行 softmax 结果一致。

设一行分数 \(s=[1, 2, 3, 0]\)，分成两块：块 1 是 \([1,2]\)，块 2 是 \([3,0]\)。

**整行一次算**：\(\max=3\)，\(e^{s-3}=[e^{-2}, e^{-1}, 1, e^{-3}]\)，分母 \(l = e^{-2}+e^{-1}+1+e^{-3}\)。

**分块算**：

- 块 1：\(m_1=2\)，\(\ell_1 = e^{1-2}+e^{2-2} = e^{-1}+1\)；
- 块 2：\(m_2 = \max(2, 3)=3\)，修正 \(\ell_2 = e^{2-3}\ell_1 + (e^{3-3}+e^{0-3}) = e^{-1}(e^{-1}+1) + 1 + e^{-3} = e^{-2} + e^{-1} + 1 + e^{-3}\)。

与整行结果完全相同。数值上：\(e^{-1}\approx0.3679, e^{-2}\approx0.1353, e^{-3}\approx0.0498\)，\(l\approx1.5530\)。

同理，输出累加 \(O\) 每次也按 \(e^{m_{\text{old}}-m_{\text{new}}}\) 缩放旧值，所以分块结果与整行归一化等价。**这就是“永远不把 \(S\) 写回 HBM”而不丢正确性的根据**。

*小结：手算一遍，验证了在线归约的每一步修正因子都不可省。*

---

### 七、面试时怎么答

这一节给两问的答题骨架。

> 🎯 **面试落点**：先报数字（3.35 TB/s vs ~30 TB/s、228 KB、\(O(N^2)\to O(Nd)\)），再讲 TMA/WGMMA/mbarrier 如何配合。

**第一问（Tiling 与融合），五句话**

1. 矛盾是 Roofline 的内存墙：HBM 3.35 TB/s、每 SM SRAM 228 KB 但带宽约 30 TB/s，算力/带宽脊点 295 FLOP/byte。
2. Tiling：把 \(N\times N\) 的 \(S\) 切成块放进 SRAM，数学上依赖在线 softmax（维护 \(m,\ell\) 并修正），使分块结果与整行等价，不把 \(S\) 写回 HBM，流量从 \(O(N^2)\) 降到 \(O(Nd)\)，精确 IO 是 \(\Theta(N^2d^2/M)\)。
3. 融合：把 MatMul、Scale、Mask、Softmax、MatMul 合并成一个 kernel，消灭中间张量在 kernel 间的 HBM 写回重读与 launch 开销。
4. 数字示例：\(N=8192,d=128\) 时 \(S\) 是 128 MiB，3 趟 384 MiB ≈ 120 µs，而 QKVO 只有 8 MiB ≈ 2.5 µs。
5. 两者关系：Tiling 是“放得下”，融合是“不出去”，配套使用。

**第二问（Warp Specialization 与重叠），五句话**

1. 痛点：单线程束既要搬数据又要算，搬时 Tensor Core 闲，算时访存单元闲；搬数据还占寄存器。
2. 分工：生产者 warpgroup 用 TMA 异步搬下一块进 SMEM 环形缓冲（多级、`mbarrier` 同步），用 `setmaxnreg` 让出寄存器；消费者 warpgroup 发 WGMMA 并把省下的寄存器给累加器。
3. 重叠：消费者算第 \(k\) 块时，生产者已把第 \(k+1\) 块搬进另一个槽；`mbarrier` 的 `arrive/expect_tx` 负责同步和槽位复用。
4. 更近一步：exp 吞吐（3.9 TFLOP/s）远低于矩阵乘（989 TFLOP/s），exp 能占一半周期；ping-pong 让两个消费者 warpgroup 交替做 GEMM 与 softmax，把 exp 藏进 Tensor Core 的计算里。
5. 效果：FA3 论文，ping-pong 让 570 → 620–640 TFLOP/s，FP16 最高 740 TFLOP/s（75%），FP8 约 1.2 PFLOP/s。

**追问 1：为什么不用更大的块，一次算完？**

思路：SMEM 只有 228 KB、寄存器每 SM 65536 个；块大 → 寄存器溢出/占用低 → 反而慢。块大小是 IO 与并行的平衡。

**追问 2：TMA 相比 `cp.async` 强在哪？**

思路：TMA 是独立引擎、单线程发一条指令搬多维大块、自动处理越界填充与 swizzle、不占通用寄存器算地址；`cp.async` 需要每线程发、地址计算占寄存器和发射槽。

**追问 3：Blackwell 上有什么变化？**

思路：Blackwell 增加了 Tensor Memory（TMEM）、tcgen05 异步 MMA、2-SM 协同的 MMA，以及 TMA 多播等；warp specialization 的思想延续，但消费者改用新的异步指令、累加器放 TMEM，分工更细。具体 API 随架构而变，答思路即可。

*小结：两问都落在“数字 + 硬件单元 + 同步机制”三个要点上。*

---

### 八、常见误区

**误区一：Tiling 只是把大矩阵切小，减少显存占用。**

实际是：切小块增加调度与边界开销；它之所以快是因为让块进 SRAM 并用在线归约避免中间矩阵往返 HBM。

**误区二：算子融合就是“代码写在一起”。**

实际是：融合的收益是消灭中间张量的 HBM 写回/重读；如果不做 tiling，融合后块仍然放不下，一样要落 HBM。

**误区三：Warp Specialization 只是把任务分给不同 warp。**

实际是：核心是**异步**——TMA、WGMMA、mbarrier 让搬与算真正并行，并且 `setmaxnreg` 重新分配寄存器。

**误区四：FA3 必须开 FP8 才能到 75% 利用率。**

实际是：FA3 论文里 75%（740 TFLOP/s）是 FP16 前向的数字；FP8 接近 1.2 PFLOP/s。

*小结：四个误区，都是把“机制”说成了“口号”。*

---

### 九、知识索引

**所属位置**：Track `推理引擎与算力`；Module `02.2.02 GPU 编程`（[KA-N-000076](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000076)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`02.2.03 算子工程`（[KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.02 GPU 编程 | [KA-N-000076](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000076) | TMA、WGMMA、mbarrier、SMEM 层次 |
| 02.2.03 算子工程 | [KA-N-000077](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000077) | FlashAttention、算子融合、Tiling |
| 02.2.05 并行计算 | [KA-N-000079](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000079) | warp/warpgroup 级并行与流水 |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | attention 作为推理瓶颈 |

**相邻节点**：`00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）——softmax 数值稳定；`02.2.06 分布式训练系统`（[KA-N-000080](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000080)）。

**相关题**：[`COD-011`](<../COD/COD-011_用两层前馈神经网络精确构造 1-最近邻分类器.md>) FlashAttention 与在线 softmax；[`COD-010`](<../COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) 矩阵乘分块；[`INF-003`](<../INF/INF-003_QKV 合并大矩阵乘法的硬件收益 & 训练后期 Loss 震荡诊断.md>) QKV 合并的硬件收益；[`INF-008`](<../INF/INF-008_FP8 与 NVFP4 低比特量化及激活值离群点难题.md>) FP8 量化。

**参考资料**：FlashAttention-3 论文（arXiv:2407.08608）的 warp specialization、ping-pong 数据与 H100 吞吐数字。
