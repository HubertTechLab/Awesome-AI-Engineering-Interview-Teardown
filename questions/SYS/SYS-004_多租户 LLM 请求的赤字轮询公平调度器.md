---
id: "SYS-004"
title: "手撕代码——多租户 LLM 请求的赤字轮询公平调度器（DRR Fair Scheduler）"
companies: ["阿里巴巴", "腾讯"]
track: "平台与系统"
type: "手撕"
status: "已解析"
---

# SYS-004｜手撕代码——多租户 LLM 请求的赤字轮询公平调度器（DRR Fair Scheduler）

`阿里巴巴`　`腾讯`　`平台与系统`　`手撕`

## 原题信息

**题目背景**

阿里百炼 / 腾讯混元 / 火山引擎 AI 网关开发二面。

**情境、约束与附加信息**

多个企业租户共享同一个大模型推理集群。如果只用简单 FIFO 队列，租户 A 瞬间涌入 500 个 32K 长文本请求，就会把租户 B 只有 100 Token 的短请求全部堵死；如果只按“请求条数”轮询（Round-Robin），租户 A 每次 1 条 32K 请求消耗的算力依然是租户 B 的 300 倍，极度不公平。

**具体题目**

用 Python 实现一个基于 **Deficit Round-Robin（DRR，赤字轮询）** 算法的**按 Token 成本加权公平调度器**，支持按租户权重动态分配 Token 配额，确保大请求不会饿死小请求，且单次 `dequeue` 均摊时间复杂度为 $O(1)$。

**参考答案**

* **DRR 核心机制**：为每个有待处理请求的活跃租户维护一个队列和一个赤字计数器 `deficit`。每次轮到该租户时，给它加上 `quantum * weight` 的 Token 预算；只要队头请求的预估 Token 成本 $\le$ `deficit`，就放行出队并扣减 `deficit`；若不够则保留剩余 `deficit` 留到下一轮累加，立刻切到下一个租户。当某租户队列清空时，必须将其 `deficit` 清零（防止空闲租户无限攒积分，醒来后瞬间霸占整个集群）。

```python
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class LLMRequest:
    req_id: str
    tenant_id: str
    estimated_tokens: int

class DRRFairScheduler:
    def __init__(self, base_quantum: int = 1000):
        self.base_quantum = base_quantum
        self._weights: Dict[str, float] = {}
        self._queues: Dict[str, deque[LLMRequest]] = {}
        self._deficits: Dict[str, float] = {}
        self._active_tenants: deque[str] = deque()
        self._in_active: set[str] = set()

    def set_tenant_weight(self, tenant_id: str, weight: float):
        assert weight > 0
        self._weights[tenant_id] = weight

    def enqueue(self, req: LLMRequest):
        tid = req.tenant_id
        if tid not in self._queues:
            self._queues[tid] = deque()
            self._deficits[tid] = 0.0
        self._queues[tid].append(req)
        if tid not in self._in_active:
            self._active_tenants.append(tid)
            self._in_active.add(tid)

    def dequeue(self) -> Optional[LLMRequest]:
        """每次调度返回一个满足 Token 预算的公平请求；无请求时返回 None"""
        while self._active_tenants:
            tid = self._active_tenants[0]
            q = self._queues[tid]
            if not q:
                self._active_tenants.popleft()
                self._in_active.remove(tid)
                self._deficits[tid] = 0.0  # 队列清空必须清零积分，防突发霸占
                continue

            # 若队头请求已经负担得起，直接出队（保留当前租户在队首直到预算花完）
            if q[0].estimated_tokens <= self._deficits[tid]:
                req = q.popleft()
                self._deficits[tid] -= req.estimated_tokens
                if not q:
                    self._active_tenants.popleft()
                    self._in_active.remove(tid)
                    self._deficits[tid] = 0.0
                return req

            # 预算不足：将当前租户轮转至活跃队尾，并给下一个即将轮到的租户充值 Quantum
            self._active_tenants.rotate(-1)
            next_tid = self._active_tenants[0]
            weight = self._weights.get(next_tid, 1.0)
            self._deficits[next_tid] += self.base_quantum * weight

        return None
```

---

## 解析

读者基础：写过队列/调度相关代码，知道 FIFO、轮询、加权公平队列的名字；但不一定自己实现过 DRR（Deficit Round-Robin，赤字轮询）。

### 一、这题在问什么

多租户共享一个推理集群：租户 A 瞬间涌入 500 个 32K 长文本请求，FIFO 会把 B 的 100-token 短请求堵死；只按“请求条数”轮询也不行——A 一条 32K 消耗的算力是 B 的 320 倍。要求用 Python 实现一个**按 Token 成本加权的 DRR 公平调度器**：按租户权重动态分配预算，大请求不饿死小请求，`dequeue` 均摊 \(O(1)\)。

<mark>关键认知：公平的单位不是“请求条数”，而是“token 成本”；DRR 用“每个租户每轮一个预算 quantum，付不起就下轮再来”的方式，把字节/ token 量拉平</mark>。

> 💡 **一句话看懂**：DRR = 每个活跃租户一个队列 + 一个赤字计数器；轮到它先加 `quantum × weight`，队头请求成本 ≤ 赤字就放行并扣减，否则轮转到下一个租户；队列空了就把赤字清零，防止空闲租户攒积分后突然霸占。

*小结：权重决定份额，赤字决定节奏，清空复位决定不能攒爆发。*

---

### 二、先看一个场景

这一节把不公平与“饥饿”具体化。

- **FIFO 的问题**：A 的 500 个 32K 请求排在前面，B 的 100-token 请求要等 A 全部算完；用户侧就是“一个重租户把所有人卡死”。
- **按请求数轮询的问题**：A、B 各轮一条——A 一条 32K、B 一条 100 token，B 只拿到 \(100/32000\approx0.3\%\) 的算力份额；标称“公平”，实际 A 占 99.7%。
- **按 token 加权 DRR 想要的**：A、B 权重 1:1 时，长期各自消耗的 token 总量应大致相等；A 权重 1、B 权重 2 时，B 应拿到约 2/3 的 token 份额；同时 B 的短请求在 A 的大请求之前就能被插空服务，不被饿死。

*小结：公平要按成本度量，且“大请求不能一次性霸占全部预算”。*

---

### 三、一步步推出方案

#### 3.1 算法规则先写清楚

**第 1 步 · 数据结构。**

- 每租户一个 `deque` 队列；
- 每租户一个 `deficit`（还要支持浮点权重，所以用 float）；
- 一个活跃租户环 `_active: deque[str]`；
- `_credited: set[str]` 记录“本轮是否已充值”，防止租户留在队首连续服务时每调一次 `dequeue` 就被重复加 quantum；
- 权重表 `_weights: dict[str, float]`，未配置默认 1.0。

**第 2 步 · 入队。**

请求追加到租户队尾；若租户当前不在活跃环里，把它加进环尾。

**第 3 步 · 出队主循环。**

1. 取环首租户；若它本轮还没充值，`deficit += base_quantum × weight`，标记已充值；
2. 若队头 `cost <= deficit`：出队、扣赤字；若队列空了：移出活跃环、**赤字清零**、清充值标记；返回该请求；
3. 否则：结束本轮，把该租户轮转到环尾，清掉充值标记，继续看下一个；
4. 若整整一圈都没人能走（所有队头都大于各自一轮预算）：做**整轮快进**——算出“最早有人攒够”的轮数，给所有活跃租户一起补这么多轮预算，避免在单次 `dequeue` 里空转几万次。

**第 4 步 · 为什么第 4 条是必需的（对照参考答案实测）。**

原题参考答案没有第 4 条，只有 `rotate(-1)` + 给下一个租户充值。实测：

| 单请求成本（quantum=1000） | 参考实现循环次数 | 参考实现耗时 | 本文实现的单次调用 |
|---|---|---|---|
| 32,000 token | 33 次 | 0.02 ms | 直接快进，0.009 ms |
| 1,000,000 token | 1,001 次 | 0.19 ms | 直接快进，0.013 ms |

在 1M token 请求上参考实现要循环 1001 次；如果极端请求 1 亿 token，循环就是 10 万次——单次 `dequeue` 的延迟不可控。整轮快进把它变成常数次算术。

**第 5 步 · 另一处细节：首个租户的充值时机。**

参考实现是“轮转之后给下一个租户充值”，于是第一个入队的租户 A 在第一次 `dequeue` 时赤字是 0、直接轮转到 B，**B 反而先被服务**。本文实现改成“到达队首即充值”，消除这个初始偏置——实测同样 `A(100)`、`B(100)`、权重 1:2 入队，参考实现先服务 b1，本文先服务 a1。

#### 3.2 完整实现（已通过 7 个 pytest 用例）

```python
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Set

_EPS = 1e-9


@dataclass
class LLMRequest:
    req_id: str
    tenant_id: str
    estimated_tokens: int

    def __post_init__(self) -> None:
        if self.estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be positive")
        if not self.req_id:
            raise ValueError("req_id must be non-empty")


class DRRFairScheduler:
    def __init__(self, base_quantum: int = 1000) -> None:
        if base_quantum <= 0:
            raise ValueError("base_quantum must be positive")
        self.base_quantum = base_quantum
        self._weights: Dict[str, float] = {}
        self._queues: Dict[str, Deque[LLMRequest]] = {}
        self._deficits: Dict[str, float] = {}
        self._active: Deque[str] = deque()
        self._in_active: Set[str] = set()
        self._credited: Set[str] = set()

    def set_tenant_weight(self, tenant_id: str, weight: float) -> None:
        if weight <= 0:
            raise ValueError("weight must be positive")
        self._weights[tenant_id] = float(weight)

    def weight_of(self, tenant_id: str) -> float:
        return self._weights.get(tenant_id, 1.0)

    def deficit_of(self, tenant_id: str) -> float:
        return self._deficits.get(tenant_id, 0.0)

    def enqueue(self, req: LLMRequest) -> None:
        tid = req.tenant_id
        if tid not in self._queues:
            self._queues[tid] = deque()
            self._deficits[tid] = 0.0
        self._queues[tid].append(req)
        if tid not in self._in_active:
            self._active.append(tid)
            self._in_active.add(tid)

    def _retire_if_empty(self, tid: str) -> None:
        if self._queues[tid]:
            return
        if tid in self._in_active:
            self._in_active.discard(tid)
            if self._active and self._active[0] == tid:
                self._active.popleft()
            else:
                self._active = deque(t for t in self._active if t != tid)
        self._deficits[tid] = 0.0
        self._credited.discard(tid)

    def dequeue(self) -> Optional[LLMRequest]:
        if not self._active:
            return None
        idle_rotations = 0
        while self._active:
            tid = self._active[0]
            queue = self._queues[tid]
            if not queue:
                self._retire_if_empty(tid)
                idle_rotations = 0
                continue
            if tid not in self._credited:
                self._deficits[tid] += self.base_quantum * self.weight_of(tid)
                self._credited.add(tid)
            head = queue[0]
            if head.estimated_tokens <= self._deficits[tid] + _EPS:
                queue.popleft()
                self._deficits[tid] = max(0.0, self._deficits[tid] - head.estimated_tokens)
                self._retire_if_empty(tid)
                return head
            self._active.rotate(-1)
            self._credited.discard(tid)
            idle_rotations += 1
            if idle_rotations >= len(self._active):
                extra_rounds = None
                for t in self._active:
                    c = self._queues[t][0].estimated_tokens
                    quantum_t = self.base_quantum * self.weight_of(t)
                    need = c - self._deficits[t]
                    rounds = max(1, math.ceil(need / quantum_t - _EPS))
                    extra_rounds = rounds if extra_rounds is None else min(extra_rounds, rounds)
                for t in self._active:
                    self._deficits[t] += extra_rounds * self.base_quantum * self.weight_of(t)
                self._credited.update(self._active)
                idle_rotations = 0
        return None
```

**第 6 步 · 测试覆盖的边界。**

| 用例 | 验证点 |
|---|---|
| 空调度器 / 非法参数 | `dequeue()` 返回 None；`estimated_tokens<=0`、`weight<=0`、`base_quantum<=0` 抛 `ValueError` |
| 大请求不饿死小请求 | 32K 请求与 100 请求同队，先返回 100 的短请求 |
| 权重比例 | 权重 1:2:4 时前 700 个服务计数恰为 100 : 200 : 400 |
| 清空清零 | 队列排空后 `deficit` 归 0；空闲后再来大请求不能靠历史积分插队 |
| 单超大请求 | 32K 请求在单租户下直接快进并返回 |
| 动态改权重 | 下一轮生效，不重算历史 |
| 混合大小 | A 10 个 1000-token 与 B 100 个 100-token：前 20 个服务中 A 仅 2 个、B 18 个 |

```mermaid
flowchart TD
  D["dequeue()"] --> E{"活跃环为空？"}
  E -->|是| N["返回 None"]
  E -->|否| C{"本轮已充值？"}
  C -->|否| R["deficit += quantum × weight"]
  C -->|是| H["取队头 cost"]
  R --> H
  H --> F{"cost <= deficit？"}
  F -->|是| S["出队、扣 deficit<br/>队列空则清零并移出活跃环"]
  S --> RET["返回该请求"]
  F -->|否| T["轮转到队尾、清充值标记"]
  T --> I{"整圈无人可走？"}
  I -->|否| C
  I -->|是| FF["整轮快进：按最小缺口轮数补预算"]
  FF --> C
```

> ⚠️ **别漏“清空清零”与“整圈快进”**：前者防空闲租户攒积分后突发霸占，后者防单次 `dequeue` 在超大请求上空转——这两个都是面试官会追问的边界。

*小结：DRR 本身不难，难在“充值时机、清空清零、整圈快进”三个边界；本实现已针对三者实跑验证。*

---

### 四、关键概念讲透

这一节讲清五个概念：DRR、quantum、deficit、权重、摊销复杂度。

**DRR（Deficit Round-Robin）**：轮询调度的加权扩展。给每个活跃队每轮一个预算 quantum，本轮花不完的剩余额度留到下一轮（deficit），这样不同大小的请求长期按字节/ token 公平，且单请求不会长期饿死。

**Quantum（量子）**：每轮基础预算，决定“一次能连续服务多少 token”；太小会频繁轮转（开销大），太大会让其他租户等更久。

**Deficit（赤字）**：租户还欠它的预算余额；经典 DRR 里 deficit 跨轮累计，但**队列清空必须清零**。

**加权（Weight）**：每轮实际预算 `quantum × weight`，长期份额与权重成正比；权重应在下一轮生效，不追溯。

**均摊 \(O(1)\)**：常规每轮要么返回一个请求、要么轮转一个租户；整轮空转用快进跳过。均摊下来每次 `dequeue` 是常数级工作。

| 对比 | FIFO | 按请求数轮询 | DRR（按 token 加权） |
|---|---|---|---|
| 公平维度 | 到达顺序 | 请求条数 | token 成本 |
| 大请求影响 | 阻塞全队 | 占满轮次 | 受 quantum 约束，分多轮排队 |
| 长文本巨额请求 | 可能饿死别人 | 仍不公平 | 不饿死小请求、自己也不会永不到达 |
| 复杂度 | O(1) | O(1) | 均摊 O(1) |

*小结：五个概念里最重要的是“公平单位是成本”与“deficit 清零 / 快进”两个边界规则。*

---

### 五、举例走一遍

这一节用四个已实测的数例。

**例 1（权重 1:2:4 的份额）：**

A/B/C 各 400 条 100-token 请求、quantum=1000。实测前 700 个服务计数为 A=100、B=200、C=400，与 1:2:4 完全吻合；继续排空后三者各 400，共 1200 条。服务序列是 10A → 20B → 40C 循环：每轮 A 花 1000 预算发 10 条，B 花 2000 发 20 条，C 花 4000 发 40 条。

**例 2（大请求 vs 小请求）：**

A 入队 1 条 32K、B 入队 1 条 100，quantum=1000：第一次 `dequeue` 返回 B 的请求；A 需要整轮快进到 32 轮之后才被返回——B 不被饿死，A 也不会永远轮不到。

**例 3（混合大小的中长期公平）：**

A 每条 1000 token（10 条），B 每条 100 token（100 条），quantum=1000：
- 长期看两边各消耗约 10000 token，公平；
- 前 20 个服务：A 只占 2 个（A 第 1、12 位），B 占 18 个——小请求被连续穿插服务，不用等 A 的 10 个大请求全跑完。

**例 4（清空清零）：**

A 入队两条 100-token 请求，quantum=1000：服务完两条后 `deficit` 被清零（不会留下 800 攒到下次）；若不清零，A 空闲一小时后回来 500 个 100-token 请求，能一口气免排队插队——这正是“空闲租户攒积分爆发”的 bug。

*小结：四例全部来自真实运行输出，分别对应权重份额、无饥饿、混合公平、清空复位。*

---

### 六、不走代码，把“公平份额”算一遍

这一节不写代码，用公式确认 DRR 的长期份额与边界条件。

**（1）份额公式。**长期内租户 \(i\) 消耗的 token 比例

\[
s_i = \frac{w_i}{\sum_j w_j}
\]

验证权重 1:2:4 时 \(s=(1/7,2/7,4/7)\)；1200 条同大小请求按此应得 \((171.4,342.9,685.7)\)，但每条 100 且前 700 个已被截断在 100:200:400——**因为总请求数被三者队列长度 400 截断，最终三人都只能各拿 400**。这说明一个面试常被追问的点：**DRR 保证的是“竞争时的份额”；当低权重租户的请求先排空，剩余带宽自然全归别人**。

**（2）一个请求要吃几轮。**队头成本为 \(c\) 时，需要轮数

\[
r = \max\left(1,\left\lceil \frac{c - \text{deficit}}{\text{quantum}\times w} \right\rceil\right)
\]

例：A 权重 1、quantum 1000、初始 deficit 0，成本 32000 → \(r=32\)，整轮快进一次即可；若还有其他租户，则每一圈它只能拿到一轮预算，32 圈里别的租户照常被服务。

**（3）上限：单个请求的成本若远大于 quantum，会不会占着队首不放？**

不会：付不起就轮转，队首只保留、不阻塞；它只“排队”不“挡路”。但要留意它会在每次轮到时占用 O(1) 调度工作，若百万级这样的请求同时存在，快进循环的遍历开销是 O(活跃租户数)，这是均摊 O(1) 的前提。

*小结：份额看权重配方，轮数看缺口除以每轮预算，阻塞性看“付不起就轮转”。*

---

### 七、面试时怎么答

这一节给口述骨架。

> 🎯 **面试落点**：先说“公平单位是 token 成本”，再讲四步主循环（充值、够则出队扣减、不够则轮转、清空清零），再补两个边界（首租户充值时机、整圈快进），最后报复杂度与实测数字。

**主问（实现 DRR），五句话**

1. 结构：每租户队列 + 浮点 deficit + 活跃租户环形 deque + 本轮是否已充值的集合。
2. 规则：到达队首且未充值 → `deficit += quantum × weight`；队头 `cost <= deficit` 则放行并扣减，租户留在队首继续花本轮预算。
3. 付不起 → 轮转队尾、清充值标记；队列排空 → 出活跃环、**deficit 清零**。
4. 边界：整圈没人能走时按最小缺口轮数整轮快进，保证大请求不空转；测试覆盖非法参数、空队列、清空复位、动态权重。
5. 复杂度：常规 O(1)；整轮快进 O(活跃租户数) 且不常触发；实测 1M token 单请求不再需要 1001 次内部循环。

**追问 1：为什么不用加权轮询（WRR）？**

答：WRR 按请求条数分配轮次，大小差异大时不公平（100-token 与 32K 差 320 倍）；DRR 按成本（token）扣预算，天然适配变长请求。

**追问 2：权重改了什么时候生效？**

答：下一次充值生效，不追溯已花预算；这样避免一次改权重把历史 deficit 全重算。

**追问 3：多线程并发怎么保护？**

答：调度器本身非线程安全；网关侧用每调度线程单实例（分片）或加锁；入队/出队都在锁内，锁粒度到租户或调度器实例。

**追问 4：quantum 怎么选？**

答：与平均请求成本同量级；太小轮转频繁、太大则高权重租户一次吃太多伤尾延迟。可配 512–2000，按 P50 请求成本调。

*小结：四句话规则 + 两个边界 + 四个追问，把实现与工程取舍都说全。*

---

### 八、常见误区

这一节列四个误区。

**误区一：DRR 的 deficit 一直累加不清零。**

队列空了的租户再回来会带着巨额 deficit，一次霸占集群。必须在排空时清零。

**误区二：租户留在队首时每次 `dequeue` 都重新充值。**

这会让它永远花不完预算、饿死所有其他人；充值必须按“轮”标志位控制。

**误区三：大请求会永久饿死。**

DRR 是“付不起就轮转”，大请求每圈都能积累一轮预算，最终会被服务；真正会饿死的是没有轮转/没有快进的错误实现。

**误区四：以为 DRR 能保证任何时刻各租户份额精确等于权重。**

DRR 是长期公平；队列长短、快进、清空都会让瞬时份额偏离。配额约束要配合限流器在入口层做。

❌ `if cost > deficit: rotate()` 后继续在原租户上重试到够为止　✅ `rotate()` 后切到下一个租户；整圈无人可走时统一快进

*小结：四个误区都来自“轮”的语义没处理好。*

---

### 九、知识索引

**所属位置**：Track `平台与系统`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）/ `02.2.19 资源管理与成本优化`（[KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`02.2.12 推理架构`（[KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 多租户队列与优先级调度 |
| 02.2.19 资源管理与成本优化 | [KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093) | 配额、权重、公平份额 |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | deque、均摊复杂度 |
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | 请求排队与批处理调度 |

**相邻节点**：`SYS-001` Token 级限流；`SYS-005` 推理 API 网关与调度。

**相关题**：[`SYS-001`](<../SYS/SYS-001_全球分布式 LLM API 的 Token 级限流与流式计费系统设计.md>) 全球 Token 级限流与流式计费；[`SYS-005`](<../SYS/SYS-005_高并发多租户大模型推理 API 网关与调度系统设计.md>) 高并发多租户推理 API 网关。

**参考资料与可运行代码**：完整实现与测试见仓库 `solutions/sys/sys_004_drr_scheduler.py` 与 `solutions/tests/test_sys_modules.py`（`pytest solutions/tests/test_sys_modules.py -v`，7 passed）；算法原始出处 Shreedhar & Varghese（1995）DRR 论文。
