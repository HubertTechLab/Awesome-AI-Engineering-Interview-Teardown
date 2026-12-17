---
id: "CONC-010"
title: "手撕代码——带“优雅退避、抖动与死信隔离”的高吞吐异步批量推理引擎"
companies: ["OpenAI", "Anthropic"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-010｜手撕代码——带“优雅退避、抖动与死信隔离”的高吞吐异步批量推理引擎

`OpenAI`　`Anthropic`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

OpenAI / Anthropic — Practical Coding Round（2026 年 12 月最新高频并发题）。

**情境、约束与附加信息**

上游每秒涌入数千个零散的单条 Embedding/分类请求，但下游 GPU 模型接口一次处理 `batch_size=32` 的吞吐最高。要求用 Python `asyncio` 实现一个 **Dynamic Micro-Batcher（动态微批聚合引擎）**，满足：
1. 凑满 `max_batch_size` 立即发射，或者距本批第 1 条请求到达超过 `max_wait_ms`（如 10ms）也立即发射（兼顾高吞吐与低尾延迟）；
2. 如果某次批量请求触发了下游限流（`RateLimitError`），执行带 **指数退避 + 随机抖动（Exponential Backoff with Full Jitter）** 的重试；
3. **进阶追问（毒丸隔离 / Poison Pill Isolation）**：如果一批 32 条请求里混入了 **1 条畸形超长/非法字符请求**，导致整批请求每次调用都报 `400 Bad Request` 失败，怎么避免这一颗老鼠屎彻底拖死同批其他 31 条正常请求？

**具体题目**

（原文未单列该字段，题干即上一条情境中的实现要求。）

**参考答案**

* **核心架构要点**：
    * 后台常驻消费协程通过 `asyncio.wait_for(queue.get(), timeout=remaining_time)` 精准控制攒批超时窗口。
    * **毒丸隔离（Bisect / Individual Fallback）**：当下游返回不可重试的 `400 Invalid Input` 时，不能直接让整批 32 个 `Future` 全部报错失败！自动将该批递归二分拆半重试（或回退为逐条并发探测），在 $O(\log B)$ 次调用内精准揪出那 1 条畸形请求使其报错，同时让其余 31 条正常请求顺利拿到结果！

```python
import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, List

class RateLimitError(Exception):
    pass

class InvalidBatchInputError(Exception):
    pass

@dataclass
class _BatchItem:
    payload: Any
    future: asyncio.Future

class DynamicMicroBatcher:
    def __init__(
        self,
        batch_fn: Callable[[List[Any]], Awaitable[List[Any]]],
        max_batch_size: int = 32,
        max_wait_ms: float = 10.0,
        max_retries: int = 3,
    ):
        self._batch_fn = batch_fn
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._max_retries = max_retries
        self._queue: asyncio.Queue[_BatchItem] = asyncio.Queue()
        self._worker_task = asyncio.create_task(self._loop())

    async def submit(self, payload: Any) -> Any:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        await self._queue.put(_BatchItem(payload=payload, future=fut))
        return await fut

    async def _call_with_backoff(self, payloads: List[Any]) -> List[Any]:
        for attempt in range(self._max_retries + 1):
            try:
                return await self._batch_fn(payloads)
            except RateLimitError:
                if attempt == self._max_retries:
                    raise
                # Full Jitter 指数退避，防止多节点同时重试引发二次雪崩
                cap = min(2.0, 0.05 * (2 ** attempt))
                await asyncio.sleep(random.uniform(0, cap))

    async def _process_batch_with_isolation(self, batch: List[_BatchItem]) -> None:
        if not batch:
            return
        payloads = [item.payload for item in batch]
        try:
            results = await self._call_with_backoff(payloads)
            for item, res in zip(batch, results):
                if not item.future.done():
                    item.future.set_result(res)
        except InvalidBatchInputError as exc:
            # 毒丸隔离：若整批因某条畸形数据报 400，二分拆解定位毒丸，保护正常请求
            if len(batch) == 1:
                if not batch[0].future.done():
                    batch[0].future.set_exception(exc)
            else:
                mid = len(batch) // 2
                await asyncio.gather(
                    self._process_batch_with_isolation(batch[:mid]),
                    self._process_batch_with_isolation(batch[mid:]),
                )
        except Exception as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)

    async def _loop(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = time.monotonic() + self._max_wait_s

            while len(batch) < self._max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break

            # 异步派发当前批次，不阻塞下一批继续攒包
            asyncio.create_task(self._process_batch_with_isolation(batch))
```

---

## 解析

读者基础：写过 asyncio 的基本用法（`Queue`、`create_task`、`gather`），知道什么是限流和重试，没自己实现过“动态攒批”。

### 一、这题在问什么

给零散的单条 Embedding / 分类请求写一个 **Dynamic Micro-Batcher（动态微批引擎）**，三条要求：

1. 攒够 `max_batch_size` 立即发；或者从本批第一条到达起超过 `max_wait_ms` 也立即发；
2. 下游报 `RateLimitError` 时，按**指数退避 + 全抖动（Full Jitter）**重试；
3. 一批 32 条里混进 1 条畸形请求导致整批 `400`，不能拖死同批另外 31 条——要**隔离毒丸**。

考查点：<mark>用“后台加速 + 未来结果（Future）”把单个请求和批量调用解耦；把“可重试的错”和“不可重试的错”分开处理</mark>。

> 💡 **一句话看懂**：请求进 `Queue`，一个常驻协程按“满 32 条或等 10ms”打包；打包后的调用走退避重试；遇到 400 就二分拆批，把毒丸一根根揪出来。

*小结：攒批、重试、隔离，三件事各对应一段代码。*

---

### 二、先看一个场景

这一节用“上游每秒 3000 条、下游一次吃 32 条”说明为什么必须攒批。

调一次 GPU 推理服务，固定开销（建连接、排队、内核启动、调度）占大头，真正算 32 条比算 1 条慢不了多少。每条请求单独发，吞吐被固定开销吃掉一大半；一次发 32 条，单条成本摊薄到 1/32。

但不能无限等：如果为了凑满 32 条一直等，流量低时一条请求要等到天荒地老，尾延迟爆掉。所以加一个**时间窗口**：从第一条进来到现在超过 10 毫秒，不管凑没凑满都发。

第三个场景来自线上：这 32 条里有一条是超长的畸形文本，下游校验失败，整批返回 400。重试多少次都是 400，不重试的话另外 31 条好请求也跟着死。要把坏的那条找出来单独报错。

*小结：批大小管吞吐，等待窗口管延迟，二分管毒丸。*

---

### 三、一步步推出方案

**第 1 步 · 怎么让 `submit` 拿到聚合后的结果？**

如果 `submit` 直接把 payload 塞进队列就返回，调用方拿不到结果。所以每个请求建一个 `asyncio.Future`，`submit` 把它和 payload 一起入队，然后 `return await fut`——等后台处理完给它 `set_result`。

---

**第 2 步 · 后台怎么攒批，同时不超时？**

一个常驻协程 `_loop`：先阻塞取第一条（`await queue.get()`），把 deadline 设为 `now + max_wait`；然后循环 `wait_for(queue.get(), timeout=remaining)`：

- 取到一条 → 追加；
- 满了 `max_batch_size` → 退出循环发；
- `remaining <= 0` 或 `wait_for` 超时 → 退出循环发。

`wait_for` 超时抛 `asyncio.TimeoutError`，捕获后 `break` 即可。注意 `remaining` 每轮重新算，不是固定 10ms 一轮。

---

**第 3 步 · 发出去之后，`_loop` 能不能等它算完？**

不能。等这一批算完再开始取下一批，下一批在攒批期间就没人在收队列了，吞吐打回原型。所以用 `asyncio.create_task(self._process_batch_with_isolation(batch))` 异步派发，`_loop` 立刻回去取下一批。

---

**第 4 步 · 遇到限流怎么办？**

`_call_with_backoff` 里循环 `max_retries + 1` 次：

- 成功直接 `return`；
- 捕获 `RateLimitError`：如果已经到最后一次就 `raise`；否则睡一会儿再试。

睡多久用 **Full Jitter**：`cap = min(2.0, 0.05 * 2**attempt)`，实际睡 `random.uniform(0, cap)`。指数部分让每次等待越来越长，抖动部分防止所有节点在同一毫秒一起重试造成二次雪崩。

---

**第 5 步 · 一批里有毒丸怎么办？**

批量接口对任何不可重试错误（`InvalidBatchInputError`）只能整批失败。解法是二分：

- 长度 1 → 这条就是毒丸，`set_exception`；
- 长度 > 1 → 从中间切成两半，`asyncio.gather` 递归处理两个子批。含毒丸的那半继续切，干净的那半一次成功。

其他异常（网络错误、超时、程序 bug）→ 整批所有 future 都 `set_exception`。

```mermaid
flowchart TD
  Q["submit(payload)"] --> F["fut = loop.create_future()"]
  F --> E["queue.put(_BatchItem(payload, fut))"]
  E --> W["_loop: first = await queue.get()<br/>deadline = now + max_wait_s"]
  W --> C{"len(batch) < max_batch_size<br/>且 remaining > 0 ?"}
  C -->|是| G["wait_for(queue.get(), remaining)<br/>取到就 append；超时就 break"]
  G --> C
  C -->|否| D["create_task(_process_batch_with_isolation(batch))"]
  D --> B["_call_with_backoff(payloads)"]
  B -->|成功| S["zip(batch, results) → set_result"]
  B -->|RateLimitError 且还有配额| R["sleep(uniform(0, min(2.0, 0.05·2^attempt)))"] --> B
  B -->|InvalidBatchInputError| I{"len(batch) == 1 ?"}
  I -->|是| X["set_exception(毒丸)"]
  I -->|否| H["对半切，gather 递归"]
  B -->|其他异常| Y["整批 set_exception"]
```

*小结：Future 解耦、wait_for 控时、create_task 解耦吞吐、Full Jitter 防雪崩、二分隔离毒丸。*

---

### 四、关键概念讲透

这一节讲清微批、Future 模式、Full Jitter 退避、毒丸隔离。

**动态微批（Dynamic Micro-Batching）**：把短时间内到达的多个小请求合并成一次批量调用；触发条件是“批满”或“等待窗口到期”，取先到者。

**Future 结果模式**：每个请求持有一个 `Future`，后台处理完后 `set_result` / `set_exception` 唤醒 `submit` 里的 `await`。

**指数退避 + 全抖动（Exponential Backoff with Full Jitter）**：第 k 次重试的上限 `min(cap_max, base × 2^k)`，实际等待在 `[0, 上限]` 里均匀随机。全抖动把大量客户端的重试时间打散，避免同步重试。

**毒丸（Poison Pill）**：混在批次里、每次都会导致整批失败的那一条。隔离手段是二分拆批或逐条降级。

| 对比项 | 固定间隔重试 | 指数退避无抖动 | 指数退避 + Full Jitter |
|---|---|---|---|
| 重试会否扎堆 | 会 | 会（同一时刻） | 否（随机打散） |
| 恢复后压力峰值 | 高 | 中 | 低 |
| 长时间重试 | 一直高频 | 越等越久 | 越等越久 + 打散 |

| 对比项 | 整批失败 | 二分隔离 |
|---|---|---|
| 1 条毒丸影响 | 31 条好请求一并失败 | 仅 1 条失败 |
| 额外调用次数（B 条 1 毒丸） | 0 | 约 `2⌈log₂B⌉ + 1` 次 |
| 适用 | 全部可重试的错误 | 不可重试的输入校验错 |

> ⚠️ **这里容易忽略**：`asyncio.wait_for(queue.get(), timeout)` 超时会取消 `queue.get()` 协程；在极窄的竞态窗口下，可能与该协程“刚取到元素”撞在一起。要彻底避免可以在超时后检查 `get()` 任务是否已有结果，或改用 `asyncio.timeout` 上下文加显式取元素；本实现采信 CPython 3.13 的行为——实测 20 条请求分批 `[8, 8, 4]` 无丢失。

*小结：概念上一半是并发模式，一半是失败处理策略。*

---

### 五、举例走一遍

这一节用吞吐、退避重试、毒丸隔离、边界四种情形走一遍。

**例 1（正常）：20 条请求、`max_batch_size=8, max_wait_ms=20`。**

- 20 条几乎同时提交 → `_loop` 先取 1 条，然后循环取到 8 条满了立刻发；回来再取 8 条；最后 4 条要等 20ms 窗口到期才发。
- 实测：分三批 `[8, 8, 4]`，20 条结果全部正确。

**例 2（边界）：只有 1 条请求。**

- `_loop` 取到它后进入 while，`wait_for` 等满 20ms 超时 → `break` → 派发。
- 实测：单条从提交到返回约 0.06 秒（20ms 窗口 + 20ms 模拟处理 + 调度开销），符合“不凑满也按时发”。

**例 3（退避）：前两次 `RateLimitError`，第三次成功。**

- attempt=0 失败 → `cap=0.05`，随机睡 0~50ms；attempt=1 失败 → `cap=0.1`，睡 0~100ms；attempt=2 成功。
- 实测：共调用 3 次，总耗时 0.11 秒，3 条结果正确返回。

**例 4（毒丸）：32 条里第 13 条是 `“BAD”`。**

- 第一批 32 条整批 400 → 二分 16+16：干净那半一次成功（用了 1 次调用），有毒那半再二分……直到切成单条，`“BAD”` 收到 `InvalidBatchInputError`。
- 实测：31 条成功、1 条失败；总调用数 **11**（= `2⌈log₂32⌉ + 1` = 11），远小于逐条调用的 32 次。

*小结：例 1 验吞吐、例 2 验尾延迟、例 3 验退避、例 4 验毒丸。*

---

### 六、代码

主干（与参考实现一致，验证通过）：

```python
async def _loop(self):
    while True:
        first = await self._queue.get()              # 先阻塞拿第一条
        batch = [first]
        deadline = time.monotonic() + self._max_wait_s

        while len(batch) < self._max_batch_size:     # 满批或超窗就停
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                batch.append(nxt)
            except asyncio.TimeoutError:
                break

        # 派发但不等待，立刻回去攒下一批
        asyncio.create_task(self._process_batch_with_isolation(batch))
```

逐段说明：

- 第一行 `await self._queue.get()` 没有超时：队列空时协程就挂着，不占 CPU。
- `deadline` 只在取到第一条时设一次——这是“从本批第一条到达起算”的正确含义；如果每轮重设，就成了“两条之间隔 10ms”，那窗口就没有上限了。
- `wait_for` 超时后 `break`：此时 `batch` 至少有一条（第一条），不会发出空批。
- `create_task` 必须保存引用吗？长时间运行的批处理任务可能被垃圾回收，严谨写法应该放进一个 `_pending` 集合并加 `done_callback` 移除；本参考实现没做，属于可提的改进点。

退避与隔离：

```python
async def _call_with_backoff(self, payloads):
    for attempt in range(self._max_retries + 1):
        try:
            return await self._batch_fn(payloads)
        except RateLimitError:
            if attempt == self._max_retries:
                raise
            cap = min(2.0, 0.05 * (2 ** attempt))     # 0.05, 0.1, 0.2, ... 上限 2s
            await asyncio.sleep(random.uniform(0, cap))

async def _process_batch_with_isolation(self, batch):
    if not batch:
        return
    payloads = [item.payload for item in batch]
    try:
        results = await self._call_with_backoff(payloads)
        for item, res in zip(batch, results):
            if not item.future.done():
                item.future.set_result(res)
    except InvalidBatchInputError as exc:
        if len(batch) == 1:
            if not batch[0].future.done():
                batch[0].future.set_exception(exc)
        else:
            mid = len(batch) // 2
            await asyncio.gather(
                self._process_batch_with_isolation(batch[:mid]),
                self._process_batch_with_isolation(batch[mid:]),
            )
    except Exception as exc:
        for item in batch:
            if not item.future.done():
                item.future.set_exception(exc)
```

实跑发现的两个漏洞，写在这里当反例：

1. **返回值少于请求数时，多出来的 Future 永远悬挂。** `zip(batch, results)` 在第 `len(results)` 条就停了。实测：`batch_fn` 对 4 条请求只返回 1 个结果时，4 个 Future 里有 3 个永远不完成（`submit` 永远卡住）。修法：先检查 `len(results) == len(batch)`，不等就整批 `set_exception` 或按位置单独报错。
2. **`max_retries` 为负时函数隐式返回 `None`。** 循环一次都不执行，`_call_with_backoff` 返回 `None`，随后 `zip(batch, None)` 抛 `TypeError` 被外层 `except Exception` 捕获，整批 future 收到的是 `TypeError` 而不是有意义的错误。修法：构造时 `assert max_retries >= 0`，循环后显式 `raise RuntimeError(“unreachable”)`。

*小结：核心三块代码——`_loop`、`_call_with_backoff`、`_process_batch_with_isolation`；两个边界要记住。*

---

### 七、面试时怎么答

这一节给一个从“Future 解耦”讲到“毒丸二分”的答法。

> 🎯 **面试落点**：先讲为什么需要 Future，再讲窗口的 `deadline` 为什么只设一次，最后讲二分复杂度。

**答题骨架，五句话**

1. `submit` 建 Future、入队、`await fut`；后台 `_loop` 先阻塞取一条，设 deadline，然后 `wait_for` 循环凑批，满批或超窗就派发。
2. 派发用 `create_task` 不等待，否则攒下一批期间没人收队列。
3. 批量调用走 `_call_with_backoff`：只捕 `RateLimitError`，次数用完再抛；等待时间用 `min(2.0, 0.05·2^attempt)` 做上限，`uniform(0, cap)` 做 Full Jitter。
4. `InvalidBatchInputError` 按二分递归隔离，单条时 `set_exception`；其他异常整批失败。
5. 边界：返回条数要与请求条数一致；`max_retries` 不能为负；需要 `shutdown` 优雅停掉后台协程。

**追问 1：为什么用 Full Jitter 而不是固定抖动或固定间隔？**

思路：固定间隔会让所有重试同时发生；Full Jitter 把等待均匀铺到 `[0, cap]`，AWS 的 backoff 实验里它降低重试总量最明显（其博客结论）。

**追问 2：毒丸隔离的调用次数是多少？**

思路：单毒丸时约 `2⌈log₂B⌉ + 1` 次：每一层切一次、干净的那半成功一次。实测 32 条、1 毒丸是 11 次；最坏情况下毒丸多于 1 条，会继续递归，上界是整棵二叉树 O(B)。

**追问 3：`_loop` 里 `wait_for` 超时会不会丢请求？**

思路：理论上 `wait_for` 取消 `queue.get()` 存在与入队同时发生的极窄竞态；工程上可以用 `asyncio.timeout` 包一层、或者超时后检查刚才取消的 get 任务结果是否已到，也可直接用 `queue.get_nowait()` 在超时后做补偿。

**追问 4：怎么优雅停机？**

思路：参考实现没有停机接口。可加 `_closed` 标志，`shutdown` 时停止 `_loop`、让队列里剩余条目失败、`await` 所有派发任务。

*小结：答到“Future 解耦 + deadline 只设一次 + 二分隔离 + 两条边界”就稳了。*

---

### 八、常见误区

**误区一：攒批循环里每轮重设 `deadline`。**

实际是：那会变成“两条间隔不超过 10ms 就一直等”，流量持续时永远不出发。

**误区二：攒满之后直接 `await` 处理函数。**

实际是：处理期间队列没人消费，后面的请求堆着等，吞吐下降。

**误区三：所有异常都重试。**

实际是：输入校验错重试 100 次也是 400；只有 `RateLimitError`（和瞬态错误）才该重试。

**误区四：退避用固定 `2**attempt` 秒。**

实际是：没有上限会睡很久，没有抖动会同步重试；要 `min(cap_max, base·2^k)` + `uniform(0, cap)`。

*小结：四个误区，两个在攒批、两个在重试。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`01.1.10 Agent 运行时与执行`（[KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 微批引擎、重试与隔离 |
| 02.2.12 推理架构 | [KA-N-000086](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000086) | 批量推理与服务端吞吐 |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | 批处理摊薄固定开销 |

**相邻节点**：`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）；`02.2.19 资源管理与成本优化`（[KA-N-000093](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000093)）。

**相关题**：`CONC-008` 异步任务调度器的优雅停机；`CONC-009` LRU + TTL + 单飞缓存；`CONC-007` 流式日志与 Top-K。
