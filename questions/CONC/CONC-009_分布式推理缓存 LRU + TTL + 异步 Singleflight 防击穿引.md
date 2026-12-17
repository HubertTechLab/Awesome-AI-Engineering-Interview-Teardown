---
id: "CONC-009"
title: "手撕代码——分布式推理缓存 LRU + TTL + 异步 Singleflight 防击穿引擎"
companies: ["字节跳动", "美团"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-009｜手撕代码——分布式推理缓存 LRU + TTL + 异步 Singleflight 防击穿引擎

`字节跳动`　`美团`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

美团 / 字节跳动 AI 网关与高并发后端一面手撕题。

**情境、约束与附加信息**

在 AI 网关的向量化/重排（Embedding / Rerank）缓存层，高并发下经常出现“某个热点文档切片刚过期的 10 毫秒内，1000 个并发请求同时未命中缓存，瞬间穿透打爆下游 GPU Rerank 服务（缓存击穿 / Thundering Herd）”。要求用 Python `asyncio` 实现一个线程/协程安全的 `AsyncSingleflightLRUCache`：
1. 支持最大容量 `capacity`（基于 `OrderedDict` 实现严格 $O(1)$ LRU 淘汰）与 `ttl` 过期时间（使用单调时钟 `time.monotonic()`）；
2. 当多个协程同时请求同一个未命中或已过期的 `key` 时，**只允许第 1 个协程真正去执行异步回源函数 `loader_fn(key)`，其余 999 个协程自动挂起等待并共享这 1 次回源结果**（且若回源抛异常，所有等待协程都能收到异常且不污染缓存）。

**具体题目**

编写完整可运行的 Python 代码，并说明在 `asyncio` 下，如果第 1 个回源协程被外部调用方取消（`CancelledError`），如何防止连带把其他 999 个正在等待的协程全部误杀。

**参考答案**

* **核心并发防坑技巧（`asyncio.shield` 保护共享回源任务）**：在 Python `asyncio` 中，如果 100 个协程共同 `await` 同一个 `asyncio.Task`（或 `Future`），当第 1 个等待者因为自身超时被外部 `cancel()` 时，直接 `await task` 会把取消信号传染给底层回源任务，导致其他 99 个没超时的调用方全部跟着崩溃！因此必须使用 `await asyncio.shield(inflight_task)` 隔离单个调用方的取消传播。

```python
import asyncio
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

class AsyncSingleflightLRUCache:
    def __init__(self, capacity: int = 1024, ttl_seconds: float = 60.0):
        assert capacity > 0
        self.capacity = capacity
        self.ttl = ttl_seconds
        # key -> (value, expire_at)
        self._cache: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
        # key -> 正在执行回源的后台 Task
        self._inflight: Dict[str, asyncio.Task] = {}

    def _get_valid(self, key: str) -> Tuple[bool, Any]:
        if key not in self._cache:
            return False, None
        val, expire_at = self._cache[key]
        if time.monotonic() >= expire_at:
            del self._cache[key]
            return False, None
        # 命中有效缓存，刷新 LRU 活跃顺序
        self._cache.move_to_end(key)
        return True, val

    def _put(self, key: str, value: Any) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        elif len(self._cache) >= self.capacity:
            # 淘汰最久未使用的队首元素
            self._cache.popitem(last=False)
        self._cache[key] = (value, time.monotonic() + self.ttl)

    async def get_or_load(
        self, key: str, loader_fn: Callable[[str], Awaitable[Any]]
    ) -> Any:
        # 1. 快路径：命中未过期缓存直接返回
        hit, val = self._get_valid(key)
        if hit:
            return val

        # 2. Singleflight 合并：检查是否已有同 key 的回源任务在途
        task = self._inflight.get(key)
        if task is None:
            async def _fetch_and_store() -> Any:
                try:
                    data = await loader_fn(key)
                    self._put(key, data)
                    return data
                finally:
                    # 无论成功、业务异常或取消，必须清理 inflight 注册表防死锁
                    self._inflight.pop(key, None)

            task = asyncio.create_task(_fetch_and_store())
            self._inflight[key] = task

        # 3. 使用 asyncio.shield 防止单个调用方超时取消时连带杀死共享回源任务
        return await asyncio.shield(task)
```

---

## 解析

读者基础：会用 `OrderedDict`，知道 asyncio 的 `Task`、`await` 与 `CancelledError`，但没写过“多个协程共享一次异步回源”的合并逻辑。

### 一、这题在问什么

给 Embedding / Rerank 的推理缓存层写一个 `AsyncSingleflightLRUCache`：

- `capacity` 限制容量、按 LRU 淘汰，`O(1)`；
- `ttl` 过期，用 `time.monotonic()`；
- 同一个 key 缓存未命中时，多个协程并发来取，**只让第一个真正去调 `loader_fn(key)`**，其余挂起等同一个结果；
- 回源抛异常时，所有等待者都收到异常，且不污染缓存。

还要回答：如果第一个等待者被外部 `cancel()`，怎么不连带把其他等待者一起取消。

真正想考的是：<mark>“同一个 key 的并发回源合并成一次”和“单个调用方的取消不能传播给共享任务”</mark>。

> 💡 **一句话看懂**：`OrderedDict` 做 LRU，`monotonic` 判过期，`_inflight` 字典保证每个 key 只有一个回源 `Task`，`asyncio.shield` 把等待者的取消与这个共享 `Task` 隔开。

*小结：缓存本身很简单，难的是“合并”和“取消隔离”。*

---

### 二、先看一个场景

这一节用“热点 key 刚过期”的一幕说明击穿怎么发生。

一份财报的切片向量在缓存里躺了 60 秒，刚好到期。这一毫秒有 1000 个请求都要这个 key 的 rerank 结果：

- 每个请求都 `get` → 过期 → miss；
- 每个都去调下游 GPU 服务 → 1000 个一模一样的请求同时打过去；
- 下游排队、超时、雪崩，而其实算一次就够了，另外 999 个结果完全一样。

这就是**缓存击穿（thundering herd）**。修复思路：第一个发现 miss 的请求去“占坑”，发起一次回源；后来的请求看到有人在算，就挂在同一个结果上等。算完写缓存，大家共享一份结果。

这里有个新的危险：请求 A 挂了等待，但它自己的超时到了被取消。如果取消能顺着 `await` 传给那个共享的回源任务，1000 个等待者就被 A 一个人“连坐”了。

*小结：合并解决重复计算，shield 解决连坐。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：用普通 `dict` 存 `key → (value, expire_at)`。**

哪里会出问题：容量无限增长；到期判断要自己遍历；淘汰时不知道谁最久没用。

所以要加：`OrderedDict`。命中时 `move_to_end(key)` 把该 key 移到最新；插入时若满了就 `popitem(last=False)` 淘汰最旧的。`move_to_end` 和 `popitem` 都是 O(1)，所以严格 O(1) LRU。

---

**第 2 步 · 现在怎么做：用 `time.time()` 记过期时间。**

哪里会出问题：系统时钟会被 NTP 校正往回拨或往前跳，过期时间跟着乱。

所以要加：`time.monotonic()`。它在单进程内只增不减。注意它不能跨机器比较——缓存是单进程内存结构，这点没问题。

---

**第 3 步 · 现在怎么做：查到过期就删，返回 miss。**

哪里会出问题：它只是单线程视角的“删完就走”。并发 `get_or_load` 时，两个协程同一时刻都能看到 miss。

所以要加：**单飞（Singleflight）**——`_inflight: Dict[str, asyncio.Task]`。`get_or_load` 发现 miss 后先查 `_inflight`：

- 有：直接 await 那个已有 task；
- 没有：`create_task` 一个 `_fetch_and_store()`，登记进 `_inflight`，再 await。

注意：`get_or_load` 里从 `_inflight.get` 到 `create_task` 到 `_inflight[key] = task` 之间**没有 `await`**，所以事件循环不会切去执行别的协程，不会出现两个协程都建 task 的竞态。

---

**第 4 步 · 现在怎么做：回源结束要清理登记。**

哪里会出问题：如果 task 结束了 `_inflight[key]` 还留着，这个 key 以后永远走“等待已有 task”分支，而那个 task 早就完了——新的请求拿到的要么是旧结果，要么永远等一个不会更新的东西。

所以要加：`try/finally` 里 `self._inflight.pop(key, None)`。成功、业务异常、被取消，三种路径都清理。

另外：回源失败不能写缓存；`_put` 放在 `loader_fn` 返回之后，抛异常自然走不到。

---

**第 5 步 · 现在怎么做：等待者直接 `await task`。**

哪里会出问题：`asyncio` 里多个协程 `await` 同一个 task，其中一个被 `cancel()`，取消会传到底层 task，其余全部收到 `CancelledError`。

所以要加：`return await asyncio.shield(task)`。`shield` 返回一个新的外层 future，等待者取消只取消外层，里面的 task 不受影响——其余等待者照常拿到结果。代价是：如果**所有**等待者都取消了，task 仍会在后台跑完并写入缓存（这通常是好事，下一次请求直接命中）。

```mermaid
flowchart TD
  A["get_or_load(key, loader)"] --> B["_get_valid(key)"]
  B -->|命中| R["返回值 + move_to_end"]
  B -->|未命中/过期| C{"_inflight.get(key)"}
  C -->|已有 task| S["await asyncio.shield(task)"]
  C -->|没有| D["create_task(_fetch_and_store)<br/>_inflight[key] = task<br/>（这中间无 await，无竞态）"]
  D --> S
  S --> E["loader_fn(key) 成功 → _put(key, val)"]
  S --> F["loader_fn 抛异常 → 所有等待者收到"]
  E --> G["finally: _inflight.pop(key)"]
  F --> G
```

*小结：五步分别对应容量、时钟、并发合并、清理、取消隔离。*

---

### 四、关键概念讲透

这一节讲清 LRU、TTL、单飞、shield、缓存击穿。

**LRU（Least Recently Used）**：淘汰最久未被访问的项；用 `OrderedDict` 的“移到末尾 + 弹队首”两个 O(1) 操作实现。

**TTL（Time To Live）**：写入时记 `now + ttl`，读取时比较当前 `monotonic()`。

**单飞（Singleflight）**：同一个 key 的并发回源请求合并成一次，结果共享给所有等待者。

**击穿 / 惊群（Thundering Herd）**：热点 key 过期瞬间大量请求同时回源。

**`asyncio.shield`**：保护内层任务不受外层等待者取消的影响；取消外层只会让当前等待者抛 `CancelledError`。

| 对比项 | `asyncio.shield(task)` | 直接 `await task` |
|---|---|---|
| 等待者被取消时 | 内层 task 不受影响 | 内层 task 被取消 |
| 其余等待者 | 正常拿结果 | 全部 `CancelledError` |
| 适用 | 多协程共享的一个任务 | 独占任务 |

| 对比项 | 单飞 Singleflight | 普通锁 |
|---|---|---|
| 并发读 | 都共享同一结果 | 串行，后到的再查一次缓存 |
| 目的 | 减少重复回源 | 保护临界区 |
| 失败时 | 所有等待者一起收到异常 | 各自重试 |

> ⚠️ **这里会翻车**：`_inflight.pop(key, None)` 写成没有 key 判断的 `del`，在“task 被取消后又完成一批”路径下会抛 `KeyError`——用 `pop(key, None)` 最省事。

*小结：概念不多，核心是“一次回源、多人共享、互不连坐”。*

---

### 五、举例走一遍

这一节用并发合并、取消隔离、LRU+TTL 三个例子。

**例 1（正常）：100 个协程同时取同一个 key。**

- 输入：`capacity=4, ttl=1s`，`loader` 每次 `sleep(0.05)` 并返回 `“val-k1”`。
- 过程：100 个协程同批执行 `get_or_load(“k1”, loader)`。第一个未命中，建 task 登记；其余 99 个看到 `_inflight[“k1”]`，`shield` 等待。
- 实测：`loader` 只被调用 **1 次**，100 个返回值全部相同（`“val-k1”`）。

**例 2（反例 / 边界）：等待者被取消。**

- 10 个协程同批等 `“k3”`，0.01 秒后取消第 0 个。
- 直接 `await task` 时：task 被取消，其余 9 个也会抛 `CancelledError`。
- 加 `shield` 后实测：第 0 个抛 `CancelledError`；其余 9 个全部拿到 `“val-k3”`；`loader` 仍只跑 1 次。

**例 3（边界）：失败与 LRU + TTL。**

- 失败：10 个并发请求遇到 `loader` 抛 `RuntimeError(“downstream down”)` → 10 个都收到 `RuntimeError`；`“k2”` 不在缓存、也不在 `_inflight`（实测）；紧接着再请求一次就能成功（说明清理干净了）。
- LRU：`capacity=2`，取 a、取 b、再取 a（a 变最近）、取 c → `b` 被淘汰，`a`、`c` 留下（实测）。
- TTL：`ttl=0.05s`，取 x 后睡 0.06 秒再查 → 已过期被删（实测）。

*小结：例 1 验合并，例 2 验隔离，例 3 验异常与淘汰。*

---

### 六、代码

主干（与参考实现一致，验证通过）：

```python
async def get_or_load(self, key, loader_fn):
    hit, val = self._get_valid(key)        # 1) 命中直接返回，顺便 move_to_end
    if hit:
        return val

    task = self._inflight.get(key)          # 2) 已有回源任务就共享
    if task is None:
        async def _fetch_and_store():
            try:
                data = await loader_fn(key)
                self._put(key, data)        # 3) 成功才写缓存
                return data
            finally:
                self._inflight.pop(key, None)   # 4) 成功/异常/取消都清理

        task = asyncio.create_task(_fetch_and_store())
        self._inflight[key] = task

    return await asyncio.shield(task)       # 5) 与等待者的取消隔离
```

逐段说明：

- 第 1 步 `_get_valid` 里 `move_to_end` 只在命中时调用；过期时直接 `del` 并返回未命中，所以“读时清理过期项”是惰性的。
- 第 2 步和第 4 步是配对的：登记发生在 `create_task` 之后、第一次 `await` 之前（`create_task` 只调度不执行），清理放在 `finally`，所以不会出现“有 task 没登记”或“有登记没 task”。
- 第 3 步 `_put` 在 `await loader_fn` 之后，异常时不会执行到，缓存不会被污染。
- 第 5 步 `shield` 是这题的关键：没有它，任何一人的超时都能把其余 999 人的结果打掉。

写入与读取的细节：

```python
def _put(self, key, value):
    if key in self._cache:
        self._cache.move_to_end(key)
    elif len(self._cache) >= self.capacity:
        self._cache.popitem(last=False)     # 队首 = 最久未使用
    self._cache[key] = (value, time.monotonic() + self.ttl)

def _get_valid(self, key):
    if key not in self._cache:
        return False, None
    val, expire_at = self._cache[key]
    if time.monotonic() >= expire_at:
        del self._cache[key]
        return False, None
    self._cache.move_to_end(key)
    return True, val
```

一个容易被追问的点：如果 `loader_fn` 抛的是 `CancelledError`（而不是普通异常），`finally` 仍然会执行并清理 `_inflight`，所以不会被“卡住”。

*小结：三行关键代码——`shield`、`finally` 里的 `pop`、`_put` 放在 await 之后。*

---

### 七、面试时怎么答

这一节给一个“LRU + TTL + 单飞 + shield”的答法。

> 🎯 **面试落点**：主动说 `OrderedDict` 的 O(1) 操作、`monotonic` 的理由、`shield` 的作用。

**答题骨架，五句话**

1. 结构：`OrderedDict` 存 `key → (value, expire_at)`；`_inflight` 字典存 `key → Task`。
2. 命中：`_get_valid` 检查过期（`monotonic`），未过期则 `move_to_end` 返回；过期删掉当 miss。
3. 未命中：查 `_inflight`，没有则 `create_task` 一个回源并 `finally` 清理，有则共享；回源成功才 `_put`，满了 `popitem(last=False)`。
4. 等待：`await asyncio.shield(task)`，单个等待者被取消不会影响底层 task 和其他人。
5. 边界：异常对所有等待者可见、不写缓存；所有等待者都取消时，回源仍会完成并写缓存。

一分钟口述：

“缓存用 OrderedDict 存 key 到值和过期时间的元组，过期时间用 monotonic 算。get 时如果过期就删掉，没过期就 move_to_end 并更新 LRU 顺序。写入时如果 key 不存在且满了，popitem(last=False) 淘汰队首。防击穿用一个 inflight 字典：get_or_load 先查缓存，没命中就查 inflight，没有就 create_task 一个后台回源并把它存进去，回源成功就写缓存、finally 里把它从 inflight 删掉——因为 create_task 到赋值之间有没 await，不会有竞态。等待者不是直接 await 那个 task，而是 await asyncio.shield(task)，这样某个调用方自己的超时取消只取消外层等待，底层的共享 task 不受影响，其他等待者继续拿结果。回源抛异常时所有人一起收到，缓存不写入，inflight 也会被 finally 清掉。”

加分项：说“`_inflight` 的清理放 `finally`”；说“同步代码段无 await 所以无需锁”；说“shield 的代价是所有等待者取消后回源仍继续”。

听着不扎实的说法：说“加个 asyncio.Lock 就行”（锁会让后来的请求重新查一次缓存，而且锁没法在回源完成前让等待者共享结果）；说 `await task` 就完事（取消会传染）；说“过期用 `time.time()`”（可被回拨）。

**追问 1：如果回源函数本身卡死永远不返回，inflight 会怎样？**

思路：这个 key 永远有 inflight，所有后续请求都挂在 shield 上；要给 loader 套 `asyncio.wait_for` 超时，超时当异常处理并清理 inflight。

**追问 2：分布式多机还能用这个 cache 吗？**

思路：单机的 inflight 只能合并本机请求；多机需要分布式锁或“逻辑过期 + 异步刷新”，或让各机自己做单飞 + 共享 Redis 缓存。

**追问 3：`_get_valid` 是同步方法，多个协程并发调用安全吗？**

思路：安全——asyncio 单线程事件循环，同步方法内部没有 await，不会被打断。

**追问 4：TTL 到期时读方必须等待回源吗？**

思路：看策略。上面的实现是同步阻塞等待新值；若想低延迟，可用“逻辑过期”——返回值已过期，但同时触发异步刷新，由后台更新（代价短时间返回旧值）。

*小结：答好的标志是能说清“并发合并”与“取消隔离”两件事。*

---

### 八、常见误区

**误区一：`await task` 和 `await shield(task)` 效果一样。**

实际是：waiters 取消会传播到 task；shield 把外层取消和内层任务隔开。

**误区二：`_inflight` 不用清理，反正缓存会挡住。**

实际是：不清理会让后续请求永远等一个已完成（或被取消）的 task。

**误区三：LRU 用 `sorted(..., key=last_access)` 就行。**

实际是：每次访问排序是 O(N log N)，不是 O(1)；`OrderedDict` 的 `move_to_end` + `popitem` 才是 O(1)。

**误区四：过期时间用 `time.time()` 没问题。**

实际是：NTP 回拨会让过期时间“续命”，应使用 `monotonic`。

*小结：四个误区对应合并、清理、复杂度、时钟。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`02.2.11 AI 存储与数据系统`（[KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 缓存、并发的服务层 |
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | 缓存淘汰与 TTL |
| 02.2.13 大模型推理优化 | [KA-N-000087](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000087) | 推理网关的缓存加速 |

**相邻节点**：`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）；`01.1.05 工作流与编排`（[KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028)）。

**相关题**：`CONC-002` AI 生成的并发缓存中的 Bug；`CONC-003` KeyedExecutor 的引用计数；`CONC-010` 动态微批与毒丸隔离。
