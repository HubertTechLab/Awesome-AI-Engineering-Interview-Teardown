---
id: "CONC-003"
title: "手撕并发执行器——“相同 Key 串行、不同 Key 并行”"
companies: ["阿里云"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-003｜手撕并发执行器——“相同 Key 串行、不同 Key 并行”

`阿里云`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

阿里云 / 阿里千问技术部一面手撕代码（2026 年 9 月）。

**情境、约束与附加信息**

在 Agent 状态更新、订单处理或消息队列并发消费场景中，要求属于同一个 `user_id`（或 `session_id`）的任务必须严格按到达顺序串行执行，而不同 `user_id` 的任务要充分并行。面试官会重点追问：**如果 Key 是无限增长的（如百万级 `session_id`），你的锁字典会不会内存泄漏（OOM）？**

**具体题目**

用 Python `asyncio` 实现一个异步 `KeyedExecutor`，支持相同 Key 串行、不同 Key 并行，并解决海量 Key 下的锁对象内存泄漏问题。

**参考答案**

* **核心架构要点**：为每个活跃 Key 维护一把 `asyncio.Lock` 和一个**引用计数（`ref_count`）**。任务进入时计数加 1，释放锁离开时计数减 1；当计数归零时，立刻从字典中删除该锁对象，彻底杜绝内存泄漏。同时可选配全局 `Semaphore` 限制最大总并发度。

```python
import asyncio
from typing import Any, Callable, Awaitable, Dict, Tuple

class KeyedExecutor:
    def __init__(self, max_concurrency: int = 100):
        # key -> [lock, ref_count]
        self._locks: Dict[str, list] = {}
        self._global_sem = asyncio.Semaphore(max_concurrency)

    async def submit(self, key: str, coro_fn: Callable[[], Awaitable[Any]]) -> Any:
        # asyncio 单线程事件循环下，在 await 之前对 dict 的操作是原子安全的
        entry = self._locks.get(key)
        if entry is None:
            entry = [asyncio.Lock(), 0]
            self._locks[key] = entry
        entry[1] += 1  # 引用计数 +1

        lock = entry[0]
        try:
            async with lock:               # 相同 key 严格串行
                async with self._global_sem:  # 全局并发度保护
                    return await coro_fn()
        finally:
            entry[1] -= 1
            # 当没有任何协程在持有或等待该 key 的锁时，立即回收防内存泄漏
            if entry[1] == 0:
                del self._locks[key]
```
  * **多线程版本追问应对**：如果面试官要求改成多线程（`threading`）版本，必须额外引入一把极轻量的全局元锁 `self._meta_lock = threading.Lock()`，仅用于保护 `self._locks` 字典的查找、增减引用计数和删除操作，切勿在持有 `_meta_lock` 时去获取业务 `lock`，防止死锁。

---

## 解析

读者基础：知道 `asyncio.Lock` 和 `Semaphore`，能写简单的协程并发，没想过“每个 key 一把锁”会有内存问题。

### 一、这题在问什么

在 Agent 状态更新、订单处理、消息队列消费里，同一个 `user_id`/`session_id` 的任务必须严格串行，不同 id 的任务要并行。用 `asyncio` 实现 `KeyedExecutor`，还要解决海量 key 下的锁对象内存泄漏。

真正要考的：在并发里做“按 key 串行”，同时让这个“按 key”的辅助结构<mark>能被自动回收</mark>。

> 💡 **一句话看懂**：每个活跃 key 配一把 `asyncio.Lock` 加一个引用计数，没人等这个 key 了就把它从字典里删掉。

面试官紧跟着会问“一百万个 session_id 怎么办”，就是在看你有没有想过生命周期。

*小结：key→lock 的字典是核心，ref_count 是让它不涨∞ 的关键。*

---

### 二、先看一个场景

这一节用“同一用户的并发更新”说明为什么需要它。

一个 Agent 边流式输出边写记忆：同一个会话连续产生三条消息，分别触发“读取记忆→修改→写回”。如果不加限制，三个协程可能同时读到同一份旧记忆，各自改一个字段，最后一个写覆盖前面两个——**丢失更新**。不同会话之间互不相干，如果为了这一个会话给全局加锁，所有用户都被串行地拖慢。

所以你要的是：**同一 key 的调用排队，不同 key 的调用并行**。直觉写法是给每个 key 现场造一把锁。但当 key 是 session_id 这种“每次都可能是新的”时，字典只增不减——跑一天，几百万把锁常驻内存。

*小结：需求本身就带着一个隐藏的代价——把“按 key 串行”做成字典就会泄漏。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：全局一把锁。**

`async with self.lock: await fn()`。

哪里会出问题：所有 key 全串行，吞吐降到 1。

所以要加：按 key 分锁。

---

**第 2 步 · 现在怎么做：`self.locks[key] = asyncio.Lock()`，存在就复用。**

```python
if key not in self._locks:
    self._locks[key] = asyncio.Lock()
async with self._locks[key]:
    ...
```

哪里会出问题：key 永不过期。百万级 session_id → 百万个 Lock 对象（每个还有 waiters 队列）。一天几 GB 内存。

所以要加：**引用计数**，记录“这个 key 现在有多少协程在等或持有”。归零即删。

---

**第 3 步 · 现在怎么做：引用计数怎么维护才没有竞态。**

单线程事件循环里，在 `await` 之前对 dict 的操作是原子的：`entry = get(key)`，没有就创建；`entry[1] += 1` 然后进入 `async with lock`。释放时 `finally: entry[1] -= 1`；若等于 0，`del self._locks[key]`。

为什么 `entry[1] -= 1` 后还要 `del`？如果只减不删，字典还是留着 key 和 lock 对象。为什么能安全删？计数 0 意味着没有协程持有或正在等这把锁；再来一个同 key 的请求会重新创建锁，那和之前的锁不冲突（之前没有在跑的任务）。

哪里会出问题：**计数减到 0 和删除之间不能有 await**——因为单线程事件循环，只要中间没有 `await`，其他协程不能插入。所以这两句必须紧挨着写在 finally 里。

---

**第 4 步 · 现在怎么做：再加一个全局 Semaphore。**

`async with self._global_sem:` 放在 key 锁里面。

哪里会出问题：没有任何问题——只是可选，控制总并发防下游被打爆。顺序上有讲究：先拿 key 锁再拿全局名额，避免“拿了名额却在等 key 锁”的浪费（虽然也可以反过来）。

---

**第 5 步 · 现在怎么做：多线程版本。**

哪里会出问题：`threading` 下“查字典→加计数→删字典”之间可能被其他线程打断，没有原子性；两线程可能各造一把锁。

所以要加：一把 `_meta_lock` 只保护 dict 的操作；关键纪律是<mark>持有 `_meta_lock` 时不能去 `acquire()` 业务锁</mark>（否则 A 拿 meta 等业务锁、B 拿业务锁等 meta，死锁）。

```mermaid
flowchart TD
  S["submit(key, fn)"] --> L["entry = _locks.get(key)"]
  L --> N{"entry 为空?"}
  N -->|是| C["entry = [Lock(), 0]<br/>_locks[key] = entry"]
  N -->|否| I["entry[1] += 1"]
  C --> I
  I --> W["async with entry[0]<br/>(同 key 串行)"]
  W --> G["async with _global_sem"]
  G --> R["return await fn()"]
  R --> F["finally: entry[1] -= 1"]
  F --> Z{"entry[1] == 0?"}
  Z -->|是| D["del _locks[key]"]
  Z -->|否| E["结束"]
```

*小结：锁→按 key 分锁→引用计数→原子性→并发上限→线程安全，每一层都因为上一层不够。*

---

### 四、关键概念讲透

这一节讲清按 key 串行、引用计数、事件循环原子性、元锁。

**按 key 串行（Keyed Locking）**：相同 key 的临界区互斥，不同 key 不互斥。

**引用计数（ref_count）**：记录有多少任务正持有或等待该 key 的锁；归零表示可回收。

**事件循环的单线程原子性**：在 `await` 之间执行的同步代码不会被其他协程插入执行。

**元锁（meta lock）**：保护“锁字典”本身的那把锁，和业务锁是两层。

**锁护航 / 锁顺序**：多把锁时固定获取顺序避免死锁。

| 对比项 | 全局锁 | 按 key 锁 |
|---|---|---|
| 正确性 | 对 | 对 |
| 并行度 | 1 | 不同 key 并行 |
| 内存 | O(1) | O(活跃 key 数) |
| 复杂度 | 低 | 中 |

| 对比项 | asyncio 版 | threading 版 |
|---|---|---|
| 字典操作是否原子 | 是（无 await） | 否，需元锁 |
| 锁对象 | `asyncio.Lock` | `threading.Lock` |
| 死锁风险 | 低 | 高，注意锁顺序 |

> ⚠️ **这里会翻车**：在 finally 里先 `entry[1] -= 1`，再 `await` 一些清理，然后才 `del`。`await` 给别的协程插队机会——它可能已看到计数为 0 又被新任务复用，然后你删掉它正在用的锁。计数与删除之间**绝不能有 await**。

*小结：核心机制是“用引用计数确定锁的生命期”，前提是知道事件循环的原子性边界。*

---

### 五、举例走一遍

这一节用正常并发、无引用计数泄漏、删除边界三例。

**例 1（正常）：同 key 排队，不同 key 并行。**

- 输入：`submit(“u1”, f1)`、`submit(“u1”, f2)`、`submit(“u2”, g1)`。
- u1 第一次建锁，计数 1，进入 `async with` 并 `await f1()`；它挂起时让出事件循环。
- u1 第二次：复用同一锁，计数 2；`async with` 阻塞在等待。
- u2：另一把锁，计数 1，拿到全局信号量，直接执行。
- f1 结束，finally 计数 1（未归零，不删）；u1 的 f2 拿到锁跑完；f2 结束 finally 计数 0，删 u1。

**例 2（反例）：没有引用计数。**

- 100 万个不同 session_id，各提交 1 个任务。
- 每个都 `lock = asyncio.Lock()` 存进字典，任务完成后**不删**。
- 字典稳定在 100 万条，每条含一个 Lock（对象头 + 内部状态 + waiters）。
- 一天 8000 万 session → OOM。
- ✅ 加 ref_count 后，任务结束计数归零即删，峰值只与“同时活跃”的 key 数有关。

**例 3（边界）：两个任务几乎同时开始和结束。**

- 任务 A 持有 u1 锁跑完，`finally` 计数 1→0，删字典。
- 就在这之后，任务 B 对 u1 提交：`get` 返回 None，建新锁，计数 1。
- 这有问题吗？没有——A 已经结束，新锁不与 A 冲突。
- 但如果 A 的 finally 中先减到 0、又 `await` 了一次再删，B 就可能已用新 entry，A 却把 B 的 entry 删掉——`KeyError` 或丢锁。所以不能有 await。

*小结：例子把“引用计数何时减、何时删、为什么安全”落到具体时序上。*

---

### 六、代码

```python
class KeyedExecutor:
    def __init__(self, max_concurrency=100):
        self._locks: Dict[str, list] = {}
        self._global_sem = asyncio.Semaphore(max_concurrency)

    async def submit(self, key, coro_fn):
        # 这一段在 await 之前，事件循环不会切换，字典操作是原子的
        entry = self._locks.get(key)
        if entry is None:
            entry = [asyncio.Lock(), 0]
            self._locks[key] = entry
        entry[1] += 1                     # ref_count + 1
        lock = entry[0]
        try:
            async with lock:              # 同 key 串行
                async with self._global_sem:
                    return await coro_fn()
        finally:
            entry[1] -= 1                 # +1 与 -1 必成对
            if entry[1] == 0:             # 无协程持有或等待，回收
                del self._locks[key]      # 紧挨着减计数，不留 await
```

第一段：`get` 和 `+=1` 之间没有 await，所以不需要锁保护。

第二段：`try/finally` 保证哪怕 `coro_fn` 抛异常或 `cancel`，计数也会减少，不会让 key 的锁永远留在字典。

第三段：删除只在计数归零时；归零意味着没有其他协程引用这个 entry。全局 Semaphore 是可选项，在 key 锁内部再取。

多线程版关键片段：

```python
with self._meta_lock:                      # 只保护字典
    entry = self._locks.get(key)
    if entry is None:
        entry = [threading.Lock(), 0]; self._locks[key] = entry
    entry[1] += 1
lock = entry[0]
lock.acquire()                             # 离开 meta_lock 后再等业务锁
try:
    return fn()
finally:
    lock.release()
    with self._meta_lock:
        entry[1] -= 1
        if entry[1] == 0: del self._locks[key]
```

要点：`_meta_lock` 里只做 O(1) 的字典操作；`lock.acquire()` 在 meta 外调用，避免“拿着 meta 等业务锁”。

*小结：asyncio 版靠“无 await 即原子”；threading 版靠“元锁只护字典、不碰业务锁”。*

---

### 七、面试时怎么答

这一节给“每 key 一把锁 + 引用计数回收”的完整说法。

> 🎯 **面试落点**：能说出“为什么一定能删”（计数为 0 = 没人在等）和“为什么无竞态”（= 无 await）。

**答题骨架，五句话**

1. 结构：`_locks: Dict[key, [Lock, ref_count]]`。
2. 提交时：无则建，ref+1；`async with lock` 串行；再套一个 `Semaphore` 控总量。
3. 释放：finally ref-1；归零即 `del`，防止海量 key OOM。
4. 为什么安全：asyncio 在 await 之间不切换协程，取锁、加计数、减计数删除都是同步代码。
5. 线程版：加一把 meta lock 护字典；拿 meta 不拿业务锁，防死锁。

一分钟口述：

“字典存 key 到锁和引用计数。submit 时先在字典取：没有就建一把 Lock、计数初始 0；计数加 1。然后 await 这把锁拿进去，外面可选套一个全局 Semaphore。执行完 finally 里计数减 1，如果归零就把这个 key 从字典删掉。为什么敢删？因为计数等于这个 key 目前在等或持有锁的协程数，为零说明没人持有也没人等，重新来时再造一把新的就行。为什么减 1 和删之间不会出事？单线程事件循环，在 await 之前是同步执行，别人插不进来。如果改成多线程，就要一把只保护字典的 meta lock，并且拿 meta lock 时绝不能去拿业务锁，否则死锁。”

加分项：说“`try/finally` 应对取消和异常”；说“先拿 key 锁再拿全局名额”；说“ref_count 用 list 包可变对象”。

听着不扎实的说法：说“用 WeakRef 就行”（Lock 不总是能被弱引用管理，且持有者强引用时不回收）；说“定期清理”（会删掉正在使用的锁）；线程版在 meta 锁里 acquire 业务锁。

**追问 1：如果同一 key 有一万个请求在排队，会不会有问题？**

思路：每个都在 `async with lock` 上等待，占一个 task 和内存；需要靠业务侧的背压（拒绝、合并、超时）。

**追问 2：为什么不用 WeakKeyDictionary？**

思路：`async with self._locks[key]` 时外部有强引用，若锁对象不再被字典持有就被回收，可能出现两把锁并存；语义不可靠。

**追问 3：如果任务被 cancel 会怎样？**

思路：`async with lock` 抛 CancelledError，进入 finally 减计数；计数器不会漏。

**追问 4：线程版里能不能“拿着 meta 等业务锁”？**

思路：会让持有业务锁、又要回 meta 改计数的线程反过来等 meta，形成循环等待；必须分层。

*小结：好答案的标志是“能说清为什么不会泄漏，也不会误删”。*

---

### 八、常见误区

**误区一：锁字典不会有大问题。**

实际是：key 基数无界时，不回收就是 O(活跃过) 的内存。

**误区二：引用计数可以用普通 int。**

实际是：要修改它，得放进可变容器或类属性；否则改的是局部变量。

**误区三：asyncio 版也需要加锁。**

实际是：await 之间的事件循环单线程执行保证了字典操作原子。

**误区四：线程版拿 meta 锁后顺手把业务锁也拿了。**

实际是：这会破坏锁层级，可能导致死锁。

*小结：四个误区对应“生命周期、可变容器、并发假设、锁顺序”。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 并发执行器与内存管理 |
| 01.1.10 Agent 运行时与执行 | [KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033) | 会话状态更新 |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | 锁、字典、原子性 |

**相邻节点**：`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）。

**相关题**：`CONC-001` 异步 DAG 执行器；`CONC-008` 优雅停机；`CONC-009` 分布式缓存 + Singleflight。
