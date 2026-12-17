---
id: "CONC-008"
title: "AI-Assisted Coding 实战——异步任务调度器的优雅停机（Graceful Shutdown）"
companies: ["Anthropic", "Meta"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-008｜AI-Assisted Coding 实战——异步任务调度器的优雅停机（Graceful Shutdown）

`Anthropic`　`Meta`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

Meta AI-Assisted Coding Round / Anthropic Concurrency Round（2026 年下半年高频考点）。

**情境、约束与附加信息**

在生产级推理或 Agent 后台 Worker 滚动发版（Rolling Update）时，进程会收到 Kubernetes 发来的 `SIGTERM` 停机信号。AI 生成的初版异步任务队列往往直接取消所有协程或直接退出，导致**正在写数据库或扣款的任务被腰斩，且排队中的上游调用方永远收不到失败通知而挂起超时**。

**具体题目**

用 Python `asyncio` 实现一个支持并发限流的异步任务执行器 `GracefulTaskRunner`，实现 `submit` 与 `shutdown(timeout)`：
1. 一旦调用 `shutdown`，立即拒绝任何新任务提交（抛出 `RuntimeError`）；
2. 所有**排队中尚未开始执行**的任务必须立即被取消，且其对应的 `Future` 收到 `asyncio.CancelledError`（绝不能让调用方死等）；
3. 所有**已经开始运行（In-Flight）**的任务必须允许其正常跑完；若超过 `timeout` 仍未结束，再强制取消并回收资源。

**参考答案**

* **关键并发陷阱**：不能简单调用 `task.cancel()` 去取消“尚未开始执行”的包装协程后就撒手不管——如果调用方 `await runner.submit(coro)` 正挂在外部等待结果，必须确保外层 `Future` 在内部任务被取消时第一时间收到异常通知。通过将“排队队列 (`asyncio.Queue`)”与“工作协程池”解耦，在 `shutdown()` 瞬间清空队列并逐个对排队的 `Future` 调用 `fut.cancel()`，即可做到微秒级精准取消排队任务而不惊扰正在运行的任务。

```python
import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Set

@dataclass
class _QueuedJob:
    coro_fn: Callable[[], Awaitable[Any]]
    future: asyncio.Future

class GracefulTaskRunner:
    def __init__(self, max_workers: int = 4):
        self._max_workers = max_workers
        self._queue: asyncio.Queue[Optional[_QueuedJob]] = asyncio.Queue()
        self._in_flight: Set[asyncio.Task] = set()
        self._shutting_down = False
        self._workers = [
            asyncio.create_task(self._worker_loop(), name=f"worker-{i}")
            for i in range(max_workers)
        ]

    def submit(self, coro_fn: Callable[[], Awaitable[Any]]) -> asyncio.Future:
        if self._shutting_down:
            raise RuntimeError("Runner is shutting down; refusing new tasks.")
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._queue.put_nowait(_QueuedJob(coro_fn=coro_fn, future=fut))
        return fut

    async def _worker_loop(self):
        while True:
            job = await self._queue.get()
            if job is None:  # 停机毒丸信号
                self._queue.task_done()
                break

            # 若排队期间已被取消，跳过执行
            if job.future.cancelled():
                self._queue.task_done()
                continue

            # 包装为受追踪的 in-flight 任务，确保 shutdown 时不会误伤正在跑的任务
            exec_task = asyncio.create_task(job.coro_fn())
            self._in_flight.add(exec_task)
            try:
                result = await exec_task
                if not job.future.done():
                    job.future.set_result(result)
            except asyncio.CancelledError:
                if not job.future.done():
                    job.future.cancel()
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._in_flight.discard(exec_task)
                self._queue.task_done()

    async def shutdown(self, timeout: float = 10.0) -> None:
        if self._shutting_down:
            return
        # 1. 立刻关闭入口闸门，拒绝新请求
        self._shutting_down = True

        # 2. 清空所有排队中尚未启动的任务，立刻通知调用方已取消
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                if item is not None and not item.future.done():
                    item.future.cancel()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break

        # 3. 投递毒丸让空闲 Worker 退出
        for _ in range(self._max_workers):
            self._queue.put_nowait(None)

        # 4. 等待正在运行的 In-Flight 任务完成（带超时强杀兜底）
        if self._in_flight:
            done, pending = await asyncio.wait(self._in_flight, timeout=timeout)
            if pending:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        await asyncio.gather(*self._workers, return_exceptions=True)
```

---

## 解析

读者基础：写过 `asyncio.create_task` 和 `asyncio.Queue`，知道 `CancelledError`，但没设计过“收到 SIGTERM 后怎么收尾”的流程。

### 一、这题在问什么

实现一个支持并发限流的异步任务执行器 `GracefulTaskRunner`，有 `submit` 和 `shutdown(timeout)`。停机时：

1. 立刻拒绝新任务（抛 `RuntimeError`）；
2. 排队中还没开始的任务立即取消，且调用方的 `Future` 收到 `CancelledError`，不能死等；
3. 已经开始跑的任务让它跑完；超过 `timeout` 还没完再强制取消。

真正考的是：<mark>“取消”和“跑完”是两件事——排队中和已经在跑的任务必须被区别对待</mark>。

> 💡 **一句话看懂**：`shutdown` 先把闸门关掉，再把队列里的任务清空并逐个 `future.cancel()`，然后投毒丸让空闲 worker 退出，最后只等待已经在跑的任务（带超时强杀）。

面试官要看你是否知道“取消一个外层包装协程”不等于“调用方被通知”。

*小结：入口要拒、排队要撤、在跑要等、超时要杀。*

---

### 二、先看一个场景

这一节用一次滚动发版说明“硬退出”会坏在哪。

晚上 10 点做滚动更新，Kubernetes 给进程发 `SIGTERM`。此时：

- 有 2 个任务正在执行，其中一个刚扣完款、正要写“订单完成”；
- 队列里排着 20 个任务，它们的调用方正 `await runner.submit(...)` 等结果；
- 还有新请求进来，想提交任务。

如果收到信号就把所有 task 一 `cancel()` 并退出：在跑的那笔扣款没有完成后续写入，账对不上；排队的那 20 个调用方永远等不到任何返回，直到自己超时——上游以为“还在处理”，其实任务已经没了。

正确做法是：**先关门、把排队中的明确取消并通知，等在跑的写完，实在等不了再取消。**

*小结：优雅停机的核心是把“状态”和“等待者”都收干净。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：`submit` 起一个 task 直接返回。**

哪里会出问题：新任务在 shutdown 期间还能进来，停机永远停不完。

所以要加：一个 `_shutting_down` 标志，`submit` 第一行检查，为真就抛 `RuntimeError`。

---

**第 2 步 · 现在怎么做：取消排队任务——遍历队列，`task.cancel()`。**

哪里会出问题：如果 `submit` 返回给调用方的是一个包装 task，调用方 `await fut` 时，包装 task 被取消，Future 未必会以 `CancelledError` 结束；而且直接取消 worker 正在 `await` 的包装协程也会把正在跑的一起杀。

所以要加：把“排队”和“执行”拆开——`submit` 创建并返回一个独立的 `Future`；`_QueuedJob` 里只存 `coro_fn` 和这个 `future`；worker 从队列取出后才 `create_task(coro_fn())` 并 `await` 它。这样 shutdown 只需要清空队列、对每个排队 job 的 `future.cancel()`，就能以微秒级精度只取消排队的，不碰在跑的。

---

**第 3 步 · 现在怎么做：worker 自己的退出。**

哪里会出问题：worker 一直 `await queue.get()`，shutdown 之后它们不会自己结束；直接 `gather(workers)` 会永远挂着。

所以要加：投 `None` 作为毒丸，每个 worker 拿到就退出。**投多少个**？等于 worker 数——每个 worker 只会消费一个毒丸。**什么时候投**？清空队列之后。

---

**第 4 步 · 现在怎么做：等待正在跑的任务。**

哪里会出问题：worker 把正在跑的任务包成了一个内部 task，但外部并不知道有哪些；如果 shutdown 只 `gather(workers)`，worker 会被那个慢任务卡住，timeout 形同虚设。

所以要加：worker 把每个 `exec_task` 放进 `self._in_flight` 集合（跑完 discard）。`shutdown` 里 `await asyncio.wait(self._in_flight, timeout=timeout)`；有 `pending` 就 `cancel()` 再 `gather(..., return_exceptions=True)` 等它收尾。取消后 worker 里 `except asyncio.CancelledError` 会把对应 `job.future.cancel()`，调用方收到取消。

---

**第 5 步 · 现在怎么做：别让异常把 worker 弄死。**

哪里会出问题：`exec_task = asyncio.create_task(job.coro_fn())` 这一句不在 `try` 里。如果调用方传进来的 `coro_fn` 是个普通函数、一调用就抛（比如 `def bad(): raise ValueError`），异常会在这行抛出 → 整个 `_worker_loop` 退出 → 这个 `job.future` 永远不被设置结果 → 调用方永久挂起。

实测：提交 `bad` 后 0.05 秒，worker 的 task 已 `done()`、`future` 既没 done 也没 cancelled。✅ 修复：把 `coro_fn()` 的调用也放进 `try`，并在 `except BaseException` 里 `set_exception` 或 `cancel`。

```mermaid
flowchart TD
  S["shutdown(timeout)"] --> G1["_shutting_down = True<br/>新 submit 直接抛 RuntimeError"]
  G1 --> D["清空队列: get_nowait<br/>逐个 future.cancel() + task_done"]
  D --> P["put_nowait(None) × max_workers"]
  P --> W{"in_flight 非空?"}
  W -->|是| T["await asyncio.wait(in_flight, timeout)"]
  T --> K{"有 pending?"}
  K -->|是| C["task.cancel() → gather"]
  K -->|否| J["await gather(workers)"]
  C --> J
  W -->|否| J
  J --> E["返回"]
```

*小结：台阶是——拒新 → 撤销排队 → 毒丸退空闲 → 等在跑 → 超时强杀 → 防 worker 被异常打死。*

---

### 四、关键概念讲透

这一节讲清 Future/task 关系、取消语义、毒丸、in-flight、优雅停机。

**Future 与 Task**：`Future` 是“将来会有结果”的占位；`Task` 是运行协程的 Future。`submit` 返回独立 `Future`，让调用方等待的是它，而不是 worker 的执行细节。

**取消（cancel）**：对 task 调 `cancel()` 会在它下一个挂起点抛 `CancelledError`；若任务是 `await fut`，则 `fut.cancel()` 会让等待方收到 `CancelledError`。

**毒丸（None 哨兵）**：队列里的特殊元素，消费者读到就知道退出。

**in-flight**：已经拿到 worker、正在执行尚未完成的任务集合。

**优雅停机**：拒绝新请求 → 撤销未开始 → 等待进行中（限时）→ 清理退出。

| 对比项 | 取消排队任务 | 取消在跑任务 |
|---|---|---|
| 是否安全 | 安全（还没开始） | 可能留下半成品（写库写一半） |
| shutdown 行为 | 立即 `future.cancel()` | 先等 `timeout`，超时才 cancel |
| 调用方感知 | `CancelledError` | 正常结果或 `CancelledError` |

| 对比项 | 直接 `task.cancel()` 包装任务 | 队列 + 独立 Future |
|---|---|---|
| 调用方通知 | 依赖包装任务把取消传出来 | `future.cancel()` 直接生效 |
| 区分排队/在跑 | 需要额外状态 | 队列=排队，in_flight=在跑 |
| 复杂度 | 低但容易误伤 | 稍高但语义清晰 |

> ⚠️ **这里会翻车**：把 `coro_fn()` 的调用放在 `try` 外面。单测里 `coro_fn` 都是 `async def` 不会同步抛；线上有人传错一个普通函数，worker 静默死掉，调用方挂到天荒地老。

*小结：把“排队”和“在跑”分成两个容器，是这道题全部设计的出发点。*

---

### 五、举例走一遍

这一节用正常停机、超时强杀、边界三例。

**例 1（正常）：2 个在跑、4 个排队。**

- 输入：2 个 worker，提交 6 个各耗时 0.05 秒的任务，等 0.01 秒后调用 `shutdown(timeout=1.0)`。
- 过程：前 2 个已被 worker 取走进入 `_in_flight`；后 4 个在队列里。shutdown 清空队列 → 4 个 future 变 cancelled；`wait(in_flight, 1.0)` 等前 2 个跑完；投 2 个 `None`；worker 退出。
- 实测：6 个 future 状态 = `['done', 'done', 'cancelled', 'cancelled', 'cancelled', 'cancelled']`；日志只有 2 个 start、2 个 end。
- 之后再 `submit` 抛 `RuntimeError`（实测）。

**例 2（正常）：超时强杀。**

- 1 个 worker，提交一个 `sleep(10)` 的任务，0.01 秒后 `shutdown(timeout=0.1)`。
- 过程：`wait` 0.1 秒后 pending 非空 → `cancel()` → `gather(return_exceptions=True)` 等取消完成。
- 实测：shutdown 总耗时 0.11 秒，对应 future `cancelled=True`。不杀的话会卡 10 秒。

**例 3（边界）：刚提交就停机 / 同步抛错。**

- 刚提交就 shutdown：`put_nowait` 是把条目放进队列后唤醒 `get()` 的等待者，getter 恢复前条目仍在队列里，所以 drain 能把它取走取消。实测 `shutdown(timeout=0.05)` 0.00 秒返回、future 已取消。
- 同步抛错：见第五节第 5 步——worker 死、future 悬挂。修复是把 `create_task(job.coro_fn())` 整个放进 `try`，在 `except BaseException as e:` 里对 future `set_exception(e)`（若 future 未完成）后继续循环。

*小结：正常路径看“排队被取消、在跑跑完”，超时路径看“强杀生效”，边界看“未来的及处理”。*

---

### 六、代码

队列 + 独立 Future 的核心片段（与参考实现一致，验证通过）：

```python
def submit(self, coro_fn):
    if self._shutting_down:                    # 入口闸门
        raise RuntimeError("Runner is shutting down")
    fut = asyncio.get_running_loop().create_future()
    self._queue.put_nowait(_QueuedJob(coro_fn, fut))
    return fut                                 # 调用方 await 的是它

async def _worker_loop(self):
    while True:
        job = await self._queue.get()
        if job is None:                        # 毒丸
            self._queue.task_done(); break
        if job.future.cancelled():             # 排队期间被取消了
            self._queue.task_done(); continue
        try:
            exec_task = asyncio.create_task(job.coro_fn())   # 放进 try，防同步抛错
        except BaseException as e:
            if not job.future.done():
                job.future.set_exception(e)
            self._queue.task_done(); continue
        self._in_flight.add(exec_task)
        try:
            result = await exec_task
            if not job.future.done(): job.future.set_result(result)
        except asyncio.CancelledError:
            if not job.future.done(): job.future.cancel()
        except Exception as exc:
            if not job.future.done(): job.future.set_exception(exc)
        finally:
            self._in_flight.discard(exec_task); self._queue.task_done()
```

说明：

- `job.future` 是调用方看到的入口，`exec_task` 是内部的执行体；两者分开，取消排队只要 `future.cancel()`，不影响正在跑的任何东西。
- `exec_task` 放进 `_in_flight` 是为了让 `shutdown` 知道“现在有哪些真的在跑”。
- `finally` 里两个动作：从 `_in_flight` 移除、`task_done()`——后者让队列的未完成计数归零；这里虽然不是用 `join()` 等，但保持配平是好习惯。
- `create_task` 包进 `try` 是实测补上的：否则同步抛错的 `coro_fn` 会杀掉 worker。

shutdown 的核心：

```python
async def shutdown(self, timeout=10.0):
    if self._shutting_down: return
    self._shutting_down = True
    while not self._queue.empty():              # 清空排队，立即通知
        item = self._queue.get_nowait()
        if item is not None and not item.future.done():
            item.future.cancel()
        self._queue.task_done()
    for _ in range(self._max_workers):          # 毒丸
        self._queue.put_nowait(None)
    if self._in_flight:                         # 只等在跑的
        done, pending = await asyncio.wait(self._in_flight, timeout=timeout)
        for task in pending: task.cancel()
        if pending: await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.gather(*self._workers, return_exceptions=True)
```

*小结：三处独立的等待——排队（取消）、在跑（wait 带超时）、worker（gather）——各自负责一类对象。*

---

### 七、面试时怎么答

这一节给一个“三步停机”的答法。

> 🎯 **面试落点**：说清“排队取消、在跑等、超时杀”；说清 `Future` 与 `Task` 分开。

**答题骨架，五句话**

1. 结构：`Queue` 放 `(coro_fn, future)`，N 个 worker；`_in_flight` 放正在执行的 task；`_shutting_down` 标志。
2. `submit`：先看标志；建 future，塞进队列，返回 future。
3. 排队任务取消：`shutdown` 清空队列，对每个 `future.cancel()`，调用方立刻收到 `CancelledError`。
4. 在跑任务：`asyncio.wait(in_flight, timeout)`；超时则 `cancel()` 并 `gather(return_exceptions=True)`。
5. 收尾：投 N 个 `None` 毒丸让 worker 退出；`gather(workers)`；注意 `coro_fn()` 的调用也要在 `try` 里。

一分钟口述：

“worker 从 asyncio.Queue 里取 job，每个 job 是 coro_fn 加一个调用方持有的 Future。submit 检查是否在停机，否的话创建 future、入队、返回。shutdown 一开始先置停机标志，新的 submit 直接抛 RuntimeError；然后把队列里所有还没被 worker 取走的 job 拿出来，逐个调 future.cancel()，调用方就收到 CancelledError；接着投和 worker 数相同的 None 哨兵，让空闲 worker 退出；再对 _in_flight 集合里的任务 asyncio.wait 带 timeout，超时了就 cancel 并 gather。这样既不会误杀正在写的任务，也不会让排队的调用方死等。”

加分项：说“put_nowait 会把条目先入队再唤醒 getter，所以刚提交就 shutdown 也能被 drain 取消”；说“pending 要 gather 回收”；说“`coro_fn()` 同步异常要兜住”。

听着不扎实的说法：直接取消所有 task；shutdown 只 `gather(workers)` 不等 timeout；说“cancel 会立刻停”（实际在下个挂起点才生效）。

**追问 1：worker 数设为 0 会怎样？**

思路：`submit` 后 future 永悬空；应在 `__init__` 断言 `max_workers >= 1`。

**追问 2：如果任务阻塞在不支持取消的同步代码里？**

思路：asyncio 的 cancel 只有在挂起点才会生效；阻塞的同步调用要挪到 `run_in_executor`，cancel 时无法真正中断线程，只能等它返回。

**追问 3：K8s 给的 SIGTERM 到 SIGKILL 只有 30 秒，怎么设 timeout？**

思路：timeout 要小于宽限期并留出收尾时间（比如 25 秒）；超时的任务应记录并上报，避免每次发版都丢。

**追问 4：shutdown 之后还想支持“重启”呢？**

思路：当前 `_shutting_down` 不可逆；要支持重启就重新构造一个新的 runner；状态重置比重置标志位安全。

*小结：答好的标准是：三类对象（排队、在跑、worker）各自怎样被处理说清楚。*

---

### 八、常见误区

**误区一：`task.cancel()` 后任务立刻停止。**

实际是：只在下一个挂起点抛 `CancelledError`；同步执行的代码会继续跑完。

**误区二：取消排队任务就是清空队列。**

实际是：队列清空不等于调用方被通知；必须对排队的每个 `Future` 取消，否则调用方永远等。

**误区三：shutdown 只需要 `gather(workers)`。**

实际是：worker 被在跑任务卡住，没有 timeout 就会一直等；必须先 `wait(in_flight, timeout)` 再强杀。

**误区四：只要 worker 里包了 try 就安全。**

实际是：`create_task(job.coro_fn())` 这一行在 `try` 之外时，同步异常会直接让 worker 退出。

*小结：四个误区都源于“把取消当成立刻中止”。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 任务调度、优雅停机 |
| 01.1.10 Agent 运行时与执行 | [KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033) | 任务生命周期 |
| 01.1.15 Agent 可观测性与可靠性 | [KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038) | 停机时的可观测性与收尾 |

**相邻节点**：`01.1.05 工作流与编排`（[KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028)）；`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）。

**相关题**：`CONC-001` DAG 执行器的失败跳过；`CONC-003` KeyedExecutor 的引用计数回收；`CONC-010` 批量推理引擎的退避与死信。
