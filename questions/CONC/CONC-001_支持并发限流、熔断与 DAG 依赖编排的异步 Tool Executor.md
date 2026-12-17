---
id: "CONC-001"
title: "手撕支持并发限流、熔断与 DAG 依赖编排的异步 Tool Executor"
companies: ["阿里巴巴", "字节跳动"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-001｜手撕支持并发限流、熔断与 DAG 依赖编排的异步 Tool Executor

`阿里巴巴`　`字节跳动`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

字节 / 阿里 AI 平台工程岗手撕代码（结合 2026 高频工程考点）。

**情境、约束与附加信息**

在 Agent 编排引擎中，LLM 经常一次性规划出带依赖关系的多个工具调用（例如：工具 A 和 B 可并行，工具 C 必须等 A 和 B 都成功后再执行）。要求用 Python `asyncio` 实现一个轻量级异步 DAG 执行器，并内置**最大并发度控制（Semaphore）**与**单工具连续失败熔断（Circuit Breaker）**。

**具体题目**

给出核心数据结构与可运行的异步 DAG 执行代码，并说明如果某个上游节点失败，下游依赖节点应如何优雅降级而非死等。

**参考答案**

* **设计要点**：利用入度表（Kahn 拓扑排序思想）动态调度就绪节点；利用 `asyncio.Semaphore` 控制全局并发防止打挂下游 API；维护 `CircuitBreaker` 状态机，连续失败达阈值后直接快速失败（Fail-Fast）进入冷却期；上游失败时，通过反向邻接表将所有受影响的下游节点级联标记为 `SKIPPED`，避免主循环死锁。

```python
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Dict, List, Any

@dataclass
class TaskNode:
    task_id: str
    tool_name: str
    func: Callable[[Dict[str, Any]], Awaitable[Any]]
    deps: List[str] = field(default_factory=list)

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown: float = 10.0):
        self.threshold = failure_threshold
        self.cooldown = cooldown
        self.failures: Dict[str, int] = defaultdict(int)
        self.open_until: Dict[str, float] = {}

    def allow(self, tool_name: str) -> bool:
        until = self.open_until.get(tool_name, 0.0)
        if time.monotonic() < until:
            return False
        return True

    def record_success(self, tool_name: str):
        self.failures[tool_name] = 0
        self.open_until.pop(tool_name, None)

    def record_failure(self, tool_name: str):
        self.failures[tool_name] += 1
        if self.failures[tool_name] >= self.threshold:
            self.open_until[tool_name] = time.monotonic() + self.cooldown

async def execute_dag(nodes: List[TaskNode], max_concurrency: int = 4) -> Dict[str, Any]:
    node_map = {n.task_id: n for n in nodes}
    in_degree = {n.task_id: len(n.deps) for n in nodes}
    dependents = defaultdict(list)
    for n in nodes:
        for d in n.deps:
            dependents[d].append(n.task_id)

    sem = asyncio.Semaphore(max_concurrency)
    cb = CircuitBreaker(failure_threshold=2, cooldown=5.0)
    results: Dict[str, Any] = {}
    failed_or_skipped = set()

    def cascade_skip(start_id: str):
        queue = list(dependents[start_id])
        while queue:
            curr = queue.pop(0)
            if curr not in failed_or_skipped:
                failed_or_skipped.add(curr)
                results[curr] = {"status": "SKIPPED", "reason": f"upstream {start_id} failed"}
                queue.extend(dependents[curr])

    async def run_one(task_id: str):
        node = node_map[task_id]
        if not cb.allow(node.tool_name):
            failed_or_skipped.add(task_id)
            results[task_id] = {"status": "CIRCUIT_OPEN"}
            cascade_skip(task_id)
            return

        async with sem:
            try:
                dep_outputs = {d: results[d]["data"] for d in node.deps}
                res = await node.func(dep_outputs)
                cb.record_success(node.tool_name)
                results[task_id] = {"status": "OK", "data": res}
            except Exception as e:
                cb.record_failure(node.tool_name)
                failed_or_skipped.add(task_id)
                results[task_id] = {"status": "ERROR", "error": str(e)}
                cascade_skip(task_id)

    # 动态事件驱动调度（比按层 gather 并发度更高）
    ready = [tid for tid, deg in in_degree.items() if deg == 0]
    running = set()

    while ready or running:
        while ready:
            tid = ready.pop(0)
            if tid in failed_or_skipped:
                continue
            t = asyncio.create_task(run_one(tid), name=tid)
            running.add(t)

        if not running:
            break

        done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        for finished in done:
            tid = finished.get_name()
            if tid not in failed_or_skipped:
                for nxt in dependents[tid]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        ready.append(nxt)

    return results
```
  * **亮点解读**：采用 `asyncio.wait(..., return_when=FIRST_COMPLETED)` 替代简单的“按拓扑层 `gather`”，避免同一层里一个慢任务拖垮所有已经就绪的下一层任务，这是大厂高频追问的性能优化点。

---

## 解析

读者基础：写过 `asyncio` 的 `gather`/`Semaphore`，知道拓扑排序，没自己写过带熔断、失败级联的 DAG 调度。

### 一、这题在问什么

Agent 编排引擎里，LLM 一次规划出带依赖的多个工具调用：A、B 可并行，C 要等 A、B 都成功。用 Python `asyncio` 写一个轻量 DAG 执行器，内置**最大并发度（Semaphore）**和**单工具熔断（Circuit Breaker）**。

还要回答：某个上游失败，下游怎么优雅降级而不是死等。

真正考的是：<mark>调度、限流、熔断、失败传播四件事怎么塞进同一个循环里还互不打架</mark>。

> 💡 **一句话看懂**：入度表决定谁能跑，Semaphore 决定同时跑几个，熔断决定哪个工具暂时别跑，失败时把下游全部标 SKIPPED，主循环才不会卡死。

面试官想看的不是“会不会 asyncio”，是“异常路径想没想全”。

*小结：一个调度循环 + 四个机制。*

---

### 二、先看一个场景

这一节说明“没有失败级联会怎样”。

Agent 接到任务：“查订单 → 查物流、查库存（并行）→ 生成回复”。查物流的 API 挂了。朴素实现里，生成回复这个任务的依赖永远凑不齐，它的入度永远 >0，永远不会进就绪队列。结果：主循环永远在 `await`，请求挂到超时。更糟的是，如果熔断没做，重试逻辑会把挂了的下游 API 打满。

于是你需要的不是“更聪明的重试”，而是：<u>确认它不会成功时，明确告诉依赖它的节点“别等了”</u>。

*小结：失败不是异常分支，是调度的一等公民。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：建图，入度表 + 反向邻接表。**

`in_degree[t] = len(deps)`；对每条依赖 `d`，把 `t` 加入 `dependents[d]`。

哪里会出问题：没有它，你只能分层 `gather`——同一层里一个慢任务会拖住下一层所有已就绪的任务。

所以要加：**事件驱动调度**——`asyncio.wait(running, return_when=FIRST_COMPLETED)`，谁先完谁的后继入度减一，减到 0 就入队。

---

**第 2 步 · 现在怎么做：Semaphore 控并发。**

`async with sem: await node.func(...)`。

哪里会出问题：Agent 一次规划几十个工具调用，不设上限会打挂下游。

所以要加：全局 `Semaphore(max_concurrency)`。

---

**第 3 步 · 现在怎么做：熔断。**

每个工具名维护 `failures` 计数和 `open_until` 时间戳。`allow(tool)` 检查是否还在冷却；`record_failure` 连续失败到阈值就开断路器 `open_until = monotonic()+cooldown`；`record_success` 清零。

哪里会出问题：用 `time.time()` 会被 NTP 拨表影响；所以用 `time.monotonic()`。熔断后节点直接标 `CIRCUIT_OPEN` 并级联下游。

---

**第 4 步 · 现在怎么做：失败级联跳过。**

`cascade_skip(tid)` 用队列沿 `dependents` 广度优先，把所有可达下游加入 `failed_or_skipped`、写入 `{“status”:“SKIPPED”}`。

哪里会出问题：只标直接下游不够，孙节点仍会等一个永远不会来的输入。所以要沿反向邻接表**传递闭包**。

而且在主循环里，`done` 里包含失败节点时，不能无条件给后继入度减一——失败的节点不“解锁”后继（否则后继会跑进 `run_one` 看到缺失数据）。代码里用 `if tid not in failed_or_skipped` 挡住。

```mermaid
flowchart TD
  S["建图: in_degree + dependents"] --> R["ready = 入度为0"]
  R --> C{"ready 非空?"}
  C -->|是| X["create_task(run_one)"]
  X --> W["wait(FIRST_COMPLETED)"]
  W --> D["完成的 tid"]
  D --> F{"tid 失败/跳过?"}
  F -->|否| DEC["后继入度-1, 为0入ready"]
  F -->|是| SKIP["cascade_skip(下游标 SKIPPED)"]
  DEC --> C
  SKIP --> C
  C -->|否| E["返回 results"]
  subgraph run_one
    A1["cb.allow? 否→CIRCUIT_OPEN"] --> A2["async with sem"]
    A2 --> A3["try: func() → OK / except → ERROR"]
  end
```

*小结：调度、并发、熔断、级联各被一个具体问题逼出来。*

---

### 四、关键概念讲透

这一节讲清 DAG、入度表、反向邻接表、信号量、熔断、失败级联。

**DAG（有向无环图）**：任务为点、依赖为边，无环。

**入度表**：还差几个前置未完成。

**反向邻接表**：谁依赖我，用于失败时向下游传播。

**Semaphore**：计数器形式的许可，最多 N 个协程同时持有。

**电路断路器**：失败到阈值后进入开路（冷却期），期间快速失败；冷却后尝试恢复。

**失败级联（Cascade Skip）**：上游失败，下游全部标 SKIPPED，不再等待。

| 对比项 | in_degree 表 | dependents 反向表 |
|---|---|---|
| 用途 | 判断 ready | 成功放行下游、失败级联 |
| 方向 | 前驱→自己 | 自己→后继 |
| 改动时机 | 初始 / 成功完成后减一 | 只读 |

| 对比项 | 失败 | 跳过 |
|---|---|---|
| 意义 | 自己执行出错 | 因上游不可用没执行 |
| 后续行为 | 触发熔断计数 | 不触发 |

> ⚠️ **这里会翻车**：`asyncio.wait` 返回的 done 集合里，失败任务是“正常返回（吞了异常）”还是“抛出”，决定了主循环写法。参考实现用 try/except 吞掉异常并把结果放进 `results`，这样主循环只需判断 `failed_or_skipped`。

*小结：四组概念分别对应“谁先跑、跑了给谁、跑几个、跑不了怎么办”。*

---

### 五、举例走一遍

这一节用正常、失败级联、熔断三个例子。

**例 1（正常）：A、B 并行，C 等两者。**

- 初始 in_degree: A=0, B=0, C=2。
- ready=[A,B]。两者同时创建，Semaphore 放行。
- A 先完成：C 入度 2→1。B 完成：1→0，C 进 ready，执行。

**例 2（反例）：没有级联，C 永远等。**

- 若 A 抛异常，只把 A 标 ERROR，没通知 C。
- C 的 in_degree 永远是 1 或 2，永远不进 ready。
- 主循环退出条件是 `ready or running` 皆空；如果 C 还在 in_degree 表里但不入 ready，主循环其实会退出——但 `results` 里就没有 C。更隐蔽的是若实现用“等待所有节点完成”的写法，就真的死等。
- ❌ 结果与预期不符。
- ✅ `cascade_skip(A)` 把 C 标 SKIPPED，`results[“C”]={“status”:“SKIPPED”}`。

**例 3（边界）：熔断按 `tool_name` 共享，但“同批并发”的节点可能漏过检查。**

- 同一个 `tool_name` 被多个节点调用；前两次调用都失败，`failures` 达到阈值 2，`open_until` 被写为“当前时间 + 冷却期”。
- 此后新调度的节点在 `allow` 处看到 `monotonic() < open_until`，直接进入 `CIRCUIT_OPEN`，且下游级联跳过。
- 边界一：如果 A、B、C 三个节点**同时**创建，C 的 `allow` 在 A、B 失败之前就已经调用过（返回 True），它不会被拦住——熔断只对“断路器跳闸之后才检查的任务”生效。因此例子里要看到 CIRCUIT_OPEN，C 必须在 A、B 失败之后才被调度。
- 边界二：冷却 5 秒过去后 `allow` 恢复 True——下一次真正调用成功，`record_success` 清零失败计数；若再失败，因为 `failures` 没有清，会立刻再次跳闸。

*小结：正常走通看调度、失败看级联、熔断看状态恢复。*

---

### 六、代码

```python
def cascade_skip(start_id):                       # 失败后向下游传播
    queue = list(dependents[start_id])
    while queue:
        curr = queue.pop(0)
        if curr not in failed_or_skipped:
            failed_or_skipped.add(curr)
            results[curr] = {"status": "SKIPPED", "reason": f"upstream {start_id} failed"}
            queue.extend(dependents[curr])

async def run_one(task_id):
    node = node_map[task_id]
    if not cb.allow(node.tool_name):               # 熔断 Fast-Fail
        failed_or_skipped.add(task_id); results[task_id] = {"status": "CIRCUIT_OPEN"}
        cascade_skip(task_id); return
    async with sem:                                # 并发上限
        try:
            dep_outputs = {d: results[d]["data"] for d in node.deps}
            res = await node.func(dep_outputs)
            cb.record_success(node.tool_name)
            results[task_id] = {"status": "OK", "data": res}
        except Exception as e:
            cb.record_failure(node.tool_name)
            failed_or_skipped.add(task_id)
            results[task_id] = {"status": "ERROR", "error": str(e)}
            cascade_skip(task_id)
```

第一段不是递归而是 BFS，防深链递归爆栈；`if curr not in failed_or_skipped` 防菱形依赖重复处理。

第二段：熔断检查放在拿信号量**之前**——已经快失败了就不该占并发名额。异常在 task 内消化，避免主循环的 wait 收到异常没处理。

```python
while ready or running:
    while ready:
        tid = ready.pop(0)
        if tid in failed_or_skipped: continue
        t = asyncio.create_task(run_one(tid), name=tid); running.add(t)
    if not running: break
    done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
    for f in done:
        tid = f.get_name()
        if tid not in failed_or_skipped:           # 失败节点不放行后继
            for nxt in dependents[tid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0: ready.append(nxt)
```

主循环用 `FIRST_COMPLETED` 而不是按层 gather；而且失败节点走后继入度不减——因为级联跳过已经处理了它们。

*小结：代码里每处判断都对应一条“哪里会出问题”。*

---

### 七、面试时怎么答

这一节给一个“四件套 + 为什么”的答法骨架。

> 🎯 **面试落点**：事件驱动而非分层 gather；失败节点不释放后继；熔断用 monotonic。

**答题骨架，五句话**

1. 图：入度表 + 反向邻接表。
2. 调度：ready 队列 + `FIRST_COMPLETED`，完成一个放行一个。
3. 限流：全局 `Semaphore`。
4. 熔断：按 `tool_name` 计失败，到阈值记 `open_until`，冷却期内 `allow` 为假。
5. 失败：`cascade_skip` 标记所有下游 SKIPPED，主循环不阻塞、不死等。

一分钟口述：

“我用入度表和反向邻接表建图。初始就绪的是入度为 0 的节点，用 create_task 跑，并用 asyncio.wait 的 FIRST_COMPLETED 而不是按层 gather——避免一个慢任务拖住已就绪的下一层。并发用全局 Semaphore 卡住。熔断器按工具名记连续失败次数，到阈值就在 open_until 记一个 monotonic 时间，冷却期内 allow 返回 false，节点直接标 CIRCUIT_OPEN 并把下游级联标 SKIPPED。漏掉的关键是：失败节点不能去递减后继入度，否则后继会以为自己就绪。级联跳过用 BFS 沿反向邻接表把所有可达下游都标 SKIPPED，这样主循环里 ready 和 running 都空时能干净退出，results 里每个节点都有状态。”

加分项：说“熔断检查在拿信号量之前”；说“BFS 不是递归”；说“菱形依赖用集合去重”。

听着不扎实的说法：用 `gather` 按层跑；只标直接下游；用 `time.time()`；把异常直接抛给 wait 而不处理。

**追问 1：一个节点依赖多个上游，其中一个失败怎么办？**

思路：只要有一个上游失败就不可能满足，所以 cascade_skip 一触发就没必要等其余上游；其余上游照常跑或也可取消。

**追问 2：怎么支持超时？**

思路：`asyncio.wait_for` 包住 `node.func`，超时视为失败进入异常路径。

**追问 3：熔断半开状态怎么实现？**

思路：冷却期结束后允许一次试探，成功则关闭、失败则重新打开并延长冷却。

**追问 4：如果 DAG 里有环？**

思路：Kahn 算法跑完若仍有节点入度 >0，说明有环；调度前做一次静态检测报错。

*小结：答好体现“异常路径”是设计的一部分。*

---

### 八、常见误区

**误区一：失败节点也要给后继入度减一。**

实际是：后继依赖没完成，减了会误以为就绪。只有成功者才放出后继。

**误区二：熔断是任务级的。**

实际是：熔断按工具名共享，多个任务调用同一下游工具时一起生效。

**误区三：用 time.time() 计时冷却。**

实际是：挂钟可能往回跳，冷却被拉长；用 monotonic。

**误区四：按拓扑层 gather 就够了。**

实际是：层内一个慢任务使整层等待；事件驱动能提前跑就绪者。

*小结：四个误区都指向“把失败当成正常流程处理”。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.05 工作流与编排`（[KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.05 工作流与编排 | [KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028) | DAG 调度 |
| 01.1.04 工具使用与函数调用 | [KA-N-000027](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000027) | 工具调用与熔断 |
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 并发控制与服务降级 |
| 01.1.15 Agent 可观测性与可靠性 | [KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038) | 失败可见性 |

**相关题**：[`AGT-001`](<../AGT/AGT-001_Workflow 与 Agent 的边界划分、状态持久化及防死循环设计.md>) Workflow 与 Agent 边界；`CONC-003` KeyedExecutor；`CONC-008` 优雅停机。
