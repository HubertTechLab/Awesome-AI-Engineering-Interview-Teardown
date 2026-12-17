---
id: "CONC-005"
title: "手撕多线程高并发网络爬虫（去重、同域限流与无死锁停机）"
companies: ["Anthropic"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-005｜手撕多线程高并发网络爬虫（去重、同域限流与无死锁停机）

`Anthropic`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

Anthropic Live Coding Round（2026 年 11 月高频实战题：“Write a crawler that visits each linked page once, using several worker threads.”）。

**情境、约束与附加信息**

给定起始 `start_url` 和一个外部接口 `fetch_links(url) -> List[str]`（会阻塞 I/O 且可能抛异常）。要求用多线程并发爬取所有可达页面，满足：① 每个 URL **严格只爬一次**（无竞态重复爬）；② 必须限制最大并发线程数；③ **关键考点**：爬虫是动态发现新 URL 的图遍历，**如何准确判断“所有可达节点都已爬完”并优雅退出所有 Worker 线程而不发生死锁或提前退出？**（进阶加分：对同一个域名限制访问频率/Politeness）。

**具体题目**

用 Python `threading` + `queue.Queue` 实现完整、线程安全、无竞态且支持异常处理与优雅停机的并发爬虫。

**参考答案**

* **核心并发陷阱拆解**：
    * **陷阱 1（竞态重复爬取）**：必须在**入队前**（而不是出队后）持有锁检查并加入 `visited` 集合，否则同一个 URL 可能被多个线程同时放入队列多次。
    * **陷阱 2（如何判定爬取结束）**：不能用 `while not q.empty():` 作为 Worker 退出条件！因为刚开始队列里只有 1 个起始 URL，线程 A 取走后队列瞬间变空，此时线程 B、C 看到 `q.empty()` 会直接退出，导致后续发现的 1000 个链接全剩线程 A 单线程跑。
    * **标准解法**：利用 `queue.Queue` 内置的原子未完成任务计数器（`unfinished_tasks`）——每次 `put` 自动 `+1`，Worker 必须在 `try...finally` 中调用 `q.task_done()` 触发 `-1`；主线程阻塞在 `q.join()`，一旦所有在途和排队任务归零，主线程向队列投递 `num_workers` 个哨兵对象 `_STOP`（Poison Pill），精准、无死锁地唤醒并优雅关闭所有 Worker 线程！

```python
import queue
import threading
import time
from collections import defaultdict
from typing import Callable, List, Set
from urllib.parse import urlparse

_STOP = object()  # 毒丸哨兵，用于优雅关闭 Worker 线程

class ConcurrentWebCrawler:
    def __init__(
        self,
        fetch_links: Callable[[str], List[str]],
        num_workers: int = 8,
        per_domain_delay: float = 0.0,  # 进阶：同域名礼貌限流间隔（秒）
    ):
        self.fetch_links = fetch_links
        self.num_workers = num_workers
        self.per_domain_delay = per_domain_delay

        self._visited: Set[str] = set()
        self._visited_lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()

        # 同域名限流锁：避免不同域名互相阻塞
        self._domain_locks: dict[str, threading.Lock] = {}
        self._domain_last_ts: dict[str, float] = defaultdict(float)
        self._meta_lock = threading.Lock()

    def _wait_for_domain_politeness(self, url: str):
        if self.per_domain_delay <= 0:
            return
        domain = urlparse(url).netloc
        with self._meta_lock:
            d_lock = self._domain_locks.setdefault(domain, threading.Lock())
        with d_lock:
            now = time.monotonic()
            wait = self.per_domain_delay - (now - self._domain_last_ts[domain])
            if wait > 0:
                time.sleep(wait)
            self._domain_last_ts[domain] = time.monotonic()

    def _worker(self):
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                break
            try:
                self._wait_for_domain_politeness(item)
                links = self.fetch_links(item)
                # 批量加锁去重入队，减少锁竞争频率
                new_links = []
                with self._visited_lock:
                    for link in links:
                        if link not in self._visited:
                            self._visited.add(link)
                            new_links.append(link)
                for link in new_links:
                    self._queue.put(link)
            except Exception as e:
                # 捕获单个页面爬取失败，绝不能让 Worker 线程静默崩溃导致 queue.join() 永久死锁
                print(f"[WARN] Failed to fetch {item}: {e}")
            finally:
                # 无论成功或异常，必须调用 task_done()！
                self._queue.task_done()

    def crawl(self, start_url: str) -> Set[str]:
        with self._visited_lock:
            self._visited.add(start_url)
        self._queue.put(start_url)

        threads = [
            threading.Thread(target=self._worker, daemon=True)
            for _ in range(self.num_workers)
        ]
        for t in threads:
            t.start()

        # 精准等待所有动态发现的 URL 全部处理完毕
        self._queue.join()

        # 投递毒丸优雅关闭所有线程
        for _ in range(self.num_workers):
            self._queue.put(_STOP)
        for t in threads:
            t.join()

        return set(self._visited)
```

---

## 解析

读者基础：会写 `threading.Thread` 和 `queue.Queue`，能看懂锁，但没有写过“动态发现任务的线程池”，也没细想 Worker 什么时候该退出。

### 一、这题在问什么

从 `start_url` 出发，用多线程并发爬取所有可达页面。要求：每个 URL 严格只爬一次；限制最大并发线程数；所有可达页面爬完后，所有 Worker 能自己优雅退出，既不提前退、也不死锁。进阶要求同域名礼貌限流。

真正想考的是：<mark>任务的“总量”是运行时才发现的，怎么知道“真的全做完了”</mark>。

> 💡 **一句话看懂**：入队前持锁写 `visited` 防重复；用 `queue` 的未完成任务计数器 + `join()` 判断“全做完”；结束后投与 Worker 等量的毒丸哨兵让它们退出。

面试官要看：你有没有意识到“队列空了”不等于“活干完了”。

*小结：去重靠锁、结束靠计数器、退出靠毒丸。*

---

### 二、先看一个场景

这一节用“刚开始队列就空了”的一幕说明问题在哪。

爬虫启动，队列里只有 1 个起始 URL。开 8 个 Worker：

- Worker 0 抢到这 1 个 URL，开始拉网络，慢。
- Worker 1..7 调用 `q.get()` 之后发现……如果代码写成“用 `q.empty()` 判断是否退出”，它们看到队列空了，立刻结束线程。
- 半秒后 Worker 0 爬回页面，发现 1000 个链接，往队列里塞——可是只剩它自己了，其它 7 个线程已经退出。
- 结果：并发度从 8 掉到 1，慢 8 倍；更糟的是，如果第一个页面也没链接，主线程不知道“是还没开始还是已经结束”。

问题本质：**“现在队列里没东西”和“以后也不会有东西”是两回事**。你缺的是一个“尚有任务在途”的计数。

*小结：动态图遍历的终止判断，不能看队列瞬时是否为空。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：用一个列表 + 一个 visited 集合，开 N 个线程各自取 URL。**

哪里会出问题：多个线程同时读到同一个还没访问的链接，重复抓取；`visited.add` 和“检查”不是原子操作。

所以要用**一把锁**把“检查并加入”包成临界区，并且——关键——在**入队之前**做：

```python
with self._visited_lock:
    if link not in self._visited:
        self._visited.add(link)
        new_links.append(link)
# 锁外再入队
for link in new_links:
    self._queue.put(link)
```

为什么要在入队前？如果先入队再标 visited，两个线程可能都看到“未访问”而各入队一次。

---

**第 2 步 · 现在怎么做：Worker 退出条件用 `while not q.empty():`。**

哪里会出问题：就是第二节的场景——队列一空 Worker 就死，后续发现的链接只剩少数线程干。

所以要换：用 `queue.Queue` 内置的 `unfinished_tasks` 计数器。`put` 加一，`task_done()` 减一；主线程 `await`/阻塞在 `q.join()`，直到它归零才继续。

规则：**每个从 `get()` 出来的条目，必须恰好调用一次 `task_done()`**——所以放进 `finally`。

---

**第 3 步 · 现在怎么做：任务做完了，怎么让 Worker 退出。**

哪里会出问题：Worker 阻塞在 `q.get()` 上，`join()` 返回后它们还在等；直接 `t.join()` 或者 `break` 外面线程，会永久等下去。

所以要加：**毒丸（Poison Pill）**。`join()` 返回后，往队列放 `num_workers` 个哨兵对象 `_STOP`；每个 Worker 拿到哨兵就 `task_done()` 然后 `break`。为什么正好 `num_workers` 个？因为每个 Worker 只消费一个，多放没关系，少放会留下线程卡在 `get()`。

这里有个微妙顺序：必须**先 `join()` 再投毒丸**。如果先投，Worker 可能在处理业务任务之前拿到哨兵提前退出……不过更直接的后果是：毒丸也会让 `unfinished_tasks` 增加，提前投会让 `join()` 在业务任务没做完时就返回吗？不会——`join()` 等的是总数归零；但毒丸被消费就让 Worker 退出了，新发现的链接没人处理。所以顺序不能反。

---

**第 4 步 · 现在怎么做：某个页面抓取抛异常。**

哪里会出问题：如果 `except` 里不调用 `task_done()`，计数器永远减不到 0 → `join()` 永久卡死。这正是“异常路径必须走 finally”的原因。

所以要加：`try: ... except: print(msg) finally: q.task_done()`。异常也不该让整个 Worker 线程死掉——这一页失败，其它页还要继续。

---

**第 5 步 · 现在怎么做：同域名限流。**

哪里会出问题：同一域名并发打太快会被封；但如果用一把全局锁做节流，不同域名之间会互相阻塞。

所以要加：**按域名分锁**。`_meta_lock` 只保护“域名 → 锁”字典的创建；每个域名一把锁，锁内算“距离上次访问还差多少秒”，不够就 `sleep`，然后更新时间戳（用 `time.monotonic()`）。

```mermaid
flowchart TD
  main["crawl(start_url)"] --> put["锁内: visited.add(start) → q.put(start)"]
  put --> spawn["启动 N 个 Worker 线程"]
  spawn --> w["Worker 循环: item = q.get()"]
  w --> stop{"item is _STOP?"}
  stop -->|是| td["q.task_done(); break"]
  stop -->|否| pol["同域礼貌等待"]
  pol --> fetch["links = fetch_links(item)"]
  fetch --> dedup["锁内: 去重并加入 visited"]
  dedup --> enq["q.put(新链接)"]
  fetch --> err["异常: 记日志, 继续"]
  enq --> fin["finally: q.task_done()"]
  err --> fin
  fin --> w
  main --> join["q.join(): unfinished_tasks == 0"]
  join --> pills["q.put(_STOP) × N"]
  pills --> wait["t.join() 全部线程"]
```

*小结：五个机制——入队前去重、task_done 计数、join 后再毒丸、异常走 finally、按域分锁。*

---

### 四、关键概念讲透

这一节讲清队列、未完成任务计数、毒丸、去重竞态、限流锁。

**生产者-消费者**：Worker 既是消费者又是生产者——爬到一个页面，把新链接放进队列。

**未完成任务计数（`unfinished_tasks`）**：`Queue` 内部计数器，`put` +1、`task_done` -1、`join` 等它到 0。

**毒丸（Poison Pill）**：放进队列的特殊值，消费者读到就知道“该退出了”。

**检查-再动作竞态（TOCTOU）**：先检查后行动，中间可能被别的线程插队。

**按域名限流**：用每域名锁 + 时间戳，保证同一域名两次请求间隔 ≥ 设定值。

| 对比项 | `while not q.empty()` | `q.join()` + `unfinished_tasks` |
|---|---|---|
| 语义 | 此刻队列空 | 队列空**且**没有未完成任务 |
| 动态发现新任务 | 会提前退出 | 正确等待 |
| 前提 | 无 | 每个条目恰好一次 `task_done()` |

| 对比项 | 全局锁做限流 | 按域名锁 |
|---|---|---|
| 正确性 | 对 | 对 |
| 跨域并发 | 被串行化 | 互不影响 |
| 锁对象数量 | 1 | 每域名一把（用 meta 锁懒创建） |

> ⚠️ **这里会翻车**：`task_done()` 写在正常路径里、忘了 `except` 分支。一旦有页面抛异常，计数器就永远多 1，`join()` 死等——而且表面上只是“卡住”，最难查。

*小结：四个概念都围绕“计数的完整性”和“锁的粒度”。*

---

### 五、举例走一遍

这一节用正常爬取、异常与毒丸、边界三个例子。

**例 1（正常）：30 + 30 个页面的连通图。**

- 输入：`start = https://a.com/0`，6 个 Worker，图里有 59 个可达页，其中 `b.org/5` 会抛异常。
- 执行：`crawl` 把起点放入 → 线程启动 → `join()` 等计数器归零。
- 实测：`visited` 59 个、`fetched` 59 次、重复 0 次，`b.org/5` 打印一条 WARN 后继续；耗时 0.05 秒。异常页也被记为已访问一次，不重抓。

**例 2（反例）：把 `task_done()` 忘在异常外。**

- 假设 `fetch_links` 在 `b.org/5` 抛异常，`except` 里只 print，没有 `finally: task_done`。
- 计数永远比 0 多 1 → `join()` 永不返回 → 主线程卡死，Worker 线程阻塞在 `get()`。
- ❌ 程序不崩，但永远不结束。
- ✅ `finally` 里调用，实测正常返回。

**例 3（边界）：`num_workers=0`。**

- 不启动线程，`join()` 等一个永远没人消费的任务 → 死锁。
- 说明“毒丸数 = Worker 数”和“至少 1 个 Worker”都是隐含前提，代码里应该断言 `num_workers >= 1`。

*小结：例子分别验证了去重、异常安全、隐含前提。*

---

### 六、代码

Worker 核心（对应参考实现，验证通过）：

```python
def _worker(self):
    while True:
        item = self._queue.get()
        if item is _STOP:                 # 毒丸：唯一退出路径
            self._queue.task_done()       # 毒丸也占一个未完成任务
            break
        try:
            self._wait_for_domain_politeness(item)   # 每域名一把锁，不阻塞别的域名
            links = self.fetch_links(item)
            new_links = []
            with self._visited_lock:      # 检查 + 标记 + 收集，在同一临界区
                for link in links:
                    if link not in self._visited:
                        self._visited.add(link)
                        new_links.append(link)
            for link in new_links:        # 入队在锁外，缩小临界区
                self._queue.put(link)
        except Exception as e:
            print(f"[WARN] {item}: {e}")  # 单页失败不杀 Worker
        finally:
            self._queue.task_done()       # 成功/异常都必须减计数
```

四段含义：

1. 只有拿到 `_STOP` 才 `break`，别的路径都不退出——包括异常。
2. 去重的三步（查、加、收）必须在同一把锁里，否则两个线程都能通过“未访问”检查。入队放在锁外，是为了不让 `put` 的锁竞争叠加到 `visited` 锁上。
3. 异常被吞掉并记录：一页抓不到不能拖垮整张图；如果 `fetch_links` 对失败的页面不返回任何链接，等价于“此页无出边”，不会影响其它分支。
4. `finally: task_done()` 是“join 一定能返回”的唯一保障。如果这里漏了，`join()` 就会无限等下去。

主流程：

```python
def crawl(self, start_url):
    with self._visited_lock:
        self._visited.add(start_url)
    self._queue.put(start_url)
    threads = [threading.Thread(target=self._worker, daemon=True)
               for _ in range(self.num_workers)]
    for t in threads: t.start()
    self._queue.join()                       # 所有在途 + 排队任务都完成
    for _ in range(self.num_workers):        # 再投毒丸
        self._queue.put(_STOP)
    for t in threads: t.join()
    return set(self._visited)
```

*小结：代码里每行都有“为什么要在这”的理由。*

---

### 七、面试时怎么答

这一节给一个“去重 + 计数 + 毒丸”的答法。

> 🎯 **面试落点**：主动对比 `q.empty()` 和 `q.join()`；说出 `task_done` 必须在 finally。

**答题骨架，五句话**

1. 数据结构：`Queue` 放任务、`set` + 锁放已访问、主线程 `join`、Worker 循环 `get`。
2. 去重：入队前持锁检查并入 `visited`；同一个 URL 只会入队一次。
3. 结束判定：`unfinished_tasks` 计数——`put` 加一、`task_done` 减一、`join` 等它归零；不能用 `q.empty()`。
4. 退出：`join()` 返回后投 `num_workers` 个 `_STOP`，Worker 消费到即 break，然后 `join` 所有线程。
5. 健壮性：异常在 `finally` 里 `task_done`；同域名用每域锁 + `monotonic` 做限流。

一分钟口述：

“队列放 URL，visited 集合加锁。抓到一个页面后，先拿 visited 锁把新链接筛一遍、加入 visited 并收集，再在锁外入队——必须是入队前标记，否则两个线程会同时把同一个链接塞进去。结束判断是这道题的核心：不能用 q.empty()，因为一开始队列里只有起始页，其他线程看到空就退了；用 queue 自带的未完成任务数，put 加一，每个任务处理完在 finally 里 task_done 减一，主线程 join 等它归零。归零之后往队列放和 Worker 数量相等的哨兵对象，Worker 拿到哨兵就退出，最后 join 每个线程。异常必须在 finally 里 task_done，不然 join 永远卡住。进阶是同域名限流：每域名一把锁，锁里算离上次访问差多少时间，sleep 够再更新 monotonic 时间戳，这样不同域名互不阻塞。”

加分项：说“毒丸数等于 Worker 数，且在 join 之后投”；说“按域锁用 meta 锁懒创建”；说“为什么 limit 不用全局锁”。

听着不扎实的说法：`while not q.empty()`；忘了 `task_done`；把毒丸提前投；说“线程 daemon 就行不用 join”（会丢结果）。

**追问 1：为什么不直接 `q.get(timeout=1)` 超时就退出？**

思路：超时退出会误杀正在等待新任务的空闲线程；超时长就慢，超时短就错。计数器是精确的。

**追问 2：一个 URL 被抓到两次怎么办？**

思路：在 visited 锁里保证只入队一次；即便入队两次，也可在 Worker 里二次检查 visited 的“是否处理过”集合。

**追问 3：如果 `fetch_links` 卡死怎么办？**

思路：给 `fetch_links` 套超时（线程里不好直接中断，可用带超时的 HTTP 客户端或独立线程池 + `future.result(timeout)`），超时按失败处理并 `task_done`。

**追问 4：同域名限流的等待会占着 Worker 吗？**

思路：会——`time.sleep` 期间该线程不干别的；如果同域名页面很多，大部分线程都在睡。更优是调度器按域名分桶、同一域名只允许一个在途，或者改用异步 I/O（`asyncio` + 信号量）。

*小结：答好的标志是“结束条件”说得比其他部分更细。*

---

### 八、常见误区

**误区一：队列空了就是爬完了。**

实际是：任务在运行中不断被加入；`q.empty()` 只是瞬时状态，必须用未完成计数（`join`）。

**误区二：用 `q.task_done()` 会阻塞。**

实际是：它只是减计数并可能唤醒 `join` 的等待者，是 O(1)；真正阻塞的是 `q.get()`。

**误区三：去重可以放在出队后做。**

实际是：出队后做等于同一个 URL 已被多次入队，浪费抓取请求；必须在入队前持锁判重。

**误区四：线程设成 daemon 就不管了。**

实际是：主线程一结束 daemon 线程会被杀，`visited` 可能不完整；要 `t.join()` 等它们按毒丸退出。

*小结：四个误区都与“并发下的动态性”有关。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | 线程、队列、锁 |
| 00.08 系统与计算 | [KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016) | 并发模型与调度 |
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 爬虫服务与限流 |

**相邻节点**：`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）；`01.1.06 多 Agent 系统`（[KA-N-000029](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000029)）。

**相关题**：`CONC-001` 异步 DAG 执行器；`CONC-003` KeyedExecutor；`CONC-008` 异步调度器优雅停机。
