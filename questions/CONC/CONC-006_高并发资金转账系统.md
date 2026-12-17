---
id: "CONC-006"
title: "分阶段手撕——高并发资金转账系统（防死锁、精度陷阱与 Saga 回滚）"
companies: ["OpenAI", "Anthropic"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-006｜分阶段手撕——高并发资金转账系统（防死锁、精度陷阱与 Saga 回滚）

`OpenAI`　`Anthropic`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

OpenAI / Anthropic Practical Coding Round（2026 年秋季高频多阶段渐进题）。

**情境、约束与附加信息**

你需要实现一个支持高并发的账户账本与转账服务。面试官会逐步加码：① 严禁使用浮点数 `float` 存金额；② 支持多线程同时执行 `A -> B` 和 `B -> A` 转账，**绝对不能发生死锁**；③ 如果跨行转账第二步（给外部银行 B 入账）失败或超时，必须实现 **Saga 补偿回滚（Compensating Transaction）**，保证资金绝对守恒且幂等。

**具体题目**

给出线程安全、零死锁、防精度丢失且具备 Saga 补偿机制的 Python 核心实现，并解释为何**按账户 ID 字典序加锁**可以从数学上根除死锁。

**参考答案**

* **核心工程原则**：
    1. **金额精度铁律**：二进制浮点数 `0.1 + 0.2 != 0.3`，金融系统必须使用**定点数（`Decimal`）**或**最小货币整数单位（如整数“分” `int cents`）**。
    2. **打破循环等待防死锁（Coffman 死锁四条件之一）**：如果线程 1 先锁 A 再锁 B，线程 2 先锁 B 再锁 A，必然死锁。强制所有涉及双账户的操作严格按 `min(id1, id2)` $\to$ `max(id1, id2)` 的**全局全序（Total Ordering）**获取锁（且处理 `from_id == to_id` 自转账边界），从数学上彻底消除循环等待环路。
    3. **Saga 补偿模式**：在跨服务/跨行场景下无法使用本地两阶段锁，采用“本地扣款 $\to$ 调外部入账 $\to$ 失败则执行反向补偿加款”，并通过 `tx_id` 幂等去重防止重复扣款或重复补偿。

```python
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Set

@dataclass
class Account:
    account_id: str
    balance_cents: int  # 使用整数“分”彻底规避浮点精度丢失
    lock: threading.Lock = field(default_factory=threading.Lock)

class LedgerService:
    def __init__(self):
        self._accounts: Dict[str, Account] = {}
        self._global_lock = threading.Lock()
        self._processed_txs: Set[str] = set()
        self._tx_lock = threading.Lock()

    def create_account(self, account_id: str, initial_cents: int):
        if initial_cents < 0:
            raise ValueError("Initial balance cannot be negative")
        with self._global_lock:
            if account_id in self._accounts:
                raise ValueError(f"Account {account_id} already exists")
            self._accounts[account_id] = Account(account_id, initial_cents)

    def _get_account(self, account_id: str) -> Account:
        with self._global_lock:
            if account_id not in self._accounts:
                raise KeyError(f"Account {account_id} not found")
            return self._accounts[account_id]

    def internal_transfer(self, tx_id: str, from_id: str, to_id: str, amount_cents: int) -> bool:
        if amount_cents <= 0:
            raise ValueError("Transfer amount must be positive")
        if from_id == to_id:
            return True  # 防自转账重入同一把不可重入锁导致自死锁！

        # 幂等校验
        with self._tx_lock:
            if tx_id in self._processed_txs:
                return True

        acc_from = self._get_account(from_id)
        acc_to = self._get_account(to_id)

        # 核心：按 account_id 字典序加锁，数学上彻底杜绝 A->B 与 B->A 并发死锁
        first, second = (acc_from, acc_to) if from_id < to_id else (acc_to, acc_from)

        with first.lock:
            with second.lock:
                if acc_from.balance_cents < amount_cents:
                    return False
                acc_from.balance_cents -= amount_cents
                acc_to.balance_cents += amount_cents

        with self._tx_lock:
            self._processed_txs.add(tx_id)
        return True

    def external_transfer_saga(
        self,
        tx_id: str,
        from_id: str,
        amount_cents: int,
        external_deposit_fn: Callable[[str, int], None],
    ) -> bool:
        """
        分布式 Saga 模式：本地预扣 -> 调用外部入账 -> 失败则执行补偿回滚
        注意：绝不能在持有本地账户锁期间发起外部网络 I/O！
        """
        acc_from = self._get_account(from_id)

        # Step 1: 本地短锁扣款（立刻释放锁，避免网络 I/O 拖垮本地并发）
        with acc_from.lock:
            if acc_from.balance_cents < amount_cents:
                return False
            acc_from.balance_cents -= amount_cents

        # Step 2: 执行外部不可控 I/O
        try:
            external_deposit_fn(tx_id, amount_cents)
            return True
        except Exception:
            # Step 3: Saga 补偿事务（Compensating Action），恢复本地余额
            with acc_from.lock:
                acc_from.balance_cents += amount_cents
            raise
```

---

## 解析

读者基础：知道互斥锁、线程和基本事务概念；听说过死锁，但没推导过“按 ID 排序加锁为什么能防死锁”。

### 一、这题在问什么

一个高并发账户账本：① 金额不能用 float；② 多线程同时做 `A→B` 和 `B→A` 转账不能死锁；③ 跨行转账第二步失败时要 Saga 补偿回滚，保证资金守恒且幂等。

并解释：为什么按账户 ID 字典序加锁能从数学上根除死锁。

真正考的是：<mark>“并发正确”是三条独立的线——数据精度、锁的顺序、跨系统的最终一致</mark>。

> 💡 **一句话看懂**：金额用整数分；两把锁永远按 ID 从小到大拿，环形等待就不可能形成；跨行用“本地扣 → 调外部 → 失败加回”，并用 tx_id 做幂等。

面试官看你是否能把“死锁四条件”“幂等”“补偿”这些词落到具体代码行上。

*小结：精度、死锁、一致性，三问分开答。*

---

### 二、先看一个场景

这一节用两笔同时发生的转账说明死锁怎么长出来。

账户 A 余额 100，B 余额 100。线程 1 执行 `A→B` 转 10：锁 A，准备锁 B。同一时刻线程 2 执行 `B→A` 转 10：锁 B，准备锁 A。

- 线程 1 等 B 释放；线程 2 等 A 释放。
- 互相等，谁也不松手——这就是死锁。

再看金额：`0.1 + 0.2` 在二进制浮点里等于 `0.30000000000000004`，不等于 `0.3`。一千笔一分钱累加下去，账目就对不上了。

再看跨行：本地已经扣了 100，调外部银行接口超时。钱扣了、对方没收到。要不要退？退了之后对方其实又收到了怎么办？——这就是 Saga 要处理的问题。

*小结：三个坑分别来自锁的顺序、数的表示、网络的不可靠。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：金额用 `float` 存元。**

哪里会出问题：二进制浮点无法精确表示 0.1、0.2 这类十进制小数；累加误差会积少成多（实测 `0.1 + 0.2 == 0.3` 为 `False`）。

所以要加：**整数“分”**（`balance_cents: int`）或 `Decimal`。整数没有表示误差，加减是精确的；选 `int` 还更快。代价是显示时要自己除 100。

---

**第 2 步 · 现在怎么做：转账时 `with acc_from.lock: with acc_to.lock:`。**

哪里会出问题：两个线程以相反顺序拿两把锁 → 循环等待 → 死锁。

所以要加：**全局全序加锁**。对两个账户 ID 排序，先锁 `min(id1, id2)`，再锁 `max(id1, id2)`。这样所有线程对同一对账户的加锁顺序一致，不可能出现“你等我、我等你”。

为什么是“数学上”根除？死锁需要同时满足互斥、占有并等待、不可抢占、循环等待；前三个锁本身都满足，能打破的只有循环等待。给每把锁编一个全序（这里是字符串字典序），并要求所有线程按升序获取，就能证明等待图中不存在环——每条等待边都是从“小 ID 的锁”指向“大 ID 的锁”，有向无环图里不可能有环。

---

**第 3 步 · 现在怎么做：处理 `from_id == to_id`。**

哪里会出问题：`first` 和 `second` 会指向同一个账户，`with first.lock: with second.lock:` 会对同一把非重入锁 `acquire` 两次 → 自死锁。

所以要加：入口处提前判断，自己转自己直接返回（金额校验仍在前面做）。

---

**第 4 步 · 现在怎么做：幂等——同一个 `tx_id` 只转一次。**

哪里会出问题：参考实现是“先查 `_processed_txs`，转账完再加进去”。检查和动作之间隔着加锁、扣款，两个同 `tx_id` 的线程可以同时通过检查。

实测：用 8 个线程并发调用同一个 `tx_id`，默认调度下 300 轮没触发；把 `sys.setswitchinterval` 调到 `1e-6` 后，**300 轮里有 78 轮出错**，接收方余额出现 200、300 而不是 100。

所以要加：把“标记已处理”和“检查”放在同一把锁的同一个临界区内，并在持锁期间就让重复请求等待——例如在账户锁外再套一层按 `tx_id` 的锁，或使用 `_processed_txs` 状态表把 `tx_id` 标成 `PROCESSING → DONE`，后到的同 id 请求要么等待、要么直接返回“处理中”。**只要“查”和“写”不是同一个原子操作，它就不是幂等。**

---

**第 5 步 · 现在怎么做：跨行转账用 Saga。**

哪里会出问题：外部调用不可控（会超时、会失败），且不能在持有账户锁期间做网络 I/O（会把本地并发全堵死）。

所以要加：
1. 短锁内本地扣款，立刻释放；
2. 调外部 `external_deposit_fn(tx_id, amount)`；
3. 抛异常则在短锁内把钱加回去，再向上抛。

这个“失败后做相反操作”就是**补偿事务（Compensating Transaction）**。注意 Saga 是最终一致而非强一致：补偿本身也可能失败，通常需要重试；另外“外部调用超时但实际成功”时，补偿会退回一笔对方其实收到了的钱——这需要外部接口支持按 `tx_id` 幂等查询来消除歧义。

```mermaid
flowchart TD
  A["internal_transfer(tx_id, from, to, amt)"] --> V["校验: amt>0; from==to → 直接返回"]
  V --> ID{"tx_id 已处理?"}
  ID -->|是| RT["返回 True（幂等）"]
  ID -->|否| L["按 ID 排序: first=min(from,to)"]
  L --> LK["with first.lock: with second.lock:"]
  LK --> B{"余额够?"}
  B -->|否| F["返回 False"]
  B -->|是| T["from -= amt; to += amt<br/>在同临界区标记 tx_id 已处理"]
  T --> OK["返回 True"]
  S["external_transfer_saga"] --> S1["锁内扣款, 立即放锁"]
  S1 --> S2{"调外部入账"}
  S2 -->|成功| S3["True"]
  S2 -->|异常| S4["锁内加回, 再抛异常"]
```

*小结：每一步都对应一个会真实出错的场景，没有凭空加的机制。*

---

### 四、关键概念讲透

这一节讲清死锁四条件、全序加锁、幂等、Saga、原子性。

**Coffman 死锁四条件**：互斥、占有并等待、不可抢占、循环等待；四个同时成立才死锁。

**全序加锁（Lock Ordering）**：给锁定义全局顺序，所有代码按同一顺序获取。

**幂等**：同一个操作重复执行多次，效果与执行一次相同。

**Saga**：把长事务拆成若干本地事务，失败时反向执行补偿操作。

**补偿事务**：与已完成步骤效果相反的操作，例如扣款对应退款。

**TOCTOU 竞态**：检查（check）与使用（use）之间状态被别的线程改掉。

| 对比项 | 局部锁事务 | Saga |
|---|---|---|
| 一致性 | 强一致（同时提交/回滚） | 最终一致 |
| 持锁时间 | 整个事务期间 | 每个本地步骤很短 |
| 能否跨服务 | 不能 | 能 |
| 失败处理 | 数据库回滚 | 应用层写补偿 |

| 对比项 | `float` 元 | `int` 分 |
|---|---|---|
| 0.1 + 0.2 | 0.30000000000000004 | 10 + 20 = 30 分 |
| 比较相等 | 不可靠 | 精确 |
| 适用 | 无关金额的计算 | 所有账务 |

> ⚠️ **这里会翻车**：幂等的“查已处理集合”和“加入集合”分居两处、不在同一临界区。这是并发里最隐蔽的错误之一——单线程测试全过，压测时才偶发多扣。

*小结：五个概念对应三条正确性线：数的表示、锁的顺序、状态转换的原子性。*

---

### 五、举例走一遍

这一节用死锁对比、资金守恒、幂等反例三例。

**例 1（正常）：A→B 与 B→A 并发。**

- 线程 1 要锁 (A, B)：`min = A`，先 A 后 B。
- 线程 2 要锁 (B, A)：排序后仍是先 A 后 B。
- 要么线程 1 拿 A 后线程 2 在 A 上等；要么线程 2 先拿 A。两者不会各占一把。
- 实测：X 与 Y 各 100，4 个线程各做 200 笔 1 分钱往返，共 800 笔；结束后 X + Y 仍为 200，无死锁、无异常。

**例 2（正常）：资金守恒 + Saga 回滚。**

- 4 个账户各 10000 分，4 个线程循环互转 500 次、每次 7 分。
- 实测：总余额保持 40000 分，无异常。
- Saga：Z 有 100 分，`external_transfer_saga` 扣 30 后外部抛 `TimeoutError` → 补偿加回 30；实测余额回到 100。

**例 3（反例）：幂等竞态。**

- 8 个线程同时用同一个 `tx_id` 转 100 分，P 账户 10000 分，Q 0 分。
- 期望：Q = 100。
- 实测（把线程切换间隔调到 1e-6）：300 轮里 78 轮不等于 100，最高出现 300。
- 原因：`if tx_id in self._processed_txs` 与 `self._processed_txs.add(tx_id)` 不在同一临界区，多个线程同时通过检查。
- ✅ 修复：`check + add(PROCESSING)` 在同一把 tx 锁里完成，转账结束再改为 `DONE`；重复请求看到 `PROCESSING` 就等待或拒绝。

*小结：例 1 验证锁序，例 2 验证守恒与补偿，例 3 说明“读了代码觉得对”不够，要压测。*

---

### 六、代码

死锁消除的关键六行（验证通过）：

```python
first, second = (acc_from, acc_to) if from_id < to_id else (acc_to, acc_from)
with first.lock:
    with second.lock:
        if acc_from.balance_cents < amount_cents:
            return False
        acc_from.balance_cents -= amount_cents
        acc_to.balance_cents += amount_cents
```

`first/second` 的选取保证无论调用方向如何，拿到锁的顺序都是“小 ID → 大 ID”。余额检查和扣款必须在同一临界区里，否则两个线程都看到余额足够而扣成负数。

幂等的正确写法（要补上参考实现缺的原子性）：

```python
with self._tx_lock:                       # 同一个临界区完成“查 + 占位”
    state = self._tx_state.get(tx_id)
    if state == "DONE":
        return True
    if state == "PROCESSING":
        raise RuntimeError("tx in progress")   # 或等待
    self._tx_state[tx_id] = "PROCESSING"
try:
    # ... 排序加锁、检查余额、扣款 ...
    with self._tx_lock:
        self._tx_state[tx_id] = "DONE"
    return True
except Exception:
    with self._tx_lock:
        self._tx_state.pop(tx_id, None)   # 失败后允许重试
    raise
```

这样同一 `tx_id` 只有第一个线程能拿到 `PROCESSING` 占位，后面的直接返回或等待，不会再有人同时进入扣款逻辑。

*小结：排序加锁防死锁，临界区内完成状态转换防重复执行。*

---

### 七、面试时怎么答

这一节给一个“三问三答”的结构。

> 🎯 **面试落点**：死锁那句一定要说出“等待图无环”；幂等一定要说“查和改同一临界区”。

**答题骨架，五句话**

1. 金额：整数分（或 `Decimal`），不用 float。
2. 死锁：按 `min(id1,id2) → max(id1,id2)` 全局排序加锁；等待图边只从小指向大 → 无环 → 无死锁；`from == to` 特判。
3. 幂等：`tx_id` 的检查与占位在同一临界区，完成后标记 DONE。
4. Saga：本地短锁扣款 → 外部入账 → 异常则短锁加回并重抛；外部调用必须在锁外。
5. 边界：补偿也可能失败要重试；“超时但实际成功”需要外部支持按 `tx_id` 幂等查询。

一分钟口述：

“金额一定不能用 float，用整数分或者 Decimal。死锁这块，所有双账户操作都先按账户 ID 字典序排一下，先锁小的再锁大的。因为死锁的四个条件里互斥、占用并等待、不可抢占都是锁本身带来的，能破坏的只有循环等待；给锁一个全序、大家都按升序拿，等待边就只从小编号指向大编号，不可能成环。自转账要特判，否则同一把非重入锁会锁两次。跨行转账用 Saga：锁里扣款立刻放锁，不要拿着锁调外部；外部失败就加锁把钱加回去再抛异常。幂等要靠 tx_id，而且检查‘处理过没有’和写入‘处理过’必须在同一个临界区，否则两个同 tx_id 的线程会同时通过检查，重复转账。补偿也要允许重试，外部超时但实际成功的情况要靠对方按 tx_id 幂等查询。”

加分项：提“等待图无环”的证明；提“把锁的粒度控制在一次内存扣款，不要在锁内做 I/O”；提“幂等状态表 PROCESSING/DONE”。

听着不扎实的说法：说“用可重入锁就行”；说“加个超时锁就不会死锁”（超时是绕过不是消除）；说“失败了再转回去就行”却说不出超时歧义。

**追问 1：为什么不直接用一把全局大锁？**

思路：能把并发度降到 1，吞吐全失；但它是正确的兜底。排序锁在只涉及两个账户时并发度更高。

**追问 2：如果账户非常多、锁对象怎么管？**

思路：锁跟账户对象放在一起；账户不是常驻内存的，就需要按账户分片/分库，或使用数据库的行锁/乐观锁版本号。

**追问 3：Saga 补偿失败怎么办？**

思路：补偿要可重试，用本地“补偿任务表 + 定时重试 + 告警”；必要时人工介入。

**追问 4：那“外部超时但实际成功”呢？**

思路：外部接口提供按 `tx_id` 查询结果的能力（幂等键），补偿或重试前先查，避免重复。

*小结：三问分别落在精度的稳、锁序的无环、状态机的原子上。*

---

### 八、常见误区

**误区一：用 `float` 但“四舍五入一下”就行。**

实际是：误差会在很多笔交易后累积，且比较相等时不可靠；应用整数分。

**误区二：排序加锁是非必须的“优化”。**

实际是：它是正确性要求；不排序在并发下必然可能死锁。

**误区三：`if tx_id not in seen` 然后 `seen.add(tx_id)` 是幂等。**

实际是：两步不在同一原子临界区时，多个线程可同时通过检查；实测 300 轮 78 轮重复。

**误区四：Saga 等于数据库回滚。**

实际是：Saga 是应用层的最终一致：补偿可能失败、会短暂不一致，也不回滚外部已发生的动作。

*小结：四个误区都是把“看起来对”当成“并发下对”。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）。

**前置节点**：`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）；`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.17 AI 应用后端 | [KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040) | 事务、幂等与一致性 |
| 00.08 系统与计算 | [KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016) | 死锁与并发控制 |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | 锁、原子性 |

**相邻节点**：`01.1.05 工作流与编排`（[KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028)）；`01.1.15 Agent 可观测性与可靠性`（[KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038)）。

**相关题**：`CONC-001` DAG 执行器的熔断与跳过；`CONC-003` KeyedExecutor 按 key 串行；`CONC-008` 优雅停机中 in-flight 的处理。
