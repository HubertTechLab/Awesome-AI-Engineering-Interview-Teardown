---
id: "STO-001"
title: "分阶段手撕——支持“嵌套事务回滚 + Key 级 TTL”的内存 KV 引擎"
companies: ["OpenAI", "Anthropic"]
track: "手撕·存储与事务"
type: "手撕"
status: "已解析"
---

# STO-001｜分阶段手撕——支持“嵌套事务回滚 + Key 级 TTL”的内存 KV 引擎

`OpenAI`　`Anthropic`　`手撕·存储与事务`　`手撕`

## 原题信息

**题目背景**

OpenAI / Anthropic Practical Coding Round（2026 年 11 月高频，经典多阶段递进编程题）。

**情境、约束与附加信息**

面试官要求在 45 分钟内分阶段实现一个内存 KV 存储：Stage 1 实现 `get/set/delete`；Stage 2 加入**支持嵌套的事务** `begin() / commit() / rollback()`；Stage 3 加入 **Key 级 TTL**（`set(key, val, ttl)`）。**硬约束**：事务操作绝不能用 `copy.deepcopy(self.store)` 拷贝整张表（当表里有 100 万个 Key 时，$O(N)$ 拷贝直接超时且爆内存），必须做到事务操作 $O(1)$ 空间增量。

**具体题目**

给出满足 $O(1)$ 增量事务开销、支持任意深度嵌套回滚与精确 TTL 的完整 Python 实现，并说明删除操作在事务层里如何用 **Tombstone（墓碑标记）** 区分“不存在”与“在当前事务中被删了”。

**参考答案**

* **核心数据结构设计**：
    * **分层 Overlay 栈（Delta Stack）**：底层维护主存储 `self.store`，事务栈 `self.tx_stack` 是一个列表，每个元素是一个字典，只记录**当前事务层新写入或删除的增量变更**。
    * **Tombstone（墓碑哨兵 `_DELETED`）**：如果在事务里 `delete("a")`，不能只从当前事务字典里 `pop("a")`，否则查询会穿透回底层主存储读到旧的 `"a"`！必须显式写入 `tx["a"] = _DELETED`。
    * **读路径（从栈顶向下穿透）**：按栈顶到栈底再到底层主表的顺序查找，遇到 `_DELETED` 立刻返回 `None`；遇到有效记录则检查 `expire_at`（用 `time.monotonic()` 防时钟回拨）。
    * **提交（Commit）**：嵌套事务提交时，只需将栈顶字典合并到下一层事务字典（或最底层主表），时间复杂度仅与**本事务修改的 Key 数量** $O(K)$ 成正比，与总数据量 $N$ 无关！

```python
import time
from typing import Any, Dict, List, Optional, Tuple

_DELETED = object()  # 唯一墓碑哨兵对象

class TransactionalTTLCache:
    def __init__(self, clock=time.monotonic):
        # 支持注入 mock clock，方便面试现场写确定性单元测试（OpenAI 极看重！）
        self._clock = clock
        # key -> (value, expire_at or None)
        self._store: Dict[str, Tuple[Any, Optional[float]]] = {}
        # 事务增量栈：每层保存 key -> (value, expire_at) 或 _DELETED
        self._tx_stack: List[Dict[str, Any]] = []

    def _current_layer(self) -> Dict[str, Any]:
        return self._tx_stack[-1] if self._tx_stack else self._store

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        expire_at = (self._clock() + ttl) if ttl is not None else None
        self._current_layer()[key] = (value, expire_at)

    def delete(self, key: str) -> None:
        if self._tx_stack:
            # 事务内必须写入墓碑，屏蔽外层或主表的旧值
            self._tx_stack[-1][key] = _DELETED
        else:
            self._store.pop(key, None)

    def get(self, key: str) -> Optional[Any]:
        now = self._clock()
        # 1. 从最内层事务向外穿透查找
        for layer in reversed(self._tx_stack):
            if key in layer:
                entry = layer[key]
                if entry is _DELETED:
                    return None
                val, expire_at = entry
                if expire_at is not None and now >= expire_at:
                    return None
                return val

        # 2. 查底层主表
        if key in self._store:
            val, expire_at = self._store[key]
            if expire_at is not None and now >= expire_at:
                del self._store[key]  # 惰性清理过期键
                return None
            return val
        return None

    def begin(self) -> None:
        self._tx_stack.append({})

    def rollback(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No active transaction to rollback")
        # O(1) 丢弃当前层所有增量变更
        self._tx_stack.pop()

    def commit(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No active transaction to commit")
        top = self._tx_stack.pop()
        target = self._tx_stack[-1] if self._tx_stack else self._store

        for k, entry in top.items():
            if entry is _DELETED:
                if self._tx_stack:
                    target[k] = _DELETED  # 合并到外层事务仍需保留墓碑
                else:
                    target.pop(k, None)   # 合并到主表直接物理删除
            else:
                target[k] = entry
```
  * **外企面试高分亮点**：构造函数专门支持依赖注入 `clock=time.monotonic`，在面试现场可以直接写 Mock Clock 测试“事务内写入 TTL=5s 的 Key、时钟前进 6s 后过期、回滚后恢复外层未过期值”等边界单测，精准命中 OpenAI / Anthropic 对 **Testability（可测性）** 的极高偏好。

---

## 解析

读者基础：会写 Python 字典、栈，知道事务 ACID 的基本概念；但“嵌套事务回滚 + Key 级 TTL + 墓碑 + O(1) 增量”四件事叠在一起时，容易在“删除穿透”“过期遮蔽”“提交合并”这几处写错。

### 一、这题在问什么

OpenAI / Anthropic Practical Coding Round（2026 年 11 月高频，多阶段递进编程题）：

- **Stage 1**：内存 KV，`get / set / delete`；
- **Stage 2**：加入**支持嵌套的事务** `begin() / commit() / rollback()`；
- **Stage 3**：加入 **Key 级 TTL**（`set(key, val, ttl)`）；
- **硬约束**：事务操作绝不能用 `copy.deepcopy(self.store)` 拷贝整张表（100 万 Key 时 O(N) 拷贝直接超时且爆内存），必须做到事务操作 **O(1) 空间增量**；
- **附加题**：说明删除操作为什么要用 **Tombstone（墓碑标记）** 区分“不存在”与“在当前事务中被删了”。

<mark>核心设计：主表 `_store` + 事务栈 `_tx_stack`（每层一个 delta 字典，只记录本层改过的 Key）；墓碑哨兵 `_DELETED` 屏蔽外层旧值；`begin/rollback` O(1)，`commit` 只与本次修改的 Key 数 K 有关（O(K)）；`get` 从栈顶向下穿透，命中后检查 `expire_at`</mark>。

> 💡 **一句话看懂**：不要复制整张表，只记“这一层改了什么”；删除不是 `pop` 而是写一个“我删过它”的墓碑；读的时候从最内层往外找，第一个碰到的记录说了算；提交就是把当前层合并到下一层。

*小结：手撕题先讲清数据结构（delta 栈 + 墓碑 + expire_at），再按 Stage 1→2→3 递进写、最后补边界测试。*

---

### 二、先看一个场景

这一节用一次“嵌套事务 + TTL”的完整操作序列说明为什么简单做法会错。

初始：`set(“a”, 1)`；`set(“b”, 2, ttl=5)`。

```
T0: begin()           栈 = [ {} ]
T1: set("a", 10)      栈 = [ {a:(10,None)} ]
T2: delete("b")       栈 = [ {a:(10,None), b:_DELETED} ]
T3: begin()           栈 = [ 外层, {} ]
T4: set("b", 20, ttl=1)  内层 = { b:(20, t0+1) }
T5: get("b")          → 20（内层命中）
T6: clock +2s, get("b") → None（内层已过期，且仍遮蔽下面层的 b）
T7: rollback()        → 栈 = [ 外层 ]，此时 get("b") → None（外层里是墓碑）
T8: rollback()        → 栈 = []，get("b") → 2（主表 TTL=5 仍有效）
```

**这里藏着三个容易写错的点：**

- **如果 T2 的 `delete(“b”)` 只是从当前层 `pop(“b”)`**，那么 `get(“b”)` 会穿透到主表读到 2——**删除必须在当前层留下墓碑**；
- **如果 T6 内层过期就穿透去查外层**，会读到外层墓碑或者主表旧值——**过期记录仍遮蔽下层**，不能跳过；
- **如果 T7 rollback 是 O(N) 深拷贝恢复**，100 万 Key 直接卡死——**delta 栈回滚只需 pop**。

*小结：删除写墓碑、过期遮蔽、回滚 pop——三个场景对应本题三个核心不变量。*

---

### 三、一步步推出方案

#### Stage 1 · 基础 KV

**第 1 步 · 选结构。**

`_store: Dict[str, Tuple[Any, Optional[float]]]`，value 与 `expire_at` 存一起；`expire_at=None` 表示永不过期。时间用 `time.monotonic()`，避免系统时钟回拨导致“已过期又复活”。

#### Stage 2 · 嵌套事务

**第 2 步 · delta 栈而不是整表拷贝。**

`_tx_stack: List[Dict[str, Any]]`，`begin()` 就是 `append({})`；`rollback()` 就是 `pop()`（O(1)）；`commit()` 把栈顶字典逐项合并到下一层事务字典（若已是顶层则合并到主表）——**代价 O(K)，K 是本层修改的 Key 数，与总 Key 数 N 无关**。

**第 3 步 · 引入墓碑 `_DELETED = object()`。**

因为 `get` 从栈顶向下穿透，删除一个“在更外层/主表存在”的 Key 时，必须在该层写 `tx[key] = _DELETED`，这样查找碰到墓碑立即返回 None，不会穿透读到旧值。合并规则：

- 内层墓碑合到外层事务 → 外层仍然写 `_DELETED`；
- 顶层墓碑合到主表 → 直接 `pop` 物理删除（主表不需要墓碑，因为主表是最后兜底）；
- 同一事务内先 delete 再 set → 层内记录被新值覆盖，等价于“复活”。

#### Stage 3 · Key 级 TTL

**第 4 步 · 写时计算 `expire_at`，读时比较。**

`set(key, val, ttl)` 时若 `ttl is not None`，`expire_at = clock() + ttl`；`get` 命中后判断 `now >= expire_at` 返回 None。TTL ≤ 0 视为写入即过期，直接走删除语义。主表里过期键顺手删除（惰性清理）；事务层不主动删（层内字典很小，事务结束自然释放）。

**第 5 步 · 陷阱：过期记录仍然遮蔽下层。**

内层 `set(“a”, v, ttl=1)` 过期后返回 None，而不是继续往外层找——因为“写”已经遮盖了旧值，过期只是让新值不可见，旧值不会自动复活。同理，内层墓碑回滚后才恢复外层值。

**第 6 步 · 可测性（外企面试高分亮点）。**

构造函数注入 `clock=time.monotonic`，面试现场可以用 FakeClock 写确定性单元测试：事务内写 TTL=5、前进 6 秒过期、回滚后恢复外层未过期值。

#### 复杂度与正确性

| 操作 | 时间 | 空间 | 说明 |
|---|---|---|---|
| `set / delete` | O(1) | O(1) | 只写当前层字典 |
| `get` | O(D) | O(1) | D=事务嵌套深度，逐层穿透 |
| `begin / rollback` | O(1) | O(1) | append / pop |
| `commit` | O(K) | O(1) | K=本层修改的 Key 数，与 N 无关 |

```mermaid
flowchart TD
  A["get(key)"] --> B["now = clock()"]
  B --> C["从栈顶到栈底遍历 _tx_stack"]
  C --> D{"层里有 key？"}
  D -->|"是"| E{"是 _DELETED 吗？"}
  E -->|"是"| R1["返回 None（被删除/遮蔽）"]
  E -->|"否"| F{"now >= expire_at？"}
  F -->|"是"| R2["返回 None（已过期，不再穿透）"]
  F -->|"否"| R3["返回 value"]
  D -->|"否，遍历完所有层"| G["查主表 _store"]
  G --> H{"存在且未过期？"}
  H -->|"过期"| I["del 主表该键（惰性清理）→ None"]
  H -->|"有效"| R4["返回 value"]
  H -->|"不存在"| R5["返回 None"]
```

> ⚠️ **最容易错的三处**：① 事务内 `delete` 没写墓碑；② 过期了就穿透读外层；③ commit 时把内层墓碑当成值写进外层或主表。写完这三处一定要写单测。

*小结：Stage 1 存 (value, expire_at)；Stage 2 delta 栈 + 墓碑；Stage 3 过期遮蔽 + 惰性清理 + 可注入时钟。*

---

### 四、关键概念讲透

这一节讲清五个概念：Delta Stack、Tombstone、嵌套事务提交、TTL 惰性过期、可注入时钟。

**Delta Stack（分层 Overlay）**：每层事务只存相对外层的差量；读时从内向外合并视角，写时只写栈顶。

**Tombstone（墓碑）**：用一个唯一哨兵对象标记“该 Key 在这层被删了”，区分“不存在”与“被删除”，并屏蔽外层旧值。

**嵌套事务提交**：内层 commit 把 delta 合并进外层 delta；外层 rollback 仍可整体撤销；顶层 commit 合并进主表并物理删除墓碑键。

**TTL 惰性过期**：读时判断 `now >= expire_at` 再清理，不依赖后台定时器；写时计算绝对过期时间，避免时钟推进误差。

**可注入时钟**：`clock` 作为构造参数，生产用 `time.monotonic`，测试用 FakeClock 推进，保证确定性。

| 方案 | 事务回滚代价 | 读代价 | 正确性风险 |
|---|---|---|---|
| `deepcopy(store)` | O(N) 超时爆内存 | O(1) | 简单但违反硬约束 |
| 写前日志 undo log | 回滚 O(K) | O(1) | 需要记录旧值，嵌套复杂 |
| **Delta 栈 + 墓碑（本解）** | **O(1)（pop 层）** | **O(D)** | 需处理墓碑合并与过期遮蔽 |
| 全量版本号 MVCC | O(1) 提交 | O(1) | 实现复杂、内存回收难 |

*小结：五个概念的核心是“差量、遮蔽、合并、惰性、可测”；对比表说明为什么选 Delta 栈。*

---

### 五、举例走一遍

这一节用三个边界用例验证你的理解。

**用例 1（墓碑回滚）：**

`set(“a”, 1)` → `begin()` → `delete(“a”)` → `get(“a”) is None` → `rollback()` → `get(“a”) == 1`。
若 delete 写成 `pop(“a”, None)`，则事务内 `get` 会穿透到主表读到 1，**测试立刻失败**。

**用例 2（嵌套 commit 后再 rollback 外层）：**

`set(“a”, 1)` → `begin()`（外层）→ `begin()`（内层）→ `set(“a”, 9)` → `commit()`（合并进外层）→ `rollback()`（外层回滚）→ `get(“a”) == 1`。
关键：内层 commit 只是合并进外层 delta，**并不写主表**，所以外层 rollback 仍能整体撤销。

**用例 3（跨层 TTL 与回滚恢复）：**

`set(“a”, “old”, ttl=100)` → `begin()` → `set(“a”, “new”, ttl=5)` → 时钟 +6s → `get(“a”) is None`（内层过期遮蔽外层）→ `rollback()` → `get(“a”) == “old”`（外层未过期）→ 时钟再 +95s → `get(“a”) is None`。
预期：T=0 时 old 的 expire_at=100；T=6 回滚后剩 94；T=101 时过期。测试覆盖了“过期遮蔽 + 回滚恢复 + 外层 TTL 继续计时”。

**用例 4（100 万 Key 只记增量）：**

主表写入 10 万个 Key 后 `begin()`，只 `set(“k0”, ...)` 与 `delete(“k1”)`，此时 `len(_tx_stack[-1]) == 2`——**事务层空间只与修改数相关，不是 10 万**；`rollback()` O(1)，主表全部还原。

*小结：四例分别验证墓碑、嵌套提交语义、TTL 跨层与增量空间。*

---

### 六、把完整实现与测试跑一遍

这一节给出完整可运行模块（已同步到 `solutions/sto/sto_001_tx_ttl_kv.py`）与对应单测（`solutions/tests/test_sto_modules.py`）。已在 Python 3.14 下用 pytest 实跑：**16 passed**。

```python
# -*- coding: utf-8 -*-
"""STO-001 · 支持嵌套事务回滚 + Key 级 TTL 的内存 KV 引擎。"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_DELETED = object()  # 唯一墓碑哨兵

Entry = Tuple[Any, Optional[float]]


class TransactionalTTLCache:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._store: Dict[str, Entry] = {}
        self._tx_stack: List[Dict[str, Any]] = []

    # ---------- 内部辅助 ----------
    def _current_layer(self) -> Dict[str, Any]:
        return self._tx_stack[-1] if self._tx_stack else self._store

    @property
    def depth(self) -> int:
        """当前嵌套事务深度（0 表示不在事务中）。"""
        return len(self._tx_stack)

    # ---------- 基础 KV ----------
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        if ttl is not None and ttl <= 0:
            # 写入即过期：等价于删除当前可见值
            self.delete(key)
            return
        expire_at = (self._clock() + ttl) if ttl is not None else None
        self._current_layer()[key] = (value, expire_at)

    def delete(self, key: str) -> None:
        if self._tx_stack:
            # 事务内必须写墓碑，否则回滚/穿透会读到外层旧值
            self._tx_stack[-1][key] = _DELETED
        else:
            self._store.pop(key, None)

    def get(self, key: str) -> Optional[Any]:
        now = self._clock()
        # 1) 从最内层事务向外穿透
        for layer in reversed(self._tx_stack):
            if key in layer:
                entry = layer[key]
                if entry is _DELETED:
                    return None
                value, expire_at = entry
                if expire_at is not None and now >= expire_at:
                    return None
                return value
        # 2) 查底层主表（过期键惰性清理）
        if key in self._store:
            value, expire_at = self._store[key]
            if expire_at is not None and now >= expire_at:
                del self._store[key]
                return None
            return value
        return None

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    # ---------- 事务 ----------
    def begin(self) -> None:
        """开启一层事务，O(1) 空间与时间。"""
        self._tx_stack.append({})

    def rollback(self) -> None:
        """丢弃当前层全部增量，O(1)。"""
        if not self._tx_stack:
            raise RuntimeError("No active transaction to rollback")
        self._tx_stack.pop()

    def commit(self) -> None:
        """把当前层合并到外层事务或主表，O(K)，K 为本层修改的 key 数。"""
        if not self._tx_stack:
            raise RuntimeError("No active transaction to commit")
        top = self._tx_stack.pop()
        target = self._tx_stack[-1] if self._tx_stack else self._store
        for key, entry in top.items():
            if entry is _DELETED:
                if self._tx_stack:
                    # 合并到外层事务仍需保留墓碑语义
                    target[key] = _DELETED
                else:
                    # 合并到主表：直接物理删除
                    target.pop(key, None)
            else:
                target[key] = entry

    # ---------- 调试/测试辅助 ----------
    def pending_keys(self) -> List[str]:
        """当前层事务里已修改的 key 列表（无事务时返回空列表）。"""
        return list(self._tx_stack[-1].keys()) if self._tx_stack else []

    def snapshot(self) -> Dict[str, Any]:
        """返回当前事务可见的有效键值快照（O(N)，仅用于测试/导出）。"""
        now = self._clock()
        merged: Dict[str, Any] = {}
        merged.update(self._store)
        for layer in self._tx_stack:
            merged.update(layer)
        result: Dict[str, Any] = {}
        for key, entry in merged.items():
            if entry is _DELETED:
                continue
            value, expire_at = entry
            if expire_at is not None and now >= expire_at:
                continue
            result[key] = value
        return result
```

下面挑三条关键单测（完整 16 条见 `solutions/tests/test_sto_modules.py`）：

```python
class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_tombstone_blocks_outer_value_and_rollback_restores():
    clock = FakeClock()
    cache = TransactionalTTLCache(clock=clock)
    cache.set("a", 1)
    cache.begin()
    cache.delete("a")
    assert cache.get("a") is None  # 墓碑屏蔽底层
    cache.rollback()
    assert cache.get("a") == 1


def test_ttl_inside_transaction_and_rollback_restores_outer():
    clock = FakeClock()
    cache = TransactionalTTLCache(clock=clock)
    cache.set("a", "old", ttl=100)
    cache.begin()
    cache.set("a", "new", ttl=5)
    clock.advance(6)
    assert cache.get("a") is None  # 内层已过期，且仍屏蔽外层
    cache.rollback()
    assert cache.get("a") == "old"  # 外层 TTL=100，仍有效
    clock.advance(95)
    assert cache.get("a") is None


def test_transaction_overhead_is_delta_only():
    clock = FakeClock()
    cache = TransactionalTTLCache(clock=clock)
    for i in range(100_000):
        cache.set(f"k{i}", i)
    cache.begin()
    cache.set("k0", "changed")
    cache.delete("k1")
    # 事务层只记录本层修改的 2 个 key，而非整张表
    assert len(cache._tx_stack[-1]) == 2
    assert set(cache.pending_keys()) == {"k0", "k1"}
    cache.rollback()
    assert cache.get("k0") == 0
    assert cache.get("k1") == 1
    assert cache.depth == 0
```

实跑命令与结果：

```text
pytest solutions/tests/test_sto_modules.py -q
................                                                         [100%]
16 passed in 0.06s
```

**测试覆盖了哪些边界：** 基础 CRUD 与删除不存在 Key；顶层 commit/rollback；嵌套 rollback 保留外层；内层 commit 后外层 rollback；墓碑屏蔽与回滚恢复；顶层墓碑提交物理删除；嵌套墓碑合并仍为墓碑；delete 后 set 复活；主表 TTL 到期与惰性清理；无 TTL 永不过期；事务内 TTL 过期遮蔽外层；回滚后外层已过期；ttl≤0 即删；无事务 commit/rollback 抛 RuntimeError；10 万 Key 下 delta 仅 2 项；snapshot 合并与墓碑隐藏。

> 🎯 **面试加分动作**：写完核心类，主动说“我加一个可注入 clock 的构造参数，方便现场写确定性测试”，然后当场跑 3 个测试；OpenAI/Anthropic 非常看重 Testability。

*小结：完整实现 150 行左右，16 条单测实跑通过；核心是“每层只记 delta + 墓碑 + 过期遮蔽”。*

---

### 七、面试时怎么答

这一节给 45 分钟的分阶段口述与编码节奏。

> 🎯 **面试落点**：先花 2 分钟讲数据结构——`_store` 存 (value, expire_at)，`_tx_stack` 是 delta 字典栈，`_DELETED` 是墓碑；说清“为什么不用 deepcopy：O(N) 不可接受；为什么 delete 要墓碑：防止穿透读到旧值；为什么过期不穿透：写遮蔽旧值”。然后按 Stage 写，每完成一个 Stage 跑测试。

**Stage 1（约 8 分钟）**

1. 定义 `_store: Dict[str, Tuple[Any, Optional[float]]]`，`set/get/delete`，`now = clock()`，`expire_at=None` 表示永不过期。
2. 说明过期判断 `now >= expire_at`，主表惰性删除。

**Stage 2（约 15 分钟）**

1. `begin()`：`_tx_stack.append({})`；`rollback()`：`pop()`；`commit()`：弹出栈顶逐项合并到外层或主表。
2. `_current_layer()` 决定 set/delete 写哪层。
3. 墓碑 `_DELETED = object()`；删除在事务内写墓碑，顶层删除物理 pop。
4. commit 时墓碑合并规则：到外层保留墓碑，到主表物理删。

**Stage 3（约 10 分钟）**

1. set 带 ttl 计算 expire_at；ttl≤0 走删除；get 穿透时每条记录检查过期并返回 None（不继续向外）。
2. 构造注入 clock；现场写 FakeClock 测试。

**收尾（约 7 分钟）**

1. 讲复杂度：get O(D)、begin/rollback O(1)、commit O(K)；空间 O(本层修改数)。
2. 主动补边界：嵌套 commit 后外层 rollback、过期遮蔽、delete 后 set 复活、无事务 commit/rollback 抛错。
3. 提扩展：如果要 `keys()` 或快照，需要 O(N) 合并（说明它是辅助而非主路径）；如果要持久化，可以接 WAL 或快照。

**追问 1：为什么 get 是 O(D) 不是 O(1)？**

答：需要逐层找最近一次修改；事务深度一般很小（<10）。若追求 O(1) 可维护“可见视图”索引，但每个事务写要更新索引且回滚要恢复，复杂度高，D 小的时候不值得。

**追问 2：如果事务里 TTL 到期，回滚后外层值还在计时吗？**

答：在——外层值有它自己的 expire_at，内层过期只是遮蔽，回滚后恢复外层记录并按其 expire_at 判断（单测已覆盖）。

**追问 3：commit 到主表时，墓碑为什么可以直接 pop？**

答：主表是查找的最后一层，没有更外层会被它遮蔽；直接删除即“不存在”，语义等价且省内存。

**追问 4：多个事务并发怎么办？**

答：单线程 KV 的话用栈即可；多线程需给每个线程独立事务上下文（thread-local 栈）或用版本号 MVCC + 冲突检测；若用全局锁则事务期间阻塞其他写。

*小结：节奏 8+15+10+7 分钟；四个追问覆盖复杂度、TTL 跨层、墓碑合并、并发扩展。*

---

### 八、常见误区

这一节列四个误区。

**误区一：回滚用 `deepcopy` 保存一份快照。**

N 个 Key 时每次 begin 都 O(N)，100 万 Key 直接爆内存/超时，违反硬约束；必须 delta 栈。

**误区二：事务内 delete 直接 `pop` 当前层。**

如果 Key 在外层或主表，pop 会让下一次 get 穿透读到旧值——必须写墓碑。

**误区三：记录过期了就继续往外层找。**

这会让“新值过期”自动“复活”旧值，语义错误；过期记录仍遮蔽下层。

**误区四：commit 把墓碑当普通值写进外层或主表。**

外层 commit 会把 `_DELETED` 对象误当值；主表会出现哨兵值被遍历/序列化出错。必须按目标层区分处理。

❌ “begin 时 copy 一份”“删除就 del”“过期就穿透”　✅ “delta 栈 + 墓碑 + 过期遮蔽 + commit 区分合并目标”

*小结：四误区对应 O(N) 拷贝、删除穿透、过期复活、墓碑泄漏；每个都有单测兜底。*

---

### 九、知识索引

**所属位置**：Track `手撕 · 内存存储与事务`；相关 Module `02.2.11 AI 存储与数据系统`（[KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085)）/ `01.1.09 Agent 记忆`（[KA-N-000032](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000032)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | 内存 KV、事务、TTL |
| 01.1.09 Agent 记忆 | [KA-N-000032](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000032) | 会话状态、带 TTL 的记忆存储 |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | 栈、字典、哨兵对象、测试 |
| 00.08 系统与计算 | [KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016) | 复杂度、内存与并发扩展 |

**相邻节点**：`STO-002` Prefix Scan 与快照持久化；`STO-003` 版本树与并发隔离；`CONC-009` Singleflight LRU 缓存。

**相关题**：[`STO-002`](<../STO/STO-002_支持高效 Prefix Scan 与快照持久化的内存 KV 存储.md>)、[`STO-003`](<../STO/STO-003_支持任意深度嵌套回滚与并发隔离的内存版本树存储.md>)、`CONC-009`。

**参考资料**：PostgreSQL MVCC 与事务隔离级别文档；Redis TTL/过期删除策略文档；PEP 435（哨兵对象惯用法）；`solutions/sto/sto_001_tx_ttl_kv.py` 与 `solutions/tests/test_sto_modules.py`（本题实跑代码）。
