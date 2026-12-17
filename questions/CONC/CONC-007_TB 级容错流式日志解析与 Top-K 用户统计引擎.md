---
id: "CONC-007"
title: "手撕代码——TB 级容错流式日志解析与 Top-K 用户统计引擎"
companies: ["Anthropic"]
track: "手撕·并发与失败路径"
type: "手撕"
status: "已解析"
---

# CONC-007｜手撕代码——TB 级容错流式日志解析与 Top-K 用户统计引擎

`Anthropic`　`手撕·并发与失败路径`　`手撕`

## 原题信息

**题目背景**

Anthropic — Live Coding Round（2026 年 11 月公开真题：“Parse a log file into totals per user, then handle malformed lines.”）。

**情境、约束与附加信息**

给你一个几十 GB 的分布式服务日志流（每行标准格式如 `2026-12-06T10:15:30Z | user_id=u_42 | tokens=1280 | status=200`）。**真实生产环境极度肮脏**：文件里混杂着截断行、非法 UTF-8 字节、缺失字段、`tokens` 为负数或非数字字符串、以及重复上报的同一 `req_id`（进阶要求去重或过滤）。硬约束：**内存极有限（绝不能 `readlines()` 全读入内存）**，必须流式逐行处理，最后返回消耗 Token 最多的 **Top-K 用户**，并输出详细的**脏数据诊断统计报告**。

**具体题目**

用 Python 实现一个健壮、流式、内存友好且可审计的日志聚合器 `StreamingLogAggregator`，要求时间复杂度 $O(N + U \log K)$（$N$ 为日志行数，$U$ 为独立用户数）。

**参考答案**

* **外企编码面核心得分点**：① 使用生成器/逐行迭代保证 $O(U)$ 内存；② 严密区分**可预期脏数据类别**（空行、格式缺段、数值非法、负值异常）分别计数统计，绝不直接 `except Exception: pass` 静默吞错；③ 使用最小堆 `heapq.nlargest`（$O(U \log K)$）而非全量排序（$O(U \log U)$）提取 Top-K；④ 清晰模块化，把单行解析抽成纯函数便于单测覆盖所有畸形边界。

```python
import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

@dataclass
class ParseStats:
    total_lines: int = 0
    valid_lines: int = 0
    empty_lines: int = 0
    malformed_structure: int = 0
    invalid_values: int = 0
    samples_of_errors: List[Tuple[int, str]] = field(default_factory=list)

    def record_error(self, category: str, line_no: int, raw_line: str, max_samples: int = 5):
        setattr(self, category, getattr(self, category) + 1)
        if len(self.samples_of_errors) < max_samples:
            # 截断过长的畸形行，防止单行几十 MB 撑爆错误日志内存
            self.samples_of_errors.append((line_no, raw_line[:200]))

def parse_log_line(line: str) -> Tuple[Optional[Tuple[str, int]], Optional[str]]:
    """
    纯函数解析单行日志。
    返回: ((user_id, tokens), None) 或 (None, error_category)
    """
    stripped = line.strip()
    if not stripped:
        return None, "empty_lines"

    parts = [p.strip() for p in stripped.split("|")]
    if len(parts) < 3:
        return None, "malformed_structure"

    kv_map: Dict[str, str] = {}
    # parts[0] 为时间戳，后续为 key=value 字段
    for field_str in parts[1:]:
        if "=" not in field_str:
            return None, "malformed_structure"
        k, v = field_str.split("=", 1)
        kv_map[k.strip()] = v.strip()

    user_id = kv_map.get("user_id")
    tokens_str = kv_map.get("tokens")
    if not user_id or tokens_str is None:
        return None, "malformed_structure"

    try:
        tokens = int(tokens_str)
    except ValueError:
        return None, "invalid_values"

    if tokens < 0:
        return None, "invalid_values"

    return (user_id, tokens), None

class StreamingLogAggregator:
    def __init__(self):
        self.user_totals: Dict[str, int] = defaultdict(int)
        self.stats = ParseStats()

    def process_stream(self, line_stream: Iterable[str]) -> ParseStats:
        for line_no, raw_line in enumerate(line_stream, start=1):
            self.stats.total_lines += 1
            parsed, err = parse_log_line(raw_line)
            if err is not None:
                if err == "empty_lines":
                    self.stats.empty_lines += 1
                else:
                    self.stats.record_error(err, line_no, raw_line)
                continue

            user_id, tokens = parsed
            self.user_totals[user_id] += tokens
            self.stats.valid_lines += 1

        return self.stats

    def top_k_users(self, k: int) -> List[Tuple[str, int]]:
        if k <= 0:
            return []
        # 严格 O(U log K) 复杂度提取 Top-K
        return heapq.nlargest(k, self.user_totals.items(), key=lambda x: x[1])
```

---

## 解析

读者基础：会写 `for line in f`、用过 `defaultdict` 和 `heapq`，知道“不要把大文件一次读进内存”，但没写过“脏数据要分类计数”的解析器。

### 一、这题在问什么

几十 GB 的日志流，每行形如 `时间戳 | user_id=u_42 | tokens=1280 | status=200`。里面混着空行、缺字段、非法数字、负数、可能截断的行。要求流式处理（不能 `readlines()`），统计每个用户的总 tokens，最后返回 Top-K 用户，并给出脏数据的分类诊断报告；时间复杂度 \(O(N + U\log K)\)。

真正考的是：<mark>流式 + 容错 + 可审计</mark>三件事能不能同时做到。

> 💡 **一句话看懂**：逐行读、纯函数解析、按错误类别分别计数、用 `heapq.nlargest` 取 Top-K，内存只跟“用户数”和“K”有关。

面试官看的是：你会不会 `except: pass` 把脏数据静默吞掉，以及复杂度意识。

*小结：一边处理，一边把“扔掉了什么、为什么扔”记清楚。*

---

### 二、先看一个场景

这一节用一份“真实生产日志”让读者感到脏数据有多脏。

某服务一天写了几十 GB 日志，运维要出“消耗 tokens 最多的 10 个用户”。实际文件里：

- 偶尔出现空行（进程写挂了一半）；
- 有的行被截断成 `2026-12-06T10:15:30Z | user_id=u_42`，缺 tokens；
- 有的 `tokens=abc`（某个上游把字符串塞了进来）；
- 有的 `tokens=-5`（计费退回但没走同一格式）；
- 甚至可能有非 UTF-8 的二进制垃圾。

如果解析器一遇到就给个 `pass`，最后 Top-K 可能是对的，但你没法回答“我丢了多少行、丢的是哪类”。审计要求：**每一行要么进入统计，要么进入某一个明确的失败类别，且能抽样复查。**

*小结：脏数据不是异常，是要被计量的正常输入。*

---

### 三、一步步推出方案

**第 1 步 · 现在怎么做：`lines = f.readlines()`，然后循环处理。**

哪里会出问题：几十 GB 全读进内存直接 OOM。而且 `readlines()` 会为每一行创建字符串对象，峰值是文件大小的好几倍。

所以要加：传入一个**迭代器/生成器**，逐行 `for line in line_stream` 处理。内存只保存 `user_totals` 字典（O(U)）和少量错误样本。

---

**第 2 步 · 现在怎么做：每行 `split(“|”)`，取 `user_id` 和 `tokens`。**

哪里会出问题：脏数据形态多，直接 `[1].split(“=”)[1]` 会 `IndexError`。用一个大 `try/except Exception` 包住虽然不崩，但所有错误混在一起，没法诊断。

所以要加：把单行解析抽成**纯函数** `parse_log_line(line) -> ((user_id, tokens), None) | (None, error_category)`，逐段校验，返回明确的错误类别：

- 空行 → `empty_lines`；
- 字段数不够、字段里没有 `=`、缺 `user_id` 或 `tokens` → `malformed_structure`；
- `tokens` 不是整数或为负 → `invalid_values`。

纯函数的好处：不依赖外部状态，可以单独给每个畸形样例写单元测试。

---

**第 3 步 · 现在怎么做：错误计数怎么记。**

哪里会出问题：错误如果只 print 不统计，跑完不知道丢了多少；如果全部存起来，坏行可能撑爆内存（单行几十 MB）。

所以要加：`ParseStats` 里每个类别一个计数器，另加 `samples_of_errors` 只保留前 5 条、每条截断到 200 字符。用 `setattr(self, category, getattr(self, category) + 1)` 按类别名自增——类别名要和字段名对上。

---

**第 4 步 · 现在怎么做：取 Top-K。**

哪里会出问题：`sorted(user_totals.items(), key=...)` 是 \(O(U\log U)\)；如果 U 上亿、K 只有 10，排序浪费。

所以要加：`heapq.nlargest(k, user_totals.items(), key=lambda x: x[1])`，维护大小为 K 的最小堆，\(O(U\log K)\)。`k <= 0` 时自己先返回 `[]`（实测 `nlargest(-1, …)` 和 `nlargest(0, …)` 也返回 `[]`，但早返回省得依赖实现细节，也让调用方语义更明确）。

```mermaid
flowchart LR
  A["line_stream: Iterable[str]"] --> B["enumerate 逐行, 不落地"]
  B --> C["parse_log_line(line)<br/>纯函数"]
  C -->|空行| E1["stats.empty_lines += 1"]
  C -->|结构错| E2["stats.malformed_structure += 1<br/>记样例前 5 条"]
  C -->|数值错| E3["stats.invalid_values += 1"]
  C -->|(user_id, tokens)| D["user_totals[user_id] += tokens<br/>stats.valid_lines += 1"]
  D --> F["top_k_users(k): heapq.nlargest<br/>O(U log K)"]
```

*小结：流式解决内存，纯函数解决可测，分类计数解决可审计，nlargest 解决复杂度。*

---

### 四、关键概念讲透

这一节讲清流式处理、生成器、纯函数、Top-K 堆、错误分类。

**流式处理（streaming）**：数据一条一条处理，不把全量放进内存。

**迭代器 / 生成器**：每次 `next` 产出一条；文件对象本身就是逐行迭代器。

**纯函数**：输出只依赖输入、没有副作用；便于单测。

**Top-K 最小堆**：保留当前最大的 K 个，新元素比堆顶大就替换堆顶，复杂度 \(O(N\log K)\)。

**错误分类计数**：每个失败路径有独立计数器与样例，不静默吞掉。

| 对比项 | 全量排序 | `heapq.nlargest` |
|---|---|---|
| 时间复杂度 | \(O(U\log U)\) | \(O(U\log K)\) |
| 额外空间 | \(O(U)\) | \(O(K)\) |
| 适合 | 要完整排名 | 只要前 K |

| 对比项 | `except Exception: pass` | 分类返回错误码 |
|---|---|---|
| 能否审计 | 不能 | 能给出每类数量与样例 |
| 是否掩盖 bug | 会（连代码 bug 一起吞） | 不会（错误类别是白名单） |

> ⚠️ **这里会翻车**：`try: tokens = int(tokens_str) except Exception: ...` —— 捕获 `Exception` 会把 `KeyboardInterrupt` 以外的所有异常吃掉，包括你写错变量名导致的 `NameError`。这里只应捕获 `ValueError`。

*小结：概念都不复杂，难在“每一种脏数据都有去处”。*

---

### 五、举例走一遍

这一节用一份 9 行的脏日志走三遍：正常、脏数据、边界。

**例 1（正常 + 脏数据混合）：9 行输入。**

输入（简化）：

1. `… | user_id=u_42 | tokens=1280 | status=200` → 计入 u_42 +1280
2. 空行 → `empty_lines`
3. `garbage line` → 无 `=` → `malformed_structure`
4. `… | user_id=u_42 | tokens=-5 | status=200` → 负数 → `invalid_values`
5. `… | user_id=u_7 | tokens=abc | status=200` → 非整数 → `invalid_values`
6. `… | user_id=u_7 | tokens=300 | status=200` → 计入 u_7 +300
7. `… | user_id= | tokens=10 | status=200` → 空 user → `malformed_structure`
8. `… | tokens=10 | status=200` → 缺 user → `malformed_structure`
9. `… | user_id=u_9 | tokens=0 | status=200` → 计入 u_9 +0

实测统计：`total_lines=9, valid_lines=3, empty_lines=1, malformed_structure=3, invalid_values=2`，样例 5 条（前 5 个错误）。`top_k_users(2)` = `[('u_42', 1280), ('u_7', 300)]`。

注意第 9 行 `tokens=0` 是合法值（不是负数），会计入用户但加 0——是否要算“有效行”取决于业务，这里算。

**例 2（反例）：用一个大 try 吞掉一切。**

- 同一个 9 行输入，若解析器写成一个 `try` 包住所有字段提取，`invalid_values` 和 `malformed_structure` 混成一个“错误数”。
- ❌ 报告只有“失败 5 行”，无法回答“是文件坏了还是上游格式变了”。
- ✅ 分类后能看出：3 行是缺字段（可能上游改了格式），2 行是数值异常（可能上游类型变化）——排查方向完全不同。

**例 3（边界）：`k=0`、`k > U`、重复调用。**

- `top_k_users(0)` → 返回 `[]`（实测）。
- `k=100`、U=3 → 返回全部 3 个，按分数降序（`nlargest` 自动截断到可用数量）。
- 同一个聚合器再 `process_stream` 一次：`user_totals` 会累加、`stats` 会继续累加——如果要“每次独立”，需要每次新建聚合器或提供 `reset()`。

*小结：正常混合看统计能否对上，反例看“吞错”的代价，边界看 k 与重复调用。*

---

### 六、代码

纯函数解析（验证通过）：

```python
def parse_log_line(line: str):
    stripped = line.strip()
    if not stripped:
        return None, "empty_lines"

    parts = [p.strip() for p in stripped.split("|")]
    if len(parts) < 3:                       # 时间戳 + 至少两个字段
        return None, "malformed_structure"

    kv = {}
    for field in parts[1:]:                  # parts[0] 是时间戳
        if "=" not in field:
            return None, "malformed_structure"
        k, v = field.split("=", 1)           # 只切一次，值里再有 '=' 不受影响
        kv[k.strip()] = v.strip()

    user_id, tokens_str = kv.get("user_id"), kv.get("tokens")
    if not user_id or tokens_str is None:
        return None, "malformed_structure"

    try:
        tokens = int(tokens_str)
    except ValueError:                       # 只捕 ValueError，不要吞所有异常
        return None, "invalid_values"
    if tokens < 0:
        return None, "invalid_values"
    return (user_id, tokens), None
```

逐段说明：

- 先 `strip()` 判空：空行是单独类别。
- `split(“|”)` 后 `len(parts) < 3`：日志至少有“时间戳 + 两个字段”。
- 用 `split(“=”, 1)` 防止值里带 `=` 被切碎。
- `not user_id` 同时挡住空字符串和缺失。
- `int()` 接受前后空格和正负号；`tokens=-5` 解析成功但被 `tokens < 0` 判为非法；`tokens=abc` 由 `ValueError` 捕获。

统计对象与 Top-K：

```python
@dataclass
class ParseStats:
    total_lines: int = 0; valid_lines: int = 0; empty_lines: int = 0
    malformed_structure: int = 0; invalid_values: int = 0
    samples_of_errors: list = field(default_factory=list)

    def record_error(self, category, line_no, raw, max_samples=5):
        setattr(self, category, getattr(self, category) + 1)
        if len(self.samples_of_errors) < max_samples:
            self.samples_of_errors.append((line_no, raw[:200]))

def top_k_users(self, k):
    if k <= 0:
        return []
    return heapq.nlargest(k, self.user_totals.items(), key=lambda x: x[1])
```

读真实文件时的一个补充（文中没写但工程上必须考虑）：文件以 `open(path, “r”, encoding=“utf-8”, errors=“replace”)` 打开，非法 UTF-8 会被替换成 U+FFFD 而不是抛 `UnicodeDecodeError` 炸掉整个任务；截断的最后一行会因缺 `tokens` 进 `malformed_structure`。

*小结：解析要窄捕获，统计要分类，Top-K 用堆。*

---

### 七、面试时怎么答

这一节给一个“流式 + 分类 + 堆”的答法。

> 🎯 **面试落点**：说出“错误类别白名单”“纯函数便于单测”“nlargest 的复杂度”。

**答题骨架，五句话**

1. 流式：接口收 `Iterable[str]`，逐行处理；内存是用户字典 + K 大小堆 + 固定几个错误样例。
2. 解析：纯函数，分三类错误——空行、结构错、数值错，返回 `(值, 错误类别)`。
3. 统计：`defaultdict(int)` 累加 tokens；错误类别各自计数并截断保存样例。
4. Top-K：`heapq.nlargest(k, ...)`，\(O(N + U\log K)\)；`k<=0` 返回空。
5. 健壮：读文件 `errors=“replace”`；只捕获 `ValueError` 而不是 `Exception`。

一分钟口述：

“输入是一个可迭代的行流，不 readlines。每行交给一个纯函数解析：空行归一类；用竖线切，字段数不足、或者字段里没有等号、或者缺 user_id、缺 tokens，归结构错误；tokens 用 int 转，ValueError 或负数归数值错误。没错误的就 user_totals[user_id] 加 tokens。三个计数器都放在一个 stats 对象里，错误样例只留前 5 条并且截断到 200 字符，避免坏行撑爆内存。最后 top_k 用 heapq.nlargest，复杂度是 U 乘 log K，不是全排。读文件时用 errors='replace' 处理非法字节；只要不把所有行读进内存，内存就只跟用户数有关。”

加分项：说“纯函数能对每个畸形样例写单测”；说“只捕获 ValueError 不要捕获 Exception”；说“样例要截断”。

听着不扎实的说法：`try: ... except: pass`；`readlines()` 后循环；把 Top-K 写成 `sorted(...)[:k]` 还说 O(N)。

**追问 1：如果 U 也很大、内存放不下 `user_totals`？**

思路：哈希分桶到磁盘（按 user_id 哈希写 N 个临时文件），每桶独立统计 Top-K，最后归并；或使用近似算法（Count-Min Sketch 先筛候选再精确重算）。

**追问 2：重复上报的同一 `req_id` 怎么去重？**

思路：参考题干的进阶——加一个 `seen_req_ids` 集合（受内存限制），或用布隆过滤器（有误判、可调），或者在日志里加唯一键交给上游保证。

**追问 3：某一行几十 MB 怎么办？**

思路：先说限制（比如超过 64KB 视为坏行并在读取层截断/跳过），再讲 `readline(size)` 的用法。

**追问 4：时间怎么算？**

思路：每行 O(1) 解析 + 字典更新；Top-K \(O(U\log K)\)；总 \(O(N + U\log K)\)，内存 \(O(U + K)\)。

*小结：答好的标志是“错误有去处、内存有上界、复杂度能报出来”。*

---

### 八、常见误区

**误区一：`try/except Exception` 包住解析就等于健壮。**

实际是：它会掩盖代码 bug，也让所有错误失去分类。

**误区二：`tokens=0` 或负数都是错误。**

实际是：0 是合法值；负数才是非法。别把 0 判成 falsy 然后丢掉。

**误区三：Top-K 必须排序。**

实际是：`nlargest` 是 \(O(U\log K)\)，更省时间与空间。

**误区四：先检查 `if “tokens” in line` 就行。**

实际是：可能出现 `tokens=` 空值、`my_tokens=5` 这种子串匹配；应该按字段切后再取键。

*小结：四个误区对应“宽捕获、边界值、复杂度、字符串匹配”。*

---

### 九、知识索引

**所属位置**：Track `手撕·并发与失败路径`；Module `00.06 数据工程基础`（[KA-N-000014](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000014)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`02.2.11 AI 存储与数据系统`（[KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 00.06 数据工程基础 | [KA-N-000014](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000014) | 日志流式解析与数据清洗 |
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | 大文件与流式 I/O |
| 01.1.14 AI 应用评测 | [KA-N-000037](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000037) | 统计口径与可审计性 |

**相邻节点**：`01.1.17 AI 应用后端`（[KA-N-000040](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000040)）；`00.15 数值计算`（[KA-N-000023](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000023)）。

**相关题**：`CONC-004` 可断点续跑的流式迭代器；`CONC-010` 批量推理引擎的退避与死信；[`COD-007`](<../COD/COD-007_含不可靠标注员的噪声标签分类器.md>) 噪声标注的 EM 估计。
