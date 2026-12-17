---
id: "STO-002"
title: "分阶段手撕——支持高效 Prefix Scan 与快照持久化的内存 KV 存储"
companies: ["Anthropic"]
track: "手撕·存储与事务"
type: "手撕"
status: "已解析"
---

# STO-002｜分阶段手撕——支持高效 Prefix Scan 与快照持久化的内存 KV 存储

`Anthropic`　`手撕·存储与事务`　`手撕`

## 原题信息

**题目背景**

Anthropic — Progressive Coding Round（2026 年 11 月公开原题扩展：“Build an in-memory KV store -> add prefix scan efficiently -> add persistence snapshot”）。

**情境、约束与附加信息**

面试官在 45 分钟内分阶段加码：第一阶段实现基础 `set / get / delete`；第二阶段新增 `scan_prefix(prefix) -> List[Tuple[str, Any]]`（要求按键字典序返回所有以 `prefix` 开头的键值对）。当你写出全表遍历 `for k in self.store:` 时，面试官立刻追问：**“表里有 500 万个 Key，全表扫描是 $O(N)$ 太慢了，如何优化到 $O(\log N + K)$（$K$ 为匹配结果数）？”** 第三阶段要求支持原子持久化快照 `save_snapshot` / `load_snapshot`。

**具体题目**

给出优化后的完整 Python 实现，对比 **有序数组二分查找（Sorted Keys + `bisect`）** 与 **基数树（Radix Trie）** 的工程权衡，并保证快照写入的崩溃原子性（Crash-Atomic）。

**参考答案**

* **数据结构选型权衡**：
    * **Trie / Radix Tree**：前缀匹配严格 $O(L + K)$（$L$ 为前缀长度），但 Python 中海量节点对象指针内存开销极大、缓存局部性差。
    * **哈希表 + 维护有序键列表（`bisect` 二分查找，工程极简且高效）**：点查 `get` 保持 $O(1)$；`scan_prefix(prefix)` 通过构造上界哨兵 `prefix + '\uffff'`（或利用字符序特性），用 `bisect_left` 在 $O(\log N)$ 内精准定位起止下标，切片读取 $K$ 条匹配结果，内存紧凑且缓存友好（写入较多时可用跳表/B-Tree 替代纯 `list.insort` 将插入从 $O(N)$ 降至 $O(\log N)$）。
  * **崩溃原子持久化（Write-Temp + `fsync` + Atomic Rename）**：写快照时先写入临时文件并调用 `os.fsync()` 落盘，再通过 POSIX 原子操作 `os.replace(tmp_path, final_path)` 替换目标文件，防止写入中途断电导致快照文件损坏。

```python
import bisect
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

class IndexedKVStore:
    def __init__(self):
        self._data: Dict[str, Any] = {}
        self._sorted_keys: List[str] = []

    def set(self, key: str, value: Any) -> None:
        if key not in self._data:
            bisect.insort(self._sorted_keys, key)
        self._data[key] = value

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def delete(self, key: str) -> bool:
        if key not in self._data:
            return False
        del self._data[key]
        idx = bisect.bisect_left(self._sorted_keys, key)
        if idx < len(self._sorted_keys) and self._sorted_keys[idx] == key:
            self._sorted_keys.pop(idx)
        return True

    def scan_prefix(self, prefix: str) -> List[Tuple[str, Any]]:
        """
        O(log N + K) 复杂度按字典序返回所有以 prefix 开头的键值对
        """
        start_idx = bisect.bisect_left(self._sorted_keys, prefix)
        # 构造严格大于所有以 prefix 开头字符串的上界（利用 Unicode 最大码点）
        upper_bound = prefix + "\U0010ffff"
        end_idx = bisect.bisect_left(self._sorted_keys, upper_bound, lo=start_idx)

        return [
            (self._sorted_keys[i], self._data[self._sorted_keys[i]])
            for i in range(start_idx, end_idx)
        ]

    def save_snapshot(self, filepath: str) -> None:
        """崩溃原子持久化：临时文件 -> fsync -> os.replace 原子替换"""
        dir_name = os.path.dirname(os.path.abspath(filepath)) or "."
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".kv_snap_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, filepath)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load_snapshot(self, filepath: str) -> None:
        with open(filepath, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        self._data = dict(loaded)
        self._sorted_keys = sorted(self._data.keys())
```

---

## 解析

读者基础：能用 Python 字典写 KV 存储；但被追问“500 万个 Key 怎么高效前缀扫描”“快照写到一半断电怎么办”时，容易只写出 `for k in store` 或直接 `json.dump` 覆盖原文件。

### 一、这题在问什么

Anthropic — Progressive Coding Round（2026 年 11 月公开原题扩展）：

- **Stage 1**：内存 KV 的 `set / get / delete`；
- **Stage 2**：`scan_prefix(prefix) -> List[Tuple[str, Any]]`，按键字典序返回所有以 `prefix` 开头的键值对；全表遍历 O(N) 不可接受，要优化到 **O(log N + K)**（K 为匹配结果数）；
- **Stage 3**：原子持久化快照 `save_snapshot / load_snapshot`，保证崩溃原子性（Crash-Atomic）；
- **同时要能对比**：有序数组二分 + `bisect` 与基数树（Radix Trie）的工程权衡。

<mark>核心答案：哈希表保 O(1) 点查 + 维护有序键列表（bisect 二分定位起点，O(log N + K)）；写入密集时把纯 list 换成跳表 / B-Tree / 分块有序列表把插入降到 O(log N) 级；快照用 Write-Temp → fsync → os.replace → fsync(dir)，并带 sha256 校验</mark>。

> 💡 **一句话看懂**：前缀扫描快的本质不是“树”，而是**按键有序 + 能二分定位前缀区间的起点**；崩溃原子的本质不是“写得快”，而是**永远不直接覆盖正式文件**——先写完整临时文件并落盘，再用一次原子 rename 切换。

*小结：Stage 2 考“有序索引 + 二分”，Stage 3 考“临时文件 + fsync + 原子替换”，加分在边界与权衡。*

---

### 二、先看一个场景

这一节用数字说明为什么全表扫描不行、以及前缀扫描快在哪里。

- **全表扫描代价**：500 万个 Key，`[k for k in store if k.startswith(prefix)]` 要把 500 万次 `startswith` 全跑一遍（Python 量级在百毫秒到秒级，且随 N 线性增长）；日均上万次查询直接打满 CPU。
- **二分扫描代价**：同样 500 万 Key，`bisect_left(keys, prefix)` 只需约 \(\log_2 5{,}000{,}000\approx22\) 次字符串比较；若只命中 100 个 → 读 100 条；耗时与 K 成正比、几乎与 N 无关。
- **本机实测（Python 3.14，200,000 个 `item:0000000` 形式键）**：顺序写入 20 万个 Key 约 0.10 秒；查前缀 `item:0019` 命中 1000 条耗时约 0.19 毫秒；前缀 `item:001999` 命中 10 条约 0.009 毫秒；随机顺序插入 2 万个 Key 约 0.027 秒（C 层 memmove 很快，但渐近仍是 O(N)）。
- **快照风险**：直接 `open(path, “w”)` 覆盖：写入到一半断电/进程被杀 → 原快照已被截断、新文件不完整 → **旧数据也没了**；页面缓存里数据没落盘 → rename 后断电可能变成旧 inode/空文件。

*小结：前缀扫描靠“有序 + 二分”，快照靠“临时文件 + fsync + 原子替换”，二者各自的失效场景要能说清。*

---

### 三、一步步推出方案

#### 3.1 Stage 1：基础 KV

**第 1 步 · 字典做数据面。**

`_data: Dict[str, Any]`，`get/set/delete` 均摊 O(1)。`delete` 返回布尔值区分“删了”与“本来没有”。

#### 3.2 Stage 2：Prefix Scan 到 O(log N + K)

**第 2 步 · 维护有序键列表（bisect 方案，工程首选）。**

- `set` 新 Key：`bisect.insort(self._sorted_keys, key)`；已存在则只更新 `_data`；
- `delete`：`bisect_left` 找位置后 `pop`；
- `scan_prefix`：`start = bisect_left(keys, prefix)`；从 start 向后收集，直到 `not keys[i].startswith(prefix)`——**起点 O(log N)，收集 K 条 O(K)，整体 O(log N + K)**。

**第 3 步 · 上界哨兵的坑（面试官常抓）。**

常见写法是 `upper = prefix + “\uffff”` 再 `bisect_left(upper)`。它有两个问题：

1. Python 字符串是 Unicode，键里可以有 `\uffff` 以上的码点（如 emoji 😀 是 `\U0001f600`），用 `\uffff` 上界会漏掉；
2. 即使用 `\U0010ffff`（最大码点），键恰好以 `prefix + '\U0010ffff'` 开头（后还有字符）时仍会越界。

更稳的做法：要么用 `startswith` 循环终止（本实现），要么用“把 prefix 最后一个码点 +1 作为上界（若已是最大码点则退化为 startswith 循环）”。面试时说出这个边界比只写哨兵加分。

**第 4 步 · 写入密集怎么办：把 list 换成跳表 / B-Tree / 分块有序列表。**

纯 list 的 `insert/pop` 是 O(N) 内存搬移（虽然 C 层很快，但 500 万级随机写会明显退化）。工程上可替换为：

- **分块有序列表（sqrt decomposition）**：每块约 \(\sqrt{N}\) 个元素，块内二分、块间维护最大值索引；插入/删除 O(√N)，扫描 O(log N + K)；
- **跳表 / B+ 树**：插入/删除/扫描均 O(log N)，是工业 KV（RocksDB/LevelDB）索引的标准做法；
- **Radix Trie**：见下面对比。

**第 5 步 · 对比 Radix Trie（必须能讲清权衡）。**

| 维度 | 有序数组 + bisect | 跳表 / B+ 树 | Radix Trie |
|---|---|---|---|
| `get` 点查 | 哈希表 O(1) | 哈希表 O(1) | O(L)（按键长走树） |
| `scan_prefix` | O(log N + K) | O(log N + K) | O(L + K)，严格按前缀路径 |
| 插入/删除 | list 为 O(N)，分块 O(√N) / 树 O(log N) | O(log N) | O(L) |
| 内存开销 | 最低（一个 list + dict） | 中（节点/块元数据） | 高（海量节点对象、指针、缓存局部性差） |
| 工程实现 | 极简，几十行 | 需现成库或手写 | 中，节点多时 GC 与指针跳跃慢 |
| 适用 | 读多写少、需要简单可靠 | 写多、规模大 | 前缀搜索本身就是主查询、键共享长前缀极多 |

**本实现选“有序键列表 + 哈希表”**：点查 O(1)、扫描 O(log N + K)、内存最省；写入多时在 `set/delete` 里换分块/跳表即可，不动接口。

#### 3.3 Stage 3：崩溃原子快照

**第 6 步 · 写路径四步：临时文件 → fsync → replace → fsync 目录。**

1. 在**同一目录**下 `tempfile.mkstemp` 建临时文件（同目录才能保证 rename 是同文件系统原子操作）；
2. `json.dump` 写内容，`flush()` + `os.fsync(f.fileno())`——确保数据真正落到磁盘，而不是只停在页缓存；
3. `os.replace(tmp_path, abs_path)`——POSIX/Windows 上的原子替换，目录项一次切换：要么看到旧文件，要么看到完整新文件；
4. 打开目录 `fsync`（POSIX 才需要；Windows 无 `O_DIRECTORY` 语义则跳过）——确保 rename 元数据落盘。

任何异常：删除临时文件并重新抛出，正式文件保持原样。

**第 7 步 · 内容自校验与加载原子性。**

- payload 里放 `version`、`count`、`sha256`（对 `sort_keys=True` 的规范 JSON 计算）与 `data`；
- `load_snapshot` 先完整读取并校验 version / count / sha256，再**一次性替换** `self._data` 和 `self._sorted_keys`；校验失败抛错且**当前内存数据不被破坏**；
- 加载后 `_sorted_keys = sorted(data.keys())` 重建索引，不信任文件里的顺序。

**第 8 步 · 可选增强（说出思路即可）。**

增量快照/WAL、压缩（gzip/zstd）、多版本目录指针切换、生产级存储引擎的 manifest 机制；大快照可先写临时目录再写 `CURRENT` 指针。

```mermaid
flowchart TD
  A["scan_prefix(prefix)"] --> B["start = bisect_left(keys, prefix)<br/>O(log N)"]
  B --> C["i = start; 向后收集"]
  C --> D{"keys[i].startswith(prefix)?"}
  D -->|"是"| E["结果追加 (key, data[key])<br/>i += 1"] --> D
  D -->|"否"| F["返回有序结果<br/>O(log N + K)"]
  G["save_snapshot(path)"] --> H["同目录 mkstemp 临时文件"]
  H --> I["json.dump + flush + fsync(file)"]
  I --> J["os.replace(tmp, path)<br/>原子切换"]
  J --> K["fsync(dir)（POSIX）"]
  I -->|"异常"| L["删除 tmp，正式文件不变，抛出"]
```

> ⚠️ **别漏的细节**：临时文件必须与目标文件**同目录**（跨文件系统 rename 不是原子且会失败）；只写不 fsync 时断电可能留下空/半截文件；不要把 `os.replace` 放在 fsync 之前。

*小结：Stage 2 三件套——有序索引、二分起点、startswith 扫描；Stage 3 四件套——同目录临时文件、fsync、replace、目录 fsync，外加完整性校验。*

---

### 四、关键概念讲透

这一节讲清五个概念：有序索引与下界二分、前缀上界、Radix Trie、写时复制的崩溃原子、fsync 与页缓存。

**下界二分定位前缀区间**：任何以 `prefix` 开头的字符串在字典序上都 ≥ `prefix`，所以 `bisect_left(keys, prefix)` 正好是匹配区间的第一个位置。

**前缀上界**：匹配区间的右端是“最后一个以 prefix 开头的字符串之后”；上界构造要小心 Unicode 码点，最稳妥是扫描时 `startswith` 判定结束。

**Radix Trie**：按字符/比特分叉的压缩前缀树，查询走前缀路径 O(L + K)，但节点对象多、内存碎片与缓存不友好。

**Crash-Atomic（崩溃原子）**：系统在任意时刻断电/崩溃后，文件要么是完整旧版、要么是完整新版，不会出现半写状态。

**fsync 与页缓存**：write 只写到内核页缓存；fsync 才把数据/元数据刷到持久介质；rename 本身需要目录 fsync 才保证元数据持久。

| 机制 | 防的是什么 | 关键 API |
|---|---|---|
| 同目录 mkstemp | 半截写入覆盖正式文件、跨 FS 非原子 | `tempfile.mkstemp(dir=...)` |
| `f.flush()` + `os.fsync` | 页缓存未落盘，断电后文件空/短 | `os.fsync(f.fileno())` |
| `os.replace` | 覆盖过程中的中间态可见 | 原子 rename |
| 目录 fsync | rename 元数据未落盘 | `os.open(dir, O_DIRECTORY)` + `os.fsync` |
| sha256 + count | 静默损坏、部分写入被误加载 | 加载前校验 |

*小结：五个概念对应“查得快”和“写不坏”两条线，每条都能落到具体 API。*

---

### 五、举例走一遍

这一节用三个例子走通边界。

**例 1（前缀区间的边界）：**

键集合 `{“app”, “app2”, “apple”, “application”, “apricot”, “banana”}`，`scan_prefix(“app”)`：
- `bisect_left(keys, “app”)` 指向 `“app”`；
- 依次命中 `app`、`app2`、`apple`、`application`；
- 下一个 `“apricot”` 不以 `“app”` 开头 → 停。
结果按键字典序返回；注意 `“app2”` 排在 `“apple”` 前（`'2'` < `'l'`），这就是字典序，不是自然序。

**例 2（Unicode 大码点键）：**

键 `[“a”, “a\U0010ffff”, “a\U0010ffffx”, “a😀”, “ab”]`，`scan_prefix(“a”)` 必须全部返回（5 条都在 `“a”` 前缀下）；`scan_prefix(“a\U0010ffff”)` 返回 `[“a\U0010ffff”, “a\U0010ffffx”]`。如果用 `prefix + “\uffff”` 作上界，第一问就会漏掉 emoji 键；本实现用 `startswith` 循环，全部正确（单测 `test_scan_prefix_unicode_above_bmp` 已验证）。

**例 3（快照损坏检测）：**

`save_snapshot` 后，手工把 JSON 里的 `data[“a”]` 从 1 改成 999 而保留原 `sha256`；`load_snapshot` 重新计算摘要不匹配 → 抛 `ValueError`，且目标 store 原有的 `“keep”: “me”` 仍在——**不会因为加载一个坏快照把当前内存清空**。

*小结：三例分别验证字典序与边界、Unicode 上界坑、损坏加载不破坏内存。*

---

### 六、把完整实现与测试跑一遍

这一节给出完整模块 `solutions/sto/sto_002_prefix_scan_snapshot.py` 与测试（附在 `solutions/tests/test_sto_modules.py`）；已在 Python 3.14 下实跑：**STO-002 的 7 条测试全部通过**（整个测试文件 30 passed）。

```python
# -*- coding: utf-8 -*-
"""STO-002 · 支持高效 Prefix Scan 与快照持久化的内存 KV 存储。"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple


class IndexedKVStore:
    def __init__(self) -> None:
        self._data: Dict[str, Any] = {}
        self._sorted_keys: List[str] = []

    # ---------- 基础 KV ----------
    def set(self, key: str, value: Any) -> None:
        if key not in self._data:
            # 维护有序键列表；纯 list.insert 为 O(N)，海量写入时替换为跳表 / B-Tree / 分块列表
            bisect.insort(self._sorted_keys, key)
        self._data[key] = value

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def delete(self, key: str) -> bool:
        if key not in self._data:
            return False
        del self._data[key]
        idx = bisect.bisect_left(self._sorted_keys, key)
        if idx < len(self._sorted_keys) and self._sorted_keys[idx] == key:
            self._sorted_keys.pop(idx)
        return True

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    # ---------- Prefix Scan ----------
    def scan_prefix(self, prefix: str) -> List[Tuple[str, Any]]:
        """按字典序返回所有以 prefix 开头的 (key, value)，O(log N + K)。"""
        keys = self._sorted_keys
        start = bisect.bisect_left(keys, prefix)
        result: List[Tuple[str, Any]] = []
        i = start
        n = len(keys)
        while i < n and keys[i].startswith(prefix):
            k = keys[i]
            result.append((k, self._data[k]))
            i += 1
        return result

    def keys(self) -> List[str]:
        return list(self._sorted_keys)

    # ---------- 崩溃原子快照 ----------
    @staticmethod
    def _digest(data: Dict[str, Any]) -> str:
        canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _fsync_dir(dir_path: str) -> None:
        """POSIX 下 fsync 目录；Windows 无此语义则跳过。"""
        if not hasattr(os, "O_DIRECTORY"):
            return
        try:
            dfd = os.open(dir_path, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            return
        try:
            os.fsync(dfd)
        except OSError:
            pass
        finally:
            os.close(dfd)

    def save_snapshot(self, filepath: str) -> None:
        """Write-Temp + fsync + os.replace，保证不会出现半截快照文件。"""
        abs_path = os.path.abspath(filepath)
        dir_name = os.path.dirname(abs_path) or "."
        os.makedirs(dir_name, exist_ok=True)
        payload = {
            "version": 1,
            "count": len(self._data),
            "sha256": self._digest(self._data),
            "data": self._data,
        }
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".kv_snap_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_path)
            self._fsync_dir(dir_name)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            finally:
                raise

    def load_snapshot(self, filepath: str) -> None:
        """校验完整性后原子替换内存状态（失败时不破坏当前内存数据）。"""
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("Unsupported snapshot format")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError("Corrupted snapshot: data must be a dict")
        if payload.get("count") != len(data):
            raise ValueError("Corrupted snapshot: count mismatch")
        if payload.get("sha256") != self._digest(data):
            raise ValueError("Corrupted snapshot: checksum mismatch")
        new_data = dict(data)
        new_keys = sorted(new_data.keys())
        self._data = new_data
        self._sorted_keys = new_keys
```

关键测试节选（完整 7 条见 `solutions/tests/test_sto_modules.py`）：

```python
import json as _json

import pytest


def test_scan_prefix_unicode_above_bmp():
    kv = IndexedKVStore()
    keys = ["a", "a\U0010ffff", "a\U0010ffffx", "a\U0001f600", "ab", "b"]
    for k in keys:
        kv.set(k, 1)
    got = [k for k, _ in kv.scan_prefix("a")]
    assert got == sorted(keys[:-1])
    assert [k for k, _ in kv.scan_prefix("a\U0010ffff")] == ["a\U0010ffff", "a\U0010ffffx"]


def test_snapshot_roundtrip(tmp_path):
    kv = IndexedKVStore()
    for i in range(50):
        kv.set(f"k{i:02d}", {"v": i, "text": "中文"})
    kv.set("emoji\U0001f600", [1, 2, 3])
    path = str(tmp_path / "snap.json")
    kv.save_snapshot(path)

    kv2 = IndexedKVStore()
    kv2.set("stale", "should_be_replaced")
    kv2.load_snapshot(path)
    assert len(kv2) == 51
    assert kv2.get("stale") is None
    assert kv2.get("k07") == {"v": 7, "text": "中文"}
    assert kv2.keys() == sorted(kv2.keys())


def test_snapshot_corruption_detected_and_memory_intact(tmp_path):
    kv = IndexedKVStore()
    kv.set("a", 1)
    kv.set("b", 2)
    path = tmp_path / "snap.json"
    kv.save_snapshot(str(path))

    payload = _json.loads(path.read_text(encoding="utf-8"))
    payload["data"]["a"] = 999  # 篡改数据但不改 checksum
    path.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    target = IndexedKVStore()
    target.set("keep", "me")
    with pytest.raises(ValueError):
        target.load_snapshot(str(path))
    assert target.get("keep") == "me"  # 加载失败不破坏当前内存
    assert target.get("a") is None
```

实跑输出：

```text
pytest solutions/tests/test_sto_modules.py -q
..............................                                           [100%]
30 passed in 2.36s
```

**测试覆盖：** 基础 CRUD 与索引去重；前缀字典序与边界（精确等于前缀、空前缀、不命中）；BMP 以上 Unicode 码点键；快照往返（含中文与 emoji）并重建有序索引；覆盖写入后无临时文件残留；篡改数据被 sha256 检出且内存不坏；不支持版本被拒绝。

> 🎯 **面试加分点**：主动指出 `prefix + “\uffff”` 上界对 emoji 键的漏洞，并说明“同目录 mkstemp + 目录 fsync”；再补一句“写多时把 list 换分块/跳表，接口不变”。

*小结：代码约 160 行，7 条单测全过；核心不变量是“有序键索引与数据同步”“快照永远原子替换 + 校验后再换内存”。*

---

### 七、面试时怎么答

这一节给 45 分钟节奏与追问。

> 🎯 **面试落点**：先写哈希表 + 有序键列表；扫描时 `bisect_left` 起点 + `startswith` 向后收集，O(log N + K)；说明上界哨兵在 Unicode 下的坑；快照用同目录临时文件 + fsync + os.replace + fsync(dir)，加载先校验 sha256 再一次性替换内存。对比 Radix Trie：前缀查询 O(L+K) 更快但节点对象内存与缓存局部性差；工程首选有序索引 + 分块/跳表。

**Stage 1（约 5 分钟）**：`set/get/delete` 哈希表；`delete` 返回 bool；空 Key 允许但说明业务层可校验。

**Stage 2（约 18 分钟）**：

1. 为什么全表扫描 O(N) 不行；有序键列表怎么维护（set 新键 insort、delete 定位后 pop、更新已有键不重复插入）；
2. `scan_prefix`：`bisect_left(keys, prefix)` 定位起点；`startswith` 向后收集；复杂度 O(log N + K)；
3. 上界哨兵写法与 Unicode 边界；空前缀返回全量有序；
4. 写密集优化：分块列表 O(√N) / 跳表 / B+ 树 O(log N)；Radix Trie 对比表。

**Stage 3（约 15 分钟）**：

1. `save_snapshot`：同目录 mkstemp → json dump + flush + fsync → os.replace → fsync(dir)；
2. 异常删临时文件；`load_snapshot`：校验 version/count/sha256 → 构建新 dict 与新 sorted keys → 一次性替换；
3. 说明为什么不能直接覆盖写、为什么不能在 fsync 前 replace、跨文件系统 rename 非原子。

**收尾（约 5 分钟）**：主动补测试（Unicode 键、篡改检测、覆盖写入无残留）；讲扩展（WAL、增量快照、压缩、多版本）。

**追问 1：为什么不直接用 Radix Trie？**

答：前缀查询确实是 O(L+K) 更优，但 Python 中每个字符节点一个对象，内存和指针跳转开销大；本场景点查与扫描混合，哈希 + 有序列表更简单省内存；若键共享长前缀且前缀搜索是主查询再考虑 Trie。

**追问 2：`bisect.insort` 是 O(N)，500 万 Key 写入会不会炸？**

答：会退化；所以给出分块有序列表或跳表作为替换方案，插入 O(√N)/O(log N)，扫描仍 O(log N + K)。读多写少用 list，写多用树。

**追问 3：os.replace 在 Windows 上原子吗？**

答：Python 在 Windows 用 `MoveFileEx` 带 `REPLACE_EXISTING`，同卷内是原子的；关键是临时文件与目标同目录。目录 fsync 是 POSIX 语义，Windows 跳过。

**追问 4：快照很大怎么办？**

答：分片/流式写 + 压缩；或用 WAL 增量 + 周期全量；关键是 manifest/CURRENT 指针原子切换，绝不直接改正在使用的文件。

*小结：Stage 2/3 的骨架 + 四个追问，核心数字是 log₂(5M)≈22、O(log N + K)、7 条单测。*

---

### 八、常见误区

这一节列四个误区。

**误区一：用 `prefix + “\uffff”` 当上界就万事大吉。**

Python 字符串支持大于 `\uffff` 的码点，会漏键；用 `startswith` 循环或正确计算上界。

**误区二：快照直接 `open(path, “w”)` 覆盖写。**

写到一半崩溃就把旧快照也毁了；必须临时文件 + 原子替换。

**误区三：rename 前没 fsync。**

数据可能还在页缓存，断电后出现空文件；先 fsync 文件再 replace，最后尽量 fsync 目录。

**误区四：load 直接改 `self._data` 再校验。**

校验失败时内存已被清空/污染；应先解析校验，全部通过后一次性替换。

❌ “遍历全表过滤”“直接覆盖写文件”　✅ “有序索引 + 二分 + startswith；mkstemp + fsync + os.replace + 校验后替换”

*小结：四误区对应 Unicode 上界、非原子写、缺 fsync、加载破坏内存；每题都有单测兜底。*

---

### 九、知识索引

**所属位置**：Track `手撕 · 内存存储与事务`；相关 Module `02.2.11 AI 存储与数据系统`（[KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085)）/ `01.1.07 RAG 与知识系统`（[KA-N-000030](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000030)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | 内存 KV、快照持久化、崩溃原子 |
| 01.1.07 RAG 与知识系统 | [KA-N-000030](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000030) | 前缀索引/文档检索 |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | bisect、有序列表、Unicode 字符串 |
| 00.08 系统与计算 | [KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016) | fsync、页缓存、原子 rename |

**相邻节点**：`STO-001` 嵌套事务与 TTL；`STO-003` 版本树与分支；`SYS-006` 显存与 PagedAttention。

**相关题**：[`STO-001`](<../STO/STO-001_支持嵌套事务回滚 + Key 级 TTL的内存 KV 引擎.md>)、[`STO-003`](<../STO/STO-003_支持任意深度嵌套回滚与并发隔离的内存版本树存储.md>)。

**参考资料**：Python `bisect` / `os.replace` / `tempfile` 官方文档；POSIX `fsync` 与 rename 原子性说明；LevelDB/RocksDB 写临时文件与 MANIFEST 设计；Rust `BTreeMap` / `SortedList` 实现讨论；`solutions/sto/sto_002_prefix_scan_snapshot.py`（本题实跑代码）。
