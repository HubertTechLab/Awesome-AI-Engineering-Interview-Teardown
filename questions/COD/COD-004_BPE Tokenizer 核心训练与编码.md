---
id: "COD-004"
title: "手撕 BPE（Byte-Pair Encoding）Tokenizer 核心训练与编码"
companies: ["阿里巴巴", "字节跳动", "月之暗面"]
track: "手撕·算法与实现"
type: "手撕"
status: "已解析"
---

# COD-004｜手撕 BPE（Byte-Pair Encoding）Tokenizer 核心训练与编码

`阿里巴巴`　`字节跳动`　`月之暗面`　`手撕·算法与实现`　`手撕`

## 原题信息

**题目背景**

字节跳动 / 阿里通义 / 月之暗面大模型基础岗一面、二面。

**情境、约束与附加信息**

纯 Python 实现字节级（Byte-level）BPE 分词器的 `train` 和 `encode` 方法。面试官会设一个经典陷阱：**在 `encode` 阶段，很多候选人会写出“从左到右贪心匹配最长 Token”或者“按字典序遍历合并”，这都是错的！**

**具体题目**

实现 `SimpleBPETokenizer` 的 `train(text, vocab_size)` 与 `encode(text)`，并解释为什么 `encode` 时必须严格按照训练阶段学到的 **Merge Rank（合并优先级顺序）** 逐步合并。

**参考答案**

* **核心陷阱解析**：BPE 训练是一个有序的贪心合并过程（先合并全局最高频的 pair，赋予较小的 `merge_rank`）。在推理 `encode` 时，对于当前字节序列中所有相邻的 pair，**必须每次找出 `merge_rank` 最小（即训练时最早被合并）的那个 pair 进行合并**，循环直到序列中不再存在可合并的 pair。如果改用“从左到右贪心”，会破坏训练和推理的 Token 切分一致性，导致输入分布严重偏移。

```python
from collections import Counter
from typing import Dict, List, Tuple

class SimpleBPETokenizer:
    def __init__(self):
        # (token_a, token_b) -> new_token_id
        # Python 3.7+ 字典保序，且 new_token_id 严格递增，天然等价于 merge_rank
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _get_pair_stats(ids: List[int]) -> Counter:
        counts = Counter()
        for pair in zip(ids, ids[1:]):
            counts[pair] += 1
        return counts

    @staticmethod
    def _merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        merged = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str, vocab_size: int):
        assert vocab_size >= 256, "vocab_size must be at least 256 for byte-level BPE"
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        for i in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            # 找出当前出现频率最高的相邻 token 对
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            # 关键：必须选在 merges 表中 rank 最小（new_id 最小）的 pair！
            best_pair = min(
                stats,
                key=lambda p: self.merges.get(p, float("inf"))
            )
            if best_pair not in self.merges:
                break  # 当前序列中已无任何可合并的 pair
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")
```
  * **加分补充**：工业级实现（如 `tiktoken` / GPT-4）在 BPE 之前还会先用正则表达式（Pre-tokenization）切分单词/标点/数字，防止跨词边界合并（例如避免把 `dog.` 和 `dog!` 合并出大量冗余词表）。

---

## 解析

读者基础：用过 tokenizer，知道 BPE 是“合并高频字节对”，没自己实现过 train/encode，更没细想 encoder 阶段合并顺序的问题。

### 一、这题在问什么

用纯 Python 实现字节级（Byte-level）BPE 分词器的 `train(text, vocab_size)` 和 `encode(text)`。

面试官埋了一个经典陷阱：**encode 阶段很多人会写成“从左到右贪心匹配最长 token”或者“按字典序遍历合并”——这都是错的。**

正确做法是：训练时每次合并全局最高频的相邻字节对，给它一个**合并优先级（merge rank）**；encode 时也必须严格按这个 rank 从小到大逐步合并，直到没有可合并的对。

它真正想问的是：<mark>tokenizer 的训练与推理必须是同一套确定性切分规则</mark>，否则模型输入分布就变了。

> 💡 **一句话看懂**：BPE 训练时“谁先合并”就定了“以后遇到时谁先合并”；encode 不是找最长，而是按当年的先后顺序重演一遍。

这题考两件事：`train` 的贪心逻辑与 `encode` 的“按 rank 而不是按长度”。

*小结：train 学顺序，encode 用顺序；两个阶段不一致，tokenizer 就白训了。*

---

### 二、先看一个场景

这一节用一个小例子让你看到“按长度贪心”会怎样切出完全不同的 token。

假设训练时 BPE 学出了两次合并：

- 第 1 次（rank 0）：`(“l”, “o”) -> “lo”`
- 第 2 次（rank 1）：`(“lo”, “w”) -> “low”`

现在 encode 单词 “slow”。

按 **rank** 重演：
1. 初始 `[s, l, o, w]`。
2. 有可合并对 `(l, o)`（rank 0），合并 → `[s, lo, w]`。
3. 现在有 `(lo, w)`（rank 1），合并 → `[s, low]`。
4. 结束，输出 `[s, low]`。

按“从左到右贪心最长匹配”（假设词表有 low、s）：
- 从 s 开始：最长是 “s”（词表里没有 “sl”）；然后从 l 开始：最长是 “low”。
- 也得到 `[s, low]`。这个例子碰巧一致。

但一旦两个可合并的 pair **有重叠**，规则不同结果就分叉。例如序列 `[a, b, c]`，若训练先合并 `(b, c)` 得 `256`、后合并 `(a, b)` 得 `257`：按训练顺序应先合 `(b, c)` 得 `[a, 256]`；可要是按元组字典序取最小，`(a, b)` 因为 `a < b` 会先被合掉，得到 `[257, c]`。两者切出来完全不同。

**结论**：训练的顺序决定了切分，encode 必须复现同一个顺序，不能换规则。

---

### 三、一步步推出方案

这一节从“最初始的字节序列”推到完整的 train/encode。

**第 1 步 · 现在怎么做：按字节切分文本。**

`ids = list(text.encode(“utf-8”))`，每个字节是 0–255 的一个整数，词表初始就是 256 个字节。

哪里会出问题：文本长，且每个字符被拆成 1–4 个字节，序列很长。

所以要加：迭代合并最频繁的相邻对。

---

**第 2 步 · 现在怎么做：train——每一步统计所有相邻对频次，取最高频合并。**

`stats = Counter(zip(ids, ids[1:]))`；`best_pair = max(stats, key=stats.get)`；新 token id 是 `256 + i`；把 `best_pair` 在序列里全部替换为新 id，并记录 `merges[tuple(pair)] = new_id`。

哪里会出问题：`max` 在有并列时会依赖遍历顺序，结果可能不稳定。

所以要加：明确决策规则——并列时按字典序或首次出现顺序。工业实现里要保证**确定性**（相同语料相同 vocab_size 得到相同 tokenizer），否则复现性无从谈起。

---

**第 3 步 · 现在怎么做：encode 必须还原同一套合并顺序。**

关键点：**不能“贪心最长匹配”**，也不能“按 id 顺序合并”。必须每次在序列中找到所有可合并的 pair 里，取 `merges` 表中 rank 最小（new_id 最小）的那个，合并它，然后再看序列。

为什么？因为训练时的合并是有先后依赖的：rank 1 的 `(lo, w)` 只有在 rank 0 的 `(l, o)` 合并完成之后才可能出现。encode 时要重现这个链条。

实现上：`best_pair = min(stats, key=lambda p: self.merges.get(p, inf))`，若 `best_pair not in self.merges` 就停。

---

**第 4 步 · 现在怎么做：处理边界。**

哪里会出问题：若某个 pair 不在 merges 里，`min` 会把它当 inf 排在最后；但如果所有 pair 都不在 merges 里，就该停。另外如果词表里字节的块不含完整 UTF-8 序列，decode 时需要用 `errors=“replace”`。

所以要加：停条件判断与 decode 兜底。

```mermaid
flowchart LR
  subgraph train
    T1[text → UTF-8 字节 ids] --> T2[统计相邻 pair 频次]
    T2 --> T3[取最高频 pair<br/>分配 new_id = 256+i]
    T3 --> T4[全序列替换为该 id<br/>记录 merges[pair]=new_id]
    T4 -->|重复 vocab_size-256 次| T2
  end
  subgraph encode
    E1[text → UTF-8 字节 ids] --> E2[统计当前所有可合并 pair]
    E2 --> E3[选 merges rank 最小者<br/>（不是最长、不是字典序）]
    E3 --> E4[合并并 continue]
    E4 -->|无可合并 pair| E5[输出 token ids]
  end
```

*小结：train 用“频次最高”决定顺序，encode 用“顺序最靠前”决定合并。*

---

### 四、关键概念讲透

这一节把 BPE 的几组核心概念讲清，并给两组对比。

**BPE（Byte-Pair Encoding）** 是把文本反复合并最高频相邻单元，逐步建立子词词表的方法。

**字节级 BPE（Byte-level）** 以字节（0–255）作为初始符号，因此不会出现 OOV，任何 UTF-8 文本都能编码。

**Merge Rank** 是某个 pair 在训练中被合并的先后序号；先合并的 rank 更小（在这里等价于 new_id 更小）。

**Pair 统计** 是统计序列里所有相邻二元组出现的次数。

**Pre-tokenization** 是 BPE 之前用正则先切词/标点/数字，防止跨词边界合并（工业实现如 GPT-4 / tiktoken 会做）。

**确定性** 是相同训练语料与词表大小必得相同词表与相同切分。

| 对比项 | 贪心最长匹配 | 按 Merge Rank |
|---|---|---|
| 依据 | 词表里最长子串 | 训练时的合并先后 |
| 与训练一致性 | 不保证 | 一致 |
| 是否可能切出训练没见过的组合 | 可能 | 不会 |
| 典型后果 | 分布偏移、模型退化 | 正确 |

| 对比项 | 按字典序合并 | 按 rank 合并 |
|---|---|---|
| 依据 | 字符串或 id 顺序 | 学习到的合并顺序 |
| 是否复现训练 | 否 | 是 |

> ⚠️ **这里会翻车**：把 `min(stats, key=...)` 写成了 `min(stats)` 按元组字典序——这是编码阶段最常见的 bug，它看起来“也能出结果”，但与训练不一致。

*小结：BPE 的编码是一个“有序的贪心”过程；顺序来自训练，不是来自字符串大小或长度。*

---

### 五、举例走一遍

这一节用三个例子：正常、反例、边界。

**例 1（正常）：整体跑一遍。**

- 训练文本 `“low lower”`，字节 ids 很短。
- 第 1 次合并最高频对 `(“l”,“o”)` → `lo`（new_id=256）。
- 第 2 次合并 `(“lo”,“w”)` → `low`（new_id=257）。
- encode `“low”`：先合并 `(l,o)` → `[lo, w]`；再合并 `(lo,w)` → `[low]`；再无可合并对，停止。

**例 2（反例）：按 id 顺序合并 vs 按 rank 合并。**

- 假设 merges 里 `(b, c) -> 256`（rank 0，先合并），`(a, b) -> 257`（rank 1，后合并），序列 `[a, b, c]`。
- 当前有两个候选 pair：`(a, b)` 和 `(b, c)`，它们重叠，只能先合一个。
- 如果按元组字典序取最小：`(a, b)` 先（因为 a < b）→ `[257, c]`，而且 `257` 不再和 `c` 合并。
- ❌ 结果和训练不一致。
- ✅ 按 rank 应取 `(b, c)`（rank 0）→ `[a, 256]`，与训练时一致。

**例 3（边界）：encode 一个从未训练过的字符串。**

- 例如 encode `“xyz”`，没有任何可合并 pair 在 merges 里。
- `min(stats, key=lambda p: merges.get(p, inf))` 得到某个 pair，但 `p not in merges` → break，返回字节 ids。
- 边界在于：这就是 Byte-level 的好处——永不 OOV，只是可能退化为很多单字节 token。代价是序列变长。

*小结：正常路径展示链式合并，反例说明“换规则就错”，边界说明字节级 BPE 的鲁棒性与代价。*

---

### 六、代码

这一节把两个关键循环拎出来解释，完整代码见参考答案。

```python
# train 关键循环：每一步找当前最高频的相邻 pair
stats = Counter(zip(ids, ids[1:]))
if not stats:
    break                                        # 序列长度不足 2，没有 pair 可学
best_pair = max(stats, key=stats.get)        # 频次最高；并列时可再按 pair 字典序打破平局保证确定性
new_id = 256 + i
ids = self._merge_pair(ids, best_pair, new_id)
self.merges[best_pair] = new_id              # 同时就是它的 rank
```

```python
# encode 关键循环：找 merges 中 rank 最小的可合并 pair
while True:
    stats = self._get_pair_stats(ids)
    if not stats:
        break                                 # 只剩一个 token（或空序列），已无可合并 pair
    best_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))  # 都不是已学过的 merge → inf
    if best_pair not in self.merges:
        break                                 # 没有可合并的就停
    ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
    if len(ids) == 1:
        break                                 # 已合成单 token，直接结束（下一轮 stats 为空也会被上面拦住）
```

三段说明。

第一段：`new_id` 严格递增，因此“new_id 的大小”直接等价于“rank 的先后”——不用再单独存一个 rank 字典。这就是参考答案注释里说的“Python 3.7+ 字典保序，且 new_id 严格递增，天然等价于 merge_rank”。

第二段：encode 每次只合一个 pair，然后重新统计。有人会问“能不能一次把所有出现在 merges 的对都合了？”——不能，因为合并一个会改变相邻关系，会产生新 pair，也会拆掉旧 pair。

第三段：`float(“inf”)` 是给不在 merges 的对一个默认优先级；后面的 `if not in` 是停条件。

另外 `_merge_pair` 里 `i += 2` 是吃掉一对后跳过两个位置，避免重叠对重复合。

*小结：两段代码的就差一个 max 和一个 min——但背后是“训练学顺序、编码用顺序”的完整语义。*

---

### 七、面试时怎么答

这一节给一个“训练贪心、编码按 rank、再加 pre-tokenization”的答法。

> 🎯 **面试落点**：先写对 encode 的 `min`，再主动说出“不能用贪心最长”的原因。

**答题骨架，五句话**

1. train：从字节 ids 开始，循环 `vocab_size - 256` 次，每次统计相邻 pair 频次，合并最高频的，分配递增 new_id 并记录 merges。
2. merge 时全序列替换该 pair，跳过重叠（`i += 2`）。
3. encode：不能在词表里贪心最长匹配，也不能按 id/字典序；必须每次在当前序列的 pair 中选 merges rank 最小的那个合并，直到没有可合并的。
4. 理由：训练时的合并有依赖顺序（先有 `lo` 才能有 `low`），encode 必须重演这条链；否则训练/推理切分不一致，模型输入分布偏移。
5. 加分：工业级 BPE 会先做 pre-tokenization（正则切词），防跨词边界合并出冗余词表；也保证合并规则的确定性。

一分钟口述参考：

“train 很简单：把文本 encode 成 UTF-8 字节列表，词表初始是 0 到 255；然后迭代 vocab_size 减 256 次，每次统计所有相邻 pair 的出现次数，取最高频的，分配一个新 id 等于 256 加迭代序号，把序列里所有这个 pair 替换成新 id，并记下 merges[pair]=new_id。因为 new_id 递增，它天然就是 rank。encode 的关键是不能贪心最长，也不能按字典序：每次我统计当前序列所有相邻 pair，在里面找出在 merges 表里 rank 最小——也就是 new_id 最小——的那个 pair，合并它，再重新统计，直到没有可合并的 pair 为止。为什么？因为训练时合并是有先后依赖的，rank 1 的 pair 只有在 rank 0 合并完才可能出现；encode 必须复现同样的顺序，否则同一条文本在训练时切成 A、推理时切成 B，模型输入分布就偏了。另外一个加分点是工业实现会先做 pre-tokenization，用正则把词、标点、数字切开，防止跨词边界合并。”

加分项：说“new_id 递增即 rank”；说“每次只合一个再重新统计”；说“否则训练/推理不一致导致分布偏移”；说“Byte-level 永不 OOV”。

听着不扎实的说法：写贪心最长匹配；说“按词表顺序匹配就行”。

**追问 1：为什么 new_id 递增就等价于 rank？**

思路：训练第 i 次合并分配 `256+i`，所以 id 大的就是后来才合并的，即 rank 大。

**追问 2：Byte-level 有什么好处？**

思路：任何 UTF-8 字符都能被字节覆盖，不会出现未登录词；坏处是序列比词级更长，对罕见字符会拆成多字节。

**追问 3：为什么 encode 要循环而不是一次遍历？**

思路：一次合并会改变邻接关系（产生新 pair / 拆掉旧 pair），必须每轮重新评估。可以用优先队列加速但不改语义。

**追问 4：tiktoken 的 encode 是怎么加速的？**

思路：它用正则预切分，再对每个词做表查；并且预先把合并规则编码成“按长度排序的合并”（如字节对直接查表）。具体实现取舍取决于场景。

*小结：答好的标志是：encode 写对 rank 而不是长度，且能说出为什么。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：encode 时贪心匹配最长 token。**

实际是：训练与推理必须用同一套合并顺序，贪心最长不一致。

**误区二：训练时所有 pair 同时合并。**

实际是：每轮只合并一个最高频 pair，然后重新统计。

**误区三：Byte-level 就不会切错。**

实际是：不 OOV，但仍要按 rank 合并；规则用错照样切错。

**误区四：pre-tokenization 可有可无。**

实际是：它能防止跨词边界产生 `dog.`、`dog!` 这类冗余词表项，对词表利用率影响大。

*小结：四个误区的共同根源是把 tokenizer 当成“查表找最长串”，忘了它是“学出来的有序过程”。*

---

### 九、知识索引

这一节按知识地图节点给这篇解析定位。

**所属位置**

- Track：`手撕·算法与实现`
- Module：`02.1.02 分词与词表`（[KA-N-000060](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000060)）

**前置节点**

- `00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）：哈希表与字符串处理。
- `00.06 数据工程基础`（[KA-N-000014](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000014)）：文本预处理。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.1.02 分词与词表 | [KA-N-000060](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000060) | BPE 训练与编码、pre-tokenization |
| 00.03 编程与计算机科学 | [KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011) | 贪心、哈希与确定性 |
| 01.2.03 文本生成 | [KA-N-000045](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000045) | 分词对生成模型的影响 |

**相邻节点**

- `02.1.04 训练数据工程`（[KA-N-000062](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000062)）：语料与词表的规模权衡。
- `01.2.02 Transformer 与基础模型`（[KA-N-000044](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000044)）：token id 之后进入模型的路径。

**相关题**

- [`COD-003`](<../COD/COD-003_纯 NumPy 实现 Multi-Head Self-Attention.md>) 纯 NumPy Attention：同一类“把张量细节做对”的手撕。
- `PFT` 组 tokenizer 相关讨论：词表大小与性能的权衡。
- `INF` 组 tokenizer 加速：工业实现如何快。
