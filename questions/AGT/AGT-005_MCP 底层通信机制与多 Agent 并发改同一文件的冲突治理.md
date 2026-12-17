---
id: "AGT-005"
title: "MCP 底层通信机制与多 Agent 并发改同一文件的冲突治理"
companies: ["阿里云"]
track: "Agent 工程与架构"
type: "机制追问"
status: "已解析"
---

# AGT-005｜MCP 底层通信机制与多 Agent 并发改同一文件的冲突治理

`阿里云`　`Agent 工程与架构`　`机制追问`

## 原题信息

**题目背景**

阿里云 Agent 算法与工程一面（2026 年 9 月）。

**情境、约束与附加信息**

你正在开发一个类似 Cursor / Devin 的多智能体协同编程系统，所有工具通过 MCP（Model Context Protocol）接入。现在有两个 Sub-Agent（一个负责重构函数签名，一个负责补充单元测试和类型注解）可能同时修改代码仓里的同一个 `.py` 文件。

**具体题目**

1. MCP 是什么？Agent 通过 MCP 发现并调用工具的完整协议流程是怎样的？
2. 多个 Agent 并发修改同一个文件时，如何从架构和工程层面避免互相覆盖与代码损坏？

**参考答案**

* **1. MCP 的定位与调用流程**：
    * **本质**：MCP 是由 Anthropic 提出并成为行业标准的“AI 应用与外部数据源/工具之间的 USB-C 接口”，基于 **JSON-RPC 2.0** 协议，支持本地 `stdio`（进程间通信）和远程 `Streamable HTTP / SSE` 两种传输层。
    * **完整链路**：
      1. **初始化握手（Initialize）**：Host（如 IDE/Agent 框架）启动 MCP Client，与 MCP Server 交换协议版本与能力集（Capabilities：支持 Tools、Resources 还是 Prompts）。
      2. **工具发现（`tools/list`）**：Client 向 Server 请求可用工具列表及其 JSON Schema，注入到 LLM 的上下文中。
      3. **意图决策与路由**：LLM 输出结构化的工具调用意图，Host 拦截后根据工具名路由到对应的 MCP Client。
      4. **执行与回填（`tools/call`）**：Client 发送 JSON-RPC 请求给 Server 执行具体操作，拿到结构化结果（或错误码）后，封装为 `tool` 角色消息回填给 LLM。
  * **2. 多 Agent 并发改同一文件的冲突治理（三层防线）**：
    * **第一层：调度层避让（文件级声明锁 / 分区）**：Planner 在派发子任务时，尽量按文件或模块边界做静态划分，避免两个写任务落在同一文件上。
    * **第二层：执行层隔离（Git Worktree 沙盒 + 乐观并发控制）**：
      * 为每个写 Agent 分配独立的 **Git Worktree**（轻量级工作区隔离），互不干扰本地文件读写。
      * 或者在同一工作区引入 **CAS（Compare-And-Swap）乐观锁**：Agent 读取文件时记录文件的内容哈希（`file_hash`），提交修改（采用 `Search-and-Replace` Patch 而非整文件覆盖）时必须携带原 `file_hash`。若提交时发现哈希已变，拒绝写入并返回最新 Diff，让 Agent 基于最新版本重新生成 Patch。
    * **第三层：合并层校验（AST 级合并 + 自动化单测门禁）**：所有 Worktree 的变更最终交由独立的 Merge 节点（或冲突解决 Agent）执行 `git merge`；若发生语义冲突，通过静态语法检查（Linter/TypeCheck）与单元测试作为硬门禁，未通过则打回重做。

---

## 解析

读者基础：用过 function calling，知道 Cursor 这类工具能改文件，没读过 MCP 协议细节，也没处理过并发写冲突。

### 一、这题在问什么

两问，一个是协议，一个是并发。

第一问：MCP 到底是什么？Agent 从“知道有这个工具”到“真的把工具跑起来”，中间经过哪些环节。

第二问：两个 Sub-Agent 同时改同一个 `.py` 文件，怎么从架构上保证不互相覆盖、不写出坏代码。

它真正想问的是：<mark>你对“协议”的理解是停在概念，还是能说出初始化、能力协商、发现、调用这几步</mark>；以及你有没有意识到——文件锁只能防住“同时写”，防不住“两个人都写对了但合起来是错的”。

> 💡 **一句话看懂**：MCP 解决“工具怎么被标准化地发现和调用”，并发治理解决“两个人改同一份东西时谁说了算”；前者是协议，后者是版本控制的老问题换了新主体。

面试官在这题上看两层：协议细节说明你有没有真读过；三层防线的分层说明你会不会把“避免冲突”和“发现冲突”和“修复冲突”分开处理。

*小结：这题一半考记忆（协议流程），一半考判断（冲突该在哪一层拦）。*

---

### 二、先看一个场景

这一节还原一次真实的覆盖事故，让“并发”从抽象词变成具体损失。

仓库里有个 `order.py`，里面 `create_order(user_id, items, coupon)` 这个函数。

**Sub-Agent A** 的任务是重构签名，把它改成 `create_order(user, items, coupon_code=None)`，并同步改内部实现。

**Sub-Agent B** 的任务是补类型注解和单元测试，它读到的是旧版文件，于是把整个文件按自己手里的版本写回去，只是给几个函数加了 `-> dict` 和几个测试。

两边几乎同时提交。结果：

- B 后写，整文件覆盖，A 的签名改动消失
- 但 A 已经改了三个调用点去传 `user` 对象
- 单测跑了，通过——因为 B 写的测试是照着旧签名写的

接下来是一连串安静的错误：运行时 `TypeError`，类型检查报了一堆“参数多余”，而 CI 在合并时什么都没说。

这里的关键不是“谁写错了”，而是<mark>两边各自都是对的，合起来才错</mark>。文件锁拦不住这种错，因为它们的写操作根本不重叠——一个在前，一个在后。

*小结：并发问题分两层，一层是同时写导致字节级覆盖，一层是先后写导致语义级冲突；后者更隐蔽。*

---

### 三、一步步推出方案

这一节先走协议（把 MCP 的调用链讲清），再走并发（三层防线）。

**协议部分**

**第 1 步 · 现在怎么做：每个工具写一套自定义的调用代码。**

哪里会出问题：工具一多，接入成本线性上升；换个 Host 就要重写一遍；工具的描述、参数、错误格式全靠各自约定。

所以要加：一个统一的协议。

---

**第 2 步 · 现在怎么做：用 MCP，基于 JSON-RPC 2.0，分本地与远程两种传输。**

MCP 常被叫作“AI 应用的 USB-C 接口”。它不是某个模型的私有格式，而是一套让 Host 与工具服务之间互相认识、互相调用的约定。传输层支持本地 `stdio`（进程间通信，适合本机文件系统、数据库这类工具）和远程 `Streamable HTTP / SSE`（适合跨网络的服务）。

角色有三个：**Host**（IDE 或 Agent 框架本体）、**MCP Client**（Host 内部为每个 Server 建立的连接）、**MCP Server**（提供工具的一方）。

哪里会出问题：知道了角色还不够，得知道它们按什么顺序说话。

所以要加：四个环节的链路。

---

**第 3 步 · 现在怎么做：按“握手、发现、决策、执行”四步走。**

1. **初始化握手**：Host 启动 Client，与 Server 交换协议版本与能力集（Capabilities）——你到底支持 Tools、Resources 还是 Prompts。这一步决定了后面能问什么。
2. **工具发现**：Client 发 `tools/list`，Server 返回工具列表和每个工具的 JSON Schema。Host 把这些 Schema 转成模型能理解的工具定义，注入上下文。
3. **意图决策与路由**：LLM 输出结构化的调用意图（工具名 + 参数）。Host 拦截，按工具名路由到对应的 Client——注意，**模型不直接连 Server**，中间一定过 Host。
4. **执行与回填**：Client 发 `tools/call`（JSON-RPC 请求），Server 执行，返回结构化结果或错误码；Host 把它封装成 `tool` 角色的消息回填给模型。

> 💡 **一句话看懂**：模型只负责“选哪个工具、填什么参数”，真正跑工具的是 Host 路由过去的 Client。

```mermaid
sequenceDiagram
  participant H as Host（IDE / Agent 框架）
  participant C as MCP Client
  participant S as MCP Server
  participant M as LLM
  H->>C: 启动
  C->>S: initialize（协议版本 + capabilities）
  S-->>C: 能力集（tools / resources / prompts）
  C->>S: tools/list
  S-->>C: 工具列表 + JSON Schema
  C->>M: Schema 注入上下文
  M-->>H: 工具调用意图（name + args）
  H->>C: 按工具名路由
  C->>S: tools/call（JSON-RPC）
  S-->>C: 结果 / 错误码
  C-->>M: tool 角色消息回填
```

---

**并发部分**

**第 4 步 · 现在怎么做：让两个 Agent 各自读、各自写同一文件。**

哪里会出问题：后写的整文件覆盖，先写的改动凭空消失。这就是场景里的那次事故。

所以要加：调度层的避让。

---

**第 5 步 · 现在怎么做：Planner 派发任务时按文件或模块边界做静态划分。**

理想情况是“改 `order.py` 的和改 `tests/test_order.py` 的分开”。如果做不到，就上文件级声明锁——谁拿到锁谁写，另一个等或者改路径。

哪里会出问题：调度层只能减少冲突，不能消除。任务拆到一定程度总会撞上同一个文件，而且锁会让写任务串行，吞吐掉下来。

所以要加：执行层的隔离。

---

**第 6 步 · 现在怎么做：每个写 Agent 一个 Git Worktree，互不干扰。**

Git Worktree 是同一仓库的多份工作区，各自有独立的文件状态，指向同一个 `.git`。A 在 worktree-a 里重构，B 在 worktree-b 里补测试，谁都不会覆盖谁。

如果不想开多份工作区，就在同一工作区用 **CAS（Compare-And-Swap）乐观锁**：Agent 读文件时记下内容哈希 `file_hash`；提交时必须带上原 `file_hash`，而且提交的是 **Search-and-Replace 补丁**，不是整文件覆盖。哈希对不上就拒绝写入，返回最新 diff，让 Agent 基于新版本重新生成补丁。

这里有个容易被忽略的细节：为什么一定要用补丁而不是整文件？因为整文件提交时，即使哈希校验通过，模型也可能在重写过程中“顺手”改掉它没打算改的行——那是静默的、没有 diff 可查的破坏。

哪里会出问题：worktree 与 CAS 只保证“写不丢”，不保证“合起来对”。场景里那次事故，两个改动各自都没问题。

所以要加：合并层的校验。

---

**第 7 步 · 现在怎么做：合并交给独立节点，用 AST 与单测做硬门禁。**

所有 worktree 的变更由独立的 Merge 节点（或冲突解决 Agent）执行 `git merge`。发生语义冲突时，用静态检查（Linter / TypeCheck）和单元测试当门禁：类型不匹配、调用点对不上、测试挂了，一律打回重做，不许“看着差不多就合”。

```mermaid
flowchart TB
  P[Planner 拆任务] --> L1{能按文件划分?}
  L1 -->|能| D[静态分区，无冲突]
  L1 -->|不能| LOCK[文件级声明锁<br/>串行化同一文件的写]
  LOCK --> ISO[执行隔离]
  D --> ISO
  ISO --> W1[Worktree A<br/>改签名]
  ISO --> W2[Worktree B<br/>补测试]
  W1 --> CAS{CAS 校验<br/>file_hash 一致?}
  W2 --> CAS
  CAS -->|不一致| REJ[拒绝写入 + 返回最新 diff<br/>重新生成补丁]
  REJ --> ISO
  CAS -->|一致| MERGE[Merge 节点 git merge]
  MERGE --> GATE{AST / TypeCheck / 单测}
  GATE -->|通过| DONE[入库]
  GATE -->|失败| BACK[打回重做]
  BACK --> ISO
```

*小结：三层各管一件事——调度层减少碰撞，执行层保证写入不丢，合并层保证语义正确。*

---

### 四、关键概念讲透

这一节把协议词和并发词分开讲，最后用两张表对比容易混的几组。

**MCP** 是一套让 AI 应用与外部工具、数据源互相发现与调用的开放协议，基于 JSON-RPC 2.0。它常被类比成 USB-C，但这个类比在“能力协商”这一层不成立——USB-C 插上就能用，MCP 必须先握手确认对方支持什么。

**JSON-RPC 2.0** 是一种极简的远程调用格式：请求里有 `method`、`params`、`id`，响应里回同样的 `id` 加结果或错误。它不关心传输层，所以同一套消息既能走 stdio 也能走 HTTP。

**Host / Client / Server** 是三个角色而不是三个进程。一个 Host 里可以有多个 Client，每个 Client 对应一个 Server 连接。这个结构的价值是：Host 始终握着“要不要让模型调这个工具”的决策权。

**Capabilities（能力集）** 是握手时交换的“我会什么”。它决定了后面 `tools/list` 能不能问、有没有 Resources 可读。跳过握手直接调用的实现，在跨版本时最容易挂。

**Tools / Resources / Prompts** 是 MCP 的三类能力。Tools 是“能被调用并产生副作用”的动作；Resources 是“能被读取的内容”，更像文件或数据条目；Prompts 是预置的提示模板。三者混用是常见错误——把只读文档做成 Tool，会让模型频繁“调用”一个本该直接读的东西。

**文件级声明锁** 是悲观策略：先占住，再写。简单可靠，代价是串行。

**CAS 乐观锁** 是“先写，提交时校验版本”。它假设冲突少，冲突了再重来。适合 Agent 这种“读—想—写”之间有明显时间差的场景——用悲观锁会把思考时间也锁进去。

**Search-and-Replace 补丁** 是只提交“把这几行换成那几行”，而不是整个文件。它的好处是 diff 可审、影响面可控；坏处是上下文不唯一时替换会打错位置，所以补丁里要带足够的上下文锚点。

**Git Worktree** 是同一仓库的多份工作区，共享 `.git` 但文件状态独立。它解决的是“隔离”，不是“合并”。

**语义冲突** 指两处改动在文本上不重叠、在含义上矛盾。它是最难的一类，因为工具链不会报错，只有类型检查和测试能抓到一部分。

| 对比项 | Tools | Resources | Prompts |
|---|---|---|---|
| 性质 | 动作，可能产生副作用 | 内容，只读 | 模板，供选用 |
| 谁触发 | 模型决策后调用 | Host 或模型按需读取 | 用户或 Host 选择 |
| 典型例子 | 写文件、跑测试、发消息 | 仓库文件、数据库表结构 | 代码评审模板 |

| 对比项 | 悲观锁 | CAS 乐观锁 | Worktree 隔离 |
|---|---|---|---|
| 冲突处理 | 提前挡住 | 提交时发现，重做 | 根本不共享文件 |
| 适合场景 | 写操作短、冲突频繁 | 读—想—写间隔长 | 多任务并行、改动面大 |
| 主要代价 | 吞吐下降 | 冲突时重试成本 | 合并成本与磁盘占用 |

> 📌 **取决于**：选 worktree 还是 CAS，取决于改动粒度。整文件重写型任务（生成新文件、大段重构）更适合 worktree；局部补丁型任务（加注解、改一行）用 CAS 更轻。

*小结：协议解决“能不能调”，锁解决“能不能同时写”，AST 与测试解决“写得对不对”，三层不能互相替代。*

---

### 五、举例走一遍

这一节用三个例子把协议和并发各走一遍，第三个讲重试风暴这个真实边界。

**例 1（正常）：一次工具调用完整走完。**

输入：用户说“把 `utils.py` 里的 `parse_date` 改成支持 ISO 格式”。

- 握手阶段确认 Server 支持 Tools
- `tools/list` 返回三个工具：`read_file`、`write_patch`、`run_tests`，各带 JSON Schema
- 模型决定先调 `read_file`，参数 `{“path”: “utils.py”}`
- Host 路由到对应 Client，`tools/call` 执行，返回文件内容
- 模型生成补丁意图，调 `write_patch`，带 `file_hash`
- 最后调 `run_tests`，结果回填

结果：三步调用，每步都有结构化结果，模型据此推进。

**例 2（反例）：整文件覆盖丢掉别人的改动。**

输入：A 改签名，B 补测试，都基于同一份旧文件。

- B 先提交，整文件写回，只加了注解与测试
- A 后提交，整文件写回，基于自己读到的版本
- A 的版本里没有 B 的注解，B 的改动消失
- 单测跑在 A 的版本上，测试文件还是旧的，通过

结果：签名改了、调用点改了、测试没跟上，CI 全绿。如果当时用的是“补丁 + `file_hash`”，A 的提交会因为哈希不匹配被拒，必须基于 B 的版本重做。

**例 3（边界）：CAS 冲突后的重试风暴。**

输入：两个 Agent 都在改 `order.py` 的不同区域，`file_hash` 每次提交都变。

- A 提交成功，文件变了
- B 提交被拒，拿到最新 diff，重新生成补丁
- B 生成期间 A 又提交了一次，B 再次被拒
- 如果 B 的策略是“立刻重试”，就会进入循环

做法是给重试加上限与退避，并在连续失败两次后升级：要么由 Merge 节点接管，要么让 B 的任务改到 worktree 里做。这是“乐观锁在写热点上会退化”的典型表现——它不是万能的，冲突率高的时候就该换成隔离。

*小结：协议链路是线性的，并发治理是分层的；例子三说明任何一层都不该独自扛住所有情况。*

---

### 六、代码

这一节给两段短代码：一段是 MCP 的报文长什么样，一段是 CAS 提交的核心判断。

```json
{"jsonrpc": "2.0", "id": 7, "method": "tools/call",
 "params": {"name": "write_patch",
            "arguments": {"path": "order.py",
                          "file_hash": "9f2c…",
                          "patch": "@@ def create_order(user, items, coupon_code=None): @@"}}}
```

这段就是一次工具调用。`method` 是固定的 `tools/call`，`name` 是工具名，`arguments` 完全由该工具的 JSON Schema 约束。Server 执行完，回一个同 `id` 的响应，里面是结果或错误码。

```python
def commit_patch(path, patch, expect_hash):
    cur = sha256(read(path))                     # 提交瞬间重新算一次，不用缓存值
    if cur != expect_hash:
        return {"ok": False, "latest_diff": diff_of(path)}   # 拒绝，并把最新差异交回去
    new_text = apply_patch(read(path), patch)     # 只替换补丁指定的片段
    syntax_check(new_text)                       # 写之前先做一次语法校验
    write(path, new_text)
    return {"ok": True, "new_hash": sha256(new_text)}
```

三段说明。

第一行是整段的关键：哈希必须在提交那一刻重新算。用 Agent 读文件时缓存的哈希去比，等于自己跟自己比，永远通过。

第二行拒绝时不是简单报错，而是把最新 diff 交回去。Agent 拿到 diff 才能“基于最新版本重做”，否则它只能盲猜。

最后两行先做语法校验再落盘。这一步能挡住“补丁应用成功但文件坏了”的情况——比事后跑测试便宜得多。

*小结：并发正确性的核心不是锁，是“提交时校验、失败时回传足够信息”。*

---

### 七、面试时怎么答

这一节给一个“协议四步 + 并发三层”的结构。

> 🎯 **面试落点**：协议讲清“模型不直接连 Server”，并发讲清“锁管写入、测试管语义”。

**答题骨架，六句话**

1. MCP 是基于 JSON-RPC 2.0 的开放协议，统一 Host 与工具服务之间的发现与调用。
2. 链路四步：握手交换版本与 capabilities、`tools/list` 拿 Schema、模型决策、`tools/call` 执行后回填。
3. 传输层两种：本地 stdio，远程 Streamable HTTP。
4. 并发第一层是调度避让：按文件分区，必要时文件级声明锁。
5. 第二层是执行隔离：每个写 Agent 一个 Git Worktree，或者 CAS 乐观锁加 Search-and-Replace 补丁。
6. 第三层是合并校验：独立 Merge 节点 + TypeCheck + 单测做硬门禁。

一分钟口述参考：

“MCP 我的理解是一套标准化的工具接入协议，基于 JSON-RPC 2.0，角色分 Host、Client、Server，传输层支持本地 stdio 和远程 Streamable HTTP。链路是四步：先 initialize 握手，交换协议版本和能力集，确认对方支持 Tools 还是 Resources；然后 tools/list 拿到工具列表和 JSON Schema，注入到模型上下文；模型输出调用意图后由 Host 拦截、按工具名路由到对应的 Client，模型本身不直连 Server；最后 tools/call 执行，结果封成 tool 消息回填。并发这块我分三层。调度层先按文件或模块边界拆，避免两个写任务落在同一个文件，实在不行上文件级声明锁。执行层给每个写 Agent 一个 Git Worktree 做隔离，或者用 CAS 乐观锁，读的时候记 file_hash，提交必须带原哈希，而且提交的是 Search-and-Replace 补丁不是整文件，哈希不一致就拒绝并返回最新 diff 让它重做。合并层交给独立节点 merge，用 TypeCheck 和单测当门禁，过不了就打回。”

加分的是这几句：解释为什么必须用补丁而不是整文件；指出单测可能“照着旧签名写”所以全绿；提到乐观锁在写热点上会退化，要能切回隔离；把 Tools 和 Resources 的区别说清楚。

听着不扎实的说法：把 MCP 说成“就是个 function calling”；只知道 `tools/call` 不知道 `tools/list`；并发只说“加个锁”；认为 worktree 就等于解决了冲突。

**追问 1：MCP 和 function calling 是什么关系？**

思路：function calling 是模型侧的能力——它输出结构化的调用意图；MCP 是应用侧的协议——它规定工具怎么被描述、发现、调用、回传。两者是上下游：模型按 MCP 提供的 Schema 产生意图，Host 按 MCP 去执行。说“重复”是把两个层次混了。

**追问 2：Resources 和 Tools 该怎么选？**

思路：看有没有副作用。只读内容（文件、表结构、文档）用 Resources，让 Host 主动取；会改变状态的动作（写文件、跑命令、发消息）用 Tools，让模型决策。把只读内容做成 Tool，会让模型反复“调用”一个本该直接读的东西，浪费轮次。

**追问 3：CAS 冲突率很高怎么办？**

思路：说明任务粒度太细或者热文件太集中。三个动作：把同一文件的改动合并成一个任务；给重试加退避与上限，连续失败就升级到 Merge 节点；必要时退回 worktree 强隔离。不要靠“加大重试次数”解决，那只是把冲突成本推给延迟。

**追问 4：worktree 最后怎么合？**

思路：由独立 Merge 节点按调度顺序做 `git merge`，冲突时不要让原 Agent 自己合——它有立场。合并后用 TypeCheck 与全量单测做门禁，再走一遍 lint 与格式化，避免两个 Agent 用不同的缩进风格把 diff 搅乱。

*小结：这题的高分点在于“分层”两个字——每一层只解决它能解决的问题，然后把剩下的交给下一层。*

---

### 八、常见误区

这一节收四个最容易讲偏的地方。

**误区一：MCP 就是给 function calling 换了个名字。**

实际是：function calling 是模型的输出能力，MCP 是工具侧的接入协议。前者解决“模型怎么表达要调什么”，后者解决“工具怎么被描述、发现、执行、回传”。

**误区二：加一个文件锁就安全了。**

实际是：锁只防同时写导致的字节覆盖，防不住“先后写导致语义冲突”。场景里那次事故，两次写操作根本不重叠。

**误区三：用了 worktree 就不会冲突。**

实际是：worktree 只做隔离，冲突被推迟到 merge 那一刻。真正的成本在合并与校验，不在隔离。

**误区四：单测过了就说明合并没有问题。**

实际是：测试只覆盖它写到的路径。如果测试是照着旧接口写的，它会稳定地通过，同时稳定地掩盖错误。

*小结：四个误区的共同点是“用一层手段去承诺三层效果”，而并发恰恰是最不能靠单点保证的地方。*

---

### 九、知识索引

这一节按知识地图的节点编号给这篇解析定位。

**所属位置**

- Track：`01.1 AI 应用与 Agent 系统工程`（[KA-N-000003](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000003)）
- Module：`01.1.11 Agent 协议与互操作`（[KA-N-000034](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000034)）

**前置节点**（读这篇之前应先有）

- `01.1.04 工具使用与函数调用`（[KA-N-000027](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000027)）：模型如何输出调用意图。
- `01.1.06 多 Agent 系统`（[KA-N-000029](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000029)）：Sub-Agent 的职责划分。
- `01.1.05 Agent 工作流与编排`（[KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028)）：Planner 如何派发任务。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.11 Agent 协议与互操作 | [KA-N-000034](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000034) | MCP 的四步链路与传输层 |
| 01.1.04 工具使用与函数调用 | [KA-N-000027](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000027) | JSON Schema、调用意图与结果回填 |
| 01.1.06 多 Agent 系统 | [KA-N-000029](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000029) | 两个写 Agent 的并发冲突 |
| 01.1.15 Agent 可观测性与可靠性 | [KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038) | 门禁、重试与失败升级 |
| 01.1.16 AI 安全与防护 | [KA-N-000039](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000039) | 工具白名单与参数边界 |

**相邻节点**（读完可以接着看）

- `01.1.10 Agent 运行时与执行`（[KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033)）：工具在沙盒里怎么被执行。
- `01.1.09 Agent 记忆系统`（[KA-N-000032](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000032)）：跨会话记住“这个仓库的约定”。

**相关题**

- [`AGT-008`](<../AGT/AGT-008_A2A 协议 vs MCP 协议的本质边界与跨组织协作.md>) A2A 与 MCP 的本质边界——MCP 管工具接入，A2A 管 Agent 之间。
- [`AGT-003`](<../AGT/AGT-003_你的 Multi-Agent 是不是过度设计？.md>) Multi-Agent 是否过度设计——拆成两个 Sub-Agent 之前该问的四个判据。
- [`AGT-001`](<../AGT/AGT-001_Workflow 与 Agent 的边界划分、状态持久化及防死循环设计.md>) Workflow 与 Agent 边界——哪些步骤该用确定性编排而不是让模型决策。
- [`AGT-007`](<../AGT/AGT-007_Agent Harness 可靠性闭环.md>) Agent Harness 可靠性闭环——工具调用的失败重试与兜底。
- `CONC-001` 手撕并发限流、熔断与 DAG 编排的异步 Tool Executor——并发控制在工具执行层的同类问题。
- `CONC-010` 带优雅退避与死信隔离的异步批量推理引擎——CAS 冲突重试风暴可以直接套用这套退避与隔离思路。
