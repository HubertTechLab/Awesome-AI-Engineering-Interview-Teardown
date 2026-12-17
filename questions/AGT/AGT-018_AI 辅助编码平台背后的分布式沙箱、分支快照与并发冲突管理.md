---
id: "AGT-018"
title: "AI 辅助编码平台背后的分布式沙箱、分支快照与并发冲突管理"
companies: ["Anthropic"]
track: "Agent 工程与架构"
type: "机制追问"
status: "已解析"
---

# AGT-018｜AI 辅助编码平台背后的分布式沙箱、分支快照与并发冲突管理

`Anthropic`　`Agent 工程与架构`　`机制追问`

## 原题信息

**题目背景**

Anthropic / Cursor / GitHub — System Design（2026 年 12 月高频，对标 Claude Code / Background Coding Agents）。

**情境、约束与附加信息**

用户同时在后台派发了 10 个异步 Coding Agent 任务修改同一个大型 Monorepo（体量 20 GB，含 50 万个文件），每个 Agent 都需要运行完整构建和测试套件，且用户希望随时点击查看任意 Agent 的实时文件改动 Diff 并一键合并到主分支。

**具体题目**

如果为 10 个 Agent 各自完整克隆 20 GB 仓库，磁盘和冷启动时间直接爆炸。请设计一套基于 **Copy-on-Write 文件系统（OverlayFS / ZFS / Btrfs）与分布式状态协调**的高性能多 Agent 隔离工作区系统。

**参考答案**

* **1. 秒级克隆 20GB 仓库：只读共享基座 + Copy-on-Write 增量层**：
    * **Base Image Layer（只读共享层）**：集群底层维护按 `commit_sha` 索引的只读仓库镜像（含预编译好的构建缓存如 `.cargo` / `node_modules` / Bazel cache），挂载在高速本地 NVMe 或分布式只读存储上。
    * **Agent Overlay Layer（写时复制层）**：每个 Coding Agent 启动时，通过 **OverlayFS**（或 ZFS Clone）在 **10 毫秒内**创建一个可写上层目录（UpperDir），与只读 Base 层联合挂载。Agent 读取 50 万个未修改文件直接零拷贝命中只读层；只有被修改或新建的十几个文件才会写入轻量级的 UpperDir，磁盘占用从 $10 \times 20\text{GB} = 200\text{GB}$ 骤降至 **几十 MB**。
  * **2. 实时 Diff 追踪与分支时间旅行**：
    * 由于所有改动都天然隔离在 UpperDir 中，无需跑昂贵的全局 `git status` 遍历 50 万个文件！系统直接遍历极小的 UpperDir 文件列表即可在 **< 5ms** 内生成实时代码 Diff 推送给前端。
    * Agent 每通过一轮单元测试，后台自动对当前 UpperDir 打一个轻量目录快照（Checkpoint），支持用户一键回退到第 3 步修改前的状态。
  * **3. 多 Agent 并行合并的乐观并发与自动语义合流**：
    * 当多个 Agent 陆续完成并申请合并回主分支时，采用**合并队列（Merge Queue）+ 乐观重基（Optimistic Rebase）**：若修改文件无交集，自动快速合并；若触碰同一文件产生冲突，系统自动拉起一个轻量级 **Conflict-Resolution Agent**，输入双方改动意图与完整上下文生成合并补丁，并强制跑过 CI 回归测试门禁后才允许合入主干。

---

## 解析

读者基础：用过 Git 和 OverlayFS 的概念，知道 Docker 镜像分层，没做过“几十个 Agent 同时改一个巨型仓库”的平台。

### 一、这题在问什么

一个 20 GB、50 万文件的 Monorepo，用户同时派发 10 个异步 Coding Agent 任务，每个都要跑完整构建和测试，还要随时能看某个 Agent 的实时 diff 并一键合并到主分支。

如果你给每个 Agent 完整克隆一份，磁盘 200 GB、冷启动等到天荒地老。题目要你设计一套基于 **Copy-on-Write 文件系统**（OverlayFS / ZFS / Btrfs）加**分布式状态协调**的隔离工作区。

它真正想问的是：<mark>10 个 Agent 改的是同一份代码，但它们不需要 10 份同样的代码</mark>。99% 的文件每个 Agent 都不会碰——它们只需要共享一份只读的基座，改到哪个文件，才把那一个文件“复制”到自己的私有层。

> 💡 **一句话看懂**：共享你没改的，只拷贝你改的；隔离的是写，共享的是读。

这个问题在面试里常被当作“能不能想到 CoW”的题。但实际上 CoW 只是第一层——后面“实时 diff 怎么便宜”、“10 个 Agent 同时往主干合怎么不打架”，才是真正区分深度的地方。

*小结：这道题的答案有三段——隔离靠 CoW 层，看改动靠只读上层目录，合并靠队列加仲裁。*

---

### 二、先看一个场景

这一节把“直接克隆”的代价算一遍，再看 CoW 为什么是另一个数量级。

**直接克隆。** 10 个 Agent，每个 `git clone` 20 GB：

- 磁盘：10 × 20 GB = 200 GB（即使硬链接共享 `.git` 对象，工作区文件仍是 10 份）
- 启动：拉 50 万个文件到本地，哪怕在 NVMe 上也要几十秒
- 每个 Agent 还要编译：10 份独立的构建缓存，内存和 CPU 一起炸

**再看看这 10 个 Agent 实际改了什么。** 平均每个改十几个文件：一个改 auth 模块、一个补单测、一个升级依赖、一个修 lint。加起来不到 200 个文件。**为了改 200 个文件，复制了 1000 万个文件。**

**CoW 的做法。** 集群底层维护一份按 `commit_sha` 索引的只读仓库镜像——包含代码和**预编译好的构建缓存**（`.cargo`、`node_modules`、Bazel cache）。每个 Agent 启动时，在**10 毫秒内**创建一个可写的上层目录，与只读的基座联合挂载：

- 读一个没改过的文件：直接命中只读层，零拷贝
- 改一个文件：只把这一个文件复制进自己的上层目录，改它
- 新建一个文件：只写在上层目录

磁盘占用从 200 GB 掉到几十 MB。

*小结：这个场景里真正值钱的一句话是——“绝大部分文件是只读的”；承认了这一点，后面的设计都是自然的。*

---

### 三、一步步推出方案

这一节按“克隆、共享、看 diff、快照、合并”五步推。

**第 1 步 · 现在怎么做：每个 Agent 完整克隆仓库。**

哪里会出问题：磁盘与冷启动双爆炸，而且大部分复制都是浪费。

所以要加：只读基座加 CoW 上层。

---

**第 2 步 · 现在怎么做：Base 只读层 + Upper 可写层，联合挂载。**

**Base Image Layer**：按 `commit_sha` 索引的只读镜像，挂载在高速本地 NVMe 或分布式只读存储上。它不光含代码，还含**预编译缓存**——这是冷启动的大头，把 `node_modules` 编一次、十个人共享。

**Agent Overlay Layer**：每个 Agent 通过 OverlayFS（或 ZFS Clone）在 10 毫秒内建一个 **UpperDir** 可写上层目录。读取未修改的文件零拷贝命中只读层；修改或新建的文件写进 UpperDir。

为什么 10 毫秒是可能的：OverlayFS 建上层目录只是 `mkdir` 加挂载，不复制任何数据；ZFS Clone 也只是创建一个指向同一块数据的新数据集，写时才分配块。

> 💡 **一句话看懂**：CoW 的“快”不是因为它优化得好，是因为它**什么都没做**——它把复制推迟到了真正要写的那一刻。

哪里会出问题：隔离有了，但用户想随时看“这个 Agent 现在改成什么样了”。

所以要加：从 UpperDir 直接出 diff。

---

**第 3 步 · 现在怎么做：不要跑全局 `git status`。**

50 万个文件遍历一遍，每次看 diff 都跑，谁也受不了。而所有改动都天然隔离在 UpperDir 里，**直接遍历那个极小的上层目录**就行——通常就十几个文件。生成 diff 可以做到 5 毫秒以内，推给前端实时刷新。

这一步的洞察是：diff 的成本取决于“改了多少”，不是“仓库多大”。CoW 把这个信息天然暴露出来了。

哪里会出问题：Agent 改到第 5 轮把东西改坏了，用户想回到第 3 轮。

所以要加：每轮快照。

---

**第 4 步 · 现在怎么做：每通过一轮单测，给 UpperDir 打一个轻量快照。**

快照的粒度不按时间，按“有意义的里程碑”——一轮测试通过。支持用户一键回退到第 3 步修改之前。

这里要说清它和 git commit 的区别：这不是提交，是工作区快照；不需要写 git 对象库，也不需要走推送流程，代价远小于一次 commit。等真正要合并时再转成规范的提交。

哪里会出问题：10 个 Agent 陆续完成，都要往主分支合。

所以要加：合并协调。

---

**第 5 步 · 现在怎么做：合并队列 + 乐观重基 + 冲突仲裁 Agent + CI 门禁。**

- **Merge Queue**：所有 Agent 的合并请求排一个队，一次只合一个，避免互相踩
- **乐观重基**：轮到你时，先基于最新主干重放你的改动（rebase）。如果改的文件没有交集，直接快速合并
- **冲突仲裁**：如果触碰同一文件产生冲突，拉一个轻量 **Conflict-Resolution Agent**，输入双方改动意图与完整上下文，生成合并补丁
- **硬门禁**：合并后必须跑过 CI 回归测试才允许入主干

为什么不能各自直接推主干：10 个并行写者，后推的人会覆盖先推的人——这跟 AGT-005 里“两个 Sub-Agent 改同一个文件”是同一个问题，只是规模更大、有 CoW 层保护了“不丢”，但仍要解决“合起来对不对”。

```mermaid
flowchart TB
  BASE[(Base Image Layer<br/>只读 · 按 commit_sha 索引<br/>含预编译缓存)] --> A1
  BASE --> A2
  BASE --> A3
  subgraph A1[Agent 1]
    U1[UpperDir 可写层<br/>只存改动文件]
  end
  subgraph A2[Agent 2]
    U2[UpperDir]
  end
  subgraph A3[Agent N]
    U3[UpperDir]
  end
  U1 -->|遍历 UpperDir 出 diff<br/>< 5ms| UI[前端实时 Diff]
  U1 -->|每轮测试通过| SNAP[轻量目录快照<br/>可回退]
  U1 --> Q[Merge Queue]
  U2 --> Q
  U3 --> Q
  Q --> RB{基于主干 rebase<br/>文件无交集?}
  RB -->|是| FAST[快速合并]
  RB -->|否| CF[Conflict-Resolution Agent<br/>生成合并补丁]
  FAST --> CI{CI 回归门禁}
  CF --> CI
  CI -->|通过| MAIN[合入主干]
  CI -->|失败| BACK[打回该 Agent]
```

*小结：五步就是一条链——共享只读、写时复制、从上层看改动、按里程碑快照、排队合并且必须过测试。*

---

### 四、关键概念讲透

这一节把文件系统词和并发词分开讲，重点是几组容易混的对比。

**Copy-on-Write（写时复制）** 指多个使用者共享同一份数据，谁要写，就只把要写的那一块复制出来再改。这里它把“每个 Agent 一份 20 GB”变成“共享 20 GB + 各自几十 MB”。

**OverlayFS** 是 Linux 的联合文件系统：把多个目录（下层只读、上层可写）合并成一个视图。读时先看上层，没有再看下层；写时触发 copy-up，把文件复制到上层再修改。它不需要改业务代码，是最“轻”的隔离方式。

**ZFS Clone / Btrfs Snapshot** 是另一种 CoW 实现：在文件系统层面创建指向同一块数据的新数据集或快照，写时分配新块。和 OverlayFS 的区别：OverlayFS 在目录级联合，ZFS/Btrfs 在块级管理，后者的快照更细、但依赖特定的文件系统。

**Base Image Layer（只读基座）** 是按 `commit_sha` 索引的只读仓库镜像，包含代码和预编译构建缓存。它被所有 Agent 共享——缓存共享是冷启动快的关键。

**UpperDir** 是每个 Agent 的可写层，只存改过的文件。它小到可以整体遍历，这就是“便宜 diff”的来源。

**Merge Queue（合并队列）** 是把并发的合并请求串行化的队列。它不提高合并速度，但避免了“同时合两个互相覆盖”。

**乐观重基（Optimistic Rebase）** 是先假设不冲突、直接基于最新主干重放，冲突了再处理。它和“悲观加锁”的对立：写代码这种场景冲突少，乐观策略更划算。

**Conflict-Resolution Agent** 是用模型生成合并补丁。它的优势是能理解“双方改动意图”，劣势是可能合出一个语法对、语义错的结果——所以必须配 CI 门禁。

| 对比项 | 完整克隆 | OverlayFS（目录级 CoW） | ZFS Clone |
|---|---|---|---|
| 磁盘占用 | 10 × 20 GB | 共享基座 + 几十 MB | 共享块 + 增量块 |
| 创建耗时 | 几十秒 | ~10ms | 毫秒级 |
| 是否需要特殊文件系统 | 否 | 否（内核支持） | 是 |
| 快照粒度 | git commit | 目录快照 | 块级快照 |

| 对比项 | 各自直接推主干 | 合并队列 + 乐观重基 |
|---|---|---|
| 覆盖风险 | 高 | 低 |
| 冲突处理 | 靠运气 | 显式仲裁 |
| 速度 | 快但容易返工 | 慢一点，可预期 |

> 📌 **取决于**：用 OverlayFS 还是 ZFS Clone，取决于宿主机文件系统与运维能力。OverlayFS 无需特殊配置、兼容性好，但某些场景（如大量 rename、嵌套挂载）有已知的性能与行为差异；ZFS Clone 快照更细，但要求宿主机是 ZFS，且内存占用大。面试里能说出“我选 OverlayFS 是因为它不需要改宿主机文件系统”就已经很扎实。

*小结：CoW 解决“空间和启动”，UpperDir 解决“diff 便宜”，合并队列解决“谁先谁后”。*

---

### 五、举例走一遍

这一节用三个例子，第三个讲“10 个 Agent 里有两个改了同一行”这个真实边界。

**例 1（正常）：一个 Agent 从头到尾。**

- 用户派发“修 auth 模块的 401 问题”
- 平台按主干 `commit_sha` 挂一个 Base 只读层，10ms 建 UpperDir
- Agent 跑测试，命中预编译缓存，冷启动几秒
- 它读 200 个文件，全部命中只读层；改了 3 个文件，写进 UpperDir
- 前端要看 diff：遍历 UpperDir 里的 3 个文件，< 5ms 返回
- 第 2 轮测试通过，打一个快照
- 用户点“合并”：进 Merge Queue → rebase 到最新主干 → 无冲突 → CI 通过 → 入主干

**例 2（反例）：各自直接推主干。**

- Agent 1 和 Agent 2 同时改 `auth/service.py`
- Agent 2 先完成推送，覆盖了 Agent 1 的改动
- Agent 1 后推送，不知道 Agent 2 改过，直接用自己基于旧基座的版本
- 测试在各自的工作区都通过（因为各自只看到自己那份）

结果：主干的 `auth/service.py` 丢了 Agent 2 的改动，而 CI 跑的是合并后的版本——如果两人的测试没覆盖到对方的改动，问题要到线上才暴露。

**例 3（边界）：两个 Agent 改了同一个函数的相邻两行。**

- Agent 1 改了函数签名，Agent 2 在同一个函数里加了日志
- rebase 时 git 报冲突（上下文行重叠）
- Conflict-Resolution Agent 收到双方 diff 和意图说明：A 是“签名改成接受 user 对象”，B 是“加一行 debug 日志”
- 它生成合并补丁：新签名 + 日志，并调整调用点
- CI 跑过，合并

这个例子里最需要小心的是“Agent 2 的测试是照旧签名写的”——它可能通过，也可能失败。所以 CI 门禁要跑**合并后的全量测试**，而不是各自的测试。

*小结：正常路径靠 CoW 加队列，反例靠队列避免覆盖，边界靠仲裁加全量 CI。*

---

### 六、代码

这一节给两段短代码：一个工作区创建，一个合并判定。

```python
def create_workspace(agent_id: str, commit_sha: str):
    base = f"/mnt/base/{commit_sha}"                  # 只读基座，按 commit 索引，含预编译缓存
    upper = f"/mnt/ws/{agent_id}/upper"               # 每个 Agent 独立可写层
    work = f"/mnt/ws/{agent_id}/merged"
    os.makedirs(upper, exist_ok=True)
    mount_overlay(work, lower=base, upper=upper)      # 联合挂载：读走 base，写落 upper
    return {"work": work, "upper": upper}
```

四段说明。

`base` 是共享的只读层，用 `commit_sha` 做索引——这意味着不同版本的主干各有一份基座，互不影响。

`upper` 是 Agent 私有的写层，创建时是空目录，所以“建工作区”实际上只是两次 `mkdir` 加一次 `mount`，10ms 就够。

`mount_overlay` 之后，Agent 看到的 `work` 是一个完整的仓库视图：读未改文件走 `base`，改文件触发 copy-up 写进 `upper`。

三个路径不能混：`work` 给 Agent 用，`upper` 给平台算 diff 用，`base` 谁都不能写。

```python
def try_merge(agent_branch, main_sha):
    changed = list_upper_files(agent_branch.upper)     # 只看上层，不遍历 50 万文件
    conflicts = []
    for f in changed:
        if file_changed_between(f, agent_branch.base_sha, main_sha):
            conflicts.append(f)
    if not conflicts:
        return fast_merge(agent_branch, main_sha)       # 文件无交集，快速合并
    return request_conflict_agent(agent_branch, main_sha, conflicts)  # 有交集，交给仲裁
```

三段说明。

第一行只遍历上层目录。这是“diff 便宜”的同一个原理——改动集合很小，遍历它花不了时间。

第二段判断“我改的文件，主干在这期间有没有被别人动过”。没有交集的可以直接合，有交集的才需要人（或 Agent）看。

最后一行不自动合。有交集的场景下让模型先出一个补丁、跑 CI，比直接覆盖安全。

*小结：这两段代码都在利用同一件事——改动集合很小；整个设计的效率都建立在它上面。*

---

### 七、面试时怎么答

这一节给一个“三层：隔离、看改动、合并”的答法。

> 🎯 **面试落点**：第一句说“只读共享基座 + CoW 上层”，然后马上补“diff 也便宜、合并要排队”。

**答题骨架，六句话**

1. 不克隆，只读共享基座：按 `commit_sha` 索引的只读镜像，含预编译缓存（`node_modules`、`.cargo`、Bazel cache），挂在本地 NVMe 或分布式只读存储。
2. 每个 Agent 用 OverlayFS（或 ZFS Clone）在 10ms 内建一个 UpperDir 可写层；读未改文件零拷贝，只有改过的文件写进去，磁盘从 200 GB 到几十 MB。
3. 实时 diff 直接遍历 UpperDir，不跑全局 `git status`；50 万文件不用管，只看那十几个改动文件，< 5ms。
4. 每轮单测通过打一个轻量目录快照，支持回到第 k 步之前。
5. 合并走 Merge Queue + 乐观 rebase：文件无交集直接合，有冲突拉 Conflict-Resolution Agent 生成补丁。
6. 合并后必须跑全量 CI 回归才入主干，因为模型生成的合并补丁可能语法对、语义错。

一分钟口述参考：

“不要克隆。集群底层维护按 commit_sha 索引的只读仓库镜像，里面不光有代码，还有预编译好的构建缓存，比如 node_modules、Cargo 缓存、Bazel cache；每个 Agent 启动时用 OverlayFS 建一个 UpperDir 可写上层，跟只读基座联合挂载，十毫秒左右就完成了。读没改过的文件命中只读层、零拷贝，只有它改的那十几个文件写进 UpperDir，所以磁盘占用从十个二十 G 变成几十 MB。因为改动都在 UpperDir 里，看实时 diff 不用跑 git status 遍历五十万个文件，直接遍历那个很小的上层目录就行，五毫秒以内推给前端。每一轮单测通过给 UpperDir 打一个轻量快照，能回退。合并这头用 Merge Queue 加乐观 rebase：文件没交集直接快速合；有冲突就拉起一个 Conflict-Resolution Agent，给它双方改动意图和上下文生成合并补丁，最后必须过全量 CI 回归门禁才允许进主干。”

加分的是这几句：说“预编译缓存共享是冷启动的关键，不只是代码共享”；说“diff 便宜是因为改动集合小，不是仓库小”；说“模型合并补丁必须配全量 CI，不能只跑各自的测试”；说“冲突仲裁不要让原 Agent 自己合，它有立场”。

听着不扎实的说法：说“用 git worktree 就够了”（git worktree 共享对象库但工作区仍是完整的）；说“用 Docker 每个 Agent 一个容器”却不提 20 GB 镜像复制；说“合并冲突让模型解一下”却不提门禁；不提预编译缓存。

**追问 1：OverlayFS 下 Agent 跑 git 会不会出问题？**

思路：会有坑。OverlayFS 对某些操作（rename 覆盖、link、某些 `stat` 字段）有已知的行为差异，git 的 index 在 copy-up 时可能和真实 inode 对不上。常见做法是在工作区里放一个独立 `.git`（或 gitdir 指向上层），避免在 overlay 上做复杂重命名；或者在创建时就把它当作“普通目录”用，最后再用 diff 生成提交。

**追问 2：10ms 建好，那冷启动真正的瓶颈在哪？**

思路：不在文件系统，在构建。代码在只读层、缓存也在只读层，但每个 Agent 的第一次编译/依赖解析仍要时间。解法是进一步共享构建产物（按内容寻址缓存）、并且把“热”的依赖（language server、测试 runner）预热进基座。

**追问 3：10 个 Agent 同时跑测试，CPU 够吗？**

思路：不够，所以需要调度层做配额和排队；每个 Agent 的测试是独立的进程/容器，有 cgroup 限额；CI 缓存共享但写入隔离。这部分和沙箱的问题重合（见 AGT-011）。

**追问 4：快照太多会不会爆磁盘？**

思路：会，所以快照按策略清理——保留最近 N 个 + 里程碑快照；每个快照只存 UpperDir 的增量，本身很小；但 Agent 长期不结束又不停快照，累积起来也不少，需要 TTL 与总配额。

*小结：这道题的实质是把“版本控制”的粒度下沉到文件系统层，让版本操作便宜到可以每次测试都做。*

---

### 八、常见误区

这一节收四个最容易理解错的地方。

**误区一：CoW 只是省磁盘。**

实际是：它还让“隔离”变得几乎零成本，从而让“建 10 个工作区”变成一个随手就能做的动作，也顺带让 diff 变便宜。

**误区二：`git worktree` 就能解决问题。**

实际是：git worktree 共享对象库，但每个工作区仍然是一份完整的工作树。50 万个文件的签名信息一样要维护，冷启动并不快。

**误区三：合并冲突交给模型解决最省事。**

实际是：没有 CI 门禁的模型合并，可能产出语法正确、语义错误的代码。模型只能作为生成器，不能作为终审。

**误区四：看 diff 用 `git status` 就行。**

实际是：在 50 万文件的仓库里，`git status` 是一次全量遍历；而 CoW 层的改动集合是天然的“已改文件清单”，不用去找。

*小结：四个误区都在同一个方向——把“能做到”当成“成本一样”，而这道题考的就是成本这一项。*

---

### 九、知识索引

这一节按知识地图的节点编号给这篇解析定位。

**所属位置**

- Track：`01.1 AI 应用与 Agent 系统工程`（[KA-N-000003](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000003)）
- Module：`01.1.10 Agent 运行时与执行`（[KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033)）

**前置节点**（读这篇之前应先有）

- `00.08 系统与计算`（[KA-N-000016](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000016)）：文件系统、挂载、写时复制。
- `01.1.06 多 Agent 系统`（[KA-N-000029](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000029)）：多 Agent 并行与职责划分。
- `01.1.16 AI 安全与防护`（[KA-N-000039](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000039)）：隔离边界与权限。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 01.1.10 Agent 运行时与执行 | [KA-N-000033](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000033) | 工作区生命周期、快照与回滚 |
| 01.1.06 多 Agent 系统 | [KA-N-000029](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000029) | 10 个并行 Agent 的隔离与合并 |
| 02.2.11 AI 存储与数据系统 | [KA-N-000085](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000085) | 只读镜像、增量层与快照存储 |
| 01.1.15 Agent 可观测性与可靠性 | [KA-N-000038](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000038) | 实时 diff、CI 门禁与合并审计 |
| 01.1.05 Agent 工作流与编排 | [KA-N-000028](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000028) | Merge Queue 与调度 |

**相邻节点**（读完可以接着看）

- `01.1.18 AI 应用部署`（[KA-N-000041](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000041)）：分布式只读存储与本地 NVMe 的部署形态。
- `01.1.14 AI 应用评测`（[KA-N-000037](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000037)）：合并后回归测试集怎么设计。

**相关题**

- [`AGT-005`](<../AGT/AGT-005_MCP 底层通信机制与多 Agent 并发改同一文件的冲突治理.md>) MCP 与并发改同一文件——同一类并发冲突，在单个仓库工作区里的版本。
- [`AGT-011`](<../AGT/AGT-011_代码执行类 Agent 的安全沙箱系统设计.md>) 代码执行沙箱——隔离与快照恢复的另一套实现。
- `CONC-004` 可持久化快照与断点续跑的流式迭代器——快照与版本管理。
- [`AGT-003`](<../AGT/AGT-003_你的 Multi-Agent 是不是过度设计？.md>) Multi-Agent 是否过度设计——先问该不该拆 10 个，再问怎么隔离。
- [`AGT-017`](<../AGT/AGT-017_Agent 架构选型与防失控.md>) 上下文压缩与防失控——Agent 在循环里改代码，工作区怎么兜住它的中间状态。
