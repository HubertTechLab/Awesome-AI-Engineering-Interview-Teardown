# AI Engineering Interview Teardowns · 大厂 AI & 工程面试题深度逐题解析

> **拒绝背诵式八股文，用工程边界、失效场景与可运行代码拆穿高频面试考题。**

本仓库是 **HubertTechLab** 开源计划中的**面试题库与逐题深度解析**板块：持续跟踪一线互联网大厂与前沿 AI Lab 在 **Agent 系统工程、大模型算法与后训练、推理引擎 / AI Infra、RAG 与评测、具身智能、以及模型算子与高并发手撕** 等方向的真实高频考题。

- 📚 **全库总览**：共收录 **108** 道题目，覆盖 **13** 个技术方向，当前 **108 题已全部完成九段式深度解析**。
- 🧪 **真跑可验**：核心手撕实现已提取为独立 Python 模块并附带 `pytest` 边界测试（见 [`solutions/`](solutions/README.md)）。
- 🗺️ **知识图谱联动**：每篇解析第九节均已标注并直连 **[AI Engineering Knowledge Atlas](https://github.com/HubertTechLab/AI-Engineering-Knowledge-Atlas)** 永久节点（`KA-N-xxxxxx`），点击即可跳转至[在线交互版知识地图](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/)对应节点；相关题支持站内相对跳转。
- 📄 **许可与版权**：代码采用 [AGPL-3.0-or-later](LICENSE)（衍生分发或网络服务须开源）；文档内容采用 **All Rights Reserved**（保留所有权利，未经书面许可禁止转载、改编与商用，详见 [COPYRIGHT](COPYRIGHT)）。

<p align="center">
  <img src="./assets/wechat-qr.png" alt="公众号二维码" width="200" />
</p>
<p align="center">欢迎关注我的关注公众号，获取更多更新和深度拆解</p>

---

## ✨ 每道题怎么拆？（九段式工程解析）

我们不写“先背定义、再列一二三点”的八股汇总，所有已解析题目严格按九段式工程框架拆解：

```text
1. 这题在问什么（一句话看懂核心考察点）
2. 先看一个真实翻车场景（让隐蔽失效变得可感）
3. 一步步推出方案（当前怎么做 → 哪里会崩 → 所以加什么 + Mermaid 流程）
4. 关键概念讲透（用对比表讲清边界，而非抄概念定义）
5. 举例走一遍（正常 / 反例 / 边界三例实推）
6. 代码实现（手撕题提供完整可运行代码；架构题保留核心机制片段）
7. 面试时怎么答（一分钟口述骨架 + 加分/减分说法 + 3~5 个连环追问）
8. 常见误区（误区 → 实际是 → 为什么）
9. 知识索引（挂接 Knowledge Atlas 节点编号与前后置/关联题）
```

---

## 📊 题库方向与当前进度

> 完整 108 题索引见 👉 **[题目编号总表](docs/00_编号总表.md)** ｜ 编号与编写规范见 **[编号与文档规范](docs/00_编号规则.md)**

### 第一梯队：已全量或主体完成深度解析（推荐优先阅读）

| 方向码 | 技术方向 | 题库目录 | 进度 | 代表题目直达 |
| :---: | :--- | :--- | :---: | :--- |
| **`AGT`** | **Agent 工程与架构** | [`questions/AGT/`](questions/AGT/) | **18 / 18 ✅** | [AGT-001 Workflow 与 Agent 边界/持久化](<questions/AGT/AGT-001_Workflow 与 Agent 的边界划分、状态持久化及防死循环设计.md>) · [AGT-014 污点追踪安全网关](<questions/AGT/AGT-014_带污点追踪与连续认证的 Agent 工具调用安全网关.md>) |
| **`EMB`** | **具身智能与机器人** | [`questions/EMB/`](questions/EMB/) | **15 / 15 ✅** | [EMB-001 VLA Action Chunking](<questions/EMB/EMB-001_VLA 模型中的 Action Chunking 与快慢系统架构权衡.md>) · [EMB-009 SPSC 无锁环形队列与时间对齐](<questions/EMB/EMB-009_机器人多传感器硬件时间戳对齐与无锁环形队列.md>) |
| **`COD`** | **手撕 · 算法与模型实现** | [`questions/COD/`](questions/COD/) | **13 / 13 ✅** | [COD-001 GQA + KV Cache](<questions/COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md>) · [COD-010 Online Softmax & FlashAttention](<questions/COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md>) |
| **`CONC`** | **手撕 · 并发与失败路径** | [`questions/CONC/`](questions/CONC/) | **10 / 10 ✅** | [CONC-001 异步 DAG 执行器与熔断](<questions/CONC/CONC-001_支持并发限流、熔断与 DAG 依赖编排的异步 Tool Executor.md>) · [CONC-009 Singleflight LRU 缓存](<questions/CONC/CONC-009_分布式推理缓存 LRU + TTL + 异步 Singleflight 防击穿引.md>) |
| **`INF`** | **推理引擎与算力优化** | [`questions/INF/`](questions/INF/) | **10 / 10 ✅** | [INF-004 GPU 算子优化与访存重叠](<questions/INF/INF-004_GPU 算子优化核心.md>) |
| **`RAG`** | **检索与知识库工程** | [`questions/RAG/`](questions/RAG/) | **6 / 6 ✅** | [RAG-001 高并发实时更新一致性与雪崩](<questions/RAG/RAG-001_高并发 RAG 知识库实时更新的一致性与雪崩难题.md>) |
| **`EVL`** | **评测与模型安全** | [`questions/EVL/`](questions/EVL/) | **7 / 7 ✅** | [EVL-001 检测推理模型 CoT 是否忠实](<questions/EVL/EVL-001_如何检测推理模型的 CoT 是否忠实？.md>) · [EVL-005 欺骗性对齐与评测感知](<questions/EVL/EVL-005_欺骗性对齐与评测感知检测.md>) |
| **`SYS`** | **平台、网关与分布式系统** | [`questions/SYS/`](questions/SYS/) | **7 / 7 ✅** | [SYS-001 Token 级限流与流式计费](<questions/SYS/SYS-001_全球分布式 LLM API 的 Token 级限流与流式计费系统设计.md>) · [SYS-004 DRR 公平调度器](<questions/SYS/SYS-004_多租户 LLM 请求的赤字轮询公平调度器.md>) |
| **`TRN`** | **千卡训练集群与调试** | [`questions/TRN/`](questions/TRN/) | **6 / 6 ✅** | [TRN-002 PyTorch 静默 Bug](<questions/TRN/TRN-002_揪出 PyTorch 训练脚本中的 4 个静默 Bug.md>) · [TRN-004 ZeRO-3 显存通信定量](<questions/TRN/TRN-004_3D 并行与 FSDP ZeRO-3 的显存-通信定量分析.md>) |
| **`PFT`** | **大模型后训练与对齐** | [`questions/PFT/`](questions/PFT/) | **6 / 6 ✅** | [PFT-004 Test-Time Compute 三范式对比](<questions/PFT/PFT-004_Test-Time Compute Scaling 三大范式的算力效率对比与选型.md>) · [PFT-006 全线性 LoRA 与多租户服务](<questions/PFT/PFT-006_参数高效微调的深度拷打.md>) |
| **`FIN`** | **终面压力面与工程取舍** | [`questions/FIN/`](questions/FIN/) | **6 / 6 ✅** | [FIN-001 长上下文与 RAG](<questions/FIN/FIN-001_长上下文越来越便宜，RAG 是不是已经死了？.md>) · [FIN-003 上线前安全漏洞与底线](<questions/FIN/FIN-003_上线前一周发现隐蔽安全漏洞，老板催发版怎么办？.md>) |
| **`STO`** | **手撕 · 内存存储与事务** | [`questions/STO/`](questions/STO/) | **3 / 3 ✅** | [STO-001 嵌套事务与 TTL 的 KV 引擎](<questions/STO/STO-001_支持嵌套事务回滚 + Key 级 TTL的内存 KV 引擎.md>) · [STO-003 版本树分支存储](<questions/STO/STO-003_支持任意深度嵌套回滚与并发隔离的内存版本树存储.md>) |
| **`REC`** | **搜广推与生成式推荐** | [`questions/REC/`](questions/REC/) | **1 / 1 ✅** | [REC-001 生成式推荐的范式颠覆与落地痛点](<questions/REC/REC-001_生成式推荐的范式颠覆与落地痛点.md>) |

---

## 💻 可运行手撕代码与验证测试（`solutions/`）

架构与排障题中的机制说明片段（如状态机循环护栏伪代码）保留在原文 Markdown 中；针对需要动手实现的**手撕编程题**，我们已提取 **14 个完整可运行 Python 模块**至 [`solutions/`](solutions/README.md)，并配套了覆盖数值等价性、并发取消隔离与防重放的单元测试：

- **算法与算子（`solutions/cod/`）**：[GQA + KV Cache](solutions/cod/cod_001_gqa_attention.py) · [DPO Loss (含 Ties)](solutions/cod/cod_002_dpo_loss.py) · [纯 NumPy MHA](solutions/cod/cod_003_numpy_mha.py) · [Byte-Level BPE](solutions/cod/cod_004_bpe_tokenizer.py) · [Tiled FlashAttention](solutions/cod/cod_010_flash_attention.py) · [Sparse MoE Routing](solutions/cod/cod_012_moe_routing.py)
- **并发与系统（`solutions/conc/` · `solutions/sys/`）**：[异步 DAG Tool Executor](solutions/conc/conc_001_async_tool_executor.py) · [Singleflight LRU + TTL 缓存](solutions/conc/conc_009_singleflight_cache.py) · [多租户 DRR 公平调度器](solutions/sys/sys_004_drr_scheduler.py)
- **Agent 安全与具身（`solutions/agt/` · `solutions/emb/`）**：[污点追踪连续认证网关](solutions/agt/agt_014_taint_gateway.py) · [无锁 SPSC 队列与传感器时间同步](solutions/emb/emb_009_sensor_sync.py)
- **内存存储与事务（`solutions/sto/`）**：[嵌套事务回滚 + Key 级 TTL 的 KV 引擎](solutions/sto/sto_001_tx_ttl_kv.py) · [Prefix Scan + 崩溃原子快照](solutions/sto/sto_002_prefix_scan_snapshot.py) · [版本树分支存储](solutions/sto/sto_003_branching_version_tree.py)（`sto` 30 条边界测试，全库 48 条测试全部通过）

本地一键运行测试：

```bash
pip install -r solutions/requirements.txt
pytest solutions/tests -v
```

---

## 🗂️ 仓库结构

```text
.
├── README.md                  # 仓库门面、阅读入口与进度看板
├── LICENSE                    # AGPL-3.0-or-later：代码许可
├── COPYRIGHT                  # All Rights Reserved：文档内容版权声明
├── .gitignore                 # 忽略缓存、虚拟环境与系统文件
├── .github/workflows/test.yml # CI：Python 3.12 CPU 环境运行 pytest
├── docs/
│   ├── 00_编号总表.md          # 全量 108 题索引表与直达链接
│   └── 00_编号规则.md          # 编号规则、九段式结构与视觉语法约定
├── questions/                 # 按 13 个方向码拆分的逐题 Markdown 文档
│   ├── AGT/  COD/  CONC/  EMB/  EVL/  FIN/
│   └── INF/  PFT/  RAG/  REC/  STO/  SYS/  TRN/
└── solutions/                 # 从手撕题提取的独立可运行 Python 实现与 pytest 单测
    ├── agt/  cod/  conc/  emb/  sto/  sys/
    └── tests/                 # 48 条 pytest 边界测试
```

---

## 📄 License 与版权

本仓库采用**按内容类型区分的许可与版权安排**，版权归 **HubertTechLab (2026)** 所有。

| 适用范围 | 许可 / 版权状态 | 核心权利与义务 |
|---|---|---|
| `solutions/` 下的 Python 实现与测试、`.github/workflows/` 配置，以及文章中的代码块 | [GNU AGPL v3.0 or later](LICENSE) | 可自由使用、修改和分发（包括商业使用）；但分发衍生作品或通过网络向用户提供服务时，必须以同一协议公开对应的完整源码；按“现状”提供，不附带担保 |
| `questions/`、`docs/`、`README.md` 等文字内容、表格与图表（不含代码块） | **All Rights Reserved**（[COPYRIGHT](COPYRIGHT)） | 保留所有权利；未经作者事先书面许可，禁止复制、转载、发行、改编、翻译、汇编、镜像与任何商业使用；法律规定的合理使用、法定许可与简短引用除外 |
| 品牌名称、Logo 与 “HubertTechLab” 标识 | 保留所有权利 | 未经书面许可，不得用作商标、背书或商品来源标识 |

补充说明：

- **公开可见不等于授权**：本仓库公开可见不代表授予复制、转载、改编、翻译、汇编或商用许可；如需上述使用或商业授权，请通过 [作者 GitHub 主页](https://github.com/HubertTechLab) 联系。
- **简短引用**：在法律规定的合理引用范围内，欢迎注明出处（本仓库链接与题号）引用内容；不得删减署名或歪曲原意。
- **免责声明**：所有内容均按“现状”提供，不附带任何明示或暗示的担保；使用者的合规与商用判断由使用者自行承担。

---

## 🔗 HubertTechLab 生态关联

- **HubertTechLab 主页**：[https://github.com/HubertTechLab](https://github.com/HubertTechLab)
- **AI Engineering Knowledge Atlas（知识地图）**：已开源 👉 [GitHub 仓库](https://github.com/HubertTechLab/AI-Engineering-Knowledge-Atlas) · [在线交互版（GitHub Pages）](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/)，本仓库解析第 9 节中的 `KA-N-xxxxxx` 均可直接跳转对应知识节点。
- **Awesome AI Engineering Projects**：🚧 筹备中
