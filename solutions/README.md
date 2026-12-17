# 可运行手撕代码与验证测试集

本目录收录从题库「手撕实现 / 工程底座」类解析中提取的**完整可运行 Python 实现**与配套 `pytest` 边界测试（架构与排障题中的机制片段与伪代码仍保留在对应 `questions/` 原文中）。

本目录代码采用 [GNU AGPL v3.0 or later](../LICENSE) 授权；文档与题目解析内容采用 **All Rights Reserved**（见根目录 [COPYRIGHT](../COPYRIGHT)），详细范围见仓库根目录 [README](../README.md)。

## 目录结构

- `cod/`：大模型核心算法与算子实现（GQA + KV Cache、DPO Ties、NumPy MHA、BPE Tokenizer、Tiled FlashAttention、Sparse MoE）
- `conc/`：高并发与失败路径控制（异步 DAG Tool Executor + 熔断、Singleflight LRU + TTL 缓存）
- `agt/`：Agent 运行时安全机制（污点追踪与连续认证网关）
- `emb/`：具身智能实时系统组件（无锁 SPSC 环形缓冲与多传感器时间戳插值对齐）
- `sys/`：平台与调度系统组件（多租户 LLM 请求赤字轮询 DRR 公平调度器）
- `sto/`：内存存储与事务组件（嵌套事务回滚 + Key 级 TTL 的 KV 引擎、Prefix Scan + 崩溃原子快照、版本树分支存储）
- `tests/`：覆盖数值等价性、并发取消保护、防重放与边界条件的单元测试

## 本地运行

```bash
pip install -r solutions/requirements.txt
pytest solutions/tests -v
```

如果只运行不依赖 PyTorch / NumPy 的纯标准库并发与工程测试：

```bash
pytest solutions/tests/test_stdlib_modules.py -v
```
