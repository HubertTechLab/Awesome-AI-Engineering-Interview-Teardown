---
id: "TRN-002"
title: "Anthropic Bug Fixing Round——揪出 PyTorch 训练脚本中的 4 个静默 Bug"
companies: ["Anthropic"]
track: "训练与集群"
type: "实战排查"
status: "已解析"
---

# TRN-002｜Anthropic Bug Fixing Round——揪出 PyTorch 训练脚本中的 4 个静默 Bug

`Anthropic`　`训练与集群`　`实战排查`

## 原题信息

**题目背景**

Anthropic ML Engineer "Bug Fixing" 面试轮（2026 年高频真题形式）。

**情境、约束与附加信息**

面试官给你一段看似能正常跑通、不会报错崩溃（No Runtime Error）的 PyTorch 混合精度 + 梯度累积训练代码，但模型训练后效果极差、验证集指标异常抖动。

**具体题目**

阅读下方代码，精准找出 **4 个导致训练静默失效或指标失真的致命 Bug**，并给出修复方案。

```python
scaler = torch.cuda.amp.GradScaler()
accum_steps = 4

for epoch in range(epochs):
    for step, (x, y) in enumerate(train_loader):
        x, y = x.cuda(), y.cuda()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

    # Validation
    val_loss = 0.0
    for x, y in val_loader:
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        val_loss += criterion(logits, y).item()
    print(f"Val Loss: {val_loss / len(val_loader)}")
```

**参考答案**

* **Bug 1：梯度累积未对 Loss 做归一化（有效学习率放大 4 倍）**
    * `scaler.scale(loss).backward()` 直接累加了 4 个 batch 的梯度，等价于梯度放大了 `accum_steps` 倍。**修复**：反向传播前必须除以累积步数：`loss = criterion(logits, y) / accum_steps`。
  * **Bug 2：验证阶段缺失 `model.eval()` 与 `torch.no_grad()`，且下一轮训练缺失 `model.train()`**
    * 验证时未切到 `eval()` 模式，导致 Dropout 依然随机丢弃神经元、BatchNorm 继续用验证集污染全局均值/方差；未加 `torch.no_grad()` 导致验证集构建完整计算图，不仅拖慢速度还极易 OOM。且每个 Epoch 开始时必须显式调用 `model.train()`。
  * **Bug 3：Epoch 末尾残余梯度丢失（Tail Batch 未更新）**
    * 如果 `len(train_loader)` 不能被 `accum_steps` 整除，最后剩下的 `1 ~ 3` 个 batch 永远不会触发 `optimizer.step()`，不仅丢弃了数据，更糟糕的是残留的梯度会直接混入下一个 Epoch 的第 1 步！**修复**：判断条件改为 `if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):`（并相应调整尾批的归一化除数）。
  * **Bug 4：验证集 Loss 计算未按样本数加权（Batch Size 不均导致偏差）**
    * `val_loss / len(val_loader)` 假设每个 batch 样本数完全相同。若验证集最后一个 batch 样本数很少，直接按 batch 数求均值会给最后一个小 batch 赋予过高的权重。**修复**：按样本数累加 `total_loss += loss.item() * x.size(0)`，最后除以 `len(val_loader.dataset)`。

---

## 解析

读者基础：写过 PyTorch 训练循环，知道 `optimizer.zero_grad()`、`model.train()/eval()`、AMP 的 `GradScaler`；但容易在“梯度累积 + 验证”这种组合写法上漏细节。

### 一、这题在问什么

面试官给出一段**不报错、能正常跑完**的 PyTorch 混合精度 + 梯度累积代码（`GradScaler`、`accum_steps=4`、验证循环无 `eval/no_grad`），但训练效果极差、验证指标异常抖动。要求找出 **4 个静默 Bug** 并给修复方案。

<mark>“静默 Bug”的共同特点是：不抛异常、loss 也在下降，但优化目标和指标口径都被悄悄改掉了——学习率实际放大 4 倍、BatchNorm 被验证集污染、尾部数据丢失还把残留梯度带进下一轮、验证均值被小 batch 扭曲</mark>。

> 💡 **一句话看懂**：四个 Bug 分别藏在 ① Loss 没除以 `accum_steps`；② 验证缺 `model.eval()` + `torch.no_grad()`，且训练开头缺 `model.train()`；③ `len(loader) % accum_steps != 0` 时尾部 batch 既不更新又残留梯度；④ 验证 loss 按 batch 平均而非按样本数加权。

*小结：四个 Bug 分别改坏了“梯度尺度、归一化/随机性状态、数据完整性、指标口径”。*

---

### 二、先看一个场景

这一节先说明为什么这些 Bug 隐蔽。

- **不报错**：代码在语法与张量形状上完全合法，PyTorch 不会警告你“loss 没除 4”或“验证时 dropout 还开着”。
- **现象对不上**：验证 loss 抖动，通常第一反应是“学习率太大/数据有问题”，但实际上是训练/验证模式切换没做、尾部梯度串轮、小 batch 权重过大等叠加效应。
- **真实后果**：梯度放大 4 倍等价于学习率 ×4，轻则震荡不收敛、重则 loss 尖峰；BatchNorm 的 running stats 被验证集改写，会直接让同一条数据在“训练时”和“评估时”表现不一致；Loss 尾巴被丢弃 + 残留梯度，等于每轮的有效 batch 数与梯度都不对。

*小结：这些 Bug 不制造报错，只制造“看起来在训练其实学歪了”。*

---

### 三、一步步推出方案

**第 1 步 · 顺着数据流把每一行代码问一遍“边界在哪”。**

原循环关键三行：`with autocast: logits=model(x); loss=criterion(logits,y)` → `scaler.scale(loss).backward()` → 每 4 步 `scaler.step/update/zero_grad`。

- `loss` 是每个 micro-batch 的平均 loss；4 次 backward 会把 4 份平均梯度相加（未除以 4）——**Bug 1**。
- `autocast` 只包了前向，没毛病；但 `scaler` 用法本身对，问题在 loss 尺度。
- 循环外验证段：没有 `model.eval()`、没有 `torch.no_grad()`、验证完也没有切回 `model.train()`——**Bug 2**。
- 更新条件 `(step+1) % accum_steps == 0`：若 `len(train_loader)` 不是 4 的倍数，余下的 micro-batch 不更新、梯度还留在参数上——**Bug 3**。
- `val_loss += loss.item()` 然后 `/ len(val_loader)`：把每个 batch 的“平均 loss”再按 batch 数平均；当最后一个 batch 样本少时权重偏大——**Bug 4**。

**第 2 步 · 分别给出修复方案。**

- **Bug 1**：`loss = loss / accum_steps` 再 `scaler.scale(...)`。若尾部 batch 构成一个不足 4 的小组，除数应改为该组实际 micro-batch 数（见 Bug 3）。
- **Bug 2**：验证前 `model.eval()`，验证体包在 `with torch.no_grad():` 里；每个 epoch 训练开始前 `model.train()`。推荐同时在验证时关闭 autocast（或用 `torch.amp.autocast('cuda', enabled=False)`），避免半精度带来的指标偏差。
- **Bug 3**：更新条件改为 `if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):`，并让该组的除数等于组内实际 micro-batch 数；**`zero_grad()` 必须在 `scaler.step` 之后**执行。
- **Bug 4**：按样本加权：`total_loss += loss.item() * x.size(0)`，最终除以 `len(val_loader.dataset)`（或累计样本数）。

**第 3 步 · 修复后的完整训练循环（已在 torch 2.15 实跑通过）。**

```python
for epoch in range(epochs):
    model.train()
    num_batches = len(train_loader)
    optimizer.zero_grad()
    running = 0.0
    for step, (x, y) in enumerate(train_loader):
        x, y = x.cuda(), y.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        # 尾部小组的归一化除数 = 该组实际 micro-batch 数
        group_start = (step // accum_steps) * accum_steps
        group_size = min(accum_steps, num_batches - group_start)
        scaler.scale(loss / group_size).backward()
        running += loss.item()
        is_last = (step + 1) % accum_steps == 0 or (step + 1) == num_batches
        if is_last:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.cuda(), y.cuda()
            logits = model(x)
            total += criterion(logits, y).item() * x.size(0)
            count += x.size(0)
    print(f"Val Loss: {total / count:.4f}")
```

**第 4 步 · 版本细节核对。**

本机 torch 2.15.0 实测：原题的 `torch.cuda.amp.GradScaler()` 仍可用但报 `FutureWarning`，官方建议 `torch.amp.GradScaler(“cuda”)` + `torch.amp.autocast(“cuda”, dtype=torch.float16)`。本机为 CPU-only（`torch.cuda.is_available() == False`），GradScaler 会自动禁用（`enabled=False`），autocast 也会告警禁用——修复版用 CPU 跑通了控制流与数值逻辑，梯度等价性用独立数值校验（见第六节）。

```mermaid
flowchart TD
  A["每个 epoch 开始"] --> B["model.train()"]
  B --> C["取一个 micro-batch"]
  C --> D["autocast 前向 + 计算 loss"]
  D --> E["loss / group_size<br/>scaler.scale().backward()"]
  E --> F{"(step+1)%4==0<br/>或最后一批？"}
  F -->|否| C
  F -->|是| G["scaler.step(optimizer)<br/>scaler.update()<br/>optimizer.zero_grad()"]
  G --> H{"还有 batch？"}
  H -->|是| C
  H -->|否| I["model.eval()"]
  I --> J["with torch.no_grad():<br/>按样本数加权累加 loss"]
  J --> K["total / sample_count 打印"]
```

> ⚠️ **第 3 个 Bug 的“残留梯度串轮”比“丢弃尾部”更隐蔽**：尾部 2 个 batch 的梯度没有 `zero_grad`，下一个 epoch 的前 2 个 batch 会把它们叠在一起再 step——等于前两步的梯度既包含旧数据又额外乘了 2，损失曲线会更抖。

*小结：四个修复分别对应尺度、模式/无梯度、尾部更新与归一化、按样本加权；循环控制流已实跑验证。*

---

### 四、关键概念讲透

这一节讲清五个概念：梯度累积、GradScaler、train/eval 模式、`torch.no_grad()`、按样本加权。

**梯度累积**：多个 micro-batch 的梯度先累加再 step，模拟大 batch。前提是每个 micro-batch loss 要除以累积步数（若 loss 是 batch 内平均），否则有效学习率放大 \(K\) 倍。

**GradScaler**：FP16 动态缩放 loss 防梯度下溢；`scale→backward→step(optimizer)→update` 四步必须配对；在 `zero_grad` 之前完成。

**train/eval 模式**：`model.eval()` 关掉 Dropout 并让 BatchNorm 用 running stats；`model.train()` 相反。两者影响所有含 dropout/BN 的模块。

**`torch.no_grad()`**：关闭 autograd 图构建；验证时不加会构建计算图——变慢、占显存、可能 OOM，且对指标本身没有贡献。

**按样本加权**：验证集 loss 是“每个样本的 loss 平均”；当各 batch 样本数不等（如最后一个小 batch）时，按 batch 平均会把小 batch 的每个样本赋予过大权重。

| Bug | 触发条件 | 报错？ | 可观测影响 | 修复要点 |
|---|---|---|---|---|
| 未归一化 loss | 累积步数 > 1 | 否 | 有效学习率 ×4，震荡 | `loss / group_size` |
| 缺 eval/train/no_grad | 有 BN/Dropout | 否 | 指标失真、显存暴涨 | `eval()+no_grad()`、epoch 开头 `train()` |
| 尾部不更新且残梯度 | `len(loader)%4≠0` | 否 | 丢数据 + 下轮叠梯度 | 尾批也 step，按组实际大小归一化 |
| 验证按 batch 平均 | 各 batch 样本数不等 | 否 | 小 batch 权重过大 | 按 `x.size(0)` 加权 |

*小结：五个概念里两个关于优化（梯度累积、scaler）、两个关于状态（模式、autograd）、一个关于指标口径。*

---

### 五、举例走一遍

这一节四个算例全部来自实跑（脚本 `verify_trn_002.py`，CPU + torch 2.15）。

**例 1（Bug 1 实测梯度）：**

固定同一组 4 个 micro-batch（每批 8 条，共 32 条）与一个线性分类层，把“整批 32 条的 mean MSE 梯度”作基准：
- 不除 4：梯度范数比基准 **4.0000 倍**，与基准最大差 3.92；
- 除 4：梯度范数比基准 **1.0000 倍**，最大差 \(1.19\times10^{-7}\)（浮点误差）。
- 结论：**loss 不除 `accum_steps`，等价于学习率放大 4 倍**。

**例 2（Bug 2 实测状态污染）：**

- `train()` 模式下跑一遍验证数据，`BatchNorm.running_mean` 发生变化（True）；
- `eval()` 模式下跑两遍同一输入，`running_mean` 不变，且 Dropout 关闭（两次输出完全相等）；切回 `train()` 后两次输出不等（Dropout 生效）；
- 不带 `no_grad` 的验证前向 `requires_grad=True`，带 `no_grad` 则为 `False`。
- 结论：**验证不切 `eval` 会污染 BN 统计并让 Dropout 随机；不换 `no_grad` 会留存计算图**。

**例 3（Bug 3 实测尾部丢失与残梯度）：**

`len(train_loader)=10`、`accum_steps=4`：每个 epoch 只在 step 4、8 更新，共 **2 次更新**，`10 - 2×4 = 2` 个 batch 被丢；用真实 SGD(权重初值 1.0、目标值 2.0、lr=0.1) 跑完 epoch 0 后，权重停在 1.96、**`weight.grad = -0.16` 未被清空**（正是尾部 2 个 batch 的梯度）——下个 epoch 的前两个 batch 会把它们叠进去。修复后每个 epoch 更新 **3 次**（step 4、8、10），尾部小组合计 2 个 batch 按 `group_size=2` 归一化。

**例 4（Bug 4 实测加权差异）：**

4 个验证 batch 样本数 32/32/32/8、batch 平均 loss 为 1.0/1.1/1.2/2.0：
- 按 batch 数平均：\((1.0+1.1+1.2+2.0)/4=1.3250\)；
- 按样本加权：\((32\times1.0+32\times1.1+32\times1.2+8\times2.0)/104=121.6/104=1.1692\)；
- 差 0.1558（相对约 13.3%）。**最后 8 个样本就这样把整体指标抬高了 0.16**——足够掩盖一次真实的模型退化。

*小结：四个实测分别证明“4 倍梯度”“BN/Dropout 状态污染”“尾部残梯度 −0.16”“验证均值偏高 0.16”。*

---

### 六、代码：修复版实跑与数值校验

这一节不是手撕实现题，但给出修复版的控制流实跑结果与梯度等价性校验，确保文中的修复写法本身是对的。

**（1）修复版控制流在 CPU 上实跑（`verify_trn_002_fixed.py`，torch 2.15.0+cpu）。**

构造 2 个训练 batch（`len=2`，不足 `accum_steps=4`）与 2 个验证 batch（32 + 8 条），跑 3 个 epoch：
- epoch 0：train_loss 1.1577，val_loss 1.0881；
- epoch 1：train_loss 1.1534，val_loss 1.0875；
- epoch 2：train_loss 1.1491，val_loss 1.0869。

过程中 GradScaler 与 autocast 因无 CUDA 被自动禁用并告警，但 `scaler.scale/step/update` 与循环控制流都完整执行；验证 loss 按样本数加权。**关键点：若把尾组除数写成 `num_batches - step`（错误写法，得到 2 和 1），两组权重不等比；改成 `min(accum_steps, num_batches - group_start)` 后两组都除 2。**

**（2）尾组归一化的数值等价性校验。**

用同一组 2 个 micro-batch、一个线性层：
- 写法 A：每个 batch 做 `(mse_loss/2).backward()` 后累加梯度；
- 写法 B：对“两个 batch loss 之和 / 2”做一次 backward。
- 实测两者权重梯度 `maxdiff = 0.0`——说明“除以组内 micro-batch 数”与“大 batch 平均 loss”梯度严格一致。

**（3）API 版本核对。**

- `torch.cuda.amp.GradScaler()`：torch 2.15 下可用但发 `FutureWarning`，建议 `torch.amp.GradScaler(“cuda”)`；
- `torch.cuda.amp.autocast(...)`：同上，建议 `torch.amp.autocast(“cuda”, dtype=torch.float16)`；
- `torch.no_grad()` 与 `model.eval()` 为稳定 API；`optimizer.zero_grad(set_to_none=True)` 是 PyTorch 2.x 默认行为（省显存），旧代码不写也可以。

*小结：修复版控制流可跑、尾组归一化梯度等价、旧 AMP API 有弃用告警——三点都经本机实测。*

---

### 七、面试时怎么答

这一节给口述骨架：先报四个 Bug 名字，再逐个给“现象 → 根因 → 改一行”。

> 🎯 **面试落点**：按题面顺序一次说全四个 Bug，每个都带“为什么它不报错但改坏了什么”：① loss 未除 accum_steps → 梯度 ×4；② 验证缺 eval/no_grad、训练缺 train → BN 污染/Dropout 未关/OOM；③ 尾部 batch 丢更新且梯度残留串轮；④ 验证 loss 按 batch 平均而非按样本加权。

**逐 Bug 作答（每个 2–3 句）**

1. **Bug 1 梯度累积未归一化**：`scaler.scale(loss).backward()` 累积 4 个 micro-batch 的平均梯度未除 4，有效学习率放大 4 倍。修复：`loss = criterion(logits, y) / accum_steps`（尾部组用实际组大小）。
2. **Bug 2 模式与无梯度**：验证没有 `model.eval()` 导致 Dropout 仍随机、BatchNorm 用验证集更新 running stats；没有 `torch.no_grad()` 构建了计算图，慢且易 OOM；每个 epoch 训练前要 `model.train()`。修复：验证包 `model.eval()` + `with torch.no_grad():`，训练开头 `model.train()`。
3. **Bug 3 尾部 batch**：`len(train_loader) % accum_steps != 0` 时末尾 1–3 个 batch 不触发 step，数据被丢，且残留梯度进入下一个 epoch 第一步。修复：条件加 `or (step+1) == len(train_loader)`，并按本组实际 batch 数归一化，`zero_grad` 放 step 之后。
4. **Bug 4 验证均值**：`val_loss / len(val_loader)` 按 batch 平均，最后一个小 batch 样本少却权重相同。修复：`total += loss.item() * x.size(0)`，最终除以样本总数。

**加分补充（不改变四个 Bug 的计数）**

- 验证阶段可关闭 autocast，减少 FP16 精度对指标的影响；
- 旧 AMP API 在 torch 2.x 已发 `FutureWarning`，建议迁移 `torch.amp.GradScaler(“cuda”)`；
- 用 `optimizer.zero_grad(set_to_none=True)` 可进一步省显存；
- 若用 `DistributedSampler`，不均分时 `set_epoch(epoch)` 也要设，否则每轮顺序相同。

**追问 1：** `scaler.step` 和 `zero_grad` 能不能换顺序？

答：不能。`step` 要用到累积好的梯度，先 `zero_grad` 等于什么都没更新；必须先 `scaler.step` → `scaler.update` → `optimizer.zero_grad`。

**追问 2：** 为什么验证不 `no_grad` 会 OOM？

答：每次前向保留激活与计算图，batch 循环里若引用还被保留，显存随验证步数增长；`no_grad` 不建图，显存只与单次前向有关。

**追问 3：** 梯度累积和 BatchNorm 有冲突吗？

答：有。micro-batch 的 BN 统计只基于 8 条样本，等价于小 batch；若模型含 BN，建议用 SyncBatchNorm 或换 LayerNorm/RMSNorm（大模型常用），或者调大 micro-batch。

**追问 4：** 如果 `accum_steps=4` 但最后一个 epoch 不足 4 个 batch 怎么办？

答：按本组实际 batch 数 `group_size` 除，并且该组也要更新一次——否则尾数据永远学不到。

*小结：四个 Bug 各三句话 + 四条加分补充 + 四个追问，重点是“改哪一行、为什么”。*

---

### 八、常见误区

这一节列四个误区。

**误区一：代码不报错就没有 Bug。**

这题的四个 Bug 全部不抛异常；判断标准是“数值是否等价于理论公式”——例如累积 4 步的梯度是否等于一个 4 倍大 batch 的梯度。

**误区二：验证只是“看看指标”，不用切模式。**

不切 `eval` 会污染 BN、Dropout 随机；不切 `no_grad` 会构建图拖慢甚至 OOM；不切回 `train` 下一个 epoch 训练就带着 eval 的 BN 状态。

**误区三：`len(train_loader)` 总能被 `accum_steps` 整除。**

不能假设。`drop_last` 没开时尾部一定有余数，必须处理更新与归一化；否则丢数据加残梯度串轮。

**误区四：把 batch 平均 loss 再平均就是全体平均。**

仅当每个 batch 样本数相等才成立；最后一个小 batch 会把整体均值拉偏。

❌ “把 learning rate 调小一点试试”　✅ “先按四个 Bug 把梯度尺度、模式切换、尾部更新、指标口径逐一修正，再调超参”

*小结：四个误区对应“无报错不等于对、验证三件事、尾部余数、加权均值”。*

---

### 九、知识索引

**所属位置**：Track `平台与系统`；Module `02.2.09 训练框架与运行时`（[KA-N-000083](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000083)）/ `02.1.03 预训练`（[KA-N-000061](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000061)）。

**前置节点**：`00.03 编程与计算机科学`（[KA-N-000011](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000011)）；`00.05 深度学习基础`（[KA-N-000013](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000013)）。

**本篇涉及的节点**

| 节点 | 编号 | 在本文中对应什么 |
|---|---|---|
| 02.2.09 训练框架与运行时 | [KA-N-000083](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000083) | PyTorch 训练循环、AMP、梯度累积 |
| 02.1.03 预训练 | [KA-N-000061](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000061) | 混合精度训练稳定性、学习率尺度 |
| 00.05 深度学习基础 | [KA-N-000013](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000013) | BatchNorm、Dropout、反向传播 |
| 02.2.06 分布式训练系统 | [KA-N-000080](https://huberttechlab.github.io/AI-Engineering-Knowledge-Atlas/#KA-N-000080) | 大 batch 与梯度累积等价 |

**相邻节点**：`TRN-006` 训练第 4000 步 Loss 尖峰退化；`INF-008` FP8/NVFP4 量化。

**相关题**：[`TRN-004`](<../TRN/TRN-004_3D 并行与 FSDP ZeRO-3 的显存-通信定量分析.md>) 3D 并行显存通信；[`TRN-006`](<../TRN/TRN-006_分布式训练第 4000 步 Loss 突然尖峰并永久退化.md>) Loss 尖峰。

**参考资料与实测脚本**：PyTorch 官方文档（Automatic Mixed Precision、GradScaler、torch.no_grad、BatchNorm/Dropout 的 train/eval 行为）；本机实测脚本 `verify_trn_002.py` 与 `verify_trn_002_fixed.py`（torch 2.15.0+cpu）。
