# COPE-MIP: 面向 SCI 一区水准的科学问题重构

## 0. 总体判断

当前 COPE-MIP 的研究方向是合理的，并且具备冲击 SCI 一区论文的潜力。它的核心价值在于：把 MIP-Editor 中的 influential path editing 从“相关性路径选择”推进到“跨模态因果路径识别与保持能力约束下的编辑”。

但原始表述仍偏向方法描述，尚不足以支撑一区论文。主要原因是：

1. “因果路径”尚未被操作化定义，缺少可测量的因果效应；
2. “跨模态对齐”尚未说明如何判定、如何量化、如何证明其必要性；
3. “retain-preserving editing”更像算法目标，尚未转化为可验证的科学假设；
4. 需要明确 forgetting、retention、cross-modal consistency 三者之间的可量化权衡；
5. 需要把问题写成可以被实验反驳或支持的科学问题，而不是只写成方法设计动机。

因此，更适合一区论文的主线应从：

> 从 influential path 到 cross-modal causal path，再到 retain-preserving path editing。

强化为：

> 多模态大模型中的目标知识是否由可干预、可跨模态迁移、且可在 retain 约束下选择性编辑的因果路径承载？

这条主线更具有科学问题属性，因为它不只是提出一个新算法，而是在回答多模态知识存储、跨模态耦合和机器遗忘可控性三个基础问题。

---

## 1. 一区水准需要回答的核心科学问题

本文建议将 COPE-MIP 的科学问题重构为以下三个层层递进的问题：

1. 如何区分高归因路径与真正具有 forget-specific causal effect 的神经路径？
2. 目标知识在视觉路径、文本路径和共享解码路径之间如何耦合，并如何实现跨模态一致性遗忘？
3. 是否可以在 retain 表征约束下进行最小必要的因果路径编辑，从而改善 forgetting-retention Pareto frontier？

这三个问题分别对应：

- causality：从相关性归因走向干预式因果验证；
- cross-modal consistency：从单模态遗忘走向跨模态一致性遗忘；
- retain-preserving control：从强行删除走向约束下的可控编辑。

---

## 2. 科学问题 1：如何区分高归因路径与真正的 forget-specific causal path？

### 2.1 原问题的合理性

原问题“哪些神经路径对目标知识具有真正的因果作用”是合理的。MIP-Editor 依赖 Fisher、IG 或 activation attribution 来定位 influential paths，但 high attribution 不等价于 causal responsibility。

一个路径可能在 forget-set 上有高 attribution，但它可能只是：

- 与目标知识相关，而非目标知识的必要承载路径；
- 对一般视觉识别、语言流畅性或 instruction following 也重要；
- 对 forget 和 retain 同时重要，因此直接编辑会造成 retain damage。

因此，区分 attribution 与 causality 是一个真正的科学问题。

### 2.2 一区水准的改写

更强的问题表述应为：

> 在多模态大模型中，如何通过路径级干预估计候选神经路径对目标知识输出的平均因果效应，并进一步筛选出对 forget knowledge 具有高因果效应、对 retain knowledge 具有低副作用的 forget-specific causal paths？

这里的关键是引入可测量定义，而不是只说“真正承载目标知识”。

### 2.3 建议的操作化定义

给定候选路径 `p`，定义其 forget causal effect：

```text
CE_f(p) = E_x in F [ S(y | x; M) - S(y | x; do(p = edited)) ]
```

定义其 retain side effect：

```text
CE_r(p) = E_x in R [ S(y | x; M) - S(y | x; do(p = edited)) ]
```

其中：

- `F` 是 forget set；
- `R` 是 retain set；
- `S` 可以是正确答案 logit、LLM judge correctness、negative loss、caption similarity 或任务准确率；
- `do(p = edited)` 表示对路径进行 zeroing、dampening、activation replacement 或 projection intervention。

进一步定义路径选择性：

```text
Selectivity(p) = CE_f(p) / (CE_r(p) + epsilon)
```

真正适合 unlearning 的路径应满足：

```text
CE_f(p) high, CE_r(p) low, Selectivity(p) high
```

### 2.4 可检验假设

H1: 与纯 attribution ranking 相比，基于 causal effect 和 selectivity 的路径筛选能够在相同 retain drop 下获得更强 forgetting。

H2: 高 attribution 路径中存在大量 shared utility paths；直接编辑这些路径会导致 retain performance 显著下降。

H3: forget-specific causal paths 在不同 prompt paraphrases 和不同输入扰动下具有更高稳定性。

### 2.5 对应实验

应至少比较：

- attribution-only path selection；
- causal-effect-only path selection；
- selectivity-aware causal path selection；
- random path；
- retain-high path 负对照。

关键指标：

- forget accuracy drop；
- retain accuracy drop；
- forget/retain causal effect ratio；
- path stability across prompts；
- intervention dose-response curve。

---

## 3. 科学问题 2：目标知识的跨模态因果路径如何耦合，并如何实现一致性遗忘？

### 3.1 原问题的合理性

原问题“如何定位并对齐视觉-文本模态中的跨模态因果路径”是合理的，但需要进一步明确“对齐”到底指什么。

在多模态大模型中，目标知识可能以三种方式存在：

1. visual-specific path：图像识别或视觉实体表征路径；
2. text-specific path：文本事实、名称、属性或描述路径；
3. shared decoding path：最终语言解码阶段共享的语义路径。

如果只删除视觉路径，模型可能仍能通过文本问题泄露目标知识；如果只删除文本路径，模型可能仍能通过图像识别恢复目标知识。因此，跨模态一致性遗忘是必要的。

### 3.2 一区水准的改写

更强的问题表述应为：

> 多模态大模型中的目标知识是否由视觉特异路径、文本特异路径和共享语义解码路径共同承载？如果是，如何通过跨模态因果效应的一致性和互相迁移性来识别这些路径，并实现图像、文本和图文混合查询下的一致性遗忘？

这比“定位并对齐路径”更强，因为它提出了一个关于知识存储结构的科学假设。

### 3.3 建议的跨模态路径类型

建议将路径分为四类：

| 路径类型 | 定义 | 风险 |
| --- | --- | --- |
| Visual-specific causal path | 只在图像输入下对目标输出有强因果效应 | 删除不足会造成视觉泄露 |
| Text-specific causal path | 只在文本输入下对目标输出有强因果效应 | 删除不足会造成文本泄露 |
| Shared semantic causal path | 对图像、文本、图文混合输入均有因果效应 | 编辑过强会损伤 retain |
| Spurious influential path | attribution 高但 causal effect 低 | 编辑后收益低且可能误伤 |

### 3.4 建议的跨模态对齐定义

跨模态对齐不应只看 neuron index overlap，而应看干预效应是否指向同一目标知识。

可以定义 Cross-Modal Causal Consistency：

```text
CMC(p_v, p_t) =
agreement(
  effect(do(p_v)) on text/vision target outputs,
  effect(do(p_t)) on text/vision target outputs
)
```

也可以定义跨模态迁移效应：

```text
Transfer_v_to_t = CE_text(do(edit visual causal path))
Transfer_t_to_v = CE_visual(do(edit text causal path))
```

如果只编辑视觉路径却无法降低文本查询中的目标知识，则说明该路径不是完整的 cross-modal causal path。

### 3.5 可检验假设

H4: 仅编辑单模态路径会产生 modality leakage，即模型在未编辑模态中仍保留目标知识。

H5: 同时编辑 visual-specific、text-specific 和 shared semantic causal paths，可以显著提升 cross-modal forgetting consistency。

H6: 以 causal effect 对齐的跨模态路径比以 neuron overlap 或 attribution overlap 对齐的路径更能解释和控制跨模态遗忘。

### 3.6 对应实验

应至少构造以下查询集合：

- image-only / image-caption query；
- text-only query；
- image-text mixed query；
- paraphrased text query；
- visually perturbed image query；
- adversarial or indirect query。

关键指标：

- forgetting consistency across modalities；
- modality leakage rate；
- visual-to-text transfer forgetting；
- text-to-visual transfer forgetting；
- shared path edit sensitivity；
- retained multimodal performance。

---

## 4. 科学问题 3：如何在 retain 约束下进行最小必要的因果路径编辑？

### 4.1 原问题的合理性

原问题“如何编辑因果路径以删除目标知识，同时保护 retain knowledge”是合理的，也是机器遗忘论文能否达到高水平的关键。

但是，如果只写“最小必要编辑”或“正交补编辑”，容易变成工程设计。一区论文需要把它提升为更一般的科学问题：forgetting 和 retention 之间的冲突是否可以通过路径选择性和表征约束来缓解？

### 4.2 一区水准的改写

更强的问题表述应为：

> 在目标知识路径与 retain knowledge 路径部分共享的情况下，是否可以通过 retain-subspace-constrained causal editing 对目标路径进行最小充分干预，使 forget knowledge 被删除，同时将 retain 表征漂移、输出分布漂移和通用能力损伤限制在可控范围内？

这一定义强调三点：

1. 共享路径冲突是结构性问题；
2. 编辑必须有 retain constraint；
3. 效果应体现在 forgetting-retention Pareto frontier 的改善上。

### 4.3 建议的编辑原则

COPE-MIP 可以将编辑设计为三个层级：

1. causal path selection：只编辑高 `CE_f`、低 `CE_r` 的路径；
2. soft dampening：避免 hard pruning 造成不可逆 retain damage；
3. retain-subspace projection：将 forget update 限制在 retain 表征子空间的正交补或低干扰方向中。

可写成约束优化目标：

```text
minimize    L_forget(M_edited)
subject to  D_retain(M, M_edited) <= delta
            ||Edit||_path <= budget
            Edit direction is low-interference to retain subspace
```

其中 `D_retain` 可以由以下指标组成：

- retain KL divergence；
- retain activation drift；
- retain accuracy drop；
- caption similarity drop；
- instruction-following degradation。

### 4.4 可检验假设

H7: 与 hard pruning 或随机 RMU direction 相比，retain-subspace-constrained editing 能在相同 forgetting 强度下显著降低 retain damage。

H8: soft dampening 存在更平滑的 dose-response curve，可以提供比 binary pruning 更好的 forgetting-retention trade-off。

H9: retain 表征漂移可以预测 retain performance drop，因此可作为编辑过程中的约束信号。

### 4.5 对应实验

应至少比较：

- hard pruning；
- random RMU direction；
- soft dampening；
- retain-subspace orthogonal projection；
- causal-selective + retain-constrained editing；
- no-unlearning baseline；
- MIP-Editor 原方法；
- GA / KL / NPO / MANU 等 baseline。

关键指标：

- forget accuracy / judge acc；
- retain accuracy / judge acc；
- retain KL；
- activation drift；
- forgetting-retention Pareto curve；
- edit budget sensitivity；
- cross-modal leakage after editing。

---

## 5. 建议的论文核心贡献表述

如果要达到 SCI 一区水准，建议将贡献写成科学发现和方法框架的结合，而不是只写“提出一个改进算法”。

推荐表述如下：

1. We formalize forget-specific causal paths in multimodal large language models by measuring path-level interventional effects and retain-side effects, revealing that high-attribution paths are not necessarily safe unlearning targets.

2. We characterize target knowledge as a cross-modal causal structure composed of visual-specific, textual-specific, and shared semantic decoding paths, and show that single-modality editing leads to modality leakage.

3. We propose a retain-constrained causal path editing framework that performs soft, budgeted, and low-interference edits, improving the forgetting-retention Pareto frontier over attribution-only path editing and standard unlearning baselines.

中文版本：

1. 本文定义并验证了多模态大模型中的 forget-specific causal paths，证明高归因路径并不必然是安全的遗忘编辑目标。
2. 本文刻画了目标知识在视觉特异路径、文本特异路径和共享语义解码路径中的跨模态因果结构，揭示了单模态编辑会导致 modality leakage。
3. 本文提出 retain-constrained causal path editing，在路径预算和 retain 表征约束下进行 soft editing，从而改善 forgetting-retention Pareto frontier。

---

## 6. 当前问题是否达到 SCI 一区水准？

### 6.1 当前版本的评价

原始三个科学问题方向正确，但当前表达还没有完全达到 SCI 一区水准。原因是：

- 科学概念较强，但操作化定义不足；
- 缺少可检验假设；
- 缺少明确的反事实干预设计；
- 缺少跨模态一致性的量化指标；
- 缺少 forgetting-retention trade-off 的理论或实验闭环；
- 仍容易被审稿人认为是 MIP-Editor 的工程增强版，而不是一个新的科学问题。

### 6.2 修改后的评价

如果按本文修改后的版本推进，并补齐实验，COPE-MIP 具备 SCI 一区潜力。理由是：

- 问题从“路径归因”提升为“路径因果性”，科学层次更高；
- 问题从“多模态分别遗忘”提升为“跨模态因果一致性遗忘”，更符合多模态大模型的核心挑战；
- 问题从“删除目标知识”提升为“retain 约束下的可控因果编辑”，能形成可量化的 forgetting-retention Pareto 改进；
- 该方向可以产生可验证的机制性结论，而不只是报告指标提升。

但需要注意：一区水准不能仅靠问题表述，还需要实验支持。最关键的是证明：

```text
causal path selection > attribution-only selection
cross-modal causal editing > single-modality editing
retain-constrained soft editing > hard pruning / random RMU
```

如果这三条证据成立，论文的科学贡献会比较扎实。

---

## 7. 最终推荐科学问题表述

建议在论文 Introduction 或 Problem Statement 中使用如下版本：

> This work investigates whether target knowledge in multimodal large language models is encoded in identifiable, cross-modally coupled, and selectively editable causal paths. Specifically, we ask: (1) how to distinguish forget-specific causal paths from high-attribution but non-causal or shared utility paths; (2) how visual, textual, and shared semantic paths jointly support target knowledge and cause modality leakage under incomplete editing; and (3) how to perform retain-constrained causal path editing that removes target knowledge while bounding representation drift and retain performance degradation.

中文版本：

> 本文研究多模态大模型中的目标知识是否由可识别、跨模态耦合且可选择性编辑的因果路径承载。具体而言，本文关注三个问题：（1）如何区分 forget-specific causal paths 与高归因但非因果或共享能力路径；（2）视觉路径、文本路径和共享语义路径如何共同支撑目标知识，并在不完整编辑下导致跨模态泄露；（3）如何在 retain 表征约束下进行因果路径编辑，使目标知识被删除，同时限制表征漂移和 retain 性能下降。

这版表述更适合作为 SCI 一区论文的科学问题主线。
