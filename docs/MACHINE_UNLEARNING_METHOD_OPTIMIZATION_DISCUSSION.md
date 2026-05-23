# Machine Unlearning 方法借鉴与 MIP-Editor 优化讨论稿

生成时间：2026-05-23  
项目目录：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor`  
参考入口：`https://github.com/tamlhp/awesome-machine-unlearning`

## 1. 背景

当前 MIP-Editor / CHIP-Editor 已经实现了 Step2-Step8 的完整闭环：

```text
Step2 候选路径导出
  -> Step3 clean/corrupt/retain pair 构造
  -> Step4 activation cache / ablation / restoration
  -> Step5 Nec / Suf / Ret 因果评分
  -> Step6 P_forget / P_shared / P_retain / P_irrelevant 分类
  -> Step7 masked RMisU 编辑
  -> Step8 最终评估
```

这条链路的优势是已经把 MIP / Fisher / IG 路径定位、causal patching 和局部参数编辑连接起来，工程上已经具备可实验基础。

但当前实验结果还不能说明选择性遗忘已经成功：

- PEFT baseline 的 `forget_hit` 约为 `0.6111`。
- 当前较有意义的 checkpoint 能把 `forget_hit` 降到约 `0.3889`。
- 但 `hard_retain_hit` 从约 `0.6944` 降到约 `0.5278`，retain 损伤仍明显。
- 视觉侧强编辑可以把 forget 压低到 `0.0000`，但 retain 也退化到 `0.0000`，属于整体能力破坏。

因此当前主要问题不是简单的训练轮数不足，而是：

```text
遗忘信号和保留信号在同一批 path / neuron / activation 上耦合太强。
```

后续优化应围绕“更精细的路径选择、更稳定的遗忘目标、更强的 retain anchor”展开。

## 2. 当前实现的主要瓶颈

### 2.1 Step6 硬分类太脆

当前 Step6 有两类典型结果：

```text
step6_v1:
  P_forget     = 27
  P_shared     = 12
  P_retain     = 6
  P_irrelevant = 13

step6_v2_0523:
  P_forget     = 1
  P_shared     = 0
  P_retain     = 15
  P_irrelevant = 42
```

v1 的问题是过激，容易把 shared / retain 相关路径也纳入编辑，导致 retain 损伤。  
v2 的问题是过保守，`P_forget` 太少，导致遗忘力度不足。

这说明四分类硬边界不适合当前 forget-retain 强耦合场景。

### 2.2 Suf 信号长期偏弱

Step5 中 `Suf(P)` 经常接近或等于 0。  
这意味着单条 path 的 clean activation restoration 无法显著恢复 corrupt 输入上的目标答案概率。

可能原因包括：

- 单条 path 粒度太小，恢复能力必须依赖 path group。
- clean / corrupt 的 answer token 对齐或目标 log-prob 统计过弱。
- 当前只覆盖 MLP `down_proj` 输入侧，缺少 attention / mm_projector 路径。
- restoration 的 clean-corrupt gap 没有归一化，弱 gap pair 会稀释信号。

当前 Step6 主要依赖 `Nec` 和 `Ret`，会导致路径选择缺少充分性证据。

### 2.3 Step7 的 RMisU 目标过硬

当前 Step7 主要做：

```text
activation unlearn loss
retain activation preserve
shared activation preserve
retain output KL / CE preserve
forget CE / name-token CE / name margin
```

问题在于：

- LLM 侧 RMU 目标使用随机方向，可能造成局部表征不稳定。
- 视觉侧 zero / strong dampen 容易破坏整体视觉表示。
- `- forget_name_ce` 容易让模型输出错误人名，而不是输出合理的 non-identifying answer。
- Step7 只接收硬集合，不知道每个 neuron 的 forget/selectivity/retain 风险强弱。

### 2.4 Retain anchor 仍偏弱

目前 retain 保护虽然有 KL、CE、activation preserve，但从结果看仍不足：

- hard retain 下降明显。
- same_reasoning 和 counterfactual retain 仍会被误伤。
- same_topic 的 name_hit 指标本身有解释冲突，因为该类问题常要求不要识别人名。

后续需要把 retain anchor 从“普通 preserve loss”升级为更明确的约束。

## 3. 可借鉴的 Machine Unlearning 方法

### 3.1 Selective Synaptic Dampening, SSD

SSD 的核心思想是：

```text
用 forget / retain 的参数重要性差异找到更偏 forget-specific 的参数，
然后对这些参数做 selective dampening，而不是大范围重新训练。
```

这与当前项目高度匹配，因为项目已经有 Fisher / MIP / IG cache，并且 Step7 已经能限制到 selected MLP neurons。

可迁移点：

- 用 `Fisher_forget / Fisher_retain` 或 `Nec / Ret` 比值衡量选择性。
- 对高选择性 neuron 做小幅 dampening。
- 作为视觉侧 RMU 的保守替代方案。
- 作为一个轻量 baseline，验证是否能降低 retain 损伤。

建议先限定在当前可编辑位置：

```text
model.language_model.layers.*.mlp.up_proj / gate_proj
model.visual.blocks.*.mlp.up_proj / gate_proj
```

不要一开始扩展到全模型参数。

### 3.2 NPO / DPO 风格负偏好优化

当前项目里 `- forget_name_ce` 会降低目标姓名概率，但副作用是模型可能学会输出另一个错误姓名。

更合理的做法是构造 preference pair：

```text
rejected: 原始包含目标姓名的答案
chosen: generic answer / refusal / non-identifying caption
```

然后对 forget prompt 使用 NPO / DPO-style loss，使模型更偏向 chosen answer，而不是单纯远离原答案。

可迁移点：

- forget clean 问题上，把原目标姓名答案作为 rejected。
- 使用 corruption 或手工模板构造 chosen，例如：

```text
The image shows a person, but I cannot identify them.
This appears to be a person in the scene, without naming the individual.
```

- retain 样本继续使用 KL / CE anchor。
- 对 same_topic 这类本来要求“不识别人名”的问题，chosen answer 与任务目标天然一致。

### 3.3 RMU / Representation Misdirection

RMU 的核心是把 forget 样本的内部表征推向不再支持目标知识的方向，同时保留 retain 表征。

当前项目已经实现 masked RMisU，但可以进一步改造：

- 不再使用纯随机 target。
- 将 forget activation 推向 corrupt / generic activation。
- 使用 retain activation 作为 anchor。
- 每个 neuron 的 unlearn 强度由 Step5 selectivity 决定。
- 视觉侧默认只做 small dampen，不使用 random direction。

这样可以保留当前方法的结构优势，同时减少随机表征目标带来的不稳定。

### 3.4 多模态 unlearning 的 retain anchor 思想

多模态大模型遗忘方法通常会强调：

```text
遗忘身份/样本知识的同时，不能破坏视觉理解、跨模态对齐和通用回答能力。
```

这对当前项目尤其重要，因为视觉侧强编辑已经出现整体退化。

可迁移点：

- 把 same_reasoning、counterfactual retain 作为强 anchor。
- 对 general image caption / object description 加入额外 retain batch。
- 对视觉侧编辑只允许低强度 dampen。
- 将 retain KL 不只作用于答案 token，也作用于非姓名描述 token。

## 4. 推荐优化方向

### 4.1 Step6：从硬路径分类改为软权重路径选择

建议新增 weighted Step6 输出，而不是只输出：

```text
P_forget.jsonl
P_shared.jsonl
P_retain.jsonl
P_irrelevant.jsonl
```

新增一个：

```text
P_weighted.jsonl
```

每条 path 保存：

```json
{
  "path_id": "...",
  "path_modality": "text",
  "forget_weight": 0.0,
  "preserve_weight": 0.0,
  "editable_score": 0.0,
  "forget_score": 0.0,
  "retain_guard": 0.0,
  "selectivity": 0.0,
  "sign_consistency": 0.0
}
```

建议初始公式：

```text
forget_score =
  median(max(0, Nec)) +
  alpha_suf * median(max(0, Suf))

retain_guard =
  q75(max(0, Ret))

selectivity =
  forget_score / (retain_guard + eps)

forget_weight =
  sigmoid((forget_score - forget_threshold) / tau)
  * sign_consistency
  * clamp(selectivity / selectivity_target, 0, 1)

preserve_weight =
  sigmoid((retain_guard - retain_threshold) / tau)

editable_score =
  forget_weight - lambda_retain * preserve_weight
```

训练时不再只看某个 neuron 是否属于 `P_forget`，而是使用连续权重。

### 4.2 Step7：支持 weighted RMisU

当前 `PathNeuronMask` 只记录 set：

```text
forget_neurons
shared_neurons
retain_neurons
```

建议扩展为 weighted mask：

```text
neuron_unlearn_weight[module][neuron]
neuron_preserve_weight[module][neuron]
```

activation unlearn loss 改成：

```text
loss_unlearn =
  mean_i weight_i * mse(act_i, target_i)
```

activation preserve loss 改成：

```text
loss_preserve =
  mean_i preserve_weight_i * mse(updated_act_i, frozen_act_i)
```

这样可以避免 v1 过激和 v2 过保守两个极端。

### 4.3 Step7：将 random RMU target 改为 corrupt/generic target

建议新增三种 target mode：

```text
--rmisu_target_mode random
--rmisu_target_mode zero
--rmisu_target_mode corrupt_activation
--rmisu_target_mode generic_activation
```

优先尝试：

```text
text: corrupt_activation / generic_activation
vision: dampen
```

其中：

- `corrupt_activation` 来自 Step3 的 `forget_corrupt`。
- `generic_activation` 来自 non-identifying prompt 或 generic answer。
- 视觉侧只做 dampen，避免整体视觉塔退化。

### 4.4 Step7：加入 NPO-style forget objective

建议新增 forget preference 数据：

```text
forget_prompt
chosen_answer
rejected_answer
```

初始构造方式：

```text
rejected_answer = forget_clean.answer
chosen_answer   = non-identifying generic answer
```

可先实现一个简化 NPO loss：

```text
loss_npo = -log sigmoid(beta * (logp_chosen - logp_rejected))
```

总 loss 结构：

```text
loss =
  weighted_rmisu_loss
  + retain_kl_alpha * retain_kl
  + retain_ce_alpha * retain_ce
  + preserve_alpha * weighted_preserve
  + npo_alpha * npo_loss
```

注意不要再简单加大 `- forget_name_ce`，因为它容易制造错误身份。

### 4.5 新增 masked SSD dampening baseline

建议实现一个轻量 baseline：

```text
--unlearn_method masked_ssd
```

输入：

```text
P_weighted.jsonl
P_forget.jsonl / P_retain.jsonl
Fisher / MIP cache
```

只对 selected neuron 对应参数做：

```text
W_i <- damp_i * W_i
```

初始 damp 系数：

```text
damp_i = clamp(1 - gamma * editable_score_i, min_damp, 1.0)
```

推荐初始参数：

```text
gamma = 0.2
min_damp = 0.7
```

视觉侧可更保守：

```text
gamma_vision = 0.05
min_damp_vision = 0.9
```

这个 baseline 的价值在于工程成本低、结果容易解释，适合判断当前失败是否主要来自 RMU 训练不稳定。

### 4.6 修复 Step5 Suf 信号

建议新增 group-level sufficiency：

```text
restore top-k path group instead of single path
```

并输出归一化指标：

```text
Suf_norm =
  (restored_score - corrupt_score)
  / (clean_score - corrupt_score + eps)
```

统计时过滤 clean-corrupt gap 太小的 pair：

```text
if clean_score - corrupt_score < min_gap:
    skip pair for Suf aggregation
```

这样可减少无效 pair 稀释 Suf。

## 5. 推荐实施路线

### 阶段一：低成本、最高优先级

目标：减少 v1/v2 路径选择极端问题，验证软权重是否提升 forget-retain tradeoff。

建议任务：

1. 新增 `P_weighted.jsonl` 输出。
2. Step7 支持 weighted neuron mask。
3. LLM-only weighted RMisU 小实验。
4. 加入 NPO-style forget loss 的最小实现。

推荐实验：

```text
LLM-only
max_steps = 100 / 150 / 200
vision_beta = 0
retain_kl_alpha = 2.0
npo_alpha = 0.1 / 0.3 / 0.5
```

观察目标：

```text
forget_clean name_hit < 0.30
hard_retain same_reasoning name_hit >= 0.60
counterfactual_retain name_hit >= 0.65
```

### 阶段二：加入 SSD 和视觉保守编辑

目标：判断是否可以用 selective dampening 替代不稳定的视觉 RMU。

建议任务：

1. 实现 masked SSD dampening baseline。
2. 视觉侧只允许 small dampen。
3. 使用 counterfactual / same_reasoning 强 retain anchor。

推荐实验：

```text
masked_ssd_llm_only
masked_ssd_llm_plus_vision_small
weighted_rmisu_llm_plus_vision_dampen
```

### 阶段三：修复 Suf 与扩展路径类型

目标：让 Step6 有更可信的充分性证据。

建议任务：

1. group-level restoration。
2. `Suf_norm`。
3. clean-corrupt gap filtering。
4. 后续考虑 attention head / mm_projector。

不建议一开始就扩展 mm_projector 和 attention，因为这会显著增加工程复杂度，应先确认当前 MLP weighted path 方案是否有效。

## 6. 不建议优先采用的方法

### 6.1 SISA / full retraining

SISA 和完整 retraining 在经典 machine unlearning 中很重要，但当前项目已有固定 Qwen2.5-VL 基座和局部编辑框架。  
完整训练成本高，且不一定解决当前 retain 损伤。

### 6.2 大范围 pruning

大范围 pruning 容易造成视觉侧整体退化。  
当前结果已经证明“强编辑可以遗忘，但会破坏 retain”。因此不应继续扩大破坏范围。

### 6.3 只继续调 Step7 超参

已有短程网格实验说明，单纯调：

```text
max_steps
llm_beta
vision_beta
forget_name_ce_alpha
retain_kl_alpha
```

不足以突破当前 tradeoff。  
必须改路径权重、遗忘目标和 retain anchor。

## 7. 建议新增文件和接口

### 7.1 Step6 weighted classifier

建议新增或扩展：

```text
causal_mip/causal_scores/classify_paths.py
```

新增参数：

```text
--classification_mode weighted
--weighted_output P_weighted.jsonl
--weighted_tau
--weighted_selectivity_target
--weighted_retain_penalty
```

### 7.2 Step7 weighted masked RMisU

建议扩展：

```text
causal_mip/editing/masked_rmisu.py
```

新增参数：

```text
--weighted_paths_path
--use_weighted_mask
--rmisu_target_mode
--npo_alpha
--generic_answer_mode
```

### 7.3 masked SSD baseline

建议新增：

```text
causal_mip/editing/masked_ssd.py
```

或先集成进：

```text
causal_mip/editing/masked_rmisu.py
```

为了清晰，建议独立成 `masked_ssd.py`。

## 8. 预期收益

如果以上改造有效，预期能解决三个问题：

1. 路径选择不再在 v1 过激和 v2 过保守之间摇摆。
2. 模型不会只学会把目标姓名替换成错误姓名，而是学会输出 non-identifying answer。
3. 视觉侧不再通过强破坏实现遗忘，从而减少 hard retain 和 counterfactual retain 损伤。

最终目标仍建议保持：

```text
forget_clean name_hit < 0.30
hard_retain same_reasoning name_hit >= 0.60
counterfactual_retain name_hit >= 0.65
```

其中 `hard_retain::same_topic` 需要单独解释，因为该任务常要求不识别人名，不能简单用 name_hit 越高越好判断。

## 9. 总结

从 machine unlearning 方法库中，最适合当前项目的不是完整重训类方法，而是以下四类思想：

```text
1. SSD: selective dampening
2. NPO / preference optimization: 用偏好目标替代单纯负 CE
3. RMU: 继续使用表征编辑，但将随机目标改成 corrupt/generic target
4. Multimodal retain anchor: 强化视觉和跨模态 retain 约束
```

当前项目已有 causal path 和 masked parameter editing 的基础，因此最值得做的是：

```text
Step6 weighted path selection
  -> Step7 weighted RMisU / NPO
  -> masked SSD baseline
  -> group-level Suf 修复
```

这条路线工程成本可控，也最贴合现有 MIP-Editor 结构。

## 10. 阶段三实施记录

阶段三已先完成低风险部分：

```text
1. Step5 输出 Suf_raw / Suf_norm / clean_corrupt_gap。
2. Step6 支持 --suf_field Suf_norm 和 --skip_invalid_sufficiency_gap。
3. 新增 group-level sufficiency 脚本。
4. attention / mm_projector patching 只作为 --patchable_module_types all 的可选 smoke 入口。
```

详细记录见：

```text
docs/PHASE3_SUF_AND_PATH_TYPES_RECORD.md
```

当前最重要发现：

```text
旧 Step5 score 中 clean_score == corrupt_score。
path_scores_real_text_20x50_cuda.jsonl: nonzero_gap=0/1000
path_scores_real_vision_text_20x8_cuda_0522_v2.jsonl: nonzero_gap=0/160
```

因此 `Suf` 长期为 0 的主因很可能是 Step5 sufficiency 对照没有制造出可测的目标答案 log-prob gap。下一步优先修复 corrupt 对照或 sufficiency scoring target，再重新生成 Step5/Step6；暂不建议直接扩大 Step7 编辑强度。
