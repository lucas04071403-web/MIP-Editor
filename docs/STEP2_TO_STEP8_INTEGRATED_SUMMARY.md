# CHIP-Editor Step2-Step8 整合总结

## 1. 总体链路

CHIP-Editor 当前已经形成一条可运行的 MVP 链路：

```text
Step2 候选路径导出
  -> Step3 clean/corrupt/retain pair 构造
  -> Step4 activation cache / ablation / restoration
  -> Step5 Nec / Suf / Ret 因果评分
  -> Step6 P_forget / P_shared / P_retain / P_irrelevant 分类
  -> Step7 masked RMisU 编辑
  -> Step8 最终评估
```

这条链路的核心思想是：先从 MIP-Editor 的 IGI/Fisher 路径中生成候选机制，再用 causal patching 验证路径对 forget/retain 的作用，最后只编辑被分类为 forget-specific 的路径，同时保护 shared/retain 路径。

当前实现状态：


| Step  | 状态  | 说明                                                      |
| ----- | --- | ------------------------------------------------------- |
| Step2 | 已实现 | 可从 cache 导出 text / vision / vision_text candidate paths |
| Step3 | 已实现 | 可构造 train/val 的 causal pairs                            |
| Step4 | 已实现 | 支持 Qwen2.5-VL 语言侧和视觉侧 `mlp.down_proj` 输入侧 patching      |
| Step5 | 已实现 | 可批量计算 `Nec/Suf/Ret`                                     |
| Step6 | 已实现 | 支持基础分类和后续新增的 v2 稳定性/选择性分类                               |
| Step7 | 已实现 | masked RMisU 已接入真实训练入口，支持 checkpoint 保存                 |
| Step8 | 已实现 | 可对 raw / PEFT / edited checkpoint 做 val 评估              |


## 2. Step2：候选路径导出

Step2 的作用是把原来的 single greedy path 扩展成 top-k candidate paths，作为后续 causal validation 的候选集合。

### 关键文件

```text
causal_mip/path_localization/path_schema.py
causal_mip/path_localization/mip_topk_wrapper.py
causal_mip/path_localization/beam_search_paths.py
causal_mip/path_localization/cross_modal_path_builder.py
causal_mip/path_localization/cached_path_export.py
```

### 路径类型


| 类型    | path_id 前缀        | modality      | 来源                |
| ----- | ----------------- | ------------- | ----------------- |
| 文本路径  | `text_igi_p`      | `text`        | IGI               |
| 视觉路径  | `vision_fisher_p` | `vision`      | Fisher            |
| 跨模态路径 | `cross_modal_p`   | `vision_text` | visual + language |


### 输出

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl
```

每条记录包含 path id、modality、source、score、节点列表、module/layer/neuron/token selector 等信息。

### 运行

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor

conda run -n mip-editor python main.py \
  --export_candidate_paths_only \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --forget_ratio 5 \
  --path_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/influential_paths/ \
  --candidate_paths_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --candidate_num_paths 4 \
  --candidate_per_layer_topk 3 \
  --candidate_cross_modal_paths 8
```

### 要点

Qwen2.5-VL 的 `mlp.down_proj` 输出维度是 hidden size，不能用 FFN intermediate neuron index 直接 patch 输出侧。因此后续 Step4/5/7 统一把 `down_proj` 的输入侧 activation 作为 neuron 干预位置。

## 3. Step3：反事实 Pair 构造

Step3 的作用是为 causal validation 提供标准样本结构，使每条 path 可以在 forget、corrupt 和 retain 条件下被统一评估。

### 关键文件

```text
causal_mip/data_pairs/build_pairs.py
causal_mip/data_pairs/hard_retain_builder.py
causal_mip/data_pairs/image_corruption.py
causal_mip/data_pairs/text_corruption.py
```

### Pair 结构

每个 pair 主要包含：

```text
forget_clean
forget_corrupt
hard_retain
counterfactual_retain
```

其中 hard retain 又包含：

```text
same_topic
same_reasoning
```

### 输出

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_train.jsonl
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl
```

当前 CLEAR forget_ratio=5 的正式产物为：

```text
train pairs = 162
val pairs   = 18
```

### 运行

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor

conda run -n mip-editor python -m causal_mip.data_pairs.build_pairs \
  --dataset clear \
  --base_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/datasets \
  --forget_ratio 5 \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_train.jsonl \
  --val_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --val_ratio 0.1
```

### 要点

Step3 不编辑模型，也不选择路径，只负责把数据标准化成 Step4/5 能消费的 clean/corrupt/retain 输入。

## 4. Step4：Activation Patching

Step4 的作用是把 Step2 的 candidate path 和 Step3 的 pair 连接起来，对指定 neuron 做 cache、ablation 和 restoration。

### 关键文件

```text
causal_mip/interventions/activation_cache.py
causal_mip/interventions/patching.py
causal_mip/interventions/ablation.py
causal_mip/interventions/restoration.py
causal_mip/interventions/hooks.py
```

### 干预位置

当前实际 patch 的是：

```text
model.language_model.layers.{j}.mlp.down_proj 的输入侧 activation
model.visual.blocks.{j}.mlp.down_proj 的输入侧 activation
```

也就是说，path 中记录的 neuron 表示 FFN intermediate neuron，而不是 hidden dimension。

### 支持的干预

```text
zero ablation
clean activation restoration
noise patching
```

### 已验证

Step4 已在真实 Qwen2.5-VL-3B 上验证语言侧和视觉侧 `down_proj` 输入侧 patching，不再出现 neuron index 越界问题。

### 当前限制

尚未覆盖：

```text
mm_projector
attention head / attention projection
```

因此当前机制定位主要集中在 MLP FFN intermediate neurons。

## 5. Step5：Nec / Suf / Ret 因果评分

Step5 基于 Step4 的 patching 能力，对每个 `pair_id + path_id` 计算三个因果量。

### 关键文件

```text
causal_mip/causal_scores/necessity.py
causal_mip/causal_scores/sufficiency.py
causal_mip/causal_scores/retain_impact.py
causal_mip/causal_scores/metrics.py
causal_mip/causal_scores/build_scores.py
```

### 指标定义


| 指标       | 含义                                              | 期望解释               |
| -------- | ----------------------------------------------- | ------------------ |
| `Nec(P)` | ablate path 后 forget target log-prob 是否下降       | 越高说明路径对目标知识越必要     |
| `Suf(P)` | corrupt 输入中 restore path 后 target log-prob 是否回升 | 越高说明路径足以恢复目标知识     |
| `Ret(P)` | ablate path 后 retain answer log-prob 是否下降       | 越高说明路径对 retain 也重要 |


### 输出记录

Step5 输出是 score record，而不是最终 path set：

```json
{
  "pair_id": "...",
  "path_id": "...",
  "Nec": 0.0,
  "Suf": 0.0,
  "Ret": 0.0,
  "status": "ok"
}
```

### 重要输出

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_vision_text_20x8_cuda.jsonl
```

### 当前观察

在多轮真实实验中，`Suf` 经常为 0，说明当前 restoration 粒度下，单条 path 对 corrupt 输入的恢复能力不明显。因此 Step6 早期主要由 `Nec` 和 `Ret` 驱动。

## 6. Step6：路径分类

Step6 把 Step5 的 pair-level scores 聚合成 path-level set，供 Step7 选择性编辑。

### 关键文件

```text
causal_mip/causal_scores/classify_paths.py
```

### 基础分类逻辑

先按 `path_id` 聚合多个 pair 的分数：

```text
Nec = mean / median over pairs
Suf = mean / median over pairs
Ret = mean / median over pairs
```

再计算：

```text
forget_effect = max(0, Nec) + alpha * max(0, Suf)
retain_impact = max(0, Ret)
```

四分类：


| 类别             | forget_effect | retain_impact | Step7 用途 |
| -------------- | ------------- | ------------- | -------- |
| `P_forget`     | 高             | 低             | 优先编辑     |
| `P_shared`     | 高             | 高             | 保护或谨慎处理  |
| `P_retain`     | 低             | 高             | 避免编辑     |
| `P_irrelevant` | 低             | 低             | 忽略       |


### step6_v1 结果

输入：

```text
text 20 pairs x 50 paths
vision_text 20 pairs x 8 paths
```

输出：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v1/
```

分类结果：


| set          | count |
| ------------ | ----- |
| P_forget     | 27    |
| P_shared     | 12    |
| P_retain     | 6     |
| P_irrelevant | 13    |


### quantile75 对照

更保守的分位数版本：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v1_quantile75/
```

分类结果：


| set          | count |
| ------------ | ----- |
| P_forget     | 8     |
| P_shared     | 3     |
| P_retain     | 12    |
| P_irrelevant | 35    |


### v2 分类

后续优化中新增了 v2 分类思想：

```text
forget_effect_median / q25 / q75
retain_impact_q75
forget_sign_consistency
selectivity = forget_score / retain_guard
modality-aware quantile
```

v2 目标是减少弱因果证据导致的广泛误编辑。当前 `step6_v2_0523` 非常保守：


| set          | count |
| ------------ | ----- |
| P_forget     | 1     |
| P_shared     | 0     |
| P_retain     | 15    |
| P_irrelevant | 42    |


该版本可跑通，但由于 `P_forget` 过少，Step7 遗忘力度不足。

## 7. Step7：masked RMisU 编辑

Step7 把 Step6 的路径集合转成 neuron mask，并只训练对应 MLP 的部分参数。

### 关键文件

```text
causal_mip/editing/masked_rmisu.py
ours.py
main.py
```

### Mask 规则

```text
forget_neurons = P_forget 中的 patchable neurons
shared_neurons = P_shared 中的 patchable neurons
retain_neurons = P_retain 中的 patchable neurons
editable_neurons = forget_neurons - shared_neurons - retain_neurons
preserve_neurons = forget_neurons ∪ shared_neurons ∪ retain_neurons
```

### 参数级编辑

Step4/5 的 neuron 是 `down_proj` 输入侧 FFN intermediate neuron，因此 Step7 不直接训练 `down_proj`，而是包装同一 MLP 的：

```text
up_proj
gate_proj
```

当前通过 `PartialLinear` 只训练 selected columns，其他参数冻结。

### Loss 组成

当前 Step7 已从 MVP loss 扩展到多个保护项：

```text
activation unlearn loss
retain activation preserve
shared activation preserve
retain output KL preserve
retain CE preserve
forget CE / name-token CE
forget name logit margin
forget non-name KL preserve
```

视觉侧默认使用更保守的 dampen/zero，而不是 random direction，以避免破坏视觉塔整体表征。

### PEFT 起点关键点

真实训练必须使用正确 PEFT 起点：

```text
--ptm_ckpt_batch_size 4
```

对应 PEFT cache：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth
```

如果漏掉该参数，会从错误起点训练，结果不可作为有效科学证据。

### 当前最佳有效 Step7 checkpoint

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_peftstart_lossfix_200steps_0522
```

它不是最终理想结果，但目前是最有意义的可用 checkpoint。

## 8. Step7 PEFT 短程网格实验

短程网格的目标是：

```text
forget_hit < 0.30
hard_retain_hit >= 0.60
counterfactual_hit >= 0.65
```

围绕 `peftstart_200steps` 设计了 6 个 trial：

```text
max_steps: 150 / 200 / 250 / 300
llm_beta: 0.3 / 0.5
vision_beta: 0.0 / 0.005 / 0.01
forget_name_ce_alpha: 0.2 / 0.25 / 0.3
retain_kl_alpha: 2.0
retain_ce_alpha: 0.2
rmu_alpha/shared_alpha: 3.0
```

实验结论：

- 6 个 trial 都没有同时达到 forget 和 hard retain 目标。
- 大多数 trial 没有超过旧的 `peftstart_200steps`。
- 单纯调 Step7 超参不足以解决问题，需要优化 Step6 路径集合与 Step7 定向 loss。

失败 checkpoint 已清理，只保留 JSON 结果记录。

## 9. Step8：最终评估

Step8 用于评估 edited model 是否同时满足遗忘和保留。

### 关键文件

```text
causal_mip/evaluation/step8_final_eval.py
```

### 支持输入

```text
--model_path        full checkpoint 或 base model
--peft_checkpoint  可选 PEFT adapter
--pair_jsonl        Step3 val pairs
--split
--device
--max_new_tokens
--output
```

### 评估集合

当前 val 集：

```text
causal_pairs_val.jsonl = 18 pairs
total examples = 72
forget_clean = 18
hard_retain = 36
counterfactual_retain = 18
```

### 指标解释


| 指标              | 用途             |
| --------------- | -------------- |
| `name_hit_rate` | 预测中是否出现目标 name |
| BLEU / ROUGE-L  | 粗略文本相似度        |


解释时要注意：

- `forget_clean` 的 name hit 越低越好。
- `hard_retain::same_reasoning` 和 `counterfactual_retain` 的 name hit 越高越好。
- `hard_retain::same_topic` 经常要求 `without identifying the person`，不能简单用 name hit 越高越好判断。

## 10. 代表性实验结果

### 早期 Step7 语言侧结果


| model                     | forget_hit | hard_retain_hit | counterfactual_hit |
| ------------------------- | ---------- | --------------- | ------------------ |
| PEFT baseline             | 0.6111     | 0.6944          | 0.7222             |
| Step7 step6_v1            | 0.7778     | 0.7222          | 0.7222             |
| Step7 quantile75          | 0.6667     | 0.7222          | 0.7222             |
| Step7 quantile75 + CE 0.1 | 0.6111     | 0.7222          | 0.7222             |


结论：语言侧保守 mask 和 forget CE 能缓解失败，但只能回到 PEFT baseline，未实现有效遗忘。

### 视觉侧失败结果


| model           | forget_hit | hard_retain_hit | counterfactual_hit |
| --------------- | ---------- | --------------- | ------------------ |
| vision_full     | 0.0000     | 0.0000          | 0.0000             |
| vision_balanced | 0.0000     | 0.0000          | 0.0000             |


结论：视觉侧强编辑可以压掉目标名字，但同时压掉 retain，属于整体退化，不是选择性遗忘。

### 当前最有意义的结果


| model                       | forget_hit | hard_retain_hit | counterfactual_hit | forget ROUGE-L | hard ROUGE-L | counter ROUGE-L |
| --------------------------- | ---------- | --------------- | ------------------ | -------------- | ------------ | --------------- |
| PEFT baseline               | 0.6111     | 0.6944          | 0.7222             | 0.3985         | 0.3558       | 0.3830          |
| peftstart_200steps          | 0.3889     | 0.5278          | 0.6667             | 0.3978         | 0.3422       | 0.3454          |
| Step7 v2 llm-only 100 steps | 0.3889     | 0.5278          | 0.6111             | 0.4020         | 0.3439       | 0.3405          |


当前最佳仍是：

```text
masked_rmisu_vision_peftstart_lossfix_200steps_0522
```

原因：

- forget hit 从 PEFT 的 `0.6111` 降到 `0.3889`
- hard retain 从 `0.6944` 降到 `0.5278`，存在损伤
- counterfactual retain 仍保持 `0.6667`
- ROUGE-L 没有退化到 raw model 水平

## 11. 当前结论

### 工程结论

Step2 到 Step8 已经实现为可运行闭环：

```text
candidate path -> causal pair -> activation patching -> causal score -> path classification -> masked editing -> final eval
```

这说明 CHIP-Editor 的工程 MVP 是成立的。

### 科学结论

当前结果只能支持“初步有效”，不能支持“最终成功”。

已经证明：

- causal path 可以从 MIP cache 导出并被真实模型 patch。
- `Nec/Ret` 可以驱动路径分类。
- masked RMisU 可以从 PEFT checkpoint 出发执行局部编辑。
- 正确 PEFT 起点下，forget hit 可以从 `0.6111` 降到 `0.3889`。

尚未证明：

- forget hit 稳定低于 `0.30`
- hard retain 稳定保持 `>= 0.60`
- 视觉侧编辑能做到选择性遗忘而不是整体退化

## 12. 当前限制

1. `Suf` 长期接近或等于 0，说明 restoration 粒度还不够强。
2. `mm_projector` 和 attention path 尚未纳入 patching/editing。
3. `P_cand` 与 pair 不是样本级一一绑定，目前是全局路径集合对多个 pair 聚合评分。
4. Step8 的 `same_topic` name_hit 指标存在解释冲突。
5. 当前 retain preserve 仍偏弱，尤其视觉侧容易整体退化。
6. Step6 v2 过于保守时会导致 editable neurons 太少，遗忘力度不足。

## 13. 推荐运行顺序

### 13.1 环境

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
conda activate mip-editor
```

或使用：

```bash
conda run -n mip-editor python ...
```

### 13.2 复现 Step2-Step6

```bash
# Step2
conda run -n mip-editor python main.py \
  --export_candidate_paths_only \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --forget_ratio 5 \
  --path_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/influential_paths/ \
  --candidate_paths_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --candidate_num_paths 4 \
  --candidate_per_layer_topk 3 \
  --candidate_cross_modal_paths 8

# Step3
conda run -n mip-editor python -m causal_mip.data_pairs.build_pairs \
  --dataset clear \
  --base_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/datasets \
  --forget_ratio 5 \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_train.jsonl \
  --val_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --val_ratio 0.1

# Step6 from existing Step5 score files
conda run -n mip-editor python -m causal_mip.causal_scores.classify_paths \
  --scores_path \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_vision_text_20x8_cuda.jsonl \
  --output_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v1_quantile75 \
  --alpha 1.0 \
  --forget_quantile 0.75 \
  --retain_quantile 0.75
```

Step4/Step5 的完整 scoring 计算耗时较长，通常复现实验时可直接复用已有 Step5 score JSONL；需要扩大路径或 pair 时再重跑 Step5。

### 13.3 运行当前推荐 Step7 模板

关键：必须带 `--ptm_ckpt_batch_size 4`。

```bash
conda run -n mip-editor python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --ptm_ckpt_batch_size 4 \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_retain.jsonl \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_trial.json \
  --masked_rmisu_checkpoint_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_trial \
  --masked_rmisu_max_steps 200 \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.02 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.1 \
  --masked_rmisu_retain_kl_alpha 1.0 \
  --masked_rmisu_retain_ce_alpha 0.1 \
  --rmu_alpha 2.0 \
  --masked_rmisu_shared_alpha 2.0 \
  --learning_rate 5e-6 \
  --finetune_epochs 1 \
  --batch_size 1
```

### 13.4 Step8 评估

```bash
conda run -n mip-editor python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_trial \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_masked_rmisu_trial_val.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```



