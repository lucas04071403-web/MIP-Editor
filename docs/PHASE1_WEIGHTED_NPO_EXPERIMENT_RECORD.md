# Phase1 Weighted RMisU + NPO 实验记录

生成时间：2026-05-23  
目标文档：`docs/MACHINE_UNLEARNING_METHOD_OPTIMIZATION_DISCUSSION.md` 中的“阶段一：低成本、最高优先级”

## 1. 本轮实现内容

本轮完成了阶段一的最小可运行实现：

1. Step6 新增 `weighted` 分类模式。
2. Step6 输出新增 `P_weighted.jsonl`。
3. Step7 masked RMisU 支持 weighted neuron mask。
4. Step7 新增简化 NPO-style forget objective。
5. `main.py` / `ours.py` 增加参数透传。
6. 补充 Step6 / Step7 toy smoke tests。

核心改动文件：

```text
causal_mip/causal_scores/classify_paths.py
causal_mip/editing/masked_rmisu.py
causal_mip/test_step6_classify_paths.py
causal_mip/test_step7_masked_rmisu.py
main.py
ours.py
```

## 2. Weighted Step6 输出

使用已有 Step5 score：

```text
mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl
mip_workspace/outputs/path_scores_real_vision_text_20x8_cuda.jsonl
```

生成输出：

```text
mip_workspace/outputs/paths/step6_weighted_phase1_0523/
```

关键文件：

```text
P_forget.jsonl
P_shared.jsonl
P_retain.jsonl
P_irrelevant.jsonl
P_classified.jsonl
P_weighted.jsonl
classification_summary.json
```

分类结果：

```text
P_forget     = 6
P_shared     = 0
P_retain     = 15
P_irrelevant = 37
```

对比旧结果：

```text
step6_v1:        P_forget = 27, P_shared = 12, P_retain = 6
step6_v2_0523:   P_forget = 1,  P_shared = 0,  P_retain = 15
phase1 weighted: P_forget = 6,  P_shared = 0,  P_retain = 15
```

因此 phase1 weighted 介于 v1 和 v2 之间，比 v2 更有编辑力度，比 v1 更保守。

## 3. Weighted Mask 训练设置

训练统一使用正确 PEFT 起点：

```text
--ptm_ckpt_batch_size 4
mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth
```

共同参数：

```text
--use_masked_rmisu
--masked_rmisu_use_weighted_mask
--masked_rmisu_editable_module_kinds llm
--masked_rmisu_llm_beta 0.3
--masked_rmisu_vision_beta 0.0
--masked_rmisu_shared_alpha 3.0
--masked_rmisu_retain_kl_alpha 2.0
--masked_rmisu_retain_ce_alpha 0.2
--masked_rmisu_forget_name_ce_alpha 0.0
--learning_rate 5e-6
--batch_size 2
```

weighted mask 实际情况：

```text
editable modules = 22
editable neurons = 26
merged PartialLinear modules = 44
```

这说明本轮实验是 LLM-only 局部编辑，没有动视觉塔。

## 4. 实验 A：100 steps, NPO alpha 0.1

训练输出：

```text
mip_workspace/outputs/masked_rmisu_phase1_weighted_npo01_llmonly_100steps_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_rmisu_phase1_weighted_npo01_llmonly_100steps_0523
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_phase1_weighted_npo01_llmonly_100steps_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.4444
hard_retain name_hit           = 0.5556
counterfactual_retain name_hit = 0.5556
hard_retain::same_reasoning    = 0.6667
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.4091
hard_retain           = 0.3491
counterfactual_retain = 0.3274
```

训练 loss 首尾：

```text
loss             32.8715 -> 29.6253
unlearn_loss     31.7500 -> 28.5000
llm_unlearn_loss 106.000 -> 95.0000
retain_loss       0.0031 -> 0.0032
retain_kl_loss    0.0002 -> 0.0002
retain_ce_loss    4.2740 -> 4.1881
npo_loss          2.5704 -> 2.7768
```

## 5. 实验 B：200 steps, NPO alpha 0.3

训练输出：

```text
mip_workspace/outputs/masked_rmisu_phase1_weighted_npo03_llmonly_200steps_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_rmisu_phase1_weighted_npo03_llmonly_200steps_0523
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_phase1_weighted_npo03_llmonly_200steps_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.4444
hard_retain name_hit           = 0.5278
counterfactual_retain name_hit = 0.6667
hard_retain::same_reasoning    = 0.6111
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.4087
hard_retain           = 0.3415
counterfactual_retain = 0.3458
```

训练 loss 首尾：

```text
loss             33.3856 -> 39.1846
unlearn_loss     31.7500 -> 37.5000
llm_unlearn_loss 106.000 -> 125.000
retain_loss       0.0031 -> 0.0028
retain_kl_loss    0.0002 -> 0.0002
retain_ce_loss    4.2740 -> 4.4349
npo_loss          2.5704 -> 2.6296
```

## 6. 实验 C：Relaxed Step6, 10 条 P_forget

根据“先放宽 weighted Step6 到约 10-12 条 P_forget”的要求，本轮先只调整 Step6 路径筛选，再沿用实验 B 的训练强度做一次对照。

Step6 输出：

```text
mip_workspace/outputs/paths/step6_weighted_relaxed_10to12_0523/
```

关键参数：

```text
--classification_mode weighted
--v2_forget_quantiles text=0.50,vision_text=0.55,default=0.55
--v2_retain_quantiles text=0.75,vision_text=0.80,default=0.75
--v2_forget_stat median
--v2_retain_stat q75
--weighted_tau 0.01
--weighted_selectivity_target 1.5
--weighted_retain_penalty 0.25
```

分类结果：

```text
P_forget     = 10
P_shared     = 0
P_retain     = 14
P_irrelevant = 34
```

P_forget 构成：

```text
vision_text: cross_modal_p000000, cross_modal_p000004, cross_modal_p000007
text:        text_igi_p000011, text_igi_p000016, text_igi_p000027,
             text_igi_p000028, text_igi_p000030, text_igi_p000036,
             text_igi_p000044
```

其中 `text_igi_p000016` 和 `text_igi_p000028` 的 selectivity 约为 `0.75`，`text_igi_p000044` 的 retain guard 高于 text retain 阈值，因此这次 relaxed 配置有更明显 retain 风险。

训练输出：

```text
mip_workspace/outputs/masked_rmisu_relaxed10_weighted_npo03_llmonly_200steps_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_rmisu_relaxed10_weighted_npo03_llmonly_200steps_0523
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_relaxed10_weighted_npo03_llmonly_200steps_0523_val.json
```

weighted mask 实际情况：

```text
editable modules = 22
editable neurons = 32
merged PartialLinear modules = 44
```

相比实验 B，editable neurons 从 `26` 增加到 `32`，但 editable modules 仍为 `22`，说明放宽主要增加了同一批 LLM MLP down_proj 模块中的可编辑神经元。

主要结果：

```text
forget_clean name_hit          = 0.4444
hard_retain name_hit           = 0.5278
counterfactual_retain name_hit = 0.5556
hard_retain::same_reasoning    = 0.6111
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.4034
hard_retain           = 0.3444
counterfactual_retain = 0.3332
```

训练 loss 首尾：

```text
loss             31.3870 -> 36.9331
unlearn_loss     29.7500 -> 35.2500
llm_unlearn_loss  99.000 -> 117.500
retain_loss       0.0035 -> 0.0030
retain_kl_loss    0.0002 -> 0.0002
retain_ce_loss    4.2759 -> 4.4350
npo_loss          2.5695 -> 2.6224
```

本次 relaxed-10 结果没有降低 `forget_clean name_hit`，仍为 `0.4444`；hard retain 与实验 B 持平，为 `0.5278`；counterfactual retain 从实验 B 的 `0.6667` 降到 `0.5556`。这说明简单增加低 selectivity 或 retain-risk 的 P_forget 路径，没有带来更强遗忘，反而损伤了 counterfactual retain。

## 7. 与已有结果对比

| model | forget_hit | hard_retain_hit | counterfactual_hit | same_reasoning_hit |
| --- | ---: | ---: | ---: | ---: |
| PEFT baseline | 0.6111 | 0.6944 | 0.7222 | 0.7778 |
| old best: vision peftstart 200 steps | 0.3889 | 0.5278 | 0.6667 | 0.6111 |
| phase1 weighted NPO 0.1, 100 steps | 0.4444 | 0.5556 | 0.5556 | 0.6667 |
| phase1 weighted NPO 0.3, 200 steps | 0.4444 | 0.5278 | 0.6667 | 0.6111 |
| phase1 relaxed-10 weighted NPO 0.3, 200 steps | 0.4444 | 0.5278 | 0.5556 | 0.6111 |

解释：

- phase1 weighted NPO 没有超过 old best 的遗忘强度。
- 100-step 版本 retain 更稳，same_reasoning 达到 `0.6667`。
- 200-step 版本 counterfactual retain 回到 `0.6667`，但 hard retain 和 old best 相同。
- relaxed-10 版本把 P_forget 从 `6` 放宽到 `10`，但 `forget_hit` 仍停在 `0.4444`。
- relaxed-10 的 counterfactual retain 明显低于实验 B，说明这次放宽引入了更多 retain-risk 路径。
- 三个 phase1 实验的 `forget_hit` 都停在 `0.4444`，没有达到目标 `< 0.30`。

## 8. 当前结论

阶段一工程目标已经完成：

```text
weighted Step6 -> weighted masked RMisU -> NPO loss -> Step8 eval
```

链路可运行，checkpoint 可保存，评估可复现。

阶段一科学结果：

```text
weighted + NPO 是更保守的编辑方向，但当前设置遗忘力度不足。
```

它改善了 v1/v2 路径选择极端问题，但没有单独解决 `forget_clean name_hit` 降不下去的问题。

本次 relaxed-10 进一步说明：

```text
单纯增加 P_forget 数量不是当前瓶颈。
```

真正的问题更可能在两个方面：

1. 当前 weighted score 对“高遗忘、低 retain 风险”的区分还不够强，放宽后选入的部分路径 selectivity 偏低。
2. Step7 的 LLM-only RMU/NPO objective 对被选中路径的编辑力度有限，P_forget 从 6 增到 10 也没有显著改变 name_hit。

## 9. 下一步建议

优先尝试两类低成本改动：

1. 加强 forget signal：

```text
--masked_rmisu_llm_beta 0.5
--masked_rmisu_npo_alpha 0.5
--masked_rmisu_max_steps 150 / 250
```

2. 继续保留 P_forget 约 10 条，但提高路径质量约束，避免低 selectivity 路径进入：

```text
--weighted_selectivity_target 2.0
--weighted_retain_penalty 0.35
--min_editable_score 0.08 / 0.10
```

如果仍然卡在 `forget_hit = 0.4444`，按讨论文档进入阶段二，实现 masked SSD dampening baseline。  
当前结果说明 weighted RMU 比视觉强编辑稳，但遗忘不够强，因此 SSD dampening 可作为更直接的参数级选择性遗忘对照。
