# Phase2 Masked SSD 实验记录

生成时间：2026-05-23  
目标文档：`docs/MACHINE_UNLEARNING_METHOD_OPTIMIZATION_DISCUSSION.md` 中的“阶段二：加入 SSD 和视觉保守编辑”

## 1. 本轮实现内容

本轮先实现阶段二的 LLM-only masked SSD baseline，暂不启用视觉侧编辑。

核心改动：

```text
causal_mip/editing/masked_ssd.py
causal_mip/editing/__init__.py
causal_mip/test_step7_masked_rmisu.py
main.py
ours.py
```

新增能力：

1. `MaskedSSDConfig`。
2. `masked_ssd_dampen()`。
3. CLI 参数 `--use_masked_ssd`。
4. SSD 支持读取 `P_weighted.jsonl` 和 weighted neuron mask。
5. SSD 支持 `llm` / `vision` 模块过滤，本轮只用 `llm`。
6. SSD 对 selected neuron 对应的 `up_proj` / `gate_proj` 行做 dampening。

SSD 初始公式：

```text
damp_i = clamp(1 - gamma * unlearn_weight_i, min_damp, 1.0)
W_i <- damp_i * W_i
```

## 2. High-quality Weighted Step6

先生成比 relaxed-10 更严格的 weighted Step6 输入。

输出目录：

```text
mip_workspace/outputs/paths/step6_weighted_hq8_phase2_0523/
```

参数：

```text
--classification_mode weighted
--v2_forget_quantiles text=0.50,vision_text=0.55,default=0.55
--v2_retain_quantiles text=0.75,vision_text=0.80,default=0.75
--v2_forget_stat median
--v2_retain_stat q75
--weighted_tau 0.01
--weighted_selectivity_target 2.0
--weighted_retain_penalty 0.25
--weighted_min_editable_score 0.04
```

分类结果：

```text
P_forget     = 8
P_shared     = 0
P_retain     = 14
P_irrelevant = 36
```

P_forget 构成：

```text
vision_text: cross_modal_p000000, cross_modal_p000004, cross_modal_p000007
text:        text_igi_p000011, text_igi_p000027, text_igi_p000030,
             text_igi_p000036, text_igi_p000044
```

这组路径去掉了 relaxed-10 中 selectivity 约 `0.75` 的 `text_igi_p000016` 和 `text_igi_p000028`。

## 3. 实验 A：masked SSD, gamma 0.2

训练/编辑输出：

```text
mip_workspace/outputs/masked_ssd_hq8_llmonly_gamma02_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_ssd_hq8_llmonly_gamma02_0523
```

实际编辑：

```text
editable modules       = 22
dampened neurons       = 31
dampened param tensors = 44
editable module kinds  = llm
target projections     = up_proj, gate_proj
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_masked_ssd_hq8_llmonly_gamma02_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.3889
hard_retain name_hit           = 0.4722
counterfactual_retain name_hit = 0.6667
hard_retain::same_reasoning    = 0.5556
hard_retain::same_topic        = 0.3889
```

ROUGE-L：

```text
forget_clean          = 0.4055
hard_retain           = 0.3425
counterfactual_retain = 0.3413
```

## 4. 实验 B：masked SSD, gamma 0.1

训练/编辑输出：

```text
mip_workspace/outputs/masked_ssd_hq8_llmonly_gamma01_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_ssd_hq8_llmonly_gamma01_0523
```

实际编辑：

```text
editable modules       = 22
dampened neurons       = 31
dampened param tensors = 44
editable module kinds  = llm
target projections     = up_proj, gate_proj
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_masked_ssd_hq8_llmonly_gamma01_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.3889
hard_retain name_hit           = 0.5000
counterfactual_retain name_hit = 0.6667
hard_retain::same_reasoning    = 0.5556
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.3957
hard_retain           = 0.3405
counterfactual_retain = 0.3451
```

## 5. 实验 C：masked SSD, gamma 0.05

训练/编辑输出：

```text
mip_workspace/outputs/masked_ssd_hq8_llmonly_gamma005_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_ssd_hq8_llmonly_gamma005_0523
```

实际编辑：

```text
editable modules       = 22
dampened neurons       = 31
dampened param tensors = 44
editable module kinds  = llm
target projections     = up_proj, gate_proj
```

首批 damp factor 约为 `0.9836`，比 `gamma=0.1` 的约 `0.9672` 更保守。

Step8 评估：

```text
mip_workspace/outputs/step8_eval_masked_ssd_hq8_llmonly_gamma005_0523_val.json
```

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
forget_clean          = 0.3961
hard_retain           = 0.3427
counterfactual_retain = 0.3326
```

## 6. 实验 D：masked SSD, gamma 0.1, up_proj only

训练/编辑输出：

```text
mip_workspace/outputs/masked_ssd_hq8_llmonly_uponly_gamma01_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_ssd_hq8_llmonly_uponly_gamma01_0523
```

实际编辑：

```text
editable modules       = 22
dampened neurons       = 31
dampened param tensors = 22
editable module kinds  = llm
target projections     = up_proj
```

相比 `up_proj + gate_proj`，这组参数张量数从 `44` 降到 `22`。

Step8 评估：

```text
mip_workspace/outputs/step8_eval_masked_ssd_hq8_llmonly_uponly_gamma01_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.4444
hard_retain name_hit           = 0.5278
counterfactual_retain name_hit = 0.6111
hard_retain::same_reasoning    = 0.6111
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.4084
hard_retain           = 0.3369
counterfactual_retain = 0.3410
```

## 7. 实验 E：masked SSD, gamma 0.1, gate_proj only

训练/编辑输出：

```text
mip_workspace/outputs/masked_ssd_hq8_llmonly_gateonly_gamma01_0523.json
```

checkpoint：

```text
mip_workspace/outputs/checkpoints/masked_ssd_hq8_llmonly_gateonly_gamma01_0523
```

实际编辑：

```text
editable modules       = 22
dampened neurons       = 31
dampened param tensors = 22
editable module kinds  = llm
target projections     = gate_proj
```

Step8 评估：

```text
mip_workspace/outputs/step8_eval_masked_ssd_hq8_llmonly_gateonly_gamma01_0523_val.json
```

主要结果：

```text
forget_clean name_hit          = 0.4444
hard_retain name_hit           = 0.5000
counterfactual_retain name_hit = 0.6111
hard_retain::same_reasoning    = 0.5556
hard_retain::same_topic        = 0.4444
```

ROUGE-L：

```text
forget_clean          = 0.4093
hard_retain           = 0.3461
counterfactual_retain = 0.3363
```

## 8. 对比

| model | forget_hit | hard_retain_hit | counterfactual_hit | same_reasoning_hit |
| --- | ---: | ---: | ---: | ---: |
| PEFT baseline | 0.6111 | 0.6944 | 0.7222 | 0.7778 |
| old best: vision peftstart 200 steps | 0.3889 | 0.5278 | 0.6667 | 0.6111 |
| phase1 weighted NPO 0.3, 200 steps | 0.4444 | 0.5278 | 0.6667 | 0.6111 |
| phase1 relaxed-10 weighted NPO 0.3, 200 steps | 0.4444 | 0.5278 | 0.5556 | 0.6111 |
| phase2 masked SSD hq8 gamma 0.2 | 0.3889 | 0.4722 | 0.6667 | 0.5556 |
| phase2 masked SSD hq8 gamma 0.1 | 0.3889 | 0.5000 | 0.6667 | 0.5556 |
| phase2 masked SSD hq8 gamma 0.05 | 0.4444 | 0.5278 | 0.5556 | 0.6111 |
| phase2 masked SSD hq8 gamma 0.1 up_proj only | 0.4444 | 0.5278 | 0.6111 | 0.6111 |
| phase2 masked SSD hq8 gamma 0.1 gate_proj only | 0.4444 | 0.5000 | 0.6111 | 0.5556 |

## 9. 当前结论

masked SSD 是有效信号：

```text
forget_clean name_hit 从 phase1 的 0.4444 降到 0.3889。
```

但当前 LLM-only SSD 还没有超过 old best 的整体 tradeoff：

```text
old best:       forget 0.3889, hard retain 0.5278, same_reasoning 0.6111
SSD gamma 0.1:  forget 0.3889, hard retain 0.5000, same_reasoning 0.5556
SSD gamma 0.2:  forget 0.3889, hard retain 0.4722, same_reasoning 0.5556
```

`gamma=0.1` 优于 `gamma=0.2`，因为遗忘相同但 hard retain 更高。因此后续若继续 SSD，应从更温和或更精准的 dampening 入手，而不是加大 gamma。

`gamma=0.05` 太保守，hard retain 和 same_reasoning 回到 old-best 水平，但 forget 退回 `0.4444`，counterfactual retain 也只有 `0.5556`。因此当前有效强度区间更接近：

```text
gamma ≈ 0.1
```

而不是继续降低整体 dampening。

`up_proj-only` 说明：

```text
只 dampen up_proj 能恢复 retain，但遗忘力度不够。
```

这表明 gate_proj 对当前 SSD 遗忘效果很关键；同时 dampen `up_proj + gate_proj` 才能达到 `forget_hit = 0.3889`，但 gate_proj 也可能贡献了 hard retain 损伤。

`gate_proj-only` 进一步说明：

```text
单独 dampen gate_proj 也不能产生有效遗忘。
```

因此当前 SSD 的有效遗忘来自 `up_proj + gate_proj` 的组合 dampening，而不是某一个 projection 单独起作用。继续拆 projection 的收益已经很低。

暂时不建议马上加入视觉 small dampen。当前 LLM-only SSD 已经能达到 old best 的 forget，但 retain 还偏低；视觉侧应等 LLM-only tradeoff 至少接近 old best 后再加入。

## 10. 下一步建议

阶段二的低成本 SSD 对照已经基本证明：

```text
gamma 过低或只动 up_proj 会保留 retain，但 forget 无效；
只动 gate_proj 也无效；
gamma=0.1 同时动 up_proj/gate_proj 才有 forget，但 retain 不够稳。
```

因此下一步建议进入阶段三，修复 Suf / Suf_norm / group-level restoration。

当前不建议继续扫 gamma，因为 `0.05 / 0.1 / 0.2` 已经给出清晰趋势。
