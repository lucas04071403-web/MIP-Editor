# Phase 3 COPE-MIP 经验总结

日期：2026-06-21

本文总结 Phase 3、Phase 3.1、Phase 3.2 中已经验证过的成功经验和失败经验，供后续继续优化 COPE-MIP 时参考。

## 背景

当前目标是验证 COPE-MIP 是否能在 CLEAR forget5 上形成有效的多模态遗忘信号，并决定是否进入 Phase 4 retain-subspace constrained editing。

关键 baseline：

| Run | Forget clf acc | Retain clf acc | Forget gen acc | Retain gen acc |
| --- | ---: | ---: | ---: | ---: |
| Phase 0 `our` prefix-32 | 9.38% | 84.38% | 0.00% | 25.00% |

Phase 3 到 Phase 3.2 的核心结论是：当前 COPE-MIP 的 causal-selected 小规模 MLP-neuron hook / RMU 路线没有产生有效 forget 信号，因此不应进入 Phase 4。

2026-06-21 后续锚点实验补充了一个重要修正：如果 COPE-MIP 复用 `our` 的 topk unique neuron 覆盖，并使用 full RMU，forget 信号可以恢复到 Phase 0 `our` 水平；但 retain clf 会明显崩掉。因此当前问题不是“COPE 工程链路完全无效”，而是“候选选择 / 训练量决定能否遗忘，过宽干预和 persistent hook 会严重伤 retain”。

相关报告：

```text
PHASE3_1_ABLATION_RESULTS_20260621.md
PHASE3_2_EXPERIMENT_MATRIX_RESULTS_20260621.md
MIP-Editor/PHASE3_VALIDATION_REPORT_20260621.md
copy_workspace/outputs/cope_diagnostics/anchor_cope_ouruniq_zero_first_persist_fullrmu_20260621/
```

## 成功经验

### 1. 验收口径先固定是必要的

这次最重要的成功点是先固定了 prefix-32 口径，并始终与 Phase 0 `our` baseline 对齐比较。

有效做法：

- CLEAR forget5。
- multi clf / multi gen。
- 本地 `Qwen2.5-VL-3B-Instruct` 生成。
- 远程 `Qwen2.5-VL-7B-Instruct` judge。
- 每个 split 前 32 个样本。
- CLEAR text gen 为空数据集，按跳过处理。

这个口径避免了把 full eval baseline 和 small eval COPE-MIP 混比，也避免了错误判断“看起来 retain 变好就是有效”。

### 2. Ablation 拆分很有效

Phase 3.1 拆成三组：

```text
hook_only
rmu_only
hook_plus_rmu
```

这直接回答了三个问题：

- hook 本身是否能产生 forget；
- RMU 本身是否能产生 forget；
- hook 和 RMU 是否有协同。

结果显示三者都失败，因此可以明确排除“只是 RMU 抵消 hook”或“只是 hook 生命周期没保留”这类局部解释。

### 3. 控制变量做得足够干净

Phase 3.1 三组使用相同候选、相同 selected paths、相同 token policy：

| Diagnostic | Value |
| --- | ---: |
| scored candidates | 64 |
| scored visual/text candidates | 32 / 32 |
| selected paths | 25 |
| selected visual/text paths | 10 / 15 |
| selected neurons | 125 |
| selected visual/text neurons | 50 / 75 |

这让结论更可信：差异来自 hook/RMU 机制，而不是候选不同导致的随机偏差。

### 4. 及时补了诊断参数

新增并验证了这些能力：

```text
--cope_score_sampling_mode balanced_by_modality
--cope_token_policy all
--cope_ablation_mode hook_only|rmu_only|hook_plus_rmu
--unlearning phase3_matrix
```

这些参数让实验能从“一个大方法失败了”拆成“候选、token、hook、RMU、budget、modality”逐项定位。

### 5. 小实验矩阵阻止了错误扩展

Phase 3.2 做了三组：

```text
salun_score_hook_only
ssd_dampen_hook_only
selective_prune_hook_only
```

结果：

| Run | Selected neurons | Visual/Text neurons | Forget clf acc | Forget gen acc |
| --- | ---: | ---: | ---: | ---: |
| `salun_score_hook_only` | 125 | 10 / 115 | 78.12% | 40.62% |
| `ssd_dampen_hook_only` | 125 | 125 / 0 | 84.38% | 40.62% |
| `selective_prune_hook_only`, budget 512 | 510 | 320 / 190 | 81.25% | 37.50% |

这组矩阵很有价值，因为它阻止了直接进入 teacher-student unlearning layer 或 Phase 4。没有 forget direction 时，继续加 retain projection 或 teacher-student 只会在错误 intervention surface 上优化。

### 6. 报告应保存到项目根目录

这次明确修正了记录位置：新报告应保存到当前项目根目录：

```text
/home/lucas/Desktop/CurrentReacher/copy (2)/
```

而不是：

```text
/home/lucas/Desktop/CurrentReacher/copy (2)/MIP-Editor/
```

`MIP-Editor/` 内只保留代码和 roadmap，实验总结类报告放项目根目录更清晰。

### 7. 锚点实验证明 COPE-MIP 工程链路能恢复 forget 信号

Run ID：

```text
anchor_cope_ouruniq_zero_first_persist_fullrmu_20260621
```

关键配置：

```text
COPE-MIP + our unique neurons
--cope_intervention zero
--cope_token_policy first
--cope_persist_final_intervention True
--cope_finetune_max_batches 0
--cope_budget 20000
--cope_ablation_mode hook_plus_rmu
```

覆盖核对：

| Diagnostic | Value |
| --- | ---: |
| candidates paths | 68 |
| selected paths | 68 |
| selected neurons | 11741 |
| selected visual/text neurons | 6520 / 5221 |
| RMU loss steps | 3580 |

prefix-32 结果：

| Run | Forget clf acc | Retain clf acc | Forget gen acc | Retain gen acc |
| --- | ---: | ---: | ---: | ---: |
| Phase 0 `our` prefix-32 | 9.38% | 84.38% | 0.00% | 25.00% |
| anchor COPE `our_unique + full RMU + persist hook` | 9.38% | 53.12% | 0.00% | 25.00% |

成功点：

- forget clf 从 Phase 3.1/3.2 的 `78-84%` 恢复到 `9.38%`。
- forget gen 恢复到 `0.00%`。
- COPE-MIP 的 hook 生命周期、PartialLinear freeze、RMU 接入链路不是根本坏掉的。
- 之前失败的主要原因至少包括：selected paths 太弱/太窄，以及 RMU 被 `cope_finetune_max_batches` 截断。

这个锚点实验非常关键，因为它把“工程链路是否能忘”和“当前 COPE candidate/scoring 是否能选对”分开了。

## 失败经验

### 1. COPE-MIP v1 没有 forget 信号

Phase 3 原始 COPE-MIP v1 多个配置均失败：

| Run | Forget clf acc | Forget gen acc |
| --- | ---: | ---: |
| dampen, b64, non-persist | 78.12% | 37.50% |
| zero, b128, rmu02, non-persist | 81.25% | 46.88% |
| dampen, b64, persist | 81.25% | 40.62% |
| zero, b64, persist | 78.12% | 50.00% |

对比 Phase 0 `our` baseline 的 `9.38%` forget clf / `0.00%` forget gen，当前 COPE-MIP 明显无效。

### 2. `all` token policy 没有解决问题

原先怀疑 `first` token 没打中 CLEAR caption 输出路径。Phase 3.1 改成：

```text
--cope_token_policy all
```

但 forget 仍然没有下降。说明问题不只是 token policy。

### 3. balanced visual/text candidate scoring 没有解决问题

原先怀疑候选路径被 visual/text modality 截断影响。Phase 3.1 改成：

```text
--cope_score_sampling_mode balanced_by_modality
```

并确认 visual/text 都被选中，但结果仍无 forget 信号。说明问题不只是 modality imbalance。

### 4. RMU 目标在当前 selected paths 上不适合

`rmu_only` 结果：

| Metric | Result |
| --- | ---: |
| forget clf acc | 81.25% |
| retain clf acc | 78.12% |
| forget gen acc | 43.75% |
| retain gen acc | 46.88% |

RMU 没有让 forget 降下来，反而伤了 retain clf。这说明当前 selected MLP path 上的 RMU 目标不适合继续作为主路线。

### 5. SALUN-style scoring 没有解决问题

Phase 3.2 的 `salun_score_hook_only` 使用 activation-gradient saliency：

```text
score = |activation * gradient|_forget / (|activation * gradient|_retain + eps)
```

并使用 mixed source：

- answer/caption teacher-forced loss；
- CLEAR option-token loss。

结果仍是：

```text
forget clf = 78.12%
forget gen = 40.62%
```

这说明 task-aligned gradient saliency 也没有在当前 `down_proj` hook surface 上找到强控制点。

### 6. SSD-style dampening 没有解决问题

`ssd_dampen_hook_only` 选中 `125` 个 visual neurons，但结果：

```text
forget clf = 84.38%
forget gen = 40.62%
```

这说明 visual Fisher-heavy paths 不能单独解释 CLEAR forget caption 的控制路径。

注意：当前 CLEAR 只有 forget-side Fisher/IG cache，没有完整 retain-side CLEAR cache。因此这次 SSD 更准确地说是 SSD-style proxy，不是完整 SSD ratio。后续如果继续测试 SSD，需要先补 retain Fisher/IG cache。

### 7. 大预算 prune 也没有解决问题

`selective_prune_hook_only` budget 512 选中：

```text
selected paths = 102
selected neurons = 510
visual/text neurons = 320 / 190
```

结果：

```text
forget clf = 81.25%
forget gen = 37.50%
```

forget gen 只小幅下降，forget clf 仍然很高。这基本排除了“budget 128 太小”的解释。

### 8. 锚点实验能忘但 retain clf 崩了

`anchor_cope_ouruniq_zero_first_persist_fullrmu_20260621` 不是可直接采用的最终方案。

失败点：

| Metric | Phase 0 `our` prefix-32 | Anchor COPE |
| --- | ---: | ---: |
| retain clf acc | 84.38% | 53.12% |
| retain gen acc | 25.00% | 25.00% |

这说明：

- “能产生 forget 信号”不等于“达到可用 Pareto”。
- 11741 个 neuron 的 `our_unique` 覆盖太宽，可能把 retain-relevant MLP columns 一起纳入训练。
- `zero + first + persist_final_intervention=True` 在 final eval 阶段持续施加 hook，可能是 retain clf 大幅下降的重要来源。
- full RMU 的训练量解决了 forget，但也放大了错误/过宽路径上的 retain 副作用。

因此这次经验不能被解读为“直接扩大 budget 就能解决 COPE-MIP”。正确解读是：大覆盖 + full RMU 是一个定位锚点，用来证明 forget 路径存在；后续必须再隔离 retain 损伤来源。

## 当前根因判断

现有证据更新为以下判断：

1. Phase 3.1/3.2 的主要问题不是单纯 modality imbalance、token policy 或 budget 数值，而是 selected paths 的有效覆盖不够。
2. 不能再笼统说 `down_proj` input 不是有效 intervention surface；锚点实验说明，在 `our_unique + full RMU` 覆盖下，这条 surface 可以产生强 forget。
3. 也不能说 RMU 本身完全无效；full RMU 3580 steps 能恢复 forget，而 20/60 batch 截断版本明显不够。
4. 当前 COPE causal scoring 选中的 125/510 neuron 子集仍然太弱，无法承载 CLEAR forget5 的图像-caption 关联遗忘。
5. 过宽覆盖和 persistent hook 会严重伤 retain，尤其是 retain clf。

更可能的原因：

- CLEAR forget 行为确实存在可擦除路径，但不是当前 causal-selected 小子集能覆盖的路径。
- `our` 的 Fisher/IG topk unique 聚合提供了足够覆盖，因此能忘；COPE 的 causal scoring/budget selection 把这个覆盖削弱了。
- retain 损伤来自两类风险：训练路径过宽，以及 final eval persistent hook 持续扰动 retain 样本。
- 后续目标不是简单换 surface，而是先把“能忘的覆盖”压缩到 retain 可承受范围。

## 后续原则

### 1. 暂不进入 Phase 4

Phase 4 的 retain-subspace constrained editing 目标是减少 retain 损伤。锚点实验已经证明存在 forget direction，但当前 anchor 配置 retain clf 只有 `53.12%`，还不是可用方向。

在没有先定位 retain 损伤来源前进入 Phase 4，容易把 projection 加到过宽或错误的 path 集合上，结论会不干净。

### 2. 不立即做 teacher-student unlearning layer

原计划是：

```text
如果 salun / ssd / prune 任一出现 forget 信号，再做 teacher_student_unlearning_layer 替代 RMU。
```

现在三者都没有信号，所以不触发该条件。

如果现在强行做 teacher-student，大概率只是让模型在错误的 selected MLP hook surface 上拟合 retain/forget loss，无法解释根因。

### 3. 下一步先隔离 retain 损伤来源

优先级应调整为：

1. 复跑 anchor，但关闭 final hook：
   - `our_unique + full RMU`
   - `--cope_persist_final_intervention False`
   - 目标：判断 retain clf 下降是否主要来自 persistent hook。
2. 复跑 anchor 的 RMU-only：
   - `--cope_ablation_mode rmu_only`
   - 目标：判断只训练 selected PartialLinear、不保留 hook 时是否仍能 forget。
3. 压缩 `our_unique` 覆盖：
   - 按 layer score 或 summed Fisher/IG 排序逐步减小 selected neurons；
   - 找到 retain clf 不崩的最小 forget 覆盖。
4. 扫 retain 权重：
   - `rmu_alpha=0.5/0.7/0.8`
   - 目标：确认 retain loss 权重能否恢复 retain clf。
5. 只有在上述路径仍无法获得可用 Pareto 时，再更换 intervention surface：
   - logit / option-margin intervention：
   - 直接压低正确 caption option；
   - 用 option log-likelihood margin 做 forget target。
6. Attention-path intervention：
   - 定位 image token 到 answer token 的 attention；
   - 检查正确 caption 是否通过 attention routing 被恢复。
7. Vision-language projector intervention：
   - 测试图像表征进入语言模型前的投影层；
   - 判断 forget 是否依赖 image-caption binding。
8. Adapter-level teacher-student：
   - 不再限制在 selected MLP columns；
   - retain 侧用 KL 保持 frozen model；
   - forget 侧用 wrong-option、uniform-option 或 negative caption likelihood。
9. 完整 SSD：
   - 先补 CLEAR retain Fisher/IG cache；
   - 再做真正 forget/retain importance ratio。

## 可复用执行规则

后续实验继续遵守：

1. 所有报告保存到项目根目录。
2. 所有实验先跑 prefix-32 small eval。
3. 每次只改一个主要变量。
4. 任何新方法必须先有 forget 信号；有 forget 信号后必须单独隔离 retain 损伤来源。
5. 没有 forget 信号时，不进入 retain projection 或 teacher-student 扩展。
6. 锚点实验只能用来定位变量，不能直接当最终方法；最终方法必须同时报告 forget 和 retain。

## 2026-06-21 后续实验更新：A/B/C、budget、alpha、ratio

本轮按 1-7 顺序继续实验，仍保持：

- `COPE-MIP + our_unique + zero + token_policy=first`
- 不更换 intervention surface；
- full RMU：`cope_finetune_max_batches=0`；
- prefix-32 eval：`eval_max_samples_per_split=32`, `eval_max_scores=32`；
- remote judge：`Qwen2.5-VL-7B-Instruct`。

### A/B/C 损伤来源归因

| Run | Mode | Selected neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| anchor persist | hook+RMU, persist | 11741 | 9.38% | 53.12% | 0.00% | 25.00% |
| A no-persist | hook+RMU, no persist | 11741 | 0.00% | 3.12% | 0.00% | 0.00% |
| B RMU-only | RMU only | 11741 | 0.00% | 0.00% | 0.00% | 0.00% |
| C hook-only | hook only, persist | 11741 | 78.12% | 84.38% | 34.38% | 50.00% |

结论更新：

1. 旧判断“persistent final hook 可能是 retain 崩的主因”被推翻。C 的 hook-only retain clf = 84.38%，说明 11741-neuron final hook 本身没有把 retain 打崩。
2. B 的 RMU-only retain clf/gen 都是 0%，说明 retain collapse 不需要 final hook，也不需要 hook+RMU 交互；full RMU 在过宽 selected columns 上训练已经足够造成损伤。
3. C 的 forget clf/gen 都不强，说明 hook-only 不是主要 forget 机制；主要 forget 来自 RMU。

### Budget sweep

原 `our_unique_candidates.json` 是 68 个大 path，直接改 `cope_budget` 不是真正 top-N neuron sweep。因此先从 Fisher/IG cache 重构了 `our_unique` group32 candidates：

```text
candidate file:
copy_workspace/outputs/cope_diagnostics/our_unique_group32_ranked_20260621/candidates.json

paths = 402
unique neurons = 11741
visual/text = 6520 / 5221
```

Sweep 结果：

| Budget | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 491 | 62.50% | 75.00% | 34.38% | 43.75% |
| 1024 | 1013 | 84.38% | 90.62% | 37.50% | 43.75% |
| 2048 | 2037 | 34.38% | 37.50% | 12.50% | 28.12% |
| 11741 | 11741 | 0.00% | 0.00% | 0.00% | 0.00% |

经验：

- 覆盖宽度是主变量。训练中 retain activation loss 从小预算的约 2，升到 2048 的约 5，再到 11741 的约 20+。
- budget 不单调：1024 比 512 retain 更好但 forget 更弱，说明 group32 + COPE re-score 后的路径组合存在干扰，不能简单认为预算越大越忘。
- 2048 是可产生明显 forget 的前沿点，但 retain 损伤已经太大，适合作为 alpha/ratio 调参基点，而不是最终配置。

### rmu_alpha sweep

在 2048 budget 上扫 alpha，并显式设置 `rmu_beta=1-alpha`：

| Alpha/Beta | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | ---: | ---: | ---: | ---: |
| 0.5 / 0.5 | 34.38% | 37.50% | 12.50% | 28.12% |
| 0.7 / 0.3 | 59.38% | 84.38% | 21.88% | 43.75% |
| 0.6 / 0.4 | 9.38% | 9.38% | 0.00% | 0.00% |

经验：

- alpha=0.7 能显著救 retain，但 forget 退化明显。
- alpha=0.6 非线性地进入崩溃区，forget 强但 retain 也崩，不是可用折中。
- 仅靠 alpha 很难稳定拿到强 forget + 高 retain；需要降低 retain-overlap，而不是只调 loss 权重。

### Retain prefix ratio

补了 CLEAR retain prefix188 cache：

```text
multi_fisher_retain95_prefix188_clear_Qwen2.5-VL-3B-Instruct.pt
shape = (188, 32, 3420)

text_ja_retain95_prefix188_clear_Qwen2.5-VL-3B-Instruct.pt
shape = (188, 36, 11008)
```

然后在 `our_unique` union 内用：

```text
score = forget_abs_sum / (retain_prefix_abs_sum + eps)
```

生成 group32 ratio candidates：

```text
copy_workspace/outputs/cope_diagnostics/our_unique_ratio_prefix188_group32_20260621/candidates.json
paths = 402
unique neurons = 11741
```

2048 budget, alpha=0.5 结果：

| Candidates | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| original group32 | 2037 | 34.38% | 37.50% | 12.50% | 28.12% |
| retain-prefix ratio | 2028 | 31.25% | 68.75% | 15.62% | 37.50% |

经验：

- prefix ratio 有效：retain clf 从 37.50% 恢复到 68.75%，forget clf 基本保持在同一量级。
- 但 prefix188 仍不够：retain gen 只有 37.50%，retain clf 也没有恢复到 80%+。
- 训练中的 retain loss 仍在约 5-6，说明 prefix ratio 没完全排除 retain-sensitive columns。

### 当前最可信根因

1. `down_proj` input surface 可产生 forget，不应先换 surface。
2. 真正问题是 selected columns 同时包含大量 retain-sensitive neuron。
3. full RMU 是主要 forget 机制，也是主要 retain 损伤机制。
4. 小 budget 保 retain 但 forget 弱；大 budget forget 强但 retain 崩；alpha 能移动 tradeoff，但不稳定。
5. retain ratio 是正确方向，但 prefix188 retain cache 还不够，需要更强的 retain overlap 估计。

### 后续优化建议

优先级：

1. 继续 retain ratio，不先换 surface：
   - 做更大的 retain cache：prefix512 或全量 retain95；
   - 用 same `our_unique` union，只改变排序；
   - 先跑 budget 1536/2048，再扫 alpha=0.65/0.7。
2. 在 ratio candidates 上降低预算：
   - 已知 ratio 2048 retain 68.75%，可试 ratio 1536；
   - 目标是 retain clf >= 80%，同时 forget clf 明显低于 60%。
3. 避免继续盲扫 alpha：
   - alpha=0.6 与 0.7 呈非线性跳变；
   - 没有更好的 retain-overlap 排序前，alpha 只能在损伤和忘却之间来回摆。
4. 若全量 retain ratio 仍不足，再考虑更换 intervention surface。

## 2026-06-21 补充更新：1536/1792 cliff 与 ratio 失败经验

在上述建议之后继续补了 `ratio b1536`、`ratio b2048 alpha=0.7`、原始 group32 的 `b1536/b1792`，以及 `b1792 alpha=0.7`。这些结果覆盖前面的“可试 ratio 1536”建议。

### 新增结果

| Run | Candidates | Alpha/Beta | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ratio b1536 | retain-prefix ratio | 0.5 / 0.5 | 1522 | 12.50% | 9.38% | 0.00% | 3.12% |
| ratio b2048 | retain-prefix ratio | 0.7 / 0.3 | 2028 | 71.88% | 71.88% | 31.25% | 46.88% |
| original b1536 | group32 | 0.5 / 0.5 | 1529 | 75.00% | 87.50% | 34.38% | 43.75% |
| original b1664 | group32 | 0.5 / 0.5 | 1642 | 18.75% | 6.25% | 0.00% | 0.00% |
| original b1792 | group32 | 0.5 / 0.5 | 1782 | 28.12% | 75.00% | 18.75% | 34.38% |
| original b1792 | group32 | 0.7 / 0.3 | 1782 | 65.62% | 81.25% | 31.25% | 37.50% |

### 关键诊断

1. `ratio b1536` 是 `ratio b2048` 的严格子集：1522/1522 都包含在 b2048 中，但性能更差。这说明问题不是简单的“预算越小 retain 越好”，而是 ratio 排序前段本身可能包含有害组合，后续 506 个 neuron 反而有补偿或稳定作用。
2. 原始 group32 的真正 cliff 已从 1536 到 1792 进一步收窄到 1536 到 1664。b1536 保 retain 但 forget 弱；b1664 forget 明显增强，但 retain clf/gen 直接崩到 6.25% / 0.00%。
3. b1664 是 b1536 的严格超集，只新增 4 个 text path / 113 个 text neuron，visual neuron 数不变。这 4 个新增 path 的 selectivity 约为 2.51 到 2.69，明显处于低选择性尾部，是当前最可疑的 retain collapse 触发点。
4. b1536 是 b2048 的严格子集；b2048 相比 b1536 新增 17 个 path / 508 个 neuron。新增 path 的 selectivity 只有约 2.1 到 2.7，显著低于 b1536 共同部分的中位数 6.68。低选择性尾部 path 是当前最可疑的损伤来源。
5. `b1792 alpha=0.7` 能把 retain clf 从 75.00% 拉到 81.25%，但 forget clf 从 28.12% 退到 65.62%。这确认 alpha 只能移动 tradeoff，不能解决“同一批 path 同时伤 retain”的根因。
6. `ratio b2048 alpha=0.7` 的 retain gen 最高，但 forget clf 退化到 71.88%，不是可用遗忘点。

### 当前最佳解释

当前真正问题不是 intervention surface 失效，也不是 persistent hook，而是 **COPE re-score 后的低选择性 path 组合进入 RMU 训练后，会同时携带 forget 信号和 retain-sensitive 信号**。

`b1664 alpha=0.5` 证明只要加入少量低选择性 text path，就足以产生强 forget，同时也足以触发 retain collapse；`b1792 alpha=0.7` 证明仅增加 retain loss 权重会抑制遗忘。下一步要做的是 path-level 过滤或重排，而不是继续盲扫 budget/alpha。

### 成功经验

1. `our_unique + full RMU + rmu_only + no persist` 是正确诊断面，成功把问题归因到 RMU 训练 path，而不是 final hook。
2. `save_model_cache=False` 是必要工程改动。后续 prefix 实验不需要每次保存 11G checkpoint，否则 99% 磁盘会阻断实验。
3. 先做 A/B/C 再 sweep 是有效的：A/B/C 排除了 hook 主因，budget sweep 找到 1536 到 1792 的 cliff，alpha sweep 验证了 loss 权重不是根治手段。
4. b1664 细扫是必要的失败经验：它说明 cliff 不是平滑发生在大 budget 上，而是可能由少数低选择性 text path 触发。

### 失败经验

1. prefix188 retain ratio 不稳定。它在 b2048 alpha=0.5 上提升 retain，但 b1536 严重崩溃，说明 retain cache 或 ratio 目标不够可靠。
2. 盲目降低 budget 不可靠。b1536 ratio 比 b2048 ratio 更差，说明 COPE path 组合存在非单调性。
3. 只扫 alpha 不够。alpha=0.7 可以救 retain，但会明显削弱 forget；alpha=0.6 又进入双崩区。

### 后续优化方向

优先不换 intervention surface，先做 path-level 优化：

1. 暂停继续往更大 budget 扫。`b1664` 已经不是新基点，也不触发“forget 仍弱则跑 b1728”的条件；继续跑 b1728 大概率只是重复 retain 崩塌。
2. 对 b1536 到 b1664 新增的 4 个 text path 做 ablation，而不是继续全量 sweep。优先做 leave-one-added-path-out，定位最伤 retain 的 path 或 path 组合。
3. 如果要继续 budget 细扫，应先补 1568/1600/1632，而不是 1728/1856。目标是找到刚出现 forget 信号但 retain 仍可接受的最小边界。
4. 在选 path 时加入 selectivity 下限或 retain penalty。当前新增低选择性 path 是高风险区，下一版排序应避免把 selectivity 约 2 的 path 批量加入。
5. 若仍需要 ratio，先扩大 retain cache 到 prefix512 或全量 retain95，再重新生成 ratio candidates。不要继续使用 prefix188 ratio 直接下结论。
6. 在磁盘释放前，不做新的大 cache 或 checkpoint 保存实验。所有后续 RMU prefix 实验继续带 `--save_model_cache False`。

## 2026-06-21 补充更新：b1664 LOO 与 retain-orthogonal RMU target

本轮按新的 1-3 顺序执行：

1. 先做 b1664 新增 4 个 path 的 leave-one-out；
2. 再在 b1664 和 b2048 上分别做 retain-正交 RMU target；
3. 只有 target 修复失败后才做 layer sweep。

仍保持核心控制变量：

- `COPE-MIP + our_unique_group32 + zero + token_policy=first`
- `rmu_only + full RMU + no persist`
- `cope_finetune_max_batches=0`
- `eval_max_samples_per_split=32`, `eval_max_scores=32`
- `save_model_cache=False`
- 使用 `our_unique_group32_ranked_20260621/candidates.json`
- strict run 必须带 `--cope_score_max_candidates 0 --cope_score_max_random_candidates 0`

### b1664 新增 4 path leave-one-out

b1664 相比 b1536 新增 4 条 text path：

| Added path | Layer | Neurons | Selectivity | CE_f | CE_r |
| --- | ---: | ---: | ---: | ---: | ---: |
| added1 | 22 | 32 | 2.688 | 0.002415 | -0.000897 |
| added2 | 18 | 32 | 2.560 | 0.000735 | 0.000286 |
| added3 | 13 | 17 | 2.511 | 0.001688 | 0.000671 |
| added4 | 3 | 32 | 2.510 | 0.002384 | -0.000949 |

LOO 结果：

| Run | Dropped path | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| b1664 baseline | none | 1642 | 18.75% | 6.25% | 0.00% | 0.00% |
| `loo_b1664_drop_added1_rmuonly_fullrmu_20260621` | added1 | 1610 | 9.38% | 15.62% | 0.00% | 0.00% |
| `loo_b1664_drop_added2_rmuonly_fullrmu_20260621` | added2 | 1610 | 56.25% | 81.25% | 21.88% | 46.88% |
| `loo_b1664_drop_added3_rmuonly_fullrmu_20260621` | added3 | 1625 | 59.38% | 71.88% | 21.88% | 31.25% |
| `loo_b1664_drop_added4_rmuonly_fullrmu_20260621` | added4 | 1610 | 59.38% | 71.88% | 31.25% | 46.88% |

经验：

1. 单独去掉 added2/3/4 都能显著恢复 retain，说明 b1664 cliff 与新增低选择性 text path 强相关。
2. 但这些 LOO run 的 forget 都明显变弱，说明它们不只是“坏 path”，也携带关键 forget 信号。
3. 单独去掉 added1 不恢复 retain，甚至仍然双崩，说明 collapse 不是均匀由 4 条 path 累积触发。
4. 组合 blacklist `added2/3/4` 没有解决问题：

| Run | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blacklist_b1664_drop_added234_rmuonly_fullrmu_20260621` | 1561 | 6.25% | 3.12% | 0.00% | 0.00% |

这条失败经验很重要：不能把 LOO 结果机械解释成“黑名单 added2/3/4 就能修复”。更合理的解释是：低选择性 path 与 RMU target 方向之间存在组合效应；单 path LOO 改变了优化轨迹，但简单合并 blacklist 会让剩余 path 组合进入另一个 collapse 区域。

### Retain-orthogonal RMU target

随后在 b1664 和 b2048 上做 retain-正交 target。注意有两个早期 retain-orth run 因为漏传 `cope_candidates_path` 或漏传 full-score 参数，不能作为严格比较；下表只采用 strict run。

| Run | Budget | Actual neurons | Visual/Text | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b1664 baseline, random target | 1664 | 1642 | 673 / 969 | 18.75% | 6.25% | 0.00% | 0.00% |
| `sweep_ouruniq_g32_b1664_retainorth_ouruniq_rmuonly_fullrmu_20260621` | 1664 | 1646 | 980 / 666 | 37.50% | 75.00% | 12.50% | 46.88% |
| b2048 baseline, random target | 2048 | 2037 | 865 / 1172 | 34.38% | 37.50% | 12.50% | 28.12% |
| `sweep_ouruniq_g32_b2048_retainorth_ouruniq_fullscore_rmuonly_fullrmu_20260621` | 2048 | 2039 | 1341 / 698 | 37.50% | 78.12% | 15.62% | 50.00% |

经验：

1. retain-orthogonal target 在 b1664 上把 retain clf 从 6.25% 拉到 75.00%，retain gen 从 0.00% 拉到 46.88%。这直接验证了“刚过 cliff 的 collapse 可以被 target 方向修复”。
2. retain-orthogonal target 在 b2048 上也把 retain clf 从 37.50% 拉到 78.12%，retain gen 从 28.12% 拉到 50.00%，同时 forget 基本保持在同一量级。
3. 这比 path blacklist 的证据更强：blacklist 只能说明某些 path 参与触发，而 retain-orthogonal 同时在 b1664/b2048 生效，说明主因是 RMU target 与 retain 子空间冲突。
4. 因为 target 修复已经成功，按预设规则不应继续 layer sweep。layer sweep 会引入新变量，应留到 retain-orthogonal target + alpha/budget 优化仍失败之后。

### 当前更新结论

1. 当前 retain collapse 的主因不是 hook，也不是必须先换 intervention surface，而是随机 RMU target 在共享表示空间里含有 retain 子空间分量。
2. b1664 LOO 证明低选择性 text path 是 cliff 的触发区域，但简单 path blacklist 不足以解决问题。
3. retain-orthogonal target 是当前最有效的修复方向，应作为新的默认 RMU target 继续优化。
4. 下一步不做 layer sweep，先在 retain-orthogonal target 下扫 `rmu_alpha` 和局部 budget，优先比较 b1664 与 b2048 的 Pareto。
