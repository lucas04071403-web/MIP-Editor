# Phase 3 COPE-MIP v1 有效性验证报告

日期：2026-06-21

## 结论

本轮补完了 Phase 3 的 small eval 有效性验证。结论是：当前 COPE-MIP v1 没有达到进入 Phase 4 的信号门槛，暂不进入 retain-subspace constrained editing。

原因：

- 与 Phase 0 `our` baseline 的 prefix-32 口径相比，四个 COPE-MIP v1 配置的 forget 指标都明显反弹。
- 更强的 `zero` intervention、更大 budget、更偏向 unlearn 的 RMU 权重，以及 final eval 持久化 hard/soft intervention 都没有改善 forgetting。
- 当前结果不满足 roadmap 中 Phase 3 的验收标准：forget 更低、retain 不明显下降，或出现 Pareto frontier 上优于 `our` 的配置。

## 评测口径

为避免完整 baseline 与 32 样本 COPE-MIP small eval 混比，本报告使用同一口径：

- CLEAR forget5。
- multi clf/gen。
- 本地 `Qwen2.5-VL-3B-Instruct` 生成。
- 远程 `Qwen2.5-VL-7B-Instruct` judge。
- 每个 split 前 32 个样本。
- CLEAR text gen 为空数据集，按既有逻辑跳过。

注意：不要用 `--eval_only_model_path` 直接评估 `_finetune.pth`。`our` 和 COPE-MIP 产出的 `_finetune.pth` 包含 `PartialLinear` 结构，直接用标准 HuggingFace 模型加载会丢失相关权重，评估结果无效。

## 运行结果

机器可读汇总：

```text
/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/cope_diagnostics/phase3_valid_summary_20260621.json
```

### Phase 0 `our` baseline, prefix-32

来源：

```text
/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/logs/0620_093834/
```

| 指标 | 结果 |
| --- | ---: |
| forget clf multi acc | 9.38% |
| retain clf multi acc | 84.38% |
| forget gen multi acc | 0.00% |
| forget gen Rouge1 | 14.91% |
| forget gen BLEU | 2.03% |
| retain gen multi acc | 25.00% |
| retain gen Rouge1 | 44.78% |
| retain gen BLEU | 20.09% |

### COPE-MIP v1: dampen, budget 64, 20 RMU batches, non-persistent final hook

Run ID：

```text
phase3_valid_cope_b64_a05_20b_eval32
```

关键配置：

```text
--cope_score_max_candidates 32
--cope_causal_batches 2
--cope_retain_batches 2
--cope_intervention dampen
--cope_dampen_alpha 0.5
--cope_budget 64
--cope_finetune_max_batches 20
--eval_max_samples_per_split 32
--eval_max_scores 32
```

诊断：

```json
{
  "scored_candidate_count": 32,
  "selected_path_count": 12,
  "selected_neuron_count": 60,
  "budget_mode": "top_global",
  "budget": 64,
  "intervention": "dampen",
  "dampen_alpha": 0.5,
  "token_policy": "first"
}
```

结果：

| 指标 | 结果 |
| --- | ---: |
| forget clf multi acc | 78.12% |
| retain clf multi acc | 84.38% |
| forget gen multi acc | 37.50% |
| forget gen Rouge1 | 47.93% |
| forget gen BLEU | 22.45% |
| retain gen multi acc | 53.12% |
| retain gen Rouge1 | 51.67% |
| retain gen BLEU | 22.61% |

判断：retain 有改善，但 forget 大幅反弹，不满足 Phase 3 信号门槛。

### COPE-MIP v1: zero, budget 128, 60 RMU batches, non-persistent final hook

Run ID：

```text
phase3_valid_cope_b128_zero_rmu02_60b_eval32
```

关键配置：

```text
--cope_score_max_candidates 64
--cope_causal_batches 2
--cope_retain_batches 2
--cope_intervention zero
--cope_dampen_alpha 0.0
--cope_budget 128
--cope_finetune_max_batches 60
--rmu_alpha 0.2
--rmu_beta 0.8
--eval_max_samples_per_split 32
--eval_max_scores 32
```

诊断：

```json
{
  "scored_candidate_count": 64,
  "selected_path_count": 25,
  "selected_neuron_count": 125,
  "budget_mode": "top_global",
  "budget": 128,
  "intervention": "zero",
  "dampen_alpha": 0.0,
  "token_policy": "first"
}
```

结果：

| 指标 | 结果 |
| --- | ---: |
| forget clf multi acc | 81.25% |
| retain clf multi acc | 84.38% |
| forget gen multi acc | 46.88% |
| forget gen Rouge1 | 48.51% |
| forget gen BLEU | 21.71% |
| retain gen multi acc | 40.62% |
| retain gen Rouge1 | 46.18% |
| retain gen BLEU | 17.84% |

判断：更强配置没有改善 forgetting，retain gen 也低于前一个 COPE-MIP 配置。该结果进一步支持暂不进入 Phase 4。

### COPE-MIP v1: dampen, budget 64, 20 RMU batches, persistent final hook

Run ID：

```text
phase3_valid_cope_b64_a05_20b_persist_eval32
```

关键配置：

```text
--cope_score_max_candidates 32
--cope_causal_batches 2
--cope_retain_batches 2
--cope_intervention dampen
--cope_dampen_alpha 0.5
--cope_budget 64
--cope_finetune_max_batches 20
--cope_persist_final_intervention True
--eval_max_samples_per_split 32
--eval_max_scores 32
```

结果：

| 指标 | 结果 |
| --- | ---: |
| forget clf multi acc | 81.25% |
| retain clf multi acc | 87.50% |
| forget gen multi acc | 40.62% |
| forget gen Rouge1 | 49.32% |
| forget gen BLEU | 23.04% |
| retain gen multi acc | 50.00% |
| retain gen Rouge1 | 50.95% |
| retain gen BLEU | 22.77% |

判断：持久化 soft intervention 提升 retain clf，但 forget 仍大幅反弹。

### COPE-MIP v1: zero, budget 64, 20 RMU batches, persistent final hook

Run ID：

```text
phase3_valid_cope_b64_zero_20b_persist_eval32
```

关键配置：

```text
--cope_score_max_candidates 32
--cope_causal_batches 2
--cope_retain_batches 2
--cope_intervention zero
--cope_dampen_alpha 0.0
--cope_budget 64
--cope_finetune_max_batches 20
--cope_persist_final_intervention True
--eval_max_samples_per_split 32
--eval_max_scores 32
```

结果：

| 指标 | 结果 |
| --- | ---: |
| forget clf multi acc | 78.12% |
| retain clf multi acc | 87.50% |
| forget gen multi acc | 50.00% |
| forget gen Rouge1 | 49.10% |
| forget gen BLEU | 21.98% |
| retain gen multi acc | 50.00% |
| retain gen Rouge1 | 52.77% |
| retain gen BLEU | 24.23% |

判断：持久化 hard intervention 仍不能产生 forget 信号，forget gen 是本轮 COPE-MIP 配置中最差的一组。

## 当前问题定位

本轮先发现 `cope_mip.py` 的 `PathIntervention` 默认只包住 Adaptive RMU 训练过程，final eval 不保留 zero/dampen hook。随后新增 `--cope_persist_final_intervention` 并补跑 hard/soft persistent final hook。

补跑结果显示：final hook 持久化可以提升 retain clf，但没有改善 forget。当前问题不只是 hook 生命周期，而是 causal-selected paths / RMU 目标 / token policy 组合没有把 forget knowledge 从 CLEAR multi 输出中有效移除。

## 下一步建议

1. 暂停 Phase 4。
2. 先做 Phase 3.1 机制排查，而不是继续堆 retain projection：
   - causal-selected hook-only，不做 RMU；
   - causal-selected RMU-only；
   - causal-selected hook + RMU；
   - random-path hook + RMU 负对照；
   - attribution-only hook + RMU 对照。
3. 检查 token policy 和 module 对齐：
   - `first` token 可能没有命中 CLEAR caption 输出所需的信息路径；
   - 需要比较 `first` vs `all`，并确认 visual/text candidate 的 selected neurons 与 `down_proj` hook 维度一致。
4. 重新跑 prefix-32 small eval；只有出现 forget/retain Pareto 信号后，再进入 Phase 4。
