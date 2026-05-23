# Phase3 Suf 修复与路径类型扩展记录

生成时间：2026-05-23  
目标文档：`docs/MACHINE_UNLEARNING_METHOD_OPTIMIZATION_DISCUSSION.md` 中的“阶段三：修复 Suf 与扩展路径类型”

## 1. 本轮目标

阶段三先做低风险修复，不直接扩大 Step7 编辑面：

1. 给 Step5 输出 `Suf_raw`、`Suf_norm`、`clean_corrupt_gap`。
2. 在 Step6 聚合时支持使用 `Suf_norm` 并过滤 gap 无效 pair。
3. 新增 group-level restoration，用一组路径联合恢复，而不是只看单条 path。
4. 将 attention / mm_projector patching 做成可选模块类型，默认仍保持原 MLP 行为。

## 2. 核心实现

新增或更新文件：

```text
causal_mip/causal_scores/sufficiency.py
causal_mip/causal_scores/metrics.py
causal_mip/causal_scores/build_scores.py
causal_mip/causal_scores/classify_paths.py
causal_mip/causal_scores/group_sufficiency.py
causal_mip/interventions/activation_cache.py
causal_mip/interventions/restoration.py
causal_mip/interventions/ablation.py
causal_mip/causal_scores/necessity.py
causal_mip/causal_scores/retain_impact.py
```

新增 Step5 字段：

```text
Suf_raw
Suf_norm
Suf_norm_clipped
clean_corrupt_gap
sufficiency_gap_is_valid
sufficiency_min_gap
```

归一化公式：

```text
clean_corrupt_gap = clean_score - corrupt_score
Suf_raw = restored_score - corrupt_score
Suf_norm = Suf_raw / (clean_corrupt_gap + 1e-8)
```

只有当：

```text
clean_corrupt_gap >= sufficiency_min_gap
clean_corrupt_gap > 0
```

时，`Suf_norm` 才有效。

## 3. 新增命令参数

Step5 `build_scores.py`：

```text
--sufficiency_min_gap
--use_normalized_sufficiency
--patchable_module_types
```

Step6 `classify_paths.py`：

```text
--suf_field {Suf,Suf_raw,Suf_norm,Suf_norm_clipped}
--skip_invalid_sufficiency_gap
```

Group-level sufficiency：

```text
python -m causal_mip.causal_scores.group_sufficiency
```

该脚本需要同时提供：

```text
--candidate_paths_path  原始 P_cand.jsonl，用于读取 nodes
--selected_paths_path   Step6 P_forget/P_weighted 等文件，用于读取 path_id
```

原因是 Step6 输出只有聚合分数和 `path_id`，不包含原始 `nodes`。

## 4. 路径类型扩展

默认行为保持不变：

```text
--patchable_module_types default
```

等价于只 patch：

```text
llm_mlp
vision_mlp
```

可选扩展：

```text
--patchable_module_types all
```

会额外允许：

```text
llm_attention
vision_attention
mm_projector
```

本轮只验证 scoring/restoration 的可选入口，不把这些模块直接纳入 Step7 编辑。

## 5. 验证

已通过：

```text
python -m py_compile causal_mip/interventions/activation_cache.py causal_mip/interventions/ablation.py causal_mip/interventions/restoration.py causal_mip/causal_scores/sufficiency.py causal_mip/causal_scores/necessity.py causal_mip/causal_scores/retain_impact.py causal_mip/causal_scores/metrics.py causal_mip/causal_scores/build_scores.py causal_mip/causal_scores/classify_paths.py causal_mip/causal_scores/group_sufficiency.py
python causal_mip/test_step4_interventions.py
python causal_mip/test_step5_causal_scores.py
python causal_mip/test_step6_classify_paths.py
```

新增测试覆盖：

1. `Suf_raw` / `Suf_norm` / gap 字段。
2. `use_normalized_sufficiency=True` 时顶层 `Suf` 的行为。
3. Step6 使用 `Suf_norm` 和 gap filter。
4. group-level sufficiency toy test。
5. attention path 仅在显式开启 `--patchable_module_types attention/all` 后才可解析。

## 6. 真实模型 smoke

使用 Phase2 hq8 路径组：

```text
mip_workspace/outputs/paths/step6_weighted_hq8_phase2_0523/P_forget.jsonl
```

对应 8 条路径：

```text
cross_modal_p000000
cross_modal_p000004
cross_modal_p000007
text_igi_p000011
text_igi_p000027
text_igi_p000030
text_igi_p000036
text_igi_p000044
```

### 6.1 默认 MLP group Suf, 5 pairs

输出：

```text
mip_workspace/outputs/group_sufficiency_hq8_phase3_5pairs_0523.jsonl
```

结果：

```text
records          = 5
valid_gap        = 0
num_group_paths  = 8
patchable nodes  = 189
Suf_raw          = 0.0 for all 5 pairs
Suf_norm         = null for all 5 pairs
```

5 个 pair：

```text
pair_000059 gap=0.0 raw=0.0 norm=null
pair_000055 gap=0.0 raw=0.0 norm=null
pair_000023 gap=0.0 raw=0.0 norm=null
pair_000007 gap=0.0 raw=0.0 norm=null
pair_000008 gap=0.0 raw=0.0 norm=null
```

### 6.2 all modules smoke, 1 pair

输出：

```text
mip_workspace/outputs/group_sufficiency_hq8_phase3_allmodules_smoke_0523.jsonl
```

结果：

```text
records          = 1
valid_gap        = 0
patchable nodes  = 192
```

相比默认 MLP 的 189 个 patchable nodes，`all` 多出 3 个节点，来自 3 条 cross-modal path 的 projector 节点。该入口可运行，但仍受 clean-corrupt gap 为 0 的问题限制。

## 7. 关键发现

旧 Step5 score 中 clean-corrupt gap 普遍为 0：

```text
path_scores_real_text_20x50_cuda.jsonl:
  records=1000, nonzero_gap=0, gap_ge_0.05=0

path_scores_real_vision_text_20x8_cuda_0522_v2.jsonl:
  records=160, nonzero_gap=0, gap_ge_0.05=0
```

这说明当前 `Suf(P)` 长期为 0 的主要原因不只是单条 path 太弱，而是 Step5 的 corrupt 对照没有在目标答案 log-prob 上制造可测 gap。`Suf_norm` 和 group-level restoration 已经实现，但如果 `clean_score == corrupt_score`，归一化充分性没有有效分母。

## 8. 下一步建议

下一步不应直接扩大 Step7 编辑强度，也不应先大规模打开 attention/mm_projector 编辑。更合理的小步是修复 Step5 sufficiency 的对照信号：

1. 检查 `forget_corrupt_target_clean_answer` 是否确实传入了不同图像，以及 Qwen-VL forward 是否使用了该图像。
2. 增加 first-answer-token 或 name-token-only log-prob 作为 sufficiency score，避免完整答案 teacher forcing 稀释图像差异。
3. 若 image corrupt 对 log-prob 仍无 gap，尝试 text-side corrupt prompt 或 answer-name target 的 gap。
4. 重新生成 Step5 score 后，再用：

```text
--sufficiency_min_gap 0.05
--suf_field Suf_norm
--skip_invalid_sufficiency_gap
```

做 Step6 对照。

