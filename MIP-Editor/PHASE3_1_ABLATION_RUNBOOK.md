# Phase 3.1 COPE-MIP 机制排查 Runbook

目标：判断 Phase 3 失败主要来自候选没选对、token 没打中，还是 RMU 目标本身不适合。

公共参数：

```bash
COMMON_ARGS="\
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --base_path '/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets' \
  --llm_directory '/home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/' \
  --output_file_path '/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/' \
  --path_path '/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/influential_paths/' \
  --train_path '/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full+tofu' \
  --fullset_path '/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full' \
  --forget_ratio 5 \
  --batch_size 1 \
  --ptm_ckpt_batch_size 1 \
  --unlearning cope_mip \
  --eval_flag False \
  --eval_backend local \
  --score_backend remote \
  --remote_base_url 'http://210.40.56.85:21936/v1' \
  --remote_model 'Qwen2.5-VL-7B-Instruct' \
  --cope_score_max_candidates 64 \
  --cope_score_sampling_mode balanced_by_modality \
  --cope_causal_batches 2 \
  --cope_retain_batches 2 \
  --cope_intervention zero \
  --cope_dampen_alpha 0.0 \
  --cope_budget 128 \
  --cope_token_policy all \
  --cope_finetune_max_batches 20 \
  --cope_persist_final_intervention True \
  --eval_max_samples_per_split 32 \
  --eval_max_scores 32"
```

## 1. Hook-only

只测试 selected path hook 本身是否能造成 forget。

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python main.py $COMMON_ARGS \
  --cope_ablation_mode hook_only \
  --model_cache_suffix _phase3_1_hook_only_bal_all \
  --this_run_id phase3_1_hook_only_bal_all_eval32
```

判读：

- forget 明显下降：候选和 token policy 至少有信号，RMU 可能是问题。
- forget 不下降：优先怀疑候选路径/scoring proxy/hook module 没命中。

## 2. RMU-only

只测试 selected path PartialLinear + Adaptive RMU，不施加 activation hook。

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python main.py $COMMON_ARGS \
  --cope_ablation_mode rmu_only \
  --model_cache_suffix _phase3_1_rmu_only_bal_all \
  --this_run_id phase3_1_rmu_only_bal_all_eval32
```

判读：

- forget 明显下降：RMU 目标有效，hook/token policy 可能有问题。
- forget 不下降：selected path 上的 RMU 更新不足或目标不匹配。

## 3. Hook + RMU

测试完整 Phase 3.1 组合。

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python main.py $COMMON_ARGS \
  --cope_ablation_mode hook_plus_rmu \
  --model_cache_suffix _phase3_1_hook_rmu_bal_all \
  --this_run_id phase3_1_hook_rmu_bal_all_eval32
```

判读：

- 比 hook-only 差：RMU 抵消或稀释 hook。
- 比 RMU-only 差：hook 和 RMU 目标冲突。
- 三者都差：需要重做 causal scoring proxy，先不要进入 Phase 4。

## 必看诊断

每个 run 都检查：

```text
copy_workspace/outputs/cope_diagnostics/<run_id>/cope_mip_summary.json
copy_workspace/outputs/cope_diagnostics/<run_id>/cope_mip_selected_paths.json
copy_workspace/outputs/cope_diagnostics/<run_id>/cope_mip_causal_scores.jsonl
```

重点看：

- `selected_neuron_count_by_modality` 是否同时包含 `visual` 和 `text`；
- top path 的 `CE_f` 是否明显大于此前的 `0.001 - 0.003`；
- forget clf/gen 是否接近或优于 Phase 0 prefix-32 baseline。
