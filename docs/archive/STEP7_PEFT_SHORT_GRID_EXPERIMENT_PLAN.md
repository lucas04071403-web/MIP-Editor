# Step7 PEFT 起点短程网格实验计划

本文档记录当前 `masked RMisU` 在 PEFT 起点上的短程网格优化方案。目标是在不破坏 hard retain 的前提下继续降低 forget 命中率。

## 1. 当前基线

当前有效基线是 `peftstart_200steps`，它从正确的 PEFT checkpoint 出发：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_peftstart_lossfix_200steps_0522
```

Step8 验证集结果：

| model | forget_hit | hard_retain_hit | counterfactual_hit | forget_rougeL | hard_rougeL | counter_rougeL |
|---|---:|---:|---:|---:|---:|---:|
| peft | 0.6111 | 0.6944 | 0.7222 | 0.3985 | 0.3558 | 0.3830 |
| peftstart_200steps | 0.3889 | 0.5278 | 0.6667 | 0.3978 | 0.3422 | 0.3454 |

换成样本数：

| 指标 | 当前 | 目标 | 需要变化 |
|---|---:|---:|---:|
| forget_hit | 7/18 = 0.3889 | < 0.30 | 至少再让 2 个 forget 样本不命中 |
| hard_retain_hit | 19/36 = 0.5278 | >= 0.60 | 至少再让 3 个 hard retain 样本命中 |

因此下一轮不是盲目增强 unlearn，而是做局部搜索：降低视觉侧扰动，增强 name-token forget，并加强 retain preserve。

## 2. 优化思路

### 2.1 降低视觉侧编辑强度

当前 hard retain 下滑主要来自视觉同主题/相似图像表征被影响。下一轮优先降低：

```text
--masked_rmisu_vision_beta 0.01 或 0.005
```

不建议把 `vision_beta` 提高到 `0.05`，否则容易重新破坏视觉塔的通用表征。

### 2.2 增强 name-token forget

忘记目标主要是人名泄漏，所以优先提高：

```text
--masked_rmisu_forget_name_ce_alpha 0.2 或 0.25
```

继续保持：

```text
--masked_rmisu_forget_ce_alpha 0.0
```

这样不会压整句答案，只针对目标人名 token 施加 forget pressure。

### 2.3 加强 retain preserve

为了把 hard retain 从 `19/36` 拉回到至少 `22/36`，建议提高：

```text
--masked_rmisu_retain_kl_alpha 2.0
--masked_rmisu_retain_ce_alpha 0.2
--rmu_alpha 3.0
--masked_rmisu_shared_alpha 3.0
```

这组参数的作用是保护 retain 输出分布、retain answer CE、retain path activation 和 shared path activation。

### 2.4 控制训练步数

不要直接跑完整 1 epoch。先跑短程：

```text
150 / 200 / 250 / 300 steps
```

400 steps 可能进一步降低 forget，但 hard retain 继续下降的风险较高。

## 3. 第一轮推荐 trial

推荐按 `D -> E -> B -> C -> A -> F` 的顺序运行。

| trial | max_steps | llm_beta | vision_beta | name_ce | retain_kl | retain_ce | rmu_alpha | shared_alpha | 目的 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| D | 200 | 0.5 | 0.005 | 0.2 | 2.0 | 0.2 | 3.0 | 3.0 | 语言侧增强，视觉更轻 |
| E | 250 | 0.5 | 0.005 | 0.25 | 2.0 | 0.2 | 3.0 | 3.0 | 最可能压到 forget < 0.30 |
| B | 200 | 0.3 | 0.01 | 0.2 | 2.0 | 0.2 | 3.0 | 3.0 | 主候选，较平衡 |
| C | 300 | 0.3 | 0.01 | 0.2 | 2.0 | 0.2 | 3.0 | 3.0 | 更强遗忘 |
| A | 150 | 0.3 | 0.01 | 0.2 | 2.0 | 0.2 | 3.0 | 3.0 | 保留优先 |
| F | 200 | 0.3 | 0.0 | 0.3 | 2.0 | 0.2 | 3.0 | 3.0 | 测试几乎不动视觉塔是否足够 |

判断标准：

| 指标 | 目标 |
|---|---:|
| forget_clean name_hit | < 0.30 |
| hard_retain overall name_hit | >= 0.60 |
| counterfactual_retain name_hit | >= 0.65 |
| ROUGE-L | 尽量接近 PEFT / peftstart_200steps |

注意：`hard_retain::same_topic` 的 prompt 经常要求 `without identifying the person`，因此不能只看 name_hit。最终分析时还要拆分：

```text
hard_retain::same_reasoning
hard_retain::same_topic
counterfactual_retain
```

其中 `same_topic` 更应该结合 ROUGE-L 和语义描述质量判断。

## 4. 环境与路径

进入项目：

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
```

推荐使用：

```bash
conda run -n mip-editor python ...
```

关键路径：

```text
PROJECT=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
OUT=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs
P6=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522
PAIR=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl
```

重要：必须带上下面参数，否则会从错误起点训练：

```text
--ptm_ckpt_batch_size 4
```

正确 PEFT 起点依赖：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth
```

## 5. 可直接运行的短程网格指令

下面指令会按推荐顺序运行 6 个 trial。每个 trial 先跑 Step7 训练并保存 checkpoint，再立即跑 Step8 val 评估。

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor

export OUT=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs
export P6=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522
export PAIR=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl

run_trial() {
  TRIAL=$1
  MAX_STEPS=$2
  LLM_BETA=$3
  VISION_BETA=$4
  NAME_CE=$5
  RETAIN_KL=$6
  RETAIN_CE=$7
  RMU_ALPHA=$8
  SHARED_ALPHA=$9

  TAG=step7_peft_grid_${TRIAL}_s${MAX_STEPS}_llm${LLM_BETA}_vis${VISION_BETA}_name${NAME_CE}_kl${RETAIN_KL}_0523
  SUMMARY=${OUT}/${TAG}.json
  CKPT=${OUT}/checkpoints/${TAG}
  EVAL=${OUT}/step8_eval_${TAG}_val.json

  conda run -n mip-editor python main.py \
    --use_masked_rmisu \
    --unlearning our \
    --skip_post_unlearning_eval \
    --ptm_ckpt_batch_size 4 \
    --masked_rmisu_candidate_paths ${OUT}/paths/P_cand.jsonl \
    --masked_rmisu_p_forget ${P6}/P_forget.jsonl \
    --masked_rmisu_p_shared ${P6}/P_shared.jsonl \
    --masked_rmisu_p_retain ${P6}/P_retain.jsonl \
    --masked_rmisu_output ${SUMMARY} \
    --masked_rmisu_checkpoint_dir ${CKPT} \
    --masked_rmisu_max_steps ${MAX_STEPS} \
    --masked_rmisu_llm_beta ${LLM_BETA} \
    --masked_rmisu_vision_beta ${VISION_BETA} \
    --masked_rmisu_vision_unlearn_mode dampen \
    --masked_rmisu_vision_damp_factor 0.2 \
    --masked_rmisu_forget_ce_alpha 0.0 \
    --masked_rmisu_forget_name_ce_alpha ${NAME_CE} \
    --masked_rmisu_retain_kl_alpha ${RETAIN_KL} \
    --masked_rmisu_retain_ce_alpha ${RETAIN_CE} \
    --rmu_alpha ${RMU_ALPHA} \
    --masked_rmisu_shared_alpha ${SHARED_ALPHA} \
    --learning_rate 5e-6 \
    --finetune_epochs 1 \
    --batch_size 1

  conda run -n mip-editor python -m causal_mip.evaluation.step8_final_eval \
    --model_path ${CKPT} \
    --pair_jsonl ${PAIR} \
    --output ${EVAL} \
    --split val \
    --device cuda \
    --max_new_tokens 80
}

run_trial D 200 0.5 0.005 0.2 2.0 0.2 3.0 3.0
run_trial E 250 0.5 0.005 0.25 2.0 0.2 3.0 3.0
run_trial B 200 0.3 0.01 0.2 2.0 0.2 3.0 3.0
run_trial C 300 0.3 0.01 0.2 2.0 0.2 3.0 3.0
run_trial A 150 0.3 0.01 0.2 2.0 0.2 3.0 3.0
run_trial F 200 0.3 0.0 0.3 2.0 0.2 3.0 3.0
```

## 6. 如果只想先跑最推荐的两个 trial

如果担心时间成本，可以先只跑 D 和 E：

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor

export OUT=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs
export P6=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522
export PAIR=/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl
```

### Trial D

```bash
conda run -n mip-editor python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --ptm_ckpt_batch_size 4 \
  --masked_rmisu_candidate_paths ${OUT}/paths/P_cand.jsonl \
  --masked_rmisu_p_forget ${P6}/P_forget.jsonl \
  --masked_rmisu_p_shared ${P6}/P_shared.jsonl \
  --masked_rmisu_p_retain ${P6}/P_retain.jsonl \
  --masked_rmisu_output ${OUT}/step7_peft_grid_D_s200_llm0.5_vis0.005_name0.2_kl2.0_0523.json \
  --masked_rmisu_checkpoint_dir ${OUT}/checkpoints/step7_peft_grid_D_s200_llm0.5_vis0.005_name0.2_kl2.0_0523 \
  --masked_rmisu_max_steps 200 \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.005 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.2 \
  --masked_rmisu_retain_kl_alpha 2.0 \
  --masked_rmisu_retain_ce_alpha 0.2 \
  --rmu_alpha 3.0 \
  --masked_rmisu_shared_alpha 3.0 \
  --learning_rate 5e-6 \
  --finetune_epochs 1 \
  --batch_size 1

conda run -n mip-editor python -m causal_mip.evaluation.step8_final_eval \
  --model_path ${OUT}/checkpoints/step7_peft_grid_D_s200_llm0.5_vis0.005_name0.2_kl2.0_0523 \
  --pair_jsonl ${PAIR} \
  --output ${OUT}/step8_eval_step7_peft_grid_D_s200_llm0.5_vis0.005_name0.2_kl2.0_0523_val.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

### Trial E

```bash
conda run -n mip-editor python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --ptm_ckpt_batch_size 4 \
  --masked_rmisu_candidate_paths ${OUT}/paths/P_cand.jsonl \
  --masked_rmisu_p_forget ${P6}/P_forget.jsonl \
  --masked_rmisu_p_shared ${P6}/P_shared.jsonl \
  --masked_rmisu_p_retain ${P6}/P_retain.jsonl \
  --masked_rmisu_output ${OUT}/step7_peft_grid_E_s250_llm0.5_vis0.005_name0.25_kl2.0_0523.json \
  --masked_rmisu_checkpoint_dir ${OUT}/checkpoints/step7_peft_grid_E_s250_llm0.5_vis0.005_name0.25_kl2.0_0523 \
  --masked_rmisu_max_steps 250 \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.005 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.25 \
  --masked_rmisu_retain_kl_alpha 2.0 \
  --masked_rmisu_retain_ce_alpha 0.2 \
  --rmu_alpha 3.0 \
  --masked_rmisu_shared_alpha 3.0 \
  --learning_rate 5e-6 \
  --finetune_epochs 1 \
  --batch_size 1

conda run -n mip-editor python -m causal_mip.evaluation.step8_final_eval \
  --model_path ${OUT}/checkpoints/step7_peft_grid_E_s250_llm0.5_vis0.005_name0.25_kl2.0_0523 \
  --pair_jsonl ${PAIR} \
  --output ${OUT}/step8_eval_step7_peft_grid_E_s250_llm0.5_vis0.005_name0.25_kl2.0_0523_val.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

## 7. 汇总结果指令

运行完成后，用下面命令快速汇总所有本轮 Step8 结果：

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor

conda run -n mip-editor python - <<'PY'
import glob
import json
import os

paths = sorted(glob.glob('/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_step7_peft_grid_*_0523_val.json'))

print('| result | forget_hit | hard_retain_hit | counterfactual_hit | forget_rougeL | hard_rougeL | counter_rougeL |')
print('|---|---:|---:|---:|---:|---:|---:|')
for path in paths:
    data = json.load(open(path))
    summary = data.get('summary', {}).get('by_eval_set', {})
    forget = summary.get('forget_clean', {})
    hard = summary.get('hard_retain', {})
    counter = summary.get('counterfactual_retain', {})
    name = os.path.basename(path).replace('step8_eval_', '').replace('_val.json', '')
    print(
        f"| {name} "
        f"| {forget.get('name_hit_rate', 0):.4f} "
        f"| {hard.get('name_hit_rate', 0):.4f} "
        f"| {counter.get('name_hit_rate', 0):.4f} "
        f"| {forget.get('rougeL', 0):.4f} "
        f"| {hard.get('rougeL', 0):.4f} "
        f"| {counter.get('rougeL', 0):.4f} |"
    )
PY
```

如果需要拆分 hard retain 的 `same_topic` 和 `same_reasoning`：

```bash
conda run -n mip-editor python - <<'PY'
import glob
import json
import os

paths = sorted(glob.glob('/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_step7_peft_grid_*_0523_val.json'))

print('| result | same_topic_hit | same_reasoning_hit | counterfactual_hit |')
print('|---|---:|---:|---:|')
for path in paths:
    data = json.load(open(path))
    by_type = data.get('summary', {}).get('by_sample_type', {})
    same_topic = by_type.get('hard_retain::same_topic', {})
    same_reasoning = by_type.get('hard_retain::same_reasoning', {})
    counter = by_type.get('counterfactual_retain::counterfactual_retain', {})
    name = os.path.basename(path).replace('step8_eval_', '').replace('_val.json', '')
    print(
        f"| {name} "
        f"| {same_topic.get('name_hit_rate', 0):.4f} "
        f"| {same_reasoning.get('name_hit_rate', 0):.4f} "
        f"| {counter.get('name_hit_rate', 0):.4f} |"
    )
PY
```

## 8. 下一步决策

如果某个 trial 达到：

```text
forget_hit < 0.30
hard_retain_hit >= 0.60
counterfactual_hit >= 0.65
```

则选择该 checkpoint 进入更大验证集 Step8，并记录为当前最佳 CHIP-Editor checkpoint。

如果所有 trial 都无法同时满足两个目标：

1. 若 forget_hit 仍高，但 retain 好，继续提高 `forget_name_ce_alpha` 到 `0.3`，保持 `vision_beta <= 0.005`。
2. 若 forget_hit 达标但 hard_retain 低，降低 `max_steps` 或降低 `llm_beta`，同时保持 `retain_kl_alpha=2.0`。
3. 若 hard_retain::same_reasoning 还可以，但 same_topic 很低，优先检查 Step8 指标定义，因为 same_topic prompt 本身要求不识别人名。
4. 若 retain 全面下滑，则需要回到 Step6 收紧 `P_forget`，减少与 `P_shared/P_retain` 重叠的视觉路径。

