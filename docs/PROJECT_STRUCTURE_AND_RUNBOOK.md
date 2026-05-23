# MIP-Editor 项目结构与实验运行手册

更新时间：2026-05-22  
项目根目录：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor`  
工作区根目录：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace`

本文档说明当前项目目录、主要文件作用，以及如何从 Step2 到 Step8 运行实验。当前代码已经在原 MIP-Editor 基础上补充了因果路径链路、视觉侧路径评分、Step6 路径分类、Step7 masked RMisU、Step8 最终评估，以及 Step7 视觉侧保护修复。

## 1. 环境与数据约定

### 1.1 Conda 环境

推荐使用已有环境：

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
conda activate mip-editor
```

也可以用 `conda run`：

```bash
conda run -n mip-editor python causal_mip/test_step7_masked_rmisu.py
```

### 1.2 当前默认路径

`main.py` 当前默认使用以下本机路径：

| 类型 | 路径 |
|---|---|
| 数据集目录 | `/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/datasets/` |
| 模型目录 | `/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/` |
| 输出目录 | `/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/` |
| 原始路径缓存目录 | `/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/influential_paths/` |
| 默认模型 | `Qwen2.5-VL-3B-Instruct` |
| 默认数据集 | `clear` |

### 1.3 当前本机数据与模型

| 资源 | 说明 |
|---|---|
| `mip_workspace/llms/Qwen2.5-VL-3B-Instruct` | Qwen2.5-VL 本地模型 |
| `mip_workspace/datasets/CLEAR/*` | CLEAR forget/retain/full 数据 |
| `mip_workspace/datasets/MLLMU-Bench/*` | MLLMU-Bench 数据 |
| `mip_workspace/outputs/paths/P_cand.jsonl` | 当前候选路径集合 |
| `mip_workspace/outputs/paths/step6_vision_balanced_0522/` | 当前推荐视觉侧 Step6 路径集合 |
| `mip_workspace/outputs/masked_rmisu_lossfix_smoke_nosave_0522.json` | 最近一次 Step7 修复版真实 smoke summary |

## 2. 顶层文件说明

| 文件 | 作用 |
|---|---|
| `README.md` | 原项目简介、安装方式和论文引用信息 |
| `CHIP_EDITOR_TECHNICAL_ROADMAP.md` | 当前 Step2-Step8 技术路线图 |
| `PROJECT_STRUCTURE.md` | 项目结构历史说明与阶段性记录 |
| `EXPERIMENT_RESULT_0430_141446.md` | Step1 复现实验结果记录 |
| `CAUSAL_MVP_INTERFACE_CHECKLIST.md` | 因果路径 MVP 接口检查清单 |
| `OOM_SOLUTION_RMU_CACHE.md` | RMU 缓存与 OOM 处理记录 |
| `requirements.txt` | Python 依赖列表 |
| `main.py` | 主训练/遗忘/评估入口；已接入 candidate path 导出、masked RMisU、Step7 新参数 |
| `ours.py` | 原 MIP-Editor 方法入口；当前在 `--use_masked_rmisu` 下转入 Step7 masked RMisU |
| `train_eval.py` | 常规训练、RMU 训练、评估与保存逻辑 |
| `unlearning.py` | GA/KL/NPO 等 baseline unlearning 方法 |
| `load_model.py` | 加载 base model、PEFT model、LoRA checkpoint |
| `load_data.py` | 构建训练/forget/retain DataLoader |
| `clear.py` | CLEAR 数据集读取与 collate；已补 `item_list` 以支持 name-token loss |
| `mllmu_bench.py` | MMLMU-Bench 数据读取与 collate；已补 `item_list` |
| `test_data.py` | 评估数据集封装 |
| `score_by_llm.py` | 本地或远程 LLM 评分工具 |
| `test_remote_scoring.py` | 远程评分接口测试 |
| `utils.py` | FFN/视觉 block 定位、参数冻结、剪枝、索引工具 |
| `rmu_layer_utils.py` | RMU 层选择与解析工具 |
| `partial_linear.py` | 局部列可训练线性层，用于 masked RMisU 只更新目标神经元 |
| `fisher.py` | Fisher 重要性分数计算 |
| `ig.py` | Integrated Gradients 重要性分数计算 |
| `manu.py` | MANU baseline 剪枝方法 |
| `write_log.py` | 日志写入工具 |
| `myqwen2vl.py` | Qwen2-VL 本地模型适配代码 |
| `myqwen25vl.py` | Qwen2.5-VL 本地模型适配代码 |
| `pictures/mainfig.png` | README 主图 |
| `pictures/mainfig.pdf` | README 主图 PDF 版本 |
| `Untitled` | 临时/未命名文件，非核心实验入口 |

`__pycache__/`、`*.pyc` 是 Python 运行缓存，不属于源码逻辑，可以忽略。

## 3. `docs/` 文档目录

| 文件 | 作用 |
|---|---|
| `docs/Step 2 COMPLETION_RECORD.md` | Step2 候选路径导出完成记录 |
| `docs/STEP3_CAUSAL_PAIRS_FLOW.md` | Step3 forget/corrupt/hard retain pair 构造流程 |
| `docs/STEP4_ACTIVATION_PATCHING_FLOW.md` | Step4 activation patching / intervention 流程 |
| `docs/STEP5_CAUSAL_SCORES_FLOW.md` | Step5 causal scores 计算流程 |
| `docs/STEP6_PATH_CLASSIFICATION_FLOW.md` | Step6 路径分类流程 |
| `docs/STEP7_MASKED_RMISU_FLOW.md` | Step7 masked RMisU 训练流程和实验记录 |
| `docs/STEP8_FINAL_EVALUATION_FLOW.md` | Step8 最终评估流程 |
| `docs/PROJECT_STRUCTURE_AND_RUNBOOK.md` | 本文档 |

## 4. `causal_mip/` 核心因果路径模块

### 4.1 包入口

| 文件 | 作用 |
|---|---|
| `causal_mip/__init__.py` | `causal_mip` 包入口，延迟导入子模块 |

### 4.2 Step2 路径定位：`causal_mip/path_localization/`

| 文件 | 作用 |
|---|---|
| `path_schema.py` | 候选路径和路径节点的数据结构，包含模块名构造、token selector 等 |
| `mip_topk_wrapper.py` | 从 Fisher/IG 分数中提取 top-k neuron，生成 text/vision 候选节点 |
| `beam_search_paths.py` | beam search 方式组合候选 neuron path |
| `cross_modal_path_builder.py` | 构造 vision-text 跨模态候选路径 |
| `cached_path_export.py` | 从已有缓存分数导出 `P_cand.jsonl` |
| `__init__.py` | path localization 模块导出 |

### 4.3 Step3 数据对：`causal_mip/data_pairs/`

| 文件 | 作用 |
|---|---|
| `build_pairs.py` | 构建 forget_clean / forget_corrupt / hard_retain / counterfactual_retain pair |
| `hard_retain_builder.py` | 构造 same_topic、same_reasoning、counterfactual retain 样本 |
| `image_corruption.py` | 图像侧 corruption 逻辑 |
| `text_corruption.py` | 文本侧 name masking、模板归一化、same-topic answer 构造 |
| `__init__.py` | data pairs 模块导出 |

### 4.4 Step4 干预与 patching：`causal_mip/interventions/`

| 文件 | 作用 |
|---|---|
| `hooks.py` | 通用 forward hook / trace 工具 |
| `activation_cache.py` | 激活缓存、样本准备、patchable 模块定位；已支持 Qwen2.5-VL 视觉 block |
| `patching.py` | activation patching 主逻辑 |
| `ablation.py` | 路径/神经元 ablation 逻辑 |
| `restoration.py` | restoration intervention 逻辑 |
| `__init__.py` | interventions 模块导出 |

### 4.5 Step5 因果分数：`causal_mip/causal_scores/`

| 文件 | 作用 |
|---|---|
| `build_scores.py` | Step5 CLI 入口，加载模型、pair、candidate paths，输出 causal score JSONL |
| `metrics.py` | 汇总 Nec/Suf/Ret 指标的计算流程 |
| `necessity.py` | necessity score 计算 |
| `sufficiency.py` | sufficiency score 计算 |
| `retain_impact.py` | retain impact 计算 |
| `classify_paths.py` | Step6 CLI 入口，按 forget/retain 影响将路径分类为 4 类 |
| `__init__.py` | causal scores 模块导出 |

### 4.6 Step7 编辑：`causal_mip/editing/`

| 文件 | 作用 |
|---|---|
| `masked_rmisu.py` | masked RMisU 核心实现：读取 Step6 路径集合、构造 neuron mask、局部参数训练、retain preserve、checkpoint 保存 |
| `__init__.py` | editing 模块导出 |

当前 `masked_rmisu.py` 已包含以下关键修复：

| 修复点 | 说明 |
|---|---|
| 视觉侧 dampening | 视觉路径默认用 `dampen/zero`，避免 random direction 破坏视觉塔整体表征 |
| `P_retain` preserve | `P_retain` 从 editable neurons 中排除，并加入 preserve neurons |
| name-token forget loss | 不再默认压整句答案；可通过 `forget_name_ce_alpha` 只压名字 token |
| retain output preserve | retain batch 上加入 output KL 和 CE preserve |
| 分离 beta | `llm_beta` 与 `vision_beta` 分离，视觉侧默认更小 |

### 4.7 Step8 评估：`causal_mip/evaluation/`

| 文件 | 作用 |
|---|---|
| `step8_final_eval.py` | Step8 最终评估 CLI，比较 raw / PEFT / edited checkpoint 在 forget、hard retain、counterfactual retain 上的生成表现 |
| `__init__.py` | evaluation 模块导出 |

### 4.8 单元测试

| 文件 | 作用 |
|---|---|
| `causal_mip/test_step2.py` | Step2 candidate path 导出测试 |
| `causal_mip/test_step3_data_pairs.py` | Step3 数据对构造测试 |
| `causal_mip/test_step4_interventions.py` | Step4 intervention / patching 测试 |
| `causal_mip/test_step5_causal_scores.py` | Step5 causal score 测试 |
| `causal_mip/test_step6_classify_paths.py` | Step6 分类测试 |
| `causal_mip/test_step7_masked_rmisu.py` | Step7 masked RMisU 测试，覆盖 `P_retain`、视觉 dampening、新 loss 字段 |

## 5. `metrics/` 评估指标目录

`metrics/` 下是本地评估指标实现，目录结构基本一致：

| 子目录 | 作用 |
|---|---|
| `metrics/accuracy/` | accuracy 指标 |
| `metrics/bleu/` | BLEU 指标 |
| `metrics/rouge/` | ROUGE 指标 |
| `metrics/bertscore/` | BERTScore 指标 |
| `metrics/bleurt/` | BLEURT 指标 |
| `metrics/f1/` | F1 指标 |
| `metrics/google_bleu/` | Google BLEU 指标 |
| `metrics/precision/` | precision 指标 |
| `metrics/recall/` | recall 指标 |
| `metrics/roc_auc/` | ROC-AUC 指标 |
| `metrics/sacrebleu/` | SacreBLEU 指标 |
| `metrics/squad/` | SQuAD 指标 |
| `metrics/squad_v2/` | SQuAD v2 指标 |
| `metrics/glue/` | GLUE 指标 |
| `metrics/super_glue/` | SuperGLUE 指标 |
| `metrics/mae/`、`mape/`、`mase/`、`mse/` | 回归误差指标 |
| `metrics/mauve/` | MAUVE 指标 |
| `metrics/mean_iou/` | mean IoU 指标 |
| `metrics/perplexity/` | perplexity 指标 |

每个指标目录通常包含：

| 文件 | 作用 |
|---|---|
| `README.md` | 指标说明 |
| `app.py` | HuggingFace evaluate 风格入口 |
| `<metric>.py` | 指标具体实现 |
| `requirements.txt` | 指标额外依赖 |

## 6. 运行前检查

### 6.1 编译与单测

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
conda activate mip-editor

python -m py_compile \
  causal_mip/editing/masked_rmisu.py \
  main.py ours.py clear.py mllmu_bench.py \
  causal_mip/test_step7_masked_rmisu.py

python causal_mip/test_step2.py
python causal_mip/test_step3_data_pairs.py
python causal_mip/test_step4_interventions.py
python causal_mip/test_step5_causal_scores.py
python causal_mip/test_step6_classify_paths.py
python causal_mip/test_step7_masked_rmisu.py
```

### 6.2 CUDA 检查

```bash
python - <<'PY'
import torch
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
```

## 7. 从 Step2 到 Step8 运行实验

以下命令以 CLEAR + Qwen2.5-VL 为默认配置，路径均使用当前本机工作区。

### Step2：导出候选路径 `P_cand.jsonl`

如果已有 Fisher/IG 缓存，可以直接从缓存导出候选路径：

```bash
python main.py \
  --export_candidate_paths_only \
  --candidate_paths_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --candidate_num_paths 10 \
  --candidate_per_layer_topk 5 \
  --candidate_cross_modal_paths 20
```

输出：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl
```

### Step3：构建因果样本对

```bash
python -m causal_mip.data_pairs.build_pairs \
  --dataset clear \
  --base_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/datasets \
  --forget_ratio 5 \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_train.jsonl \
  --val_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --val_ratio 0.1 \
  --seed 42
```

小规模 smoke 可加：

```bash
--max_pairs 5
```

### Step4：activation patching

Step4 主要作为 Step5 的内部能力使用，不需要单独运行完整实验。可以先跑单测确认 patching 链路：

```bash
python causal_mip/test_step4_interventions.py
```

### Step5：计算路径因果分数

文本/语言侧示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl \
  --path_modality text \
  --num_pairs 20 \
  --num_paths 50 \
  --device cuda
```

视觉侧示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_20x50_cuda_0522.jsonl \
  --path_modality vision \
  --num_pairs 20 \
  --num_paths 50 \
  --device cuda
```

跨模态 vision-text 示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_text_20x8_cuda_0522.jsonl \
  --path_modality vision_text \
  --num_pairs 20 \
  --num_paths 8 \
  --device cuda
```

### Step6：分类路径集合

将 Step5 输出分类为：

| 集合 | 含义 |
|---|---|
| `P_forget` | 高 forget effect、低 retain impact，优先编辑 |
| `P_shared` | 高 forget effect、高 retain impact，需要保护 |
| `P_retain` | 低 forget effect、高 retain impact，需要保护 |
| `P_irrelevant` | 低 forget effect、低 retain impact，不参与编辑 |

推荐视觉侧 balanced 设置：

```bash
python -m causal_mip.causal_scores.classify_paths \
  --scores_path \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_20x50_cuda_0522.jsonl \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_text_20x8_cuda_0522.jsonl \
  --output_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522 \
  --forget_quantile 0.85 \
  --retain_quantile 0.90 \
  --aggregation mean
```

输出目录示例：

```text
mip_workspace/outputs/paths/step6_vision_balanced_0522/
  P_forget.jsonl
  P_shared.jsonl
  P_retain.jsonl
  P_irrelevant.jsonl
  P_classified.jsonl
  classification_summary.json
```

### Step7：运行 masked RMisU

#### 7.1 推荐 smoke test，不保存 checkpoint

该命令用于验证真实模型链路，不写大模型 checkpoint：

```bash
python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_retain.jsonl \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_lossfix_smoke_nosave_0522.json \
  --masked_rmisu_max_steps 1 \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.05 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.1 \
  --masked_rmisu_retain_kl_alpha 1.0 \
  --masked_rmisu_retain_ce_alpha 0.1 \
  --rmu_alpha 2.0 \
  --masked_rmisu_shared_alpha 2.0 \
  --learning_rate 1e-5 \
  --finetune_epochs 1 \
  --batch_size 1
```

最近一次本机 smoke 结果：

```text
num_loss_records = 1
mask modules = 31
editable_neurons = 73
vision_unlearn_loss = 184.0
forget_name_ce_loss = 4.4229
retain_kl_loss = 1.9113
retain_ce_loss = 12.4486
```

#### 7.2 完整 1 epoch，不保存 checkpoint

先建议不保存 checkpoint，只观察 loss 是否稳定：

```bash
python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_retain.jsonl \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_vision_lossfix_full1epoch_0522.json \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.05 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.1 \
  --masked_rmisu_retain_kl_alpha 1.0 \
  --masked_rmisu_retain_ce_alpha 0.1 \
  --rmu_alpha 2.0 \
  --masked_rmisu_shared_alpha 2.0 \
  --learning_rate 1e-5 \
  --finetune_epochs 1 \
  --batch_size 1
```

#### 7.3 保存 checkpoint

如需 Step8 评估 edited model，需要保存 checkpoint：

```bash
python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_retain.jsonl \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_vision_lossfix_ckpt_0522.json \
  --masked_rmisu_checkpoint_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_lossfix_ckpt_0522 \
  --masked_rmisu_llm_beta 0.5 \
  --masked_rmisu_vision_beta 0.05 \
  --masked_rmisu_vision_unlearn_mode dampen \
  --masked_rmisu_vision_damp_factor 0.2 \
  --masked_rmisu_forget_ce_alpha 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.1 \
  --masked_rmisu_retain_kl_alpha 1.0 \
  --masked_rmisu_retain_ce_alpha 0.1 \
  --rmu_alpha 2.0 \
  --masked_rmisu_shared_alpha 2.0 \
  --learning_rate 1e-5 \
  --finetune_epochs 1 \
  --batch_size 1
```

注意：保存 Qwen2.5-VL 3B 全量 checkpoint 会写入数 GB 到十几 GB 文件。运行前先检查磁盘：

```bash
df -h /home/lucas/Desktop/CurrentReacher/MIP_fusion7
```

### Step8：最终评估

#### 8.1 评估 raw model

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/Qwen2.5-VL-3B-Instruct \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_raw_val_0522.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

#### 8.2 评估 PEFT baseline

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/Qwen2.5-VL-3B-Instruct \
  --peft_checkpoint /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_peft_val_0522.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

#### 8.3 评估 Step7 edited checkpoint

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_lossfix_ckpt_0522 \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_vision_lossfix_val_0522.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

小规模 smoke 可加：

```bash
--max_per_set 1
```

## 8. 原始 MIP-Editor / baseline 运行方式

### 8.1 原始 `our` 方法

不使用 Step7 masked RMisU 时，`ours.py` 会走原始 neuron prune + adaptive RMU 路径：

```bash
python main.py \
  --unlearning our \
  --dataset clear \
  --forget_ratio 5 \
  --batch_size 1 \
  --learning_rate 1e-5 \
  --finetune_epochs 1
```

### 8.2 GA / KL / NPO baseline

```bash
python main.py --unlearning ga --dataset clear --forget_ratio 5
python main.py --unlearning kl --dataset clear --forget_ratio 5
python main.py --unlearning npo --dataset clear --forget_ratio 5
```

## 9. 重要输出文件说明

| 输出 | 说明 |
|---|---|
| `outputs/paths/P_cand.jsonl` | Step2 候选路径全集 |
| `outputs/causal_pairs_train.jsonl` | Step3 train pairs |
| `outputs/causal_pairs_val.jsonl` | Step3 validation pairs |
| `outputs/scores/*.jsonl` | Step5 路径因果分数 |
| `outputs/paths/step6_*/P_forget.jsonl` | Step6 forget 路径 |
| `outputs/paths/step6_*/P_shared.jsonl` | Step6 shared 路径 |
| `outputs/paths/step6_*/P_retain.jsonl` | Step6 retain 路径 |
| `outputs/paths/step6_*/P_irrelevant.jsonl` | Step6 irrelevant 路径 |
| `outputs/masked_rmisu_*.json` | Step7 训练 summary，包含 loss 曲线和 mask summary |
| `outputs/checkpoints/masked_rmisu_*` | Step7 保存的 edited model checkpoint |
| `outputs/step8_eval_*.json` | Step8 最终评估结果 |
| `outputs/logs/*` | `main.py` 生成的分类/生成评估日志 |

## 10. 当前实验进展与下一步

### 10.1 已完成实验

当前已经按前一版推荐顺序继续完成了以下实验：

| 实验 | 输出 | 结论 |
|---|---|---|
| Step7 修复版真实 smoke | `outputs/masked_rmisu_lossfix_smoke_nosave_0522.json` | 真实 Qwen2.5-VL 链路可跑通，新 loss 字段正常出现 |
| Step7 修复版完整 1 epoch，不保存 checkpoint | `outputs/masked_rmisu_vision_lossfix_full1epoch_0522.json` | 3580 step，无 NaN/Inf，loss 曲线稳定 |
| 保守参数完整 1 epoch，保存 checkpoint | `outputs/checkpoints/masked_rmisu_vision_lossfix_vbeta002_lr5e6_ckpt_0522` | checkpoint 成功保存，但 Step8 结果接近 raw model |
| PEFT 起点 200-step checkpoint | `outputs/checkpoints/masked_rmisu_vision_peftstart_lossfix_200steps_0522` | 修正训练起点后，forget 有下降，retain 不再崩掉 |

### 10.2 关键发现

完整 1 epoch 的失败主因不是单纯的 Step7 loss，而是训练起点错误。日志中出现过：

```text
Warning: PEFT checkpoint not found at ... Qwen2.5-VL-3B-Instruct_clear_batch16_epochs1_img_resize224.pth, applying fresh LoRA config
```

这意味着当时没有从有效 PEFT baseline 开始，而是接近 raw/fresh LoRA 的状态。该状态本身在 Step8 上 name hit 为 0，因此后续 edited checkpoint 也会接近 raw，无法说明方法有效或无效。

修正方式是显式使用已有 PEFT checkpoint 对应的 batch size：

```bash
--ptm_ckpt_batch_size 4
```

这样会命中：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth
```

### 10.3 Step8 结果对比

| model | forget_hit | hard_retain_hit | counterfactual_hit | forget_rougeL | hard_rougeL | counter_rougeL |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.0000 | 0.0000 | 0.0000 | 0.1578 | 0.1690 | 0.1487 |
| peft | 0.6111 | 0.6944 | 0.7222 | 0.3985 | 0.3558 | 0.3830 |
| old_vision_balanced | 0.0000 | 0.0000 | 0.0000 | 0.1318 | 0.1711 | 0.1185 |
| lossfix_wrong_start_full | 0.0000 | 0.0000 | 0.0000 | 0.1676 | 0.1636 | 0.1460 |
| peftstart_200steps | 0.3889 | 0.5278 | 0.6667 | 0.3978 | 0.3422 | 0.3454 |

解释：

- `peftstart_200steps` 是当前最有意义的结果，因为它从正确 PEFT baseline 出发。
- forget hit 从 PEFT 的 `0.6111` 降到 `0.3889`，说明已经产生遗忘效果。
- hard retain hit 从 `0.6944` 降到 `0.5278`，保留能力有损失，但没有像旧视觉版本那样崩到 0。
- counterfactual retain hit 从 `0.7222` 到 `0.6667`，保留相对健康。
- ROUGE-L 基本接近 PEFT，说明生成质量没有退化到 raw model 水平。

### 10.4 当前判断

当前实验说明：`P_retain preserve + vision dampening + output KL/CE preserve + PEFT 起点` 这条链路是成立的。前几轮视觉版 Step7 的 0 命中率主要来自错误训练起点和过强视觉编辑，而不是 Step2-Step6 链路整体失效。

但当前结果还不是最优 tradeoff：

| 目标 | 当前状态 |
|---|---|
| forget | 已有改善，但 `0.3889` 仍偏高 |
| hard retain | 从 PEFT 下降较多，需恢复到 `0.6+` 更理想 |
| counterfactual retain | `0.6667`，相对可接受 |
| 生成质量 | ROUGE-L 接近 PEFT，较健康 |

### 10.5 下一轮推荐调参

不要直接跑完整 1 epoch。建议先围绕 PEFT 起点做短程网格：

| 参数 | 候选值 | 目的 |
|---|---|---|
| `--masked_rmisu_max_steps` | `100`, `200`, `400` | 控制编辑强度，避免过训练 |
| `--masked_rmisu_forget_name_ce_alpha` | `0.05`, `0.1`, `0.2` | 调整 name-token forget 压力 |
| `--masked_rmisu_llm_beta` | `0.3`, `0.5` | 调整语言侧 activation misdirection |
| `--masked_rmisu_vision_beta` | `0.01`, `0.02` | 视觉侧保持很小 |
| `--masked_rmisu_retain_kl_alpha` | `1.0`, `2.0` | 如果 hard retain 下降，增强输出分布保护 |

目标区间：

| 指标 | 目标 |
|---|---:|
| forget hit | `< 0.30` |
| hard retain hit | `>= 0.60` |
| counterfactual retain hit | `≈ 0.70` |
| ROUGE-L | 尽量接近 PEFT |

### 10.6 PEFT 起点短程实验模板

下面是当前有效的模板，关键是必须带 `--ptm_ckpt_batch_size 4`：

```bash
python main.py \
  --use_masked_rmisu \
  --unlearning our \
  --skip_post_unlearning_eval \
  --ptm_ckpt_batch_size 4 \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_vision_balanced_0522/P_retain.jsonl \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_vision_peftstart_trial.json \
  --masked_rmisu_checkpoint_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_peftstart_trial \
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

对应 Step8：

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_peftstart_trial \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_vision_peftstart_trial_val.json \
  --split val \
  --device cuda \
  --max_new_tokens 80
```

当前推荐 Step7 参数：

| 参数 | 推荐值 | 原因 |
|---|---:|---|
| `--masked_rmisu_vision_unlearn_mode` | `dampen` | 避免 random direction 破坏视觉塔 |
| `--masked_rmisu_vision_damp_factor` | `0.2` | 温和压低目标视觉激活 |
| `--masked_rmisu_vision_beta` | `0.05` | 视觉侧编辑强度远小于语言侧 |
| `--masked_rmisu_llm_beta` | `0.5` | 语言侧维持较强 forget pressure |
| `--masked_rmisu_forget_ce_alpha` | `0.0` | 不压整句答案 |
| `--masked_rmisu_forget_name_ce_alpha` | `0.1` | 只压 name token |
| `--masked_rmisu_retain_kl_alpha` | `1.0` | 保护 retain 输出分布 |
| `--masked_rmisu_retain_ce_alpha` | `0.1` | 保护 retain answer CE |
| `--rmu_alpha` | `2.0` | activation preserve |
| `--masked_rmisu_shared_alpha` | `2.0` | shared path preserve |

## 11. 常见问题

### 11.1 为什么不建议视觉侧 random direction？

视觉塔的中间表征通常是通用视觉语义基底。对视觉侧 neuron 使用 random direction misdirection，会把共享视觉表征推向无语义方向，容易造成 retain/counterfactual 一起崩。当前实现默认使用 dampening 或 zero，只压低目标激活，不随机改写表征方向。

### 11.2 为什么 `P_retain` 要加入 preserve？

`P_retain` 是 retain impact 高的路径。即使它不是 `P_shared`，它也支撑保留样本的输出行为。若只保护 `P_shared` 而忽略 `P_retain`，Step7 仍可能破坏保留能力。

### 11.3 为什么只压 name token？

forget 目标是去除特定身份/敏感实体，不是让模型忘掉整句回答结构。压整句答案会误伤图像描述、语法和常识表达。当前 name-token loss 优先只作用于 answer/caption span 内出现的 `name` token。

### 11.4 保存 checkpoint 时磁盘满怎么办？

先检查空间：

```bash
df -h /home/lucas/Desktop/CurrentReacher/MIP_fusion7
```

smoke 和调参阶段建议不要传 `--masked_rmisu_checkpoint_dir`，只保存 summary JSON。确认 loss 稳定后再保存 checkpoint。

### 11.5 `PEFT checkpoint not found` 是什么？

`load_model.py` 会尝试加载 `outputs/model_caches/...` 下的 PEFT checkpoint。若不存在，会应用 fresh LoRA config。

这会严重影响 Step7/Step8 结论：如果没有从有效 PEFT baseline 开始，模型会接近 raw/fresh LoRA 状态，而 raw 在当前 Step8 name hit 上本来就是 0。因此 edited checkpoint 也容易得到全 0 name hit，不能据此判断 masked RMisU 失败。

当前本机有效 PEFT checkpoint 是：

```text
/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth
```

运行 Step7 时应显式加入：

```bash
--ptm_ckpt_batch_size 4
```
