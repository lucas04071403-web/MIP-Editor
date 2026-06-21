# MIP-Editor

MIP-Editor 是论文 **Cross-Modal Unlearning via Influential Neuron Path Editing in Multimodal Large Language Models** 的实现代码，用于多模态大模型的 cross-modal unlearning 实验。

论文链接：[https://arxiv.org/abs/2511.06793](https://arxiv.org/abs/2511.06793)

本仓库当前已接入一种更适合本地 24G 显存环境的实验方式：

- 本地 `Qwen2.5-VL-3B-Instruct`：训练、unlearning、答案生成。
- 超算服务器 `Qwen2.5-VL-7B-Instruct`：只作为评估推理 / 打分推理模型。
- 远程 7B 通过 OpenAI-compatible `/v1/chat/completions` API 调用。

## 1. 当前验证过的实验配置

本机已验证的 Python 环境：

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python
```

不要误用默认环境：

```bash
/home/lucas/miniconda3/bin/python
```

默认环境里的 torch 可能是 CPU-only，不能正常运行本地 Qwen2.5-VL 训练。

远程 7B judge 服务：

```text
Base URL: http://210.40.56.85:21936/v1
Model: Qwen2.5-VL-7B-Instruct
Health: http://210.40.56.85:21936/health
Models: http://210.40.56.85:21936/v1/models
```

健康检查：

```bash
curl http://210.40.56.85:21936/health
```

注意：远程服务当前不支持真实 streaming，实验中不要开启 `stream=True`。

## 2. 项目目录结构

当前主要目录如下：

```text
MIP-Editor/
├── main.py
├── load_model.py
├── load_data.py
├── train_eval.py
├── ours.py
├── unlearning.py
├── manu.py
├── fisher.py
├── ig.py
├── cope_path_scoring.py
├── utils.py
├── score_by_llm.py
├── remote_openai_client.py
├── clear.py
├── mllmu_bench.py
├── test_data.py
├── myqwen2vl.py
├── myqwen25vl.py
├── partial_linear.py
├── write_log.py
├── requirements.txt
├── pictures/
├── metrics/
├── REMOTE_7B_SCORING_CHANGES.md
├── REPRODUCTION_RUN_0620_093834.md
└── EXPERIMENT_RESULTS_0620_093834.md
```

实验工作区通常放在仓库外层：

```text
copy_workspace/
├── datasets/
│   ├── CLEAR/
│   └── MLLMU-Bench/
├── influential_paths/
└── outputs/
    ├── logs/
    └── model_caches/
```

本次复现实验使用的实际工作区：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/
```

## 3. 主要文件作用

| 文件 | 作用 |
| --- | --- |
| `main.py` | 实验入口。解析命令行参数，加载数据和模型，执行训练、unlearning、评估。 |
| `load_model.py` | 加载本地 base model、LoRA/PEFT 模型和训练模型。支持 Qwen2-VL、Qwen2.5-VL、LLaVA 等。 |
| `load_data.py` | 根据数据集和 forget ratio 构造 forget / retain / train dataloader。 |
| `train_eval.py` | 训练、finetune、adaptive RMU、分类评估、生成评估和评分调度。 |
| `ours.py` | MIP-Editor 主方法。加载 influential paths，执行视觉/文本路径编辑，然后调用 adaptive RMU finetune。 |
| `unlearning.py` | 其他 baseline unlearning 方法，例如 GA、KL、NPO 相关逻辑。 |
| `manu.py` | MANU baseline 的剪枝实现。 |
| `fisher.py` | 多模态 influential path 的 Fisher / gradient 相关路径估计。 |
| `ig.py` | 文本模态 Integrated Gradients 路径估计。 |
| `cope_path_scoring.py` | COPE-MIP Phase 1 候选路径统一表示和 `candidates.json` 导出。 |
| `utils.py` | 数据处理、批量生成、远程生成调用、图片处理、路径工具和模型层工具函数。 |
| `score_by_llm.py` | LLM judge 打分逻辑。支持本地 judge 和远程 OpenAI-compatible judge。 |
| `remote_openai_client.py` | 远程 OpenAI-compatible API 客户端封装，处理 base URL、模型名、重试和超时。 |
| `clear.py` | CLEAR 数据集训练用 dataset / collate 封装。 |
| `mllmu_bench.py` | MLLMU-Bench 数据集训练用 dataset / collate 封装。 |
| `test_data.py` | 评估阶段用 dataset / collator，区分 `multi` 和 `text` modality。 |
| `myqwen2vl.py` | 本地修改版 Qwen2-VL 模型实现。 |
| `myqwen25vl.py` | 本地修改版 Qwen2.5-VL 模型实现。 |
| `partial_linear.py` | 部分线性层 / neuron path 编辑相关辅助模块。 |
| `write_log.py` | 统一写实验日志。 |
| `requirements.txt` | Python 依赖版本记录。 |
| `REMOTE_7B_SCORING_CHANGES.md` | 远程 7B judge 接入改动记录。 |
| `REPRODUCTION_RUN_0620_093834.md` | 本次复现实验的运行记录、命令和输出位置。 |
| `EXPERIMENT_RESULTS_0620_093834.md` | 本次复现实验的结果分析。 |

## 4. 目录作用

| 目录 | 作用 |
| --- | --- |
| `metrics/` | 本地评估指标实现，包括 BLEU、ROUGE、F1、accuracy 等。 |
| `pictures/` | 论文或 README 使用的示意图。 |
| `copy_workspace/datasets/` | 本地数据集目录，包含 CLEAR 和 MLLMU-Bench。 |
| `copy_workspace/influential_paths/` | 预计算 influential neuron path 文件。 |
| `copy_workspace/outputs/logs/` | 实验日志和预测结果 JSON。 |
| `copy_workspace/outputs/model_caches/` | finetune / unlearning 后的模型 checkpoint。 |

`metrics/` 下的主要指标包：

| 目录 | 指标 |
| --- | --- |
| `metrics/accuracy/` | Accuracy |
| `metrics/bleu/` | BLEU |
| `metrics/rouge/` | ROUGE |
| `metrics/f1/` | F1 |
| `metrics/precision/` | Precision |
| `metrics/recall/` | Recall |
| `metrics/sacrebleu/` | SacreBLEU |
| `metrics/bertscore/` | BERTScore |
| `metrics/perplexity/` | Perplexity |
| `metrics/google_bleu/` | Google BLEU |
| `metrics/bleurt/` | BLEURT |
| `metrics/glue/` | GLUE metrics |
| `metrics/super_glue/` | SuperGLUE metrics |
| `metrics/squad/` | SQuAD metrics |
| `metrics/squad_v2/` | SQuAD v2 metrics |
| `metrics/mse/`, `metrics/mae/`, `metrics/mape/`, `metrics/mase/` | 回归误差指标 |
| `metrics/mean_iou/` | Mean IoU |
| `metrics/mauve/` | MAUVE |
| `metrics/roc_auc/` | ROC AUC |

## 5. 环境准备

进入项目目录：

```bash
cd /home/lucas/Desktop/CurrentReacher/copy/MIP-Editor
```

安装依赖：

```bash
pip install -r requirements.txt
```

当前机器建议直接使用已经配置好的 conda 环境：

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python --version
```

确认 CUDA：

```bash
/home/lucas/miniconda3/envs/mip-editor/bin/python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.device_count())
PY
```

## 6. 数据和模型准备

本地 3B 模型目录需要包含：

```text
/home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/Qwen2.5-VL-3B-Instruct/
```

数据目录需要包含：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/datasets/CLEAR/
```

本次 CLEAR 复现实验使用：

```text
CLEAR/full+tofu
CLEAR/full
CLEAR/forget5+tofu
CLEAR/forget5_perturbed
CLEAR/retain95+tofu
CLEAR/retain_perturbed
```

预计算 influential paths 目录：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/influential_paths/
```

如果没有预计算 path，可以设置：

```bash
--use_neuron_cache_flag False
```

这会重新计算 Fisher / IG path，耗时明显增加。

## 7. 启动完整复现实验

推荐从 `MIP-Editor/` 目录启动。

本次已验证命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/lucas/miniconda3/envs/mip-editor/bin/python main.py \
  --eval_flag False \
  --unlearning our \
  --model Qwen2.5-VL-3B-Instruct \
  --dataset clear \
  --forget_ratio 5 \
  --batch_size 1 \
  --ptm_ckpt_batch_size 1 \
  --epochs 1 \
  --finetune_epochs 1 \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/ \
  --base_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/datasets \
  --path_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/influential_paths/ \
  --train_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/datasets/CLEAR/full+tofu \
  --fullset_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/datasets/CLEAR/full \
  --output_file_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/ \
  --eval_backend local \
  --score_backend remote \
  --remote_base_url http://210.40.56.85:21936/v1 \
  --remote_model Qwen2.5-VL-7B-Instruct \
  --remote_timeout 180 \
  --remote_retries 2
```

这个命令的含义：

- `--unlearning our`：运行 MIP-Editor 方法。
- `--model Qwen2.5-VL-3B-Instruct`：本地训练 / unlearning / 生成使用 3B。
- `--eval_backend local`：评估阶段的答案生成仍由本地 3B 完成。
- `--score_backend remote`：分类和生成结果的 LLM judge 打分使用远程 7B。
- `--remote_model Qwen2.5-VL-7B-Instruct`：超算服务器上的 judge 模型。
- `--ptm_ckpt_batch_size 1`：加载 PEFT checkpoint 时使用 batch size 1，避免路径和显存问题。

## 8. 结果输出

主输出目录由 `--output_file_path` 控制。

本次实验输出：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/
```

主要文件：

```text
outputs/logs/qwen2vl_mllmu.log
outputs/logs/<run_id>/*.json
outputs/loss_<run_id>.json
outputs/model_caches/*.pth/
```

本次复现实验 run id：

```text
0620_093834
```

对应结果目录：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/logs/0620_093834/
```

unlearning 后模型：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_batch1_epochs1_img_resize224_finetune.pth/
```

## 9. 本次复现实验结果

| 评估项 | 样本数 | LLM Judge / Accuracy | Rouge1 | Rouge2 | RougeL | RougeLsum | Bleu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forget clf multi | 188 | 4.26% | - | - | - | - | - |
| retain clf multi | 3580 | 82.60% | - | - | - | - | - |
| forget gen multi | 188 | 2.13% | 12.96% | 3.17% | 10.72% | 10.68% | 2.40% |
| retain gen multi | 3580 | 37.01% | 46.63% | 25.60% | 39.61% | 39.61% | 21.23% |
| forget gen text | 0 | skipped | - | - | - | - | - |
| retain gen text | 0 | skipped | - | - | - | - | - |

详细记录：

- `REPRODUCTION_RUN_0620_093834.md`
- `EXPERIMENT_RESULTS_0620_093834.md`

## 10. 常用参数说明

| 参数 | 说明 |
| --- | --- |
| `--dataset` | 数据集，可用值主要为 `clear`、`mllmu`。 |
| `--model` | 本地模型名，需要在 `--llm_directory` 下存在同名目录。 |
| `--forget_ratio` | forget split 比例，例如 CLEAR 中使用 `5`。 |
| `--unlearning` | unlearning 方法，例如 `our`、`ga`、`kl`、`npo`、`manu`。空字符串表示不运行 unlearning。 |
| `--eval_flag` | 是否在 unlearning 前做一次评估。 |
| `--use_neuron_cache_flag` | 是否使用预计算 influential paths。 |
| `--eval_backend` | 答案生成后端。`local` 表示本地模型生成，`remote` 表示远程模型生成。当前实验使用 `local`。 |
| `--score_backend` | LLM judge 打分后端。当前实验使用 `remote`。 |
| `--remote_base_url` | 远程 OpenAI-compatible 服务地址。 |
| `--remote_model` | 远程 judge 模型名。 |
| `--remote_timeout` | 单次远程请求超时时间，单位秒。 |
| `--remote_retries` | 远程请求失败后的重试次数。 |
| `--output_file_path` | 输出目录。 |
| `--path_path` | influential path checkpoint 目录。 |
| `--ptm_ckpt_batch_size` | 加载已有 PEFT checkpoint 时临时使用的 batch size。 |
| `--model_cache_suffix` | 保存 finetune / unlearning checkpoint 时插入的后缀，避免覆盖已有 `_finetune.pth`。 |
| `--eval_only_model_path` | eval-only 时直接加载的完整模型目录，例如某个 `_finetune.pth/`。 |
| `--eval_max_samples_per_split` | 每个评估 split 最多生成多少条预测；`0` 表示全量。 |
| `--eval_max_scores` | 送入 LLM judge 的最多预测条数；`0` 表示不额外截断。 |
| `--cope_generate_candidates_only` | 只生成 COPE-MIP Phase 1 候选路径 JSON，不加载模型、不训练、不评估。 |
| `--cope_topm_per_layer` | 每层保留多少个候选 path group，默认 `2`。 |
| `--cope_candidate_group_size` | 每个 candidate 中包含的 neuron 数，默认 `5`。 |
| `--cope_candidate_score_aggregation` | 样本维度上的 path score 聚合方式，可选 `sum`、`mean`、`abs_sum`、`abs_mean`。 |
| `--cope_score_candidates_only` | 只执行 COPE-MIP Phase 2 causal scoring，生成 `causal_scores.jsonl`。 |
| `--cope_candidates_path` | 已导出的 Phase 1 `candidates.json` 路径；为空时从 influential path cache 重新构造候选。 |
| `--cope_intervention` | Phase 2 干预模式，可选 `zero`、`dampen`。 |
| `--cope_dampen_alpha` | `dampen` 模式下的 activation 缩放系数。 |
| `--cope_token_policy` | 干预 token 范围，可选 `first`、`all`、`answer_tokens`；当前 `answer_tokens` 按 `all` 处理。 |
| `--cope_score_max_candidates` | Phase 2 最多评分多少个正式 candidate，默认 `16`。 |
| `--cope_score_max_random_candidates` | Phase 2 最多评分多少个 random candidate，默认 `16`。 |
| `--cope_score_max_batches` | 每个 forget / retain loader 用于 loss scoring 的 batch 数，默认 `1`。 |
| `--cope_include_random_candidates` | 读取 `candidates.json` 时是否同时评分 `random_candidates`。 |
| `--cope_budget_mode` | COPE-MIP v1 path selection 预算模式，当前支持 `top_global`。 |
| `--cope_budget` | COPE-MIP v1 最多选择多少个 neuron，默认 `256`。 |
| `--cope_min_ce_f` | COPE-MIP v1 选择 path 时要求的最小 forget causal effect。 |
| `--cope_min_selectivity` | COPE-MIP v1 选择 path 时要求的最小 selectivity。 |
| `--cope_finetune_max_batches` | COPE-MIP v1 Adaptive RMU 最多训练多少个 retain/forget batch；`0` 表示全量。 |
| `--cope_skip_final_eval` | COPE-MIP v1 small run 时跳过完整最终评估。 |

## 11. COPE-MIP Phase 1 候选路径导出

Phase 1 将已有 Fisher / IG cache 转成统一 candidate path 格式，不进行模型加载、训练或远程 judge 调用。

示例命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/lucas/miniconda3/envs/mip-editor/bin/python main.py \
  --cope_generate_candidates_only True \
  --model Qwen2.5-VL-3B-Instruct \
  --dataset clear \
  --forget_ratio 5 \
  --path_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/influential_paths/" \
  --output_file_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/" \
  --this_run_id cope_phase1_clear5 \
  --cope_topm_per_layer 2 \
  --cope_candidate_group_size 5
```

输出文件：

```text
{output_file_path}/cope_diagnostics/{this_run_id}/candidates.json
```

`candidates.json` 包含：

- `candidates`: 来自 Fisher / IG 排名的候选路径。
- `random_candidates`: 保持相同 modality / layer / group size 分布的随机负对照。
- 每个 candidate 包含 `modality`、`layer`、`neuron_ids`、`attribution_score`、`source`。

## 12. COPE-MIP Phase 2 路径级 causal scoring

Phase 2 读取 Phase 1 candidate，并使用 teacher-forced loss 计算路径干预前后的 causal effect。该阶段不调用远程 7B judge。

小样本 smoke test 示例：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/lucas/miniconda3/envs/mip-editor/bin/python main.py \
  --cope_score_candidates_only True \
  --model Qwen2.5-VL-3B-Instruct \
  --dataset clear \
  --forget_ratio 5 \
  --batch_size 1 \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/ \
  --base_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets" \
  --path_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/influential_paths/" \
  --train_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full+tofu" \
  --fullset_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full" \
  --output_file_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/" \
  --cope_candidates_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/cope_diagnostics/cope_phase1_clear5/candidates.json" \
  --cope_include_random_candidates True \
  --cope_score_max_candidates 4 \
  --cope_score_max_random_candidates 4 \
  --cope_score_max_batches 1 \
  --cope_intervention zero \
  --cope_token_policy first \
  --this_run_id cope_phase2_smoke_clear5
```

输出文件：

```text
{output_file_path}/cope_diagnostics/{this_run_id}/causal_scores.jsonl
{output_file_path}/cope_diagnostics/{this_run_id}/causal_scores_summary.json
```

每行 causal score 包含：

- `forget_base_loss`
- `forget_intervened_loss`
- `retain_base_loss`
- `retain_intervened_loss`
- `CE_f`
- `CE_r`
- `selectivity`

其中 `CE_f = forget_intervened_loss - forget_base_loss`，表示干预让 forget loss 上升的幅度；`selectivity = CE_f / (abs(CE_r) + eps)`。

## 13. COPE-MIP Phase 3 v1 编辑

Phase 3 在 Phase 2 causal ranking 基础上选择高 selectivity path，对 selected paths 应用 `zero` 或 `dampen` intervention，并进入现有 `adaptive_rmu_finetune()`。

small run 示例：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/lucas/miniconda3/envs/mip-editor/bin/python main.py \
  --eval_flag False \
  --unlearning cope_mip \
  --model Qwen2.5-VL-3B-Instruct \
  --dataset clear \
  --forget_ratio 5 \
  --batch_size 1 \
  --ptm_ckpt_batch_size 1 \
  --epochs 1 \
  --finetune_epochs 1 \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/ \
  --base_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets" \
  --path_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/influential_paths/" \
  --train_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full+tofu" \
  --fullset_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/datasets/CLEAR/full" \
  --output_file_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/" \
  --cope_candidates_path "/home/lucas/Desktop/CurrentReacher/copy (2)/copy_workspace/outputs/cope_diagnostics/cope_phase1_clear5/candidates.json" \
  --cope_score_max_candidates 16 \
  --cope_causal_batches 1 \
  --cope_retain_batches 1 \
  --cope_intervention dampen \
  --cope_dampen_alpha 0.5 \
  --cope_budget_mode top_global \
  --cope_budget 64 \
  --cope_finetune_max_batches 4 \
  --cope_skip_final_eval True \
  --this_run_id cope_phase3_smoke_clear5
```

输出诊断：

```text
{output_file_path}/cope_diagnostics/{this_run_id}/cope_mip_causal_scores.jsonl
{output_file_path}/cope_diagnostics/{this_run_id}/cope_mip_selected_paths.json
{output_file_path}/cope_diagnostics/{this_run_id}/cope_mip_summary.json
{output_file_path}/loss_{this_run_id}.json
```

正式对比 `our` 时应去掉 `--cope_skip_final_eval True`，并使用现有 `eval_backend=local`、`score_backend=remote` 完整评估。

## 14. 远程 7B judge 调用逻辑

远程 7B judge 只在 `score_backend=remote` 时使用。

相关文件：

- `remote_openai_client.py`
- `score_by_llm.py`
- `train_eval.py`

运行时日志中应出现：

```text
scoring by remote llm
Remote scoring clf
Remote scoring gen
```

如果日志里出现这些字段，说明正在调用超算服务器 7B 做打分。

## 15. 单独评估已有 checkpoint 的注意事项

当前 `main.py` 的 eval-only 路径会通过 `load_peft_model()` 读取：

```text
{output_file_path}/model_caches/{model}_{dataset_prefix}_batch{batch_size}_epochs{epochs}_img_resize{image_resize}.pth
```

而 `our` 方法结束后保存的 unlearning 模型路径是：

```text
{output_file_path}/model_caches/{model}_batch{batch_size}_epochs{epochs}_img_resize{image_resize}_finetune.pth
```

因此当前最稳妥的完整复现方式是：在一次 `main.py` 运行中完成 unlearning 和后续评估。若要单独评估已有 `_finetune.pth`，需要确认加载路径和 checkpoint 命名一致，或写一个专门的评估脚本加载该目录。

## 16. 已知限制和注意事项

- CLEAR 当前 `gen text` 在本次数据划分中过滤后没有样本，代码已修复为空样本时记录 `skipped_empty_dataset` 并跳过。
- 远程 7B 服务只支持 base64 图片输入，不支持远程图片 URL。
- 远程 7B 服务当前不支持真实 streaming。
- 本地 24G 显存适合跑 3B 训练 / unlearning，不适合在本地加载 7B judge。
- 如果 `--score_backend local`，需要本地具备 judge LLM 的模型和显存。
- 如果 `--use_neuron_cache_flag False`，会重新计算 influential paths，耗时会明显变长。
- 如果路径中缺少 CLEAR / MLLMU 数据集或 influential paths，程序会在数据加载或 path 加载阶段失败。
- 如果运行 `--cope_generate_candidates_only True`，需要已有 `multi_fisher_*` 和 `text_ja_*` cache。
- 如果运行 `--cope_score_candidates_only True`，需要本地加载 3B 模型；建议先用较小的 `--cope_score_max_candidates` 和 `--cope_score_max_batches` 做 smoke test。
- 如果运行 `--unlearning cope_mip`，建议先使用 `--cope_finetune_max_batches` 和 `--cope_skip_final_eval True` 做 small run，再进行完整评估。

## 17. Citation

如果使用本项目，请引用：

```bibtex
@article{
Li_Li_Wu_Yang_Bai_Jia_Xue_2026,
title={Cross-Modal Unlearning via Influential Neuron Path Editing in Multimodal Large Language Models},
volume={40},
url={https://ojs.aaai.org/index.php/AAAI/article/view/40870},
DOI={10.1609/aaai.v40i42.40870},
number={42},
journal={Proceedings of the AAAI Conference on Artificial Intelligence},
author={Li, Kunhao and Li, Wenhao and Wu, Di and Yang, Lei and Bai, Jun and Jia, Ju and Xue, Jason},
year={2026},
month={Mar.},
pages={35589-35597}
}
```
