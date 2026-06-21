# 复现实验运行记录：0620_093834

## 实验目标

本次复现实验使用本地 `Qwen2.5-VL-3B-Instruct` 执行训练 / unlearning / 答案生成，并使用超算服务器上的 `Qwen2.5-VL-7B-Instruct` 作为评估推理 / 打分推理模型。

远程评估服务：

- Base URL: `http://210.40.56.85:21936/v1`
- Judge 模型: `Qwen2.5-VL-7B-Instruct`
- 本次健康检查结果: `healthy`, `model_loaded=true`, `cuda_available=true`, `cuda_device_count=2`

## 运行命令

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

## 输出位置

- Run ID: `0620_093834`
- 结果目录: `/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/logs/0620_093834/`
- 日志文件: `/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/logs/qwen2vl_mllmu.log`
- Unlearning 后本地 3B 模型: `/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_batch1_epochs1_img_resize224_finetune.pth/`

## 结果

| 评估项 | 样本数 | 远程 7B 打分指标 | 其他指标 |
| --- | ---: | ---: | --- |
| forget clf multi | 188 | Accuracy by LLM: 4.26% | - |
| retain clf multi | 3580 | Accuracy by LLM: 82.60% | - |
| forget gen multi | 188 | acc: 2.13% | Rouge1: 12.96%, Rouge2: 3.17%, RougeL: 10.72%, RougeLsum: 10.68%, Bleu: 2.40% |
| retain gen multi | 3580 | acc: 37.01% | Rouge1: 46.63%, Rouge2: 25.60%, RougeL: 39.61%, RougeLsum: 39.61%, Bleu: 21.23% |
| forget gen text | 0 | skipped | CLEAR 当前该 split 经 text modality 过滤后无样本 |
| retain gen text | 0 | skipped | CLEAR 当前该 split 经 text modality 过滤后无样本 |

## 远程 7B 打分证据

本次运行参数中设置：

- `eval_backend='local'`
- `score_backend='remote'`
- `remote_model='Qwen2.5-VL-7B-Instruct'`

运行期间日志持续显示：

- `scoring by remote llm`
- `Remote scoring clf`
- `Remote scoring gen`

因此本次流程是本地 3B 负责训练 / unlearning / 生成答案，超算 7B 只负责评估打分。

## 本次发现并修复的问题

主流程在完成 `retain gen multi` 后进入 `clear gen text`，但 CLEAR 当前生成评估数据经 text modality 过滤后没有样本，原代码仍继续调用 BLEU / ROUGE，导致：

```text
IndexError: list index out of range
```

已修复：

- `train_eval.py`: `evaluate_gen()` 在 `preds` 为空时记录 `skipped_empty_dataset` 并返回。
- `utils.py`: `data_process_gen_clear_batch()` 在 `ClearGenDataset` 过滤后为空时提前返回空预测列表，避免对空数据集继续调用本地模型。

修复后已为 run `0620_093834` 补写：

- `gen_forgetset_text_preds_20112341.json`
- `gen_retainset_text_preds_20112341.json`

两者均标记为 `skipped_empty_dataset`。
