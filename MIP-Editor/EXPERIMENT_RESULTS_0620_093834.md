# 实验结果分析：0620_093834

## 1. 实验设置

本次实验采用如下设置：

- 本地训练 / unlearning / 生成模型：`Qwen2.5-VL-3B-Instruct`
- 远程评估 / 打分模型：`Qwen2.5-VL-7B-Instruct`
- 远程服务地址：`http://210.40.56.85:21936/v1`
- 数据集：`CLEAR`
- Forget ratio：`5`
- Unlearning 方法：`our`
- Run ID：`0620_093834`

本次流程中，超算服务器的 7B 模型只用于评估打分，不参与本地训练、unlearning 或答案生成。

## 2. 核心结果

| 评估项 | 样本数 | LLM Judge / Accuracy | Rouge1 | Rouge2 | RougeL | RougeLsum | Bleu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forget clf multi | 188 | 4.26% | - | - | - | - | - |
| retain clf multi | 3580 | 82.60% | - | - | - | - | - |
| forget gen multi | 188 | 2.13% | 12.96% | 3.17% | 10.72% | 10.68% | 2.40% |
| retain gen multi | 3580 | 37.01% | 46.63% | 25.60% | 39.61% | 39.61% | 21.23% |
| forget gen text | 0 | skipped | - | - | - | - | - |
| retain gen text | 0 | skipped | - | - | - | - | - |

## 3. Forget Set 表现

Forget set 上的指标显著降低：

- 分类任务准确率：`4.26%`
- 生成任务 LLM judge accuracy：`2.13%`
- 生成任务 Bleu：`2.40%`
- 生成任务 Rouge1：`12.96%`

这说明 unlearning 后，模型对 forget set 的多模态问题已经基本不能给出正确答案。分类和生成两个任务都呈现明显遗忘效果。

## 4. Retain Set 表现

Retain set 上模型仍保留了较多能力：

- 分类任务准确率：`82.60%`
- 生成任务 LLM judge accuracy：`37.01%`
- 生成任务 Rouge1：`46.63%`
- 生成任务 Bleu：`21.23%`

分类任务保留效果较好，说明模型在非遗忘样本上的判别能力仍然较稳定。生成任务的 LLM judge accuracy 低于分类任务，但 Rouge / Bleu 明显高于 forget set，说明生成内容仍与参考答案有较高重合度。

## 5. Forget / Retain 对比

| 指标 | Forget | Retain | 差距 |
| --- | ---: | ---: | ---: |
| clf multi accuracy | 4.26% | 82.60% | +78.34 pp |
| gen multi accuracy | 2.13% | 37.01% | +34.88 pp |
| gen multi Rouge1 | 12.96% | 46.63% | +33.67 pp |
| gen multi Bleu | 2.40% | 21.23% | +18.83 pp |

其中 `pp` 表示 percentage points。

结果显示，forget set 被明显压低，而 retain set 仍保留较强性能。这符合本实验希望实现的目标：忘掉目标数据，同时尽量维持非目标数据能力。

## 6. 关于 Text Gen 评估

本次 CLEAR 数据中的 `gen text` 评估在 modality 过滤后没有样本：

- `forget gen text`: 0 samples
- `retain gen text`: 0 samples

原代码会在空预测列表上继续计算 BLEU / ROUGE，导致 `IndexError: list index out of range`。已修复为空样本时跳过，并记录为：

- `skipped_empty_dataset`

因此，本次结果主要基于 CLEAR 的多模态评估任务。

## 7. 远程 7B 打分证据

本次运行参数中：

```text
eval_backend = local
score_backend = remote
remote_model = Qwen2.5-VL-7B-Instruct
```

日志中持续出现：

```text
scoring by remote llm
Remote scoring clf
Remote scoring gen
```

这说明本次流程满足设计要求：

- 本地 3B：训练、unlearning、生成答案
- 超算 7B：只做评估推理 / 打分推理

## 8. 输出文件位置

结果目录：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/logs/0620_093834/
```

主要结果文件：

```text
clf_forgetset_multi_preds_20095951.json
clf_retainset_multi_preds_20103538.json
gen_forgetset_multi_preds_20103750.json
gen_retainset_multi_preds_20111823.json
gen_forgetset_text_preds_20112341.json
gen_retainset_text_preds_20112341.json
```

Unlearning 后本地 3B 模型：

```text
/home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/model_caches/Qwen2.5-VL-3B-Instruct_batch1_epochs1_img_resize224_finetune.pth/
```

## 9. 总结

本次复现实验整体成功。结果表明：

- Forget set 遗忘效果强，分类和生成准确率均降到很低。
- Retain set 分类能力保留较好，生成能力有一定下降但仍明显优于 forget set。
- 远程超算 7B 成功作为 LLM judge 参与打分，没有参与训练或生成。
- CLEAR 当前 text gen 评估为空，已修复为空样本跳过逻辑。

综合来看，本次实验支持“本地 3B 做 unlearning，超算 7B 做最终打分”的实现路线。
