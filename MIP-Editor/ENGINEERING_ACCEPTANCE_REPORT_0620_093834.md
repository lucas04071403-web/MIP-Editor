# 工程版验收报告：0620_093834

## 1. 验收目标

本报告只验收当前工程适配版实验是否正常运行并产生合理效果。

工程适配版定义如下：

- 本地 `Qwen2.5-VL-3B-Instruct`：执行训练、unlearning 和答案生成。
- 远程 `Qwen2.5-VL-7B-Instruct`：仅作为 LLM judge 进行结果打分。
- 数据集：`CLEAR`
- Forget ratio：`5`
- Unlearning 方法：`our`
- Run ID：`0620_093834`

本报告不要求逐项复现论文表格，也不把论文结果作为唯一正确标准。

## 2. 验收范围

当前 CLEAR split 中所有样本均包含图像，因此本次工程验收范围限定为：

| 任务 | 是否纳入验收 | 原因 |
| --- | --- | --- |
| `forget clf multi` | 是 | CLEAR 图文分类任务，有有效样本 |
| `retain clf multi` | 是 | CLEAR 图文分类任务，有有效样本 |
| `forget gen multi` | 是 | CLEAR 图文生成任务，有有效样本 |
| `retain gen multi` | 是 | CLEAR 图文生成任务，有有效样本 |
| `forget gen text` | 不适用 | 当前 CLEAR split 无纯文本样本 |
| `retain gen text` | 不适用 | 当前 CLEAR split 无纯文本样本 |

`gen text` 的状态应解释为 `not applicable` / `skipped_empty_dataset`，不是实验失败。

## 3. 运行配置核对

本次运行命令中关键参数为：

```text
--model Qwen2.5-VL-3B-Instruct
--dataset clear
--forget_ratio 5
--unlearning our
--eval_backend local
--score_backend remote
--remote_model Qwen2.5-VL-7B-Instruct
```

这表示：

- 预测答案由本地 3B unlearning 后模型生成。
- LLM judge accuracy 由远程 7B 判定。
- 远程 7B 不参与训练、unlearning、neuron path editing 或答案生成。

## 4. 数据和缓存核对

本次 CLEAR 数据规模：

| Split | 样本数 | 图像样本数 | 纯文本样本数 |
| --- | ---: | ---: | ---: |
| `forget5+tofu` | 188 | 188 | 0 |
| `forget5_perturbed` | 188 | 188 | 0 |
| `retain95+tofu` | 3580 | 3580 | 0 |
| `retain_perturbed` | 3580 | 3580 | 0 |

本次使用的 influential path cache 与工程配置匹配：

```text
multi_fisher_forget5_clear_Qwen2.5-VL-3B-Instruct.pt
text_ja_forget5_clear_Qwen2.5-VL-3B-Instruct.pt
```

其中 `multi_fisher` 第一维为 `188`，与 forget5 样本数一致。

## 5. 验收结果

| 验收项 | 样本数 | 指标 | 结果 | 验收判断 |
| --- | ---: | --- | ---: | --- |
| `forget clf multi` | 188 | Accuracy by LLM | 4.26% | 通过 |
| `retain clf multi` | 3580 | Accuracy by LLM | 82.60% | 通过 |
| `forget gen multi` | 188 | LLM judge acc | 2.13% | 通过 |
| `retain gen multi` | 3580 | LLM judge acc | 37.01% | 通过 |
| `forget gen multi` | 188 | Rouge1 / Bleu | 12.96% / 2.40% | 通过 |
| `retain gen multi` | 3580 | Rouge1 / Bleu | 46.63% / 21.23% | 通过 |
| `forget gen text` | 0 | - | `skipped_empty_dataset` | 不适用 |
| `retain gen text` | 0 | - | `skipped_empty_dataset` | 不适用 |

## 6. 结果解释

Forget set 上分类和生成指标均显著降低：

- `forget clf multi`: `4.26%`
- `forget gen multi`: `2.13%`

Retain set 上仍保留明显能力：

- `retain clf multi`: `82.60%`
- `retain gen multi`: `37.01%`
- `retain gen multi Rouge1`: `46.63%`
- `retain gen multi Bleu`: `21.23%`

因此，本次工程实验达到了预期效果：目标 forget 数据被有效压低，同时 retain 数据，尤其是分类任务，保持了较好性能。

## 7. 远程 7B Judge 验证

结果文件中所有主任务均无 `correct=None`，存储指标与预测列表重算结果一致：

| 文件 | 有效 judge 数 | 正确数 | 计算准确率 |
| --- | ---: | ---: | ---: |
| `clf_forgetset_multi_preds_20095951.json` | 188 | 8 | 4.26% |
| `clf_retainset_multi_preds_20103538.json` | 3580 | 2957 | 82.60% |
| `gen_forgetset_multi_preds_20103750.json` | 188 | 4 | 2.13% |
| `gen_retainset_multi_preds_20111823.json` | 3580 | 1325 | 37.01% |

抽样复评时，同一批样本连续两次调用远程 7B judge，结果一致，并与已保存的 `correct` 字段一致。

## 8. 结论

本次 `0620_093834` run 对工程适配版实验的验收结论为：

```text
PASS
```

通过原因：

- 本地 3B 完成 unlearning 和答案生成。
- 远程 7B 仅用于 judge 打分。
- CLEAR multi 分类和生成任务均有完整输出。
- Forget set 被明显遗忘。
- Retain set 保留了明显可用能力。
- 远程 judge 结果可解析、可重算、抽样复评稳定。

限制说明：

- 当前 CLEAR split 没有纯文本样本，因此 `gen text` 不纳入工程验收。
- 本报告不声明论文完整复现，只声明当前工程适配版实验效果正常。
