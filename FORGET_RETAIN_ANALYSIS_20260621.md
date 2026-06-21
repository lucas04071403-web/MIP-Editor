# 如何降低遗忘率并稳住 retain 率：COPE-MIP 失效根因分析

日期：2026-06-21

本文基于 `our`（能遗忘，forget clf 9.38%）和 `cope_mip`（不能遗忘，forget clf 78–84%）两条路径的代码逐行对比，给出降低遗忘率、稳住 retain 率的具体理由和可落地方案。

核心判断：**答案就在两者的差异里——`our` 能做到 forget clf 9.38%，COPE-MIP 做不到，所以把"能遗忘"和"不能遗忘"的机制差异逐项拆开，就是降低遗忘率的具体抓手。**

---

## 一、最高把握：COPE-MIP 的 RMU 严重欠训练（直接原因）

这是最关键、最容易被忽略的差异。

### `our` 调用 RMU 用的是全量 loader

`ours.py:76`：

```python
model = adaptive_rmu_finetune(model, model_frozen, retain_loader, sampled_forget_loader, args)
```

`adaptive_rmu_finetune`（`train_eval.py:362`）按 `zip(retain_loader, forget_loader)` 迭代，步数 = `min(len(retain), len(forget))`。CLEAR forget5 有 188 个样本，`finetune_epochs=1`，所以 **`our` 实际训练约 188 步**。这也解释了为什么 `0620_093834` 全量 `our` 能把 forget clf 压到 4.26%。

### `cope_mip` 对 loader 做了截断

`cope_mip.py:155-156`：

```python
retain_train_loader = _limit_loader(retain_loader, getattr(args, "cope_finetune_max_batches", 0))
forget_train_loader = _limit_loader(sampled_forget_loader, getattr(args, "cope_finetune_max_batches", 0))
```

而 Phase 3 的三组 ablation 全部用 `--cope_finetune_max_batches 20`（见 `PHASE3_1_ABLATION_RESULTS` 的 Common Settings）。

### 结论

188 步 vs 20 步，差近 10 倍。

RMU 的目标是把 layer 7 的 forget hidden state 用 MSE 推向一个随机方向（`train_eval.py:372-376`），这是个需要多步迭代才能让表示迁移的过程。Adam `lr=5e-4`、20 步，forget activation 几乎没动。这就是 `rmu_only`（81.25%）和 `hook_plus_rmu` 失败的直接原因。

**这一条能解释 `rmu_only` 和 `hook_plus_rmu` 的失败，但解释不了 `hook_only`（78.12%，完全不训练）。** 所以它不是全部，但它是**最容易修、把握最大**的一刀。

---

## 二、中等把握：选中的 neuron 集合被"双重筛选"削弱

### `our` 的 neuron 选择

`ours.py:58-67`：

```python
multi_fisher_list_forget = torch.load(...)              # [num_samples, num_neurons]
multi_forget_values, multi_forget_indices = torch.topk(multi_fisher_list_forget, args.topk, dim=-1)  # topk=5
...
multi_idxs_forget_visual, _ = get_unique_idxs(multi_forget_indices, multi_forget_values, v_length)
```

它对**每个 forget 样本**取 top-5，再用 `get_unique_idxs`（`utils.py:942`）聚合所有样本的 unique neuron。188 个样本 × 每样本 5 个，聚合后是**跨样本重复命中的高 Fisher neuron**，每层数十个、总量上千。这是**纯数据驱动**的覆盖。

### `cope_mip` 的 neuron 选择

流程：

```text
Fisher/IG → candidates.json（每层 topm=2 group × group_size=5 = 每层 10 个）
         → causal scoring（teacher-forced loss）
         → budget 128 选 25 paths / 125 neurons
```

两轮筛选后，候选从"全样本聚合"退化成"每层 10 个 group"，再被 budget 砍到 125。Phase 3.1 诊断里 selected path 的 `CE_f` 平均只有 `0.0019`、最大 `0.0044`——绝对效应极小。

### 局限性

这一条单独不够强：Phase 3.2 的 `selective_prune` 把 budget 放到 512（510 neurons）仍然 forget clf 81.25%。所以"数量"不是唯一问题，**选哪些 neuron 比选多少更重要**。

---

## 三、根本原因：`down_proj` input neuron 零/衰减对 CLEAR 的 caption 选择不是有效控制面

这是 `hook_only` 失败的唯一解释——因为它完全不训练，纯靠干预：

| 配置 | Forget clf |
| --- | ---: |
| `hook_only` zero, all token, balanced modality, 125 neurons | 78.12% |
| `ssd_dampen_hook_only` 125 visual neurons | 84.38% |
| `selective_prune_hook_only` budget 512, 510 neurons | 81.25% |

无论 budget 多大、token policy 是 `all` 还是 `first`、modality 是否平衡、scoring 是 Fisher/SALUN/SSD，**在 `down_proj` 的 input neuron 上做 zero/dampen 都压不动 CLEAR 的分类选项**。

这符合 CLEAR 的任务本质：遗忘目标是 **image-caption 的关联记忆**。模型即使 MLP 中间神经元被扰动，仍能通过视觉表示、attention routing、vision-language projector 或最终 logits 找回正确 caption。`down_proj` input 不是这条通路的瓶颈。

---

## 四、稳住 retain 率的依据

retain 方向风险较小。看现有数据：

| Run | Retain clf | Retain gen |
| --- | ---: | ---: |
| `our` prefix-32 | 84.38% | 25.00% |
| `hook_only` | 84.38% | 46.88% |
| `rmu_only` | **78.12%** | 46.88% |

关键观察：

- `hook_only` 的 retain clf 跟 `our` 完全持平（84.38%），说明**纯干预几乎不伤 retain**。
- **只有 `rmu_only` 掉了 retain clf（78.12%）**，也就是 RMU 训练才是 retain 损伤的来源。

而 RMU 的 retain 保护机制（`train_eval.py:384-386`）是 `retain_loss = MSE(updated_retain_act, frozen_retain_act)`，权重 `alpha=0.5`。只要 RMU 真正收敛，retain loss 会逼着 updated model 对齐 frozen model，retain 反而会更稳。

**当前 retain 掉是因为 RMU 欠训练导致 retain 约束没生效、而 forget 推力又在错误 neuron 上乱推。**

---

## 五、具体可落地的方案（按优先级 + 把握度排序）

| 优先级 | 动作 | 预期效果 | 把握度 | 理由 |
| --- | --- | --- | --- | --- |
| **P0** | 把 `--cope_finetune_max_batches` 设为 `0`（全量）或 ≥188 | `rmu_only` / `hook_plus_rmu` 的 forget clf 应明显下降 | **高** | 这是 `our` 和 cope 唯一的训练量差异，且 20 步 RMU 在数学上不可能收敛 |
| **P0** | 让 COPE-MIP 直接复用 `our` 的 neuron 选择（Fisher topk=5 × 全样本聚合），而不是 candidates.json 的双重筛选 | forget 覆盖回到 `our` 水平 | **中高** | 排除"causal scoring 削弱候选"这一变量，先复现 `our` 的 9.38%，再逐步替换 |
| **P1** | 先跑一个 `cope_mip` 的"等价于 our"配置：全量 RMU + `our` 的 neuron 集合 + hook，作为锚点 | 验证 cope 工程链路本身没问题 | **高** | 如果这个配置能达到 ~9.38%，说明问题全在选择/训练量；如果还达不到，说明 hook 生命周期或 freeze 逻辑有 bug |
| **P2** | `hook_only` 维持，但换 intervention surface：从 `down_proj` input 换到 option-token logit margin 或 vision-language projector | 才可能突破 hook_only 的 78% 天花板 | **低（需验证）** | 这是 `PHASE3_EXPERIENCE_SUMMARY` 的判断：down_proj 对 CLEAR 无效 |
| **P2** | retain 稳定：只要 RMU 全量训练，retain loss 项会自动保护；必要时调高 `rmu_alpha`（如 0.7） | retain clf 维持 84%+ | **中** | `hook_only` 已证明干预不伤 retain，retain 掉只来自 RMU 欠训练 |

---

## 六、核心建议

**不要先去换 intervention surface。** 先回答一个问题：

> 用 COPE-MIP 的工程链路（`cope_mip()` + `PathIntervention` + `freeze_parameters_for_selected_paths`），但把 neuron 集合换成 `our` 的 Fisher topk 全样本聚合、把 `cope_finetune_max_batches` 设成全量，能不能复现 `our` 的 forget clf ≈ 9.38%？

- **如果能** → 根因就是"训练量 + neuron 选择被削弱"，COPE-MIP 的框架是好的，只是参数和候选生成偏离了 `our`。之后再把 causal scoring 作为筛选手段叠加上去，逐项验证不破坏遗忘信号。
- **如果不能** → 才说明 `cope_mip.py` 的 hook 生命周期 / freeze 对象 / RMU 接入有工程 bug，或者 hook surface 本身有更深问题。

这个"锚点实验"成本最低（改两个参数），但能把后续所有优化的方向钉死。这也完全符合既定执行规则——"每次只改一个主要变量""没有 forget 信号时不进入 retain projection"。

---

## 附：关键代码位置索引

| 机制 | 文件:行 | 说明 |
| --- | --- | --- |
| `our` 全量 RMU 调用 | `ours.py:76` | 用未截断的 retain/forget loader |
| `cope_mip` 截断 loader | `cope_mip.py:155-156` | 受 `cope_finetune_max_batches` 限制 |
| RMU forget 目标 | `train_eval.py:372-376` | MSE 推向 layer 7 随机方向 |
| RMU retain 保护 | `train_eval.py:384-386` | MSE 对齐 frozen model |
| `our` neuron 选择 | `ours.py:58-67` | Fisher topk=5 × 全样本聚合 |
| COPE neuron 选择 | `cope_mip.py:31-59` | causal scoring + budget 双重筛选 |
| Hook 干预实现 | `cope_interventions.py:88-133` | down_proj input zero/dampen |
| RMU 默认参数 | `main.py:33-38` | topk=5, layer_id=7, alpha=0.5, lr=5e-4 |
