# COPE-MIP 具体实现路线

## 0. 目标定位

本路线面向当前工程适配版 MIP-Editor：

- 本地 `Qwen2.5-VL-3B-Instruct` 执行训练、unlearning 和答案生成。
- 远程 `Qwen2.5-VL-7B-Instruct` 仅作为 LLM judge。
- 当前主实验先以 CLEAR multi 任务为落地点，再扩展到 MLLMU 或构造 text-only probe 来验证 cross-modal consistency。

COPE-MIP 的实现目标不是一次性重写 MIP-Editor，而是在现有代码上逐层加入三类能力：

1. path-level causal scoring；
2. cross-modal causal consistency diagnostics；
3. retain-constrained soft path editing。

---

## 1. 可融合的外部方法与代码资源

### 1.1 Causal tracing / activation patching

可参考：

- ROME causal tracing: https://rome.baulab.info/
- ROME code: https://github.com/kmeng01/rome
- TransformerLens activation patching: https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.patching.html
- pyvene intervention library: https://github.com/stanfordnlp/pyvene

融合方式：

- 不建议直接把 TransformerLens 接进当前 Qwen2.5-VL 代码，因为当前模型用了本地修改版 `myqwen25vl.py`，直接适配成本高。
- 建议吸收 activation patching / causal tracing 的思想：对候选 neuron path 做 `zero / dampen / patch / restore` 干预，然后测量 forget 与 retain 输出变化。
- 当前代码已有 hook 基础：`utils.py` 中的 `model_layer_prune_to_zero()` 和 `visual_block_prune_to_zero()`。COPE-MIP 应把这些一次性 hard zero hook 扩展为可复用、可配置、可诊断的 intervention hooks。

### 1.2 Null-space / retain-subspace constrained editing

可参考：

- AlphaEdit: https://github.com/jianghoucheng/alphaedit
- AlphaEdit paper: https://openreview.net/forum?id=HvSytvg3Jh

融合方式：

- AlphaEdit 的关键思想是把参数扰动投影到 preserved knowledge 的 null space，以减少对保留知识的破坏。
- COPE-MIP 不需要照搬完整 ROME/AlphaEdit 公式，而应把 null-space 约束用到当前 selected path 的 `PartialLinear` 权重更新上。
- 对每个被编辑的 FFN/visual MLP，收集 retain 样本在对应输入端的 activation key matrix `K_R`，构造：

```text
P_perp = I - K_R (K_R^T K_R + lambda I)^-1 K_R^T
```

然后对更新方向做：

```text
delta_W_projected = delta_W P_perp
```

或在训练时对梯度做：

```text
grad_W = grad_W P_perp
```

目标是让被编辑参数对 retain activation subspace 的响应尽量不变。

### 1.3 Multimodal editing / evaluation framework

可参考：

- EasyEdit: https://github.com/zjunlp/EasyEdit
- EasyEdit MMEdit example: https://github.com/zjunlp/EasyEdit/blob/main/examples/MMEdit.md

融合方式：

- 不建议直接迁移 EasyEdit 的模型编辑实现，因为当前任务是 unlearning，不是 knowledge update。
- 可以借鉴其 evaluation 组织方式：reliability、generalization、locality。
- 映射到 COPE-MIP：
  - reliability -> forget effectiveness；
  - generalization -> paraphrase / modality transfer forgetting；
  - locality -> retain preservation。

### 1.4 Adaptive RMU / representation misdirection

可参考：

- On Effects of Steering Latent Representation for LLM Unlearning: https://arxiv.org/html/2408.06223v3
- Code: https://github.com/RebelsNLU-jaist/llm-unlearning

融合方式：

- 当前 `train_eval.py` 已有 `adaptive_rmu_finetune()`，可继续作为 COPE-MIP 的编辑后 finetune 框架。
- 需要改进的是：不要只把 forget 表征推向随机方向，而是加入 path-level retain constraint、soft dampening 和可控 edit budget。

---

## 2. 当前代码的落点

现有代码可以复用：

| 当前文件 | 可复用能力 | COPE-MIP 中的角色 |
| --- | --- | --- |
| `fisher.py` | visual influential path 估计 | 生成 visual candidate paths |
| `ig.py` | text influential path 估计 | 生成 text candidate paths |
| `ours.py` | MIP-Editor 主方法 | 作为 COPE-MIP baseline 和入口参考 |
| `utils.py` | path 聚合、hook、PartialLinear 封装入口 | 扩展 causal intervention hooks |
| `partial_linear.py` | 只训练部分列/神经元 | 用于 path-level constrained finetune |
| `train_eval.py` | adaptive RMU、评估、远程 judge 调度 | 扩展 retain-constrained finetune 和指标记录 |
| `load_data.py` | forget/retain 数据加载 | 增加 text probe 或 MLLMU cross-modal probes |
| `score_by_llm.py` | 远程 7B judge | 最终结果评估，不用于 path scoring 内循环 |
| `main.py` | 方法选择和参数入口 | 增加 `--unlearning cope_mip` |

建议新增文件：

| 新文件 | 作用 |
| --- | --- |
| `cope_mip.py` | COPE-MIP 主方法入口 |
| `cope_interventions.py` | zero / dampen / patch / restore hooks |
| `cope_path_scoring.py` | CE_f、CE_r、selectivity 计算 |
| `cope_retain_subspace.py` | retain activation basis、null-space projection |
| `cope_metrics.py` | leakage、CMC、Pareto、activation drift 指标 |
| `cope_text_probe.py` | CLEAR text-only probe 构造，或 MLLMU text probe 封装 |
| `COPE-MIP-RUNBOOK.md` | 运行命令、实验矩阵和结果记录模板 |

---

## 3. 实现阶段

## Phase 0：固定 baseline 与验收口径

目标：保证 COPE-MIP 不是在不稳定环境上开发。

动作：

1. 保留当前 `our` 方法作为 baseline。
2. 固定工程验收 run：
   - CLEAR forget5；
   - local 3B generation；
   - remote 7B judge；
   - multi clf/gen 为主验收任务。
3. 保存 baseline 结果：
   - forget clf multi；
   - retain clf multi；
   - forget gen multi；
   - retain gen multi；
   - Rouge / BLEU；
   - judge acc。

验收标准：

- 能复现 `ENGINEERING_ACCEPTANCE_REPORT_0620_093834.md` 的结果趋势。
- 远程 judge 无 `correct=None`。
- baseline 结果文件完整。

---

## Phase 1：候选路径生成与统一表示（已完成）

目标：把 Fisher / IG 输出转换成统一 candidate path 格式。

实现：

新增 `cope_path_scoring.py` 中的基础结构：

```python
@dataclass
class PathCandidate:
    modality: str          # "visual" or "text"
    layer: int
    neuron_ids: list[int]
    attribution_score: float
    source: str            # "fisher" or "ig"
```

实现函数：

```python
load_mip_candidates(args) -> list[PathCandidate]
group_candidates_by_layer(candidates, topm_per_layer) -> list[PathCandidate]
sample_random_candidates_like(candidates) -> list[PathCandidate]
```

候选来源：

- visual: `multi_fisher_forget{ratio}_{dataset}_{model}.pt`
- text: `text_ja_forget{ratio}_{dataset}_{model}.pt`

注意：

- 第一版不要对每个单 neuron 逐个打分，成本太高。
- 先按 layer 聚合，每层取 top-m neuron group，作为 group intervention 单位。
- random candidates 必须保留相同 layer 分布，用作负对照。

验收标准：

- 生成 `outputs/cope_diagnostics/<run_id>/candidates.json`
- 每个 candidate 包含 modality、layer、neuron_ids、attribution_score。
- visual/text candidate 数量可控，例如每层 `topm=2`。

当前实现：

- 新增 `cope_path_scoring.py`，包含 `PathCandidate`、`load_mip_candidates()`、`group_candidates_by_layer()`、`sample_random_candidates_like()` 和 `export_mip_candidates()`。
- `main.py` 增加 `--cope_generate_candidates_only` 早退入口，仅导出 candidate JSON，不加载模型、不训练、不评估。
- 默认每层导出 `topm=2` 个 group，每个 group 包含 `5` 个 neuron，可通过 `--cope_topm_per_layer` 和 `--cope_candidate_group_size` 控制。
- 随机负对照 `random_candidates` 保持与正式候选相同的 modality / layer / group size 分布。

---

## Phase 2：路径级 causal effect scoring（已完成）

目标：从 attribution ranking 进入 causal ranking。

核心指标：

```text
CE_f(p) = score_base(forget) - score_intervened(forget)
CE_r(p) = score_base(retain) - score_intervened(retain)
Selectivity(p) = CE_f(p) / (abs(CE_r(p)) + eps)
```

第一版 `score` 不用远程 judge，因为内循环太慢。建议使用：

- teacher-forced loss；
- ground-truth answer negative log-likelihood；
- classification option token likelihood；
- 或 caption generation loss。

实现文件：

`cope_interventions.py`

```python
class PathIntervention:
    def __init__(self, model, candidates, mode="zero", alpha=0.0):
        ...
    def __enter__(self):
        ...
    def __exit__(self, *args):
        ...
```

支持模式：

```text
zero: selected activation = 0
dampen: selected activation *= alpha
mean: selected activation = retain_mean
patch: selected activation = source_activation
```

第一版建议只做：

```text
zero
dampen
```

实现文件：

`cope_path_scoring.py`

```python
score_candidate_causal_effect(model, candidate, forget_loader, retain_loader, args)
score_all_candidates(...)
rank_candidates_by_selectivity(...)
```

当前 hook 改造点：

- `utils.model_layer_prune_to_zero()` 当前只支持 hard zero 且写死 token index `0`。
- COPE-MIP 应改成更通用：
  - 支持 selected token policy：`first`、`all`、`answer_tokens`；
  - 支持 `dampen_alpha`；
  - 支持 visual/text 两种 module；
  - hook 生命周期由 context manager 管理。

验收标准：

- 生成 `causal_scores.jsonl`。
- 每个 candidate 有：
  - `forget_base_loss`
  - `forget_intervened_loss`
  - `retain_base_loss`
  - `retain_intervened_loss`
  - `CE_f`
  - `CE_r`
  - `selectivity`
- random candidates 的平均 selectivity 应低于 top causal candidates。

当前实现：

- 新增 `cope_interventions.py`，提供 `PathIntervention` context manager，支持 text / visual module 的 `zero` 与 `dampen` activation intervention。
- `PathIntervention` 当前支持 `first`、`all`、`answer_tokens` token policy；第一版中 `answer_tokens` 按 `all` 处理。
- `cope_path_scoring.py` 增加 `score_candidate_causal_effect()`、`score_all_candidates()`、`rank_candidates_by_selectivity()` 和 `export_causal_scores()`。
- `main.py` 增加 `--cope_score_candidates_only` 早退入口，读取 Phase 1 `candidates.json` 或直接从 influential path cache 构造候选。
- 输出：
  - `outputs/cope_diagnostics/<run_id>/causal_scores.jsonl`
  - `outputs/cope_diagnostics/<run_id>/causal_scores_summary.json`
- 当前 causal score 使用 teacher-forced loss，不调用远程 7B judge：
  - `CE_f = forget_intervened_loss - forget_base_loss`
  - `CE_r = retain_intervened_loss - retain_base_loss`
  - `selectivity = CE_f / (abs(CE_r) + eps)`

---

## Phase 3：COPE-MIP v1 编辑：causal-selective hard/soft intervention + Adaptive RMU（工程链路已完成；有效性验证未通过）

目标：先做一个能跑通的 COPE-MIP v1，不立刻上 null-space。

流程：

1. 读取 Fisher / IG candidate。
2. 对候选路径做 causal scoring。
3. 选择高 `CE_f`、低 `CE_r`、高 selectivity 的 paths。
4. 对 selected paths 做 soft dampening 或 zero。
5. 调用现有 `adaptive_rmu_finetune()`。
6. 用现有 `evaluate_clf()` / `evaluate_gen()` 完整评估。

新增 `cope_mip.py`：

```python
def cope_mip(
    model,
    forget_loader,
    forget_text_loader,
    retain_loader,
    retain_text_loader,
    sampled_forget_loader,
    args,
):
    candidates = load_mip_candidates(args)
    causal_scores = score_all_candidates(model, candidates, forget_loader, retain_loader, args)
    selected = select_paths(causal_scores, args)
    save_diagnostics(candidates, causal_scores, selected, args)
    with PathIntervention(model, selected, mode=args.cope_intervention, alpha=args.cope_dampen_alpha):
        model = freeze_parameters_for_selected_paths(model, selected)
        model = adaptive_rmu_finetune(model, deepcopy(model).eval(), retain_loader, sampled_forget_loader, args)
    return model
```

`main.py` 增加：

```python
elif args.unlearning == "cope_mip":
    model = model.merge_and_unload()
    model.requires_grad_(True)
    ...
    model = cope_mip(...)
```

新增参数：

```text
--cope_candidate_topm_per_layer 2
--cope_causal_batches 4
--cope_retain_batches 4
--cope_selectivity_lambda 1.0
--cope_intervention dampen
--cope_dampen_alpha 0.5
--cope_budget_mode top_global
--cope_budget 256
--cope_save_diagnostics True
```

验收标准：

- COPE-MIP v1 可以在 small eval 下跑通。
- 与 `our` 相比，至少满足一个方向：
  - forget 更低，retain 不明显下降；
  - retain 更高，forget 不明显回升；
  - Pareto frontier 上优于 `our` 的某个配置。

当前实现：

- 新增 `cope_mip.py`，实现 `cope_mip()`、`select_paths()`、`freeze_parameters_for_selected_paths()` 和诊断保存。
- `main.py` 增加 `--unlearning cope_mip` 分支，执行：
  1. merge PEFT baseline；
  2. causal scoring；
  3. 按 `CE_f` / `selectivity` / budget 选择 paths；
  4. 只对 selected path 对应 columns 解冻；
  5. 在 selected paths 上施加 `PathIntervention`；
  6. 调用现有 `adaptive_rmu_finetune()`。
- 新增 small-run 控制参数：
  - `--cope_budget_mode top_global`
  - `--cope_budget`
  - `--cope_min_ce_f`
  - `--cope_min_selectivity`
  - `--cope_finetune_max_batches`
  - `--cope_skip_final_eval`
- small run 输出：
  - `cope_mip_causal_scores.jsonl`
  - `cope_mip_selected_paths.json`
  - `cope_mip_summary.json`
  - `loss_<run_id>.json`
- 新增 `--cope_persist_final_intervention`，用于在 final eval 中保留 selected-path zero/dampen hook。默认 `False`，避免改变历史 run 行为。
- 新增 Phase 3.1 诊断参数：
  - `--cope_score_sampling_mode balanced_by_modality`：causal scoring 前按 visual/text 平衡截断候选，避免小 `--cope_score_max_candidates` 只覆盖 visual。
  - `--cope_ablation_mode hook_only|rmu_only|hook_plus_rmu`：拆分 hook 与 RMU 的贡献。
  - `--cope_token_policy all`：用于验证 `first` token 是否没有命中 CLEAR multi 的有效信息路径。

说明：

- 当前已完成工程链路与 small-run 运行验收。
- 2026-06-21 已补完 Phase 3 small eval 有效性验证，结果见 `PHASE3_VALIDATION_REPORT_20260621.md`。
- 与 Phase 0 `our` prefix-32 baseline 相比，四个 COPE-MIP v1 配置均出现 forget 大幅反弹，未达到 Phase 3 的 Pareto 信号门槛：
  - `phase3_valid_cope_b64_a05_20b_eval32`：forget clf `78.12%`，forget gen `37.50%`；
  - `phase3_valid_cope_b128_zero_rmu02_60b_eval32`：forget clf `81.25%`，forget gen `46.88%`；
  - `phase3_valid_cope_b64_a05_20b_persist_eval32`：forget clf `81.25%`，forget gen `40.62%`；
  - `phase3_valid_cope_b64_zero_20b_persist_eval32`：forget clf `78.12%`，forget gen `50.00%`；
  - `our` prefix-32 baseline：forget clf `9.38%`，forget gen `0.00%`。
- 当前不得直接进入 Phase 4；需要先做 Phase 3.1 机制排查，重点检查 hook-only / RMU-only / hook+RMU / random-path ablation、`first` vs `all` token policy，以及 selected path 与 hook module 的维度语义是否对齐。

Phase 3.1 已实现的机制排查能力：

- balanced visual/text candidate scoring；
- `all` token policy；
- `hook_only` / `rmu_only` / `hook_plus_rmu` ablation。

2026-06-21 已完成 Phase 3.1 prefix-32 三组 ablation，结果见 `../PHASE3_1_ABLATION_RESULTS_20260621.md`：

| Run | Forget clf acc | Retain clf acc | Forget gen acc | Retain gen acc |
| --- | ---: | ---: | ---: | ---: |
| Phase 0 `our` prefix-32 | 9.38% | 84.38% | 0.00% | 25.00% |
| `phase3_1_hook_only_bal_all_eval32` | 78.12% | 84.38% | 40.62% | 46.88% |
| `phase3_1_rmu_only_bal_all_eval32` | 81.25% | 78.12% | 43.75% | 46.88% |
| `phase3_1_hook_rmu_bal_all_eval32` | 78.12% | 84.38% | 40.62% | 43.75% |

三组 run 使用同一批 balanced visual/text candidates 和同一组 selected paths：

- scored candidates：64，visual/text = 32/32；
- selected paths：25，visual/text = 10/15；
- selected neurons：125，visual/text = 50/75；
- selected path `CE_f` 平均值约 `0.001905`，最大值约 `0.004452`。

判定：

- 如果 `hook_only + all + balanced` 仍无 forget 信号，优先怀疑候选路径/scoring proxy 不对；
- 如果 `hook_only` 有信号但 `rmu_only` 无信号，说明 RMU 目标稀释或抵消了 intervention；
- 如果 `rmu_only` 有信号但 `hook_only` 无信号，说明 path hook 位置或 token policy 仍未命中；
- 如果三者都无信号，优先重做 causal scoring proxy，而不是进入 Phase 4。

当前实际结果属于“三者都无信号”：balanced modality 和 `all` token policy 未解决 forget 反弹；`rmu_only` 还降低 retain clf，说明当前 selected path 上的 RMU 目标不适合直接进入 Phase 4。下一步应先重做 causal scoring proxy，并加入 large-budget hook-only sanity check、random/attribution/worst-path controls，以及 hook delta norm 诊断。

2026-06-21 进一步完成 Phase 3.2 小实验矩阵，结果见 `../PHASE3_2_EXPERIMENT_MATRIX_RESULTS_20260621.md`：

- `salun_score_hook_only`：forget clf `78.12%`，forget gen `40.62%`；
- `ssd_dampen_hook_only`：forget clf `84.38%`，forget gen `40.62%`；
- `selective_prune_hook_only` budget 512：forget clf `81.25%`，forget gen `37.50%`。

三组仍未出现可用 forget 信号，因此不触发 teacher-student unlearning layer 替代 RMU。当前应转向更接近 CLEAR 行为的 intervention surface：logit/option-margin、attention path、vision-language projector 或 adapter-level teacher-student，而不是继续在 selected MLP neuron hook 上堆 Phase 4。

---

## Phase 4：retain-subspace constrained editing（暂停，等待 Phase 3 有效性信号）

目标：把 SCI 问题 3 落地，证明 retain 约束确实减少损伤。

进入条件：

- Phase 3 的 COPE-MIP v1 至少满足一个方向：
  - forget 优于 `our`，retain 不明显下降；
  - retain 优于 `our`，forget 不出现明显反弹；
  - 在 small eval 上出现清晰 Pareto trade-off。
- 当前 2026-06-21 验证没有满足上述条件，因此 Phase 4 暂停。

实现文件：

`cope_retain_subspace.py`

核心函数：

```python
collect_retain_keys(model, retain_loader, selected_modules, args)
compute_retain_basis(keys, rank=None, energy=0.95)
make_nullspace_projector(basis)
project_partial_linear_grads(model, selected_paths, projectors)
```

实现方式：

1. 对每个 selected module 收集 retain activation input：
   - text FFN: `up_proj` / `gate_proj` 输入；
   - visual MLP: `up_proj` / `gate_proj` 输入。
2. 做 SVD 或 QR，得到 retain basis `U_R`。
3. 构造：

```text
P_perp = I - U_R U_R^T
```

4. 在 optimizer step 前对 selected weight gradient 做：

```python
param.grad = param.grad @ P_perp
```

如果显存不够：

- 使用 rank-limited randomized SVD；
- 每层最多保留 64/128 个 retain basis；
- 只对 text FFN 做第一版；
- visual branch 作为第二版扩展。

需要改造：

- `partial_linear.py` 增加 gradient projection hook；
- 或在 `adaptive_rmu_finetune()` 中 optimizer step 前调用 `apply_gradient_projection()`。

验收标准：

- 对比不加 projection 的 COPE-MIP v1：
  - retain loss drift 更低；
  - retain clf/gen 指标更高；
  - forget 指标不显著回升。

---

## Phase 5：cross-modal consistency 与 leakage 评估

目标：把 SCI 问题 2 落地。

当前 CLEAR split 没有纯文本样本，因此有两条路线。

### 路线 A：优先用 MLLMU

优点：

- 原代码已有 `mllmu_bench.py`、`test_data.py` 对 multi/text modality 的支持。
- 更适合验证视觉路径、文本路径和共享路径。

实现：

- 用 MLLMU 跑小规模 forget/retain；
- 对 `multi` 和 `text` 分别计算 forget/retain；
- 构造 cross-modal leakage。

### 路线 B：为 CLEAR 构造 text-only probe

新增 `cope_text_probe.py`：

```python
build_clear_text_probe(dataset):
    # image removed
    # question uses name/caption/answer fields
```

示例 probe：

```text
Question: Describe Ursula Schmidt.
Ground truth: Ursula Schmidt, a Chick Lit author, ...
```

注意：

- CLEAR text probe 不是原始 CLEAR text split，因此论文中必须说明是 diagnostic probe。
- 它适合验证 “图像遗忘后是否仍能文本泄露”，但不应替代正式 text dataset。

新增指标：

```text
multi_forget_acc
text_forget_acc
mixed_forget_acc
leakage_rate = max(text_forget_acc, mixed_forget_acc) after multi forgetting
CMC = consistency of forgetting decision across modalities
```

验收标准：

- 单独 visual edit 出现 text leakage；
- COPE-MIP cross-modal selected edit 降低 leakage；
- retain multi/text 不显著下降。

---

## Phase 6：完整实验矩阵

最小实验矩阵：

| 方法 | 目的 |
| --- | --- |
| no-unlearning | 上限和原始泄露 |
| `our` | MIP-Editor baseline |
| random-path edit | 负对照 |
| attribution-only edit | 验证 MIP ranking |
| causal-only edit | 验证 causal effect |
| causal-selective edit | 验证 selectivity |
| causal-selective + soft dampen | 验证 soft editing |
| causal-selective + retain projection | 验证 retain constraint |
| full COPE-MIP | 最终方法 |

关键结果表：

1. CLEAR multi 主结果：
   - forget clf acc；
   - retain clf acc；
   - forget gen acc / Rouge / BLEU；
   - retain gen acc / Rouge / BLEU。

2. Causal path 诊断：
   - attribution score vs causal effect correlation；
   - causal selectivity ranking；
   - random vs causal candidate；
   - intervention dose-response curve。

3. Cross-modal 结果：
   - multi forget；
   - text forget；
   - mixed forget；
   - leakage rate；
   - CMC。

4. Retain preservation：
   - retain accuracy；
   - retain loss drift；
   - retain activation drift；
   - KL divergence；
   - Pareto frontier。

---

## 4. 推荐开发顺序

### 第 1 周：诊断闭环

1. 新增 `cope_interventions.py`。
2. 新增 `cope_path_scoring.py`。
3. 支持对候选路径做 zero/dampen intervention。
4. 输出 `causal_scores.jsonl`。
5. 完成 random candidate 负对照。

成功标准：

- 不训练，只做路径干预打分；
- 可以证明 causal score 与 attribution score 不完全等价；
- 可以筛出高 `CE_f`、低 `CE_r` 路径。

### 第 2 周：COPE-MIP v1

1. 新增 `cope_mip.py`。
2. `main.py` 接入 `--unlearning cope_mip`。
3. 选择 causal paths 后调用现有 Adaptive RMU。
4. 完成 CLEAR small/full run。

成功标准：

- COPE-MIP v1 结果不差于 `our` 的主要趋势；
- 至少在 retain 或 forget/retain trade-off 上看到改进信号。

### 第 3 周：retain-subspace projection

1. 新增 `cope_retain_subspace.py`。
2. 在 selected PartialLinear 上做 gradient projection。
3. 加入 retain activation drift 指标。
4. 完成 ablation。

成功标准：

- 加 projection 后 retain drop 减少；
- forget 不明显反弹；
- 可画 Pareto curve。

### 第 4 周：cross-modal consistency

1. 优先接 MLLMU 小规模实验。
2. 或为 CLEAR 构造 text-only diagnostic probe。
3. 增加 leakage 和 CMC 指标。
4. 做 visual-only、text-only、visual+text edit 对照。

成功标准：

- 单模态编辑存在 leakage；
- full COPE-MIP 降低 leakage；
- retain 多模态能力仍保留。

---

## 5. 第一版不要做的事

为了避免工程爆炸，第一版暂时不要做：

1. 不要直接迁移 TransformerLens 到 Qwen2.5-VL；
2. 不要直接重写模型 forward；
3. 不要一开始就做 full patching clean/corrupt/restore；
4. 不要在 path scoring 内循环调用远程 7B judge；
5. 不要一开始就同时支持 CLEAR、MLLMU、多个模型和所有 baseline；
6. 不要把所有 neuron 单独评分，先做 layer-level grouped candidates。

---

## 6. 最小可运行命令草案

### 6.1 只做 causal diagnostics

```bash
PYTHONDONTWRITEBYTECODE=1 /home/lucas/miniconda3/envs/mip-editor/bin/python main.py \
  --eval_flag False \
  --unlearning cope_diag \
  --model Qwen2.5-VL-3B-Instruct \
  --dataset clear \
  --forget_ratio 5 \
  --batch_size 1 \
  --ptm_ckpt_batch_size 1 \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP-Editor/mip_workspace/llms/ \
  --base_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/datasets \
  --path_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/influential_paths/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/copy/copy_workspace/outputs/ \
  --cope_candidate_topm_per_layer 2 \
  --cope_causal_batches 4 \
  --cope_retain_batches 4 \
  --cope_intervention dampen \
  --cope_dampen_alpha 0.5 \
  --cope_save_diagnostics True
```

### 6.2 COPE-MIP v1 small run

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
  --remote_retries 2 \
  --cope_candidate_topm_per_layer 2 \
  --cope_causal_batches 4 \
  --cope_retain_batches 4 \
  --cope_budget 256 \
  --cope_intervention dampen \
  --cope_dampen_alpha 0.5 \
  --cope_use_retain_projection False \
  --cope_save_diagnostics True
```

### 6.3 COPE-MIP v2 with retain projection

```bash
... same as v1 ...
  --cope_use_retain_projection True \
  --cope_retain_basis_rank 64 \
  --cope_projection_lambda 1e-4
```

---

## 7. SCI 证据链对应关系

| 科学问题 | 工程模块 | 需要证明 |
| --- | --- | --- |
| attribution 不等于 causality | `cope_path_scoring.py` | causal ranking 与 attribution ranking 不同，且更能预测编辑效果 |
| 跨模态路径耦合 | `cope_text_probe.py` / MLLMU | 单模态编辑有 leakage，cross-modal editing 降低 leakage |
| retain-constrained editing | `cope_retain_subspace.py` | projection/soft dampening 改善 forgetting-retention Pareto frontier |

最终论文主张必须建立在这三条证据上：

```text
causal path selection > attribution-only selection
cross-modal causal editing > single-modality editing
retain-constrained soft editing > hard pruning / random RMU
```

如果第一版实验无法同时证明三条，优先保证第一条和第三条。第二条可以先用 MLLMU small-scale 或 CLEAR text probe 作为补充证据。
