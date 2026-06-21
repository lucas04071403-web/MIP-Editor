# COPE-MIP 根因更新与下一步优化方向

日期：2026-06-21

本文基于 A/B/C 归因、budget sweep、alpha sweep、ratio sweep、b1536/b1664/b1792 cliff 细扫等最新实验结果，结合 `cope_path_scoring.py`、`cope_mip.py`、`train_eval.py` 的代码机制，给出 COPE-MIP 当前 retain collapse 的统一根因解释，并给出下一步优化方向。

---

## 一、四个反常现象的统一解释

最新实验暴露的真正问题，不是"哪个 budget/alpha/ratio 排序没调对"，而是一个更深的结构性问题：

> **在当前 `down_proj` PartialLinear 的单个 neuron 粒度上，forget-relevant 和 retain-relevant 的 columns 高度重叠，无法用任何标量排序分离。**

所有现象都能用这一个根因统一解释。

### 现象 1：ratio b1536（子集）比 b2048（超集）更差

b1536 的 1522 个 neuron 全部包含在 b2048 的 2028 个里，按线性直觉应是"更安全"的子集，结果 retain clf 反而从 68.75% 崩到 9.38%。

**根因**：ratio 排序用的是 `forget_abs_sum / (retain_prefix_abs_sum + eps)`，而 `retain_prefix_abs_sum` 只来自 prefix188（188 样本、仅 caption 前缀）。这个 retain 分母**估计严重偏低且高方差**——大量真正 retain-sensitive 的 columns 的 retain_prefix 贡献没被前 188 样本充分覆盖，导致 ratio 偏高、被误排到前面。

b1536 选 ratio 最高的 1522 个 → **误选了一批高 forget_abs_sum 但其实 retain-sensitive 的 columns**。b2048 加了 ratio 稍低的 506 个，这些恰好稀释了 retain-sensitive 比例，retain 反而恢复。

这不是"预算单调性"问题，是 **retain 分母不可靠导致排序前段被污染**。

### 现象 2：group32 b1536→b1664，4 个 text path 触发 retain collapse

b1664 仅比 b1536 多 4 个 text path / 113 个 text neuron（selectivity ~2.5），forget 从 75%→18.75%，retain 从 87.5%→6.25%。

**根因**：这 4 个 path 的 selectivity 低（~2.5），按 `selectivity = ce_f/|ce_r|` 说明**它们的 ce_f 和 ce_r 都不小**——即 zero 干预对 forget loss 和 retain loss 都有影响。这类 path 正是 forget/retain 重叠最严重的 columns。

但为什么它们是"触发"点而不是"累积"点？因为 `select_paths` 按 selectivity 降序贪心选，**cliff 恰好发生在 RMU 优化能"够到" forget 表示的临界宽度**。在这之前 selected columns 不够，RMU 推不动 forget；在这之后，一旦够到 forget，同一批重叠 columns 也立刻破坏 retain。

**forget 和 retain 在同一批参数上同时被激活，没有缓冲带。**

### 现象 3：alpha 非线性跳变（0.5→0.6 双崩→0.7 retain 救回但 forget 退）

**根因**：RMU 的两个 loss 作用在**同一批 selected PartialLinear 参数**上：

```python
unlearn_loss = MSE(forget_act, random_target)          # train_eval.py:374-376
retain_loss  = MSE(updated_retain_act, frozen_retain)  # train_eval.py:384-386
```

当 columns 重叠时，这两个 loss 的梯度在大量参数上**方向相反**。

- `alpha=0.5` 时势均力敌 → 两边都半崩
- `alpha=0.6` 恰好落在某个梯度共振的不稳定点 → 双崩
- `alpha=0.7` retain 压过 forget → retain 救回但 forget 退化

**alpha 只能在"两边都伤"和"一边救另一边退"之间摆，恰恰证明了 forget/retain 共享参数空间，没有好的折中点。** 调 alpha 是治标，因为它不改变参数重叠这一事实。

### 现象 4：A/B/C 归因——retain collapse 来自 RMU 训练本身

| Run | Mode | Retain clf | Retain gen |
| --- | --- | ---: | ---: |
| C hook-only, persist | 11741-neuron final hook | 84.38% | 50.00% |
| B RMU-only, no hook | full RMU | 0.00% | 0.00% |

C（hook-only, persist）retain clf=84.38%，证明 11741-neuron 的 final hook **本身不伤 retain**。B（RMU-only, no hook）retain 全 0%，证明 **full RMU 在过宽 columns 上训练就足以崩 retain**。

**根因**：RMU 的 retain 保护（`retain_loss`）只在 layer 7 的**整体 hidden state** 层面约束（MSE 对齐 frozen），但它**不约束单个 neuron 的更新方向**。当 selected columns 同时被 forget/retain 使用时，更新这些 columns 必然破坏 retain 的层间表示，而 layer 7 的整体 MSE 约束太粗，挡不住。

---

## 二、为什么现有的几条路都走不通（已验证）

| 方向 | 已验证 | 为什么走不通 |
| --- | --- | --- |
| 调 budget | b512/b1024/b1536/b1664/b1792/b2048 全扫过 | cliff 在 b1536-1664，前后无可用点 |
| 调 alpha | 0.5/0.6/0.7 全扫过 | 非线性跳变，无稳定折中 |
| ratio 排序（prefix188） | b1536/b2048 都试过 | retain 分母不可靠，子集反而更差 |
| selectivity 排序 | Phase 3.1/3.2 | 选中的低 selectivity path 恰是重叠 columns |

**共同点**：这四条都是"在固定 selected columns 集合上，调排序或权重"。但根因是 columns 本身 forget/retain 重叠，**任何标量排序都无法分离**——因为重叠发生在单个 neuron 粒度，一个 neuron 既编码 forget 人物又编码 retain 人物的 caption。

---

## 三、下一步优化方向（按把握度 + 攻击根因的程度排序）

### 方向 1（最高优先级，攻击根因）：把 RMU 的 forget target 从随机方向改成 retain-正交方向

这是最直接攻击"参数重叠"根因的方法，且改动小。

**当前**（`train_eval.py:354-355`）：

```python
random_vector = torch.rand(1, 1, hidden_size, dtype=updated_model.dtype, device=updated_model.device)
control_vec = random_vector / torch.norm(random_vector) * steering_coeff
```

forget target 是**随机方向**。随机方向在 layer 7 这个共享表示空间里，几乎必然有 retain 子空间分量，所以推 forget 时连带推 retain。

**改为**：用 retain 数据估计 layer 7 的 retain 主子空间，把 random target 投影到其正交补：

```python
# precompute once, no_grad
retain_mean = E[retain_act]                          # 用 retain loader 跑一遍 no_grad cache
retain_cov  = cov(retain_act)                        # 可选：前 k 个主成分
retain_subspace = top_k_eigvec(retain_cov)           # [k, hidden]
# project random target onto orthogonal complement
proj = retain_subspace @ retain_subspace.t()         # [hidden, hidden]
forget_target = random_vec - proj @ random_vec       # 正交化
```

甚至可以更激进：用 retain activation 协方差的前 k 个主成分定义 retain 子空间，把 forget target 完全投影到正交补。

**理由**：forget 推力只作用在 retain 不关心的方向上，retain loss 就不需要和 forget loss 拉锯。理论上即使 columns 重叠，也不会破坏 retain 表示。

**把握度**：**中高**——这是 representation engineering 的标准做法（ITI、RepE），在单模态 unlearning 上已验证有效。

### 方向 2（高优先级，定位伤 retain 的最小 path 子集）：leave-one-path-out

报告已建议。具体做法：在 b1664 配置下，把新增的 4 个 text path 逐一剔除，跑 4 次 hook+RMU，看哪个 path 单独剔除后 retain clf 恢复。

**理由**：b1664 的 cliff 是"4 个 path 触发"，这是一个天然的受控实验。如果能定位到 1-2 个"罪魁 path"，就证明 retain collapse 是**少数 path 主导**而非整体累积，这会改变后续策略——从"换排序"转向"path 级黑名单"。

**把握度**：**高**（纯诊断，不改算法）。

### 方向 3（中优先级）：换 RMU layer，避开 forget/retain 重叠最严重的层

当前固定 `rmu_layer_id=7`（`main.py:34`）。layer 7 偏底层，共享通用表示，forget/retain 重叠最严重。CLEAR 的 image-caption 关联记忆更可能在**中高层**（layer 18-26）被专门编码。

**理由**：不同层的 forget/retain 重叠度不同。高层更 task-specific，forget 专一性更强。扫 `layer_id ∈ {7, 14, 21, 28}`，固定其他变量，看哪个层 forget 强而 retain 稳。

**把握度**：**中**——成本低（一个参数），但要先有诊断确认各层重叠度。

### 方向 4（中优先级）：per-neuron retain-aware gradient penalty

在 RMU loss 里加一项，约束每个 selected neuron 的 forget 梯度与 retain 梯度正交：

```python
penalty = sum_i |<grad_f_i, grad_r_i>| / (||grad_f_i|| ||grad_r_i||)
loss = alpha * retain_loss + beta * unlearn_loss + gamma * penalty
```

**理由**：直接在梯度层面阻止 forget 更新破坏 retain 方向。比改 alpha 更精细（alpha 是全局权重，penalty 是逐 neuron 方向约束）。

**把握度**：**中**——实现稍复杂，需两次反向。

### 不建议的方向（明确放弃）

- **继续盲扫 budget/alpha/ratio 的其他数值**：根因是参数重叠，扫描只能摆动 tradeoff，已反复验证。
- **现在换 intervention surface（logit/attention/projector）**：锚点实验已证明 down_proj surface **能产生 forget**，问题是 retain 控制，不是 surface 失效。换 surface 会丢掉已积累的诊断，等于重新开始。
- **现在进 Phase 4 retain projection**：在没有先确认 forget/retain 重叠度前，projection 加在错误 path 集合上结论会不干净。

---

## 四、建议执行顺序

```text
Step 1（半天）：方向 2 leave-one-path-out
  → 定位 b1664 的 4 个新增 path 里哪个最伤 retain
  → 若是 1-2 个主导，验证"path 黑名单"思路；若是整体累积，转向 Step 2

Step 2（1 天）：方向 1 retain-正交 RMU target
  → 在 b2048（已知 forget 强、retain 37.5%）上，把 forget target 投影到 retain 正交补
  → 预期：retain clf 回升到 70%+，forget 保持
  → 若成功，这是根因的直接验证，也是可发表的方法改进

Step 3（半天）：方向 3 layer sweep
  → 仅在 Step 2 未达 Pareto 时做
```

**核心判断**：不要在"固定 RMU + 固定 layer 7 + 随机 target"的前提下继续调 budget/alpha。这三者都固定后，forget/retain 在参数空间的重叠是死结。**必须从 target 或 layer 维度引入新的自由度。**

方向 1（retain-正交 target）是最小改动、最大信息增益的一步。

---

## 附：关键代码位置索引

| 机制 | 文件:行 | 说明 |
| --- | --- | --- |
| RMU forget target | `train_eval.py:354-355` | 当前是随机方向，需改为 retain-正交 |
| RMU forget loss | `train_eval.py:372-376` | `MSE(forget_act, control_vec * coeffs)` |
| RMU retain loss | `train_eval.py:384-386` | `MSE(updated_retain, frozen_retain)`，仅在 layer 整体约束 |
| selectivity 计算 | `cope_path_scoring.py:353-355` | `ce_f / abs(ce_r)`，基于 teacher-forced loss delta |
| ratio 计算（外部脚本） | 报告 463 行 | `forget_abs_sum / (retain_prefix_abs_sum + eps)`，分母来自 prefix188 |
| budget 贪心选择 | `cope_mip.py:47-57` | 按 selectivity 降序选直到 neuron 数达 budget |
| RMU 默认 layer | `main.py:34` | `rmu_layer_id = 7`（偏底层，重叠严重） |
| freeze selected paths | `cope_mip.py:62-76` | `freeze_parameters_for_selected_paths`，只训练 selected PartialLinear |

---

## 五、执行后更新：LOO 不能单独解决，retain-正交 target 已验证有效

上述 Step 1-3 已按顺序执行到 Step 2；由于 Step 2 成功，Step 3 layer sweep 暂停。

### Step 1：b1664 新增 4 path leave-one-out

b1664 相比 b1536 新增的 4 条都是低选择性 text path：

| Added path | Layer | Neurons | Selectivity | CE_f | CE_r |
| --- | ---: | ---: | ---: | ---: | ---: |
| added1 | 22 | 32 | 2.688 | 0.002415 | -0.000897 |
| added2 | 18 | 32 | 2.560 | 0.000735 | 0.000286 |
| added3 | 13 | 17 | 2.511 | 0.001688 | 0.000671 |
| added4 | 3 | 32 | 2.510 | 0.002384 | -0.000949 |

LOO 结果：

| Run | Dropped path | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| b1664 baseline | none | 1642 | 18.75% | 6.25% | 0.00% | 0.00% |
| `loo_b1664_drop_added1_rmuonly_fullrmu_20260621` | added1 | 1610 | 9.38% | 15.62% | 0.00% | 0.00% |
| `loo_b1664_drop_added2_rmuonly_fullrmu_20260621` | added2 | 1610 | 56.25% | 81.25% | 21.88% | 46.88% |
| `loo_b1664_drop_added3_rmuonly_fullrmu_20260621` | added3 | 1625 | 59.38% | 71.88% | 21.88% | 31.25% |
| `loo_b1664_drop_added4_rmuonly_fullrmu_20260621` | added4 | 1610 | 59.38% | 71.88% | 31.25% | 46.88% |

这一步验证了低选择性 text path 确实位于 cliff 触发区域，但它没有给出一个可直接采用的 blacklist：

| Run | Actual neurons | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blacklist_b1664_drop_added234_rmuonly_fullrmu_20260621` | 1561 | 6.25% | 3.12% | 0.00% | 0.00% |

解释：

1. added2/3/4 的单独 LOO 能恢复 retain，但同时 forget 变弱，说明这些 path 同时携带 forget 信号和 retain-sensitive 信号。
2. 合并 blacklist 反而双崩，说明 LOO 的“恢复”不是简单可加的 path 属性，而是 RMU 优化路径、target 方向和 selected columns 的组合效应。
3. 因此当前不应把 path blacklist 作为主修复方案；它最多作为后续 selectivity 下限或 path 风险标记的辅助信号。

### Step 2：retain-正交 RMU target

严格可比较 run：

| Run | Target | Budget | Actual neurons | Visual/Text | Forget clf | Retain clf | Forget gen | Retain gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b1664 baseline | random | 1664 | 1642 | 673 / 969 | 18.75% | 6.25% | 0.00% | 0.00% |
| `sweep_ouruniq_g32_b1664_retainorth_ouruniq_rmuonly_fullrmu_20260621` | retain-orthogonal | 1664 | 1646 | 980 / 666 | 37.50% | 75.00% | 12.50% | 46.88% |
| b2048 baseline | random | 2048 | 2037 | 865 / 1172 | 34.38% | 37.50% | 12.50% | 28.12% |
| `sweep_ouruniq_g32_b2048_retainorth_ouruniq_fullscore_rmuonly_fullrmu_20260621` | retain-orthogonal | 2048 | 2039 | 1341 / 698 | 37.50% | 78.12% | 15.62% | 50.00% |

注意：两个早期 retain-orthogonal run 因漏传 `cope_candidates_path` 或漏传 full-score 参数，选中的是默认/不完整候选，不能用于严格比较。严格 run 均使用：

```text
--cope_candidates_path copy_workspace/outputs/cope_diagnostics/our_unique_group32_ranked_20260621/candidates.json
--cope_score_max_candidates 0
--cope_score_max_random_candidates 0
```

结论：

1. b1664 retain-orthogonal 把 retain clf 从 6.25% 修复到 75.00%，retain gen 从 0.00% 修复到 46.88%。这正面验证了“刚过 cliff 的 collapse 可被 target 方向修复”。
2. b2048 retain-orthogonal 把 retain clf 从 37.50% 修复到 78.12%，retain gen 从 28.12% 修复到 50.00%，且 forget 基本保持同一量级。
3. 这比 LOO/blacklist 的证据更强：主因不是某条 path 绝对有毒，而是随机 RMU target 与 retain 子空间冲突。低选择性 path 让冲突暴露得更剧烈。

### Step 3：layer sweep 暂停

按原计划，layer sweep 只在 target 修复失败后做。现在 target 修复已经在 b1664 和 b2048 同时成功，因此不应立即扫 layer。

理由：

1. layer sweep 会引入新的变量，容易把“target 方向修复”与“layer 选择变化”混在一起。
2. 当前 layer 7 + retain-orthogonal 已经给出可优化 Pareto，下一步应该先在同一 surface、同一 layer 下做小范围 alpha/budget 优化。
3. 只有 retain-orthogonal target 的 alpha/budget sweep 仍无法得到更强 forget + 高 retain 时，layer sweep 才有必要。

## 六、下一步优化顺序更新

新的优先级：

1. 以 retain-orthogonal target 作为默认 RMU target，不再使用 random target 做主线。
2. 先在 b2048 retain-orthogonal 上扫 `rmu_alpha`，建议从 `0.45/0.5/0.55/0.6` 开始，而不是直接扫到 `0.7`。当前 forget 仍偏弱，需要看稍微提高 forget 权重能否保持 retain。
3. 同时保留 b1664 retain-orthogonal 作为“cliff 修复验证基点”。如果 b2048 alpha sweep 损伤 retain，可回到 b1664 做同样 alpha sweep。
4. 若 alpha sweep 后 b2048 retain 仍在 75%+ 且 forget 有改善，则以 b2048 retain-orthogonal 为新基点。
5. 若 b2048 怎么调都 forget 弱，再做 retain-orthogonal 下的局部 budget sweep，例如 `1792/2048/2304`，但仍不换 layer。
6. 只有 target + alpha + 局部 budget 都无法改善时，再做 layer sweep，例如 `rmu_layer_id = 7/14/21/28`。
7. path blacklist/selectivity 下限不作为主线修复，只作为辅助约束：避免再次把 selectivity 约 2.5 的 text path 批量加入 random-target RMU。
