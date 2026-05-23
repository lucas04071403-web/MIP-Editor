# Causal-MIP-Editor 后续实现兼容性审查清单

## 背景

当前项目已经具备：

- baseline `MIP-Editor` 主流程
- 本地 `Qwen2.5-VL-3B` 训练
- 远程 `Qwen2.5-VL-7B` 评分
- Step 2 所需的 `P_cand.jsonl` 候选路径导出能力

后续主线实现路线要求继续推进：

```text
MIP-Editor
→ clean / corrupt / hard retain 数据对
→ activation cache + path patching
→ necessity / sufficiency / retain impact
→ P_forget / P_shared 分类
→ masked RMisU
```

因此需要评估当前代码是否能兼容 Step 3-6 的实现。

---

## 总体判断

当前代码：

- **适合作为 Step 1 baseline**
- **基本兼容 Step 2 candidate path 导出**
- **对 Step 3-6 只有部分兼容**

问题不在于当前代码“明显错误”，而在于：

- 现有主流程仍然偏向 baseline 训练/编辑
- causal MVP 后续需要的中间抽象接口还没有完全拆出来

也就是说，后续更适合在 Step 2 之后接一条新的 causal pipeline，而不是继续把逻辑直接堆进 `ours.py` 和 `train_eval.py`。

---

## 1. `Path Dataset Binding`

### 当前状态

当前 `CandidatePath` schema 主要包含：

- `path_id`
- `source`
- `modality`
- `mip_score`
- `nodes`

它适合表示“候选路径是什么”，但还不适合表示“这条路径来自哪个样本、后续要在哪个 clean/corrupt pair 上验证”。

### 为什么后续会需要

Step 3/4 需要围绕：

- `D_f_clean`
- `D_f_corr`
- `D_r_hard`
- `D_r_cf`

构造和评估路径因果作用。

如果路径和样本之间没有稳定绑定，后续就需要临时再建映射层，容易让实现变复杂。

### 建议抽象

至少需要一层能把 `path_id` 关联到以下信息的结构：

- `sample_id`
- `pair_id`
- `dataset_split`
- `source_example_id`
- `forget_target_id`

### 结论

这是 Step 3 之前最优先需要补的接口之一。

---

## 2. `Pair Data API`

### 当前状态

当前 `load_data.py` 主要服务 baseline：

- `forget`
- `retain`
- 文本/多模态 loader

它的语义是“遗忘集 / 保留集”，不是“clean/corrupt/hard retain pair”。

### 为什么后续会需要

Step 3 需要围绕 pair 数据构造：

- forget clean input
- forget corrupt input
- hard retain input

这和当前单纯的 forget/retain 切分不是一回事。

### 建议抽象

后续最好单独建立一套 pair-oriented 数据接口，而不是直接塞进当前 `load_data.py` 的 baseline loader 语义里。

例如单独的：

- `pair dataset`
- `pair collate`
- `pair batch schema`

### 结论

Step 3 基本需要新开一层数据接口，当前代码不能直接平滑承接这一部分。

---

## 3. `Intervention Target Spec`

### 当前状态

现在的路径节点主要描述：

- `module`
- `layer`
- `neuron`
- `token_selector`

这对导出 `P_cand.jsonl` 足够。

### 潜在问题

Step 4 真正做 activation patching / restoration 时，通常还需要更精确的信息，例如：

- hook 在输入侧还是输出侧
- 是 pre-hook 还是 forward hook
- 干预的是 residual、MLP 输入还是 MLP 输出
- token 选择是单 token、token span 还是规则选择

仅靠当前的字符串模块名，后续实现 path patching 可能不够稳健。

### 建议抽象

后续需要更明确的 intervention spec，至少要能表达：

- hook point
- tensor side
- token selection rule
- neuron granularity

### 结论

当前 schema 适合 Step 2，不足以完整支撑 Step 4。

---

## 4. `Activation Cache API`

### 当前状态

当前缓存逻辑主要服务 RMU：

- `forward_with_cache(...)`
- `precompute_rmu_retain_activations(...)`

它解决的是“编辑前参考激活缓存”，不是面向 causal patching 的通用 cache runner。

### 为什么后续会需要

Step 4 的 causal validation 通常需要：

- clean run activation
- corrupt run activation
- selective restoration
- repeated intervention on selected nodes/modules

这和当前 RMU 缓存只缓存 `retain` 参考激活的用途不同。

### 建议抽象

需要单独抽象出一个 activation cache 接口，输入：

- `model`
- `pair batch`
- `target nodes/modules`

输出：

- clean activations
- corrupt activations
- 可复用的 patch inputs

### 结论

这是 Step 4 的关键中间层，建议不要直接复用现在 RMU 的缓存函数作为最终方案。

---

## 5. `Path Validation API`

### 当前状态

现在的路径产物本质上还是：

- 来自 IG/Fisher 的 top-k candidate paths

还没有针对每条路径输出 causal validation 结果。

### 为什么后续会需要

Step 4/5 要得到：

- necessity
- sufficiency
- retain impact
- `P_forget`
- `P_shared`

这些结果需要成为独立产物，才能稳定喂给后续训练。

### 建议抽象

后续应显式维护一层：

```text
path_id
→ necessity score
→ sufficiency score
→ retain impact
→ label: P_forget / P_shared
```

### 结论

这是 Step 5 前最关键的接口之一。

---

## 6. `Masked RMisU Input Contract`

### 当前状态

现在 `ours.py` 的逻辑仍然是：

```text
IG/Fisher score
→ multi_idxs_forget_visual / text_idxs_forget_model
→ freeze/edit
→ adaptive_rmu_finetune
```

它默认直接接 Fisher/IG 结果，没有中间的 validated path set。

### 为什么后续会需要

路线图后面要求：

- 先做 causal validation
- 再区分 `P_forget` 和 `P_shared`
- 最后只对 `P_forget` 做 masked RMisU

这意味着训练入口不能继续默认“直接用 top-k 结果编辑”。

### 建议抽象

后续需要给训练入口预留明确输入：

- validated forget paths
- protected shared paths
- masked edit specification

### 结论

当前 `ours.py` 更适合作为 baseline，不适合作为后续 causal 主线的最终训练入口。

---

## 优先级建议

### 最高优先级

优先抽象以下三层：

1. `Path Dataset Binding`
2. `Activation Cache API`
3. `Path Validation API`

这三层决定 Step 3-5 能不能平滑接上。

### 中优先级

4. `Intervention Target Spec`

因为路径已经能导出，但离稳定 patching 还差一层更精细的干预目标定义。

### 后续优先级

5. `Masked RMisU Input Contract`

这一层依赖前面的 validation 产物稳定下来以后再接入。

---

## 对当前代码的兼容性结论

### 已兼容部分

- Step 1 baseline 主流程
- Step 2 top-k candidate path 导出
- `P_cand.jsonl` 输出
- 本地训练 / 远程评分分工

### 尚未完全兼容部分

- Step 3 clean/corrupt/hard retain pair 数据层
- Step 4 activation cache + path patching 通用接口
- Step 5 causal validation 结果层
- Step 6 `P_forget / P_shared` 分流后的 masked RMisU 训练入口

---

## 最终建议

后续实现时，最稳妥的方式是：

- 保留当前 baseline 主流程
- 把 Step 2 当成候选路径产物导出层
- 从 Step 3 开始单独搭 causal pipeline

不建议：

- 直接继续把 Step 3-6 的逻辑堆进 `ours.py`
- 把 pair 数据语义硬塞进现有 baseline loader
- 让 RMU 缓存函数直接承担完整 causal patching 的职责

---

## 一句话总结

当前代码适合作为：

- **baseline**
- **Step 2 基座**

但要兼容后续 Step 3-6，最需要补的是：

- **路径与样本绑定**
- **通用 activation cache**
- **causal validation 结果接口**
- **masked RMisU 的新输入契约**
