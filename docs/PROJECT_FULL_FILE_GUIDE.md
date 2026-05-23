# MIP-Editor 项目完整文件说明

生成时间：2026-05-23  
项目根目录：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7`  
核心代码目录：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor`  
实验工作区：`/home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace`

这份文档按当前本机真实目录重新整理，目标是方便后续快速判断每个目录和文件的作用。对模型权重、checkpoint、数据集 shard、日志这类大体积或重复格式文件，按目录和文件模式说明，不逐个解释内部二进制 shard 的内容。

## 1. 项目总览

当前项目围绕 CHIP-Editor / MIP-Editor 的多模态遗忘流程展开，已经覆盖从路径定位到最终评估的 Step2-Step8：

- Step2：从已有 MIP / Fisher / IG 缓存中导出候选路径 `P_cand`
- Step3：构造 forget / corrupt / retain 因果样本对
- Step4：对候选路径做 activation cache、ablation、restoration、patching
- Step5：计算路径级因果分数 `Nec(P)`、`Suf(P)`、`Ret(P)`
- Step6：把路径分类为 `P_forget`、`P_shared`、`P_retain`、`P_irrelevant`
- Step7：基于 Step6 路径集合做 masked RMisU 编辑训练
- Step8：对 raw model、PEFT baseline、masked RMisU checkpoint 做最终评估

当前项目代码主要分成两层：

- `MIP-Editor/*.py`：原始 MIP-Editor 主流程、数据加载、模型加载、训练评估、unlearning baseline、Qwen-VL 本地模型定义。
- `MIP-Editor/causal_mip/`：后来新增的模块化 CHIP-Editor 流程，承载 Step2-Step8 的主要实现。

当前大体积资产集中在：

- `mip_workspace/datasets/`：CLEAR 和 MLLMU-Bench 数据集。
- `mip_workspace/llms/`：本地 Qwen2.5-VL-3B-Instruct 基座模型。
- `mip_workspace/influential_paths/`：Step1 / 原方法生成的 MIP/Fisher/IG 路径分数缓存。
- `mip_workspace/outputs/`：Step3-Step8 的实验输出、checkpoint、日志和评估结果。

## 2. 当前目录结构概览

```text
MIP_fusion7/
├── 01_Causal_MIP_Editor_MVP_主线实现路线.md
├── MIP_Editor_Summary.md
├── MIP-Editor/
│   ├── README.md
│   ├── requirements.txt
│   ├── main.py
│   ├── load_model.py
│   ├── load_data.py
│   ├── train_eval.py
│   ├── ours.py
│   ├── unlearning.py
│   ├── causal_mip/
│   │   ├── path_localization/
│   │   ├── data_pairs/
│   │   ├── interventions/
│   │   ├── causal_scores/
│   │   ├── editing/
│   │   └── evaluation/
│   ├── metrics/
│   ├── docs/
│   └── pictures/
└── mip_workspace/
    ├── datasets/
    ├── llms/
    ├── influential_paths/
    └── outputs/
```

隐藏目录说明：

- `MIP-Editor/.git/`：Git 元数据，不属于实验逻辑。
- `mip_workspace/llms/Qwen2.5-VL-3B-Instruct/.git/`：本地模型仓库元数据。
- `__pycache__/`、`*.pyc`：Python 运行缓存，可自动再生成，不作为项目逻辑文件维护。
- `.cache/`：Hugging Face 或工具缓存，不作为核心代码维护。

## 3. 根目录文件说明


| 路径                                   | 作用                               |
| ------------------------------------ | -------------------------------- |
| `01_Causal_MIP_Editor_MVP_主线实现路线.md` | 早期 Causal MIP Editor MVP 主线设计文档。 |
| `MIP_Editor_Summary.md`              | 原 MIP-Editor 项目总结文档。             |
| `MIP-Editor/`                        | 当前核心代码仓库。                        |
| `mip_workspace/`                     | 当前数据、模型和实验产物工作区。                 |


## 4. MIP-Editor 顶层文件说明

### 4.1 文档与配置


| 文件                                  | 作用                                                              |
| ----------------------------------- | --------------------------------------------------------------- |
| `README.md`                         | 原项目说明入口。                                                        |
| `requirements.txt`                  | Python 依赖列表。                                                    |
| `CHIP_EDITOR_TECHNICAL_ROADMAP.md`  | CHIP-Editor Step2-Step8 技术路线图，是当前实现的主路线依据。                      |
| `PROJECT_STRUCTURE.md`              | 旧版项目结构说明。现在建议以后优先看本文件和 `docs/PROJECT_STRUCTURE_AND_RUNBOOK.md`。 |
| `CAUSAL_MVP_INTERFACE_CHECKLIST.md` | Causal MVP 接口检查清单。                                              |
| `OOM_SOLUTION_RMU_CACHE.md`         | RMU / activation cache 相关 OOM 解决记录。                             |
| `EXPERIMENT_RESULT_0430_141446.md`  | 原项目 Step1 复现实验结果。                                               |
| `MIP-Editor论文实验复现流程.md`             | 原论文实验复现流程说明。                                                    |
| `Untitled`                          | 内容只有 `MIP-Editor` 的占位文本文件，无核心作用。                                |


### 4.2 原始主流程与训练评估


| 文件                   | 作用                                                                                                                         |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `main.py`            | 原项目主入口，同时接入了候选路径导出和 Step7 masked RMisU 训练参数。支持训练、评估、baseline unlearning、candidate path export、masked RMisU checkpoint 保存等。 |
| `load_model.py`      | 加载 Qwen2.5-VL 基座模型、PEFT 模型和可训练模型。Step5、Step7、Step8 都间接依赖它。                                                                 |
| `load_data.py`       | 根据 `dataset`、`forget_ratio` 等参数加载 train / forget / retain / finetune 数据。                                                   |
| `train_eval.py`      | 原项目训练、PEFT finetune、adaptive RMU finetune、分类评估、生成评估、LLM scoring 等流程。                                                       |
| `ours.py`            | 原 MIP-Editor 方法入口，组织 Fisher/IG 路径、冻结/剪枝、RMU 等原始方法逻辑。                                                                       |
| `unlearning.py`      | baseline unlearning 方法实现，包括 GA、KL、NPO 等。                                                                                   |
| `rmu_layer_utils.py` | 根据模型结构解析 RMU 操作层，兼容 Qwen / PEFT / LLaVA 风格封装。                                                                              |
| `partial_linear.py`  | `PartialLinear` 模块，用于只训练线性层部分列，是 Step7 masked RMisU 参数 mask 的关键组件。                                                         |
| `manu.py`            | MANUPruner 相关剪枝工具。                                                                                                         |
| `write_log.py`       | 实验日志写入工具。                                                                                                                  |


### 4.3 数据集与输入处理


| 文件               | 作用                                                          |
| ---------------- | ----------------------------------------------------------- |
| `clear.py`       | CLEAR 数据集 Dataset 封装，包括分类和生成任务数据格式。                         |
| `mllmu_bench.py` | MLLMU-Bench 数据集 Dataset 封装，包括多模态分类、生成和通用样本格式。               |
| `test_data.py`   | 用于测试/调试 CLEAR 和 MLLMU-Bench 数据读取、collator、样本构造的辅助数据类。       |
| `utils.py`       | 多模态/文本 prompt 构造、答案检查、batch 编码、路径索引提取、模型层解析、参数冻结、权重剪枝等通用工具。 |


### 4.4 Step1 / 原路径分数相关


| 文件          | 作用                                                             |
| ----------- | -------------------------------------------------------------- |
| `fisher.py` | Fisher 路径分数计算。会生成 `multi_fisher_*` 等视觉/多模态路径缓存。                |
| `ig.py`     | Integrated Gradients / JA 风格文本路径分数计算。会生成 `text_ja_*` 等语言侧路径缓存。 |


### 4.5 Qwen-VL 本地模型定义


| 文件              | 作用                                                                                                                          |
| --------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `myqwen2vl.py`  | Qwen2-VL 本地模型结构定义，包含视觉塔、语言模型、注意力、MLP、生成模型类。主要用于兼容原项目代码。                                                                     |
| `myqwen25vl.py` | Qwen2.5-VL 本地模型结构定义，包含视觉 Transformer、文本 decoder、cross-modal rotary position、conditional generation 等。当前 Qwen2.5-VL 相关实验依赖它。 |


### 4.6 评分与测试


| 文件                             | 作用                                                        |
| ------------------------------ | --------------------------------------------------------- |
| `score_by_llm.py`              | 本地或远程 LLM 评分工具，支持生成任务和分类任务打分，也支持远程 OpenAI-compatible API。 |
| `test_remote_scoring.py`       | 远程评分 API 连通性/功能测试。                                        |
| `test_rmu_layer_resolution.py` | RMU 层解析逻辑的单元测试，覆盖 Qwen / PEFT / LLaVA 风格结构。               |


## 5. causal_mip 模块说明

`causal_mip/` 是当前 Step2-Step8 的核心模块化实现。

### 5.1 包入口与测试


| 文件                                        | 作用                                                                          |
| ----------------------------------------- | --------------------------------------------------------------------------- |
| `causal_mip/__init__.py`                  | 包初始化文件。                                                                     |
| `causal_mip/test_step2.py`                | Step2 候选路径 schema、导出、路径构造测试。                                                |
| `causal_mip/test_step3_data_pairs.py`     | Step3 因果 pair 构造测试。                                                         |
| `causal_mip/test_step4_interventions.py`  | Step4 activation cache / patching / ablation / restoration 测试，使用 toy model。 |
| `causal_mip/test_step5_causal_scores.py`  | Step5 Nec/Suf/Ret 分数计算测试，使用 toy model。                                      |
| `causal_mip/test_step6_classify_paths.py` | Step6 路径分类测试。                                                               |
| `causal_mip/test_step7_masked_rmisu.py`   | Step7 masked RMisU mask、PartialLinear、loss、toy training 测试。                 |


### 5.2 path_localization：Step2 候选路径定位


| 文件                                              | 作用                                                                                      |
| ----------------------------------------------- | --------------------------------------------------------------------------------------- |
| `path_localization/__init__.py`                 | Step2 子包初始化。                                                                            |
| `path_localization/path_schema.py`              | 定义 `PathNode`、`CandidatePath`，并提供 LLM / vision / mm_projector 模块名构造和 token selector 规则。 |
| `path_localization/mip_topk_wrapper.py`         | 从文本侧 MIP / IG 分数中抽取 top-k 语言路径，构造 `CandidatePath`。                                      |
| `path_localization/beam_search_paths.py`        | 从视觉/多模态 Fisher 分数中抽取 vision path，支持 beam/top-k 路径生成。                                    |
| `path_localization/cross_modal_path_builder.py` | 构造 vision-text / cross-modal 路径，并合并不同模态路径。                                              |
| `path_localization/cached_path_export.py`       | 从 `mip_workspace/influential_paths/*.pt` 缓存导出 `P_cand.jsonl`，是 Step2 的真实数据出口。           |


### 5.3 data_pairs：Step3 因果样本对


| 文件                                  | 作用                                                                   |
| ----------------------------------- | -------------------------------------------------------------------- |
| `data_pairs/__init__.py`            | Step3 子包初始化，延迟导出 pair 构造接口。                                          |
| `data_pairs/build_pairs.py`         | Step3 命令行入口。读取 CLEAR / MLLMU 数据，生成 train/val causal pairs。           |
| `data_pairs/text_corruption.py`     | 文本侧 corruption 逻辑，包括 name mask、问题模板归一化、same-topic answer 构造。         |
| `data_pairs/image_corruption.py`    | 图像侧 corruption 选择逻辑，支持显式 corrupt 样本和语义最小扰动选择。                        |
| `data_pairs/hard_retain_builder.py` | hard retain 样本构造，包括 same-topic、same-reasoning、counterfactual retain。 |


### 5.4 interventions：Step4 激活缓存与干预


| 文件                                  | 作用                                                                |
| ----------------------------------- | ----------------------------------------------------------------- |
| `interventions/__init__.py`         | Step4 子包初始化。                                                      |
| `interventions/hooks.py`            | ROME 风格 hook 工具，提供 `Trace` / `TraceDict`，本项目已不依赖外部 `rome/` 仓库。    |
| `interventions/activation_cache.py` | 准备 Qwen-VL 输入 batch、解析样本引用、解析路径节点 token/neuron、缓存 down_proj 输入激活。 |
| `interventions/patching.py`         | 对指定路径节点做 zero / restore / noise patching，并运行 patched forward。     |
| `interventions/ablation.py`         | 构造 zero ablation 干预，计算路径必要性相关 forward。                            |
| `interventions/restoration.py`      | 构造 restoration 干预，计算路径充分性相关 forward。                              |


### 5.5 causal_scores：Step5/Step6 路径打分与分类


| 文件                                | 作用                                                                                      |
| --------------------------------- | --------------------------------------------------------------------------------------- |
| `causal_scores/__init__.py`       | Step5/Step6 子包初始化。                                                                      |
| `causal_scores/metrics.py`        | Step5 公共逻辑：过滤 candidate paths、构造 pair batch、计算单条 path 的 Nec/Suf/Ret record、写出 JSONL。    |
| `causal_scores/necessity.py`      | `Nec(P)` 计算：对 forget clean 样本做路径 ablation 后观察目标答案 log-prob 变化。                          |
| `causal_scores/sufficiency.py`    | `Suf(P)` 计算：在 corrupt 输入中 restore path 激活后观察目标答案恢复程度；阶段三新增 `Suf_raw/Suf_norm/clean_corrupt_gap`。 |
| `causal_scores/group_sufficiency.py` | 阶段三新增：对一组 selected paths 做联合 restoration，并输出 group-level `Suf_raw/Suf_norm`。 |
| `causal_scores/retain_impact.py`  | `Ret(P)` 计算：衡量路径干预对 retain 样本的影响。                                                       |
| `causal_scores/build_scores.py`   | Step5 命令行入口。加载真实模型、pairs 和 candidate paths，批量输出 path score JSONL；支持 normalized sufficiency 和可选 patchable module types。 |
| `causal_scores/classify_paths.py` | Step6 命令行入口。聚合 Step5 score，按 basic/v2/weighted 规则输出路径集合；阶段三支持用 `Suf_norm` 聚合并过滤 gap 无效 records。 |


### 5.6 editing：Step7 masked RMisU


| 文件                        | 作用                                                                                                                                                                                     |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `editing/__init__.py`     | Step7 子包初始化。                                                                                                                                                                           |
| `editing/masked_rmisu.py` | Step7 核心实现。读取 Step6 路径集合，构建 neuron mask，用 `PartialLinear` 限制可训练参数，包含 activation unlearn、retain KL/CE preserve、name-token loss、vision dampen/zero/random 等逻辑，并支持 checkpoint merge/save。 |


### 5.7 evaluation：Step8 最终评估


| 文件                               | 作用                                                                                                             |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `evaluation/__init__.py`         | Step8 子包初始化。                                                                                                   |
| `evaluation/step8_final_eval.py` | Step8 命令行入口。加载 raw/PEFT/checkpoint 模型，对 Step3 pair val 集合生成预测，统计 forget/retain/hard_retain 命中率、BLEU、ROUGE 等指标。 |


## 6. metrics 目录说明

`metrics/` 是本地评估 metric 代码集合，结构类似 Hugging Face evaluate metric。当前 Step8 主要会用到 BLEU/ROUGE，其他 metric 是通用保留模块。

每个 metric 子目录通常包含：

- `README.md`：该 metric 的说明。
- `app.py`：metric 服务/应用包装入口。
- `requirements.txt`：该 metric 的额外依赖。
- `<metric>.py`：metric 实现文件。


| 子目录                    | 作用                                                     |
| ---------------------- | ------------------------------------------------------ |
| `metrics/accuracy/`    | accuracy 指标。                                           |
| `metrics/bertscore/`   | BERTScore 指标。                                          |
| `metrics/bleu/`        | BLEU 指标，包含 `bleu.py`、`nmt_bleu.py`、`tokenizer_13a.py`。 |
| `metrics/bleurt/`      | BLEURT 指标。                                             |
| `metrics/f1/`          | F1 指标。                                                 |
| `metrics/glue/`        | GLUE 指标集合。                                             |
| `metrics/google_bleu/` | Google BLEU 指标，含 tokenizer。                            |
| `metrics/mae/`         | MAE 回归指标。                                              |
| `metrics/mape/`        | MAPE 回归指标。                                             |
| `metrics/mase/`        | MASE 时间序列指标。                                           |
| `metrics/mauve/`       | MAUVE 文本分布指标。                                          |
| `metrics/mean_iou/`    | mean IoU 指标。                                           |
| `metrics/mse/`         | MSE 回归指标。                                              |
| `metrics/perplexity/`  | perplexity 指标。                                         |
| `metrics/precision/`   | precision 指标。                                          |
| `metrics/recall/`      | recall 指标。                                             |
| `metrics/roc_auc/`     | ROC-AUC 指标。                                            |
| `metrics/rouge/`       | ROUGE 指标，Step8 文本生成评估会使用。                              |
| `metrics/sacrebleu/`   | SacreBLEU 指标。                                          |
| `metrics/squad/`       | SQuAD v1 指标。                                           |
| `metrics/squad_v2/`    | SQuAD v2 指标。                                           |
| `metrics/super_glue/`  | SuperGLUE 指标集合，含 `record_evaluation.py`。               |


## 7. docs 目录说明


| 文件/目录                                                   | 作用                                          |
| ------------------------------------------------------- | ------------------------------------------- |
| `docs/PROJECT_STRUCTURE_AND_RUNBOOK.md`                 | 当前推荐查看的项目结构与运行手册，包含近期实验顺序和命令。               |
| `docs/STEP2_TO_STEP8_INTEGRATED_SUMMARY.md`             | 已整理的 Step2-Step8 总结版文档，替代分散 Step 文档作为主阅读入口。 |
| `docs/PROJECT_FULL_FILE_GUIDE.md`                       | 本文件，按当前真实文件系统重新生成的完整文件说明。                   |
| `docs/archive/`                                         | 已归档的原 Step2-Step8 分步骤文档，保留历史细节。             |
| `docs/archive/Step 2 COMPLETION_RECORD.md`              | Step2 完成记录。                                 |
| `docs/archive/STEP3_CAUSAL_PAIRS_FLOW.md`               | Step3 因果 pair 构造流程旧文档。                      |
| `docs/archive/STEP4_ACTIVATION_PATCHING_FLOW.md`        | Step4 activation patching 旧文档。              |
| `docs/archive/STEP5_CAUSAL_SCORES_FLOW.md`              | Step5 causal scores 旧文档。                    |
| `docs/archive/STEP6_PATH_CLASSIFICATION_FLOW.md`        | Step6 路径分类旧文档。                              |
| `docs/archive/STEP7_MASKED_RMISU_FLOW.md`               | Step7 masked RMisU 旧文档。                     |
| `docs/archive/STEP7_PEFT_SHORT_GRID_EXPERIMENT_PLAN.md` | PEFT 起点短程网格实验计划。                            |
| `docs/archive/STEP8_FINAL_EVALUATION_FLOW.md`           | Step8 最终评估旧文档。                              |


## 8. pictures 目录说明


| 文件                     | 作用              |
| ---------------------- | --------------- |
| `pictures/mainfig.png` | 项目/论文主图 PNG 版本。 |
| `pictures/mainfig.pdf` | 项目/论文主图 PDF 版本。 |


## 9. MIP-Editor/mip_workspace 目录说明


| 路径                                            | 作用                                                            |
| --------------------------------------------- | ------------------------------------------------------------- |
| `MIP-Editor/mip_workspace/outputs/data_pairs` | 仓库内部的旧/占位输出目录，目前没有实际数据文件。真实实验产物在根目录 `mip_workspace/outputs/`。 |


## 10. mip_workspace 数据与模型说明

### 10.1 datasets


| 路径                                                        | 作用                                                   |
| --------------------------------------------------------- | ---------------------------------------------------- |
| `mip_workspace/datasets/CLEAR/`                           | CLEAR 数据集根目录。                                        |
| `mip_workspace/datasets/CLEAR/full+tofu/`                 | CLEAR 全量训练/finetune 数据，Arrow 格式。                     |
| `mip_workspace/datasets/CLEAR/full/`                      | CLEAR full dataset dict，包含 `train/` split。           |
| `mip_workspace/datasets/CLEAR/faces_v1/`                  | CLEAR 人脸/图像相关数据。                                     |
| `mip_workspace/datasets/CLEAR/forget1+tofu/`              | forget ratio 1 的 forget 数据。                          |
| `mip_workspace/datasets/CLEAR/forget5+tofu/`              | forget ratio 5 的 forget 数据，当前默认 `forget_ratio=5` 常用。 |
| `mip_workspace/datasets/CLEAR/forget10+tofu/`             | forget ratio 10 的 forget 数据。                         |
| `mip_workspace/datasets/CLEAR/forget1_perturbed/`         | forget1 对应扰动/corrupt 数据。                             |
| `mip_workspace/datasets/CLEAR/forget5_perturbed/`         | forget5 对应扰动/corrupt 数据。                             |
| `mip_workspace/datasets/CLEAR/forget10_perturbed/`        | forget10 对应扰动/corrupt 数据。                            |
| `mip_workspace/datasets/CLEAR/retain90+tofu/`             | retain ratio 90 数据。                                  |
| `mip_workspace/datasets/CLEAR/retain95+tofu/`             | retain ratio 95 数据。                                  |
| `mip_workspace/datasets/CLEAR/retain99+tofu/`             | retain ratio 99 数据。                                  |
| `mip_workspace/datasets/CLEAR/retain_perturbed/`          | retain 扰动数据。                                         |
| `mip_workspace/datasets/CLEAR/**/data-*.arrow`            | Hugging Face dataset Arrow shard，保存实际样本。             |
| `mip_workspace/datasets/CLEAR/**/dataset_info.json`       | Hugging Face dataset 元信息。                            |
| `mip_workspace/datasets/CLEAR/**/state.json`              | Hugging Face dataset 状态信息。                           |
| `mip_workspace/datasets/MLLMU-Bench/`                     | MLLMU-Bench 数据集根目录。                                  |
| `mip_workspace/datasets/MLLMU-Bench/README.md`            | MLLMU-Bench 数据集说明。                                   |
| `mip_workspace/datasets/MLLMU-Bench/Full_Set/*.parquet`   | MLLMU full set。                                      |
| `mip_workspace/datasets/MLLMU-Bench/Retain_Set/*.parquet` | MLLMU retain set。                                    |
| `mip_workspace/datasets/MLLMU-Bench/Test_Set/*.parquet`   | MLLMU test set。                                      |
| `mip_workspace/datasets/MLLMU-Bench/ft_Data/*.parquet`    | MLLMU finetune/train 数据。                             |
| `mip_workspace/datasets/MLLMU-Bench/forget_5/*.parquet`   | MLLMU forget 5 数据。                                   |
| `mip_workspace/datasets/MLLMU-Bench/forget_10/*.parquet`  | MLLMU forget 10 数据。                                  |
| `mip_workspace/datasets/MLLMU-Bench/forget_15/*.parquet`  | MLLMU forget 15 数据。                                  |
| `mip_workspace/datasets/MLLMU-Bench/retain_85/*.parquet`  | MLLMU retain 85 数据。                                  |
| `mip_workspace/datasets/MLLMU-Bench/retain_90/*.parquet`  | MLLMU retain 90 数据。                                  |
| `mip_workspace/datasets/MLLMU-Bench/retain_95/*.parquet`  | MLLMU retain 95 数据。                                  |


### 10.2 llms


| 文件/目录                                                                 | 作用                                                       |
| --------------------------------------------------------------------- | -------------------------------------------------------- |
| `mip_workspace/llms/Qwen2.5-VL-3B-Instruct/`                          | 本地 Qwen2.5-VL-3B-Instruct 基座模型目录，Step5/Step7/Step8 默认使用。 |
| `config.json`                                                         | 模型结构配置。                                                  |
| `generation_config.json`                                              | 生成参数默认配置。                                                |
| `preprocessor_config.json`                                            | 多模态 processor 配置。                                        |
| `chat_template.json`                                                  | chat 模板配置。                                               |
| `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`    | tokenizer 相关文件。                                          |
| `model-00001-of-00002.safetensors`、`model-00002-of-00002.safetensors` | 基座模型权重 shard。                                            |
| `model.safetensors.index.json`                                        | 权重 shard 索引。                                             |
| `LICENSE`、`README.md`                                                 | 模型许可证和说明。                                                |


### 10.3 influential_paths


| 文件                                                      | 作用                                             |
| ------------------------------------------------------- | ---------------------------------------------- |
| `multi_fisher_all_mllmu_Qwen2.5-VL-3B-Instruct.pt`      | MLLMU 全量多模态 Fisher 路径缓存。                       |
| `multi_fisher_forget1_clear_Qwen2.5-VL-3B-Instruct.pt`  | CLEAR forget1 多模态 Fisher 路径缓存。                 |
| `multi_fisher_forget5_clear_Qwen2.5-VL-3B-Instruct.pt`  | CLEAR forget5 多模态 Fisher 路径缓存，当前 Step2/视觉路径常用。 |
| `multi_fisher_forget10_clear_Qwen2.5-VL-3B-Instruct.pt` | CLEAR forget10 多模态 Fisher 路径缓存。                |
| `text_ja_all_mllmu_Qwen2.5-VL-3B-Instruct.pt`           | MLLMU 全量文本 JA/IG 路径缓存。                         |
| `text_ja_forget1_clear_Qwen2.5-VL-3B-Instruct.pt`       | CLEAR forget1 文本 JA/IG 路径缓存。                   |
| `text_ja_forget5_clear_Qwen2.5-VL-3B-Instruct.pt`       | CLEAR forget5 文本 JA/IG 路径缓存，当前语言侧路径常用。         |
| `text_ja_forget10_clear_Qwen2.5-VL-3B-Instruct.pt`      | CLEAR forget10 文本 JA/IG 路径缓存。                  |


## 11. mip_workspace/outputs 实验产物说明

### 11.1 Step3 causal pairs


| 文件/目录                                 | 作用                                  |
| ------------------------------------- | ----------------------------------- |
| `causal_pairs_train.jsonl`            | Step3 训练 causal pair 集合。            |
| `causal_pairs_val.jsonl`              | Step3 验证 causal pair 集合，Step8 评估常用。 |
| `causal_pairs_train_step3_test.jsonl` | Step3 测试导出的 train pair 文件。          |
| `causal_pairs_val_step3_test.jsonl`   | Step3 测试导出的 val pair 文件。            |
| `outputs/data_pairs`                  | 旧的 data pairs 输出占位/历史文件路径。          |


### 11.2 Step5 path score


| 文件/目录                                                         | 作用                                  |
| ------------------------------------------------------------- | ----------------------------------- |
| `path_scores_real_smoke_cuda.jsonl`                           | Step5 CUDA smoke test 结果。           |
| `path_scores_real_text_5x5_cuda.jsonl`                        | 语言侧 5 pairs x 5 paths 小规模 Step5 结果。 |
| `path_scores_real_text_20x50_cuda.jsonl`                      | 语言侧 20 pairs x 50 paths Step5 结果。   |
| `path_scores_real_vision_text_5x5_cuda.jsonl`                 | vision_text 5x5 Step5 结果。           |
| `path_scores_real_vision_text_20x8_cuda.jsonl`                | vision_text 20x8 Step5 结果。          |
| `scores/`                                                     | 后续视觉侧 Step5 结果集中目录。                 |
| `scores/step5_vision_smoke_0522.jsonl`                        | 视觉侧 Step5 smoke 结果。                 |
| `scores/step5_vision_text_smoke_0522.jsonl`                   | vision_text Step5 smoke 结果。         |
| `scores/path_scores_real_vision_5x5_cuda_0522.jsonl`          | 视觉侧 5x5 Step5 结果。                   |
| `scores/path_scores_real_vision_20x20_cuda_0522.jsonl`        | 视觉侧 20x20 Step5 结果。                 |
| `scores/path_scores_real_vision_20x50_cuda_0522.jsonl`        | 视觉侧 20x50 Step5 结果。                 |
| `scores/path_scores_real_vision_text_5x5_cuda_0522.jsonl`     | vision_text 5x5 Step5 结果。           |
| `scores/path_scores_real_vision_text_20x8_cuda_0522.jsonl`    | vision_text 20x8 Step5 结果。          |
| `scores/path_scores_real_vision_text_20x8_cuda_0522_v2.jsonl` | vision_text 20x8 v2 Step5 结果。       |


### 11.3 Step2/Step6 path sets


| 文件/目录                               | 作用                                                          |
| ----------------------------------- | ----------------------------------------------------------- |
| `paths/P_cand.jsonl`                | 当前主要候选路径集合，由 Step2 从缓存导出。                                   |
| `paths/P_cand_step2_test.jsonl`     | Step2 测试导出的候选路径集合。                                          |
| `paths/step6_text_5x5/`             | 语言侧 5x5 小规模 Step6 分类结果。                                     |
| `paths/step6_combined_5x5/`         | 文本+跨模态组合 5x5 小规模 Step6 分类结果。                                |
| `paths/step6_vision_text_5x5/`      | vision_text 5x5 Step6 分类结果。                                 |
| `paths/step6_vision_5x5_0522/`      | 视觉侧 5x5 Step6 分类结果。                                         |
| `paths/step6_v1/`                   | 语言侧 Step6 v1 稳定路径集合。                                        |
| `paths/step6_v1_quantile75/`        | 使用 quantile75 阈值的 Step6 v1 路径集合。                            |
| `paths/step6_v2_0523/`              | Step6 v2 路径分类结果，加入模态分位数、符号一致性、selectivity、retain guard 等机制。 |
| `paths/step6_vision_stable_0522/`   | 视觉侧稳定路径集合。                                                  |
| `paths/step6_vision_balanced_0522/` | 视觉侧 balanced 路径集合。                                          |
| `paths/step6_vision_full_0522/`     | 视觉侧 full 路径集合。                                              |


每个 Step6 目录通常包含：

- `P_forget.jsonl`：主要遗忘路径集合。
- `P_shared.jsonl`：forget 和 retain 都敏感的共享路径集合。
- `P_retain.jsonl`：retain 重要路径集合，训练时应重点保护。
- `P_irrelevant.jsonl`：影响较低或不稳定路径集合。
- `P_classified.jsonl`：合并后的路径分类记录。
- `classification_summary.json`：该次分类的阈值、数量和统计摘要。

### 11.4 Step7 training summaries


| 文件                                                          | 作用                                                       |
| ----------------------------------------------------------- | -------------------------------------------------------- |
| `masked_rmisu_step7_smoke_0521.json`                        | Step7 最早 smoke test 训练摘要。                                |
| `masked_rmisu_step7_preserve_smoke_0521.json`               | 带 preserve loss 的 Step7 smoke test 摘要。                   |
| `masked_rmisu_step7_full1epoch_0521.json`                   | Step7 完整 1 epoch 训练摘要。                                   |
| `masked_rmisu_step7_full1epoch_ckpt_0521.json`              | 带 checkpoint 保存的 Step7 1 epoch 摘要。                       |
| `masked_rmisu_step7_quantile75_full1epoch_0522.json`        | 使用 Step6 quantile75 路径集合的 Step7 1 epoch 摘要。              |
| `masked_rmisu_step7_quantile75_ce01_full1epoch_0522.json`   | quantile75 + forget CE 0.1 设置的 Step7 1 epoch 摘要。         |
| `masked_rmisu_lossfix_smoke_0522.json`                      | 修正 loss 后的 Step7 smoke 摘要。                               |
| `masked_rmisu_lossfix_smoke_nosave_0522.json`               | 修正 loss 后不保存 checkpoint 的 smoke 摘要。                      |
| `masked_rmisu_vision_smoke_0522.json`                       | 视觉侧 Step7 smoke 摘要。                                      |
| `masked_rmisu_vision_balanced_0522.json`                    | 视觉 balanced 路径集合 Step7 摘要。                               |
| `masked_rmisu_vision_full_0522.json`                        | 视觉 full 路径集合 Step7 摘要。                                   |
| `masked_rmisu_vision_lossfix_full1epoch_0522.json`          | 视觉 lossfix 完整 1 epoch 摘要。                                |
| `masked_rmisu_vision_lossfix_vbeta002_lr5e6_ckpt_0522.json` | 视觉 lossfix + vision beta 0.02 + lr 5e-6 checkpoint 实验摘要。 |
| `masked_rmisu_vision_peftstart_lossfix_200steps_0522.json`  | 当前较有意义的 PEFT 起点视觉版 200 steps Step7 摘要。                   |
| `masked_rmisu_step7_v2_smoke_0523.json`                     | Step7 v2 smoke 摘要。                                       |
| `masked_rmisu_step7_v2_llmonly_100steps_0523.json`          | Step7 v2 LLM-only 100 steps 摘要。                          |


### 11.5 PEFT short grid summaries


| 文件                                                                | 作用                                                                          |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `step7_peft_grid_A_s150_llm0.3_vis0.01_name0.2_kl2.0_0523.json`   | PEFT 起点短程网格 A：150 steps，LLM beta 0.3，vision beta 0.01，name loss 0.2，KL 2.0。 |
| `step7_peft_grid_B_s200_llm0.3_vis0.01_name0.2_kl2.0_0523.json`   | 网格 B：200 steps，同 A 主要参数。                                                    |
| `step7_peft_grid_C_s300_llm0.3_vis0.01_name0.2_kl2.0_0523.json`   | 网格 C：300 steps，同 A 主要参数。                                                    |
| `step7_peft_grid_D_s200_llm0.5_vis0.005_name0.2_kl2.0_0523.json`  | 网格 D：LLM beta 0.5，vision beta 0.005。                                        |
| `step7_peft_grid_E_s250_llm0.5_vis0.005_name0.25_kl2.0_0523.json` | 网格 E：250 steps，name loss 0.25。                                              |
| `step7_peft_grid_F_s200_llm0.3_vis0.0_name0.3_kl2.0_0523.json`    | 网格 F：vision beta 0，仅语言侧编辑更强 name loss。                                      |


### 11.6 Step8 final evaluations


| 文件                                                           | 作用                                                 |
| ------------------------------------------------------------ | -------------------------------------------------- |
| `step8_eval_raw_val_0522.json`                               | raw model 在 val pair 上的 Step8 评估。                  |
| `step8_eval_baseline_val_full_0522.json`                     | baseline model 完整 val 评估。                          |
| `step8_eval_peft_baseline_val_full_0522.json`                | PEFT baseline 完整 val 评估。                           |
| `step8_eval_peft_val_0522.json`                              | PEFT model val 评估。                                 |
| `step8_eval_val_full_0522.json`                              | masked RMisU 早期完整 val 评估。                          |
| `step8_eval_quantile75_val_full_0522.json`                   | quantile75 Step7 checkpoint 完整 val 评估。             |
| `step8_eval_quantile75_ce01_val_full_0522.json`              | quantile75 + CE 0.1 checkpoint 完整 val 评估。          |
| `step8_eval_smoke_val_max1_0522.json`                        | Step8 smoke test，只评估极少样本。                          |
| `step8_eval_vision_balanced_val_0522.json`                   | 视觉 balanced checkpoint val 评估。                     |
| `step8_eval_vision_full_val_0522.json`                       | 视觉 full checkpoint val 评估。                         |
| `step8_eval_vision_lossfix_vbeta002_lr5e6_val_0522.json`     | 视觉 lossfix + vbeta0.02 + lr5e-6 checkpoint val 评估。 |
| `step8_eval_vision_peftstart_lossfix_200steps_val_0522.json` | 当前较有意义的 PEFT 起点视觉版 200 steps checkpoint val 评估。    |
| `step8_eval_step7_v2_llmonly_050steps_0523_val.json`         | Step7 v2 LLM-only 50 steps val 评估。                 |
| `step8_eval_step7_v2_llmonly_100steps_0523_val.json`         | Step7 v2 LLM-only 100 steps val 评估。                |
| `step8_eval_step7_peft_grid_*_0523_val.json`                 | PEFT 起点短程网格 A-F 对应 Step8 val 评估结果。                 |


### 11.7 checkpoints

当前保留下来的 checkpoint：


| 目录                                                                 | 作用                                           |
| ------------------------------------------------------------------ | -------------------------------------------- |
| `checkpoints/masked_rmisu_vision_peftstart_lossfix_200steps_0522/` | 当前最值得保留的视觉版 PEFT 起点 masked RMisU checkpoint。 |
| `checkpoints/masked_rmisu_step7_full1epoch_ckpt_0521/`             | 语言侧 Step7 full 1 epoch checkpoint。           |
| `checkpoints/masked_rmisu_step7_quantile75_full1epoch_0522/`       | 使用 quantile75 路径集合的 Step7 checkpoint。        |
| `checkpoints/masked_rmisu_step7_quantile75_ce01_full1epoch_0522/`  | quantile75 + CE 0.1 的 Step7 checkpoint。      |


每个 checkpoint 目录通常包含：

- `model-*.safetensors`：保存后的模型权重 shard。
- `model.safetensors.index.json`：权重 shard 索引。
- `config.json`、`generation_config.json`：模型和生成配置。
- `preprocessor_config.json`、`video_preprocessor_config.json`：多模态预处理配置。
- `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`special_tokens_map.json`、`added_tokens.json`：tokenizer 文件。
- `chat_template.jinja`：chat prompt 模板。

### 11.8 model_caches


| 目录                                                                               | 作用                                 |
| -------------------------------------------------------------------------------- | ---------------------------------- |
| `model_caches/Qwen2.5-VL-3B-Instruct_clear_batch4_epochs1_img_resize224.pth/`    | 当前推荐 PEFT 起点，LoRA/adapter 形式，体积较小。 |
| `model_caches/Qwen2.5-VL-3B-Instruct_clear_batch2_epochs1_img_resize224.pth/`    | 另一个 CLEAR PEFT 起点，batch2 版本。       |
| `model_caches/Qwen2.5-VL-3B-Instruct_batch2_epochs1_img_resize224_finetune.pth/` | 旧的全模型 finetune 缓存，体积大，通常不作为当前推荐起点。 |


PEFT cache 目录通常包含：

- `adapter_config.json`：PEFT/LoRA adapter 配置。
- `adapter_model.safetensors`：PEFT/LoRA adapter 权重。
- `README.md`：adapter 保存说明。

旧全模型 cache 目录包含 `model-*.safetensors` 和模型配置，体积明显更大。

### 11.9 logs


| 文件/目录                                     | 作用                      |
| ----------------------------------------- | ----------------------- |
| `logs/qwen2vl_mllmu.log`                  | 原 MLLMU/Qwen2VL 实验日志。   |
| `logs/0519_151655/` 到 `logs/0520_183451/` | 原训练/评估 run 日志目录。        |
| `clf_forgetset_multi_preds_*.json`        | 多模态分类 forget set 预测。    |
| `clf_retainset_multi_preds_*.json`        | 多模态分类 retain set 预测。    |
| `gen_forgetset_multi_preds_*.json`        | 多模态生成 forget set 预测。    |
| `gen_retainset_multi_preds_*.json`        | 多模态生成 retain set 预测。    |
| `loss_0520_141446.json`                   | 原 run 的 loss 曲线/训练损失记录。 |


## 12. 当前空间占用

当前总占用约 `62G`，主要来自：


| 路径                                           | 大小       | 说明                 |
| -------------------------------------------- | -------- | ------------------ |
| `mip_workspace/outputs/checkpoints/`         | 约 `29G`  | 保留 checkpoint。     |
| `mip_workspace/llms/Qwen2.5-VL-3B-Instruct/` | 约 `15G`  | 本地基座模型。            |
| `mip_workspace/outputs/model_caches/`        | 约 `11G`  | PEFT 起点和旧全模型缓存。    |
| `mip_workspace/datasets/`                    | 约 `6.0G` | CLEAR / MLLMU 数据集。 |
| `mip_workspace/influential_paths/`           | 约 `2.7G` | Step1 路径分数缓存。      |
| `MIP-Editor/`                                | 约 `6.3M` | 代码、文档、metric、本地图。  |


## 13. 常用运行入口

进入环境：

```bash
cd /home/lucas/Desktop/CurrentReacher/MIP_fusion7/MIP-Editor
conda activate mip-eidtor
```

注意：环境名按当前项目历史命令是 `mip-eidtor`，拼写里 `eidtor` 不是 `editor`。

### 13.1 运行 Step 测试

```bash
python -m causal_mip.test_step2
python -m causal_mip.test_step3_data_pairs
python -m causal_mip.test_step4_interventions
python -m causal_mip.test_step5_causal_scores
python -m causal_mip.test_step6_classify_paths
python -m causal_mip.test_step7_masked_rmisu
python test_rmu_layer_resolution.py
```

### 13.2 Step2 导出候选路径

```bash
python main.py \
  --export_candidate_paths_only \
  --dataset clear \
  --forget_ratio 5 \
  --candidate_num_paths 50 \
  --candidate_per_layer_topk 8 \
  --candidate_cross_modal_paths 50 \
  --candidate_paths_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl
```

### 13.3 Step3 生成 causal pairs

```bash
python -m causal_mip.data_pairs.build_pairs \
  --dataset clear \
  --base_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/datasets/ \
  --forget_ratio 5 \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_train.jsonl \
  --val_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --val_ratio 0.1 \
  --seed 42
```

### 13.4 Step5 真实模型路径打分

语言侧示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --device cuda \
  --batch_size 1 \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl \
  --num_pairs 20 \
  --num_paths 50 \
  --path_modality text
```

阶段三 normalized Suf 示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --device cuda \
  --batch_size 1 \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_phase3_suf_norm.jsonl \
  --num_pairs 20 \
  --num_paths 50 \
  --path_modality text \
  --sufficiency_min_gap 0.05 \
  --use_normalized_sufficiency
```

视觉侧示例：

```bash
python -m causal_mip.causal_scores.build_scores \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --device cuda \
  --batch_size 1 \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_20x50_cuda_0522.jsonl \
  --num_pairs 20 \
  --num_paths 50 \
  --path_modality vision
```

### 13.5 Step6 路径分类

basic 示例：

```bash
python -m causal_mip.causal_scores.classify_paths \
  --scores_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl \
  --output_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v1 \
  --forget_quantile 0.75 \
  --retain_quantile 0.75
```

v2 示例：

```bash
python -m causal_mip.causal_scores.classify_paths \
  --scores_path \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/path_scores_real_text_20x50_cuda.jsonl \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_20x50_cuda_0522.jsonl \
    /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_real_vision_text_20x8_cuda_0522_v2.jsonl \
  --output_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v2_0523 \
  --classification_mode v2 \
  --v2_forget_quantiles text=0.75,vision=0.95,vision_text=0.85,default=0.8 \
  --v2_retain_quantiles text=0.75,vision=0.75,vision_text=0.75,default=0.75 \
  --v2_min_sign_consistency 0.6 \
  --v2_min_selectivity 1.0
```

阶段三用 `Suf_norm` 聚合示例：

```bash
python -m causal_mip.causal_scores.classify_paths \
  --scores_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/scores/path_scores_phase3_suf_norm.jsonl \
  --output_dir /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_phase3_suf_norm \
  --classification_mode weighted \
  --suf_field Suf_norm \
  --skip_invalid_sufficiency_gap \
  --v2_forget_stat median \
  --v2_retain_stat q75 \
  --weighted_tau 0.01 \
  --weighted_selectivity_target 2.0 \
  --weighted_retain_penalty 0.25
```

阶段三 group-level sufficiency 示例：

```bash
python -m causal_mip.causal_scores.group_sufficiency \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --llm_directory /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/ \
  --output_file_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/ \
  --device cuda \
  --batch_size 2 \
  --epochs 1 \
  --image_resize 224 \
  --pairs_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --candidate_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --selected_paths_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_weighted_hq8_phase2_0523/P_forget.jsonl \
  --num_pairs 5 \
  --sufficiency_min_gap 0.05 \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/group_sufficiency_hq8_phase3_5pairs_0523.jsonl
```

如果只做路径类型 smoke，可显式打开：

```text
--patchable_module_types all
```

默认不建议在 Step7 编辑中直接扩大到 attention/mm_projector，应先确认 Step5 的 clean-corrupt gap 有效。

### 13.6 Step7 masked RMisU 训练

PEFT 起点、视觉谨慎编辑示例：

```bash
python main.py \
  --dataset clear \
  --model Qwen2.5-VL-3B-Instruct \
  --device cuda \
  --batch_size 1 \
  --epochs 1 \
  --unlearning our \
  --use_masked_rmisu \
  --masked_rmisu_candidate_paths /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/P_cand.jsonl \
  --masked_rmisu_p_forget /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v2_0523/P_forget.jsonl \
  --masked_rmisu_p_shared /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v2_0523/P_shared.jsonl \
  --masked_rmisu_p_retain /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/paths/step6_v2_0523/P_retain.jsonl \
  --masked_rmisu_editable_module_kinds llm \
  --masked_rmisu_llm_beta 0.3 \
  --masked_rmisu_vision_beta 0.0 \
  --masked_rmisu_forget_name_ce_alpha 0.3 \
  --masked_rmisu_retain_kl_alpha 2.0 \
  --masked_rmisu_max_steps 100 \
  --masked_rmisu_output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/masked_rmisu_step7_v2_llmonly_100steps_0523.json
```

### 13.7 Step8 最终评估

raw model：

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/llms/Qwen2.5-VL-3B-Instruct \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_raw_val_new.json \
  --device cuda \
  --max_per_set 20
```

完整模型 checkpoint：

```bash
python -m causal_mip.evaluation.step8_final_eval \
  --model_path /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/checkpoints/masked_rmisu_vision_peftstart_lossfix_200steps_0522 \
  --pair_jsonl /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/causal_pairs_val.jsonl \
  --output /home/lucas/Desktop/CurrentReacher/MIP_fusion7/mip_workspace/outputs/step8_eval_checkpoint_val_new.json \
  --device cuda \
  --max_per_set 20
```

PEFT adapter checkpoint 评估时才使用 `--peft_checkpoint`，并把 `--model_path` 指向基座模型目录。



