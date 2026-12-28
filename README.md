# UniVHH

本仓库展示 UniVHH 的训练与推理流程。请先训练模型，仓库不附带权重。

## 环境与数据

在仓库根目录执行命令，使用已安装 `requirements.txt` 依赖的 Python 环境。脚本依次查找 `.venv/bin/python` 和 `../.venv/bin/python`，也可通过 `PY` 指定解释器。

运行前请准备以下资源。

- 脚本离线运行所需的 Hugging Face 模型和分词器缓存。
- 位于 `clean/vhhhold_locked/data/<task>_<backbone>_pre/` 的预处理数据。

每个数据集为 Hugging Face `DatasetDict`，包含 `train`、`validation` 和 `test`，推理只需 `test`。必需字段为 `input_ids`、`attention_mask`、`antigen_embeddings`、`task_ids` 和 `labels`。

若从清洗后的 CSV 开始，请将文件放到 `clean/vhhhold_locked/<task>/{train,val,test}.csv`，准备 `data/NBbench-antigen-embeddings.pt`，然后执行

```bash
bash run_preprocess.sh
```

### CSV 字段

| 任务 | 序列 | 标签 |
| --- | --- | --- |
| CDRInfilling, nanobody_type, polyreaction, VRClassification, thermo-tm | `seq` | `label` |
| vhh_affinity-score | `seq` | `score` |
| hIL6, Paratope, SARS-CoV-2 | `VHH_sequence` | `label` |

抗原相关任务还需提供与向量字典键一致的 `Ag_label`。预处理前请完成数据清洗、数据集划分和 Paratope 抗原编号分配。

## 训练

```bash
bash run_train.sh
```

默认使用 8 张 GPU，在 AntiBERTa2-CSSP、ESM-2-650M 和 ProtBert 上分别运行种子 234、345、456。可通过 `NPROC_PER_NODE` 调整设备数。

```bash
NPROC_PER_NODE=1 bash run_train.sh
```

模型和预测保存在 `outputs_2/main/<SWANLAB_PROJECT>/<backbone>_<seed>_rerun/`，项目名默认为 `univhh-sqrt-bs128-locked`。

## 推理

训练完成后，默认依次使用 AntiBERTa2-CSSP、ESM-2-650M 和 ProtBert 在 seed 345 下保存的 `best_model`。若训练时设置了 `SWANLAB_PROJECT`，推理时请使用相同的值。

```bash
bash run_infer.sh
```

可用 `SEED=234 bash run_infer.sh` 或 `SEED=456 bash run_infer.sh` 切换训练种子。

每个模型的指标 `test_<task>_results.json` 和预测 `predictions_<task>.csv` 保存在 `outputs/infer_<backbone>_<seed>/`。

### 可选的 CDR 指标计算

```bash
../.venv/bin/python scripts/compute_cdr_metrics.py outputs/infer_AntiBERTa2-CSSP_345
```

## 目录

- `src/` 包含模型、数据加载与指标计算代码。
- `scripts/` 包含预处理、训练、推理和 CDR 评估脚本。
