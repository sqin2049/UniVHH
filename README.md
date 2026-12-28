# UniVHH

This repository demonstrates how to train UniVHH on nine tasks and run inference with AntiBERTa2-CSSP, ESM-2-650M, and ProtBert. Train the models first to generate the checkpoints used for inference. The repository does not include trained weights.

## Environment

Run all commands from the repository root. Use a Python environment with the dependencies listed in `requirements.txt`. The shell scripts look for `.venv/bin/python` and then `../.venv/bin/python`. Set `PY` to use a different interpreter.

The scripts run offline. Cache the Hugging Face models and tokenizers for all three backbones before running them.

## Data preparation

If you already have preprocessed data, place each Hugging Face `DatasetDict` in `clean/vhhhold_locked/data/<task>_<backbone>_pre/`. Training requires `train`, `validation`, and `test` splits. Inference requires only `test`. Each split must contain `input_ids`, `attention_mask`, `antigen_embeddings`, `task_ids`, and `labels`.

### Starting from cleaned CSV files

Complete data cleaning, split assignment, and Paratope antigen ID assignment before preprocessing. Place each task's files at `clean/vhhhold_locked/<task>/{train,val,test}.csv` and provide the antigen embedding dictionary at `data/NBbench-antigen-embeddings.pt`.

| Tasks | Sequence column | Label column |
| --- | --- | --- |
| CDRInfilling, nanobody_type, polyreaction, VRClassification, thermo-tm | `seq` | `label` |
| vhh_affinity-score | `seq` | `score` |
| hIL6, Paratope, SARS-CoV-2 | `VHH_sequence` | `label` |

For hIL6, Paratope, and SARS-CoV-2, include an `Ag_label` column whose values match the keys in the antigen embedding dictionary.

Run preprocessing for all three backbones.

```bash
bash run_preprocess.sh
```

## Training

The training script runs each backbone with seeds 234, 345, and 456 using eight GPUs by default.

```bash
bash run_train.sh
```

Set `NPROC_PER_NODE` to change the number of GPUs. For example, to train on one GPU, run

```bash
NPROC_PER_NODE=1 bash run_train.sh
```

The script saves models and predictions to `outputs_2/main/<SWANLAB_PROJECT>/<backbone>_<seed>_rerun/`. The default project name is `univhh-sqrt-bs128-locked`.

## Inference

By default, the inference script loads the `best_model` directory from the seed 345 training run for each of the three backbones in turn. If you set `SWANLAB_PROJECT` during training, use the same value for inference.

```bash
bash run_infer.sh
```

To select another training seed, run `SEED=234 bash run_infer.sh` or `SEED=456 bash run_infer.sh`.

For each model, the script writes metrics to `test_<task>_results.json` and predictions to `predictions_<task>.csv` under `outputs/infer_<backbone>_<seed>/`.

### Optional CDR evaluation

The following example computes CDR metrics for AntiBERTa2-CSSP with seed 345. Adjust the Python path to match your environment.

```bash
../.venv/bin/python scripts/compute_cdr_metrics.py outputs/infer_AntiBERTa2-CSSP_345
```

## Repository layout

- `src/` contains the model, data loaders, and metrics.
- `scripts/` contains the preprocessing, training, inference, and CDR evaluation scripts.
