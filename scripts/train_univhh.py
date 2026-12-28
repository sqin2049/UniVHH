#!.venv/bin/python
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datetime import datetime
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import torch
from transformers import (
    EarlyStoppingCallback,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)
from datasets import concatenate_datasets

from utils import (
    creat_tokenizer,
    TASK_TOKENS,
    TASK_CONFIG_BY_ID,
    TASK_NAME_TO_ID,
    DEFAULT_TASKS,
    TASK_CONFIG_BY_NAME,
    load_and_standardize_all,
    fix_seed,
)
from metrics import (
    _compute_binary_metrics,
    _compute_multiclass_metrics,
    _compute_regression_metrics,
    _softmax_last_dim,
    _sigmoid,
)
from models import UnifiedModel


@dataclass
class Arguments:
    datasets: Optional[List[str]] = field(
        default_factory=lambda: list(DEFAULT_TASKS), metadata={"nargs": "+"}
    )
    palm_type: str = field(default="AntiBERTa2-CSSP", metadata={"help": "Type of PaLM model."})
    use_lora: bool = field(default=True)
    use_task_emb: bool = field(default=True)
    ag_pre: bool = field(default=True)
    output_dir: str = field(
        default="./tmp", metadata={"help": "Save directory path (default: ./saved)."}
    )
    num_train_epochs: int = field(
        default=50, metadata={"help": "Maximum training epochs."}
    )
    per_device_train_batch_size: int = field(
        default=128, metadata={"help": "Training batch size per device."}
    )
    per_device_eval_batch_size: int = field(
        default=128, metadata={"help": "Eval batch size per device."}
    )
    seed: int = field(default=123, metadata={"help": "Random seed (default: 123)."})
    antigen_embedding_path: str = field(
        default="clean/vhhhold_locked/data/NBbench-antigen-embeddings.pt",
    )
    data_root: str = field(default="clean/vhhhold_locked/data")
    learning_rate: float = field(
        default=1e-4, metadata={"help": "Learning rate (default: 1e-4)."}
    )
    early_stopping_patience: int = field(
        default=10,
        metadata={
            "help": "Early stopping patience in eval epochs; 0 disables early stopping."
        },
    )
    # eval delay
    eval_delay: int = field(
        default=0, metadata={"help": "Number of epochs to delay before first eval."}
    )
    use_dora: bool = field(
        default=True, metadata={"help": "Whether to use DORA model."}
    )


def _extract_task_ids(eval_pred, tokenizer) -> Optional[np.ndarray]:
    """Recover per-sample task_id from eval inputs."""
    id_to_token = {v: k for k, v in tokenizer.get_vocab().items()}
    token_to_taskid = {v: k for k, v in TASK_TOKENS.items()}
    id_to_taskid = {}
    for id_, token_ in id_to_token.items():
        if token_ in token_to_taskid:
            id_to_taskid[id_] = token_to_taskid[token_]
    task_tokens = eval_pred.inputs[:, 1].tolist()  # 假设 task token 在第2个位置
    task_ids = [id_to_taskid[t] for t in task_tokens]
    return np.asarray(task_ids)


def _get_out_dim(cfg, tokenizer) -> int:
    """Determine usable output dimension for a task configuration."""
    if cfg.problem_type == "mlm":
        return len(tokenizer)
    if cfg.problem_type in {"binary", "regression"}:
        return 1
    if cfg.num_labels is None:
        raise ValueError(f"Task {cfg.name} needs num_labels for classification.")
    return cfg.num_labels


def compute_metrics(eval_pred, tokenizer):
    """Task-aware metric computation that works for all registered tasks."""
    logits = np.asarray(eval_pred.predictions)
    labels = np.asarray(eval_pred.label_ids)
    task_ids = _extract_task_ids(eval_pred, tokenizer)

    metrics: Dict[str, float] = {}
    task_early_scores = []  # 改为列表，存储每个任务的分数

    for task_id in np.unique(task_ids):
        cfg = TASK_CONFIG_BY_ID[int(task_id)]
        idxs = np.where(task_ids == task_id)[0]
        labels_group = labels[idxs]
        logits_group = logits[idxs]
        out_dim = _get_out_dim(cfg, tokenizer)

        if cfg.head_type == "token":
            labels_flat = labels_group.reshape(-1)
            mask = labels_flat != -100
            if not mask.any():
                raise ValueError(f"No valid labels for task {cfg.name}.")
            target = labels_flat[mask]
            if cfg.problem_type == "binary":
                logits_group = logits_group[:, :, 0].reshape(-1)[mask]
                probs = _sigmoid(logits_group)
                group_metrics = _compute_binary_metrics(
                    target.astype(int), probs,
                    f1_average="macro" if cfg.name == "Paratope" else "binary",
                )

                group_metrics["early_stop_metric"] = group_metrics.get("f1", 0.0)
            elif cfg.problem_type in {"multiclass", "mlm"}:
                # B L C
                logits_group = logits_group[:, :, :out_dim].reshape(-1, out_dim)[mask]
                probs = _softmax_last_dim(logits_group)
                group_metrics = _compute_multiclass_metrics(target.astype(int), probs)

                group_metrics["early_stop_metric"] = group_metrics.get("f1", 0.0)
            else:
                raise ValueError(
                    f"Unsupported token-level problem type: {cfg.problem_type}"
                )
        else:
            if cfg.problem_type == "binary":
                target = labels_group[:, 0]  # B
                logits_group = logits_group[:, 0, 0]  # B
                probs = _sigmoid(logits_group)
                group_metrics = _compute_binary_metrics(target.astype(int), probs)
                group_metrics["early_stop_metric"] = group_metrics.get("f1", 0.0)
            elif cfg.problem_type == "multiclass":
                target = labels_group[:, 0]  # B
                logits_group = logits_group[:, 0, :out_dim]  # B C
                probs = _softmax_last_dim(logits_group)
                group_metrics = _compute_multiclass_metrics(target.astype(int), probs)
                group_metrics["early_stop_metric"] = group_metrics.get("f1", 0.0)
            elif cfg.problem_type == "regression":
                target = labels_group[:, 0]  # B
                logits_group = logits_group[:, 0, 0]  # B
                group_metrics = _compute_regression_metrics(
                    target.astype(float), logits_group.astype(float)
                )
                group_metrics["early_stop_metric"] = group_metrics.get("spearman", 0.0)

            else:
                raise ValueError(
                    f"Unsupported sequence-level problem type: {cfg.problem_type}"
                )

        for k, v in group_metrics.items():
            metrics[f"{cfg.name}_{k}"] = v
        # 每个任务贡献一个分数，不加权
        task_early_scores.append(group_metrics.get("early_stop_metric", 0.0))

    metrics["early_stop_metric"] = np.mean(task_early_scores)

    return metrics


def build_prediction_df(eval_pred, tokenizer, dataset_name, dataset) -> pd.DataFrame:
    """Materialize per-sample predictions in the same shape used by compute_metrics."""
    if not dataset_name:
        raise ValueError("dataset_name is required to resolve task config.")
    cfg = TASK_CONFIG_BY_NAME[dataset_name]
    logits = np.asarray(eval_pred.predictions)
    labels = np.asarray(eval_pred.label_ids)
    out_dim = _get_out_dim(cfg, tokenizer)

    input_ids_list = dataset["input_ids"]

    def _to_list(x):
        if torch.is_tensor(x):
            return x.tolist()
        return list(x)

    def _to_tokens(ids):
        return tokenizer.convert_ids_to_tokens(ids)

    rows: List[Dict[str, Union[str, float, int]]] = []

    if cfg.head_type == "token":
        labels = labels.astype(int)
        if labels.ndim != 2:
            raise ValueError("token-level labels must be 2D (B, L).")
        logits = logits.reshape(labels.shape[0], labels.shape[1], -1)
        mask = labels != -100

        if cfg.problem_type == "binary":
            probs = _sigmoid(logits[:, :, 0])
            preds = (probs >= 0.5).astype(int)
        elif cfg.problem_type in {"multiclass", "mlm"}:
            probs = _softmax_last_dim(logits[:, :, :out_dim])
            preds = probs.argmax(axis=-1)
        else:
            raise ValueError(
                f"Unsupported token-level problem type: {cfg.problem_type}"
            )

        for i in range(labels.shape[0]):
            mask_arr = mask[i]
            mask_list = mask_arr.tolist()
            ids = _to_list(input_ids_list[i])
            ids = [t for t, m in zip(ids, mask_list) if m]
            tokens = _to_tokens(ids)
            row = {
                "input_tokens": "".join(tokens),
                "pred_seq": "".join(map(str, preds[i][mask_arr].tolist())),
                "labels_seq": "".join(map(str, labels[i][mask_arr].tolist())),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    # sequence-level heads mirror compute_metrics logic
    target = labels[:, 0]
    logits = logits[:, 0]
    if cfg.problem_type == "binary":
        logits_ = logits[:, 0]
        probs = _sigmoid(logits_)
        preds = (probs >= 0.5).astype(int)
    elif cfg.problem_type in {"multiclass", "mlm"}:
        logits_ = logits[:, :out_dim]
        probs = _softmax_last_dim(logits_)
        preds = probs.argmax(axis=-1)
    elif cfg.problem_type == "regression":
        preds = logits[:, 0].astype(float)
    else:
        raise ValueError(f"Unsupported sequence-level problem type: {cfg.problem_type}")

    for i in range(len(input_ids_list)):
        ids = _to_list(input_ids_list[i])
        tokens = _to_tokens(ids)
        row: Dict[str, Union[str, float, int]] = {"input_tokens": " ".join(tokens)}
        if cfg.problem_type == "regression":
            row["pred"] = preds[i]
            row["labels"] = target[i]
        else:
            row["pred"] = preds[i]
            row["labels"] = int(target[i])
            if cfg.problem_type == "binary":
                row["prob_1"] = probs[i]
            else:
                for k in range(out_dim):
                    row[f"prob_{k}"] = probs[i, k]
        rows.append({k: str(v) for k, v in row.items()})

    return pd.DataFrame(rows)


def build_datasets(args):
    dataset_names = args.datasets if args.datasets else list(DEFAULT_TASKS)
    for name in dataset_names:
        if name not in TASK_NAME_TO_ID:
            raise ValueError(
                f"Dataset '{name}' is not registered in TASK_NAME_TO_ID. "
                "Add a task token before enabling training."
            )

    tokenizer = creat_tokenizer(args.palm_type)
    tokenized_datasets = load_and_standardize_all(
        palm_type=args.palm_type,
        names=dataset_names,
        batch_size=256,
        num_proc=256,
        antigen_embedding_path=args.antigen_embedding_path,
        seed=args.seed,
        data_root=args.data_root,
    )
    return tokenized_datasets, tokenizer


class DataCollator:
    """Pad model inputs and preserve floating-point regression labels."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        token_features = [
            {key: feature[key] for key in ("input_ids", "attention_mask")}
            for feature in features
        ]
        batch = self.tokenizer.pad(token_features, padding=True, return_tensors="pt")
        batch["task_ids"] = torch.as_tensor(
            [feature["task_ids"] for feature in features], dtype=torch.long
        )
        batch["antigen_embeddings"] = torch.stack([
            torch.as_tensor(feature["antigen_embeddings"], dtype=torch.float32)
            for feature in features
        ])
        length = batch["input_ids"].shape[1]
        labels = torch.full((len(features), length), -100.0, dtype=torch.float32)
        for index, feature in enumerate(features):
            values = torch.as_tensor(feature["labels"], dtype=torch.float32)
            start = 0 if self.tokenizer.padding_side == "right" else length - len(values)
            labels[index, start:start + len(values)] = values
        batch["labels"] = labels
        return batch


def main(args):
    args.use_task_emb = True
    args.ag_pre = True

    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    print(f"[Rank {local_rank}] Using device: {device}")

    timestamp = datetime.now().strftime(r"%Y%m%d_%H%M%S")
    tokenized_datasets, tokenizer = build_datasets(args)

    columns = [
        "input_ids",
        "attention_mask",
        "antigen_embeddings",
        "task_ids",
        "labels",
    ]

    tokenized_datasets.set_format(type="torch", columns=columns)

    model = UnifiedModel(
        palm_type=args.palm_type,
        tokenizer=tokenizer,
        use_lora=args.use_lora,
        use_task_emb=args.use_task_emb,
        ag_pre=args.ag_pre,
        use_dora=args.use_dora,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        seed=args.seed,
        data_seed=args.seed,
        fp16=True if torch.cuda.is_available() else False,
        eval_strategy="epoch",
        eval_delay=args.eval_delay,
        logging_strategy="epoch",
        logging_dir=os.path.join(args.output_dir, "logs", timestamp),
        save_strategy="epoch",
        lr_scheduler_type="linear",
        warmup_ratio=0.05,
        include_for_metrics=["inputs"],
        report_to="swanlab",
        run_name=args.output_dir.split("/")[-1],
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,
        load_best_model_at_end=True,
        metric_for_best_model="early_stop_metric",
        greater_is_better=True,
        save_total_limit=15,
        ddp_find_unused_parameters=True,
    )

    train_set = tokenized_datasets.pop("train")
    print(f"train set size: {len(train_set)}")

    validation_sets, test_sets = {}, {}
    for split_name, subset in tokenized_datasets.items():
        if "validation" in split_name:
            split_name = (
                split_name[: -len("_validation")]
                if split_name.endswith("_validation")
                else split_name
            )
            validation_sets[split_name] = subset
            print(f"validation set size for {split_name}: {len(subset)}")
        elif "test" in split_name:
            task_name = (
                split_name[: -len("_test")]
                if split_name.endswith("_test")
                else split_name
            )
            test_sets[task_name] = subset
            print(f"test set size for {task_name}: {len(subset)}")
        else:
            raise ValueError(f"Unrecognized split name: {split_name}")

    validation_set = concatenate_datasets(list(validation_sets.values()))
    # test_set = concatenate_datasets(list(test_sets.values()))
    print(f"Combined validation set size: {len(validation_set)}")

    earlystop = (
        EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        if args.early_stopping_patience > 0
        else None
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=DataCollator(tokenizer),
        train_dataset=train_set,
        eval_dataset=validation_set,
        compute_metrics=partial(compute_metrics, tokenizer=tokenizer),
        callbacks=[earlystop] if earlystop is not None else None,
    )
    trainer.train()

    def _evaluate_and_dump(dataset_name, subset):
        safe_label = dataset_name.replace("/", "_")
        predictions = trainer.predict(
            subset, metric_key_prefix=f"test_task_{safe_label}"
        )
        test_result = predictions.metrics
        print(f"{safe_label} test results: {test_result}")
        trainer.save_metrics(f"test_{safe_label}", test_result)

        if trainer.is_world_process_zero():
            pred_df = build_prediction_df(predictions, tokenizer, dataset_name, subset)
            pred_df.to_csv(f"{args.output_dir}/predictions_{safe_label}.csv", index=False)
            print(f"Saved predictions to {args.output_dir}/predictions_{safe_label}.csv")


    for dataset_name, subset in test_sets.items():
        _evaluate_and_dump(dataset_name, subset)
    # save trainer state
    trainer.save_model(os.path.join(args.output_dir, "best_model"))


def cli():
    parser = HfArgumentParser(Arguments)
    (args,) = parser.parse_args_into_dataclasses()
    fix_seed(args.seed)
    print(f"Arguments: {args}")
    main(args)


if __name__ == "__main__":
    cli()
