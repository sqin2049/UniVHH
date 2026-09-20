#!/usr/bin/env python3
"""Tokenize cleaned CSV splits with preassigned antigen IDs."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

from datasets import DatasetDict, Features, Value, load_dataset, load_from_disk


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from utils import (  # noqa: E402
    DATASET_LABEL_COLUMN,
    DATASET_SEQUENCE_COLUMN,
    NUM_PROC_DEFAULT,
    DEFAULT_TASKS,
    _attach_antigen_embeddings,
    _preprocess_dataset,
    creat_tokenizer,
)


SPLIT_FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}


def load_clean_csvs(task: str, clean_root: Path) -> DatasetDict:
    # 直接读取 clean CSV；不读取旧 data/*_pre 缓存，避免混入旧 split。
    data_files = {
        split: str(clean_root / task / filename)
        for split, filename in SPLIT_FILES.items()
    }
    with open(data_files["train"], newline="") as source:
        columns = next(csv.reader(source))
    features = Features({column: Value("string") for column in columns})
    return load_dataset("csv", data_files=data_files, features=features)


def standardize(task: str, dataset: DatasetDict) -> DatasetDict:
    # 所有任务最终只保留统一数据接口，后续模型不再依赖原始 CSV 列名。
    sequence_column = DATASET_SEQUENCE_COLUMN[task]
    label_column = DATASET_LABEL_COLUMN[task]
    from utils import TASK_NAME_TO_ID  # imported after repo path setup

    task_id = TASK_NAME_TO_ID[task]

    def convert(batch):
        size = len(batch[sequence_column])
        return {
            "VHH_sequence": batch[sequence_column],
            "task_ids": [task_id] * size,
            "labels": batch[label_column],
            "Ag_label": [
                "" if value is None else str(value).strip()
                for value in batch.get("Ag_label", [""] * size)
            ],
        }

    dataset = dataset.map(convert, batched=True, desc=f"Standardizing {task}")
    for split in dataset:
        dataset[split] = dataset[split].select_columns(
            ["VHH_sequence", "task_ids", "labels", "Ag_label"]
        )
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-root", type=Path, default=Path("clean"))
    parser.add_argument("--output-root", type=Path, default=Path("clean/data"))
    parser.add_argument("--antigen-embeddings", type=Path, default=Path("data/NBbench-antigen-embeddings.pt"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(DEFAULT_TASKS),
        default=list(DEFAULT_TASKS),
        help="要处理的任务列表；默认使用 UniVHH 的 9 个任务",
    )
    parser.add_argument("--num-proc", type=int, default=min(NUM_PROC_DEFAULT, 32))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--palm-type", type=str, default="VHHBERT")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate_copy = output_root / "NBbench-antigen-embeddings.pt"
    if not aggregate_copy.exists():
        # 每个 protocol 保存一份 embedding 字典，保证数据目录可独立复现。
        shutil.copy2(args.antigen_embeddings, aggregate_copy)

    tokenizer = creat_tokenizer(args.palm_type)

    for task in args.tasks:
        attach_path = output_root / f"{task}_attach_ag_embeds"
        pre_path = output_root / f"{task}_{args.palm_type}_pre"
        if pre_path.exists():
            print(f"skip {task} {args.palm_type}: {pre_path.name} exists")
            continue

        if attach_path.exists():
            attached = load_from_disk(attach_path)
        else:
            dataset = load_clean_csvs(task, args.clean_root)
            standardized = standardize(task, dataset)
            attached = _attach_antigen_embeddings(
                standardized, str(aggregate_copy), num_proc=args.num_proc
            )
            attached.save_to_disk(attach_path)

        tokenized = _preprocess_dataset(
            attached, tokenizer=tokenizer, batch_size=args.batch_size
        )
        tokenized.save_to_disk(pre_path)
        sizes = {split: len(tokenized[split]) for split in tokenized}
        print(f"Saved {task} {args.palm_type}: {sizes}")


if __name__ == "__main__":
    main()
