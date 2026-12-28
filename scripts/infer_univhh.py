#!.venv/bin/python
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataclasses import dataclass, field
from functools import partial
from typing import List, Optional

import torch
from safetensors.torch import load_file
from transformers import HfArgumentParser, Trainer, TrainingArguments

from utils import (
    TASK_NAME_TO_ID,
    DEFAULT_TASKS,
    creat_tokenizer,
    fix_seed,
    load_and_standardize_all,
)
from models import UnifiedModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_univhh import (  # noqa: E402
    DataCollator,
    build_prediction_df,
    compute_metrics,
)


@dataclass
class Arguments:
    ckpt_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory with model.safetensors"},
    )
    palm_type: str = field(default="AntiBERTa2-CSSP")
    seed: int = field(default=345)
    data_root: str = field(default="clean/vhhhold_locked/data")
    antigen_embedding_path: str = field(
        default="clean/vhhhold_locked/data/NBbench-antigen-embeddings.pt",
    )
    output_dir: Optional[str] = field(default=None)
    per_device_eval_batch_size: int = field(default=64)
    datasets: Optional[List[str]] = field(
        default_factory=lambda: list(DEFAULT_TASKS),
        metadata={"nargs": "+"},
    )


def main():
    parser = HfArgumentParser(Arguments)
    (args,) = parser.parse_args_into_dataclasses()
    fix_seed(args.seed)

    project = os.environ.get("SWANLAB_PROJECT") or "univhh-sqrt-bs128-locked"
    run = f"{args.palm_type}_{args.seed}"
    ckpt_dir = Path(args.ckpt_dir or f"outputs_2/main/{project}/{run}_rerun/best_model")
    args.output_dir = args.output_dir or f"outputs/infer_{run}"
    weights = ckpt_dir / "model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"missing {weights}")

    tokenizer = creat_tokenizer(args.palm_type)
    tokenized_datasets = load_and_standardize_all(
        palm_type=args.palm_type,
        names=args.datasets,
        batch_size=256,
        num_proc=8,
        antigen_embedding_path=args.antigen_embedding_path,
        seed=args.seed,
        data_root=args.data_root,
        test_only=True,
    )
    tokenized_datasets.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "antigen_embeddings", "task_ids", "labels"],
    )
    if "train" in tokenized_datasets:
        tokenized_datasets.pop("train")
    test_sets = {}
    for split_name, subset in tokenized_datasets.items():
        if "test" in split_name:
            task_name = (
                split_name[: -len("_test")] if split_name.endswith("_test") else split_name
            )
            test_sets[task_name] = subset

    model = UnifiedModel(
        palm_type=args.palm_type,
        tokenizer=tokenizer,
        use_lora=True,
        use_task_emb=True,
        ag_pre=True,
        use_dora=True,
    )
    model.load_state_dict(load_file(str(weights)))
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            fp16=torch.cuda.is_available(),
            include_for_metrics=["inputs"],
            report_to=[],
            seed=args.seed,
            data_seed=args.seed,
        ),
        data_collator=DataCollator(tokenizer),
        compute_metrics=partial(compute_metrics, tokenizer=tokenizer),
    )

    for dataset_name, subset in test_sets.items():
        safe_label = dataset_name.replace("/", "_")
        predictions = trainer.predict(
            subset, metric_key_prefix=f"test_task_{safe_label}"
        )
        trainer.save_metrics(f"test_{safe_label}", predictions.metrics)
        pred_df = build_prediction_df(predictions, tokenizer, dataset_name, subset)
        pred_df.to_csv(
            os.path.join(args.output_dir, f"predictions_{safe_label}.csv"),
            index=False,
        )
        print(f"{safe_label}: {predictions.metrics}")


if __name__ == "__main__":
    main()
