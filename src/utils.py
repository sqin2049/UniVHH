#!.venv/bin/python
import os
import math
import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
from torch import Tensor
import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn
import transformers
from datasets import (
    DatasetDict,
    Value,
    concatenate_datasets,
    interleave_datasets,
    load_dataset,
    load_from_disk,
)
from transformers import (
    AutoModel,
    AutoTokenizer,
    BertModel,
    BertTokenizer,
    BertTokenizerFast,
    RobertaConfig,
    RobertaModel,
    RoFormerModel,
    RoFormerTokenizer,
    set_seed,
)


MAX_LENGTH = 185
ANTIGEN_TOKEN = "[ANTIGEN]"
VHH_TOKEN_START_INDEX = 3  # [CLS], task_token, [ANTIGEN], then VHH
NUM_PROC_DEFAULT = 128

DATASET_SEQUENCE_COLUMN = {
    "CDRInfilling": "seq",
    "nanobody_type": "seq",
    "polyreaction": "seq",
    "vhh_affinity-score": "seq",
    "VRClassification": "seq",
    "hIL6": "VHH_sequence",
    "Paratope": "VHH_sequence",
    "SARS-CoV-2": "VHH_sequence",
    "vhh_affinity-seq": "seq",
    "thermo-tm": "seq",
    "thermo-seq": "seq",
}

TOKEN_LABEL_TASKS = {"CDRInfilling", "VRClassification", "Paratope"}
ANTIGEN_TASKS = {"hIL6", "Paratope", "SARS-CoV-2"}
DATASET_LABEL_COLUMN = {
    "CDRInfilling": "label",
    "nanobody_type": "label",
    "polyreaction": "label",
    "vhh_affinity-score": "score",
    "VRClassification": "label",
    "hIL6": "label",
    "Paratope": "label",
    "SARS-CoV-2": "label",
    "vhh_affinity-seq": "score",
    "thermo-tm": "label",
    "thermo-seq": "label",
}


# ---------------- 任务配置 ----------------


@dataclass(frozen=True)
class TaskHeadConfig:
    name: str
    task_id: int
    head_type: str  # "sequence" or "token"
    problem_type: str  # "binary" | "multiclass" | "regression" | "mlm"
    num_labels: Optional[int] = None
    requires_antigen: bool = False
    loss_weight: Optional[float] = 1.0


TASK_HEAD_CONFIGS: List[TaskHeadConfig] = [
    TaskHeadConfig("CDRInfilling", 0, "token", "mlm"),
    TaskHeadConfig("nanobody_type", 1, "sequence", "multiclass", 5),
    TaskHeadConfig("polyreaction", 2, "sequence", "binary", 1),
    TaskHeadConfig("vhh_affinity-score", 3, "sequence", "regression", 1),
    TaskHeadConfig("VRClassification", 4, "token", "multiclass", 4),
    TaskHeadConfig("hIL6", 5, "sequence", "binary", 1, True),
    TaskHeadConfig("Paratope", 6, "token", "binary", 1, True),
    TaskHeadConfig("SARS-CoV-2", 7, "sequence", "binary", 1, True),
    TaskHeadConfig("thermo-tm", 8, "sequence", "regression", 1),
    TaskHeadConfig("vhh_affinity-seq", 9, "sequence", "regression", 1),
    TaskHeadConfig("thermo-seq", 10, "sequence", "regression", 1),
]

DEFAULT_TASKS = tuple(c.name for c in TASK_HEAD_CONFIGS[:9])

TASK_CONFIG_BY_ID: Dict[int, TaskHeadConfig] = {c.task_id: c for c in TASK_HEAD_CONFIGS}
TASK_CONFIG_BY_NAME: Dict[str, TaskHeadConfig] = {c.name: c for c in TASK_HEAD_CONFIGS}
TASK_NAME_TO_ID: Dict[str, int] = {c.name: c.task_id for c in TASK_HEAD_CONFIGS}


TASK_TOKENS: Dict[int, str] = {
    0: "[CDRInfilling]",
    1: "[nanobody_type]",
    2: "[polyreaction]",
    3: "[vhh_affinity-score]",
    4: "[VRClassification]",
    5: "[hIL6]",
    6: "[Paratope]",
    7: "[SARS-CoV-2]",
    8: "[thermo-tm]",
    9: "[vhh_affinity-seq]",
    10: "[thermo-seq]",
}
SPECIAL_TOKENS = list(TASK_TOKENS.values()) + [ANTIGEN_TOKEN]


# ---------------- 数据集加载 / 标准化 ----------------
def _attach_antigen_embeddings(
    tokenized_datasets: DatasetDict,
    path: Optional[str],
    num_proc: int = NUM_PROC_DEFAULT,
):
    """Attach precomputed antigen embeddings to each example."""
    if not path:
        return tokenized_datasets

    embeddings_dict = torch.load(path, weights_only=False, map_location="cpu")
    example_vec = next(iter(embeddings_dict.values()))
    zero_antigen = torch.zeros_like(example_vec)

    def _lookup(batch):
        antigens = []
        task_id = batch["task_ids"]
        if task_id is None:
            raise KeyError("task_ids is required to attach antigen embeddings.")

        labels = batch.get("Ag_label", [""] * len(task_id))
        for label, task_id_ in zip(labels, task_id):
            cfg = TASK_CONFIG_BY_ID[int(task_id_)]
            if cfg.requires_antigen:
                if label not in embeddings_dict:
                    raise KeyError(
                        f"Ag_label '{label}' not found for antigen task {cfg.name}."
                    )
                antigens.append(embeddings_dict[label])
            else:
                antigens.append(zero_antigen)
        return {"antigen_embeddings": antigens}

    tokenized_datasets = tokenized_datasets.map(
        _lookup,
        batched=True,
        batch_size=1024,
        num_proc=num_proc,
        desc="Attaching antigen embeddings",
    )
    for split in list(tokenized_datasets.keys()):
        if "Ag_label" in tokenized_datasets[split].column_names:
            tokenized_datasets[split] = tokenized_datasets[split].remove_columns(
                ["Ag_label"]
            )
    return tokenized_datasets


def _make_token_class_labels(
    sequence: str,
    label_seq: str,
    input_ids: List[int],
) -> List[float]:
    """逐残基标签对齐到 token（假设 1 residue = 1 token），非 VHH 区域 = -100。"""
    label_seq = [float(x) for x in label_seq]

    if len(label_seq) != len(sequence):
        raise ValueError(
            f"Token label length mismatch: {len(label_seq)} vs sequence length {len(sequence)}."
        )

    start = VHH_TOKEN_START_INDEX
    end = start + len(sequence)
    if end > len(input_ids):
        raise ValueError("Tokenized VHH sequence is shorter than raw sequence.")

    labels = [-100.0] * len(input_ids)
    labels[start:end] = label_seq
    return labels


def _make_seq_class_labels(input_ids: List[int], raw_label: Any) -> List[float]:
    """
    Sequence-level label aligned to token sequence length.
    Default puts the label at [CLS] position and -100 elsewhere.
    """
    if len(input_ids) == 0:
        raise ValueError("input_ids cannot be empty for sequence labels.")
    raw_label = float(raw_label)
    labels = [raw_label] * len(input_ids)
    return labels


def _make_mlm_labels(
    masked_sequence: str,
    target_sequence: str,
    input_ids: List[int],
    tokenizer: transformers.PreTrainedTokenizer,
) -> List[float]:
    """CDR 填充：只在 '-' 位置监督，label 是 vocab id，其它位置 -100。"""
    masked = list(masked_sequence)
    target = list(target_sequence)

    if len(masked) != len(target):
        raise ValueError(
            f"Masked and target sequences must have same length: {len(masked)} vs {len(target)}."
        )

    start = VHH_TOKEN_START_INDEX
    end = start + len(masked)
    if end > len(input_ids):
        raise ValueError("Tokenized VHH sequence is shorter than raw sequence for MLM.")

    labels = [-100.0] * len(input_ids)
    for i, (m, t) in enumerate(zip(masked, target)):
        if m != "-":
            continue
        token_id = tokenizer.convert_tokens_to_ids(t)
        if token_id is None or token_id < 0:
            raise ValueError(f"Cannot map residue '{t}' to tokenizer id.")
        labels[start + i] = float(token_id)
    return labels


def _preprocess_dataset(
    datasets: DatasetDict,
    tokenizer: transformers.PreTrainedTokenizer,
    remove_columns: Optional[List[str]] = None,
    batch_size: int = 1024,
):
    """
    期望字段：
        - VHH_sequence: str
        - task_name:    str
        - label:        原始标签（字符串/数值/序列）
    输出：
        - input_ids, attention_mask, task_id, labels
        - 其中 labels 统一为 List[float]
            * token 任务：长度 = 序列长度包含 -100.0
            * seq 任务：长度 = input_ids，只有一个位置为 label，其它为 -100
    """

    def _tokenize_batch(
        batch: Dict[str, Any], tokenizer: transformers.PreTrainedTokenizer
    ) -> Dict[str, Any]:
        """批量 tokenizer + label 对齐，供 map 调用。"""
        vhh_seqs: List[str] = list(batch["VHH_sequence"])
        task_ids: List[int] = list(batch["task_ids"])
        raw_labels: List[Any] = list(batch["labels"])

        texts: List[str] = []
        configs: List[TaskHeadConfig] = []

        for seq, task_id in zip(vhh_seqs, task_ids):
            cfg = TASK_CONFIG_BY_ID[task_id]
            task_tok = TASK_TOKENS[task_id]

            if cfg.problem_type == "mlm":
                mask_token = tokenizer.mask_token
                if mask_token is None:
                    raise ValueError("Tokenizer must provide mask_token for MLM.")
                token_list = [mask_token if ch == "-" else ch for ch in seq]
            else:
                token_list = list(seq)

            # 这里依赖 backbone 自己加 [CLS] / [SEP]
            text = f"{task_tok} {ANTIGEN_TOKEN} {' '.join(token_list)}"
            texts.append(text)
            configs.append(cfg)

        encoded = tokenizer(texts, padding=False)

        processed_labels: List[List[float]] = []
        for idx, raw in enumerate(raw_labels):
            cfg = configs[idx]
            seq = vhh_seqs[idx]

            input_ids = encoded["input_ids"][idx]

            if raw is None:
                raise ValueError(f"Labels cannot be None. at index {idx}.")

            # token-level 任务
            if cfg.head_type == "token":
                if cfg.problem_type == "mlm":
                    # CDRInfilling: seq = masked_sequence, raw = target_sequence
                    if not isinstance(raw, str):
                        raise ValueError("MLM string target sequence as label.")
                    token_labels = _make_mlm_labels(seq, raw, input_ids, tokenizer)
                else:
                    if not isinstance(raw, str):
                        raise ValueError(
                            "Token classification requires string label sequence."
                        )
                    token_labels = _make_token_class_labels(seq, raw, input_ids)
                processed_labels.append(token_labels)
            else:
                processed_labels.append(_make_seq_class_labels(input_ids, raw))

        encoded["labels"] = processed_labels
        return encoded

    if remove_columns is None:
        remove_columns = []

    tokenize_fn = partial(_tokenize_batch, tokenizer=tokenizer)

    datasets = datasets.map(
        tokenize_fn,
        batch_size=batch_size,
        batched=True,
        desc="Tokenizing VHH datasets",
    )

    cols_to_remove = set(remove_columns + ["VHH_sequence", "token_type_ids"])

    for split in list(datasets.keys()):
        existing = set(datasets[split].column_names)
        to_remove = list(cols_to_remove & existing)
        if to_remove:
            datasets[split] = datasets[split].remove_columns(to_remove)

    return datasets


def _repeat_train_to_target(train_ds, target: int, seed: int, salt: int):
    n = len(train_ds)
    if target <= n:
        return train_ds
    reps = target // n
    rem = target % n
    parts = [train_ds] * reps
    if rem:
        rng = np.random.default_rng(seed + salt + 1)
        idx = rng.choice(n, size=rem, replace=False)
        parts.append(train_ds.select(idx.tolist()))
    return concatenate_datasets(parts)


def load_and_standardize_all(
    palm_type: str,
    names=DEFAULT_TASKS,
    batch_size: int = 1024,
    num_proc: int = NUM_PROC_DEFAULT,
    antigen_embedding_path: Optional[str] = None,
    seed=42,
    data_root: Union[str, Path] = "clean/vhhhold_locked/data",
    test_only: bool = False,
) -> DatasetDict:
    """Load prepared task caches; resample training data only for training."""
    data_root = Path(data_root)
    parts: List[DatasetDict] = []
    for name in names:
        preprocessed_path = data_root / f"{name}_{palm_type}_pre"
        if not preprocessed_path.exists():
            raise FileNotFoundError(
                f"Missing prepared dataset: {preprocessed_path}. Run run_preprocess.sh first."
            )
        ds = load_from_disk(preprocessed_path)
        if test_only:
            parts.append(ds)
            continue
        print(len(ds["train"]), len(ds["validation"]), len(ds["test"]), name)
        if len(names) == 1:
            new_ds = {}
            new_ds["train"] = ds["train"].shuffle(seed=seed)
            new_ds[f"{name}_validation"] = ds["validation"]
            new_ds[f"{name}_test"] = ds["test"]
            return DatasetDict(new_ds)
        parts.append(ds)

    if test_only:
        return DatasetDict({f"{name}_test": ds["test"] for name, ds in zip(names, parts)})

    all_splits: Dict[str, Any] = {}
    train_parts = []
    train_sizes = [len(ds["train"]) for ds in parts]
    n_max = max(train_sizes) if train_sizes else 0
    sqrt_targets = [
        max(n, int(round(math.sqrt(n * n_max)))) if n_max else n
        for n in train_sizes
    ]
    sqrt_total = sum(sqrt_targets)
    for i, (name, ds) in enumerate(zip(names, parts)):
        target = sqrt_targets[i]
        print(
            f"sqrt sample {name}: N={train_sizes[i]} "
            f"target={target} P={target / sqrt_total:.4f}"
        )
        train_parts.append(_repeat_train_to_target(ds["train"], target, seed, i))

        if "hIL6" in name:
            all_splits[f"{name}_validation"] = ds["validation"].train_test_split(
                test_size=0.1, seed=seed
            )["test"]
            all_splits[f"{name}_test"] = ds["test"]
        elif "polyreaction" in name:
            all_splits[f"{name}_validation"] = ds["validation"].train_test_split(
                test_size=0.5, seed=seed
            )["test"]
            all_splits[f"{name}_test"] = ds["test"]
        else:
            all_splits[f"{name}_validation"] = ds["validation"]
            all_splits[f"{name}_test"] = ds["test"]

    # all_splits["train"] = interleave_datasets(
    #     train_parts, seed=seed, stopping_strategy="all_exhausted"
    # )
    all_splits["train"] = concatenate_datasets(train_parts)
    all_splits["train"] = all_splits["train"].shuffle(seed=seed)

    merged = DatasetDict(all_splits)
    return merged


def fix_seed(seed=123):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    set_seed(seed)


def detect_lora_target_modules(module: nn.Module) -> List[str]:
    """很朴素：名字里包含 q/k/v/query/key/value 就认为是注意力投影层。"""
    keywords = [
        "q_proj",
        "k_proj",
        "v_proj",
        "q_lin",
        "k_lin",
        "v_lin",
        "qkv",
        "query",
        "key",
        "value",
    ]
    found = set()
    for name, _ in module.named_modules():
        if any(k in name for k in keywords):
            found.add(name)
    # 返回具体层名而不是关键词，对 LoRA 更精确
    return sorted(found)


def creat_tokenizer(palm_type: str) -> transformers.PreTrainedTokenizer:
    """统一 tokenizer 构建；只负责加载 + 添加任务 special tokens。"""
    builders = {
        "VHHBERT": partial(BertTokenizerFast.from_pretrained, "COGNANO/VHHBERT"),
        "VHHBERT-w/o-PT": partial(BertTokenizerFast.from_pretrained, "COGNANO/VHHBERT"),
        "AbLang": partial(AutoTokenizer.from_pretrained, "qilowoq/AbLang_heavy"),
        "AntiBERTa2": partial(RoFormerTokenizer.from_pretrained, "alchemab/antiberta2"),
        "AntiBERTa2-CSSP": partial(
            RoFormerTokenizer.from_pretrained, "alchemab/antiberta2-cssp"
        ),
        "AntiBERTa2-CSSP-Raw": partial(
            RoFormerTokenizer.from_pretrained, "alchemab/antiberta2-cssp"
        ),
        "ESM-2-150M": partial(
            AutoTokenizer.from_pretrained, "facebook/esm2_t30_150M_UR50D"
        ),
        "ESM-2-650M": partial(
            AutoTokenizer.from_pretrained, "facebook/esm2_t33_650M_UR50D"
        ),
        "IgBert": partial(
            BertTokenizer.from_pretrained, "Exscientia/IgBert", do_lower_case=False
        ),
        "ProtBert": partial(
            BertTokenizer.from_pretrained, "Rostlab/prot_bert", do_lower_case=False
        ),
        "NanoBERT": partial(AutoTokenizer.from_pretrained, "NaturalAntibody/nanoBERT"),
    }
    if palm_type not in builders:
        raise ValueError(f"Unsupported palm_type: {palm_type}")
    tokenizer = builders[palm_type]()

    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tokenizer


def create_encoder(palm_type: str):
    """根据 palm_type 构建 backbone encoder。"""
    builders = {
        "VHHBERT": lambda: (
            RobertaModel.from_pretrained("COGNANO/VHHBERT"),
            768,
        ),
        "VHHBERT-w/o-PT": lambda: (
            RobertaModel(
                RobertaConfig(vocab_size=25, max_position_embeddings=MAX_LENGTH)
            ),
            768,
        ),
        "AbLang": lambda: (
            AutoModel.from_pretrained("qilowoq/AbLang_heavy", trust_remote_code=True),
            768,
        ),
        "AntiBERTa2": lambda: (
            RoFormerModel.from_pretrained("alchemab/antiberta2"),
            1024,
        ),
        "AntiBERTa2-CSSP": lambda: (
            RoFormerModel.from_pretrained("alchemab/antiberta2-cssp"),
            1024,
        ),
        "AntiBERTa2-CSSP-Raw": lambda: (
            RoFormerModel(
                RoFormerModel.from_pretrained("alchemab/antiberta2-cssp").config
            ),
            1024,
        ),
        "IgBert": lambda: (
            BertModel.from_pretrained("Exscientia/IgBert", add_pooling_layer=False),
            1024,
        ),
        "ProtBert": lambda: (BertModel.from_pretrained("Rostlab/prot_bert"), 1024),
        "ESM-2-150M": lambda: (
            AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D"),
            640,
        ),
        "ESM-2-650M": lambda: (
            AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D"),
            1280,
        ),
    }

    def _nano_builder():
        model = AutoModel.from_pretrained("NaturalAntibody/nanoBERT")
        return model, model.config.hidden_size

    builders["NanoBERT"] = _nano_builder
    if palm_type not in builders:
        raise ValueError(f"Unknown palm_type: {palm_type}")
    return builders[palm_type]()


class BCEWithLogitsLossIgnore(nn.Module):
    """BCEWithLogitsLoss that skips targets equal to ignore_index."""

    def __init__(
        self,
        ignore_index: float = -100.0,
        reduction: str = "mean",
        weight: Optional[Tensor] = None,
        pos_weight: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.ignore_index = ignore_index
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        mask = target != self.ignore_index
        if not mask.any():
            return input.new_zeros(())

        safe_target = torch.where(mask, target, torch.zeros_like(target))
        loss = F.binary_cross_entropy_with_logits(
            input,
            safe_target,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        if self.weight is not None:
            loss = loss * self.weight

        loss = loss * mask
        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        # mean
        denom = mask.sum().clamp_min(1).to(loss.dtype)
        return loss.sum() / denom


class ResidualBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        y = self.fc1(x)
        y = self.relu(y)
        y = self.fc2(y)
        return self.relu(y + x)


if __name__ == "__main__":
    models = [
        "VHHBERT",
        "VHHBERT-w/o-PT",
        "AbLang",
        "AntiBERTa2",
        "AntiBERTa2-CSSP",
        "ESM-2-150M",
        "ESM-2-650M",
        "IgBert",
        "ProtBert",
    ]
    for model in models:
        tokenizer = creat_tokenizer(model)
        model = create_encoder(model)
