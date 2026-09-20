#!/usr/bin/env python3
"""Compute CDRInfilling accuracy, BLOSUM62 mean (br), and exact_match."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from utils import creat_tokenizer  # noqa: E402

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
PALM_NAMES = (
    "AntiBERTa2-CSSP",
    "ESM-2-650M",
    "VHHBERT",
    "IgBert",
    "ProtBert",
)


def _parse_sequence(value: object) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    if " " in text:
        return text.split()
    return list(text)


def _blosum_score(a: str, b: str, matrix, alphabet: Optional[str]) -> float:
    a = str(a).upper()
    b = str(b).upper()
    if alphabet is not None and (a not in alphabet or b not in alphabet):
        return 0.0
    try:
        return float(matrix[a, b])
    except Exception:
        return 0.0


def infer_palm_type(path: Path) -> str:
    text = str(path)
    for name in PALM_NAMES:
        if name in text:
            return name
    return "VHHBERT"


def _aa_id_map(palm_type: str) -> Dict[int, str]:
    tokenizer = creat_tokenizer(palm_type)
    mapping = {}
    for aa in AA20:
        token_id = tokenizer.convert_tokens_to_ids(aa)
        if token_id is None or token_id < 0:
            continue
        if tokenizer.convert_ids_to_tokens(token_id) == aa:
            mapping[int(token_id)] = aa
    if not mapping:
        raise ValueError(f"No amino-acid token ids for {palm_type}")
    return mapping


def _decode_tokens(value: object, id_to_aa: Dict[int, str]) -> List[str]:
    tokens = _parse_sequence(value)
    if tokens and all(len(tok) == 1 and tok.isalpha() for tok in tokens):
        return [tok.upper() for tok in tokens]
    if not tokens:
        return []
    if all(tok.isdigit() for tok in tokens):
        text = "".join(tokens)
        ids = sorted(id_to_aa, key=lambda x: -len(str(x)))
        out: List[int] = []
        i = 0
        while i < len(text):
            hit = None
            for token_id in ids:
                piece = str(token_id)
                if text.startswith(piece, i):
                    hit = token_id
                    i += len(piece)
                    break
            if hit is None:
                return []
            out.append(hit)
        return [id_to_aa[i] for i in out]
    return []


def compute_cdr_metrics(pred_path: Path, palm_type: Optional[str] = None) -> Dict[str, float]:
    pred_path = Path(pred_path)
    header = pd.read_csv(pred_path, nrows=0).columns.tolist()
    if "pred_tokens" in header and "labels_tokens" in header:
        pred_col, label_col = "pred_tokens", "labels_tokens"
    elif "pred_seq" in header and "labels_seq" in header:
        pred_col, label_col = "pred_seq", "labels_seq"
    else:
        return {"accuracy": float("nan"), "br": float("nan"), "exact_match": float("nan")}

    df = pd.read_csv(pred_path, usecols=[pred_col, label_col], dtype=str, keep_default_na=False)
    palm_type = palm_type or infer_palm_type(pred_path)
    id_to_aa = _aa_id_map(palm_type)
    matrix = substitution_matrices.load("BLOSUM62")
    alphabet = getattr(matrix, "alphabet", None)

    total_correct = 0
    total_tokens = 0
    total_blosum = 0.0
    total_samples = 0
    exact_matches = 0

    for pred_val, label_val in zip(df[pred_col], df[label_col]):
        pred_tokens = _decode_tokens(pred_val, id_to_aa)
        label_tokens = _decode_tokens(label_val, id_to_aa)
        if not label_tokens or len(pred_tokens) != len(label_tokens):
            continue
        total_samples += 1
        if pred_tokens == label_tokens:
            exact_matches += 1
        for pred_token, label_token in zip(pred_tokens, label_tokens):
            total_tokens += 1
            if pred_token == label_token:
                total_correct += 1
            total_blosum += _blosum_score(pred_token, label_token, matrix, alphabet)

    accuracy = float(total_correct / total_tokens) if total_tokens else float("nan")
    br = float(total_blosum / total_tokens) if total_tokens else float("nan")
    em_rate = float(exact_matches / total_samples) if total_samples else float("nan")
    return {
        "accuracy": accuracy,
        "br": br,
        "exact_match": em_rate,
        "n_samples": float(total_samples),
        "n_tokens": float(total_tokens),
    }


def iter_prediction_csvs(path: Path) -> Iterable[Path]:
    path = Path(path)
    if path.is_file():
        yield path
        return
    yield from sorted(path.rglob("predictions_CDRInfilling.csv"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="prediction csv or run/output directory")
    parser.add_argument("--palm-type", default=None)
    args = parser.parse_args()

    rows = []
    for csv_path in iter_prediction_csvs(args.path):
        metrics = compute_cdr_metrics(csv_path, palm_type=args.palm_type)
        metrics["path"] = str(csv_path)
        rows.append(metrics)
        print(
            f"{csv_path}\tacc={metrics['accuracy']:.6f}\t"
            f"br={metrics['br']:.6f}\texact={metrics['exact_match']:.6f}"
        )

    if len(rows) == 1:
        out = Path(rows[0]["path"]).with_name("cdr_metrics.json")
        out.write_text(json.dumps({k: v for k, v in rows[0].items() if k != "path"}, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
