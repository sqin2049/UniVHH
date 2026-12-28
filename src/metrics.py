from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    r2_score,
    root_mean_squared_error,
    roc_auc_score,
)
from scipy.stats import spearmanr
from scipy.special import expit


def _softmax_last_dim(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _sigmoid(x):
    return expit(x)


def _is_binary_labels(labels: np.ndarray) -> bool:
    """Check if labels only contain 0/1 (ignoring NaNs)."""
    flat = np.asarray(labels).reshape(-1)
    if flat.size == 0:
        return True
    unique = np.unique(flat)
    return np.all(np.isin(unique, [0, 1]))


def _safe_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    try:
        return roc_auc_score(labels, probs)
    except Exception:
        return np.nan


def _safe_auprc(labels: np.ndarray, probs: np.ndarray) -> float:
    try:
        return average_precision_score(labels, probs)
    except Exception:
        return np.nan


# multi-calss safe
def _safe_multi_auc(
    labels: np.ndarray, probs: np.ndarray, multi_class: str, average: str
) -> float:
    try:
        return roc_auc_score(labels, probs, multi_class=multi_class, average=average)
    except Exception:
        return np.nan


def _safe_multi_auprc(labels: np.ndarray, probs: np.ndarray, average: str) -> float:
    try:
        return average_precision_score(labels, probs, average=average)
    except Exception:
        return np.nan


def _compute_binary_metrics(
    labels: np.ndarray, probs: np.ndarray, *, f1_average: str = "binary"
) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "auroc": _safe_auc(labels, probs),
        "auprc": _safe_auprc(labels, probs),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds, average=f1_average),
    }


def _compute_multiclass_metrics(
    labels: np.ndarray, probs: np.ndarray
) -> Dict[str, float]:
    preds = np.argmax(probs, axis=-1)
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        # "auroc": _safe_multi_auc(labels, probs, multi_class="ovr", average="macro"),
        # "auprc": _safe_multi_auprc(labels, probs, average="macro"),
        "precision": precision_score(labels, preds, average="macro"),
        "recall": recall_score(labels, preds, average="macro"),
        "f1": f1_score(labels, preds, average="macro"),
    }
    return metrics


def _compute_regression_metrics(
    labels: np.ndarray, preds: np.ndarray
) -> Dict[str, float]:
    metrics = {
        "rmse": root_mean_squared_error(labels, preds),
        # "r2": r2_score(labels, preds),
        "spearman": spearmanr(labels, preds)[0],
    }
    return metrics
