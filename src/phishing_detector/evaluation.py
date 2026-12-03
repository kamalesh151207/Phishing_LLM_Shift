"""Evaluation metrics with FPR-first emphasis, bootstrap CIs, and evasion rate."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_fpr_at_target_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> tuple[float, float]:
    """Return (fpr, threshold) achieving at least target_recall with minimum FPR."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan"), 0.5

    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(tpr_arr >= target_recall)[0]
    if len(valid) == 0:
        return float(fpr_arr[-1]), float(thresholds[-1])
    best_idx = valid[np.argmin(fpr_arr[valid])]
    return float(fpr_arr[best_idx]), float(thresholds[best_idx])


def compute_fpr_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    """Compute False Positive Rate at a fixed probability threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    target_recall: float = 0.95,
) -> dict[str, float]:
    """Compute primary (FPR@95% recall, FPR@default) and secondary classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    fpr_default = compute_fpr_at_threshold(y_true, y_prob, threshold=threshold)
    fpr_at_95, thr_at_95 = compute_fpr_at_target_recall(y_true, y_prob, target_recall=target_recall)

    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "threshold": float(threshold),
        "fpr_at_95_recall": fpr_at_95,
        "threshold_at_95_recall": thr_at_95,
        "fpr_at_threshold": fpr_default,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else float("nan"),
        "n_samples": float(len(y_true)),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric bootstrap confidence interval (low, high) for a scalar metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        v = float(metric_fn(yt, yp))
        if not np.isnan(v):
            vals.append(v)

    if not vals:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(vals, alpha)), float(np.quantile(vals, 1.0 - alpha))


def compute_evasion_rate(detected_original: int, detected_paraphrased: int) -> float:
    """Compute paraphrase evasion rate: (detected_orig - detected_para) / detected_orig."""
    if detected_original <= 0:
        return 0.0
    return float((detected_original - detected_paraphrased) / detected_original)


def compute_f1_drop(in_generator_f1: float, cross_generator_f1: float) -> float:
    """Return F1 drop in percentage points."""
    return float((in_generator_f1 - cross_generator_f1) * 100.0)
