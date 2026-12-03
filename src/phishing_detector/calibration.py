"""Threshold recalibration on a small target-generator validation slice."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from phishing_detector.evaluation import compute_classification_metrics


def find_threshold_max_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the decision threshold maximizing F1 on the calibration slice."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = np.unique(np.clip(y_prob, 0.01, 0.99))
    if len(candidates) == 0:
        return 0.5
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        f1 = float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def find_threshold_fpr_constrained(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
    min_recall: float = 0.95,
) -> tuple[float, bool]:
    """Select a threshold achieving FPR <= max_fpr and recall >= min_recall if feasible.

    Falls back to highest recall subject to FPR <= max_fpr, or max F1 if infeasible.
    Returns (threshold, constraint_satisfied).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(0.01, 0.99, 199)

    feasible: list[tuple[float, float, float]] = []
    fpr_only: list[tuple[float, float]] = []

    for thr in candidates:
        metrics = compute_classification_metrics(y_true, y_prob, threshold=float(thr))
        fpr = metrics["fpr_at_threshold"]
        rec = metrics["recall"]
        if fpr <= max_fpr:
            fpr_only.append((rec, float(thr)))
            if rec >= min_recall:
                feasible.append((metrics["f1"], rec, float(thr)))

    if feasible:
        feasible.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return feasible[0][2], True

    if fpr_only:
        fpr_only.sort(key=lambda item: item[0], reverse=True)
        return fpr_only[0][1], False

    return find_threshold_max_f1(y_true, y_prob), False


def calibration_gap_reduction(
    in_gen_f1: float,
    cross_before_f1: float,
    cross_after_f1: float,
) -> float:
    """Percentage reduction in F1 cross-generator gap after threshold recalibration."""
    gap_before = abs(in_gen_f1 - cross_before_f1)
    if gap_before < 1e-9:
        return 0.0
    gap_after = abs(in_gen_f1 - cross_after_f1)
    return float(((gap_before - gap_after) / gap_before) * 100.0)
