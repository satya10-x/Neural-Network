"""
metrics.py - Evaluation metrics for imbalanced crop-alert classification,
probability calibration (ECE & reliability curve), regression (RMSE, MAE, R2),
and non-parametric bootstrap 95% confidence intervals.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """[MY IMPLEMENTATION] Compute Expected Calibration Error (ECE) + bin stats.

    ECE = sum_{b=1..B} (n_b / N) * |acc(b) - conf(b)|.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_conf = np.zeros(n_bins, dtype=float)
    bin_acc = np.zeros(n_bins, dtype=float)
    bin_cnt = np.zeros(n_bins, dtype=int)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        cnt = int(mask.sum())
        bin_cnt[b] = cnt
        if cnt > 0:
            conf = float(y_prob[mask].mean())
            acc = float(y_true[mask].mean())
            bin_conf[b] = conf
            bin_acc[b] = acc
            ece += (cnt / max(n, 1)) * abs(acc - conf)
        else:
            bin_conf[b] = 0.5 * (lo + hi)
            bin_acc[b] = np.nan

    return float(ece), bin_conf, bin_acc, bin_cnt


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """[MY IMPLEMENTATION + LIBRARY] Full suite of classification + calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    ece, _, _, _ = expected_calibration_error(y_true, y_prob, n_bins=10)
    has_both = len(np.unique(y_true)) == 2

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(ece),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """[LIBRARY] RMSE, MAE, and R^2 for continuous crop biomass prediction."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def bootstrap_ci(
    values: Iterable[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """[MY IMPLEMENTATION] Return (mean, std, ci_low, ci_high) via bootstrap resampling."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        v = float(arr[0])
        return v, 0.0, v, v

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[b] = float(np.mean(sample))

    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), float(np.std(arr, ddof=1)), ci_lo, ci_hi
