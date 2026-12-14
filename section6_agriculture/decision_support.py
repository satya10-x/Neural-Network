"""
decision_support.py - Prototype decision-support layer for controlled-environment
crop monitoring:
  1. Pre-prediction Input-Quality Gate:
       - Excess missingness check
       - Physical range check (using physical sensor bounds)
       - Flat-line / stuck-sensor detection across a reading window
       - Drift / abnormal jump rate-of-change detection calibrated on training data
  2. Cost-Sensitive Alert Threshold:
       - Theoretical threshold tau_theory = C_FP / (C_FP + C_FN)
       - Empirical threshold tau_val selected strictly on VALIDATION predictions
  3. Selective Prediction (Abstain / "Check Sensor" option):
       - Abstain if quality gate fails OR model confidence < conf_min
       - Reports coverage vs accuracy curve
  4. Rule-Based Operational Advisory:
       - Converts predictions + quality flags into actionable greenhouse guidance
         (clearly marked as a prototype, not field-validated agronomy advice).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from data import PHYSICAL_BOUNDS


class SensorQualityGate:
    """[MY IMPLEMENTATION] Pre-prediction sensor sanity & fault gate."""

    def __init__(
        self,
        feature_names: Sequence[str],
        max_missing_frac: float = 0.30,
        stuck_window: int = 4,
        drift_z_thresh: float = 4.5,
    ):
        self.feature_names = list(feature_names)
        self.max_missing_frac = max_missing_frac
        self.stuck_window = stuck_window
        self.drift_z_thresh = drift_z_thresh
        self.train_medians: np.ndarray | None = None
        self.train_stds: np.ndarray | None = None
        self.sensor_indices: List[int] = [
            i for i, c in enumerate(self.feature_names)
            if c not in ("DAS", "density", "cultivar_red")
        ]

    def fit(self, X_train: pd.DataFrame) -> "SensorQualityGate":
        """Learn normal operating reference medians & spreads on clean training data."""
        arr = X_train[self.feature_names].to_numpy(dtype=float)
        self.train_medians = np.nanmedian(arr, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        iqr_sd = (q75 - q25) / 1.349
        self.train_stds = np.maximum(np.maximum(np.nanstd(arr, axis=0), iqr_sd), 1e-6)
        return self

    def inspect_batch(
        self,
        X: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[List[str]], Dict[str, np.ndarray]]:
        """Inspect a sequence/batch of unscaled sensor rows and return failure flags.

        Returns:
          failed: bool array of shape (N,) — True if input fails quality gate
          reasons: list of human-readable reason tags per row
          subflags: dict of component flags ('missing', 'out_of_range', 'stuck', 'drift_or_spike')
        """
        arr = X[self.feature_names].to_numpy(dtype=float)
        n_rows = len(arr)

        flag_missing = np.zeros(n_rows, dtype=bool)
        flag_range = np.zeros(n_rows, dtype=bool)
        flag_stuck = np.zeros(n_rows, dtype=bool)
        flag_drift = np.zeros(n_rows, dtype=bool)

        # 1. Missingness check per sample across physical sensors
        if self.sensor_indices:
            sens_sub = arr[:, self.sensor_indices]
            miss_frac = np.isnan(sens_sub).mean(axis=1)
            flag_missing = miss_frac > self.max_missing_frac

        # 2. Physical bounds check
        for i, col in enumerate(self.feature_names):
            if col not in PHYSICAL_BOUNDS:
                continue
            lo, hi = PHYSICAL_BOUNDS[col]
            v = arr[:, i]
            bad = (~np.isnan(v)) & ((v < lo) | (v > hi))
            flag_range |= bad

        # 3. Flat-line / stuck-sensor check across distinct sampling dates (DAS transitions).
        # Because LED radiation setpoint may remain intentionally constant across weeks,
        # require >= 2 continuous microclimate/sensor channels to be frozen simultaneously.
        auto_cols = [
            i for i, c in enumerate(self.feature_names)
            if c in ("tair_7d_mean", "rh_7d_mean", "vpd_7d_mean", "co2_7d_mean", "rad_7d_mean")
        ]
        das_idx = self.feature_names.index("DAS") if "DAS" in self.feature_names else None
        if n_rows >= 2 and auto_cols:
            stuck_col_hits = np.zeros(n_rows, dtype=int)
            if das_idx is not None:
                das_vals = arr[:, das_idx]
                for c in auto_cols:
                    col_vals = arr[:, c]
                    col_hit = np.zeros(n_rows, dtype=bool)
                    for i in range(n_rows - 1):
                        if np.isnan(col_vals[i]):
                            continue
                        for j in range(i + 1, min(n_rows, i + 25)):
                            if np.isnan(col_vals[j]):
                                continue
                            if abs(das_vals[j] - das_vals[i]) >= 1.0 and abs(col_vals[j] - col_vals[i]) < 1e-9:
                                col_hit[i] = True
                                col_hit[j] = True
                    stuck_col_hits += col_hit.astype(int)
            else:
                win = self.stuck_window
                for c in auto_cols:
                    col_vals = arr[:, c]
                    col_hit = np.zeros(n_rows, dtype=bool)
                    for start in range(0, max(0, n_rows - win + 1)):
                        seg = col_vals[start:start + win]
                        if np.all(~np.isnan(seg)) and np.ptp(seg) < 1e-9:
                            col_hit[start:start + win] = True
                    stuck_col_hits += col_hit.astype(int)
            flag_stuck = stuck_col_hits >= 2

        # 4. Out-of-distribution drift or jump check calibrated against training robust spreads
        if self.train_medians is not None and self.train_stds is not None and self.sensor_indices:
            sens_vals = arr[:, self.sensor_indices]
            med = self.train_medians[self.sensor_indices]
            sd = self.train_stds[self.sensor_indices]
            z = np.abs(np.where(np.isnan(sens_vals), med, sens_vals) - med) / sd
            # Flag extreme excursion (> drift_z_thresh on >= 2 sensors or > drift_z_thresh+0.5 on 1)
            flag_drift = ((z > self.drift_z_thresh).sum(axis=1) >= 2) | (
                np.max(z, axis=1) > (self.drift_z_thresh + 0.5)
            )

        failed = flag_missing | flag_range | flag_stuck | flag_drift
        reasons: List[List[str]] = []
        for r in range(n_rows):
            rs = []
            if flag_missing[r]:
                rs.append("high_missingness")
            if flag_range[r]:
                rs.append("out_of_range")
            if flag_stuck[r]:
                rs.append("stuck_sensor")
            if flag_drift[r]:
                rs.append("drift_or_spike")
            reasons.append(rs)

        subflags = {
            "missing": flag_missing,
            "out_of_range": flag_range,
            "stuck": flag_stuck,
            "drift_or_spike": flag_drift,
        }
        return failed, reasons, subflags


def optimize_cost_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
) -> Dict[str, float]:
    """[MY IMPLEMENTATION] Select alert threshold on VALIDATION split minimizing total cost.

    Theoretical Bayes-optimal rule under cost matrix (C_TP=C_TN=0, C_FP, C_FN):
      alert iff P(y=1|x) * C_FN > (1 - P(y=1|x)) * C_FP  <=>  p > C_FP / (C_FP + C_FN).
    Because finite-sample probabilities may be slightly miscalibrated, we verify
    and tune empirically over validation thresholds `tau in [0.05..0.95]`.
    """
    y_val = np.asarray(y_val, dtype=int)
    p_val = np.asarray(p_val, dtype=float)
    tau_theory = float(cost_fp / (cost_fp + cost_fn))

    grid = np.linspace(0.05, 0.95, 37)
    best_tau = tau_theory
    best_cost = float("inf")
    costs = []
    for tau in grid:
        pred = (p_val >= tau).astype(int)
        fp = int(((pred == 1) & (y_val == 0)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        c = cost_fp * fp + cost_fn * fn
        costs.append(c)
        if c < best_cost:
            best_cost = c
            best_tau = float(tau)

    # Cost at theoretical threshold for direct comparison
    pred_th = (p_val >= tau_theory).astype(int)
    cost_th = float(
        cost_fp * ((pred_th == 1) & (y_val == 0)).sum()
        + cost_fn * ((pred_th == 0) & (y_val == 1)).sum()
    )

    return {
        "tau_theory": tau_theory,
        "tau_val": best_tau,
        "val_cost_theory": cost_th,
        "val_cost_emp": float(best_cost),
    }


def evaluate_cost_on_test(
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
) -> Dict[str, float]:
    """[MY IMPLEMENTATION] Evaluate expected misclassification cost on held-out test rows."""
    y_test = np.asarray(y_test, dtype=int)
    pred = (np.asarray(p_test, dtype=float) >= threshold).astype(int)
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    total_cost = float(cost_fp * fp + cost_fn * fn)
    return {
        "threshold": float(threshold),
        "fp": fp,
        "fn": fn,
        "total_cost": total_cost,
        "mean_cost_per_sample": total_cost / max(len(y_test), 1),
    }


def coverage_accuracy_curve(
    y_true: np.ndarray,
    p_prob: np.ndarray,
    threshold: float = 0.5,
    gate_failed: np.ndarray | None = None,
    conf_thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Compute selective-prediction coverage vs accuracy curve.

    Samples failing `gate_failed` or having confidence `max(p, 1-p) < c_thresh`
    trigger an abstain ("Check Sensor / Defer to Agronomist") rather than an automated guess.
    """
    y_true = np.asarray(y_true, dtype=int)
    p_prob = np.asarray(p_prob, dtype=float)
    y_pred = (p_prob >= threshold).astype(int)
    conf = np.maximum(p_prob, 1.0 - p_prob)

    if gate_failed is None:
        gate_ok = np.ones(len(y_true), dtype=bool)
    else:
        gate_ok = ~np.asarray(gate_failed, dtype=bool)

    rows = []
    for c_th in conf_thresholds:
        accepted = gate_ok & (conf >= c_th)
        cov = float(accepted.mean())
        acc = float((y_pred[accepted] == y_true[accepted]).mean()) if accepted.sum() > 0 else float("nan")
        rows.append({
            "conf_threshold": float(c_th),
            "coverage": cov,
            "n_accepted": int(accepted.sum()),
            "selective_accuracy": acc,
        })
    return pd.DataFrame(rows)


def generate_advisory(
    row: pd.Series,
    prob_alert: float,
    threshold: float,
    gate_failed: bool,
    gate_reasons: List[str],
    conf_abstain: float = 0.60,
) -> Dict[str, object]:
    """[MY IMPLEMENTATION] Prototype rule-based greenhouse monitoring advisory.

    Caveat: Intended strictly as a controlled-environment research prototype.
    """
    conf = max(prob_alert, 1.0 - prob_alert)
    if gate_failed:
        return {
            "action": "INSPECT_SENSOR",
            "confidence": round(conf, 3),
            "alert_prob": round(prob_alert, 3),
            "reason": f"Input failed sensor quality gate: {', '.join(gate_reasons)}",
        }
    if conf < conf_abstain:
        return {
            "action": "ABSTAIN_AND_MONITOR",
            "confidence": round(conf, 3),
            "alert_prob": round(prob_alert, 3),
            "reason": f"Low predictive confidence ({conf:.2f} < {conf_abstain:.2f}); sample leaves before acting",
        }
    if prob_alert >= threshold:
        # Simple domain-grounded symptom pointer (PAR deficit vs high VPD vs low CO2)
        hints = []
        if float(row.get("rad_7d_mean", 999.0)) < 55.0:
            hints.append("low 7d radiation / consider supplemental LED PAR")
        if float(row.get("vpd_7d_mean", 0.0)) > 1.2:
            hints.append("elevated VPD / adjust misting or humidity")
        if float(row.get("co2_7d_mean", 999.0)) < 650.0:
            hints.append("low CO2 enrichment")
        detail = "; ".join(hints) if hints else "cumulative canopy-climate imbalance"
        return {
            "action": "GROWTH_DEFICIT_ALERT",
            "confidence": round(conf, 3),
            "alert_prob": round(prob_alert, 3),
            "reason": f"Predicted suboptimal growth ({prob_alert:.2f} >= {threshold:.2f}); check: {detail}",
        }
    return {
        "action": "NORMAL_GROWTH",
        "confidence": round(conf, 3),
        "alert_prob": round(prob_alert, 3),
        "reason": "Growth trajectory within expected stage bounds",
    }
