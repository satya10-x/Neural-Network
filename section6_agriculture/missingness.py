"""
missingness.py - Controlled missing-data mechanisms and sensor fault injection
for stress-testing agricultural sensor pipelines.

Supports:
  Missingness mechanisms:
    - mcar: Missing Completely At Random (uniform probability across sensor cells)
    - mar: Missing At Random (missingness probability depends on another observed feature)
    - mnar: Missing Not At Random (extreme / high values more likely to drop out)
    - sensor_fail: Entire sensor columns drop offline completely
    - block_drop: Consecutive rows along a sensor drop out (telemetry outage)
  Noise & Sensor Faults:
    - gaussian_noise: Zero-mean additive Gaussian noise calibrated to training std
    - sensor_drift: Slowly growing linear bias over time/row index on selected sensors
    - stuck_at: Sensor freezes at a constant value across consecutive samples
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def _resolve_sensor_indices(
    columns: Sequence[str],
    protected_cols: Sequence[str] = ("DAS", "density", "cultivar_red"),
) -> List[int]:
    """[MY IMPLEMENTATION] Select continuous physical sensor columns eligible for corruption.

    Management metadata (plant age DAS, density, cultivar binary flag) stays known
    to the grower; only automated/physical sensor measurements drop out or drift.
    """
    return [i for i, c in enumerate(columns) if c not in protected_cols]


def inject_missingness(
    X: pd.DataFrame,
    rate: float,
    mechanism: str = "mcar",
    seed: int = 42,
    sensor_cols: Sequence[int] | None = None,
) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Inject missing values (NaN) at target rate across sensor cells.

    Args:
      X: DataFrame of raw unscaled features.
      rate: Target fraction of sensor entries in `sensor_cols` to set to NaN (0.0 to 1.0).
      mechanism: One of {'mcar', 'mar', 'mnar', 'sensor_fail', 'block_drop'}.
      seed: RNG seed for reproducibility.
    Returns:
      Corrupted copy of DataFrame with NaNs injected.
    """
    out = X.copy()
    if rate <= 0.0:
        return out
    rate = float(np.clip(rate, 0.0, 0.99))
    rng = np.random.default_rng(seed)

    cols = list(out.columns)
    if sensor_cols is None:
        sensor_cols = _resolve_sensor_indices(cols)
    if not sensor_cols:
        return out

    arr = out.to_numpy(dtype=float, copy=True)
    n_rows = arr.shape[0]
    n_sens = len(sensor_cols)
    target_cells = int(round(rate * n_rows * n_sens))

    if mechanism == "mcar":
        # Sample exact cell count uniformly at random so achieved rate matches target tightly.
        flat_idx = rng.choice(n_rows * n_sens, size=target_cells, replace=False)
        for idx in flat_idx:
            r = idx // n_sens
            c = sensor_cols[idx % n_sens]
            arr[r, c] = np.nan

    elif mechanism == "mar":
        # Missingness on sensor j depends on another always-observed variable (DAS / density).
        driver_col = "DAS" if "DAS" in cols else cols[0]
        driver = out[driver_col].to_numpy(dtype=float)
        d_norm = (driver - np.nanmin(driver)) / max(np.nanmax(driver) - np.nanmin(driver), 1e-8)
        # Higher driver (later stage / hotter run) -> 4x higher dropout weight.
        row_weights = 0.25 + 1.5 * d_norm
        weights = np.repeat(row_weights[:, None], n_sens, axis=1).ravel()
        probs = weights / weights.sum()
        flat_idx = rng.choice(n_rows * n_sens, size=target_cells, replace=False, p=probs)
        for idx in flat_idx:
            r = idx // n_sens
            c = sensor_cols[idx % n_sens]
            arr[r, c] = np.nan

    elif mechanism == "mnar":
        # Values in the upper tail of each sensor are much more likely to saturate / go NaN.
        sub = arr[:, sensor_cols].copy()
        col_med = np.nanmedian(sub, axis=0)
        col_std = np.maximum(np.nanstd(sub, axis=0), 1e-6)
        z = (np.where(np.isnan(sub), col_med, sub) - col_med) / col_std
        # Logistic selection probability favoring high sensor readings (e.g. peak VPD/Tair/rad).
        w = 1.0 / (1.0 + np.exp(-2.0 * z))
        probs = w.ravel() / w.sum()
        flat_idx = rng.choice(n_rows * n_sens, size=target_cells, replace=False, p=probs)
        for idx in flat_idx:
            r = idx // n_sens
            c = sensor_cols[idx % n_sens]
            arr[r, c] = np.nan

    elif mechanism == "sensor_fail":
        # Whole sensor channels drop offline completely (~round(rate * n_sens) sensors).
        n_fail = max(1, int(round(rate * n_sens)))
        failed = rng.choice(sensor_cols, size=min(n_fail, n_sens), replace=False)
        arr[:, failed] = np.nan

    elif mechanism == "block_drop":
        # Consecutive telemetry outage blocks on randomly selected sensors.
        block_len = max(3, int(round(0.25 * n_rows)))
        remaining = target_cells
        chosen_cols = list(rng.permutation(sensor_cols))
        col_ptr = 0
        while remaining > 0 and col_ptr < len(chosen_cols) * 3:
            c = chosen_cols[col_ptr % len(chosen_cols)]
            col_ptr += 1
            start = int(rng.integers(0, max(1, n_rows - block_len + 1)))
            end = min(n_rows, start + min(block_len, remaining))
            already_nan = int(np.isnan(arr[start:end, c]).sum())
            arr[start:end, c] = np.nan
            remaining -= (end - start) - already_nan
            if col_ptr > len(chosen_cols) * 3:
                break

    else:
        raise ValueError(f"Unknown missingness mechanism: {mechanism}")

    out.iloc[:, :] = arr
    return out


def inject_sensor_noise_and_faults(
    X: pd.DataFrame,
    train_stds: np.ndarray,
    noise_sigma: float = 0.0,
    drift_strength: float = 0.0,
    stuck_fraction: float = 0.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """[MY IMPLEMENTATION] Inject Gaussian sensor noise, gradual linear drift, or stuck-at faults.

    Args:
      X: Raw feature DataFrame.
      train_stds: Training standard deviation of each column (noise scaled to real units).
      noise_sigma: Noise multiplier in units of column std (e.g. 0.5 adds N(0, 0.5*std)).
      drift_strength: Linear drift reaching `+drift_strength * std` at final sample on 2 sensors.
      stuck_fraction: Fraction of rows over which 2 key sensors freeze at a constant reading.
    Returns:
      (corrupted_df, is_corrupted_row_mask)
    """
    out = X.copy()
    arr = out.to_numpy(dtype=float, copy=True)
    n_rows, n_cols = arr.shape
    rng = np.random.default_rng(seed)
    sens_idx = _resolve_sensor_indices(list(out.columns))
    corrupted_rows = np.zeros(n_rows, dtype=bool)

    if noise_sigma > 0.0 and len(sens_idx) > 0:
        for c in sens_idx:
            sd = float(train_stds[c]) if train_stds[c] > 1e-8 else 1.0
            arr[:, c] += rng.normal(0.0, noise_sigma * sd, size=n_rows)
        if noise_sigma >= 0.5:
            corrupted_rows[:] = True

    if drift_strength > 0.0 and len(sens_idx) > 0:
        drift_cols = rng.choice(sens_idx, size=min(2, len(sens_idx)), replace=False)
        ramp = np.linspace(0.0, 1.0, n_rows)
        for c in drift_cols:
            sd = float(train_stds[c]) if train_stds[c] > 1e-8 else 1.0
            arr[:, c] += ramp * drift_strength * sd
        corrupted_rows[ramp > 0.35] = True

    if stuck_fraction > 0.0 and len(sens_idx) > 0:
        auto_cols = [
            i for i, c in enumerate(out.columns)
            if c in ("tair_7d_mean", "rh_7d_mean", "vpd_7d_mean", "co2_7d_mean", "rad_7d_mean")
        ]
        target_pool = auto_cols if auto_cols else sens_idx
        stuck_cols = rng.choice(target_pool, size=min(2, len(target_pool)), replace=False)
        win_len = max(4, int(round(stuck_fraction * n_rows)))
        win_len = min(win_len, n_rows)
        start = int(rng.integers(0, max(1, n_rows - win_len + 1)))
        for c in stuck_cols:
            val = arr[start, c]
            if np.isnan(val):
                val = float(np.nanmedian(arr[:, c]))
            arr[start:start + win_len, c] = val
        corrupted_rows[start:start + win_len] = True

    out.iloc[:, :] = arr
    return out, corrupted_rows


def measured_missing_rate(X: pd.DataFrame) -> float:
    """[MY IMPLEMENTATION] Actual fraction of NaNs across sensor columns."""
    sens_idx = _resolve_sensor_indices(list(X.columns))
    sub = X.iloc[:, sens_idx].to_numpy(dtype=float)
    return float(np.isnan(sub).mean())
