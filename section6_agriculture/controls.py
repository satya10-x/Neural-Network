"""
controls.py - Additive control experiments for Section 6 without modifying any
existing result CSVs. Outputs only new `results/controls_*.csv` files and
`results/controls_hardware_info.json`.

Implements:
  1. Leave-One-Chamber-Out (LOCO) over all 7 chambers + chamber-cluster bootstrap CIs
  2. Fair controls: validation-selected best 1-feature, DAS-only baseline (cls & reg),
     and regression R^2 on residual of the DAS-only baseline
  3. Cumulative-feature check (drop cum_par & rad_cum_sum; correlation with DAS)
  4. Label sensitivity across 20th, 30th, and 40th growth-residual percentiles
  5. Decision support controls: always-alert / never-alert baselines, validation-fitted
     Platt & Isotonic calibration with tau_theory over C_FN/C_FP in {1,2,5,10,20},
     and per-chamber threshold stability
  6. Quality gate sensitivity: per-chamber clean FPR, fault detection across
     stuck (10/25/50%), drift (1.5..6 std), out-of-range, block missingness,
     and train/val-chosen threshold trade-off curve
  7. Year transfer: 2021->2022 & 2022->2021 with inversion diagnostics and
     feature-group ablations testing the light/density confounding hypothesis
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier

from data import (
    ALL_FEATURES,
    CANOPY_FEATURES,
    CLIMATE_FEATURES,
    RADIATION_FEATURES,
    TrainOnlyPreprocessor,
    derive_growth_alert_labels,
    load_tomato_sensor_dataset,
    make_chamber_split,
)
from decision_support import (
    SensorQualityGate,
    evaluate_cost_on_test,
    optimize_cost_threshold,
)
from experiments import TUNING_GRIDS, _fit_and_predict_proba, tune_model_inside_train
from metrics import bootstrap_ci, compute_classification_metrics, compute_regression_metrics
from missingness import inject_missingness, inject_sensor_noise_and_faults
from models import build_classifier, build_regressor

CUMULATIVE_FEATURES = ["cum_par", "rad_cum_sum"]
TRAILING_7D_FEATURES = [c for c in ALL_FEATURES if c not in CUMULATIVE_FEATURES]


def _make_loco_folds(df: pd.DataFrame) -> List[Tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """[MY IMPLEMENTATION] Build all 7 Leave-One-Chamber-Out (5 train / 1 val / 1 test) folds."""
    chambers = sorted(df["chamber_id"].unique().tolist())
    n = len(chambers)
    folds = []
    for k in range(n):
        te_ch = chambers[k]
        va_ch = chambers[(k + 1) % n]
        tr_chs = [c for c in chambers if c not in (te_ch, va_ch)]
        tr_df = df[df["chamber_id"].isin(tr_chs)].reset_index(drop=True)
        va_df = df[df["chamber_id"] == va_ch].reset_index(drop=True)
        te_df = df[df["chamber_id"] == te_ch].reset_index(drop=True)
        folds.append((te_ch, tr_df, va_df, te_df))
    return folds


def _cluster_bootstrap_table(
    df: pd.DataFrame,
    group_cols: List[str],
    metric_cols: List[str],
    cluster_col: str = "test_chamber",
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Cluster bootstrap over independent chamber evaluations."""
    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_chambers"] = int(grp[cluster_col].nunique())
        for m in metric_cols:
            vals = grp[m].to_numpy(dtype=float)
            mu, sd, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            row[f"{m}_mean"] = mu
            row[f"{m}_std"] = sd
            row[f"{m}_chamber_ci_lo"] = lo
            row[f"{m}_chamber_ci_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _fit_das_only_regressor(train_df: pd.DataFrame) -> GradientBoostingRegressor:
    """[MY IMPLEMENTATION] Fit DAS-only log-biomass growth baseline strictly on train."""
    reg = GradientBoostingRegressor(max_depth=2, n_estimators=80, random_state=42)
    reg.fit(train_df[["DAS"]].to_numpy(), train_df["log_fw"].to_numpy())
    return reg


def run_controls(
    base_seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Dict[str, pd.DataFrame]:
    """[MY IMPLEMENTATION] Execute controls 1-7 and save `controls_*.csv` files only."""
    t0 = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    df = load_tomato_sensor_dataset()
    loco_folds = _make_loco_folds(df)
    fams_cls = ["logreg", "rf", "hist_gb", "mlp", "mlp_mask"]
    fams_reg = ["ridge", "rf", "hist_gb", "mlp"]

    total_steps = 7 + 5
    done = 0

    def tick(msg: str):
        nonlocal done
        done += 1
        if progress_cb:
            progress_cb(done, total_steps, msg)

    loco_cls_rows = []
    loco_reg_rows = []
    single_das_rows = []
    cum_ablation_rows = []
    label_sens_rows = []
    cost_cal_rows = []
    thresh_stab_rows = []
    gate_chamber_rows = []
    gate_sweep_raw_rows = []

    # Cache tuned params from first fold per model family? No, tune fairly inside each fold's 5 train chambers!
    for fold_idx, (te_ch, tr_df, va_df, te_df) in enumerate(loco_folds):
        seed_f = base_seed + fold_idx
        y_tr, [y_va, y_te], _ = derive_growth_alert_labels(tr_df, [va_df, te_df], quantile_deficit=0.30)
        X_tr_raw, X_va_raw, X_te_raw = tr_df[ALL_FEATURES], va_df[ALL_FEATURES], te_df[ALL_FEATURES]

        prep_med = TrainOnlyPreprocessor("median", seed=seed_f).fit(X_tr_raw)
        prep_mask = TrainOnlyPreprocessor("mask_zero", seed=seed_f).fit(X_tr_raw)

        # --- 1A. LOCO Classification (30th percentile default) + Threshold Stability + Calibration ---
        tuned_fold: Dict[str, dict] = {}
        for fam in fams_cls:
            best_p, _ = tune_model_inside_train(
                fam, tr_df, ALL_FEATURES, y_tr, seed=seed_f, mlp_epochs_cap=100
            )
            tuned_fold[fam] = best_p
            prep = prep_mask if fam == "mlp_mask" else prep_med
            _, p_te, p_va = _fit_and_predict_proba(
                fam, best_p, prep, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed_f
            )
            met = compute_classification_metrics(y_te, p_te, threshold=0.5)
            met.update({
                "test_chamber": te_ch, "val_chamber": va_df["chamber_id"].iloc[0],
                "n_test": len(y_te), "test_pos_rate": float(y_te.mean()), "model": fam,
            })
            loco_cls_rows.append(met)

            # Decision support calibration & cost controls on LOCO fold (focus on all families or RF/MLP)
            # Fit Platt (logistic on logit/prob) and Isotonic strictly on VALIDATION predictions
            cal_variants = [("uncalibrated", p_va, p_te)]
            if len(np.unique(y_va)) == 2:
                # Platt scaling on log-odds
                eps = 1e-6
                z_va = np.log(np.clip(p_va, eps, 1 - eps) / (1 - np.clip(p_va, eps, 1 - eps))).reshape(-1, 1)
                z_te = np.log(np.clip(p_te, eps, 1 - eps) / (1 - np.clip(p_te, eps, 1 - eps))).reshape(-1, 1)
                platt = LogisticRegression(C=1.0).fit(z_va, y_va)
                p_va_platt = platt.predict_proba(z_va)[:, 1]
                p_te_platt = platt.predict_proba(z_te)[:, 1]
                cal_variants.append(("platt_val", p_va_platt, p_te_platt))

                iso = IsotonicRegression(out_of_bounds="clip").fit(p_va, y_va)
                cal_variants.append(("isotonic_val", iso.predict(p_va), iso.predict(p_te)))

            if fam in ("rf", "mlp", "mlp_mask", "logreg"):
                for cost_fn in (1.0, 2.0, 5.0, 10.0, 20.0):
                    tau_th = 1.0 / (1.0 + cost_fn)
                    always_cost = float(1.0 * (1.0 - y_te.mean()))
                    never_cost = float(cost_fn * y_te.mean())
                    def05_cost = evaluate_cost_on_test(y_te, p_te, 0.5, cost_fp=1.0, cost_fn=cost_fn)["mean_cost_per_sample"]

                    opt_raw = optimize_cost_threshold(y_va, p_va, cost_fp=1.0, cost_fn=cost_fn)
                    val_raw_cost = evaluate_cost_on_test(y_te, p_te, opt_raw["tau_val"], cost_fp=1.0, cost_fn=cost_fn)["mean_cost_per_sample"]
                    thresh_stab_rows.append({
                        "test_chamber": te_ch, "val_chamber": va_df["chamber_id"].iloc[0],
                        "model": fam, "cost_fn": cost_fn, "tau_theory": tau_th, "tau_val": opt_raw["tau_val"],
                    })

                    for cal_name, _, p_te_cal in cal_variants:
                        ev_th = evaluate_cost_on_test(y_te, p_te_cal, tau_th, cost_fp=1.0, cost_fn=cost_fn)
                        ece_cal = compute_classification_metrics(y_te, p_te_cal, threshold=0.5)["ece"]
                        cost_cal_rows.append({
                            "test_chamber": te_ch, "model": fam, "calibration": cal_name,
                            "cost_fn": cost_fn, "tau_theory": tau_th,
                            "test_cost_tau_theory": ev_th["mean_cost_per_sample"],
                            "test_cost_tau_val": val_raw_cost if cal_name == "uncalibrated" else np.nan,
                            "test_cost_default_05": def05_cost,
                            "test_cost_always_alert": always_cost,
                            "test_cost_never_alert": never_cost,
                            "ece": ece_cal,
                        })

        # --- 1B & 2C. LOCO Regression + DAS-only & Residual R^2 ---
        das_reg = _fit_das_only_regressor(tr_df)
        pred_das_tr = das_reg.predict(tr_df[["DAS"]].to_numpy())
        pred_das_te = das_reg.predict(te_df[["DAS"]].to_numpy())
        y_log_tr, y_log_te = tr_df["log_fw"].to_numpy(), te_df["log_fw"].to_numpy()
        y_g_te = te_df["fw_plant_g"].to_numpy()

        resid_tr = y_log_tr - pred_das_tr
        resid_te = y_log_te - pred_das_te

        # Evaluate DAS-only baseline itself
        rm_das_log = compute_regression_metrics(y_log_te, pred_das_te)
        rm_das_g = compute_regression_metrics(y_g_te, np.expm1(np.clip(pred_das_te, 0.0, 8.0)))
        loco_reg_rows.append({
            "test_chamber": te_ch, "model": "das_only_gbr",
            "log_rmse": rm_das_log["rmse"], "log_mae": rm_das_log["mae"], "log_r2": rm_das_log["r2"],
            "fw_g_rmse": rm_das_g["rmse"], "fw_g_mae": rm_das_g["mae"], "fw_g_r2": rm_das_g["r2"],
            "r2_on_das_residual": 0.0, "direct_resid_r2": 0.0,
        })

        for r_fam in fams_reg:
            reg = build_regressor(r_fam, seed=seed_f)
            if r_fam in ("ridge", "mlp"):
                X_r_tr, X_r_te = prep_med.transform_scaled(X_tr_raw), prep_med.transform_scaled(X_te_raw)
            else:
                X_r_tr, X_r_te = prep_med.transform_imputed(X_tr_raw), prep_med.transform_imputed(X_te_raw)
            reg.fit(X_r_tr, y_log_tr)
            pred_log = reg.predict(X_r_te)
            pred_g = np.expm1(np.clip(pred_log, 0.0, 8.0))
            rm_log = compute_regression_metrics(y_log_te, pred_log)
            rm_g = compute_regression_metrics(y_g_te, pred_g)

            # R2 of full model evaluated directly against DAS-residual variance:
            # 1 - MSE(y_log_te, pred_log) / Var(resid_te) AND direct model trained on resid_tr
            var_res = max(float(np.mean((resid_te - resid_te.mean()) ** 2)), 1e-8)
            mse_full = float(np.mean((y_log_te - pred_log) ** 2))
            r2_over_das_var = float(1.0 - mse_full / var_res)

            reg_res = build_regressor(r_fam, seed=seed_f)
            reg_res.fit(X_r_tr, resid_tr)
            pred_res = reg_res.predict(X_r_te)
            direct_res_r2 = float(r2_score(resid_te, pred_res))

            loco_reg_rows.append({
                "test_chamber": te_ch, "model": r_fam,
                "log_rmse": rm_log["rmse"], "log_mae": rm_log["mae"], "log_r2": rm_log["r2"],
                "fw_g_rmse": rm_g["rmse"], "fw_g_mae": rm_g["mae"], "fw_g_r2": rm_g["r2"],
                "r2_on_das_residual": r2_over_das_var,
                "direct_resid_r2": direct_res_r2,
            })

        # --- 2A & 2B. Validation-selected 1-feature & DAS-only classification controls ---
        best_f_val = ALL_FEATURES[0]
        best_val_auc = -1.0
        for feat in ALL_FEATURES:
            med_v = float(tr_df[feat].median())
            dt = DecisionTreeClassifier(max_depth=2, random_state=seed_f).fit(
                tr_df[[feat]].fillna(med_v).to_numpy(), y_tr
            )
            if len(np.unique(y_va)) == 2:
                auc_v = float(roc_auc_score(y_va, dt.predict_proba(va_df[[feat]].fillna(med_v).to_numpy())[:, 1]))
            else:
                auc_v = 0.5
            if auc_v > best_val_auc:
                best_val_auc = auc_v
                best_f_val = feat

        med_bf = float(tr_df[best_f_val].median())
        dt_bf = DecisionTreeClassifier(max_depth=2, random_state=seed_f).fit(
            tr_df[[best_f_val]].fillna(med_bf).to_numpy(), y_tr
        )
        p_bf_te = dt_bf.predict_proba(te_df[[best_f_val]].fillna(med_bf).to_numpy())[:, 1]
        m_bf = compute_classification_metrics(y_te, p_bf_te)
        m_bf.update({
            "test_chamber": te_ch, "control": "val_selected_1feat",
            "selected_feature": best_f_val, "val_auc": best_val_auc,
        })
        single_das_rows.append(m_bf)

        # DAS-only classification controls (KNN and DecisionTree)
        knn_das_cls = KNeighborsClassifier(n_neighbors=15).fit(tr_df[["DAS"]].to_numpy(), y_tr)
        p_kd_te = knn_das_cls.predict_proba(te_df[["DAS"]].to_numpy())[:, 1]
        m_kd = compute_classification_metrics(y_te, p_kd_te)
        m_kd.update({"test_chamber": te_ch, "control": "das_only_knn_cls", "selected_feature": "DAS", "val_auc": np.nan})
        single_das_rows.append(m_kd)

        dt_das_cls = DecisionTreeClassifier(max_depth=2, random_state=seed_f).fit(tr_df[["DAS"]].to_numpy(), y_tr)
        p_dd_te = dt_das_cls.predict_proba(te_df[["DAS"]].to_numpy())[:, 1]
        m_dd = compute_classification_metrics(y_te, p_dd_te)
        m_dd.update({"test_chamber": te_ch, "control": "das_only_dt_cls", "selected_feature": "DAS", "val_auc": np.nan})
        single_das_rows.append(m_dd)

        # --- 3. Cumulative-feature check (trailing 7-day only vs full) ---
        for feat_set_name, fcols in [
            ("all_18_features", ALL_FEATURES),
            ("no_cumulative_16", TRAILING_7D_FEATURES),
            ("no_das_no_cumulative_15", [c for c in TRAILING_7D_FEATURES if c != "DAS"]),
        ]:
            prep_sub = TrainOnlyPreprocessor("median", seed=seed_f).fit(tr_df[fcols])
            for fam in ("rf", "mlp"):
                _, p_sub_te, _ = _fit_and_predict_proba(
                    fam, tuned_fold[fam], prep_sub,
                    tr_df[fcols], y_tr, va_df[fcols], y_va, te_df[fcols], seed=seed_f
                )
                mc = compute_classification_metrics(y_te, p_sub_te)
                # Also regression log_r2 & residual r2 for same subset
                reg_sub = build_regressor(fam, seed=seed_f)
                X_rs_tr = prep_sub.transform_scaled(tr_df[fcols]) if fam == "mlp" else prep_sub.transform_imputed(tr_df[fcols])
                X_rs_te = prep_sub.transform_scaled(te_df[fcols]) if fam == "mlp" else prep_sub.transform_imputed(te_df[fcols])
                reg_sub.fit(X_rs_tr, y_log_tr)
                pred_sub_log = reg_sub.predict(X_rs_te)
                rm_sub = compute_regression_metrics(y_log_te, pred_sub_log)
                reg_sres = build_regressor(fam, seed=seed_f)
                reg_sres.fit(X_rs_tr, resid_tr)
                direct_res_r2_s = float(r2_score(resid_te, reg_sres.predict(X_rs_te)))

                cum_ablation_rows.append({
                    "test_chamber": te_ch, "feature_set": feat_set_name, "model": fam,
                    "roc_auc": mc["roc_auc"], "macro_f1": mc["macro_f1"],
                    "log_r2": rm_sub["r2"], "direct_resid_r2": direct_res_r2_s,
                })

        # --- 4. Label sensitivity across 20th, 30th, 40th percentiles ---
        for q_cut in (0.20, 0.30, 0.40):
            y_tr_q, [y_va_q, y_te_q], _ = derive_growth_alert_labels(tr_df, [va_df, te_df], quantile_deficit=q_cut)
            for fam in fams_cls:
                prep_q = prep_mask if fam == "mlp_mask" else prep_med
                _, p_q_te, _ = _fit_and_predict_proba(
                    fam, tuned_fold[fam], prep_q, X_tr_raw, y_tr_q, X_va_raw, y_va_q, X_te_raw, seed=seed_f
                )
                mq = compute_classification_metrics(y_te_q, p_q_te)
                mq.update({
                    "test_chamber": te_ch, "quantile": q_cut,
                    "test_pos_rate": float(y_te_q.mean()), "model": fam,
                })
                label_sens_rows.append(mq)

        # --- 6. Quality gate per-chamber clean FPR + fault severity + val-chosen threshold ---
        train_stds = np.maximum(np.nanstd(X_tr_raw.to_numpy(dtype=float), axis=0), 1e-6)
        # Gate threshold calibration on TRAIN + VALIDATION only (never touching test!)
        for z_th in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
            gate_z = SensorQualityGate(ALL_FEATURES, drift_z_thresh=z_th).fit(X_tr_raw)
            # Validation clean FPR and synthetic validation drift fault TPR
            va_clean_fail, _, _ = gate_z.inspect_batch(X_va_raw)
            X_va_drift, va_dmask = inject_sensor_noise_and_faults(X_va_raw, train_stds, drift_strength=3.0, seed=seed_f + 10)
            va_drift_fail, _, _ = gate_z.inspect_batch(X_va_drift)
            va_drift_tpr = float(va_drift_fail[va_dmask].mean()) if va_dmask.any() else float(va_drift_fail.mean())

            # Test clean FPR & test fault TPRs at this z_th
            # Note: update flag_drift comparison to respect gate_z.drift_z_thresh cleanly!
            te_clean_fail, _, _ = gate_z.inspect_batch(X_te_raw)
            X_te_d3, te_dmask3 = inject_sensor_noise_and_faults(X_te_raw, train_stds, drift_strength=3.0, seed=seed_f + 20)
            te_d3_fail, _, _ = gate_z.inspect_batch(X_te_d3)
            te_d3_tpr = float(te_d3_fail[te_dmask3].mean()) if te_dmask3.any() else float(te_d3_fail.mean())

            gate_sweep_raw_rows.append({
                "test_chamber": te_ch, "drift_z_thresh": z_th,
                "val_clean_fpr": float(va_clean_fail.mean()), "val_drift3_tpr": va_drift_tpr,
                "test_clean_fpr": float(te_clean_fail.mean()), "test_drift3_tpr": te_d3_tpr,
            })

        # Detailed fault breakdown with default SensorQualityGate (trained only on tr_df)
        gate_def = SensorQualityGate(ALL_FEATURES).fit(X_tr_raw)
        c_fail, _, c_sub = gate_def.inspect_batch(X_te_raw)
        gate_chamber_rows.append({
            "test_chamber": te_ch, "scenario": "clean", "flag_rate": float(c_fail.mean()),
            "missing_rate": float(c_sub["missing"].mean()), "out_of_range_rate": float(c_sub["out_of_range"].mean()),
            "stuck_rate": float(c_sub["stuck"].mean()), "drift_rate": float(c_sub["drift_or_spike"].mean()),
            "n_eval": len(X_te_raw),
        })

        # Stuck 10%, 25%, 50% (evaluated on weekly-spaced longitudinal sequence in te_df)
        seq_df = X_te_raw.sort_values("DAS").drop_duplicates(subset=["DAS"]).reset_index(drop=True)
        for sf in (0.10, 0.25, 0.50):
            # Ensure >= 2 rows stuck at 10% on short ~6-12 date sequence -> inject on seq_df or full sorted X_te_raw
            X_st, st_mask = inject_sensor_noise_and_faults(X_te_raw.sort_values("DAS").reset_index(drop=True), train_stds, stuck_fraction=sf, seed=seed_f + int(sf * 100))
            st_fail, _, _ = gate_def.inspect_batch(X_st)
            gate_chamber_rows.append({
                "test_chamber": te_ch, "scenario": f"stuck_{int(sf*100)}pct",
                "flag_rate": float(st_fail[st_mask].mean()) if st_mask.any() else float(st_fail.mean()),
                "missing_rate": 0.0, "out_of_range_rate": 0.0, "stuck_rate": 0.0, "drift_rate": 0.0,
                "n_eval": int(st_mask.sum()),
            })

        # Drift magnitudes: 1.5, 2.0, 3.0, 4.0, 6.0 std
        for d_mag in (1.5, 2.0, 3.0, 4.0, 6.0):
            X_dr, dr_mask = inject_sensor_noise_and_faults(X_te_raw, train_stds, drift_strength=d_mag, seed=seed_f + int(d_mag * 10))
            dr_fail, _, _ = gate_def.inspect_batch(X_dr)
            gate_chamber_rows.append({
                "test_chamber": te_ch, "scenario": f"drift_{d_mag:.1f}std",
                "flag_rate": float(dr_fail[dr_mask].mean()) if dr_mask.any() else float(dr_fail.mean()),
                "missing_rate": 0.0, "out_of_range_rate": 0.0, "stuck_rate": 0.0, "drift_rate": 0.0,
                "n_eval": int(dr_mask.sum()),
            })

        # Out-of-range fault
        X_oor = X_te_raw.copy().reset_index(drop=True)
        X_oor["tair_7d_mean"] = 60.0
        oor_fail, _, _ = gate_def.inspect_batch(X_oor)
        gate_chamber_rows.append({
            "test_chamber": te_ch, "scenario": "out_of_range",
            "flag_rate": float(oor_fail.mean()),
            "missing_rate": 0.0, "out_of_range_rate": 0.0, "stuck_rate": 0.0, "drift_rate": 0.0,
            "n_eval": len(X_oor),
        })

        # Block missingness at 20%, 40%, 60%
        for br in (0.20, 0.40, 0.60):
            X_bm = inject_missingness(X_te_raw, rate=br, mechanism="block_drop", seed=seed_f + int(br * 100))
            bm_fail, _, _ = gate_def.inspect_batch(X_bm)
            row_miss = X_bm.isna().any(axis=1).to_numpy()
            gate_chamber_rows.append({
                "test_chamber": te_ch, "scenario": f"block_missing_{int(br*100)}pct",
                "flag_rate": float(bm_fail[row_miss].mean()) if row_miss.any() else float(bm_fail.mean()),
                "missing_rate": 0.0, "out_of_range_rate": 0.0, "stuck_rate": 0.0, "drift_rate": 0.0,
                "n_eval": int(row_miss.sum()),
            })

        tick(f"LOCO chamber {fold_idx + 1}/7 ({te_ch})")

    # --- 7. Year Transfer & Leave-One-Year-Out with Confounding Ablations ---
    year_rows = []
    df21 = df[df["year"] == 2021].reset_index(drop=True)
    df22 = df[df["year"] == 2022].reset_index(drop=True)
    ch21 = sorted(df21["chamber_id"].unique().tolist())
    ch22 = sorted(df22["chamber_id"].unique().tolist())

    year_pairs = [
        ("2021_to_2022_all_train", df21[df21["chamber_id"].isin(ch21[:2])].reset_index(drop=True),
         df21[df21["chamber_id"] == ch21[2]].reset_index(drop=True), df22),
        ("2022_to_2021_all_train", df22[df22["chamber_id"].isin(ch22[:3])].reset_index(drop=True),
         df22[df22["chamber_id"] == ch22[3]].reset_index(drop=True), df21),
    ]
    # Also add Leave-One-Year-Out evaluated chamber-by-chamber in the held-out year
    for y_dir, y_tr_full, y_va, y_te_full in year_pairs:
        for ablation_name, fcols in [
            ("full_18", ALL_FEATURES),
            ("drop_density", [c for c in ALL_FEATURES if c != "density"]),
            ("drop_radiation", [c for c in ALL_FEATURES if c not in RADIATION_FEATURES]),
            ("drop_density_and_radiation", [c for c in ALL_FEATURES if c not in RADIATION_FEATURES + ["density"]]),
            ("drop_climate", [c for c in ALL_FEATURES if c not in CLIMATE_FEATURES]),
        ]:
            y_tr_lbl, [y_va_lbl, y_te_lbl], _ = derive_growth_alert_labels(y_tr_full, [y_va, y_te_full], quantile_deficit=0.30)
            prep_y = TrainOnlyPreprocessor("median", seed=base_seed).fit(y_tr_full[fcols])
            for fam in ("logreg", "rf", "hist_gb", "mlp"):
                _, p_te_y, _ = _fit_and_predict_proba(
                    fam,
                    {"n_estimators": 150, "max_depth": 6, "min_samples_leaf": 2} if fam == "rf" else (
                        {"hidden_dims": (64, 32), "lr": 3e-3, "dropout": 0.15, "epochs": 100} if fam == "mlp" else {}
                    ),
                    prep_y, y_tr_full[fcols], y_tr_lbl, y_va[fcols], y_va_lbl, y_te_full[fcols], seed=base_seed,
                )
                my = compute_classification_metrics(y_te_lbl, p_te_y)
                year_rows.append({
                    "direction": y_dir, "ablation": ablation_name, "model": fam,
                    "n_train": len(y_tr_full), "n_test": len(y_te_full),
                    "true_pos_rate": float(y_te_lbl.mean()),
                    "pred_pos_rate": float((p_te_y >= 0.5).mean()),
                    "roc_auc": my["roc_auc"],
                    "inverted_auc": 1.0 - my["roc_auc"],
                    "systematic_inversion": bool(my["roc_auc"] < 0.5),
                    "macro_f1": my["macro_f1"],
                    "balanced_accuracy": my["balanced_accuracy"],
                })
    tick("Year transfer & confounding ablations")

    # Correlation of cumulative features with DAS
    corr_rows = []
    for col in CUMULATIVE_FEATURES + ["density", "n_leaves", "rad_7d_mean"]:
        corr_rows.append({
            "feature": col,
            "pearson_with_DAS": float(df[col].corr(df["DAS"], method="pearson")),
            "spearman_with_DAS": float(df[col].corr(df["DAS"], method="spearman")),
        })
    tick("Cumulative correlation check")

    # Aggregate & build output DataFrames
    loco_cls_df = pd.DataFrame(loco_cls_rows)
    loco_reg_df = pd.DataFrame(loco_reg_rows)
    single_das_df = pd.DataFrame(single_das_rows)
    cum_ablation_df = pd.DataFrame(cum_ablation_rows)
    label_sens_df = pd.DataFrame(label_sens_rows)
    cost_cal_df = pd.DataFrame(cost_cal_rows)
    thresh_stab_df = pd.DataFrame(thresh_stab_rows)
    gate_chamber_df = pd.DataFrame(gate_chamber_rows)
    gate_sweep_df = pd.DataFrame(gate_sweep_raw_rows)
    gate_val_sel_rows = []
    for te_ch, grp in gate_sweep_df.groupby("test_chamber"):
        youden = grp["val_drift3_tpr"] - grp["val_clean_fpr"]
        best_row = grp.loc[youden.idxmax()]
        gate_val_sel_rows.append({
            "test_chamber": te_ch,
            "val_chosen_thresh": float(best_row["drift_z_thresh"]),
            "val_clean_fpr": float(best_row["val_clean_fpr"]),
            "val_drift3_tpr": float(best_row["val_drift3_tpr"]),
            "test_clean_fpr": float(best_row["test_clean_fpr"]),
            "test_drift3_tpr": float(best_row["test_drift3_tpr"]),
        })
    gate_val_sel_df = pd.DataFrame(gate_val_sel_rows)
    year_df = pd.DataFrame(year_rows)
    corr_df = pd.DataFrame(corr_rows)

    # Cluster-aware chamber-level bootstraps (n_boot=2000 over the 7 chambers!)
    chamber_boot_cls = _cluster_bootstrap_table(
        loco_cls_df, ["model"], ["roc_auc", "pr_auc", "macro_f1", "balanced_accuracy", "ece"], seed=base_seed
    )
    chamber_boot_reg = _cluster_bootstrap_table(
        loco_reg_df, ["model"], ["log_rmse", "log_mae", "log_r2", "fw_g_rmse", "fw_g_mae", "fw_g_r2", "r2_on_das_residual", "direct_resid_r2"], seed=base_seed
    )

    # Paired bootstrap difference: RF minus DAS-only on regression log_r2 and fw_g_r2 across 7 chambers
    rf_loco = loco_reg_df[loco_reg_df["model"] == "rf"].sort_values("test_chamber")
    das_loco = loco_reg_df[loco_reg_df["model"] == "das_only_gbr"].sort_values("test_chamber")
    diff_log_r2 = rf_loco["log_r2"].to_numpy() - das_loco["log_r2"].to_numpy()
    diff_fw_r2 = rf_loco["fw_g_r2"].to_numpy() - das_loco["fw_g_r2"].to_numpy()
    mu_dl, sd_dl, lo_dl, hi_dl = bootstrap_ci(diff_log_r2, n_boot=2000, seed=base_seed)
    mu_df, sd_df, lo_df, hi_df = bootstrap_ci(diff_fw_r2, n_boot=2000, seed=base_seed)
    rf_vs_das_df = pd.DataFrame([
        {"metric": "diff_log_r2_rf_minus_das", "mean": mu_dl, "std": sd_dl, "chamber_ci_lo": lo_dl, "chamber_ci_hi": hi_dl},
        {"metric": "diff_fw_g_r2_rf_minus_das", "mean": mu_df, "std": sd_df, "chamber_ci_lo": lo_df, "chamber_ci_hi": hi_df},
    ])

    # Summaries for controls
    single_das_summary = _cluster_bootstrap_table(
        single_das_df, ["control"], ["roc_auc", "macro_f1", "balanced_accuracy"], seed=base_seed
    )
    cum_summary = _cluster_bootstrap_table(
        cum_ablation_df, ["feature_set", "model"], ["roc_auc", "macro_f1", "log_r2", "direct_resid_r2"], seed=base_seed
    )
    label_sens_summary = _cluster_bootstrap_table(
        label_sens_df, ["quantile", "model"], ["roc_auc", "macro_f1", "balanced_accuracy", "test_pos_rate"], seed=base_seed
    )
    cost_cal_summary = _cluster_bootstrap_table(
        cost_cal_df, ["model", "calibration", "cost_fn"],
        ["test_cost_tau_theory", "test_cost_default_05", "test_cost_always_alert", "test_cost_never_alert", "ece"], seed=base_seed
    )
    # Add tau_val mean for uncalibrated
    tau_val_summary = _cluster_bootstrap_table(
        thresh_stab_df, ["model", "cost_fn"], ["tau_val"], seed=base_seed
    )
    gate_scenario_summary = _cluster_bootstrap_table(
        gate_chamber_df, ["scenario"], ["flag_rate"], seed=base_seed
    )
    gate_sweep_summary = gate_sweep_df.groupby("drift_z_thresh")[
        ["val_clean_fpr", "val_drift3_tpr", "test_clean_fpr", "test_drift3_tpr"]
    ].agg(["mean", "std"]).reset_index()
    gate_sweep_summary.columns = [
        f"{a}_{b}" if b else a for a, b in gate_sweep_summary.columns
    ]
    tick("Cluster bootstraps & summaries")

    out_tables = {
        "controls_loco_classification": loco_cls_df,
        "controls_loco_regression": loco_reg_df,
        "controls_chamber_bootstrap_cls": chamber_boot_cls,
        "controls_chamber_bootstrap_reg": chamber_boot_reg,
        "controls_rf_vs_das": rf_vs_das_df,
        "controls_single_feature_das": single_das_df,
        "controls_single_feature_das_summary": single_das_summary,
        "controls_cumulative_ablation": cum_ablation_df,
        "controls_cumulative_ablation_summary": cum_summary,
        "controls_das_correlations": corr_df,
        "controls_label_sensitivity": label_sens_df,
        "controls_label_sensitivity_summary": label_sens_summary,
        "controls_cost_calibrated": cost_cal_df,
        "controls_cost_calibrated_summary": cost_cal_summary,
        "controls_threshold_stability": thresh_stab_df,
        "controls_threshold_stability_summary": tau_val_summary,
        "controls_quality_gate_chambers": gate_chamber_df,
        "controls_quality_gate_summary": gate_scenario_summary,
        "controls_quality_gate_sweep": gate_sweep_summary,
        "controls_quality_gate_val_selected": gate_val_sel_df,
        "controls_year_transfer": year_df,
    }

    for name, tbl in out_tables.items():
        tbl.to_csv(os.path.join(results_dir, f"{name}.csv"), index=False)

    elapsed = time.perf_counter() - t0
    with open(os.path.join(results_dir, "controls_hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "mode": "controls",
            "seed": base_seed,
            "elapsed_seconds": round(elapsed, 2),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }, f, indent=2)
    tick("Saved controls CSVs")
    return out_tables
