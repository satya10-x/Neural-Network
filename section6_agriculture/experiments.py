"""
experiments.py - Full experimental benchmark suite for Section 6:
  - Equal-budget 3-fold GroupKFold CV tuning strictly inside training chambers
  - Clean classification (with Majority, Single-Feature, Shuffled controls)
  - Clean regression predicting actual fresh crop biomass (FW Whole plants calc)
  - Missingness sweep (rates x 5 mechanisms)
  - Sensor noise, drift, and stuck-at fault sweep
  - Imputation strategy comparison
  - Hyperparameter & decision-threshold study
  - Feature-group, mask-indicator, and class-weight ablations
  - Cross-year, cross-cultivar, and clean->corrupted generalization
  - Cost-sensitive threshold optimization, quality-gate validation, and coverage curves
  - Permutation feature importance on held-out test chambers
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from data import (
    ALL_FEATURES,
    FEATURE_GROUPS,
    TrainOnlyPreprocessor,
    derive_growth_alert_labels,
    load_tomato_sensor_dataset,
    make_chamber_split,
    make_generalization_splits,
    run_label_audit,
)
from decision_support import (
    SensorQualityGate,
    coverage_accuracy_curve,
    evaluate_cost_on_test,
    optimize_cost_threshold,
)
from metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_regression_metrics,
)
from missingness import inject_missingness, inject_sensor_noise_and_faults
from models import build_classifier, build_regressor

# Equal tuning budget: exactly 6 candidate hyperparameter settings per model family.
TUNING_GRIDS: Dict[str, List[dict]] = {
    "logreg": [
        {"C": 0.05}, {"C": 0.1}, {"C": 0.5}, {"C": 1.0}, {"C": 3.0}, {"C": 10.0}
    ],
    "rf": [
        {"n_estimators": 100, "max_depth": 4, "min_samples_leaf": 2},
        {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 180, "max_depth": 4, "min_samples_leaf": 3},
        {"n_estimators": 180, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 180, "max_depth": None, "min_samples_leaf": 2},
    ],
    "hist_gb": [
        {"max_iter": 80, "max_depth": 3, "learning_rate": 0.05},
        {"max_iter": 120, "max_depth": 3, "learning_rate": 0.10},
        {"max_iter": 120, "max_depth": 4, "learning_rate": 0.05},
        {"max_iter": 150, "max_depth": 4, "learning_rate": 0.08},
        {"max_iter": 150, "max_depth": 6, "learning_rate": 0.05},
        {"max_iter": 180, "max_depth": 3, "learning_rate": 0.03},
    ],
    "mlp": [
        {"hidden_dims": (32,), "lr": 3e-3, "dropout": 0.10, "epochs": 100},
        {"hidden_dims": (64,), "lr": 3e-3, "dropout": 0.15, "epochs": 100},
        {"hidden_dims": (64, 32), "lr": 3e-3, "dropout": 0.15, "epochs": 110},
        {"hidden_dims": (64, 32), "lr": 1e-3, "dropout": 0.10, "epochs": 130},
        {"hidden_dims": (128, 64), "lr": 2e-3, "dropout": 0.20, "epochs": 110},
        {"hidden_dims": (64, 32, 16), "lr": 2e-3, "dropout": 0.15, "epochs": 110},
    ],
}


def _fit_and_predict_proba(
    family: str,
    params: dict,
    prep: TrainOnlyPreprocessor,
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_df: pd.DataFrame,
    y_va: np.ndarray,
    X_eval_df: pd.DataFrame,
    seed: int = 42,
    use_class_weight: bool = True,
):
    """[MY IMPLEMENTATION] Prepare family-appropriate inputs, fit model, and predict P(y=1)."""
    add_mask = family == "mlp_mask"
    clf = build_classifier(family, params, seed=seed, use_class_weight=use_class_weight)

    if family in ("mlp", "mlp_mask"):
        X_tr_in = prep.transform_scaled(X_tr_df, add_mask=add_mask)
        X_va_in = prep.transform_scaled(X_va_df, add_mask=add_mask)
        X_ev_in = prep.transform_scaled(X_eval_df, add_mask=add_mask)
        clf.fit(X_tr_in, y_tr, X_val=X_va_in, y_val=y_va)
        return clf, clf.predict_proba(X_ev_in)[:, 1], clf.predict_proba(X_va_in)[:, 1]

    if family == "hist_gb" and prep.strategy == "native_nan":
        X_tr_in = prep.transform_imputed(X_tr_df)
        X_va_in = prep.transform_imputed(X_va_df)
        X_ev_in = prep.transform_imputed(X_eval_df)
        clf.fit(X_tr_in, y_tr)
        return clf, clf.predict_proba(X_ev_in)[:, 1], clf.predict_proba(X_va_in)[:, 1]

    if family in ("rf", "hist_gb"):
        X_tr_in = prep.transform_imputed(X_tr_df)
        X_va_in = prep.transform_imputed(X_va_df)
        X_ev_in = prep.transform_imputed(X_eval_df)
        clf.fit(X_tr_in, y_tr)
        return clf, clf.predict_proba(X_ev_in)[:, 1], clf.predict_proba(X_va_in)[:, 1]

    # LogisticRegression uses standardized features
    X_tr_in = prep.transform_scaled(X_tr_df, add_mask=False)
    X_va_in = prep.transform_scaled(X_va_df, add_mask=False)
    X_ev_in = prep.transform_scaled(X_eval_df, add_mask=False)
    clf.fit(X_tr_in, y_tr)
    return clf, clf.predict_proba(X_ev_in)[:, 1], clf.predict_proba(X_va_in)[:, 1]


def tune_model_inside_train(
    family: str,
    train_df: pd.DataFrame,
    feature_cols: List[str],
    y_train: np.ndarray,
    seed: int = 42,
    mlp_epochs_cap: int | None = None,
) -> Tuple[dict, List[dict]]:
    """[MY IMPLEMENTATION] 3-fold GroupKFold CV inside training split (equal 6-config budget)."""
    base_family = "mlp" if family == "mlp_mask" else family
    grid = [dict(p) for p in TUNING_GRIDS[base_family]]
    if mlp_epochs_cap is not None and base_family == "mlp":
        for p in grid:
            p["epochs"] = min(p["epochs"], mlp_epochs_cap)

    n_groups = int(train_df["chamber_id"].nunique())
    n_splits = min(3, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    records = []
    best_score = -1.0
    best_params = grid[0]

    for cfg_idx, params in enumerate(grid):
        fold_aucs = []
        for tr_i, cv_i in gkf.split(train_df, y_train, groups=train_df["chamber_id"]):
            X_tr_f = train_df.iloc[tr_i][feature_cols]
            X_cv_f = train_df.iloc[cv_i][feature_cols]
            y_tr_f = y_train[tr_i]
            y_cv_f = y_train[cv_i]
            if len(np.unique(y_tr_f)) < 2 or len(np.unique(y_cv_f)) < 2:
                continue

            strat = "mask_zero" if family == "mlp_mask" else "median"
            prep = TrainOnlyPreprocessor(strategy=strat, seed=seed).fit(X_tr_f)
            _, p_cv, _ = _fit_and_predict_proba(
                family, params, prep, X_tr_f, y_tr_f, X_cv_f, y_cv_f, X_cv_f, seed=seed
            )
            fold_aucs.append(float(roc_auc_score(y_cv_f, p_cv)))

        mean_auc = float(np.mean(fold_aucs)) if fold_aucs else 0.5
        records.append({
            "family": family,
            "cfg_idx": cfg_idx,
            "params": str(params),
            "cv_roc_auc": mean_auc,
            "seed": seed,
        })
        if mean_auc > best_score:
            best_score = mean_auc
            best_params = params

    return best_params, records


def _summarize_with_ci(
    df: pd.DataFrame,
    group_cols: List[str],
    metric_cols: List[str],
    seed: int = 42,
) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Aggregate seed rows into mean, std, and 95% bootstrap CIs."""
    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_runs"] = len(grp)
        for m in metric_cols:
            if m in grp.columns:
                mu, sd, lo, hi = bootstrap_ci(grp[m].to_numpy(dtype=float), seed=seed)
                row[f"{m}_mean"] = mu
                row[f"{m}_std"] = sd
                row[f"{m}_ci_lo"] = lo
                row[f"{m}_ci_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def run_all_experiments(
    mode: str = "quick",
    base_seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
    out_dir: str | None = None,
) -> Dict[str, pd.DataFrame]:
    """[MY IMPLEMENTATION] Orchestrate all experiments and save results CSVs."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = out_dir if out_dir else os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    df = load_tomato_sensor_dataset()

    if mode == "quick":
        seeds = [base_seed, base_seed + 1]
        miss_rates = [0.0, 0.20, 0.40]
        miss_mechs = ["mcar", "mnar", "sensor_fail"]
        noise_sigmas = [0.0, 0.5, 1.0]
        mlp_ep = 65
        n_perm = 5
    elif mode == "medium":
        seeds = [base_seed + i for i in range(5)]
        miss_rates = [0.0, 0.10, 0.20, 0.40]
        miss_mechs = ["mcar", "mar", "mnar", "sensor_fail", "block_drop"]
        noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5]
        mlp_ep = 110
        n_perm = 10
    else:  # full
        seeds = [base_seed + i for i in range(7)]
        miss_rates = [0.0, 0.10, 0.20, 0.40]
        miss_mechs = ["mcar", "mar", "mnar", "sensor_fail", "block_drop"]
        noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5]
        mlp_ep = 140
        n_perm = 15

    # Step counter for clear live ETA tracking (5 ticks per seed + 3 global ticks)
    total_units = len(seeds) * 5 + 3
    done_units = 0

    def step_tick(label: str):
        nonlocal done_units
        done_units += 1
        if progress_cb:
            progress_cb(done_units, total_units, label)

    # 1. Label & Leak Audit
    audit_df = run_label_audit(df, out_csv=os.path.join(results_dir, "label_audit.csv"))
    step_tick("Label audit")

    # Storage lists
    tuning_rows = []
    clean_cls_rows = []
    clean_reg_rows = []
    miss_rows = []
    noise_rows = []
    imp_rows = []
    param_rows = []
    ablation_rows = []
    cost_rows = []
    gate_rows = []
    coverage_rows = []
    perm_rows = []

    # Cache test predictions from seed 0 for ROC/PR/Confusion/Calibration/Parity figures
    curve_cache: Dict[str, np.ndarray] = {}
    tuned_params_by_seed: Dict[int, Dict[str, dict]] = {}

    families_main = ["logreg", "rf", "hist_gb", "mlp", "mlp_mask"]

    for s_idx, seed in enumerate(seeds):
        tr_df, va_df, te_df = make_chamber_split(df, seed=seed)
        y_tr, [y_va, y_te], _ = derive_growth_alert_labels(tr_df, [va_df, te_df])

        X_tr_raw = tr_df[ALL_FEATURES]
        X_va_raw = va_df[ALL_FEATURES]
        X_te_raw = te_df[ALL_FEATURES]

        # A. Fair equal-budget 3-fold GroupKFold tuning inside train
        tuned_params: Dict[str, dict] = {}
        for fam in families_main:
            best_p, t_recs = tune_model_inside_train(
                fam, tr_df, ALL_FEATURES, y_tr, seed=seed, mlp_epochs_cap=mlp_ep
            )
            tuned_params[fam] = best_p
            tuning_rows.extend(t_recs)
        tuned_params_by_seed[seed] = tuned_params
        step_tick(f"Seed {seed}: CV tuning")

        # Fit default preprocessors on clean training split
        prep_med = TrainOnlyPreprocessor("median", seed=seed).fit(X_tr_raw)
        prep_mask = TrainOnlyPreprocessor("mask_zero", seed=seed).fit(X_tr_raw)

        # B. Clean Classification + Controls
        if s_idx == 0:
            curve_cache["y_test_cls"] = y_te
            curve_cache["y_test_logfw"] = te_df["log_fw"].to_numpy()
            curve_cache["y_test_fw"] = te_df["fw_plant_g"].to_numpy()

        for fam in families_main:
            prep = prep_mask if fam == "mlp_mask" else prep_med
            _, p_te, p_va = _fit_and_predict_proba(
                fam, tuned_params[fam], prep, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed
            )
            m_te = compute_classification_metrics(y_te, p_te, threshold=0.5)
            m_te.update({"seed": seed, "model": fam, "role": "model"})
            clean_cls_rows.append(m_te)

            if s_idx == 0:
                curve_cache[f"prob_{fam}"] = p_te

            # Cost-sensitive threshold optimization on VAL, evaluated on TEST
            for cost_fn in (2.0, 5.0, 10.0):
                opt = optimize_cost_threshold(y_va, p_va, cost_fp=1.0, cost_fn=cost_fn)
                ev_th = evaluate_cost_on_test(y_te, p_te, opt["tau_theory"], cost_fp=1.0, cost_fn=cost_fn)
                ev_va = evaluate_cost_on_test(y_te, p_te, opt["tau_val"], cost_fp=1.0, cost_fn=cost_fn)
                ev_05 = evaluate_cost_on_test(y_te, p_te, 0.50, cost_fp=1.0, cost_fn=cost_fn)
                cost_rows.append({
                    "seed": seed, "model": fam, "cost_fn": cost_fn, "cost_fp": 1.0,
                    "tau_theory": opt["tau_theory"], "tau_val": opt["tau_val"],
                    "test_cost_default_05": ev_05["mean_cost_per_sample"],
                    "test_cost_theory": ev_th["mean_cost_per_sample"],
                    "test_cost_val_tuned": ev_va["mean_cost_per_sample"],
                })

            # Coverage vs Accuracy curve (selective prediction) on clean test + quality gate
            if fam in ("rf", "hist_gb", "mlp_mask"):
                gate = SensorQualityGate(ALL_FEATURES).fit(X_tr_raw)
                g_fail, _, _ = gate.inspect_batch(X_te_raw)
                cov_df = coverage_accuracy_curve(y_te, p_te, threshold=0.5, gate_failed=g_fail)
                cov_df["seed"] = seed
                cov_df["model"] = fam
                coverage_rows.extend(cov_df.to_dict("records"))

            # Permutation importance on clean test split for primary tree & MLP models
            if fam in ("rf", "hist_gb", "mlp"):
                clf_fitted, _, _ = _fit_and_predict_proba(
                    fam, tuned_params[fam], prep, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed
                )
                X_eval_mat = (
                    prep.transform_scaled(X_te_raw)
                    if fam == "mlp"
                    else prep.transform_imputed(X_te_raw)
                )
                pi = permutation_importance(
                    clf_fitted,
                    X_eval_mat,
                    y_te,
                    scoring=lambda est, X_m, y_m: float(roc_auc_score(y_m, est.predict_proba(X_m)[:, 1])),
                    n_repeats=n_perm,
                    random_state=seed,
                )
                for f_idx, fname in enumerate(ALL_FEATURES):
                    perm_rows.append({
                        "seed": seed, "model": fam, "feature": fname,
                        "importance_mean": float(pi.importances_mean[f_idx]),
                        "importance_std": float(pi.importances_std[f_idx]),
                    })

        # Controls: Majority class, Single-best-feature (chosen on train CV), Shuffled-label
        p_maj = np.full(len(y_te), float(y_tr.mean()))
        m_maj = compute_classification_metrics(y_te, p_maj, threshold=0.5)
        m_maj.update({"seed": seed, "model": "majority_baseline", "role": "control"})
        clean_cls_rows.append(m_maj)

        best_1f = str(audit_df.iloc[0]["feature"])
        from sklearn.linear_model import LogisticRegression
        lr_1f = LogisticRegression(class_weight="balanced", random_state=seed)
        lr_1f.fit(prep_med.transform_scaled(X_tr_raw)[:, [ALL_FEATURES.index(best_1f)]], y_tr)
        p_1f = lr_1f.predict_proba(prep_med.transform_scaled(X_te_raw)[:, [ALL_FEATURES.index(best_1f)]])[:, 1]
        m_1f = compute_classification_metrics(y_te, p_1f, threshold=0.5)
        m_1f.update({"seed": seed, "model": f"single_feature_{best_1f}", "role": "control"})
        clean_cls_rows.append(m_1f)

        rng_shuf = np.random.default_rng(seed + 999)
        y_tr_shuf = rng_shuf.permutation(y_tr)
        _, p_shuf, _ = _fit_and_predict_proba(
            "rf", tuned_params["rf"], prep_med, X_tr_raw, y_tr_shuf, X_va_raw, y_va, X_te_raw, seed=seed
        )
        m_shuf = compute_classification_metrics(y_te, p_shuf, threshold=0.5)
        m_shuf.update({"seed": seed, "model": "shuffled_label_control", "role": "control"})
        clean_cls_rows.append(m_shuf)

        # Clean Regression predicting authentic log1p(fw_plant_g) and fw_plant_g
        y_reg_tr = tr_df["log_fw"].to_numpy()
        y_reg_te = te_df["log_fw"].to_numpy()
        y_reg_te_g = te_df["fw_plant_g"].to_numpy()
        for r_fam in ("ridge", "rf", "hist_gb", "mlp"):
            reg = build_regressor(r_fam, seed=seed)
            if r_fam in ("ridge", "mlp"):
                X_r_tr = prep_med.transform_scaled(X_tr_raw)
                X_r_te = prep_med.transform_scaled(X_te_raw)
            else:
                X_r_tr = prep_med.transform_imputed(X_tr_raw)
                X_r_te = prep_med.transform_imputed(X_te_raw)
            reg.fit(X_r_tr, y_reg_tr)
            pred_log = reg.predict(X_r_te)
            pred_g = np.expm1(np.clip(pred_log, 0.0, 8.0))
            rm_log = compute_regression_metrics(y_reg_te, pred_log)
            rm_g = compute_regression_metrics(y_reg_te_g, pred_g)
            clean_reg_rows.append({
                "seed": seed, "model": r_fam,
                "log_rmse": rm_log["rmse"], "log_mae": rm_log["mae"], "log_r2": rm_log["r2"],
                "fw_g_rmse": rm_g["rmse"], "fw_g_mae": rm_g["mae"], "fw_g_r2": rm_g["r2"],
            })
            if s_idx == 0 and r_fam in ("rf", "mlp"):
                curve_cache[f"reg_pred_g_{r_fam}"] = pred_g
        step_tick(f"Seed {seed}: Clean cls/reg/controls")

        # C. Missingness Sweep: models x rates x mechanisms
        prep_nat = TrainOnlyPreprocessor("native_nan", seed=seed).fit(X_tr_raw)
        # Train MLP+Mask on mixed clean + randomly masked training augmentation so mask bits are learned!
        rng_aug = np.random.default_rng(seed + 17)
        X_tr_aug_frames = [X_tr_raw]
        y_tr_aug_list = [y_tr]
        for r_aug in (0.15, 0.30):
            X_tr_aug_frames.append(inject_missingness(X_tr_raw, rate=r_aug, mechanism="mcar", seed=seed + int(r_aug * 100)))
            y_tr_aug_list.append(y_tr)
        X_tr_aug_df = pd.concat(X_tr_aug_frames, ignore_index=True)
        y_tr_aug = np.concatenate(y_tr_aug_list)

        # Fit models once cleanly per seed (plus mask-augmented MLP+Mask)
        fitted_clean = {}
        for fam in ("logreg", "rf", "hist_gb", "mlp"):
            p_use = prep_nat if fam == "hist_gb" else prep_med
            clf_f, _, _ = _fit_and_predict_proba(
                fam, tuned_params[fam], p_use, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed
            )
            fitted_clean[fam] = (clf_f, p_use)

        clf_mask, _, _ = _fit_and_predict_proba(
            "mlp_mask", tuned_params["mlp"], prep_mask,
            X_tr_aug_df, y_tr_aug, X_va_raw, y_va, X_te_raw, seed=seed
        )
        fitted_clean["mlp_mask"] = (clf_mask, prep_mask)

        for mech in miss_mechs:
            for rate in miss_rates:
                X_te_cor = inject_missingness(X_te_raw, rate=rate, mechanism=mech, seed=seed + int(rate * 100))
                for fam, (clf_f, p_use) in fitted_clean.items():
                    if fam in ("mlp", "mlp_mask"):
                        X_ev = p_use.transform_scaled(X_te_cor, add_mask=(fam == "mlp_mask"))
                    elif fam == "logreg":
                        X_ev = p_use.transform_scaled(X_te_cor, add_mask=False)
                    else:
                        X_ev = p_use.transform_imputed(X_te_cor)
                    p_ev = clf_f.predict_proba(X_ev)[:, 1]
                    met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                    met.update({"seed": seed, "model": fam, "mechanism": mech, "missing_rate": rate})
                    miss_rows.append(met)
        step_tick(f"Seed {seed}: Missingness sweep")

        # D. Sensor Noise, Drift & Stuck-at Fault Sweep + Quality Gate validation
        train_stds = np.maximum(np.nanstd(X_tr_raw.to_numpy(dtype=float), axis=0), 1e-6)
        gate = SensorQualityGate(ALL_FEATURES).fit(X_tr_raw)
        clean_fail, _, _ = gate.inspect_batch(X_te_raw)
        gate_rows.append({
            "seed": seed, "fault_type": "clean_fpr",
            "flag_rate": float(clean_fail.mean()), "n_rows": len(X_te_raw),
        })

        for sigma in noise_sigmas:
            X_te_n, _ = inject_sensor_noise_and_faults(
                X_te_raw, train_stds, noise_sigma=sigma, seed=seed + int(sigma * 10)
            )
            for fam, (clf_f, p_use) in fitted_clean.items():
                if fam in ("mlp", "mlp_mask"):
                    X_ev = p_use.transform_scaled(X_te_n, add_mask=(fam == "mlp_mask"))
                elif fam == "logreg":
                    X_ev = p_use.transform_scaled(X_te_n)
                else:
                    X_ev = p_use.transform_imputed(X_te_n)
                met = compute_classification_metrics(y_te, clf_f.predict_proba(X_ev)[:, 1], threshold=0.5)
                met.update({"seed": seed, "model": fam, "fault_type": "gaussian_noise", "severity": sigma})
                noise_rows.append(met)

        for fault_name, kw in [
            ("drift_2std", {"drift_strength": 2.0}),
            ("drift_4std", {"drift_strength": 4.0}),
            ("stuck_50pct", {"stuck_fraction": 0.50}),
        ]:
            X_te_f, corr_mask = inject_sensor_noise_and_faults(
                X_te_raw, train_stds, seed=seed + 77, **kw
            )
            f_fail, _, _ = gate.inspect_batch(X_te_f)
            caught = float(f_fail[corr_mask].mean()) if corr_mask.any() else float(f_fail.mean())
            gate_rows.append({
                "seed": seed, "fault_type": fault_name,
                "flag_rate": caught, "n_rows": int(corr_mask.sum()),
            })
            for fam, (clf_f, p_use) in fitted_clean.items():
                if fam in ("mlp", "mlp_mask"):
                    X_ev = p_use.transform_scaled(X_te_f, add_mask=(fam == "mlp_mask"))
                elif fam == "logreg":
                    X_ev = p_use.transform_scaled(X_te_f)
                else:
                    X_ev = p_use.transform_imputed(X_te_f)
                met = compute_classification_metrics(y_te, clf_f.predict_proba(X_ev)[:, 1], threshold=0.5)
                met.update({"seed": seed, "model": fam, "fault_type": fault_name, "severity": 1.0})
                noise_rows.append(met)
        step_tick(f"Seed {seed}: Noise/fault/gate sweep")

        # E. Imputation Method Comparison at 20% missing (MCAR and MNAR)
        for mech in ("mcar", "mnar"):
            X_te_20 = inject_missingness(X_te_raw, rate=0.20, mechanism=mech, seed=seed + 33)
            for strat in ("mean", "median", "knn", "iterative", "mask_zero", "native_nan"):
                if strat == "native_nan":
                    fams_to_eval = ["hist_gb"]
                elif strat == "mask_zero":
                    fams_to_eval = ["mlp_mask"]
                else:
                    fams_to_eval = ["logreg", "rf", "mlp"]

                prep_s = TrainOnlyPreprocessor(strat, seed=seed).fit(X_tr_raw)
                for fam in fams_to_eval:
                    tr_in = X_tr_aug_df if fam == "mlp_mask" else X_tr_raw
                    y_in = y_tr_aug if fam == "mlp_mask" else y_tr
                    _, p_ev, _ = _fit_and_predict_proba(
                        fam, tuned_params["mlp" if fam == "mlp_mask" else fam],
                        prep_s, tr_in, y_in, X_va_raw, y_va, X_te_20, seed=seed
                    )
                    met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                    met.update({"seed": seed, "mechanism": mech, "imputation": strat, "model": fam})
                    imp_rows.append(met)

        # F. Parameter Study (MLP architecture, RF depth, threshold sensitivity)
        for hdims, label in [((32,), "mlp_1x32"), ((64, 32), "mlp_2x64_32"), ((128, 64, 32), "mlp_3x128")]:
            p_cfg = {"hidden_dims": hdims, "lr": 3e-3, "dropout": 0.15, "epochs": mlp_ep}
            _, p_ev, _ = _fit_and_predict_proba(
                "mlp", p_cfg, prep_med, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"seed": seed, "study": "mlp_arch", "setting": label})
            param_rows.append(met)

        for depth, label in [(3, "rf_depth_3"), (6, "rf_depth_6"), (None, "rf_depth_none")]:
            p_cfg = {"n_estimators": 150, "max_depth": depth, "min_samples_leaf": 2}
            _, p_ev, _ = _fit_and_predict_proba(
                "rf", p_cfg, prep_med, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, seed=seed
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"seed": seed, "study": "rf_depth", "setting": label})
            param_rows.append(met)

        # G. Ablations: feature groups, mask indicator (at 20% MNAR), class weighting
        for grp_name in ("climate", "radiation", "canopy"):
            kept = [c for c in ALL_FEATURES if c not in FEATURE_GROUPS[grp_name]]
            prep_sub = TrainOnlyPreprocessor("median", seed=seed).fit(tr_df[kept])
            for fam in ("rf", "mlp"):
                _, p_ev, _ = _fit_and_predict_proba(
                    fam, tuned_params[fam], prep_sub, tr_df[kept], y_tr, va_df[kept], y_va, te_df[kept], seed=seed
                )
                met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                met.update({"seed": seed, "ablation": f"drop_{grp_name}", "model": fam})
                ablation_rows.append(met)

        # Class weighting off ablation
        for fam in ("rf", "mlp"):
            _, p_ev, _ = _fit_and_predict_proba(
                fam, tuned_params[fam], prep_med, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw,
                seed=seed, use_class_weight=False
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"seed": seed, "ablation": "no_class_weight", "model": fam})
            ablation_rows.append(met)

        # Mask indicator ablation at 20% MNAR (MLP without mask vs MLP with mask)
        X_te_mnar20 = inject_missingness(X_te_raw, rate=0.20, mechanism="mnar", seed=seed + 55)
        for use_mask, label in [(False, "no_mask_indicator_mnar20"), (True, "with_mask_indicator_mnar20")]:
            fam_m = "mlp_mask" if use_mask else "mlp"
            prep_m = prep_mask if use_mask else prep_med
            _, p_ev, _ = _fit_and_predict_proba(
                fam_m, tuned_params["mlp"], prep_m, X_tr_aug_df, y_tr_aug, X_va_raw, y_va, X_te_mnar20, seed=seed
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"seed": seed, "ablation": label, "model": "mlp"})
            ablation_rows.append(met)

        step_tick(f"Seed {seed}: Imputation/param/ablations")

    # H. Generalization Tests (Cross-year, Cross-cultivar, Clean->Corrupted)
    gen_rows = []
    gen_splits = make_generalization_splits(df)
    for g_name, (g_tr, g_va, g_te) in gen_splits.items():
        y_g_tr, [y_g_va, y_g_te], _ = derive_growth_alert_labels(g_tr, [g_va, g_te])
        # If cross-cultivar, drop cultivar_red constant column cleanly? Keeping ALL_FEATURES tests shift directly.
        prep_g = TrainOnlyPreprocessor("median", seed=base_seed).fit(g_tr[ALL_FEATURES])
        for fam in ("logreg", "rf", "hist_gb", "mlp"):
            _, p_ev, _ = _fit_and_predict_proba(
                fam, tuned_params_by_seed[base_seed][fam], prep_g,
                g_tr[ALL_FEATURES], y_g_tr, g_va[ALL_FEATURES], y_g_va, g_te[ALL_FEATURES], seed=base_seed
            )
            met = compute_classification_metrics(y_g_te, p_ev, threshold=0.5)
            met.update({"scenario": g_name, "model": fam})
            gen_rows.append(met)

    # Add Clean->Corrupted drop (averaged over 5 seeds from clean_cls vs 20% MNAR + 0.5 noise)
    for seed in seeds:
        tr_df, va_df, te_df = make_chamber_split(df, seed=seed)
        y_tr, [y_va, y_te], _ = derive_growth_alert_labels(tr_df, [va_df, te_df])
        prep_c = TrainOnlyPreprocessor("median", seed=seed).fit(tr_df[ALL_FEATURES])
        train_stds = np.maximum(np.nanstd(tr_df[ALL_FEATURES].to_numpy(dtype=float), axis=0), 1e-6)
        X_corr = inject_missingness(te_df[ALL_FEATURES], rate=0.20, mechanism="mnar", seed=seed + 88)
        X_corr, _ = inject_sensor_noise_and_faults(X_corr, train_stds, noise_sigma=0.5, seed=seed + 89)
        for fam in ("logreg", "rf", "hist_gb", "mlp"):
            _, p_ev, _ = _fit_and_predict_proba(
                fam, tuned_params_by_seed[seed][fam], prep_c,
                tr_df[ALL_FEATURES], y_tr, va_df[ALL_FEATURES], y_va, X_corr, seed=seed
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"scenario": f"clean_to_corrupted_seed{seed}", "model": fam})
            gen_rows.append(met)
    step_tick("Generalization scenarios")

    # Convert & summarize CSV tables
    tables: Dict[str, pd.DataFrame] = {
        "label_audit": audit_df,
        "tuning_cv": pd.DataFrame(tuning_rows),
        "clean_classification": pd.DataFrame(clean_cls_rows),
        "clean_regression": pd.DataFrame(clean_reg_rows),
        "missingness_sweep": pd.DataFrame(miss_rows),
        "noise_fault_sweep": pd.DataFrame(noise_rows),
        "imputation_study": pd.DataFrame(imp_rows),
        "parameter_study": pd.DataFrame(param_rows),
        "ablations": pd.DataFrame(ablation_rows),
        "generalization": pd.DataFrame(gen_rows),
        "decision_support_cost": pd.DataFrame(cost_rows),
        "decision_support_gate": pd.DataFrame(gate_rows),
        "decision_support_coverage": pd.DataFrame(coverage_rows),
        "permutation_importance": pd.DataFrame(perm_rows),
    }

    tables["clean_classification_summary"] = _summarize_with_ci(
        tables["clean_classification"],
        ["model", "role"],
        ["accuracy", "balanced_accuracy", "macro_f1", "precision_pos", "recall_pos", "roc_auc", "pr_auc", "brier", "ece"],
        seed=base_seed,
    )
    tables["clean_regression_summary"] = _summarize_with_ci(
        tables["clean_regression"],
        ["model"],
        ["log_rmse", "log_mae", "log_r2", "fw_g_rmse", "fw_g_mae", "fw_g_r2"],
        seed=base_seed,
    )
    tables["missingness_summary"] = _summarize_with_ci(
        tables["missingness_sweep"],
        ["model", "mechanism", "missing_rate"],
        ["macro_f1", "roc_auc", "pr_auc", "balanced_accuracy", "ece"],
        seed=base_seed,
    )
    tables["noise_fault_summary"] = _summarize_with_ci(
        tables["noise_fault_sweep"],
        ["model", "fault_type", "severity"],
        ["macro_f1", "roc_auc", "balanced_accuracy", "ece"],
        seed=base_seed,
    )
    tables["imputation_summary"] = _summarize_with_ci(
        tables["imputation_study"],
        ["mechanism", "imputation", "model"],
        ["macro_f1", "roc_auc", "balanced_accuracy"],
        seed=base_seed,
    )
    tables["ablations_summary"] = _summarize_with_ci(
        tables["ablations"],
        ["ablation", "model"],
        ["macro_f1", "roc_auc", "balanced_accuracy"],
        seed=base_seed,
    )
    tables["cost_summary"] = _summarize_with_ci(
        tables["decision_support_cost"],
        ["model", "cost_fn"],
        ["tau_theory", "tau_val", "test_cost_default_05", "test_cost_theory", "test_cost_val_tuned"],
        seed=base_seed,
    )
    tables["gate_summary"] = _summarize_with_ci(
        tables["decision_support_gate"],
        ["fault_type"],
        ["flag_rate"],
        seed=base_seed,
    )
    tables["permutation_importance_summary"] = _summarize_with_ci(
        tables["permutation_importance"],
        ["model", "feature"],
        ["importance_mean"],
        seed=base_seed,
    )

    for name, tbl in tables.items():
        tbl.to_csv(os.path.join(results_dir, f"{name}.csv"), index=False)

    np.savez(os.path.join(results_dir, "curves_predictions.npz"), **curve_cache)
    step_tick("Saved CSV tables and curve caches")
    return tables
