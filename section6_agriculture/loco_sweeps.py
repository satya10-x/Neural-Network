"""
loco_sweeps.py - Additive 7-chamber Leave-One-Chamber-Out (LOCO) missingness,
noise, imputation, and feature-group ablation sweeps with chamber-level
bootstrap 95% confidence intervals, plus 5 new LOCO figures saved under
new filenames without modifying any existing result rows or plots.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Callable, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from controls import _cluster_bootstrap_table, _make_loco_folds
from data import (
    ALL_FEATURES,
    FEATURE_GROUPS,
    TrainOnlyPreprocessor,
    derive_growth_alert_labels,
    load_tomato_sensor_dataset,
)
from experiments import _fit_and_predict_proba, tune_model_inside_train
from metrics import compute_classification_metrics
from missingness import inject_missingness, inject_sensor_noise_and_faults
from models import build_regressor

LOCO_FAMILIES = ["rf", "hist_gb", "mlp", "mlp_mask"]
MODEL_LABELS = {
    "rf": "Random Forest",
    "hist_gb": "HistGB",
    "mlp": "PyTorch MLP",
    "mlp_mask": "MLP + Mask",
}
MODEL_COLORS = {
    "rf": "#10b981",
    "hist_gb": "#f59e0b",
    "mlp": "#ef4444",
    "mlp_mask": "#8b5cf6",
}


def run_loco_sweeps(
    base_seed: int = 42,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Dict[str, pd.DataFrame]:
    """[MY IMPLEMENTATION] Run LOCO sweeps for RF, HistGB, MLP, MLP+Mask across all 7 chambers."""
    t0 = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    df = load_tomato_sensor_dataset()
    loco_folds = _make_loco_folds(df)

    miss_rates = [0.0, 0.10, 0.20, 0.40]
    miss_mechs = ["mcar", "mar", "mnar", "sensor_fail", "block_drop"]
    noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5]

    total_steps = len(loco_folds) + 2
    done = 0

    def tick(msg: str):
        nonlocal done
        done += 1
        if progress_cb:
            progress_cb(done, total_steps, msg)

    miss_rows = []
    noise_rows = []
    imp_rows = []
    abl_rows = []

    # Pooled LOCO out-of-chamber predictions across all 7 chambers (465 samples)
    pooled_y_cls: List[np.ndarray] = []
    pooled_y_fw: List[np.ndarray] = []
    pooled_probs: Dict[str, List[np.ndarray]] = {f: [] for f in LOCO_FAMILIES}
    pooled_reg_fw: Dict[str, List[np.ndarray]] = {f: [] for f in ("rf", "hist_gb", "mlp")}

    for fold_idx, (te_ch, tr_df, va_df, te_df) in enumerate(loco_folds):
        seed_f = base_seed + fold_idx
        y_tr, [y_va, y_te], _ = derive_growth_alert_labels(tr_df, [va_df, te_df], quantile_deficit=0.30)
        X_tr_raw, X_va_raw, X_te_raw = tr_df[ALL_FEATURES], va_df[ALL_FEATURES], te_df[ALL_FEATURES]

        pooled_y_cls.append(y_te)
        pooled_y_fw.append(te_df["fw_plant_g"].to_numpy())

        prep_med = TrainOnlyPreprocessor("median", seed=seed_f).fit(X_tr_raw)
        prep_mask = TrainOnlyPreprocessor("mask_zero", seed=seed_f).fit(X_tr_raw)
        prep_nat = TrainOnlyPreprocessor("native_nan", seed=seed_f).fit(X_tr_raw)

        # Mask-augmented training data so MLP+Mask learns to condition on missingness bits
        X_tr_aug_frames = [X_tr_raw]
        y_tr_aug_list = [y_tr]
        for r_aug in (0.15, 0.30):
            X_tr_aug_frames.append(
                inject_missingness(X_tr_raw, rate=r_aug, mechanism="mcar", seed=seed_f + int(r_aug * 100))
            )
            y_tr_aug_list.append(y_tr)
        X_tr_aug_df = pd.concat(X_tr_aug_frames, ignore_index=True)
        y_tr_aug = np.concatenate(y_tr_aug_list)

        # Equal-budget CV tuning inside the 5 training chambers
        tuned: Dict[str, dict] = {}
        fitted_clean: Dict[str, tuple] = {}
        for fam in LOCO_FAMILIES:
            best_p, _ = tune_model_inside_train(
                fam, tr_df, ALL_FEATURES, y_tr, seed=seed_f, mlp_epochs_cap=100
            )
            tuned[fam] = best_p
            if fam == "hist_gb":
                p_use, tr_in, y_in = prep_nat, X_tr_raw, y_tr
            elif fam == "mlp_mask":
                p_use, tr_in, y_in = prep_mask, X_tr_aug_df, y_tr_aug
            else:
                p_use, tr_in, y_in = prep_med, X_tr_raw, y_tr

            clf_f, p_clean_te, _ = _fit_and_predict_proba(
                fam, best_p, p_use, tr_in, y_in, X_va_raw, y_va, X_te_raw, seed=seed_f
            )
            fitted_clean[fam] = (clf_f, p_use)
            pooled_probs[fam].append(p_clean_te)

        # LOCO continuous regression predictions for parity plot
        y_log_tr = tr_df["log_fw"].to_numpy()
        for r_fam in ("rf", "hist_gb", "mlp"):
            reg = build_regressor(r_fam, seed=seed_f)
            if r_fam == "mlp":
                reg.fit(prep_med.transform_scaled(X_tr_raw), y_log_tr)
                p_log = reg.predict(prep_med.transform_scaled(X_te_raw))
            else:
                reg.fit(prep_med.transform_imputed(X_tr_raw), y_log_tr)
                p_log = reg.predict(prep_med.transform_imputed(X_te_raw))
            pooled_reg_fw[r_fam].append(np.expm1(np.clip(p_log, 0.0, 8.0)))

        # 1. LOCO Missingness Sweep
        for mech in miss_mechs:
            for rate in miss_rates:
                X_te_cor = inject_missingness(
                    X_te_raw, rate=rate, mechanism=mech, seed=seed_f + int(rate * 100)
                )
                for fam, (clf_f, p_use) in fitted_clean.items():
                    if fam in ("mlp", "mlp_mask"):
                        X_ev = p_use.transform_scaled(X_te_cor, add_mask=(fam == "mlp_mask"))
                    else:
                        X_ev = p_use.transform_imputed(X_te_cor)
                    p_ev = clf_f.predict_proba(X_ev)[:, 1]
                    met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                    met.update({
                        "test_chamber": te_ch, "model": fam,
                        "mechanism": mech, "missing_rate": rate,
                    })
                    miss_rows.append(met)

        # 2. LOCO Noise & Sensor Fault Sweep
        train_stds = np.maximum(np.nanstd(X_tr_raw.to_numpy(dtype=float), axis=0), 1e-6)
        for sigma in noise_sigmas:
            X_te_n, _ = inject_sensor_noise_and_faults(
                X_te_raw, train_stds, noise_sigma=sigma, seed=seed_f + int(sigma * 10)
            )
            for fam, (clf_f, p_use) in fitted_clean.items():
                if fam in ("mlp", "mlp_mask"):
                    X_ev = p_use.transform_scaled(X_te_n, add_mask=(fam == "mlp_mask"))
                else:
                    X_ev = p_use.transform_imputed(X_te_n)
                met = compute_classification_metrics(y_te, clf_f.predict_proba(X_ev)[:, 1], threshold=0.5)
                met.update({
                    "test_chamber": te_ch, "model": fam,
                    "fault_type": "gaussian_noise", "severity": sigma,
                })
                noise_rows.append(met)

        for fault_name, kw in [
            ("drift_2std", {"drift_strength": 2.0}),
            ("drift_4std", {"drift_strength": 4.0}),
            ("stuck_50pct", {"stuck_fraction": 0.50}),
        ]:
            X_te_f, _ = inject_sensor_noise_and_faults(X_te_raw, train_stds, seed=seed_f + 77, **kw)
            for fam, (clf_f, p_use) in fitted_clean.items():
                if fam in ("mlp", "mlp_mask"):
                    X_ev = p_use.transform_scaled(X_te_f, add_mask=(fam == "mlp_mask"))
                else:
                    X_ev = p_use.transform_imputed(X_te_f)
                met = compute_classification_metrics(y_te, clf_f.predict_proba(X_ev)[:, 1], threshold=0.5)
                met.update({
                    "test_chamber": te_ch, "model": fam,
                    "fault_type": fault_name, "severity": 1.0,
                })
                noise_rows.append(met)

        # 3. LOCO Imputation-Method Sweep (20% MCAR & 20% MNAR)
        for mech in ("mcar", "mnar"):
            X_te_20 = inject_missingness(X_te_raw, rate=0.20, mechanism=mech, seed=seed_f + 33)
            for strat in ("mean", "median", "knn", "iterative", "mask_zero", "native_nan"):
                if strat == "native_nan":
                    eval_fams = ["hist_gb"]
                elif strat == "mask_zero":
                    eval_fams = ["mlp_mask"]
                else:
                    eval_fams = ["rf", "mlp"]

                prep_s = TrainOnlyPreprocessor(strat, seed=seed_f).fit(X_tr_raw)
                for fam in eval_fams:
                    tr_in = X_tr_aug_df if fam == "mlp_mask" else X_tr_raw
                    y_in = y_tr_aug if fam == "mlp_mask" else y_tr
                    _, p_ev, _ = _fit_and_predict_proba(
                        fam, tuned[fam], prep_s, tr_in, y_in, X_va_raw, y_va, X_te_20, seed=seed_f
                    )
                    met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                    met.update({
                        "test_chamber": te_ch, "mechanism": mech,
                        "imputation": strat, "model": fam,
                    })
                    imp_rows.append(met)

        # 4. LOCO Feature-Group & Control Ablations (for all 4 families)
        for grp_name in ("climate", "radiation", "canopy"):
            kept = [c for c in ALL_FEATURES if c not in FEATURE_GROUPS[grp_name]]
            prep_sub_med = TrainOnlyPreprocessor("median", seed=seed_f).fit(tr_df[kept])
            prep_sub_mask = TrainOnlyPreprocessor("mask_zero", seed=seed_f).fit(tr_df[kept])
            for fam in LOCO_FAMILIES:
                p_sub = prep_sub_mask if fam == "mlp_mask" else prep_sub_med
                _, p_ev, _ = _fit_and_predict_proba(
                    fam, tuned[fam], p_sub, tr_df[kept], y_tr, va_df[kept], y_va, te_df[kept], seed=seed_f
                )
                met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
                met.update({"test_chamber": te_ch, "ablation": f"drop_{grp_name}", "model": fam})
                abl_rows.append(met)

        for fam in LOCO_FAMILIES:
            p_sub = prep_mask if fam == "mlp_mask" else prep_med
            _, p_ev, _ = _fit_and_predict_proba(
                fam, tuned[fam], p_sub, X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw,
                seed=seed_f, use_class_weight=False
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"test_chamber": te_ch, "ablation": "no_class_weight", "model": fam})
            abl_rows.append(met)

        X_te_mnar20 = inject_missingness(X_te_raw, rate=0.20, mechanism="mnar", seed=seed_f + 55)
        for use_mask, fam_m, p_m, lbl in [
            (False, "mlp", prep_med, "no_mask_indicator_mnar20"),
            (True, "mlp_mask", prep_mask, "with_mask_indicator_mnar20"),
        ]:
            _, p_ev, _ = _fit_and_predict_proba(
                fam_m, tuned[fam_m], p_m, X_tr_aug_df, y_tr_aug, X_va_raw, y_va, X_te_mnar20, seed=seed_f
            )
            met = compute_classification_metrics(y_te, p_ev, threshold=0.5)
            met.update({"test_chamber": te_ch, "ablation": lbl, "model": fam_m})
            abl_rows.append(met)

        tick(f"LOCO sweeps chamber {fold_idx + 1}/7 ({te_ch})")

    # Build DataFrames and Chamber-Cluster Bootstrap CIs (n_boot=2000 over 7 chambers!)
    miss_df = pd.DataFrame(miss_rows)
    noise_df = pd.DataFrame(noise_rows)
    imp_df = pd.DataFrame(imp_rows)
    abl_df = pd.DataFrame(abl_rows)

    miss_sum = _cluster_bootstrap_table(
        miss_df, ["model", "mechanism", "missing_rate"],
        ["macro_f1", "roc_auc", "pr_auc", "balanced_accuracy", "ece"], seed=base_seed,
    )
    noise_sum = _cluster_bootstrap_table(
        noise_df, ["model", "fault_type", "severity"],
        ["macro_f1", "roc_auc", "balanced_accuracy", "ece"], seed=base_seed,
    )
    imp_sum = _cluster_bootstrap_table(
        imp_df, ["mechanism", "imputation", "model"],
        ["macro_f1", "roc_auc", "balanced_accuracy"], seed=base_seed,
    )
    abl_sum = _cluster_bootstrap_table(
        abl_df, ["ablation", "model"],
        ["macro_f1", "roc_auc", "balanced_accuracy"], seed=base_seed,
    )

    out_tables = {
        "loco_missingness_sweep": miss_df,
        "loco_missingness_summary": miss_sum,
        "loco_noise_sweep": noise_df,
        "loco_noise_summary": noise_sum,
        "loco_imputation_sweep": imp_df,
        "loco_imputation_summary": imp_sum,
        "loco_ablations_sweep": abl_df,
        "loco_ablations_summary": abl_sum,
    }
    for name, tbl in out_tables.items():
        tbl.to_csv(os.path.join(results_dir, f"{name}.csv"), index=False)

    cache_dict = {
        "y_test_cls": np.concatenate(pooled_y_cls),
        "y_test_fw": np.concatenate(pooled_y_fw),
    }
    for fam in LOCO_FAMILIES:
        cache_dict[f"prob_{fam}"] = np.concatenate(pooled_probs[fam])
    for r_fam in ("rf", "hist_gb", "mlp"):
        cache_dict[f"reg_pred_g_{r_fam}"] = np.concatenate(pooled_reg_fw[r_fam])
    np.savez(os.path.join(results_dir, "loco_curves_predictions.npz"), **cache_dict)

    tick("Saved LOCO sweep CSVs & prediction caches")

    generate_loco_plots(results_dir)
    tick("Generated 5 LOCO headline plots")

    elapsed = time.perf_counter() - t0
    with open(os.path.join(results_dir, "loco_sweep_hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "mode": "loco_sweeps",
            "seed": base_seed,
            "n_chambers": len(loco_folds),
            "elapsed_seconds": round(elapsed, 2),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }, f, indent=2)

    return out_tables


def _savefig(fig: plt.Figure, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_loco_plots(results_dir: str) -> List[str]:
    """[MY IMPLEMENTATION] Generate 5 new headline figures strictly from LOCO CSVs with chamber error bars."""
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    saved: List[str] = []

    npz = np.load(os.path.join(results_dir, "loco_curves_predictions.npz"))
    y_true = npz["y_test_cls"]
    y_fw = npz["y_test_fw"]

    cls_boot = pd.read_csv(os.path.join(results_dir, "controls_chamber_bootstrap_cls.csv"))
    reg_boot = pd.read_csv(os.path.join(results_dir, "controls_chamber_bootstrap_reg.csv"))

    # 1. plot_loco_roc_pr.png (pooled out-of-chamber curves + chamber mean +- std in legend!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for fam in LOCO_FAMILIES:
        p = npz[f"prob_{fam}"]
        fpr, tpr, _ = roc_curve(y_true, p)
        prec, rec, _ = precision_recall_curve(y_true, p)
        row_c = cls_boot[cls_boot["model"] == fam].iloc[0]
        ax1.plot(
            fpr, tpr, color=MODEL_COLORS[fam], lw=2,
            label=f"{MODEL_LABELS[fam]} (LOCO AUC={row_c['roc_auc_mean']:.3f}±{row_c['roc_auc_std']:.3f})",
        )
        ax2.plot(
            rec, prec, color=MODEL_COLORS[fam], lw=2,
            label=f"{MODEL_LABELS[fam]} (LOCO PR={row_c['pr_auc_mean']:.3f}±{row_c['pr_auc_std']:.3f})",
        )
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("LOCO ROC Curve (7 Chambers, N=465 Out-of-Chamber Samples)")
    ax1.legend(fontsize=7.5)
    ax2.axhline(float(y_true.mean()), color="k", linestyle="--", lw=1, label="Base rate")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("LOCO Precision-Recall Curve (7 Chambers)")
    ax2.legend(fontsize=7.5)
    saved.append(_savefig(fig, results_dir, "plot_loco_roc_pr.png"))

    # 2. plot_loco_parity.png (out-of-chamber parity + chamber R^2 +- std)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for fam, marker in [("rf", "o"), ("mlp", "^"), ("hist_gb", "s")]:
        row_r = reg_boot[reg_boot["model"] == fam].iloc[0]
        ax.scatter(
            y_fw, npz[f"reg_pred_g_{fam}"], alpha=0.50, s=22, marker=marker,
            color=MODEL_COLORS[fam],
            label=f"{MODEL_LABELS[fam]} (FW R²={row_r['fw_g_r2_mean']:.3f}±{row_r['fw_g_r2_std']:.3f})",
        )
    mx = max(float(y_fw.max()), float(npz["reg_pred_g_rf"].max()), float(npz["reg_pred_g_mlp"].max()))
    ax.plot([0, mx], [0, mx], "k--", lw=1.2, label="1:1 ideal")
    ax.set_xlabel("Actual Fresh Biomass FW (g/plant)")
    ax.set_ylabel("LOCO Predicted Fresh Biomass FW (g/plant)")
    ax.set_title("LOCO Fresh Biomass Parity Across All 7 Unseen Chambers")
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_loco_parity.png"))

    # 3. plot_loco_missingness.png (chamber mean +- 95% CI / std across 5 mechanisms)
    msum = pd.read_csv(os.path.join(results_dir, "loco_missingness_summary.csv"))
    mechs = msum["mechanism"].unique().tolist()
    fig, axes = plt.subplots(1, len(mechs), figsize=(3.4 * len(mechs), 3.6), sharey=True)
    for ax, mech in zip(axes, mechs):
        sub = msum[msum["mechanism"] == mech]
        for fam in LOCO_FAMILIES:
            fsub = sub[sub["model"] == fam].sort_values("missing_rate")
            y = fsub["roc_auc_mean"].to_numpy()
            yerr_lo = np.maximum(0.0, y - fsub["roc_auc_chamber_ci_lo"].to_numpy())
            yerr_hi = np.maximum(0.0, fsub["roc_auc_chamber_ci_hi"].to_numpy() - y)
            ax.errorbar(
                fsub["missing_rate"] * 100, y, yerr=[yerr_lo, yerr_hi],
                marker="o", capsize=2.5, lw=1.8, color=MODEL_COLORS[fam],
                label=MODEL_LABELS[fam],
            )
        ax.set_title(mech.upper())
        ax.set_xlabel("Missing Rate (%)")
        ax.set_ylim(0.30, 1.0)
        if mech == mechs[0]:
            ax.set_ylabel("LOCO ROC-AUC (mean & 95% chamber CI)")
    axes[-1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("LOCO ROC-AUC vs Missingness Rate by Mechanism (7 Chambers)", y=1.03)
    saved.append(_savefig(fig, results_dir, "plot_loco_missingness.png"))

    # 4. plot_loco_cost_vs_ratio.png (RF tau_theory vs always_alert vs never_alert vs default_0.5 with chamber error bars)
    csum = pd.read_csv(os.path.join(results_dir, "controls_cost_calibrated_summary.csv"))
    rf_u = csum[(csum["model"] == "rf") & (csum["calibration"] == "uncalibrated")].sort_values("cost_fn")
    rf_p = csum[(csum["model"] == "rf") & (csum["calibration"] == "platt_val")].sort_values("cost_fn")
    ratios = rf_u["cost_fn"].to_numpy()
    x = np.arange(len(ratios))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))

    def _plot_series(df_s, col_prefix, label, color, offset, w=0.18):
        mu = df_s[f"{col_prefix}_mean"].to_numpy()
        lo = np.maximum(0.0, mu - df_s[f"{col_prefix}_chamber_ci_lo"].to_numpy())
        hi = np.maximum(0.0, df_s[f"{col_prefix}_chamber_ci_hi"].to_numpy() - mu)
        ax.bar(x + offset, mu, w, yerr=[lo, hi], capsize=2.5, color=color, alpha=0.9, label=label)

    _plot_series(rf_u, "test_cost_always_alert", "Always-Alert", "#64748b", -0.27)
    _plot_series(rf_u, "test_cost_never_alert", "Never-Alert", "#cbd5e1", -0.09)
    _plot_series(rf_u, "test_cost_tau_theory", "RF Uncal (tau_theory)", "#10b981", +0.09)
    _plot_series(rf_p, "test_cost_tau_theory", "RF Platt-Val (tau_theory)", "#3b82f6", +0.27)
    ax.set_xticks(x)
    ax.set_xticklabels([f"C_FN/C_FP = {int(r)}" for r in ratios])
    ax.set_ylabel("LOCO Mean Test Cost per Sample (95% chamber CI)")
    ax.set_title("LOCO Cost vs FN/FP Ratio (7 Chambers)")
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_loco_cost_vs_ratio.png"))

    # 5. plot_loco_quality_gate.png (Detection rate by fault type & severity, chamber 95% CI)
    qg = pd.read_csv(os.path.join(results_dir, "controls_quality_gate_summary.csv"))
    order = [
        "clean",
        "stuck_10pct", "stuck_25pct", "stuck_50pct",
        "drift_1.5std", "drift_2.0std", "drift_3.0std", "drift_4.0std", "drift_6.0std",
        "block_missing_20pct", "block_missing_40pct", "block_missing_60pct",
        "out_of_range",
    ]
    qg = qg.set_index("scenario").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y_pos = np.arange(len(qg))
    vals = qg["flag_rate_mean"].to_numpy()
    err_lo = np.maximum(0.0, vals - qg["flag_rate_chamber_ci_lo"].to_numpy())
    err_hi = np.maximum(0.0, qg["flag_rate_chamber_ci_hi"].to_numpy() - vals)
    colors = ["#ef4444" if s == "clean" else "#2563eb" for s in qg["scenario"]]
    ax.barh(y_pos, vals, xerr=[err_lo, err_hi], capsize=2.5, color=colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(qg["scenario"])
    ax.set_xlabel("LOCO Flag / Detection Rate (mean & 95% chamber CI)")
    ax.set_title("LOCO Quality Gate Clean FPR vs Fault Detection by Severity (7 Chambers)")
    ax.set_xlim(0.0, 1.05)
    saved.append(_savefig(fig, results_dir, "plot_loco_quality_gate.png"))

    return saved
