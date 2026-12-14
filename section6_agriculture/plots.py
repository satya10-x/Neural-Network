"""
plots.py - Generate 300-DPI publication figures into results/ strictly from saved CSVs
and curve prediction caches.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from metrics import expected_calibration_error

MODEL_LABELS = {
    "logreg": "Logistic Reg.",
    "rf": "Random Forest",
    "hist_gb": "HistGB",
    "mlp": "PyTorch MLP",
    "mlp_mask": "MLP + Mask",
    "ridge": "Ridge",
}

MODEL_COLORS = {
    "logreg": "#3b82f6",
    "rf": "#10b981",
    "hist_gb": "#f59e0b",
    "mlp": "#ef4444",
    "mlp_mask": "#8b5cf6",
}


def _savefig(fig: plt.Figure, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_plots(results_dir: str) -> list[str]:
    """[MY IMPLEMENTATION] Render all 12 Section 6 plots at 300 DPI."""
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    npz = np.load(os.path.join(results_dir, "curves_predictions.npz"))
    y_true = npz["y_test_cls"]
    clean_fams = [f for f in ("logreg", "rf", "hist_gb", "mlp", "mlp_mask") if f"prob_{f}" in npz]

    # 1. Confusion matrices (seed 0 representative test split)
    fig, axes = plt.subplots(1, len(clean_fams), figsize=(3.2 * len(clean_fams), 3.0))
    if len(clean_fams) == 1:
        axes = [axes]
    for ax, fam in zip(axes, clean_fams):
        p = npz[f"prob_{fam}"]
        cm = confusion_matrix(y_true, (p >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
        ax.set_title(MODEL_LABELS.get(fam, fam))
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Deficit"])
        ax.set_yticklabels(["Normal", "Deficit"])
        ax.set_xlabel("Predicted")
        if fam == clean_fams[0]:
            ax.set_ylabel("True")
    fig.suptitle("Confusion Matrices on Held-Out Test Chambers (Seed 42)", y=1.03)
    saved.append(_savefig(fig, results_dir, "plot_confusion_matrices.png"))

    # 2. ROC and Precision-Recall curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for fam in clean_fams:
        p = npz[f"prob_{fam}"]
        fpr, tpr, _ = roc_curve(y_true, p)
        ax1.plot(fpr, tpr, label=f"{MODEL_LABELS[fam]} (AUC={auc(fpr, tpr):.3f})",
                 color=MODEL_COLORS[fam], lw=2)
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax2.plot(rec, prec, label=f"{MODEL_LABELS[fam]} (AP={auc(rec, prec):.3f})",
                 color=MODEL_COLORS[fam], lw=2)
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve (Held-Out Chambers)")
    ax1.legend(fontsize=8)
    ax2.axhline(float(y_true.mean()), color="k", linestyle="--", lw=1, label="Base rate")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve (Held-Out Chambers)")
    ax2.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_roc_pr_curves.png"))

    # 3. Performance vs missing rate across mechanisms
    msum = pd.read_csv(os.path.join(results_dir, "missingness_summary.csv"))
    mechs = msum["mechanism"].unique().tolist()
    fig, axes = plt.subplots(1, len(mechs), figsize=(3.4 * len(mechs), 3.4), sharey=True)
    if len(mechs) == 1:
        axes = [axes]
    for ax, mech in zip(axes, mechs):
        sub = msum[msum["mechanism"] == mech]
        for fam in sub["model"].unique():
            fsub = sub[sub["model"] == fam].sort_values("missing_rate")
            ax.errorbar(
                fsub["missing_rate"] * 100,
                fsub["roc_auc_mean"],
                yerr=fsub["roc_auc_std"],
                marker="o",
                capsize=2.5,
                lw=1.8,
                color=MODEL_COLORS.get(fam, "gray"),
                label=MODEL_LABELS.get(fam, fam),
            )
        ax.set_title(mech.upper())
        ax.set_xlabel("Missing Rate (%)")
        ax.set_ylim(0.35, 1.0)
        if mech == mechs[0]:
            ax.set_ylabel("ROC-AUC (mean +- std)")
    axes[-1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Test ROC-AUC vs Missingness Rate by Mechanism", y=1.03)
    saved.append(_savefig(fig, results_dir, "plot_missingness_mechanisms.png"))

    # 4. Noise & Sensor Faults
    nsum = pd.read_csv(os.path.join(results_dir, "noise_fault_summary.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    g_sub = nsum[nsum["fault_type"] == "gaussian_noise"]
    for fam in g_sub["model"].unique():
        fsub = g_sub[g_sub["model"] == fam].sort_values("severity")
        ax1.errorbar(
            fsub["severity"], fsub["roc_auc_mean"], yerr=fsub["roc_auc_std"],
            marker="o", capsize=2.5, lw=1.8,
            color=MODEL_COLORS.get(fam, "gray"), label=MODEL_LABELS.get(fam, fam),
        )
    ax1.set_xlabel("Gaussian Noise Sigma (z-units)")
    ax1.set_ylabel("ROC-AUC (mean +- std)")
    ax1.set_title("Robustness to Additive Sensor Noise")
    ax1.legend(fontsize=8)

    f_sub = nsum[nsum["fault_type"] != "gaussian_noise"]
    faults = sorted(f_sub["fault_type"].unique())
    fams_f = [f for f in ("logreg", "rf", "hist_gb", "mlp", "mlp_mask") if f in f_sub["model"].unique()]
    x = np.arange(len(faults))
    w = 0.15
    for idx, fam in enumerate(fams_f):
        vals = [float(f_sub[(f_sub["fault_type"] == fl) & (f_sub["model"] == fam)]["roc_auc_mean"].iloc[0]) for fl in faults]
        errs = [float(f_sub[(f_sub["fault_type"] == fl) & (f_sub["model"] == fam)]["roc_auc_std"].iloc[0]) for fl in faults]
        ax2.bar(x + (idx - len(fams_f) / 2) * w + w / 2, vals, w, yerr=errs, capsize=2,
                color=MODEL_COLORS.get(fam, "gray"), label=MODEL_LABELS.get(fam, fam))
    ax2.set_xticks(x)
    ax2.set_xticklabels(faults)
    ax2.set_ylabel("ROC-AUC (mean +- std)")
    ax2.set_title("Impact of Drift & Stuck-at Sensor Faults")
    ax2.set_ylim(0.35, 1.0)
    saved.append(_savefig(fig, results_dir, "plot_noise_faults.png"))

    # 5. Imputation comparison at 20% missingness
    isum = pd.read_csv(os.path.join(results_dir, "imputation_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, mech in zip(axes, ("mcar", "mnar")):
        sub = isum[isum["mechanism"] == mech].copy()
        sub["label"] = sub["imputation"] + "\n(" + sub["model"].map(lambda m: MODEL_LABELS.get(m, m)) + ")"
        sub = sub.sort_values("roc_auc_mean", ascending=True)
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["roc_auc_mean"], xerr=sub["roc_auc_std"], capsize=2.5,
                color="#3b82f6", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["label"], fontsize=7.5)
        ax.set_xlabel("ROC-AUC (mean +- std)")
        ax.set_title(f"20% {mech.upper()} Imputation Comparison")
        ax.set_xlim(0.45, 1.0)
    saved.append(_savefig(fig, results_dir, "plot_imputation_comparison.png"))

    # 6. Permutation feature importance
    pisum = pd.read_csv(os.path.join(results_dir, "permutation_importance_summary.csv"))
    rf_pi = pisum[pisum["model"] == "rf"].sort_values("importance_mean_mean", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    y_pos = np.arange(len(rf_pi))
    ax.barh(y_pos, rf_pi["importance_mean_mean"], xerr=rf_pi["importance_mean_std"],
            capsize=2.5, color="#10b981", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rf_pi["feature"])
    ax.set_xlabel("Permutation Importance (Drop in Test ROC-AUC)")
    ax.set_title("Top-12 Features by Held-Out Permutation Importance (Random Forest)")
    saved.append(_savefig(fig, results_dir, "plot_permutation_importance.png"))

    # 7. Reliability / Calibration diagram
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for fam in clean_fams:
        p = npz[f"prob_{fam}"]
        ece, conf, acc, cnt = expected_calibration_error(y_true, p, n_bins=8)
        valid = ~np.isnan(acc)
        ax.plot(conf[valid], acc[valid], marker="o", lw=1.8,
                color=MODEL_COLORS[fam], label=f"{MODEL_LABELS[fam]} (ECE={ece:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Deficit Fraction")
    ax.set_title("Reliability Diagram (Test Chambers, Seed 42)")
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_reliability_calibration.png"))

    # 8. Coverage vs Selective Accuracy curve
    cov_df = pd.read_csv(os.path.join(results_dir, "decision_support_coverage.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for fam in cov_df["model"].unique():
        sub = cov_df[cov_df["model"] == fam].groupby("conf_threshold").agg(
            cov=("coverage", "mean"),
            acc=("selective_accuracy", "mean"),
            acc_sd=("selective_accuracy", "std"),
        ).reset_index()
        ax.errorbar(sub["cov"] * 100, sub["acc"], yerr=sub["acc_sd"],
                    marker="o", capsize=2.5, lw=1.8,
                    color=MODEL_COLORS.get(fam, "gray"), label=MODEL_LABELS.get(fam, fam))
    ax.set_xlabel("Coverage (% of Samples Accepted without Abstaining)")
    ax.set_ylabel("Selective Accuracy on Accepted Samples")
    ax.set_title("Abstain / Selective Prediction Trade-Off")
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_coverage_accuracy.png"))

    # 9. Cost vs Threshold comparison across FN/FP cost ratios
    csum = pd.read_csv(os.path.join(results_dir, "cost_summary.csv"))
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    rf_c = csum[csum["model"] == "rf"].sort_values("cost_fn")
    x = np.arange(len(rf_c))
    w = 0.25
    ax.bar(x - w, rf_c["test_cost_default_05_mean"], w, yerr=rf_c["test_cost_default_05_std"],
           capsize=2.5, label="Default tau = 0.50", color="#94a3b8")
    ax.bar(x, rf_c["test_cost_theory_mean"], w, yerr=rf_c["test_cost_theory_std"],
           capsize=2.5, label="Theory tau = C_FP/(C_FP+C_FN)", color="#3b82f6")
    ax.bar(x + w, rf_c["test_cost_val_tuned_mean"], w, yerr=rf_c["test_cost_val_tuned_std"],
           capsize=2.5, label="Validation-tuned tau", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C_FN={int(c)}, C_FP=1" for c in rf_c["cost_fn"]])
    ax.set_ylabel("Mean Test Cost per Sample (mean +- std)")
    ax.set_title("Cost-Sensitive Decision Thresholding (Random Forest)")
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_cost_vs_threshold.png"))

    # 10. Ablations bar chart
    asum = pd.read_csv(os.path.join(results_dir, "ablations_summary.csv"))
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ab_names = sorted(asum["ablation"].unique())
    x = np.arange(len(ab_names))
    rf_vals = [float(asum[(asum["ablation"] == a) & (asum["model"] == "rf")]["roc_auc_mean"].iloc[0])
               if len(asum[(asum["ablation"] == a) & (asum["model"] == "rf")]) else np.nan for a in ab_names]
    mlp_vals = [float(asum[(asum["ablation"] == a) & (asum["model"] == "mlp")]["roc_auc_mean"].iloc[0])
                if len(asum[(asum["ablation"] == a) & (asum["model"] == "mlp")]) else np.nan for a in ab_names]
    w = 0.35
    ax.bar(x - w / 2, rf_vals, w, label="Random Forest", color="#10b981")
    ax.bar(x + w / 2, mlp_vals, w, label="PyTorch MLP", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_names, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Feature-Group, Class-Weight & Mask-Indicator Ablations")
    ax.set_ylim(0.45, 1.0)
    ax.legend()
    saved.append(_savefig(fig, results_dir, "plot_ablations.png"))

    # 11. Generalization (Cross-year, Cross-cultivar, Clean->Corrupted)
    gen = pd.read_csv(os.path.join(results_dir, "generalization.csv"))
    gen["scen_group"] = gen["scenario"].apply(lambda s: "clean_to_corrupted" if str(s).startswith("clean_to_corrupted") else s)
    gsum = gen.groupby(["scen_group", "model"]).agg(auc=("roc_auc", "mean"), f1=("macro_f1", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    scens = ["year_2021_to_2022", "year_2022_to_2021", "cultivar_Orange_to_Red", "cultivar_Red_to_Orange", "clean_to_corrupted"]
    scens = [s for s in scens if s in gsum["scen_group"].values]
    x = np.arange(len(scens))
    fams_g = ["logreg", "rf", "hist_gb", "mlp"]
    w = 0.18
    for idx, fam in enumerate(fams_g):
        vals = [float(gsum[(gsum["scen_group"] == sc) & (gsum["model"] == fam)]["auc"].iloc[0]) for sc in scens]
        ax.bar(x + (idx - 1.5) * w, vals, w, color=MODEL_COLORS[fam], label=MODEL_LABELS[fam])
    ax.set_xticks(x)
    ax.set_xticklabels(scens, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Generalization Across Years, Cultivars, and Sensor Corruption")
    ax.set_ylim(0.45, 1.0)
    ax.legend(fontsize=8)
    saved.append(_savefig(fig, results_dir, "plot_generalization.png"))

    # 12. Continuous Biomass Regression Parity (Actual vs Predicted Fresh Biomass)
    if "reg_pred_g_rf" in npz and "reg_pred_g_mlp" in npz:
        y_g = npz["y_test_fw"]
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        ax.scatter(y_g, npz["reg_pred_g_rf"], alpha=0.65, label="Random Forest", color="#10b981")
        ax.scatter(y_g, npz["reg_pred_g_mlp"], alpha=0.55, marker="^", label="PyTorch MLP", color="#ef4444")
        mx = max(float(y_g.max()), float(npz["reg_pred_g_rf"].max()))
        ax.plot([0, mx], [0, mx], "k--", lw=1.2, label="1:1 ideal")
        ax.set_xlabel("Actual Fresh Biomass FW (g/plant)")
        ax.set_ylabel("Predicted Fresh Biomass FW (g/plant)")
        ax.set_title("Continuous Crop Biomass Prediction (Unseen Test Chambers)")
        ax.legend(fontsize=8)
        saved.append(_savefig(fig, results_dir, "plot_regression_parity.png"))

    return saved
