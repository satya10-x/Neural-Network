"""
plots.py — High-resolution (300 DPI) evaluation plots for Section 5.

Generates 7 PNG figures in `results/` directly from saved CSVs and `qualitative_examples.npz`.
"""

import os
import tempfile
from typing import Dict

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section5")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

METHOD_META = {
    "grad_cam": ("#ff7f0e", "s", "-", "Grad-CAM [Mine]"),
    "saliency": ("#1f77b4", "o", "-", "Saliency [Mine]"),
    "integrated_gradients": ("#2ca02c", "^", "-", "Int. Gradients [Captum]"),
    "shap_image": ("#9467bd", "D", "--", "SHAP GradExp [SHAP]"),
    "random": ("#7f7f7f", "x", ":", "Random [Baseline]"),
}


def plot_heatmaps_correct_incorrect_spurious(out_dir: str) -> None:
    """Visual heatmaps: Correct, Incorrect, Clever Hans spurious patch, and Noisy input."""
    npz_path = os.path.join(out_dir, "qualitative_examples.npz")
    if not os.path.exists(npz_path):
        return
    d = np.load(npz_path, allow_pickle=False)

    rows = [
        (f"Correct\n({d['corr_true']} -> {d['corr_pred']})", d["corr_img"], d["corr_gc"], d["corr_sa"], d["corr_ig"]),
        (f"Incorrect\n(True {d['inc_true']} -> Pred {d['inc_pred']})", d["inc_img"], d["inc_gc"], d["inc_sa"], d["inc_ig"]),
        (f"Clever Hans Reversed\n(Clean {d['ch_clean_pred']} -> Patch {d['ch_patch_pred']})", d["ch_img"], d["ch_gc"], d["ch_sa"], d["ch_ig"]),
        ("Perturbed (Noise 0.30)\nStability Breakdown", d["un_img"], d["un_gc"], d["un_sa"], d["un_ig"]),
    ]
    col_titles = ["Input Image", "Grad-CAM [Mine]", "Vanilla Saliency [Mine]", "Integrated Gradients [Captum]"]

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.2))
    for r_idx, (r_lbl, img, gc, sa, ig) in enumerate(rows):
        axes[r_idx, 0].imshow(img, cmap="gray")
        axes[r_idx, 0].set_ylabel(r_lbl, fontsize=8.5, fontweight="bold")
        for c_idx, amap in enumerate([gc, sa, ig], start=1):
            norm_map = amap / (np.max(amap) + 1e-12)
            axes[r_idx, c_idx].imshow(img, cmap="gray", alpha=0.45)
            axes[r_idx, c_idx].imshow(norm_map, cmap="inferno", alpha=0.75)

        if r_idx == 2:
            # Highlight 3x3 spurious patch [1:4, 1:4]
            for c_idx in range(4):
                rect = plt.Rectangle((0.5, 0.5), 3, 3, fill=False, edgecolor="#00ff88", linewidth=1.6)
                axes[r_idx, c_idx].add_patch(rect)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold")

    fig.suptitle("Qualitative Attribution Comparison: Correct, Incorrect, Clever Hans, and Noisy Inputs", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_heatmaps_correct_incorrect_spurious.png"))
    plt.close(fig)


def plot_deletion_insertion_curves(curves_df: pd.DataFrame, out_dir: str) -> None:
    """Deletion (top row) and Insertion (bottom row) curves across 3 removal baselines."""
    baselines = [("zero", "Zero-Pixel Baseline"), ("blurred", "Gaussian-Blurred Baseline"), ("dataset_mean", "Dataset-Mean Image Baseline")]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), sharex=True, sharey=True)

    sub_df = curves_df[curves_df["model"] == "SmallCNN_A"]
    for c_idx, (bmode, btitle) in enumerate(baselines):
        b_df = sub_df[sub_df["baseline"] == bmode]
        for mname in ["grad_cam", "saliency", "integrated_gradients", "random"]:
            mdf = b_df[b_df["method"] == mname].sort_values("fraction")
            if mdf.empty:
                continue
            col, mk, ls, lbl = METHOD_META[mname]
            axes[0, c_idx].plot(mdf["fraction"] * 100.0, mdf["del_prob"], color=col, linestyle=ls, linewidth=2.0, label=lbl)
            axes[1, c_idx].plot(mdf["fraction"] * 100.0, mdf["ins_prob"], color=col, linestyle=ls, linewidth=2.0, label=lbl)

        axes[0, c_idx].set_title(f"Deletion: {btitle}")
        axes[1, c_idx].set_title(f"Insertion: {btitle}")
        axes[1, c_idx].set_xlabel("% Most-Important Pixels Changed")
        if c_idx == 0:
            axes[0, c_idx].set_ylabel("Mean Predicted Probability\n(Lower AUC = Better)")
            axes[1, c_idx].set_ylabel("Mean Predicted Probability\n(Higher AUC = Better)")
        axes[0, c_idx].legend(loc="upper right", fontsize=7)
        axes[1, c_idx].legend(loc="lower right", fontsize=7)

    fig.suptitle("Faithfulness Curves Depend Strongly on the Removal Baseline (SmallCNN)", fontsize=11.5, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_deletion_insertion_curves.png"))
    plt.close(fig)


def plot_stability_vs_noise(stab_df: pd.DataFrame, out_dir: str) -> None:
    """Explanation stability (Spearman and Top-k overlap) across noise and shift perturbations."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    order = ["noise_0.05", "noise_0.15", "noise_0.30", "noise_0.50", "shift_1px", "shift_2px", "bright_contrast"]
    labels = ["Noise\n0.05", "Noise\n0.15", "Noise\n0.30", "Noise\n0.50", "Shift\n1 px", "Shift\n2 px", "Bright/\nContrast"]
    x = np.arange(len(order))

    sub = stab_df[stab_df["model"] == "SmallCNN_A"]
    for mname in ["grad_cam", "saliency", "integrated_gradients", "random"]:
        mdf = sub[sub["method"] == mname]
        if mdf.empty:
            continue
        g = mdf.groupby("perturbation").agg(
            sp_m=("spearman_mean", "mean"), sp_s=("spearman_std", "mean"), sp_seed=("spearman_mean", "std"),
            tk_m=("topk_mean", "mean"), tk_seed=("topk_mean", "std"),
        ).reindex(order)
        col, mk, ls, lbl = METHOD_META[mname]
        sp_err = g["sp_seed"].fillna(0.0)
        tk_err = g["tk_seed"].fillna(0.0)
        axes[0].errorbar(x, g["sp_m"], yerr=sp_err, color=col, marker=mk, linestyle=ls, linewidth=2.0, capsize=3, label=lbl)
        axes[1].errorbar(x, g["tk_m"], yerr=tk_err, color=col, marker=mk, linestyle=ls, linewidth=2.0, capsize=3, label=lbl)

    for ax, ylabel, title in [
        (axes[0], "Spearman Rank Correlation", "Explanation Rank Stability Under Perturbations"),
        (axes[1], "Top-10% Pixel Overlap", "Top-k Overlap Stability Under Perturbations"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_stability_vs_noise.png"))
    plt.close(fig)


def plot_sanity_check_cascade(sanity_df: pd.DataFrame, out_dir: str) -> None:
    """Adebayo et al. cascading top-down weight randomization curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    stage_order = sanity_df.sort_values("step_idx")[["step_idx", "stage"]].drop_duplicates()["stage"].tolist()
    x = np.arange(len(stage_order))

    for mname in ["grad_cam", "saliency", "integrated_gradients", "random"]:
        mdf = sanity_df[sanity_df["method"] == mname]
        if mdf.empty:
            continue
        g = mdf.groupby("stage").agg(
            sp_m=("spearman_mean", "mean"), sp_s=("spearman_mean", "std"),
            tk_m=("topk_mean", "mean"), tk_s=("topk_mean", "std"),
        ).reindex(stage_order)
        col, mk, ls, lbl = METHOD_META[mname]
        axes[0].errorbar(x, g["sp_m"], yerr=g["sp_s"].fillna(0.0), color=col, marker=mk, linestyle=ls, linewidth=2, capsize=3, label=lbl)
        axes[1].errorbar(x, g["tk_m"], yerr=g["tk_s"].fillna(0.0), color=col, marker=mk, linestyle=ls, linewidth=2, capsize=3, label=lbl)

    short_lbls = [s.replace("rand_through_", "Rand\n") for s in stage_order]
    for ax, ylabel, title in [
        (axes[0], "Spearman Rank Correlation vs Intact", "Sanity Check: Cascading Randomization (Rank)"),
        (axes[1], "Top-10% Overlap vs Intact", "Sanity Check: Cascading Randomization (Top-k)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_sanity_check_cascade.png"))
    plt.close(fig)


def plot_spurious_mass_on_patch(spur_df: pd.DataFrame, out_dir: str) -> None:
    """Clever Hans accuracy shift (left) and fraction of attribution mass on 3x3 patch (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: Accuracy across aligned, clean_removed, reversed
    acc_df = spur_df[spur_df["record_type"] == "accuracy"]
    conds = ["aligned", "clean_removed", "reversed"]
    cond_lbls = ["Aligned\n(0.95 / 0.05)", "Patch Removed\n(0.00 / 0.00)", "Reversed\n(0.05 / 0.95)"]
    xc = np.arange(len(conds))
    bw = 0.34
    for idx, (m_lbl, color, lbl) in enumerate([
        ("spurious_cnn", "#d62728", "Spurious CNN (trained w/ patch)"),
        ("clean_control_cnn", "#1f77b4", "Clean Control CNN (no patch train)"),
    ]):
        g = acc_df[acc_df["model"] == m_lbl].groupby("condition")["accuracy"].agg(["mean", "std"]).reindex(conds)
        axes[0].bar(
            xc + (idx - 0.5) * bw, g["mean"] * 100.0, bw,
            yerr=g["std"].fillna(0.0) * 100.0, capsize=3, color=color, alpha=0.88, label=lbl,
        )
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(cond_lbls)
    axes[0].set_ylabel("Test Accuracy (%, mean ± std)")
    axes[0].set_title("Clever Hans Shortcut Failure Under Reversed Patch")
    axes[0].legend(fontsize=7.5)

    # Right: Patch attribution mass (%) on aligned_patch images (spurious vs clean CNN)
    pm_df = spur_df[(spur_df["record_type"] == "patch_mass") & (spur_df["condition"] == "aligned_patch")]
    methods = ["grad_cam", "saliency", "integrated_gradients", "random"]
    m_lbls = ["Grad-CAM", "Saliency", "Int. Grad.", "Random"]
    xm = np.arange(len(methods))
    for idx, (m_lbl, color, lbl) in enumerate([
        ("spurious_cnn", "#d62728", "Spurious CNN (on patch)"),
        ("clean_control_cnn", "#1f77b4", "Clean Control CNN"),
    ]):
        sub = pm_df[pm_df["model"] == m_lbl]
        g = sub.groupby("method")["patch_mass_mean"].agg(["mean", "std"]).reindex(methods)
        axes[1].bar(
            xm + (idx - 0.5) * bw, g["mean"] * 100.0, bw,
            yerr=g["std"].fillna(0.0) * 100.0, capsize=3, color=color, alpha=0.88, label=lbl,
        )
    axes[1].axhline(9.0 / 784.0 * 100.0, color="black", linestyle="--", linewidth=1.1, label="Uniform area (9/784 = 1.15%)")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_lbls)
    axes[1].set_ylabel("Attribution Mass on 3×3 Patch (%)")
    axes[1].set_title("Do Explainers Detect the 3×3 Spurious Patch?")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_spurious_mass_on_patch.png"))
    plt.close(fig)


def plot_seed_model_agreement(cons_df: pd.DataFrame, out_dir: str) -> None:
    """Seed-to-seed heatmap (left) and Seed-vs-Architecture agreement comparison (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: 3x3 Seed-to-seed heatmap for Saliency on SmallCNN_A (or first available method)
    s2s = cons_df[(cons_df["comparison"] == "seed_to_seed") & (cons_df["model"] == "SmallCNN_A") & (cons_df["method"] == "saliency")]
    if not s2s.empty:
        piv = s2s.pivot(index="seed_a", columns="seed_b", values="spearman_mean")
        im = axes[0].imshow(piv.values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        axes[0].set_xticks(np.arange(len(piv.columns)))
        axes[0].set_xticklabels([f"Seed {int(c)}" for c in piv.columns])
        axes[0].set_yticks(np.arange(len(piv.index)))
        axes[0].set_yticklabels([f"Seed {int(r)}" for r in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                axes[0].text(j, i, f"{val:.3f}", ha="center", va="center",
                             color="white" if val > 0.6 else "black", fontweight="bold")
        axes[0].set_title("Seed-to-Seed Spearman Agreement (SmallCNN Saliency)")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Right: Off-diagonal seed agreement vs Cross-Architecture (Model A vs Model B)
    methods = ["grad_cam", "saliency", "integrated_gradients", "random"]
    m_lbls = ["Grad-CAM", "Saliency", "Int. Grad.", "Random"]
    x = np.arange(len(methods))
    bw = 0.27

    off_A = cons_df[(cons_df["comparison"] == "seed_to_seed") & (cons_df["model"] == "SmallCNN_A") & (cons_df["seed_a"] != cons_df["seed_b"])]
    off_B = cons_df[(cons_df["comparison"] == "seed_to_seed") & (cons_df["model"] == "DeeperCNN_B") & (cons_df["seed_a"] != cons_df["seed_b"])]
    ab = cons_df[cons_df["comparison"] == "SmallCNN_vs_DeeperCNN"]

    for idx, (sub_df, color, lbl) in enumerate([
        (off_A, "#1f77b4", "Seed-to-Seed (SmallCNN)"),
        (off_B, "#2ca02c", "Seed-to-Seed (DeeperCNN)"),
        (ab, "#ff7f0e", "Cross-Model (Small vs Deeper)"),
    ]):
        if sub_df.empty:
            means = [0.0] * len(methods)
            stds = [0.0] * len(methods)
        else:
            g = sub_df.groupby("method")["spearman_mean"].agg(["mean", "std"]).reindex(methods)
            means = g["mean"].fillna(0.0).values
            stds = g["std"].fillna(0.0).values
        axes[1].bar(x + (idx - 1) * bw, means, bw, yerr=stds, capsize=3, color=color, alpha=0.88, label=lbl)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(m_lbls)
    axes[1].set_ylabel("Spearman Rank Correlation")
    axes[1].set_title("Explanation Consistency Across Seeds & Architectures")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_seed_model_agreement.png"))
    plt.close(fig)


def plot_method_comparison_table(dfs: Dict[str, pd.DataFrame], out_dir: str) -> None:
    """Render a summary scorecard table comparing all image explainers + tabular agreement."""
    faith = dfs["faithfulness_summary"]
    stab = dfs["stability_results"]
    sanity = dfs["sanity_check_adebayo"]
    spur = dfs["spurious_clever_hans"]
    cons = dfs["consistency_results"]

    methods = ["grad_cam", "saliency", "integrated_gradients", "random"]
    col_labels = [
        "Method", "Del AUC\n(Zero ↓)", "Del AUC\n(Blur ↓)", "Ins AUC\n(Zero ↑)",
        "Noise 0.15\nSpearman ↑", "Adebayo\nFinal ρ ↓", "Patch Mass\n(3×3 Spurious)", "Model A vs B\nSpearman ↑"
    ]
    rows_txt = []

    for m in methods:
        fz = faith[(faith["model"] == "SmallCNN_A") & (faith["method"] == m) & (faith["baseline"] == "zero")]
        fb = faith[(faith["model"] == "SmallCNN_A") & (faith["method"] == m) & (faith["baseline"] == "blurred")]
        st = stab[(stab["model"] == "SmallCNN_A") & (stab["method"] == m) & (stab["perturbation"] == "noise_0.15")]
        max_step = sanity["step_idx"].max()
        sa = sanity[(sanity["method"] == m) & (sanity["step_idx"] == max_step)]
        sp = spur[(spur["record_type"] == "patch_mass") & (spur["model"] == "spurious_cnn") & (spur["condition"] == "aligned_patch") & (spur["method"] == m)]
        co = cons[(cons["comparison"] == "SmallCNN_vs_DeeperCNN") & (cons["method"] == m)]

        def _fmt(s, pct=False):
            if s.empty:
                return "—"
            mul = 100.0 if pct else 1.0
            m_v = s.mean() * mul
            sd_v = (s.std() * mul) if len(s) > 1 else 0.0
            return f"{m_v:.3f}±{sd_v:.3f}" if not pct else f"{m_v:.1f}±{sd_v:.1f}%"

        rows_txt.append([
            METHOD_META[m][3],
            _fmt(fz["del_auc_mean"]),
            _fmt(fb["del_auc_mean"]),
            _fmt(fz["ins_auc_mean"]),
            _fmt(st["spearman_mean"]),
            _fmt(sa["spearman_mean"]),
            _fmt(sp["patch_mass_mean"], pct=True),
            _fmt(co["spearman_mean"]),
        ])

    fig, ax = plt.subplots(figsize=(13.0, 3.2))
    ax.axis("off")
    tbl = ax.table(cellText=rows_txt, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 2.0)

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2b3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#f7f9fb")

    ax.set_title("Explainability Evaluation Scorecard (SmallCNN_A, mean ± std across seeds)", fontsize=11, pad=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_method_comparison_table.png"))
    plt.close(fig)


def generate_all_plots(dfs: Dict[str, pd.DataFrame], out_dir: str = "results") -> None:
    """Generate all 7 300-DPI PNG figures in `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    plot_heatmaps_correct_incorrect_spurious(out_dir)
    plot_deletion_insertion_curves(dfs["deletion_insertion_curves"], out_dir)
    plot_stability_vs_noise(dfs["stability_results"], out_dir)
    plot_sanity_check_cascade(dfs["sanity_check_adebayo"], out_dir)
    plot_spurious_mass_on_patch(dfs["spurious_clever_hans"], out_dir)
    plot_seed_model_agreement(dfs["consistency_results"], out_dir)
    plot_method_comparison_table(dfs, out_dir)


# ==============================================================================
# NEW CONTROL PLOTS (DO NOT OVERWRITE EXISTING PLOTS)
# ==============================================================================

def plot_spurious_mass_all_methods(spur_df: pd.DataFrame, out_dir: str) -> None:
    """Plot 3x3 patch mass for Grad-CAM conv1, Grad-CAM conv2, Saliency, IG, and Random."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True)
    pm_df = spur_df[spur_df["record_type"] == "patch_mass"]

    method_order = ["grad_cam_conv1", "grad_cam", "saliency", "integrated_gradients", "random"]
    method_labels = [
        "Grad-CAM\nconv1 (28×28)",
        "Grad-CAM\nconv2 (14×14)",
        "Saliency\n[Mine]",
        "Int. Grad.\n[Captum]",
        "Random\nBaseline",
    ]
    x = np.arange(len(method_order))
    bw = 0.35

    for ax, (cond, title) in zip(
        axes,
        [("aligned_patch", "Aligned Test Images With 3×3 Patch"),
         ("reversed_patch", "Reversed Test Images With 3×3 Patch")],
    ):
        sub_c = pm_df[pm_df["condition"] == cond]
        for idx, (mdl, color, lbl) in enumerate([
            ("spurious_cnn", "#d62728", "Spurious CNN (trained w/ patch)"),
            ("clean_control_cnn", "#1f77b4", "Clean Control CNN (no patch)"),
        ]):
            g = sub_c[sub_c["model"] == mdl].groupby("method")["patch_mass_mean"].agg(["mean", "std"]).reindex(method_order)
            means = g["mean"].fillna(0.0).values * 100.0
            stds = g["std"].fillna(0.0).values * 100.0
            ax.bar(x + (idx - 0.5) * bw, means, bw, yerr=stds, capsize=3, color=color, alpha=0.88, label=lbl)

        ax.axhline(9.0 / 784.0 * 100.0, color="black", linestyle="--", linewidth=1.2, label="Uniform area (9/784 = 1.15%)")
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    axes[0].set_ylabel("Attribution Mass on 3×3 Patch (%, mean ± std, 3 seeds)")
    fig.suptitle("Clever Hans Control: 3×3 Corner Patch Mass Across All Methods & Grad-CAM Layers", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_spurious_mass_all_methods.png"))
    plt.close(fig)


def plot_sanity_cascade_masked(masked_df: pd.DataFrame, out_dir: str) -> None:
    """Compare all-pixel vs non-background-only Spearman across Adebayo randomization cascade."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    stage_order = masked_df.sort_values("step_idx")[["step_idx", "stage"]].drop_duplicates()["stage"].tolist()
    x = np.arange(len(stage_order))
    short_lbls = [s.replace("rand_through_", "Rand\n") for s in stage_order]

    panels = [
        (axes[0], "spearman_mean", "(a) All 784 Pixels (Zero-Tied Background Included)"),
        (axes[1], "masked_spearman_mean", "(b) Non-Background Pixels Only (|x - x'| > 1e-4)"),
    ]
    for ax, col, title in panels:
        for mname in ["grad_cam", "saliency", "integrated_gradients", "random"]:
            sub = masked_df[masked_df["method"] == mname]
            if sub.empty:
                continue
            g = sub.groupby("stage")[col].agg(["mean", "std"]).reindex(stage_order)
            color, mk, ls, lbl = METHOD_META[mname]
            ax.errorbar(
                x, g["mean"], yerr=g["std"].fillna(0.0),
                color=color, marker=mk, linestyle=ls, linewidth=2.0, capsize=3, label=lbl,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontsize=8)
        ax.set_title(title)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        ax.legend(fontsize=7.5)

    axes[0].set_ylabel("Spearman Rank Correlation vs Intact (mean ± std, 3 seeds)")
    fig.suptitle("Adebayo Sanity Check: Effect of Masking Zero-Tied Background Pixels", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_sanity_cascade_masked.png"))
    plt.close(fig)


def plot_correct_vs_incorrect_normalized(ci_norm_df: pd.DataFrame, out_dir: str) -> None:
    """Plot delta Deletion and delta Insertion vs Random baseline on identical image groups."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    methods = ["integrated_gradients", "saliency", "grad_cam", "random"]
    m_lbls = ["Int. Gradients\n(circular w/ zero)", "Saliency\n[Mine]", "Grad-CAM\n[Mine]", "Random\nBaseline (0)"]
    x = np.arange(len(methods))
    bw = 0.34

    for ax, col, ylabel, title in [
        (axes[0], "del_diff_vs_random", "ΔDeletion AUC = Method − Random  (↓ better)",
         "Normalized Deletion AUC Gain (Zero Baseline)"),
        (axes[1], "ins_diff_vs_random", "ΔInsertion AUC = Method − Random  (↑ better)",
         "Normalized Insertion AUC Gain (Zero Baseline)"),
    ]:
        for idx, (grp, color, lbl) in enumerate([
            ("correct", "#1f77b4", "Correct Predictions (N=200)"),
            ("incorrect", "#d62728", "Incorrect Predictions (N=200)"),
        ]):
            sub = ci_norm_df[ci_norm_df["group"] == grp]
            g = sub.groupby("method")[col].agg(["mean", "std"]).reindex(methods)
            ax.bar(
                x + (idx - 0.5) * bw, g["mean"], bw,
                yerr=g["std"].fillna(0.0), capsize=3, color=color, alpha=0.88, label=lbl,
            )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.suptitle("Correct vs. Incorrect Faithfulness Normalized Against Random on Identical Images (3 seeds)", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_correct_vs_incorrect_normalized.png"))
    plt.close(fig)


def plot_tabular_shap_deletion(tab_del_df: pd.DataFrame, out_dir: str) -> None:
    """Plot predicted probability drop vs number of deleted features k for SHAP vs Random."""
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ks = sorted(tab_del_df["k"].unique().tolist())

    styles = [
        ("shap_top_supporting", "#2ca02c", "^", "-", "Top-k Supporting SHAP (baseline = 0.0)"),
        ("shap_top_abs", "#1f77b4", "o", "--", "Top-k |SHAP| (baseline = 0.0)"),
        ("random_features", "#7f7f7f", "x", ":", "k Random Features (baseline = 0.0)"),
    ]
    for strat, color, mk, ls, lbl in styles:
        sub = tab_del_df[tab_del_df["strategy"] == strat]
        g = sub.groupby("k")["prob_drop_mean"].agg(["mean", "std"]).reindex(ks)
        ax.errorbar(
            ks, g["mean"], yerr=g["std"].fillna(0.0),
            color=color, marker=mk, linestyle=ls, linewidth=2.2, capsize=3, label=lbl,
        )

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Deleted Features (k out of 30)")
    ax.set_ylabel("Predicted-Class Probability Drop (mean ± std, 3 seeds)")
    ax.set_title("Independent Tabular Faithfulness Check: KernelSHAP Deletion vs. Random (TabularMLP)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_tabular_shap_deletion.png"))
    plt.close(fig)


def generate_control_plots(out_dir: str = "results") -> None:
    """Generate ONLY the 4 new control plots without overwriting earlier CSVs or PNGs."""
    os.makedirs(out_dir, exist_ok=True)
    spur_df = pd.read_csv(os.path.join(out_dir, "spurious_clever_hans.csv"))
    masked_df = pd.read_csv(os.path.join(out_dir, "sanity_check_masked.csv"))
    ci_norm_df = pd.read_csv(os.path.join(out_dir, "correct_vs_incorrect_normalized.csv"))
    tab_del_df = pd.read_csv(os.path.join(out_dir, "tabular_shap_deletion.csv"))

    plot_spurious_mass_all_methods(spur_df, out_dir)
    plot_sanity_cascade_masked(masked_df, out_dir)
    plot_correct_vs_incorrect_normalized(ci_norm_df, out_dir)
    plot_tabular_shap_deletion(tab_del_df, out_dir)
