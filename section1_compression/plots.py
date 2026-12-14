"""
plots.py — High-resolution (300 DPI) visualization suite for Section 1.

Generates 8 PNG figures in `results/` strictly from the CSV files produced by `experiments.py`.
"""

import os
import tempfile
from typing import Dict

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

METHOD_COLORS = {
    "teacher": "#000000",
    "teacher_finetuned": "#d62728",
    "teacher_long": "#7f7f7f",
    "scratch": "#1f77b4",
    "pruned_l2_ft": "#ff7f0e",
    "distilled": "#2ca02c",
    "pruned_distilled": "#9467bd",
}
METHOD_LABELS = {
    "teacher": "Teacher 12ep (100%)",
    "teacher_finetuned": "Teacher-FT 12+5ep (100%)",
    "teacher_long": "Teacher Long 20ep (100%)",
    "scratch": "Student (Scratch)",
    "pruned_l2_ft": "L2 Pruned + FT",
    "distilled": "Distilled (KD)",
    "pruned_distilled": "L2 Pruned + KD",
}
METHOD_MARKERS = {
    "teacher": "*",
    "teacher_finetuned": "*",
    "teacher_long": "P",
    "scratch": "o",
    "pruned_l2_ft": "s",
    "distilled": "^",
    "pruned_distilled": "D",
}


def plot_accuracy_vs_params(main_df: pd.DataFrame, out_dir: str) -> None:
    """Pareto curve: Test accuracy (%) vs total parameter count (log x-axis)."""
    fig, ax = plt.subplots(figsize=(8.0, 5.1))

    t_ft_rows = main_df[main_df["method"] == "teacher_finetuned"]
    t_rows = main_df[main_df["method"] == "teacher"]
    ref_rows = t_ft_rows if not t_ft_rows.empty else t_rows
    ref_name = "Teacher-FT" if not t_ft_rows.empty else "Teacher"

    ref_acc = ref_rows["accuracy"].mean() * 100.0
    ref_params = ref_rows["total_params"].iloc[0]
    ax.scatter(
        [ref_params], [ref_acc], color="#d62728" if not t_ft_rows.empty else "black",
        marker="*", s=210, zorder=7, label=f"{ref_name} ({ref_acc:.2f}%)"
    )
    ax.axhline(ref_acc, color="#d62728" if not t_ft_rows.empty else "black", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.axhline(ref_acc - 1.0, color="gray", linestyle="--", linewidth=1.0, label=f"{ref_name} - 1% / - 2%")
    ax.axhline(ref_acc - 2.0, color="gray", linestyle="-.", linewidth=1.0)

    if not t_ft_rows.empty and not t_rows.empty:
        t12_acc = t_rows["accuracy"].mean() * 100.0
        ax.scatter(
            [t_rows["total_params"].iloc[0]], [t12_acc],
            facecolors="none", edgecolors="black", marker="*", s=180, linewidths=1.5,
            zorder=6, label=f"Teacher 12ep ({t12_acc:.2f}%)"
        )

    for method in ["scratch", "pruned_l2_ft", "distilled", "pruned_distilled"]:
        sub = main_df[main_df["method"] == method]
        if sub.empty:
            continue
        g = (
            sub.groupby("width_fraction")
            .agg(p=("total_params", "first"), acc_m=("accuracy", "mean"), acc_s=("accuracy", "std"))
            .sort_values("p")
        )
        g["acc_s"] = g["acc_s"].fillna(0.0)
        ax.errorbar(
            g["p"], g["acc_m"] * 100.0, yerr=g["acc_s"] * 100.0,
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, capsize=3, label=METHOD_LABELS[method],
        )

    ax.set_xscale("log")
    ax.set_xlabel("Total Parameters (log scale)")
    ax.set_ylabel("Test Accuracy (%, mean ± std)")
    ax.set_title("Accuracy vs. Parameter Count (Pareto Trade-off on Fashion-MNIST)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_accuracy_vs_params.png"))
    plt.close(fig)


def plot_latency_vs_params(
    main_df: pd.DataFrame,
    out_dir: str,
    lat_session_df: pd.DataFrame | None = None,
) -> None:
    """Inference latency (batch=1 and batch=256) vs total parameters with teacher_finetuned ref."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    src_df = lat_session_df if lat_session_df is not None and not lat_session_df.empty else main_df
    if "target_sparsity" in src_df.columns:
        src_df = src_df[src_df["target_sparsity"] == 0.0]

    for ax, (col, title) in zip(
        axes,
        [("latency_b1_ms", "Single-Sample Latency (Batch = 1, near timer limit)"),
         ("latency_b256_ms", "Batched Latency (Batch = 256, single session)")],
    ):
        for method in ["scratch", "pruned_l2_ft", "distilled", "pruned_distilled"]:
            sub = src_df[src_df["method"] == method]
            if sub.empty:
                continue
            g = (
                sub.groupby("width_fraction")
                .agg(p=("total_params", "first"), m=(col, "median"), s=(col, "std"))
                .sort_values("p")
            )
            g["s"] = g["s"].fillna(0.0)
            ax.errorbar(
                g["p"], g["m"], yerr=g["s"],
                marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                linewidth=2, capsize=3, label=METHOD_LABELS[method],
            )

        t_ft = src_df[src_df["method"] == "teacher_finetuned"]
        t_orig = src_df[src_df["method"] == "teacher"]
        ref = t_ft if not t_ft.empty else t_orig
        ref_lbl = "Teacher-FT (ref)" if not t_ft.empty else "Teacher (ref)"
        ref_val = float(ref[col].median())
        ax.scatter(
            [ref["total_params"].iloc[0]], [ref_val],
            color="#d62728" if not t_ft.empty else "black", marker="*", s=180, zorder=7,
            label=f"{ref_lbl}: {ref_val:.3f} ms"
        )
        ax.axhline(ref_val, color="#d62728" if not t_ft.empty else "black", linestyle="--", linewidth=1.2, alpha=0.8)

        if col == "latency_b1_ms":
            ax.axhline(0.1, color="gray", linestyle=":", linewidth=1.0, label="0.1 ms granularity floor")

        ax.set_xscale("log")
        ax.set_xlabel("Total Parameters (log scale)")
        ax.set_ylabel("Median Inference Latency (ms)")
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_latency_vs_params.png"))
    plt.close(fig)


def plot_accuracy_vs_size_mb(main_df: pd.DataFrame, out_dir: str) -> None:
    """Test accuracy (%) vs serialized model size (MB)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    t_sub = main_df[main_df["method"] == "teacher"]
    ax.scatter(
        [t_sub["size_mb"].mean()], [t_sub["accuracy"].mean() * 100.0],
        color="black", marker="*", s=180, zorder=6, label="Teacher (100%)"
    )

    for method in ["scratch", "pruned_l2_ft", "distilled", "pruned_distilled"]:
        sub = main_df[main_df["method"] == method]
        if sub.empty:
            continue
        g = (
            sub.groupby("width_fraction")
            .agg(mb=("size_mb", "mean"), acc_m=("accuracy", "mean"), acc_s=("accuracy", "std"))
            .sort_values("mb")
        )
        g["acc_s"] = g["acc_s"].fillna(0.0)
        ax.errorbar(
            g["mb"], g["acc_m"] * 100.0, yerr=g["acc_s"] * 100.0,
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, capsize=3, label=METHOD_LABELS[method],
        )

    ax.set_xlabel("Serialized Model Size (MB)")
    ax.set_ylabel("Test Accuracy (%, mean ± std)")
    ax.set_title("Test Accuracy vs. Serialized Model Size (MB)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_accuracy_vs_size_mb.png"))
    plt.close(fig)


def plot_learning_curves(curves_df: pd.DataFrame, out_dir: str) -> None:
    """Validation accuracy and training loss curves: Distilled vs Scratch."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    palette = {
        "teacher_100%": ("#000000", "-", "Teacher (100%)"),
        "scratch_25%": ("#1f77b4", "--", "Scratch 25%"),
        "distilled_25%": ("#1f77b4", "-", "Distilled 25%"),
        "scratch_10%": ("#ff7f0e", "--", "Scratch 10%"),
        "distilled_10%": ("#ff7f0e", "-", "Distilled 10%"),
        "scratch_5%": ("#2ca02c", "--", "Scratch 5%"),
        "distilled_5%": ("#2ca02c", "-", "Distilled 5%"),
    }
    for tag, (color, ls, lbl) in palette.items():
        sub = curves_df[curves_df["tag"] == tag].sort_values("epoch")
        if sub.empty:
            continue
        axes[0].plot(sub["epoch"], sub["val_accuracy"] * 100.0, color=color, linestyle=ls, linewidth=1.8, label=lbl)
        axes[1].plot(sub["epoch"], sub["train_loss"], color=color, linestyle=ls, linewidth=1.8, label=lbl)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_title("Distilled vs. Scratch Validation Accuracy Curves")
    axes[0].legend(fontsize=7.5)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Loss")
    axes[1].set_title("Training Objective Curves (CE vs. KD Loss)")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_learning_curves.png"))
    plt.close(fig)


def plot_kd_heatmap(kd_df: pd.DataFrame, out_dir: str) -> None:
    """Temperature T vs alpha accuracy heatmap + fine-tuning epochs curve."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    grid_df = kd_df[kd_df["experiment"] == "kd_grid"]
    if not grid_df.empty:
        piv = grid_df.groupby(["temperature", "alpha"])["accuracy"].mean().unstack("alpha") * 100.0
        im = axes[0].imshow(piv.values, cmap="viridis", aspect="auto")
        axes[0].set_xticks(np.arange(len(piv.columns)))
        axes[0].set_xticklabels([f"{a:.1f}" for a in piv.columns])
        axes[0].set_yticks(np.arange(len(piv.index)))
        axes[0].set_yticklabels([f"T={int(t)}" for t in piv.index])
        axes[0].set_xlabel(r"Hard-Label Weight $\alpha$")
        axes[0].set_ylabel("Distillation Temperature $T$")
        axes[0].set_title("25% Student Test Accuracy (%) vs. ($T, \\alpha$)")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                axes[0].text(j, i, f"{val:.2f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    ft_df = kd_df[kd_df["experiment"] == "ft_epochs_study"]
    if not ft_df.empty:
        g = ft_df.groupby("ft_epochs")["accuracy"].agg(["mean", "std"]).reset_index()
        g["std"] = g["std"].fillna(0.0)
        axes[1].errorbar(
            g["ft_epochs"], g["mean"] * 100.0, yerr=g["std"] * 100.0,
            marker="s", color="#ff7f0e", linewidth=2, capsize=3
        )
        axes[1].set_xlabel("Fine-Tuning Epochs After L2 Pruning (25% Width)")
        axes[1].set_ylabel("Test Accuracy (%, mean ± std)")
        axes[1].set_title("Effect of Fine-Tuning Duration After Structured Pruning")
        axes[1].set_xticks(g["ft_epochs"])

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_kd_heatmap.png"))
    plt.close(fig)


def plot_sparsity_acc_latency(
    sparse_df: pd.DataFrame,
    out_dir: str,
    lat_session_df: pd.DataFrame | None = None,
) -> None:
    """Unstructured sparsity vs accuracy (left) and vs dense hardware latency (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))

    g = (
        sparse_df.groupby("target_sparsity")
        .agg(
            acc_m=("accuracy", "mean"), acc_s=("accuracy", "std"),
            zs_m=("zero_shot_acc", "mean"), zs_s=("zero_shot_acc", "std"),
            b1_m=("latency_b1_ms", "mean"), b1_s=("latency_b1_ms", "std"),
            b256_m=("latency_b256_ms", "mean"), b256_s=("latency_b256_ms", "std"),
        )
        .reset_index()
        .sort_values("target_sparsity")
    )
    for c in ("acc_s", "zs_s", "b1_s", "b256_s"):
        g[c] = g[c].fillna(0.0)

    sp_pct = g["target_sparsity"] * 100.0
    axes[0].errorbar(sp_pct, g["acc_m"] * 100.0, yerr=g["acc_s"] * 100.0, marker="o", color="#1f77b4", linewidth=2, capsize=3, label="Masked Fine-Tuned")
    axes[0].errorbar(sp_pct, g["zs_m"] * 100.0, yerr=g["zs_s"] * 100.0, marker="s", color="#d62728", linestyle="--", linewidth=2, capsize=3, label="Zero-Shot (no FT)")
    axes[0].set_xlabel("Unstructured Weight Sparsity (%)")
    axes[0].set_ylabel("Test Accuracy (%, mean ± std)")
    axes[0].set_title("Unstructured Magnitude Pruning: Accuracy vs. Sparsity")
    axes[0].legend()

    if lat_session_df is not None and not lat_session_df.empty:
        u_lat = lat_session_df[lat_session_df["method"].isin(["teacher_finetuned", "unstructured_ft"])].copy()
        u_lat = u_lat.groupby("target_sparsity").agg(
            b1_m=("latency_b1_ms", "median"), b1_s=("latency_b1_ms", "std"),
            b256_m=("latency_b256_ms", "median"), b256_s=("latency_b256_ms", "std"),
        ).reset_index().sort_values("target_sparsity")
        u_sp = u_lat["target_sparsity"] * 100.0
        axes[1].errorbar(u_sp, u_lat["b1_m"], yerr=u_lat["b1_s"].fillna(0.0), marker="o", color="#2ca02c", linewidth=2, capsize=3, label="Batch = 1 (<0.1 ms limit)")
        axes[1].errorbar(u_sp, u_lat["b256_m"], yerr=u_lat["b256_s"].fillna(0.0), marker="^", color="#9467bd", linewidth=2, capsize=3, label="Batch = 256 (single session)")
        t_ft_row = lat_session_df[lat_session_df["method"] == "teacher_finetuned"]
        if not t_ft_row.empty:
            axes[1].axhline(float(t_ft_row["latency_b256_ms"].median()), color="#d62728", linestyle="--", linewidth=1.2, label="Teacher-FT B=256 ref")
    else:
        axes[1].errorbar(sp_pct, g["b1_m"], yerr=g["b1_s"], marker="o", color="#2ca02c", linewidth=2, capsize=3, label="Batch = 1")
        axes[1].errorbar(sp_pct, g["b256_m"], yerr=g["b256_s"], marker="^", color="#9467bd", linewidth=2, capsize=3, label="Batch = 256")
    axes[1].set_xlabel("Unstructured Weight Sparsity (%)")
    axes[1].set_ylabel("Median Dense Latency (ms)")
    axes[1].set_title("Dense Hardware Latency Remains Flat Despite 99% Sparsity")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_sparsity_acc_latency.png"))
    plt.close(fig)


def plot_generalization(gen_df: pd.DataFrame, out_dir: str) -> None:
    """Accuracy under Gaussian noise, rotation, and brightness/contrast shift."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: Gaussian noise curve for teacher & 25% students
    noise_shifts = ["clean", "noise_0.10", "noise_0.25", "noise_0.40"]
    noise_vals = [0.0, 0.10, 0.25, 0.40]

    for method, wf, lbl in [
        ("teacher_finetuned", 1.0, "Teacher-FT (100%)"),
        ("teacher", 1.0, "Teacher 12ep (100%)"),
        ("scratch", 0.25, "Scratch (25%)"),
        ("pruned_l2_ft", 0.25, "Pruned+FT (25%)"),
        ("distilled", 0.25, "Distilled (25%)"),
        ("pruned_distilled", 0.25, "Pruned+KD (25%)"),
    ]:
        sub = gen_df[(gen_df["method"] == method) & (gen_df["width_fraction"] == wf) & (gen_df["shift"].isin(noise_shifts))]
        if sub.empty:
            continue
        g = sub.groupby("shift")["accuracy"].agg(["mean", "std"]).reindex(noise_shifts)
        g["std"] = g["std"].fillna(0.0)
        axes[0].errorbar(
            noise_vals, g["mean"] * 100.0, yerr=g["std"] * 100.0,
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, capsize=3, label=lbl,
        )
    axes[0].set_xlabel(r"Test Pixel Gaussian Noise $\sigma$")
    axes[0].set_ylabel("Accuracy (%, mean ± std)")
    axes[0].set_title("Robustness Under Unseen Gaussian Noise")
    axes[0].legend(fontsize=8)

    # Right: Grouped bars across Clean, Rot 15, Rot 30, Brightness/Contrast
    other_shifts = ["clean", "rot_15", "rot_30", "bright_contrast"]
    shift_labels = ["Clean", "Rot ±15°", "Rot ±30°", "Bright/Contrast"]
    x = np.arange(len(other_shifts))
    configs = [
        ("teacher_finetuned", 1.0, "Teacher-FT"),
        ("teacher", 1.0, "Teacher 12ep"),
        ("scratch", 0.25, "Scratch 25%"),
        ("pruned_l2_ft", 0.25, "Pruned 25%"),
        ("distilled", 0.25, "Distilled 25%"),
        ("pruned_distilled", 0.25, "Pruned+KD 25%"),
    ]
    configs = [c for c in configs if not gen_df[(gen_df["method"] == c[0]) & (gen_df["width_fraction"] == c[1])].empty]
    bar_w = 0.80 / max(1, len(configs))
    for idx, (m, wf, lbl) in enumerate(configs):
        sub = gen_df[(gen_df["method"] == m) & (gen_df["width_fraction"] == wf)]
        g = sub.groupby("shift")["accuracy"].agg(["mean", "std"]).reindex(other_shifts)
        g["std"] = g["std"].fillna(0.0)
        offset = (idx - (len(configs) - 1) / 2.0) * bar_w
        axes[1].bar(
            x + offset, g["mean"] * 100.0, bar_w,
            yerr=g["std"] * 100.0, capsize=2, color=METHOD_COLORS[m], label=lbl,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(shift_labels)
    axes[1].set_ylabel("Accuracy (%, mean ± std)")
    axes[1].set_title("Generalization Under Rotation & Brightness/Contrast Shifts")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_generalization.png"))
    plt.close(fig)


def plot_ablations(abl_df: pd.DataFrame, out_dir: str) -> None:
    """Grouped bar chart of ablation test accuracies at 25% and 10% width."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))

    order = [
        ("scratch", "Scratch (Hard CE only)"),
        ("distilled", "Distilled (alpha=0.5, T=4)"),
        ("distilled_soft_only", "Distilled Soft-Only (alpha=0)"),
        ("pruned_l2_no_ft", "L2 Pruned (No FT)"),
        ("pruned_l2_ft", "L2 Pruned + FT"),
        ("pruned_random_ft", "Random Pruned + FT"),
        ("pruned_distilled", "L2 Pruned + KD"),
    ]
    x = np.arange(len(order))
    bar_w = 0.35

    for idx, (wf, color, lbl) in enumerate([(0.25, "#1f77b4", "Width = 25%"), (0.10, "#ff7f0e", "Width = 10%")]):
        means, stds = [], []
        for m, _ in order:
            sub = abl_df[(abl_df["method"] == m) & (abl_df["width_fraction"] == wf)]
            means.append(float(sub["accuracy"].mean() * 100.0) if not sub.empty else 0.0)
            s = float(sub["accuracy"].std() * 100.0) if len(sub) > 1 else 0.0
            stds.append(s)
        ax.bar(x + (idx - 0.5) * bar_w, means, bar_w, yerr=stds, capsize=3, color=color, alpha=0.88, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Test Accuracy (%, mean ± std)")
    ax.set_title("Compression & Distillation Ablations (25% and 10% Student Widths)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_ablations.png"))
    plt.close(fig)


def generate_all_plots(dfs: Dict[str, pd.DataFrame], out_dir: str = "results") -> None:
    """Generate all 8 300-DPI PNG plots in `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    lat_sess = dfs.get("latency_single_session")
    plot_accuracy_vs_params(dfs["compression_main"], out_dir)
    plot_latency_vs_params(dfs["compression_main"], out_dir, lat_session_df=lat_sess)
    plot_accuracy_vs_size_mb(dfs["compression_main"], out_dir)
    plot_learning_curves(dfs["learning_curves"], out_dir)
    plot_kd_heatmap(dfs["kd_param_study"], out_dir)
    plot_sparsity_acc_latency(dfs["unstructured_sparsity"], out_dir, lat_session_df=lat_sess)
    plot_generalization(dfs["generalization"], out_dir)
    plot_ablations(dfs["ablations"], out_dir)
