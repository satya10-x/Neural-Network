"""
plots.py — High-resolution (300 DPI) plotting suite for Section 2.

Generates PNG figures in `results/` from the CSV and NPZ outputs saved by `experiments.py`.
"""

import os
import tempfile
from typing import Dict

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section2")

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

VARIANT_COLORS = {
    "plain": "#d62728",
    "residual": "#1f77b4",
    "residual_zeroinit": "#9467bd",
    "residual_scaled": "#17becf",
    "plain+BN": "#ff7f0e",
    "residual+BN": "#2ca02c",
}
VARIANT_MARKERS = {
    "plain": "o",
    "residual": "s",
    "residual_zeroinit": "P",
    "residual_scaled": "*",
    "plain+BN": "^",
    "residual+BN": "D",
}
ALL_VARIANTS = [
    "plain",
    "residual",
    "residual_zeroinit",
    "residual_scaled",
    "plain+BN",
    "residual+BN",
]


def plot_init_gradients(init_df: pd.DataFrame, out_dir: str) -> None:
    """Layer-wise gradient norm ||dL/dh_l|| at init for plain vs residual at each depth."""
    sub_ds = init_df[init_df["dataset"] == "two_spirals"]
    depths = sorted(sub_ds["depth"].unique())
    n_cols = len(depths)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 4.0), squeeze=False)

    for col_idx, d in enumerate(depths):
        ax = axes[0, col_idx]
        for variant in ALL_VARIANTS:
            v_df = sub_ds[(sub_ds["depth"] == d) & (sub_ds["variant"] == variant)].sort_values("layer_idx")
            if v_df.empty:
                continue
            vals = np.clip(v_df["grad_norm_h"].to_numpy(dtype=float), 1e-12, 1e12)
            ax.semilogy(
                v_df["layer_idx"],
                vals,
                color=VARIANT_COLORS[variant],
                linewidth=1.8,
                label=variant,
            )
        ax.set_title(f"Depth $L = {d}$")
        ax.set_xlabel("Layer Index $l$ ($0$=input)")
        if col_idx == 0:
            ax.set_ylabel(r"$\|\nabla_{h_l} L\|_2$ (log scale)")
        if col_idx == n_cols - 1:
            ax.legend(loc="best")

    fig.suptitle("Layer-Wise Activation Gradient Norms at Initialization (Two-Spirals)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_init_gradients.png"), bbox_inches="tight")
    plt.close(fig)


def plot_train_loss_curves(curves_df: pd.DataFrame, out_dir: str) -> None:
    """Training loss curves for plain vs residual (+BN) at each depth."""
    sub_ds = curves_df[curves_df["dataset"] == "two_spirals"]
    depths = sorted(sub_ds["depth"].unique())
    n_cols = len(depths)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 4.0), squeeze=False)

    for col_idx, d in enumerate(depths):
        ax = axes[0, col_idx]
        for arch, use_bn, label in [
            ("plain", False, "plain"),
            ("residual", False, "residual"),
            ("residual_zeroinit", False, "residual_zeroinit"),
            ("residual_scaled", False, "residual_scaled"),
            ("plain", True, "plain+BN"),
            ("residual", True, "residual+BN"),
        ]:
            v_df = sub_ds[
                (sub_ds["depth"] == d) & (sub_ds["arch"] == arch) & (sub_ds["use_bn"] == use_bn)
            ].sort_values("epoch")
            if v_df.empty:
                continue
            ax.plot(
                v_df["epoch"],
                v_df["train_loss"],
                color=VARIANT_COLORS[label],
                linewidth=1.8,
                label=label,
            )
        ax.axhline(0.25, color="gray", linestyle="--", linewidth=1.0, label="target (0.25)")
        ax.set_title(f"Depth $L = {d}$")
        ax.set_xlabel("Epoch")
        if col_idx == 0:
            ax.set_ylabel("Training Cross-Entropy Loss")
        ax.set_ylim(bottom=0.0)
        if col_idx == n_cols - 1:
            ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Training Loss Convergence vs Depth (Two-Spirals)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_train_loss_curves.png"), bbox_inches="tight")
    plt.close(fig)


def plot_error_vs_depth(
    spiral_df: pd.DataFrame,
    fmnist_df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Final train error vs depth & test error vs depth (mean +- std) for both datasets."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    datasets = [
        ("Two-Spirals", spiral_df, 0),
        ("Fashion-MNIST (Subset)", fmnist_df, 1),
    ]
    for ds_title, df, row_idx in datasets:
        for col_idx, (metric, metric_label) in enumerate([
            ("train_error", "Final Train Error (%)"),
            ("test_error", "Final Test Error (%)"),
        ]):
            ax = axes[row_idx, col_idx]
            for variant in ALL_VARIANTS:
                sub = df[df["variant"] == variant]
                if sub.empty:
                    continue
                grouped = sub.groupby("depth")[metric].agg(["mean", "std"]).reset_index()
                grouped["std"] = grouped["std"].fillna(0.0)
                ax.errorbar(
                    grouped["depth"],
                    grouped["mean"] * 100.0,
                    yerr=grouped["std"] * 100.0,
                    marker=VARIANT_MARKERS[variant],
                    color=VARIANT_COLORS[variant],
                    linewidth=2,
                    capsize=3,
                    label=variant,
                )
            ax.set_xlabel("Network Depth $L$")
            ax.set_ylabel(metric_label)
            ax.set_title(f"{ds_title}: {metric_label} vs Depth")
            ax.set_xticks(sorted(df["depth"].unique()))
            ax.set_ylim(bottom=0.0)
            ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_error_vs_depth.png"))
    plt.close(fig)


def plot_grad_ratio_vs_depth(
    spiral_df: pd.DataFrame,
    fmnist_df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Gradient ratio ||g_first|| / ||g_last|| at initialization vs depth."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for ax, (title, df) in zip(axes, [("Two-Spirals", spiral_df), ("Fashion-MNIST", fmnist_df)]):
        for variant in ALL_VARIANTS:
            sub = df[df["variant"] == variant].copy()
            if sub.empty:
                continue
            sub["init_grad_ratio"] = np.clip(sub["init_grad_ratio"].astype(float), 1e-12, 1e12)
            grouped = sub.groupby("depth")["init_grad_ratio"].median().reset_index()
            ax.semilogy(
                grouped["depth"],
                grouped["init_grad_ratio"],
                marker=VARIANT_MARKERS[variant],
                color=VARIANT_COLORS[variant],
                linewidth=2,
                label=variant,
            )
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1.2, label="Ideal ratio = 1")
        ax.axhline(1e-3, color="red", linestyle="--", alpha=0.6, label="Vanishing (< 1e-3)")
        ax.axhline(1e3, color="purple", linestyle="--", alpha=0.6, label="Exploding (> 1e3)")
        ax.set_xlabel("Network Depth $L$")
        ax.set_ylabel(r"Init Gradient Ratio $\|g_{\mathrm{first}}\| / \|g_{\mathrm{last}}\|$")
        ax.set_title(f"{title}: Init Gradient Ratio vs Depth")
        ax.set_xticks(sorted(df["depth"].unique()))
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_grad_ratio_vs_depth.png"))
    plt.close(fig)


def plot_ablations(abl_df: pd.DataFrame, out_dir: str) -> None:
    """Bar chart of architectural/init/activation ablations + alpha sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Bar chart of skip/BN, init, and activation ablations (depth=20)
    bar_groups = abl_df[abl_df["ablation_group"].isin(["skip_and_bn", "init_sweep", "act_sweep"])]
    summary = (
        bar_groups.groupby("ablation_label", sort=False)["test_error"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary["std"] = summary["std"].fillna(0.0)
    y_pos = np.arange(len(summary))
    axes[0].barh(
        y_pos,
        summary["mean"] * 100.0,
        xerr=summary["std"] * 100.0,
        color="#1f77b4",
        alpha=0.85,
        capsize=3,
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(summary["ablation_label"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Test Error (%, mean ± std)")
    axes[0].set_title("Ablations at Depth $L=20$ (Two-Spirals)")

    # Right: Alpha sweep (depth=20, and depth=50 if available in --full)
    for grp, label, color, marker in [
        ("alpha_sweep", "L=20 (no BN)", "#1f77b4", "o"),
        ("alpha_deep50", "L=50 (no BN)", "#d62728", "s"),
    ]:
        sub = abl_df[abl_df["ablation_group"] == grp]
        if sub.empty:
            continue
        grouped = sub.groupby("alpha")["test_error"].agg(["mean", "std"]).reset_index()
        grouped["std"] = grouped["std"].fillna(0.0)
        axes[1].errorbar(
            grouped["alpha"],
            grouped["mean"] * 100.0,
            yerr=grouped["std"] * 100.0,
            marker=marker,
            color=color,
            linewidth=2,
            capsize=3,
            label=label,
        )
    axes[1].set_xlabel(r"Residual Scale $\alpha$ ($h_{l+1} = h_l + \alpha F(h_l)$)")
    axes[1].set_ylabel("Test Error (%, mean ± std)")
    axes[1].set_title(r"Effect of Residual Scale $\alpha$ Without BatchNorm")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_ablations.png"))
    plt.close(fig)


def plot_generalization(gen_df: pd.DataFrame, out_dir: str) -> None:
    """Generalization under unseen test Gaussian noise and reduced training size."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    noise_df = gen_df[gen_df["test_type"] == "input_noise"]
    for variant in ["plain", "residual", "plain+BN", "residual+BN"]:
        sub = noise_df[noise_df["variant"] == variant]
        if sub.empty:
            continue
        grouped = sub.groupby("noise_sigma")["test_error"].agg(["mean", "std"]).reset_index()
        grouped["std"] = grouped["std"].fillna(0.0)
        axes[0].errorbar(
            grouped["noise_sigma"],
            grouped["mean"] * 100.0,
            yerr=grouped["std"] * 100.0,
            marker=VARIANT_MARKERS[variant],
            color=VARIANT_COLORS[variant],
            linewidth=2,
            capsize=3,
            label=variant,
        )
    axes[0].axvline(0.20, color="gray", linestyle=":", label="Train baseline noise")
    axes[0].set_xlabel(r"Added Test Gaussian Noise $\sigma$")
    axes[0].set_ylabel("Test Error (%)")
    axes[0].set_title("Generalization Under Unseen Test Noise ($L=20$)")
    axes[0].legend(fontsize=8)

    size_df = gen_df[gen_df["test_type"] == "train_size"]
    for variant in ["plain", "residual", "residual+BN"]:
        sub = size_df[size_df["variant"] == variant].sort_values("train_frac")
        if sub.empty:
            continue
        axes[1].plot(
            sub["train_frac"] * 100.0,
            sub["test_error"] * 100.0,
            marker=VARIANT_MARKERS[variant],
            color=VARIANT_COLORS[variant],
            linewidth=2,
            label=variant,
        )
    axes[1].set_xlabel("Training Set Size (% of Full Train Split)")
    axes[1].set_ylabel("Test Error (%)")
    axes[1].set_title("Sample Efficiency: Test Error vs Training Set Size ($L=20$)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_generalization.png"))
    plt.close(fig)


def plot_decision_boundaries(npz_path: str, out_dir: str) -> None:
    """2x3 decision-boundary plot for shallow vs deep plain, residual (no BN), and residual+BN."""
    data = np.load(npz_path)
    xx = data["xx"]
    yy = data["yy"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    shallow_d = int(data["shallow_d"][0])
    deep_d = int(data["deep_d"][0])

    panels = [
        (f"plain_L{shallow_d}", f"Plain (no BN), $L={shallow_d}$"),
        (f"residual_L{shallow_d}", f"Residual (no BN, diverged), $L={shallow_d}$"),
        (f"residual+BN_L{shallow_d}", f"Residual + BN, $L={shallow_d}$"),
        (f"plain_L{deep_d}", f"Plain (no BN, collapsed), $L={deep_d}$"),
        (f"residual_L{deep_d}", f"Residual (no BN, diverged), $L={deep_d}$"),
        (f"residual+BN_L{deep_d}", f"Residual + BN, $L={deep_d}$"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, (key, title) in zip(axes.ravel(), panels):
        prob_key = f"prob_{key}"
        if prob_key in data:
            zz = data[prob_key]
            ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.65)
            if zz.min() < 0.5 < zz.max():
                ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.2)
        ax.scatter(
            X_test[y_test == 0, 0], X_test[y_test == 0, 1],
            c="#1f77b4", s=10, edgecolors="none", alpha=0.8, label="Class 0"
        )
        ax.scatter(
            X_test[y_test == 1, 0], X_test[y_test == 1, 1],
            c="#d62728", s=10, edgecolors="none", alpha=0.8, label="Class 1"
        )
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")

    axes[0, 2].legend(loc="upper right", fontsize=8)
    fig.suptitle("Two-Spirals Decision Boundaries: Shallow vs Deep Networks", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_decision_boundaries.png"), bbox_inches="tight")
    plt.close(fig)


def plot_param_study(param_df: pd.DataFrame, out_dir: str) -> None:
    """Plot width and learning rate sweeps at depth L=20."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    w_df = param_df[param_df["experiment"] == "param_width"]
    for variant in ["plain", "residual", "residual+BN"]:
        sub = w_df[w_df["variant"] == variant].sort_values("width")
        if sub.empty:
            continue
        axes[0].plot(
            sub["width"], sub["test_error"] * 100.0,
            marker=VARIANT_MARKERS[variant], color=VARIANT_COLORS[variant],
            linewidth=2, label=variant
        )
    axes[0].set_xlabel("Hidden Width")
    axes[0].set_ylabel("Test Error (%)")
    axes[0].set_title("Parameter Study: Test Error vs Width ($L=20$)")
    axes[0].set_xticks(sorted(w_df["width"].unique()))
    axes[0].legend()

    lr_df = param_df[param_df["experiment"] == "param_lr"]
    for variant in ["plain", "residual", "residual+BN"]:
        sub = lr_df[lr_df["variant"] == variant].sort_values("lr")
        if sub.empty:
            continue
        axes[1].semilogx(
            sub["lr"], sub["test_error"] * 100.0,
            marker=VARIANT_MARKERS[variant], color=VARIANT_COLORS[variant],
            linewidth=2, label=variant
        )
    axes[1].set_xlabel("Learning Rate (log scale)")
    axes[1].set_ylabel("Test Error (%)")
    axes[1].set_title("Parameter Study: Sensitivity to Learning Rate ($L=20$)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_param_study.png"))
    plt.close(fig)


def plot_all_variants_error_vs_depth(
    spiral_df: pd.DataFrame,
    fmnist_df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Dedicated comparison plot: test error vs depth for ALL 6 variants on the same axes."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, (ds_title, df) in zip(
        axes, [("Two-Spirals: All Variants", spiral_df), ("Fashion-MNIST: All Variants", fmnist_df)]
    ):
        for variant in ALL_VARIANTS:
            sub = df[df["variant"] == variant]
            if sub.empty:
                continue
            grouped = sub.groupby("depth")["test_error"].agg(["mean", "std"]).reset_index()
            grouped["std"] = grouped["std"].fillna(0.0)
            ax.errorbar(
                grouped["depth"],
                grouped["mean"] * 100.0,
                yerr=grouped["std"] * 100.0,
                marker=VARIANT_MARKERS[variant],
                color=VARIANT_COLORS[variant],
                linewidth=2,
                markersize=6,
                capsize=3,
                label=variant,
            )
        ax.set_xlabel("Network Depth $L$")
        ax.set_ylabel("Test Error (%, mean ± std)")
        ax.set_title(f"{ds_title} — Test Error vs Depth")
        ax.set_xticks(sorted(df["depth"].unique()))
        ax.set_ylim(bottom=0.0)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_all_variants_error_vs_depth.png"))
    plt.close(fig)


def generate_all_plots(dfs: Dict[str, pd.DataFrame], out_dir: str = "results") -> None:
    """Generate all 300-DPI PNG plots in `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    plot_init_gradients(dfs["init_gradients"], out_dir)
    plot_train_loss_curves(dfs["train_curves"], out_dir)
    plot_error_vs_depth(dfs["depth_sweep_spirals"], dfs["depth_sweep_fmnist"], out_dir)
    plot_all_variants_error_vs_depth(dfs["depth_sweep_spirals"], dfs["depth_sweep_fmnist"], out_dir)
    plot_grad_ratio_vs_depth(dfs["depth_sweep_spirals"], dfs["depth_sweep_fmnist"], out_dir)
    plot_ablations(dfs["ablations"], out_dir)
    plot_generalization(dfs["generalization"], out_dir)
    plot_decision_boundaries(os.path.join(out_dir, "decision_boundaries.npz"), out_dir)
    plot_param_study(dfs["param_study"], out_dir)
