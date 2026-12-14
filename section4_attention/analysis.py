"""
analysis.py — Empirical complexity fitting, ablations, synthetic retrieval task,
and high-resolution plotting for Section 4 (Self-Attention Complexity).

Reads `results/benchmark.csv` and produces:
- `results/regression_summary.csv` (log-log slopes, R^2, theoretical exponents)
- `results/ablation_scaling.csv` (with vs without 1/sqrt(d_k) scaling)
- `results/retrieval_task.csv` (long-range copy/retrieval accuracy vs n)
- High-resolution (300 DPI) PNG plots in `results/`
"""

import math
import os
import tempfile
from typing import Any, Dict, List, Tuple

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section4")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly on headless/laptop runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from attention import MultiHeadAttentionLayer


# Consistent visual styling across all figures
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

METHOD_LABELS = {
    "full": "Full Attention $O(n^2 d)$",
    "sparse": "Sparse Window $O(n w d)$",
    "linear": "Linear Attention $O(n d^2)$",
    "rnn": "Simple RNN $O(n d^2)$",
    "linear_layer": "Linear Layer $O(n d^2)$",
}

METHOD_COLORS = {
    "full": "#d62728",
    "sparse": "#1f77b4",
    "linear": "#2ca02c",
    "rnn": "#9467bd",
    "linear_layer": "#ff7f0e",
}

METHOD_MARKERS = {
    "full": "o",
    "sparse": "s",
    "linear": "^",
    "rnn": "D",
    "linear_layer": "v",
}


# ==============================================================================
# 1. LOG-LOG LINEAR REGRESSION
# ==============================================================================

def fit_loglog(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """
    [MY IMPLEMENTATION]
    Fit log10(y) = slope * log10(x) + intercept via least squares.
    Returns (slope, intercept, r_squared).
    """
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    xv = np.log10(x[mask])
    yv = np.log10(y[mask])
    if len(xv) < 2:
        return float("nan"), float("nan"), float("nan")

    slope, intercept = np.polyfit(xv, yv, 1)
    y_pred = slope * xv + intercept
    ss_res = np.sum((yv - y_pred) ** 2)
    ss_tot = np.sum((yv - np.mean(yv)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), float(r2)


def compute_regression_summary(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """
    [MY IMPLEMENTATION]
    Fit log-log slopes vs sequence length n for time, empirical peak memory,
    and analytical score-matrix bytes. Also computes tail slope (excluding
    the smallest n=128) to show how fixed dispatch overhead lowers small-n slopes.
    """
    seq_df = df[(df["experiment"] == "seq_sweep") & (df["status"] == "ok")].copy()

    expected_time_slope = {
        "full": 2.0,
        "sparse": 1.0,
        "linear": 1.0,
        "rnn": 1.0,
        "linear_layer": 1.0,
    }
    expected_mem_slope = {
        "full": 2.0,
        "sparse": 1.0,
        "linear": 1.0,
        "rnn": 1.0,
        "linear_layer": 1.0,
    }

    records: List[Dict[str, Any]] = []
    for method in ["full", "sparse", "linear", "rnn", "linear_layer"]:
        sub = seq_df[seq_df["method"] == method].sort_values("seq_len")
        if sub.empty:
            continue

        n_vals = sub["seq_len"].to_numpy(dtype=float)
        t_vals = sub["median_time_ms"].to_numpy(dtype=float)
        m_vals = sub["peak_mem_bytes"].to_numpy(dtype=float)
        s_vals = sub["score_matrix_bytes"].to_numpy(dtype=float)

        t_slope, t_int, t_r2 = fit_loglog(n_vals, t_vals)
        m_slope, m_int, m_r2 = fit_loglog(n_vals, m_vals)
        s_slope, _, s_r2 = fit_loglog(n_vals, s_vals)

        # Tail slope (n >= 256) to isolate asymptotic regime from small-n overhead
        if len(n_vals) >= 3:
            t_tail_slope, _, t_tail_r2 = fit_loglog(n_vals[1:], t_vals[1:])
        else:
            t_tail_slope, t_tail_r2 = float("nan"), float("nan")

        records.append({
            "method": method,
            "n_points": len(n_vals),
            "max_n": int(n_vals.max()),
            "time_slope_all": round(t_slope, 4),
            "time_r2_all": round(t_r2, 4),
            "time_slope_tail": round(t_tail_slope, 4),
            "time_r2_tail": round(t_tail_r2, 4),
            "theory_time_slope": expected_time_slope[method],
            "mem_slope": round(m_slope, 4),
            "mem_r2": round(m_r2, 4),
            "score_bytes_slope": round(s_slope, 4) if np.isfinite(s_slope) else float("nan"),
            "theory_mem_slope": expected_mem_slope[method],
            "time_intercept": round(t_int, 4),
            "mem_intercept": round(m_int, 4),
        })

    reg_df = pd.DataFrame(records)
    reg_df.to_csv(os.path.join(out_dir, "regression_summary.csv"), index=False)
    return reg_df


# ==============================================================================
# 2. SCALING ABLATION: REMOVING 1 / sqrt(d_k) CAUSES SOFTMAX SATURATION
# ==============================================================================

def run_scaling_ablation(out_dir: str, device: torch.device) -> pd.DataFrame:
    """
    [MY IMPLEMENTATION]
    Demonstrate empirically why scaling by 1 / sqrt(d_k) is essential:
    - Sweep d_k in {8, 16, 32, 64, 128, 256, 512, 1024}
    - Compare `use_scale=True` vs `use_scale=False`:
      1) Variance of dot-product scores (grows as d_k when unscaled!)
      2) Attention weight entropy H = -sum p log p (collapses near 0 -> saturation)
      3) Fraction of saturated rows (max attention weight > 0.99)
      4) Median per-row softmax score gradient ||dL/dS_row||_2 (vanishes on saturated rows!)
    """
    rows: List[Dict[str, Any]] = []
    B, N = 4, 128

    for d_k in [8, 16, 32, 64, 128, 256, 512, 1024]:
        for use_scale in [True, False]:
            Q = torch.randn(B, N, d_k, device=device, requires_grad=True)
            K = torch.randn(B, N, d_k, device=device, requires_grad=True)
            V = torch.randn(B, N, d_k, device=device)

            scores = torch.matmul(Q, K.transpose(-2, -1))
            if use_scale:
                scores = scores / math.sqrt(d_k)
            scores.retain_grad()

            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(weights, V)
            loss = (out ** 2).mean()
            loss.backward()

            with torch.no_grad():
                score_var = float(scores.var().item())
                entropy = -(weights * torch.log(weights + 1e-12)).sum(dim=-1).mean().item()
                max_prob = weights.max(dim=-1).values.mean().item()
                sat_frac = float((weights.max(dim=-1).values > 0.99).float().mean().item())
                row_grad_s = scores.grad.norm(dim=-1)
                med_grad_s = float(row_grad_s.median().item())
                grad_norm_q = float(Q.grad.norm().item())

            rows.append({
                "d_k": d_k,
                "use_scale": use_scale,
                "score_variance": round(score_var, 4),
                "mean_entropy_nats": round(entropy, 4),
                "max_entropy_nats": round(math.log(N), 4),
                "mean_max_weight": round(max_prob, 4),
                "saturated_row_frac": round(sat_frac, 4),
                "median_row_grad_S": med_grad_s,
                "grad_norm_Q": round(grad_norm_q, 6),
            })

    abl_df = pd.DataFrame(rows)
    abl_df.to_csv(os.path.join(out_dir, "ablation_scaling.csv"), index=False)
    return abl_df


# ==============================================================================
# 3. SYNTHETIC LONG-RANGE RETRIEVAL TASK (FULL VS SPARSE VS LINEAR)
# ==============================================================================

def _make_retrieval_batch(
    batch_size: int,
    seq_len: int,
    d_model: int,
    class_embs: torch.Tensor,
    key_marker: torch.Tensor,
    query_marker: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    [MY IMPLEMENTATION]
    Synthetic first-token retrieval dataset:
    - Position 0 holds `key_marker + class_embs[label]`
    - Positions 1 .. N-2 hold Gaussian distractor noise
    - Position N-1 holds `query_marker`
    The model must read the final position N-1 and classify the label from position 0.
    Distance = N - 1, so local sparse attention with half_w < N - 1 cannot reach position 0!
    """
    num_classes = class_embs.size(0)
    labels = torch.randint(0, num_classes, (batch_size,), device=device)
    X = 0.35 * torch.randn(batch_size, seq_len, d_model, device=device)
    X[:, 0, :] = 2.0 * key_marker.unsqueeze(0) + 2.0 * class_embs[labels]
    X[:, -1, :] = 2.0 * query_marker.unsqueeze(0)
    return X, labels


def run_synthetic_retrieval_task(
    out_dir: str,
    device: torch.device,
    quick: bool = False,
) -> pd.DataFrame:
    """
    [MY IMPLEMENTATION]
    Compare 1-layer Full, Sparse (window=64, half_w=32), and Linear attention
    on the long-range retrieval task across increasing sequence lengths.
    """
    d_model = 32
    num_heads = 2
    num_classes = 4
    window_size = 64  # half_w = 32 -> cutoff around N = 33!
    seq_lengths = [16, 32, 64, 128, 256] if quick else [16, 32, 64, 128, 256, 512]
    steps = 120 if quick else 180
    batch_size = 64

    # Fixed orthogonal-ish markers so task difficulty stays uniform across N
    class_embs = torch.randn(num_classes, d_model, device=device)
    class_embs = class_embs / class_embs.norm(dim=-1, keepdim=True)
    key_marker = torch.randn(d_model, device=device)
    key_marker = key_marker / key_marker.norm()
    query_marker = torch.randn(d_model, device=device)
    query_marker = query_marker / query_marker.norm()

    rows: List[Dict[str, Any]] = []
    for n in seq_lengths:
        for mode in ["full", "sparse", "linear"]:
            attn = MultiHeadAttentionLayer(
                d_model=d_model, num_heads=num_heads, mode=mode, window_size=window_size
            ).to(device)
            head = nn.Linear(d_model, num_classes).to(device)
            opt = torch.optim.Adam(list(attn.parameters()) + list(head.parameters()), lr=5e-3)
            loss_fn = nn.CrossEntropyLoss()

            attn.train()
            for _ in range(steps):
                xb, yb = _make_retrieval_batch(
                    batch_size, n, d_model, class_embs, key_marker, query_marker, device
                )
                logits = head(attn(xb)[:, -1, :])
                loss = loss_fn(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

            attn.eval()
            with torch.no_grad():
                x_eval, y_eval = _make_retrieval_batch(
                    256, n, d_model, class_embs, key_marker, query_marker, device
                )
                preds = head(attn(x_eval)[:, -1, :]).argmax(dim=-1)
                acc = float((preds == y_eval).float().mean().item())

            rows.append({
                "seq_len": n,
                "mode": mode,
                "window_size": window_size if mode == "sparse" else 0,
                "distance_to_target": n - 1,
                "test_accuracy": round(acc, 4),
            })

    ret_df = pd.DataFrame(rows)
    ret_df.to_csv(os.path.join(out_dir, "retrieval_task.csv"), index=False)
    return ret_df


# ==============================================================================
# 4. PLOTTING SUITE (HIGH-RES PNGs IN results/)
# ==============================================================================

def _plot_loglog_time(df: pd.DataFrame, reg_df: pd.DataFrame, out_dir: str) -> None:
    seq_df = df[(df["experiment"] == "seq_sweep") & (df["status"] == "ok")]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for method in ["full", "sparse", "linear", "rnn", "linear_layer"]:
        sub = seq_df[seq_df["method"] == method].sort_values("seq_len")
        if sub.empty:
            continue
        reg = reg_df[reg_df["method"] == method].iloc[0]
        label = (
            f"{METHOD_LABELS[method]} "
            f"(slope={reg['time_slope_all']:.2f}, $R^2$={reg['time_r2_all']:.3f})"
        )
        ax.loglog(
            sub["seq_len"],
            sub["median_time_ms"],
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            linewidth=2,
            label=label,
        )

    ax.set_xlabel("Sequence Length $n$ (log scale)")
    ax.set_ylabel("Median Wall-Clock Time (ms, log scale)")
    ax.set_title("Execution Time Scaling vs Sequence Length $n$ ($d=128, h=4, w=32$)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_loglog_time_vs_n.png"))
    plt.close(fig)


def _plot_loglog_memory(df: pd.DataFrame, reg_df: pd.DataFrame, out_dir: str) -> None:
    seq_df = df[(df["experiment"] == "seq_sweep") & (df["status"] == "ok")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # Left panel: Empirical peak tensor memory
    for method in ["full", "sparse", "linear", "rnn", "linear_layer"]:
        sub = seq_df[seq_df["method"] == method].sort_values("seq_len")
        if sub.empty:
            continue
        reg = reg_df[reg_df["method"] == method].iloc[0]
        axes[0].loglog(
            sub["seq_len"],
            sub["peak_mem_bytes"] / (1024 ** 2),
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            linewidth=2,
            label=f"{method} (slope={reg['mem_slope']:.2f})",
        )
    axes[0].set_xlabel("Sequence Length $n$")
    axes[0].set_ylabel("Empirical Peak Tensor Memory (MB)")
    axes[0].set_title("Empirical Peak Tensor Memory vs $n$")
    axes[0].legend()

    # Right panel: Explicit score/state matrix bytes
    for method in ["full", "sparse", "linear"]:
        sub = seq_df[seq_df["method"] == method].sort_values("seq_len")
        if sub.empty:
            continue
        reg = reg_df[reg_df["method"] == method].iloc[0]
        axes[1].loglog(
            sub["seq_len"],
            sub["score_matrix_bytes"] / (1024 ** 2),
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            linewidth=2,
            label=f"{method} score/state (slope={reg['score_bytes_slope']:.2f})",
        )
    axes[1].set_xlabel("Sequence Length $n$")
    axes[1].set_ylabel("Intermediate Score/State Matrix (MB)")
    axes[1].set_title("Analytical Attention Score/State Memory vs $n$")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_loglog_memory_vs_n.png"))
    plt.close(fig)


def _plot_theory_vs_empirical(df: pd.DataFrame, out_dir: str) -> None:
    seq_df = df[(df["experiment"] == "seq_sweep") & (df["status"] == "ok")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    for method in ["full", "sparse", "linear"]:
        sub = seq_df[seq_df["method"] == method].sort_values("seq_len")
        if sub.empty:
            continue
        n = sub["seq_len"].to_numpy(dtype=float)
        t = sub["median_time_ms"].to_numpy(dtype=float)
        flops = sub["analytical_flops"].to_numpy(dtype=float)

        # Normalize both empirical runtime and theoretical FLOPs to their value at min(n)
        t_norm = t / t[0]
        f_norm = flops / flops[0]

        axes[0].loglog(
            n, t_norm, marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, label=f"{method} (empirical time)"
        )
        axes[0].loglog(
            n, f_norm, linestyle="--", color=METHOD_COLORS[method],
            linewidth=1.5, alpha=0.8, label=f"{method} (theory FLOPs)"
        )

        # Panel 2: Empirical runtime vs Analytical FLOPs directly
        axes[1].loglog(
            flops / 1e6, t, marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, label=METHOD_LABELS[method]
        )

    axes[0].set_xlabel("Sequence Length $n$")
    axes[0].set_ylabel("Growth Factor Relative to $n=128$")
    axes[0].set_title("Normalized Theory FLOPs vs Empirical Wall-Clock Scaling")
    axes[0].legend(fontsize=7.5)

    axes[1].set_xlabel("Analytical MFLOPs")
    axes[1].set_ylabel("Median Wall-Clock Time (ms)")
    axes[1].set_title("Wall-Clock Time vs Analytical FLOPs")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_theory_vs_empirical.png"))
    plt.close(fig)


def _plot_time_vs_heads(df: pd.DataFrame, out_dir: str) -> None:
    sub_all = df[(df["experiment"] == "head_sweep") & (df["status"] == "ok")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for method in ["full", "sparse", "linear"]:
        sub = sub_all[sub_all["method"] == method].sort_values("num_heads")
        if sub.empty:
            continue
        axes[0].plot(
            sub["num_heads"], sub["median_time_ms"],
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, label=METHOD_LABELS[method]
        )
        axes[1].plot(
            sub["num_heads"], sub["analytical_flops"] / 1e6,
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, label=method
        )

    axes[0].set_xlabel("Number of Heads $h$ (fixed $d=256$)")
    axes[0].set_ylabel("Median Time (ms)")
    axes[0].set_title("Wall-Clock Time vs Number of Heads $h$")
    axes[0].set_xticks(sorted(sub_all["num_heads"].unique()))
    axes[0].legend()

    axes[1].set_xlabel("Number of Heads $h$ (fixed $d=256, d_k=d/h$)")
    axes[1].set_ylabel("Analytical MFLOPs")
    axes[1].set_title("Analytical FLOPs vs Number of Heads $h$")
    axes[1].set_xticks(sorted(sub_all["num_heads"].unique()))
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_time_vs_heads.png"))
    plt.close(fig)


def _plot_time_vs_d(df: pd.DataFrame, out_dir: str) -> None:
    sub_all = df[(df["experiment"] == "dim_sweep") & (df["status"] == "ok")]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for method in ["full", "sparse", "linear", "rnn", "linear_layer"]:
        sub = sub_all[sub_all["method"] == method].sort_values("d_model")
        if sub.empty:
            continue
        ax.plot(
            sub["d_model"], sub["median_time_ms"],
            marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
            linewidth=2, label=METHOD_LABELS[method]
        )

    ax.set_xlabel("Embedding Dimension $d$")
    ax.set_ylabel("Median Wall-Clock Time (ms)")
    ax.set_title("Wall-Clock Time vs Embedding Dimension $d$ (fixed $n, h=4$)")
    ax.set_xticks(sorted(sub_all["d_model"].unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_time_vs_d.png"))
    plt.close(fig)


def _plot_error_vs_window(df: pd.DataFrame, out_dir: str) -> None:
    sub_all = df[
        (df["experiment"] == "window_sweep")
        & (df["method"] == "sparse")
        & (df["status"] == "ok")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for input_type, color, marker in [("random", "#1f77b4", "o"), ("structured", "#2ca02c", "s")]:
        sub = sub_all[sub_all["input_type"] == input_type].sort_values("window_size")
        if sub.empty:
            continue
        axes[0].plot(
            sub["window_size"], sub["rel_error_vs_full"],
            marker=marker, color=color, linewidth=2, label=f"{input_type} inputs"
        )
        axes[1].plot(
            sub["window_size"], sub["median_time_ms"],
            marker=marker, color=color, linewidth=2, label=f"sparse ({input_type})"
        )

    full_ref = df[
        (df["experiment"] == "window_sweep")
        & (df["method"] == "full")
        & (df["status"] == "ok")
    ]["median_time_ms"].mean()
    if np.isfinite(full_ref):
        axes[1].axhline(full_ref, color="#d62728", linestyle="--", label=f"full baseline ({full_ref:.2f} ms)")

    axes[0].set_xlabel("Sparse Window Size $w$")
    axes[0].set_ylabel(r"Relative Error $\|O_{\mathrm{full}} - O_{\mathrm{sparse}}\| / \|O_{\mathrm{full}}\|$")
    axes[0].set_title("Approximation Error vs Window Size $w$")
    axes[0].legend()

    axes[1].set_xlabel("Sparse Window Size $w$")
    axes[1].set_ylabel("Median Time (ms)")
    axes[1].set_title("Sparse Runtime vs Window Size $w$")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_error_vs_window.png"))
    plt.close(fig)


def _plot_sparse_speedup(df: pd.DataFrame, out_dir: str) -> None:
    seq_df = df[(df["experiment"] == "seq_sweep") & (df["status"] == "ok")]
    full_df = seq_df[seq_df["method"] == "full"].set_index("seq_len")
    sparse_df = seq_df[seq_df["method"] == "sparse"].set_index("seq_len")
    linear_df = seq_df[seq_df["method"] == "linear"].set_index("seq_len")

    common_n = sorted(set(full_df.index) & set(sparse_df.index))
    if not common_n:
        return

    speedup_sparse = [full_df.loc[n, "median_time_ms"] / sparse_df.loc[n, "median_time_ms"] for n in common_n]
    mem_ratio_sparse = [full_df.loc[n, "peak_mem_bytes"] / max(1, sparse_df.loc[n, "peak_mem_bytes"]) for n in common_n]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(common_n, speedup_sparse, marker="s", color="#1f77b4", linewidth=2, label="Sparse ($w=32$) speedup")
    if set(linear_df.index) >= set(common_n):
        speedup_linear = [full_df.loc[n, "median_time_ms"] / linear_df.loc[n, "median_time_ms"] for n in common_n]
        axes[0].plot(common_n, speedup_linear, marker="^", color="#2ca02c", linewidth=2, label="Linear speedup")
    axes[0].axhline(1.0, color="gray", linestyle="--", label="Break-even (1.0x)")
    axes[0].set_xlabel("Sequence Length $n$")
    axes[0].set_ylabel("Speedup Over Full Attention ($T_{\\mathrm{full}} / T_{\\mathrm{method}}$)")
    axes[0].set_title("Wall-Clock Speedup vs Sequence Length $n$")
    axes[0].legend()

    axes[1].plot(common_n, mem_ratio_sparse, marker="s", color="#1f77b4", linewidth=2, label="Empirical Tensor Mem Reduction")
    score_ratio = [full_df.loc[n, "score_matrix_bytes"] / max(1, sparse_df.loc[n, "score_matrix_bytes"]) for n in common_n]
    axes[1].plot(common_n, score_ratio, marker="o", linestyle="--", color="#ff7f0e", linewidth=2, label="Score Matrix Bytes Reduction")
    axes[1].set_xlabel("Sequence Length $n$")
    axes[1].set_ylabel("Memory Reduction Factor ($M_{\\mathrm{full}} / M_{\\mathrm{sparse}}$)")
    axes[1].set_title("Memory Savings of Sparse over Full Attention")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_sparse_speedup.png"))
    plt.close(fig)


def _plot_ablations(abl_df: pd.DataFrame, ret_df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

    scaled = abl_df[abl_df["use_scale"] == True].sort_values("d_k")
    unscaled = abl_df[abl_df["use_scale"] == False].sort_values("d_k")

    # (a) Score variance vs d_k
    axes[0, 0].plot(unscaled["d_k"], unscaled["score_variance"], marker="o", color="#d62728", linewidth=2, label="Unscaled ($q \\cdot k$)")
    axes[0, 0].plot(scaled["d_k"], scaled["score_variance"], marker="s", color="#1f77b4", linewidth=2, label="Scaled ($q \\cdot k / \\sqrt{d_k}$)")
    axes[0, 0].set_xscale("log", base=2)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("$d_k$")
    axes[0, 0].set_ylabel("Empirical Score Variance")
    axes[0, 0].set_title("(a) Dot-Product Score Variance: $\\mathrm{Var}(q \\cdot k) \\approx d_k$")
    axes[0, 0].legend()

    # (b) Softmax entropy vs d_k
    axes[0, 1].plot(unscaled["d_k"], unscaled["mean_entropy_nats"], marker="o", color="#d62728", linewidth=2, label="Unscaled (saturates)")
    axes[0, 1].plot(scaled["d_k"], scaled["mean_entropy_nats"], marker="s", color="#1f77b4", linewidth=2, label="Scaled ($1/\\sqrt{d_k}$)")
    axes[0, 1].set_xscale("log", base=2)
    axes[0, 1].set_xlabel("$d_k$")
    axes[0, 1].set_ylabel("Mean Attention Entropy (nats)")
    axes[0, 1].set_title("(b) Softmax Saturation: Entropy Drops Without Scaling")
    axes[0, 1].legend()

    # (c) Median per-row score gradient vs d_k (shows vanishing gradients from softmax saturation)
    axes[1, 0].plot(unscaled["d_k"], unscaled["median_row_grad_S"], marker="o", color="#d62728", linewidth=2, label="Unscaled (collapses as rows saturate)")
    axes[1, 0].plot(scaled["d_k"], scaled["median_row_grad_S"], marker="s", color="#1f77b4", linewidth=2, label="Scaled ($1/\\sqrt{d_k}$, stable)")
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("$d_k$")
    axes[1, 0].set_ylabel(r"Median Row $\|\nabla_S L\|_2$")
    axes[1, 0].set_title("(c) Score Gradient Vanishing from Softmax Saturation")
    axes[1, 0].legend()

    # (d) Synthetic long-range retrieval accuracy vs n
    for mode in ["full", "sparse", "linear"]:
        sub = ret_df[ret_df["mode"] == mode].sort_values("seq_len")
        if sub.empty:
            continue
        axes[1, 1].plot(
            sub["seq_len"], sub["test_accuracy"] * 100.0,
            marker=METHOD_MARKERS[mode], color=METHOD_COLORS[mode],
            linewidth=2, label=mode
        )
    axes[1, 1].axvline(32, color="gray", linestyle=":", label="Sparse half-window ($w/2 = 32$)")
    axes[1, 1].axhline(25.0, color="black", linestyle="--", alpha=0.5, label="Random chance (25%)")
    axes[1, 1].set_xscale("log", base=2)
    axes[1, 1].set_ylim(0, 108)
    axes[1, 1].set_xlabel("Sequence Length $n$")
    axes[1, 1].set_ylabel("Retrieval Accuracy (%)")
    axes[1, 1].set_title("(d) Synthetic Long-Range Retrieval Accuracy ($w=64$)")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_ablations.png"))
    plt.close(fig)


def _plot_generalization(df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: dtype sweep
    dt_df = df[(df["experiment"] == "dtype_sweep") & (df["status"] == "ok")]
    if not dt_df.empty:
        dtypes = sorted(dt_df["dtype"].unique())
        x = np.arange(len(dtypes))
        width = 0.25
        for idx, method in enumerate(["full", "sparse", "linear"]):
            vals = []
            for dt in dtypes:
                row = dt_df[(dt_df["dtype"] == dt) & (dt_df["method"] == method)]
                vals.append(float(row["median_time_ms"].iloc[0]) if not row.empty else 0.0)
            axes[0].bar(x + (idx - 1) * width, vals, width, label=method, color=METHOD_COLORS[method])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(dtypes)
        axes[0].set_ylabel("Median Time (ms)")
        axes[0].set_title("Precision Generalization (fp32 vs bf16/fp16)")
        axes[0].legend()

    # Right: batch sweep
    b_df = df[(df["experiment"] == "batch_sweep") & (df["status"] == "ok")]
    if not b_df.empty:
        for method in ["full", "sparse", "linear"]:
            sub = b_df[b_df["method"] == method].sort_values("batch_size")
            if sub.empty:
                continue
            axes[1].plot(
                sub["batch_size"], sub["median_time_ms"],
                marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                linewidth=2, label=method
            )
        axes[1].set_xlabel("Batch Size $B$")
        axes[1].set_ylabel("Median Time (ms)")
        axes[1].set_title("Batch Size Scaling ($B \\in \\{1, 4, 8\\}$)")
        axes[1].set_xticks(sorted(b_df["batch_size"].unique()))
        axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_generalization.png"))
    plt.close(fig)


def run_all_analysis(
    benchmark_csv: str = "results/benchmark.csv",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    quick: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Run regressions, scaling ablation, synthetic retrieval task, and save all PNG plots.
    """
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(benchmark_csv)

    print("Running log-log regression analysis...")
    reg_df = compute_regression_summary(df, out_dir)

    print("Running 1/sqrt(d_k) scaling ablation...")
    abl_df = run_scaling_ablation(out_dir, device=device)

    print("Running synthetic long-range retrieval task...")
    ret_df = run_synthetic_retrieval_task(out_dir, device=device, quick=quick)

    print("Generating high-resolution plots in results/...")
    _plot_loglog_time(df, reg_df, out_dir)
    _plot_loglog_memory(df, reg_df, out_dir)
    _plot_theory_vs_empirical(df, out_dir)
    _plot_time_vs_heads(df, out_dir)
    _plot_time_vs_d(df, out_dir)
    _plot_error_vs_window(df, out_dir)
    _plot_sparse_speedup(df, out_dir)
    _plot_ablations(abl_df, ret_df, out_dir)
    _plot_generalization(df, out_dir)

    return {
        "benchmark": df,
        "regression": reg_df,
        "ablation": abl_df,
        "retrieval": ret_df,
    }
