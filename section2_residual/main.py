"""
main.py — CLI entry point for Section 2: Residual Connections & Deep Network Performance.

Usage:
    python3 main.py --quick   # Depth [5, 10, 20], 1 seed (~1 min on Apple M1 CPU)
    python3 main.py --medium  # Depth [5, 10, 20, 50], 3 seeds, 5k Fashion-MNIST
    python3 main.py --full    # Depth [5, 10, 20, 50, 100], 3 seeds, 10k Fashion-MNIST
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from typing import Dict

# Suppress noisy library warnings so console shows only our progress & tables
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from experiments import run_all_experiments
from plots import generate_all_plots


# ==============================================================================
# SINGLE CENTRAL SEED
# ==============================================================================
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Fix all RNG seeds in one place for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_cpu_brand() -> str:
    """Return human-readable CPU model name."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def collect_hardware_info(device: torch.device, mode: str) -> Dict[str, str]:
    """Collect OS, CPU, GPU, Python, and PyTorch environment metadata."""
    return {
        "mode": mode,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": _get_cpu_brand(),
        "cpu_logical_cores": str(os.cpu_count()),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_num_threads": str(torch.get_num_threads()),
        "active_device": str(device),
        "cuda_available": str(torch.cuda.is_available()),
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "seed": str(SEED),
    }


def _print_depth_summary(title: str, df: pd.DataFrame) -> None:
    """Print clean mean +- std summary by depth and variant."""
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)
    grouped = (
        df.groupby(["depth", "variant"], sort=False)
        .agg(
            train_err_mean=("train_error", "mean"),
            train_err_std=("train_error", "std"),
            test_err_mean=("test_error", "mean"),
            test_err_std=("test_error", "std"),
            init_ratio=("init_grad_ratio", "median"),
            params=("param_count", "first"),
        )
        .reset_index()
    )
    grouped["train_err_std"] = grouped["train_err_std"].fillna(0.0)
    grouped["test_err_std"] = grouped["test_err_std"].fillna(0.0)
    for _, r in grouped.iterrows():
        print(
            f"  L={int(r['depth']):3d} | {r['variant']:11s} | "
            f"train_err={r['train_err_mean']*100:5.2f}±{r['train_err_std']*100:4.2f}% | "
            f"test_err={r['test_err_mean']*100:5.2f}±{r['test_err_std']*100:4.2f}% | "
            f"init_ratio={r['init_ratio']:.2e} | params={int(r['params'])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Investigating Residual Connections & Deep Network Performance"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Quick run: depth [5, 10, 20], 1 seed, fewer epochs (~1 min on CPU).",
    )
    mode_group.add_argument(
        "--medium",
        action="store_true",
        help="Medium run: depth [5, 10, 20, 50], 3 seeds, 5k Fashion-MNIST (~5-15 min on CPU).",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Full run: depth [5, 10, 20, 50, 100], 3 seeds, 10k Fashion-MNIST.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory for CSVs, hardware JSON, and PNG plots (default: results).",
    )
    args = parser.parse_args()

    if args.medium:
        mode = "medium"
    elif args.full:
        mode = "full"
    else:
        mode = "quick"

    set_global_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)
    hw_info = collect_hardware_info(device, mode=mode)
    with open(os.path.join(args.out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(hw_info, f, indent=2)

    print("=" * 76, flush=True)
    print(f"Section 2 Residual Benchmark  |  Mode: {mode.upper()}", flush=True)
    print("=" * 76, flush=True)
    for k, v in hw_info.items():
        print(f"  {k:20s}: {v}", flush=True)
    print("=" * 76, flush=True)

    t_start = time.perf_counter()
    dfs = run_all_experiments(
        mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED
    )

    print("Generating 300-DPI PNG plots in results/...", flush=True)
    generate_all_plots(dfs, out_dir=args.out_dir)

    elapsed = time.perf_counter() - t_start

    _print_depth_summary("TWO-SPIRALS DEPTH SUMMARY", dfs["depth_sweep_spirals"])
    _print_depth_summary("FASHION-MNIST DEPTH SUMMARY", dfs["depth_sweep_fmnist"])

    print("\n" + "=" * 76)
    print("ABLATIONS SUMMARY (Two-Spirals, mean test error)")
    print("=" * 76)
    abl_sum = (
        dfs["ablations"]
        .groupby(["ablation_group", "ablation_label"], sort=False)["test_error"]
        .agg(["mean", "std"])
        .reset_index()
    )
    abl_sum["std"] = abl_sum["std"].fillna(0.0)
    for _, r in abl_sum.iterrows():
        print(f"  {r['ablation_label']:25s} | test_err={r['mean']*100:5.2f}±{r['std']*100:4.2f}%")

    print("\n" + "=" * 76)
    print("RESIDUAL BRANCH USAGE ||F(h)|| / ||h|| (Two-Spirals, L=20)")
    print("=" * 76)
    if not dfs["alpha_usage"].empty:
        for _, r in dfs["alpha_usage"].iterrows():
            print(
                f"  {r['ablation_label']:25s} | alpha={r['alpha']:.3f} | "
                f"init ||F||/||h||={r['init_F_over_h']:.3f} | "
                f"final ||F||/||h||={r['final_F_over_h']:.3f} | "
                f"final ||aF||/||h||={r['final_alphaF_over_h']:.3f} | "
                f"test_err={r['test_error']*100:5.2f}% | {r['status']}"
            )

    print("\n" + "=" * 76)
    print("DEAD RELU DIAGNOSTICS (Two-Spirals, L=20 across learning rates)")
    print("=" * 76)
    if not dfs["dead_relu_diagnostics"].empty:
        for _, r in dfs["dead_relu_diagnostics"].iterrows():
            print(
                f"  {r['variant']:15s} | lr={r['lr']:.3f} | "
                f"init_dead={r['init_dead_relu_frac']*100:5.1f}% | "
                f"final_dead={r['final_dead_relu_frac']*100:5.1f}% | "
                f"max_layer_dead={r['final_dead_relu_max_layer']*100:5.1f}% | "
                f"test_err={r['test_error']*100:5.2f}% | {r['status']}"
            )

    print("\n" + "=" * 76)
    print("HONEST FAILURE CASES (Two-Spirals)")
    print("=" * 76)
    for _, r in dfs["failure_cases"].iterrows():
        print(
            f"  {r['case_name']:24s} | seed={int(r['seed'])} | lr={r['lr']:.2f} | "
            f"status={r['status']:12s} | train_err={r['train_error']*100:5.2f}% | "
            f"test_err={r['test_error']*100:5.2f}% | init_ratio={r['init_grad_ratio']}",
            flush=True,
        )

    print(f"\nCompleted in {elapsed:.2f}s. All CSVs and PNG plots saved in `{args.out_dir}/`.", flush=True)


if __name__ == "__main__":
    main()
