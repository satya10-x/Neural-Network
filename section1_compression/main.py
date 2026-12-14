"""
main.py — CLI entry point for Section 1: Model Compression & Knowledge Distillation.

Usage:
    python3 -u main.py --quick   # Small subset, 1 seed (~1-2 min on Apple M1 CPU)
    python3 -u main.py --medium  # Full 60k Fashion-MNIST, 3 seeds (~10-20 min)
    python3 -u main.py --full    # Full 60k Fashion-MNIST, 3 seeds, more epochs & repeats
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

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from experiments import run_all_experiments, run_followup_experiments, run_teacher_controls
from plots import (
    generate_all_plots,
    plot_accuracy_vs_params,
    plot_generalization,
    plot_latency_vs_params,
    plot_sparsity_acc_latency,
)


# ==============================================================================
# SINGLE CENTRAL SEED
# ==============================================================================
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_cpu_brand() -> str:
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Investigating Model Compression & Knowledge Distillation"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick", action="store_true",
        help="Quick run: 6k subset, 1 seed, few epochs (~1-2 min on CPU).",
    )
    mode_group.add_argument(
        "--medium", action="store_true",
        help="Medium run: full Fashion-MNIST, 3 seeds, full sweeps (~10-20 min on CPU).",
    )
    mode_group.add_argument(
        "--full", action="store_true",
        help="Full run: full Fashion-MNIST, 3 seeds, longest epochs & latency repeats.",
    )
    parser.add_argument(
        "--out-dir", type=str, default="results",
        help="Output directory for CSVs and 300-DPI PNG plots (default: results).",
    )
    parser.add_argument(
        "--controls-only", action="store_true",
        help="Run ONLY teacher control experiments (teacher_finetuned, teacher_long) and append to existing CSVs.",
    )
    parser.add_argument(
        "--followup", action="store_true",
        help="Run ONLY single-session interleaved latency, teacher_finetuned generalization, and 5% hypothesis tests.",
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

    print("=" * 78, flush=True)
    print(f"Section 1 Model Compression Benchmark  |  Mode: {mode.upper()}", flush=True)
    print("=" * 78, flush=True)
    for k, v in hw_info.items():
        print(f"  {k:20s}: {v}", flush=True)
    print("=" * 78, flush=True)

    t_start = time.perf_counter()
    if args.controls_only:
        dfs = run_teacher_controls(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)
    elif args.followup:
        dfs = run_followup_experiments(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)
        print("Re-plotting accuracy Pareto, latency, sparsity, and generalization PNGs with Teacher-FT ref...", flush=True)
        plot_accuracy_vs_params(dfs["compression_main"], args.out_dir)
        plot_latency_vs_params(
            dfs["compression_main"], args.out_dir, lat_session_df=dfs["latency_single_session"]
        )
        plot_sparsity_acc_latency(
            dfs["unstructured_sparsity"], args.out_dir, lat_session_df=dfs["latency_single_session"]
        )
        plot_generalization(dfs["generalization"], args.out_dir)
    else:
        dfs = run_all_experiments(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)
        print("Generating 300-DPI PNG plots in results/...", flush=True)
        generate_all_plots(dfs, out_dir=args.out_dir)

    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 78, flush=True)
    print("MAIN COMPRESSION SUMMARY (mean +- std across seeds)", flush=True)
    print("=" * 78, flush=True)
    main_df = dfs["compression_main"]
    g = (
        main_df.groupby(["method", "width_fraction"], sort=False)
        .agg(
            acc_m=("accuracy", "mean"), acc_s=("accuracy", "std"),
            f1_m=("macro_f1", "mean"),
            ece_m=("ece", "mean"),
            params=("total_params", "first"),
            mb=("size_mb", "first"),
            b1=("latency_b1_ms", "mean"),
            b256=("latency_b256_ms", "mean"),
        )
        .reset_index()
    )
    g["acc_s"] = g["acc_s"].fillna(0.0)
    for _, r in g.iterrows():
        print(
            f"  {r['method']:17s} | w={int(r['width_fraction']*100):3d}% | "
            f"acc={r['acc_m']*100:5.2f}±{r['acc_s']*100:4.2f}% | "
            f"F1={r['f1_m']*100:5.2f}% | ECE={r['ece_m']:.4f} | "
            f"params={int(r['params']):7d} ({r['mb']:.3f} MB) | "
            f"lat_b1={r['b1']:.3f}ms | lat_b256={r['b256']:.3f}ms",
            flush=True,
        )

    print("\n" + "=" * 78, flush=True)
    print("SMALLEST MODELS WITHIN 1% AND 2% OF TEACHER", flush=True)
    print("=" * 78, flush=True)
    print(dfs["smallest_within_threshold"].to_string(index=False), flush=True)

    if args.controls_only:
        print(f"\nCompleted teacher controls in {elapsed:.2f}s. Updated compression_main.csv and smallest_within_threshold.csv.", flush=True)
    elif args.followup:
        print(f"\nCompleted follow-up experiments + plot updates in {elapsed:.2f}s.", flush=True)
    else:
        print(f"\nCompleted in {elapsed:.2f}s. All CSVs and PNG plots saved in `{args.out_dir}/`.", flush=True)


if __name__ == "__main__":
    main()
