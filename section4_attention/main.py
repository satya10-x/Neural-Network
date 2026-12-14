"""
main.py — Reproducible CLI entry point for Section 4 Attention Complexity Benchmark.

Usage:
    python main.py --quick   # Fast run (n up to 1024, 3 repeats; < 2 minutes)
    python main.py --full    # Full assignment sweep (n up to 4096, 10 repeats)
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from typing import Dict

import numpy as np
import torch

from analysis import run_all_analysis
from benchmark import get_default_device, run_all_benchmarks


# ==============================================================================
# SINGLE CENTRAL SEED FOR REPRODUCIBILITY
# ==============================================================================
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Fix all RNG seeds in one place so every run is deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_cpu_brand() -> str:
    """Best-effort human-readable CPU model string across macOS / Linux / Windows."""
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


def collect_hardware_info(device: torch.device) -> Dict[str, str]:
    """Gather OS, CPU, GPU, Python, and PyTorch metadata for reproducibility."""
    info = {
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
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Investigating the Computational Complexity of Self-Attention"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmark (n up to 1024, 3 repeats; finishes under 2 minutes).",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run full benchmark (n up to 4096, 10 repeats).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory where CSVs and PNG plots are saved (default: results).",
    )
    args = parser.parse_args()

    # Default to --quick if neither flag is passed explicitly
    quick_mode = True if not args.full else False

    set_global_seed(SEED)
    device = get_default_device()
    hw_info = collect_hardware_info(device)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(hw_info, f, indent=2)

    print("=" * 72)
    print(f"Section 4 Attention Benchmark  |  Mode: {'QUICK' if quick_mode else 'FULL'}")
    print("=" * 72)
    for k, v in hw_info.items():
        print(f"  {k:20s}: {v}")
    print("=" * 72)

    t_start = time.perf_counter()

    csv_path = os.path.join(args.out_dir, "benchmark.csv")
    run_all_benchmarks(quick=quick_mode, output_csv=csv_path, device=device)

    results = run_all_analysis(
        benchmark_csv=csv_path,
        out_dir=args.out_dir,
        device=device,
        quick=quick_mode,
    )

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print("LOG-LOG SCALING REGRESSION SUMMARY (Time & Memory vs Sequence Length n)")
    print("=" * 72)
    print(results["regression"].to_string(index=False))

    print("\n" + "=" * 72)
    print("SCALING ABLATION SUMMARY (With vs Without 1/sqrt(d_k))")
    print("=" * 72)
    print(results["ablation"].to_string(index=False))

    print("\n" + "=" * 72)
    print("SYNTHETIC LONG-RANGE RETRIEVAL ACCURACY")
    print("=" * 72)
    print(results["retrieval"].to_string(index=False))

    print(f"\nCompleted in {elapsed:.2f}s. Outputs saved in `{args.out_dir}/`.")


if __name__ == "__main__":
    main()
