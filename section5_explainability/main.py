"""
main.py — CLI entry point for Section 5: Explainability Evaluation Framework.

Usage:
    python3 -u main.py --quick   # Small subset, 1 seed (~1-2 min on Apple M1 CPU)
    python3 -u main.py --medium  # Full 60k Fashion-MNIST, 3 seeds, N=200 (~12-22 min)
    python3 -u main.py --full    # Full 60k Fashion-MNIST, 3 seeds, N=300 (longest)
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
if not os.environ.get("MPLCONFIGDIR"):
    import tempfile
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section5")

import numpy as np
import torch

from experiments import run_all_experiments, run_control_experiments
from plots import generate_all_plots, generate_control_plots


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
        description="Can a Neural Network Explain Its Own Predictions? Evaluation Framework"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick", action="store_true",
        help="Quick run: 6k subset, 1 seed, N=60 eval images (~1-2 min on CPU).",
    )
    mode_group.add_argument(
        "--medium", action="store_true",
        help="Medium run: full Fashion-MNIST, 3 seeds, N=200 eval images (~12-22 min).",
    )
    mode_group.add_argument(
        "--full", action="store_true",
        help="Full run: full Fashion-MNIST, 3 seeds, N=300 eval images, longest budget.",
    )
    parser.add_argument(
        "--out-dir", type=str, default="results",
        help="Output directory for CSVs and 300-DPI PNG plots (default: results).",
    )
    parser.add_argument(
        "--controls-only", action="store_true",
        help="Run ONLY the follow-up control experiments without altering existing result rows.",
    )
    parser.add_argument(
        "--control-plots-only", action="store_true",
        help="Generate ONLY the 4 new control plots from existing results/ CSVs.",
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

    if args.control_plots_only:
        t_start = time.perf_counter()
        print("Generating ONLY the 4 new control plots from results/ CSVs...", flush=True)
        generate_control_plots(out_dir=args.out_dir)
        elapsed = time.perf_counter() - t_start
        print(f"Completed 4 control plots in {elapsed:.2f}s.", flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    hw_info = collect_hardware_info(device, mode=mode)
    with open(os.path.join(args.out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(hw_info, f, indent=2)

    print("=" * 78, flush=True)
    print(f"Section 5 Explainability Evaluation Framework  |  Mode: {mode.upper()}", flush=True)
    print("=" * 78, flush=True)
    for k, v in hw_info.items():
        print(f"  {k:20s}: {v}", flush=True)
    print("=" * 78, flush=True)

    t_start = time.perf_counter()
    if args.controls_only:
        dfs = run_control_experiments(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)
        elapsed = time.perf_counter() - t_start
        print(f"\nCompleted control experiments in {elapsed:.2f}s. New control CSVs saved in `{args.out_dir}/`.", flush=True)
        return

    dfs = run_all_experiments(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)

    print("Generating 300-DPI PNG plots in results/...", flush=True)
    generate_all_plots(dfs, out_dir=args.out_dir)

    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 78, flush=True)
    print("FAITHFULNESS SUMMARY (SmallCNN_A, mean across seeds)", flush=True)
    print("=" * 78, flush=True)
    f_df = dfs["faithfulness_summary"]
    f_sub = f_df[f_df["model"] == "SmallCNN_A"].groupby(["method", "baseline"], as_index=False).agg(
        del_m=("del_auc_mean", "mean"), del_s=("del_auc_mean", "std"),
        ins_m=("ins_auc_mean", "mean"), ins_s=("ins_auc_mean", "std"),
    )
    print(f_sub.round(4).to_string(index=False), flush=True)

    print("\n" + "=" * 78, flush=True)
    print("CLEVER HANS SPURIOUS TEST SUMMARY", flush=True)
    print("=" * 78, flush=True)
    s_df = dfs["spurious_clever_hans"]
    acc_g = s_df[s_df["record_type"] == "accuracy"].groupby(["model", "condition"])["accuracy"].agg(["mean", "std"])
    print(acc_g.round(4).to_string(), flush=True)

    print(f"\nCompleted in {elapsed:.2f}s. All CSVs and PNG plots saved in `{args.out_dir}/`.", flush=True)


if __name__ == "__main__":
    main()
