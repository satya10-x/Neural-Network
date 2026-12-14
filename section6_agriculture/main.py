"""
main.py - Reproducible CLI entrypoint for Section 6:
"Intelligent Agriculture: Can Multiple Sensor Measurements Predict Crop Stress?"

Modes:
  --quick   : Fast ~1-2 min smoke/dev run (2 seeds, reduced grid)
  --medium  : Main benchmark (~2-5 min on M1 CPU, 5 chamber seeds, full sweep)
  --full    : Extended 7-seed benchmark with denser permutations
  --demo    : Interactive CLI decision-support demo on held-out test rows
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings

# Suppress noisy sklearn / matplotlib deprecation and config notices cleanly.
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import torch

from data import (
    ALL_FEATURES,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_URL,
    TrainOnlyPreprocessor,
    derive_growth_alert_labels,
    load_tomato_sensor_dataset,
    make_chamber_split,
)
from decision_support import SensorQualityGate, generate_advisory, optimize_cost_threshold
from controls import run_controls
from loco_sweeps import run_loco_sweeps
from experiments import run_all_experiments
from missingness import inject_missingness, inject_sensor_noise_and_faults
from models import build_classifier
from plots import generate_all_plots

SEED = 42


def set_global_seed(seed: int) -> None:
    """Fix all RNG seeds in a single place."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_hardware_info(results_dir: str, mode: str, elapsed_sec: float) -> None:
    """Record reproducible hardware, Python/PyTorch versions, and run mode."""
    info = {
        "mode": mode,
        "seed": SEED,
        "elapsed_seconds": round(elapsed_sec, 2),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dataset_doi": DATASET_DOI,
        "dataset_url": DATASET_URL,
        "dataset_license": DATASET_LICENSE,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def run_demo() -> None:
    """Run the end-to-end decision-support pipeline on sample test rows and fault injections."""
    set_global_seed(SEED)
    df = load_tomato_sensor_dataset()
    tr_df, va_df, te_df = make_chamber_split(df, seed=SEED)
    y_tr, [y_va, y_te], _ = derive_growth_alert_labels(tr_df, [va_df, te_df])

    prep = TrainOnlyPreprocessor("median", seed=SEED).fit(tr_df[ALL_FEATURES])
    clf = build_classifier("rf", {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 2}, seed=SEED)
    clf.fit(prep.transform_imputed(tr_df[ALL_FEATURES]), y_tr)

    p_va = clf.predict_proba(prep.transform_imputed(va_df[ALL_FEATURES]))[:, 1]
    opt = optimize_cost_threshold(y_va, p_va, cost_fp=1.0, cost_fn=5.0)
    tau = opt["tau_val"]

    gate = SensorQualityGate(ALL_FEATURES).fit(tr_df[ALL_FEATURES])
    sample_idx = np.linspace(0, len(te_df) - 1, 6, dtype=int)
    sample_te = te_df.iloc[sample_idx].copy().reset_index(drop=True)
    y_sample_te = y_te[sample_idx]

    # Corrupt row 4 with missing sensors and row 5 with severe out-of-range fault so the gate fires visibly.
    X_demo = sample_te[ALL_FEATURES].copy()
    X_demo.loc[4, ["tair_7d_mean", "rh_7d_mean", "vpd_7d_mean", "co2_7d_mean", "rad_7d_mean", "plant_height"]] = np.nan
    X_demo.loc[5, "tair_7d_mean"] = 68.0  # physical out-of-range fault!

    g_fail, g_reasons, _ = gate.inspect_batch(X_demo)
    probs = clf.predict_proba(prep.transform_imputed(X_demo))[:, 1]

    print(f"\n=== Controlled-Environment Decision-Support Prototype Demo (tau_val={tau:.3f}) ===")
    for i in range(len(X_demo)):
        adv = generate_advisory(X_demo.iloc[i], float(probs[i]), tau, bool(g_fail[i]), g_reasons[i])
        print(
            f"Row {i} | Chamber={sample_te.iloc[i]['chamber_id']} DAS={int(X_demo.iloc[i]['DAS']):2d} "
            f"TrueAlert={int(y_sample_te[i])} | Action={adv['action']:21s} P={adv['alert_prob']:.3f} "
            f"| {adv['reason']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 6: Multi-Sensor Crop Growth & Stress Benchmark")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--quick", action="store_true", help="Fast smoke run (2 seeds)")
    grp.add_argument("--medium", action="store_true", help="Standard 5-seed benchmark")
    grp.add_argument("--full", action="store_true", help="Full 7-seed benchmark")
    grp.add_argument("--controls", action="store_true", help="Run additive control experiments only")
    grp.add_argument("--loco-sweeps", action="store_true", help="Run 7-chamber LOCO sweeps & plots only")
    parser.add_argument("--demo", action="store_true", help="Run interactive advisory demo")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory (default: results)")
    args = parser.parse_args()

    if args.demo and not (args.quick or args.medium or args.full or args.controls or args.loco_sweeps):
        run_demo()
        return

    if args.loco_sweeps:
        set_global_seed(SEED)
        t0 = time.perf_counter()
        print(f"[Section 6] Starting mode=loco_sweeps | seed={SEED}", flush=True)

        def progress_l(done: int, total: int, label: str) -> None:
            elapsed = time.perf_counter() - t0
            pct = 100.0 * done / max(total, 1)
            eta = (elapsed / max(done, 1)) * max(total - done, 0)
            print(f"  [{done:2d}/{total:2d} | {pct:5.1f}% | ETA {eta:5.1f}s] {label}", flush=True)

        run_loco_sweeps(base_seed=SEED, progress_cb=progress_l)
        elapsed = time.perf_counter() - t0
        print(f"[Section 6] Finished mode=loco_sweeps in {elapsed:.2f}s", flush=True)
        return

    if args.controls:
        set_global_seed(SEED)
        t0 = time.perf_counter()
        print(f"[Section 6] Starting mode=controls | seed={SEED}", flush=True)

        def progress_c(done: int, total: int, label: str) -> None:
            elapsed = time.perf_counter() - t0
            pct = 100.0 * done / max(total, 1)
            eta = (elapsed / max(done, 1)) * max(total - done, 0)
            print(f"  [{done:2d}/{total:2d} | {pct:5.1f}% | ETA {eta:5.1f}s] {label}", flush=True)

        run_controls(base_seed=SEED, progress_cb=progress_c)
        elapsed = time.perf_counter() - t0
        print(f"[Section 6] Finished mode=controls in {elapsed:.2f}s", flush=True)
        return

    mode = "quick" if args.quick else ("full" if args.full else ("medium" if args.medium else "quick"))
    set_global_seed(SEED)
    t0 = time.perf_counter()
    print(f"[Section 6] Starting mode={mode} | seed={SEED} | device={'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)

    def progress(done: int, total: int, label: str) -> None:
        elapsed = time.perf_counter() - t0
        pct = 100.0 * done / max(total, 1)
        eta = (elapsed / max(done, 1)) * max(total - done, 0)
        print(f"  [{done:2d}/{total:2d} | {pct:5.1f}% | ETA {eta:5.1f}s] {label}", flush=True)

    out_dir_arg = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out_dir)
    run_all_experiments(mode=mode, base_seed=SEED, progress_cb=progress, out_dir=out_dir_arg)
    results_dir = out_dir_arg
    plot_paths = generate_all_plots(results_dir)
    elapsed = time.perf_counter() - t0
    save_hardware_info(results_dir, mode=mode, elapsed_sec=elapsed)
    print(f"[Section 6] Finished mode={mode} in {elapsed:.1f}s | generated {len(plot_paths)} plots in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
