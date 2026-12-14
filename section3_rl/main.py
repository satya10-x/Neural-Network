"""
main.py — CLI entry point for Section 3: RL Under Changing Environmental Conditions.

Usage:
    python3 -u main.py --quick    # 5 tabular / 3 DQN seeds, 2000 steps (~1-2 min)
    python3 -u main.py --medium   # 20 tabular / 10 DQN seeds, 4000 steps (~8-16 min)
    python3 -u main.py --full     # 30 tabular / 15 DQN seeds, 6000 steps (longest)
    python3 -u main.py --demo     # Interactive viva demo: trains Q + Adaptive eps & prints policy
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import warnings
from typing import Dict

warnings.filterwarnings("ignore")
if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section3")

import numpy as np
import torch

from env import ACTION_ARROWS, GridWorld, build_scenario_env, solve_value_iteration
from experiments import run_all_experiments, run_single_trial
from plots import generate_all_plots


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


def _print_ascii_policy(policy: np.ndarray, env: GridWorld, title: str) -> None:
    print(f"\n{title} (Goal={env.goal}):", flush=True)
    for r in range(env.n_rows):
        cells = []
        for c in range(env.n_cols):
            if (r, c) in env.walls:
                cells.append(" W ")
            elif (r, c) == env.goal:
                cells.append(" G ")
            elif (r, c) in env.traps:
                cells.append(" T ")
            else:
                arr = ACTION_ARROWS[int(policy[env.coord_to_state((r, c))])]
                cells.append(f"S{arr} " if (r, c) == env.start else f" {arr} ")
        print("  " + "|".join(cells), flush=True)


def run_viva_demo() -> None:
    """Interactive live demonstration for viva: trains Q-learning + Adaptive eps, prints policies & trace."""
    print("=" * 72, flush=True)
    print("VIVA DEMO: Q-Learning + Adaptive Epsilon on `sudden_goal_move`", flush=True)
    print("=" * 72, flush=True)
    res = run_single_trial(
        "sudden_goal_move", "q_learning", "adaptive_epsilon",
        env_seed=SEED + 1000, agent_seed=SEED + 5000,
        total_steps=5000, eval_interval=200, alpha=0.5, eps_decay_steps=1200,
        record_traces=True,
    )
    vis = res["visuals"]
    pre_env = GridWorld.from_snapshot(vis["pre_snap"])
    post_env = GridWorld.from_snapshot(vis["post_snap"])
    _print_ascii_policy(vis["pre_policy"], pre_env, "Pre-Change Greedy Policy")
    _print_ascii_policy(vis["post_policy"], post_env, "Post-Change Adapted Greedy Policy")
    print(f"\nPre-change path ({len(vis['pre_trace'])-1} steps):  {vis['pre_trace']}", flush=True)
    print(f"Post-change path ({len(vis['post_trace'])-1} steps): {vis['post_trace']}", flush=True)
    print(
        f"Change detector fired {res['change_detections']}x | "
        f"Adapted={res['recovered']} in {res['adaptation_steps']} steps | "
        f"Post Greedy Return={res['post_change_greedy_return']:.2f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reinforcement Learning under Changing Environmental Conditions"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Quick run (~1-2 min)")
    mode_group.add_argument("--medium", action="store_true", help="Medium run: 20 tabular / 10 DQN seeds (~8-16 min)")
    mode_group.add_argument("--full", action="store_true", help="Full run: 30 tabular / 15 DQN seeds (longest)")
    mode_group.add_argument("--demo", action="store_true", help="Interactive viva demo: prints pre/post ASCII policy & episode trace")
    parser.add_argument("--out-dir", type=str, default="results", help="Output folder (default: results)")
    args = parser.parse_args()

    set_global_seed(SEED)
    if args.demo:
        run_viva_demo()
        return

    if args.medium:
        mode = "medium"
    elif args.full:
        mode = "full"
    else:
        mode = "quick"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    hw_info = collect_hardware_info(device, mode=mode)
    with open(os.path.join(args.out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(hw_info, f, indent=2)

    print("=" * 78, flush=True)
    print(f"Section 3 Adaptive RL Benchmark  |  Mode: {mode.upper()}", flush=True)
    print("=" * 78, flush=True)
    for k, v in hw_info.items():
        print(f"  {k:20s}: {v}", flush=True)
    print("=" * 78, flush=True)

    t_start = time.perf_counter()
    dfs = run_all_experiments(mode=mode, out_dir=args.out_dir, device=device, base_seed=SEED)

    print("Generating 300-DPI PNG plots + episode GIF in results/...", flush=True)
    generate_all_plots(dfs, out_dir=args.out_dir)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 78, flush=True)
    print("MAIN BENCHMARK SUMMARY (`sudden_goal_move` & `wall_opens`, Greedy Eval)", flush=True)
    print("=" * 78, flush=True)
    m_df = dfs["main_comparison"]
    sub = m_df[m_df["scenario"].isin(["sudden_goal_move", "wall_opens"])].groupby(
        ["scenario", "agent", "exploration"], as_index=False
    ).agg(
        post_ret=("post_change_greedy_return", "mean"),
        regret=("cumulative_regret", "mean"),
        rec_rate=("recovered", "mean"),
        adapt_steps=("adaptation_steps", "mean"),
    )
    print(sub.round(3).to_string(index=False), flush=True)
    print(f"\nCompleted in {elapsed:.2f}s. All CSVs, PNGs, and GIF saved in `{args.out_dir}/`.", flush=True)


if __name__ == "__main__":
    main()
