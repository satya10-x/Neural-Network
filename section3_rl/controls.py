"""
controls.py — Control and sensitivity experiments for Section 3 without modifying
existing --medium result rows.

Experiments included:
  1. Longer post-change horizon (3x post-change = 7,500 steps; total 10,000 steps)
     separating slow adaptation from permanent failure (`Did Not Recover` at 5k vs 10k).
  2. Tuning sensitivity across 3 distinct tuning layouts + Q vs SARSA alpha sweep.
  3. `adaptive_epsilon` detector +-30% threshold sensitivity + oracle-reset baseline
     on `unseen_maze_1`, `unseen_maze_2`, and `two_changes`.
  4. Design sensitivity on `wall_opens` & `reward_swap` across `step_cost` and `gamma`.
  5. Equalize DQN to 20 seeds (`seed_idx = 10..19`) on `sudden_goal_move`, `wall_opens`,
     and `reward_swap` (appended cleanly to `results/main_comparison.csv`).
  6. Exact finite-horizon (H=50, undiscounted) backward-DP vs Value Iteration oracle check.

Usage:
    python3 -u controls.py
"""

import os
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from env import (
    build_scenario_env,
    exact_expected_return,
    exact_finite_horizon_optimal_return,
    solve_value_iteration,
)
from experiments import run_single_trial
from metrics import compute_adaptation_time

BASE_SEED = 42
OUT_DIR = "results"

# Match exact --medium tuned hyperparameters from `results/tuning_results.csv`
TUNED_HPS = {
    "q_learning": {"alpha": 0.55, "eps_decay_steps": 2000},
    "sarsa": {"alpha": 0.20, "eps_decay_steps": 2000},
    "dqn": {"lr_dqn": 0.004, "eps_decay_steps": 800},
}


def _seeds_pair(s_i: int) -> Tuple[int, int]:
    """Deterministic disjoint environment and agent seeds matching `experiments.py`."""
    return BASE_SEED + 1000 + s_i * 17, BASE_SEED + 5000 + s_i * 31


def run_oracle_check(out_dir: str = OUT_DIR) -> pd.DataFrame:
    """
    [Control 6]
    Compare exact finite-horizon (H=50, gamma=1.0) backward-DP optimal return against
    infinite-horizon discounted Value Iteration policy return across every scenario phase.
    """
    scenarios = [
        ("sudden_goal_move", None),
        ("wall_opens", None),
        ("reward_swap", None),
        ("gradual_drift", None),
        ("stochastic_slip", None),
        ("high_slip_0.30", 0.30),
        ("unseen_maze_1", None),
        ("unseen_maze_2", None),
        ("two_changes", None),
        ("tuning_layout", None),
        ("tuning_layout_2", None),
        ("tuning_layout_3", None),
    ]
    rows: List[Dict[str, Any]] = []
    for scen_label, slip_ov in scenarios:
        base_scen = "sudden_goal_move" if scen_label == "high_slip_0.30" else scen_label
        total_steps = 5250 if base_scen == "two_changes" else 5000
        env, change_points = build_scenario_env(base_scen, total_steps=total_steps, seed=42, slip_override=slip_ov)

        phases: List[Tuple[str, int]] = [("initial", 0)]
        for idx, ev in enumerate(env.schedule):
            phases.append((f"after_{ev.description}", ev.trigger_step))

        for phase_name, step_target in phases:
            while env.global_step < step_target:
                env.global_step = step_target
                env.check_schedule()

            fh_opt_ret, fh_pi = exact_finite_horizon_optimal_return(env, horizon=env.max_steps_per_episode)
            _, vi_pi_95, _ = solve_value_iteration(env, gamma=0.95)
            _, vi_pi_90, _ = solve_value_iteration(env, gamma=0.90)
            _, vi_pi_99, _ = solve_value_iteration(env, gamma=0.99)

            vi_ret_95 = exact_expected_return(env, vi_pi_95)
            vi_ret_90 = exact_expected_return(env, vi_pi_90)
            vi_ret_99 = exact_expected_return(env, vi_pi_99)
            diff_95 = float(fh_opt_ret - vi_ret_95)

            rows.append({
                "scenario": scen_label,
                "phase": phase_name,
                "step_trigger": step_target,
                "slip_prob": env.slip_prob,
                "finite_horizon_opt_H50": round(fh_opt_ret, 6),
                "vi_policy_ret_gamma95": round(vi_ret_95, 6),
                "vi_policy_ret_gamma90": round(vi_ret_90, 6),
                "vi_policy_ret_gamma99": round(vi_ret_99, 6),
                "diff_fh_minus_vi95": round(diff_95, 6),
                "diff_fh_minus_vi90": round(float(fh_opt_ret - vi_ret_90), 6),
                "diff_fh_minus_vi99": round(float(fh_opt_ret - vi_ret_99), 6),
                "exact_match_gamma95": abs(diff_95) < 1e-6,
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "controls_oracle_check.csv"), index=False)
    return df


def run_dqn_extra_seeds(out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")) -> pd.DataFrame:
    """
    [Control 5]
    Append seeds `seed_idx = 10..19` for DQN across `sudden_goal_move`, `wall_opens`,
    and `reward_swap` into `results/main_comparison.csv` without altering existing rows.
    """
    main_csv = os.path.join(out_dir, "main_comparison.csv")
    existing = pd.read_csv(main_csv)
    target_scenarios = ("sudden_goal_move", "wall_opens", "reward_swap")
    explorations = ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")
    lr_dqn = TUNED_HPS["dqn"]["lr_dqn"]
    eps_dec = TUNED_HPS["dqn"]["eps_decay_steps"]

    new_rows: List[Dict[str, Any]] = []
    done_keys = set(
        zip(
            existing["scenario"],
            existing["agent"],
            existing["exploration"],
            existing["seed_idx"],
        )
    )
    tasks = [
        (scen, expl, s_i)
        for scen in target_scenarios
        for expl in explorations
        for s_i in range(10, 20)
        if (scen, "dqn", expl, s_i) not in done_keys
    ]
    if not tasks:
        print("  [Control 5] Extra DQN seeds 10..19 already present in main_comparison.csv; skipping.", flush=True)
        return existing

    t0 = time.perf_counter()
    for idx, (scen, expl, s_i) in enumerate(tasks, 1):
        es, ags = _seeds_pair(s_i)
        res = run_single_trial(
            scen, "dqn", expl, env_seed=es, agent_seed=ags,
            total_steps=5000, eval_interval=200,
            lr_dqn=lr_dqn, eps_decay_steps=eps_dec,
            device=device,
        )
        new_rows.append({
            "scenario": scen, "agent": "dqn", "exploration": expl,
            "seed_idx": s_i, "env_seed": es, "agent_seed": ags,
            **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
        })
        if idx % 20 == 0 or idx == len(tasks):
            el = time.perf_counter() - t0
            eta = (el / idx) * (len(tasks) - idx)
            print(f"  [Control 5 | {idx:3d}/{len(tasks)} | ETA {eta:.0f}s] {scen} | dqn | {expl} seed={s_i}", flush=True)

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    combined.to_csv(main_csv, index=False)
    return combined


def run_longer_horizon(out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")) -> pd.DataFrame:
    """
    [Control 1]
    Rerun best & key comparison configs on `sudden_goal_move`, `reward_swap`, and `wall_opens`
    with 3x post-change budget (7,500 post-change steps -> 10,000 total steps, change at 2,500).
    Evaluates BOTH `t <= 5000` (original horizon) and `t <= 10000` (3x horizon) on the exact same seeds.
    """
    specs = [
        ("sudden_goal_move", "q_learning", "boltzmann"),
        ("sudden_goal_move", "q_learning", "adaptive_epsilon"),
        ("sudden_goal_move", "q_learning", "epsilon_greedy"),
        ("sudden_goal_move", "sarsa", "ucb"),
        ("sudden_goal_move", "sarsa", "boltzmann"),
        ("sudden_goal_move", "dqn", "ucb"),
        ("sudden_goal_move", "dqn", "adaptive_epsilon"),
        ("reward_swap", "q_learning", "adaptive_epsilon"),
        ("reward_swap", "q_learning", "boltzmann"),
        ("reward_swap", "sarsa", "adaptive_epsilon"),
        ("reward_swap", "dqn", "adaptive_epsilon"),
        ("reward_swap", "dqn", "epsilon_greedy"),
        ("wall_opens", "q_learning", "ucb"),
        ("wall_opens", "q_learning", "adaptive_epsilon"),
        ("wall_opens", "sarsa", "ucb"),
        ("wall_opens", "dqn", "ucb"),
        ("wall_opens", "dqn", "boltzmann"),
        ("wall_opens", "dqn", "epsilon_greedy"),
    ]
    n_seeds = 20
    total_runs = len(specs) * n_seeds
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    done = 0

    for scen, ag, expl in specs:
        hp = TUNED_HPS[ag]
        for s_i in range(n_seeds):
            es, ags = _seeds_pair(s_i)
            res = run_single_trial(
                scen, ag, expl, env_seed=es, agent_seed=ags,
                total_steps=10000, eval_interval=200,
                alpha=hp.get("alpha", 0.35), lr_dqn=hp.get("lr_dqn", 2e-3),
                eps_decay_steps=hp["eps_decay_steps"],
                change_step_override=2500, record_traces=True, device=device,
            )
            curves = res["curves"]
            ev_steps = curves["eval_steps"]
            g_arr = curves["greedy_returns"]
            o_arr = curves["optimal_returns"]

            m_orig = ev_steps <= 5000
            adapt_orig = compute_adaptation_time(
                ev_steps[m_orig], g_arr[m_orig], o_arr[m_orig], t_change=2500, recovery_frac=0.90
            )
            adapt_long = compute_adaptation_time(
                ev_steps, g_arr, o_arr, t_change=2500, recovery_frac=0.90
            )
            post_mask_orig = (ev_steps >= 2500) & (ev_steps <= 5000)

            rows.append({
                "scenario": scen,
                "agent": ag,
                "exploration": expl,
                "seed_idx": s_i,
                "recovered_1x_5k": bool(adapt_orig["recovered"]),
                "adapt_steps_1x_5k": adapt_orig["adaptation_steps"],
                "final_ret_1x_5k": round(float(g_arr[m_orig][-1]), 6),
                "post_ret_1x_5k": round(float(g_arr[post_mask_orig].mean()), 6),
                "recovered_3x_10k": bool(adapt_long["recovered"]),
                "adapt_steps_3x_10k": adapt_long["adaptation_steps"],
                "final_ret_3x_10k": res["final_greedy_return"],
                "post_ret_3x_10k": res["post_change_greedy_return"],
                "regret_3x_10k": res["cumulative_regret"],
            })
            done += 1
        el = time.perf_counter() - t0
        eta = (el / done) * (total_runs - done)
        print(f"  [Control 1 | {done:3d}/{total_runs} | ETA {eta:.0f}s] {scen} | {ag} | {expl}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "controls_longer_horizon.csv"), index=False)
    return df


def run_tuning_sensitivity(out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    [Control 2]
    1. Re-tune Q-learning & SARSA on 3 distinct tuning layouts with independent seeds.
    2. Compare Q-learning vs SARSA across the main 5 scenarios over shared `alpha in {0.20, 0.35, 0.55}`.
    """
    layouts = [
        ("tuning_layout", 9001),
        ("tuning_layout_2", 9101),
        ("tuning_layout_3", 9201),
    ]
    tune_rows: List[Dict[str, Any]] = []
    for lay, seed_base in layouts:
        for ag in ("q_learning", "sarsa"):
            for alpha_v in (0.20, 0.35, 0.55):
                for dec_v in (800, 1400, 2000):
                    for s_i in range(3):
                        res = run_single_trial(
                            lay, ag, "epsilon_greedy",
                            env_seed=seed_base + s_i, agent_seed=seed_base + 500 + s_i,
                            total_steps=3000, eval_interval=100,
                            alpha=alpha_v, eps_decay_steps=dec_v, device=device,
                        )
                        tune_rows.append({
                            "layout": lay, "agent": ag, "alpha": alpha_v,
                            "eps_decay_steps": dec_v, "seed": seed_base + s_i,
                            "post_change_greedy_return": res["post_change_greedy_return"],
                            "final_greedy_return": res["final_greedy_return"],
                            "cumulative_regret": res["cumulative_regret"],
                            "recovered": res["recovered"],
                        })
    tune_df = pd.DataFrame(tune_rows)
    tune_df.to_csv(os.path.join(out_dir, "controls_tuning_sensitivity.csv"), index=False)
    print("  [Control 2a] Saved 3-layout tuning sensitivity (162 runs).", flush=True)

    # Matched alpha sweep across all 5 main scenarios for Q vs SARSA
    scenarios = ("sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip")
    explorations = ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")
    alphas = (0.20, 0.35, 0.55)
    n_seeds = 20
    total_runs = len(scenarios) * 2 * len(explorations) * len(alphas) * n_seeds
    alpha_rows: List[Dict[str, Any]] = []
    done = 0
    t0 = time.perf_counter()

    for scen in scenarios:
        for ag in ("q_learning", "sarsa"):
            for expl in explorations:
                for alpha_v in alphas:
                    for s_i in range(n_seeds):
                        es, ags = _seeds_pair(s_i)
                        res = run_single_trial(
                            scen, ag, expl, env_seed=es, agent_seed=ags,
                            total_steps=5000, eval_interval=200,
                            alpha=alpha_v, eps_decay_steps=2000, device=device,
                        )
                        alpha_rows.append({
                            "scenario": scen, "agent": ag, "exploration": expl,
                            "alpha": alpha_v, "seed_idx": s_i,
                            **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
                        })
                        done += 1
                    if done % 240 == 0 or done == total_runs:
                        el = time.perf_counter() - t0
                        eta = (el / done) * (total_runs - done)
                        print(f"  [Control 2b | {done:4d}/{total_runs} | ETA {eta:.0f}s] {scen} | {ag} | {expl} | alpha={alpha_v}", flush=True)

    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(os.path.join(out_dir, "controls_alpha_ranking.csv"), index=False)
    return tune_df, alpha_df


def run_detector_robustness(out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")) -> pd.DataFrame:
    """
    [Control 3]
    Vary adaptive_epsilon detector parameters +-30% and compare against an `oracle_reset`
    baseline on `unseen_maze_1`, `unseen_maze_2`, and `two_changes`.
    """
    detector_configs: List[Tuple[str, str, bool, Dict[str, Any]]] = [
        ("baseline", "adaptive_epsilon", False, {}),
        ("oracle_reset", "epsilon_greedy", True, {}),
        ("td_fast_minus30", "adaptive_epsilon", False, {"td_ema_fast": 0.35 * 0.70}),
        ("td_fast_plus30", "adaptive_epsilon", False, {"td_ema_fast": 0.35 * 1.30}),
        ("td_slow_minus30", "adaptive_epsilon", False, {"td_ema_slow": 0.02 * 0.70}),
        ("td_slow_plus30", "adaptive_epsilon", False, {"td_ema_slow": 0.02 * 1.30}),
        ("prior_thresh_minus30", "adaptive_epsilon", False, {"prior_ret_thresh": 3.0 * 0.70}),
        ("prior_thresh_plus30", "adaptive_epsilon", False, {"prior_ret_thresh": 3.0 * 1.30}),
        ("cooldown_minus30", "adaptive_epsilon", False, {"boost_cooldown": int(round(400 * 0.70))}),
        ("cooldown_plus30", "adaptive_epsilon", False, {"boost_cooldown": int(round(400 * 1.30))}),
        ("boost_minus30", "adaptive_epsilon", False, {"eps_boost": 0.80 * 0.70}),
        ("boost_plus30_capped", "adaptive_epsilon", False, {"eps_boost": min(1.0, 0.80 * 1.30)}),
    ]
    scenarios = [
        ("unseen_maze_1", 5000),
        ("unseen_maze_2", 5000),
        ("two_changes", 5250),
    ]
    dqn_subset = {"baseline", "oracle_reset", "td_fast_minus30", "td_fast_plus30", "cooldown_minus30", "cooldown_plus30", "boost_minus30", "boost_plus30_capped"}

    rows: List[Dict[str, Any]] = []
    tab_runs = len(scenarios) * 2 * len(detector_configs) * 20
    dqn_runs = len(scenarios) * len(dqn_subset) * 10
    total_runs = tab_runs + dqn_runs
    done = 0
    t0 = time.perf_counter()

    for scen, steps_g in scenarios:
        for ag in ("q_learning", "sarsa", "dqn"):
            n_seeds = 10 if ag == "dqn" else 20
            hp = TUNED_HPS[ag]
            for cfg_name, expl, o_rst, kw in detector_configs:
                if ag == "dqn" and cfg_name not in dqn_subset:
                    continue
                for s_i in range(n_seeds):
                    es, ags = _seeds_pair(s_i)
                    res = run_single_trial(
                        scen, ag, expl, env_seed=es, agent_seed=ags,
                        total_steps=steps_g, eval_interval=200,
                        alpha=hp.get("alpha", 0.35), lr_dqn=hp.get("lr_dqn", 2e-3),
                        eps_decay_steps=hp["eps_decay_steps"],
                        oracle_reset_on_change=o_rst,
                        eps_boost=kw.get("eps_boost", 0.80),
                        td_ema_fast=kw.get("td_ema_fast", 0.35),
                        td_ema_slow=kw.get("td_ema_slow", 0.02),
                        prior_ret_thresh=kw.get("prior_ret_thresh", 3.0),
                        boost_cooldown=kw.get("boost_cooldown", 400),
                        device=device,
                    )
                    rows.append({
                        "scenario": scen, "agent": ag, "config": cfg_name,
                        "seed_idx": s_i, **res,
                    })
                    done += 1
                if done % 100 == 0 or done == total_runs or ag == "dqn":
                    el = time.perf_counter() - t0
                    eta = (el / done) * (total_runs - done)
                    print(f"  [Control 3 | {done:4d}/{total_runs} | ETA {eta:.0f}s] {scen} | {ag} | {cfg_name}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "controls_detector_robustness.csv"), index=False)
    return df


def run_design_sensitivity(out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")) -> pd.DataFrame:
    """
    [Control 4]
    Sweep `step_cost in {-0.01, -0.05, -0.10}` x `gamma in {0.90, 0.95, 0.99}` on `wall_opens`
    and `reward_swap` across Q-learning, SARSA, and DQN (`ucb`, `adaptive_epsilon`, `epsilon_greedy`),
    using 10 seeds per condition so conclusions hold evenly across all 9 cells.
    """
    scenarios = ("wall_opens", "reward_swap")
    agents = ("q_learning", "sarsa", "dqn")
    explorations = ("ucb", "adaptive_epsilon", "epsilon_greedy")
    step_costs = (-0.01, -0.05, -0.10)
    gammas = (0.90, 0.95, 0.99)
    n_seeds = 10

    total_runs = len(scenarios) * len(step_costs) * len(gammas) * len(agents) * len(explorations) * n_seeds
    rows: List[Dict[str, Any]] = []
    done = 0
    t0 = time.perf_counter()

    for scen in scenarios:
        for sc in step_costs:
            for gm in gammas:
                for ag in agents:
                    hp = TUNED_HPS[ag]
                    for expl in explorations:
                        for s_i in range(n_seeds):
                            es, ags = _seeds_pair(s_i)
                            res = run_single_trial(
                                scen, ag, expl, env_seed=es, agent_seed=ags,
                                total_steps=5000, eval_interval=200,
                                gamma=gm,
                                alpha=hp.get("alpha", 0.35),
                                lr_dqn=hp.get("lr_dqn", 2e-3),
                                eps_decay_steps=hp["eps_decay_steps"],
                                step_cost_override=sc,
                                device=device,
                            )
                            rows.append({
                                "scenario": scen, "step_cost": sc, "gamma": gm,
                                "agent": ag, "exploration": expl, "seed_idx": s_i,
                                **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
                            })
                            done += 1
                        if ag == "dqn" or done % 90 == 0 or done == total_runs:
                            el = time.perf_counter() - t0
                            eta = (el / done) * (total_runs - done)
                            print(f"  [Control 4 | {done:4d}/{total_runs} | ETA {eta:.0f}s] {scen} | sc={sc} g={gm} | {ag} | {expl}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "controls_design_sensitivity.csv"), index=False)
    return df


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()
    timings: Dict[str, float] = {}

    print("=" * 74, flush=True)
    print("Section 3 Controls & Sensitivity Runner", flush=True)
    print("=" * 74, flush=True)

    t0 = time.perf_counter()
    oracle_df = run_oracle_check(OUT_DIR)
    timings["oracle_check_s"] = round(time.perf_counter() - t0, 2)
    mismatches = oracle_df[~oracle_df["exact_match_gamma95"]]
    print(f"[Control 6] Oracle check complete in {timings['oracle_check_s']:.2f}s | {len(oracle_df)} phases | mismatches@gamma95={len(mismatches)}", flush=True)

    t0 = time.perf_counter()
    run_dqn_extra_seeds(OUT_DIR, device=device)
    timings["dqn_extra_seeds_s"] = round(time.perf_counter() - t0, 2)
    print(f"[Control 5] DQN 20-seed equalization done in {timings['dqn_extra_seeds_s']:.2f}s", flush=True)

    t0 = time.perf_counter()
    run_longer_horizon(OUT_DIR, device=device)
    timings["longer_horizon_s"] = round(time.perf_counter() - t0, 2)
    print(f"[Control 1] Longer horizon (3x) done in {timings['longer_horizon_s']:.2f}s", flush=True)

    t0 = time.perf_counter()
    run_tuning_sensitivity(OUT_DIR, device=device)
    timings["tuning_sensitivity_s"] = round(time.perf_counter() - t0, 2)
    print(f"[Control 2] 3-layout tuning + alpha ranking done in {timings['tuning_sensitivity_s']:.2f}s", flush=True)

    t0 = time.perf_counter()
    run_detector_robustness(OUT_DIR, device=device)
    timings["detector_robustness_s"] = round(time.perf_counter() - t0, 2)
    print(f"[Control 3] Detector +-30% & oracle-reset done in {timings['detector_robustness_s']:.2f}s", flush=True)

    t0 = time.perf_counter()
    run_design_sensitivity(OUT_DIR, device=device)
    timings["design_sensitivity_s"] = round(time.perf_counter() - t0, 2)
    print(f"[Control 4] Design sensitivity (step_cost x gamma) done in {timings['design_sensitivity_s']:.2f}s", flush=True)

    timings["total_controls_s"] = round(time.perf_counter() - t_all, 2)
    pd.DataFrame([timings]).to_csv(os.path.join(OUT_DIR, "controls_timings.csv"), index=False)
    print("\nALL CONTROLS COMPLETED IN {:.2f}s!".format(timings["total_controls_s"]), flush=True)


if __name__ == "__main__":
    main()
