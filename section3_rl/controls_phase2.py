"""
controls_phase2.py — Second-round controls & 20-seed unification for Section 3
without changing any existing CSV rows.

Tasks performed cleanly and reproducibly:
  1. Extend DQN to 20 seeds (`seed_idx = 10..19`) on `gradual_drift` and
     `stochastic_slip` (appended directly to `results/main_comparison.csv`).
  2. Recompute regret, 90%-recovery, and adaptation time against the exact
     finite-horizon (H=50, undiscounted) backward-DP optimum on every oracle-mismatch
     phase (`stochastic_slip` post-change `8.744045` vs `6.505906`, and
     `high_slip_0.30` initial/post `9.267691`/`9.555782` vs `9.239623`/`9.553612`),
     saving old-vs-new paired rows in `results/controls_oracle_recomputed.csv`.
  3. Build `results/eval_curves_20seed.csv` and `results/episode_curves_20seed.csv`
     across all 5 scenarios using the exact same `n=20` seeds (`0..19`) for all
     plotted agents (Q, SARSA, DQN) and true H=50 oracle on `stochastic_slip`, then
     regenerate Figures 1, 2, 3, 4, and 6.
  4. Rerun `reward_swap` design sensitivity (`step_cost in {-0.01, -0.05, -0.10}` x
     `gamma in {0.90, 0.95, 0.99}`, `n=20` seeds) with post-change `step_cost = -0.08`
     preserved (`results/controls_design_sensitivity_reward_swap_fixed08.csv`), and
     run an automated consistency check asserting `(sc=-0.05, gamma=0.95)` matches
     `results/main_comparison.csv` identically across all 20 seeds.

Usage:
    python3 -u controls_phase2.py
"""

import os
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")
if not os.environ.get("MPLCONFIGDIR"):
    import tempfile
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section3")

import numpy as np
import pandas as pd
import torch

from env import build_scenario_env, exact_finite_horizon_optimal_return
from experiments import run_single_trial
from metrics import bootstrap_ci95, compute_adaptation_time, compute_cumulative_regret
from plots import (
    plot_adaptation_time_bars,
    plot_cumulative_regret,
    plot_episode_training_rewards,
    plot_greedy_eval_curves,
    plot_policy_stability_bars,
)

BASE_SEED = 42
OUT_DIR = "results"

TUNED_HPS = {
    "q_learning": {"alpha": 0.55, "eps_decay_steps": 2000},
    "sarsa": {"alpha": 0.20, "eps_decay_steps": 2000},
    "dqn": {"lr_dqn": 0.004, "eps_decay_steps": 800},
    "random": {},
}


def _seeds_pair(s_i: int) -> Tuple[int, int]:
    return BASE_SEED + 1000 + s_i * 17, BASE_SEED + 5000 + s_i * 31


def _trial_with_cache(
    cache: Dict[Tuple[str, str, str, int, float], Dict[str, Any]],
    scenario: str,
    agent_type: str,
    exploration: str,
    s_i: int,
    slip_override: float = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    key = (scenario, agent_type, exploration, s_i, -1.0 if slip_override is None else float(slip_override))
    if key in cache:
        return cache[key]
    es, ags = _seeds_pair(s_i)
    hp = TUNED_HPS[agent_type]
    res = run_single_trial(
        scenario, agent_type, exploration, env_seed=es, agent_seed=ags,
        total_steps=5000, eval_interval=200,
        alpha=hp.get("alpha", 0.35),
        lr_dqn=hp.get("lr_dqn", 2e-3),
        eps_decay_steps=hp.get("eps_decay_steps", 1400),
        slip_override=slip_override,
        record_traces=True,
        device=device,
    )
    cache[key] = res
    return res


def extend_dqn_20_seeds_and_oracle_recompute(
    out_dir: str = OUT_DIR, device: torch.device = torch.device("cpu")
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Steps 1 & 2:
      - Append `seed_idx = 10..19` for DQN on `gradual_drift` and `stochastic_slip`
        into `results/main_comparison.csv` (preserving all existing rows).
      - Recompute exact H=50 finite-horizon oracle metrics across ALL trials of
        `stochastic_slip` (n=20 everywhere) and `high_slip_0.30` (n=20 tab / n=10 DQN),
        writing `results/controls_oracle_recomputed.csv`.
    """
    cache: Dict[Tuple[str, str, str, int, float], Dict[str, Any]] = {}
    main_csv = os.path.join(out_dir, "main_comparison.csv")
    existing_main = pd.read_csv(main_csv)
    n_existing_before = len(existing_main)

    done_keys = set(
        zip(
            existing_main["scenario"],
            existing_main["agent"],
            existing_main["exploration"],
            existing_main["seed_idx"],
        )
    )

    extra_tasks = [
        (scen, expl, s_i)
        for scen in ("gradual_drift", "stochastic_slip")
        for expl in ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")
        for s_i in range(10, 20)
        if (scen, "dqn", expl, s_i) not in done_keys
    ]

    new_main_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, (scen, expl, s_i) in enumerate(extra_tasks, 1):
        es, ags = _seeds_pair(s_i)
        res = _trial_with_cache(cache, scen, "dqn", expl, s_i, device=device)
        new_main_rows.append({
            "scenario": scen, "agent": "dqn", "exploration": expl,
            "seed_idx": s_i, "env_seed": es, "agent_seed": ags,
            **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
        })
        if idx % 10 == 0 or idx == len(extra_tasks):
            el = time.perf_counter() - t0
            eta = (el / idx) * (len(extra_tasks) - idx)
            print(f"  [Task 2 DQN-20 | {idx:2d}/{len(extra_tasks)} | ETA {eta:.0f}s] {scen} | dqn | {expl} s={s_i}", flush=True)

    if new_main_rows:
        updated_main = pd.concat([existing_main, pd.DataFrame(new_main_rows)], ignore_index=True)
        # Safety check: verify zero alteration of original rows
        assert len(updated_main) == n_existing_before + len(new_main_rows)
        assert updated_main.iloc[:n_existing_before].equals(existing_main)
        updated_main.to_csv(main_csv, index=False)
        print(f"  [Task 2] Appended {len(new_main_rows)} rows to {main_csv} (total={len(updated_main)} rows; existing {n_existing_before} intact).", flush=True)
    else:
        updated_main = existing_main
        print(f"  [Task 2] All 20-seed DQN rows already present in {main_csv}.", flush=True)

    # Task 1: Exact H=50 backward-DP oracle recomputation for all 3 mismatch phases
    # (`stochastic_slip` post-change + `high_slip_0.30` pre- and post-change)
    recomp_rows: List[Dict[str, Any]] = []
    gen_csv = pd.path = os.path.join(out_dir, "generalization.csv")
    gen_df = pd.read_csv(gen_csv)

    # Precompute exact FH_50 pre/post optimal returns for both scenarios
    oracle_lookup: Dict[Tuple[str, float], Tuple[float, float]] = {}
    for base_sc, slip_ov, lbl in [("stochastic_slip", None, "stochastic_slip"), ("sudden_goal_move", 0.30, "high_slip_0.30")]:
        e, _ = build_scenario_env(base_sc, total_steps=5000, seed=42, slip_override=slip_ov)
        fh_pre, _ = exact_finite_horizon_optimal_return(e, horizon=e.max_steps_per_episode)
        e.global_step = 2500
        e.check_schedule()
        fh_post, _ = exact_finite_horizon_optimal_return(e, horizon=e.max_steps_per_episode)
        oracle_lookup[(lbl, -1.0 if slip_ov is None else slip_ov)] = (fh_pre, fh_post)

    # 1a. Recompute `stochastic_slip` across ALL 13 agent x expl configs x 20 seeds
    slip_configs = (
        [("q_learning", ex) for ex in ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")]
        + [("sarsa", ex) for ex in ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")]
        + [("dqn", ex) for ex in ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon")]
        + [("random", "random")]
    )
    fh_pre_ss, fh_post_ss = oracle_lookup[("stochastic_slip", -1.0)]
    t0 = time.perf_counter()
    tot_ss = len(slip_configs) * 20
    done_ss = 0
    for ag, ex in slip_configs:
        for s_i in range(20):
            res = _trial_with_cache(cache, "stochastic_slip", ag, ex, s_i, device=device)
            c = res["curves"]
            steps = c["eval_steps"]
            g_arr = c["greedy_returns"]
            o_old = c["optimal_returns"]
            o_new = np.where(steps < 2500, fh_pre_ss, fh_post_ss)

            _, reg_old = compute_cumulative_regret(g_arr, o_old)
            _, reg_new = compute_cumulative_regret(g_arr, o_new)
            ad_old = compute_adaptation_time(steps, g_arr, o_old, t_change=2500, recovery_frac=0.90)
            ad_new = compute_adaptation_time(steps, g_arr, o_new, t_change=2500, recovery_frac=0.90)

            # Bit-for-bit verification against `main_comparison.csv`
            m_match = updated_main[
                (updated_main["scenario"] == "stochastic_slip")
                & (updated_main["agent"] == ag)
                & (updated_main["exploration"] == ex)
                & (updated_main["seed_idx"] == s_i)
            ]
            assert len(m_match) == 1
            assert abs(float(m_match["cumulative_regret"].iloc[0]) - reg_old) < 1e-5
            assert bool(m_match["recovered"].iloc[0]) == bool(ad_old["recovered"])

            recomp_rows.append({
                "scenario": "stochastic_slip",
                "agent": ag, "exploration": ex, "seed_idx": s_i,
                "post_change_greedy_return": res["post_change_greedy_return"],
                "final_greedy_return": res["final_greedy_return"],
                "old_opt_post_vi95": round(float(o_old[-1]), 6),
                "new_opt_post_fh50": round(fh_post_ss, 6),
                "old_thresh90_vi95": round(float(o_old[-1] - 0.1 * abs(o_old[-1])), 6),
                "new_thresh90_fh50": round(float(fh_post_ss - 0.1 * abs(fh_post_ss)), 6),
                "old_regret_vi95": round(reg_old, 6),
                "new_regret_fh50": round(reg_new, 6),
                "old_recovered_vi95": bool(ad_old["recovered"]),
                "new_recovered_fh50": bool(ad_new["recovered"]),
                "old_adapt_steps_vi95": ad_old["adaptation_steps"],
                "new_adapt_steps_fh50": ad_new["adaptation_steps"],
            })
            done_ss += 1
        if ag == "dqn" or done_ss % 80 == 0:
            print(f"  [Task 1a stochastic_slip | {done_ss:3d}/{tot_ss}] {ag} | {ex}", flush=True)

    # 1b. Recompute `high_slip_0.30` across generalization configs (`20` tab / `10` DQN)
    hs_configs = [
        ("q_learning", "epsilon_greedy", 20),
        ("q_learning", "adaptive_epsilon", 20),
        ("sarsa", "adaptive_epsilon", 20),
        ("dqn", "epsilon_greedy", 10),
        ("dqn", "adaptive_epsilon", 10),
    ]
    fh_pre_hs, fh_post_hs = oracle_lookup[("high_slip_0.30", 0.30)]
    for ag, ex, n_sd in hs_configs:
        for s_i in range(n_sd):
            res = _trial_with_cache(cache, "sudden_goal_move", ag, ex, s_i, slip_override=0.30, device=device)
            c = res["curves"]
            steps = c["eval_steps"]
            g_arr = c["greedy_returns"]
            o_old = c["optimal_returns"]
            o_new = np.where(steps < 2500, fh_pre_hs, fh_post_hs)

            _, reg_old = compute_cumulative_regret(g_arr, o_old)
            _, reg_new = compute_cumulative_regret(g_arr, o_new)
            ad_old = compute_adaptation_time(steps, g_arr, o_old, t_change=2500, recovery_frac=0.90)
            ad_new = compute_adaptation_time(steps, g_arr, o_new, t_change=2500, recovery_frac=0.90)

            g_match = gen_df[
                (gen_df["scenario"] == "high_slip_0.30")
                & (gen_df["agent"] == ag)
                & (gen_df["exploration"] == ex)
                & (gen_df["seed_idx"] == s_i)
            ]
            assert len(g_match) == 1
            assert abs(float(g_match["cumulative_regret"].iloc[0]) - reg_old) < 1e-5

            recomp_rows.append({
                "scenario": "high_slip_0.30",
                "agent": ag, "exploration": ex, "seed_idx": s_i,
                "post_change_greedy_return": res["post_change_greedy_return"],
                "final_greedy_return": res["final_greedy_return"],
                "old_opt_post_vi95": round(float(o_old[-1]), 6),
                "new_opt_post_fh50": round(fh_post_hs, 6),
                "old_thresh90_vi95": round(float(o_old[-1] - 0.1 * abs(o_old[-1])), 6),
                "new_thresh90_fh50": round(float(fh_post_hs - 0.1 * abs(fh_post_hs)), 6),
                "old_regret_vi95": round(reg_old, 6),
                "new_regret_fh50": round(reg_new, 6),
                "old_recovered_vi95": bool(ad_old["recovered"]),
                "new_recovered_fh50": bool(ad_new["recovered"]),
                "old_adapt_steps_vi95": ad_old["adaptation_steps"],
                "new_adapt_steps_fh50": ad_new["adaptation_steps"],
            })
    print(f"  [Task 1b high_slip_0.30] Completed 80 exact oracle checks.", flush=True)

    recomp_df = pd.DataFrame(recomp_rows)
    recomp_df.to_csv(os.path.join(out_dir, "controls_oracle_recomputed.csv"), index=False)
    return updated_main, recomp_df, cache


def regenerate_20seed_figures_1_2_3_4_6(
    updated_main: pd.DataFrame,
    recomp_df: pd.DataFrame,
    cache: Dict[Tuple[str, str, str, int, float], Dict[str, Any]],
    out_dir: str = OUT_DIR,
    device: torch.device = torch.device("cpu"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 3:
      Collect 20-seed per-step curves across all 5 scenarios for the 5 plotted
      (agent, exploration) configurations using true H=50 oracle on `stochastic_slip`,
      save to `results/eval_curves_20seed.csv` & `results/episode_curves_20seed.csv`,
      and regenerate Figures 1, 2, 3, 4, and 6 from the exact same 20-seed dataset.
    """
    plotted_pairs = [
        ("q_learning", "epsilon_greedy"),
        ("q_learning", "adaptive_epsilon"),
        ("sarsa", "adaptive_epsilon"),
        ("dqn", "epsilon_greedy"),
        ("dqn", "adaptive_epsilon"),
    ]
    scenarios = ["sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip"]

    # Precompute FH_50 optimal value for `stochastic_slip` so Figure 2's dotted line matches Figure 3's regret
    e_ss, _ = build_scenario_env("stochastic_slip", total_steps=5000, seed=42)
    fh_pre_ss, _ = exact_finite_horizon_optimal_return(e_ss, horizon=50)
    e_ss.global_step = 2500
    e_ss.check_schedule()
    fh_post_ss, _ = exact_finite_horizon_optimal_return(e_ss, horizon=50)

    eval_rows: List[Dict[str, Any]] = []
    ep_rows: List[Dict[str, Any]] = []

    tot = len(scenarios) * len(plotted_pairs) * 20
    done = 0
    t0 = time.perf_counter()

    for scen in scenarios:
        for ag, ex in plotted_pairs:
            g_mat = []
            o_mat = []
            ep_mat = []
            steps_ref = None
            for s_i in range(20):
                res = _trial_with_cache(cache, scen, ag, ex, s_i, device=device)
                c = res["curves"]
                steps_ref = c["eval_steps"]
                g_mat.append(c["greedy_returns"])
                if scen == "stochastic_slip":
                    o_mat.append(np.where(steps_ref < 2500, fh_pre_ss, fh_post_ss))
                else:
                    o_mat.append(c["optimal_returns"])

                if scen == "sudden_goal_move":
                    ep_s = c["ep_end_steps"]
                    ep_r = c["ep_rewards"]
                    binned = np.zeros(len(steps_ref), dtype=np.float64)
                    for b_i, st_b in enumerate(steps_ref):
                        prev_b = 0 if b_i == 0 else steps_ref[b_i - 1]
                        m = (ep_s > prev_b) & (ep_s <= st_b)
                        binned[b_i] = float(ep_r[m].mean()) if m.any() else (binned[b_i - 1] if b_i > 0 else 0.0)
                    ep_mat.append(binned)
                done += 1

            gm_arr = np.asarray(g_mat, dtype=np.float64)
            om_arr = np.asarray(o_mat, dtype=np.float64)
            for k_i, st_v in enumerate(steps_ref):
                gm, _, glo, ghi = bootstrap_ci95(gm_arr[:, k_i], n_boot=300, seed=BASE_SEED)
                eval_rows.append({
                    "scenario": scen, "agent": ag, "exploration": ex, "n_seeds": 20,
                    "step": int(st_v), "greedy_mean": round(gm, 6),
                    "greedy_ci_low": round(glo, 6), "greedy_ci_high": round(ghi, 6),
                    "optimal_mean": round(float(om_arr[:, k_i].mean()), 6),
                })

            if scen == "sudden_goal_move":
                em_arr = np.asarray(ep_mat, dtype=np.float64)
                for k_i, st_v in enumerate(steps_ref):
                    tm, _, tlo, thi = bootstrap_ci95(em_arr[:, k_i], n_boot=300, seed=BASE_SEED)
                    ep_rows.append({
                        "scenario": scen, "agent": ag, "exploration": ex, "n_seeds": 20,
                        "step": int(st_v),
                        "train_ep_return_mean": round(tm, 6),
                        "train_ci_low": round(tlo, 6), "train_ci_high": round(thi, 6),
                    })
            if ag == "dqn" or done % 60 == 0:
                el = time.perf_counter() - t0
                eta = (el / done) * (tot - done)
                print(f"  [Task 3 20-seed curves | {done:3d}/{tot} | ETA {eta:.0f}s] {scen} | {ag} | {ex}", flush=True)

    eval20_df = pd.DataFrame(eval_rows)
    ep20_df = pd.DataFrame(ep_rows)
    eval20_df.to_csv(os.path.join(out_dir, "eval_curves_20seed.csv"), index=False)
    ep20_df.to_csv(os.path.join(out_dir, "episode_curves_20seed.csv"), index=False)

    # Patch `stochastic_slip` cumulative_regret in memory for Figure 3 so Figures 2 & 3 use same FH_50 oracle
    main_for_fig3 = updated_main.copy()
    ss_re = recomp_df[recomp_df["scenario"] == "stochastic_slip"].set_index(["agent", "exploration", "seed_idx"])["new_regret_fh50"]
    mask_ss = main_for_fig3["scenario"] == "stochastic_slip"
    for r_idx in main_for_fig3[mask_ss].index:
        ag = main_for_fig3.at[r_idx, "agent"]
        ex = main_for_fig3.at[r_idx, "exploration"]
        si = int(main_for_fig3.at[r_idx, "seed_idx"])
        main_for_fig3.at[r_idx, "cumulative_regret"] = float(ss_re.loc[(ag, ex, si)])

    # Verify all 5 plotted configurations have exact n=20 across all 5 scenarios before plotting
    for sc in scenarios:
        for ag, ex in plotted_pairs:
            cnt = len(updated_main[(updated_main["scenario"] == sc) & (updated_main["agent"] == ag) & (updated_main["exploration"] == ex)])
            assert cnt == 20, f"Expected 20 seeds for {sc}/{ag}/{ex}, got {cnt}"

    plot_episode_training_rewards(ep20_df, out_dir)
    plot_greedy_eval_curves(eval20_df, out_dir)
    plot_cumulative_regret(main_for_fig3, out_dir)
    plot_adaptation_time_bars(updated_main, out_dir)
    plot_policy_stability_bars(updated_main, out_dir)
    print("  [Task 3] Regenerated Figures 1, 2, 3, 4, and 6 from identical 20-seed data!", flush=True)
    return eval20_df, ep20_df


def run_reward_swap_design_sensitivity_fixed08(
    updated_main: pd.DataFrame,
    out_dir: str = OUT_DIR,
    device: torch.device = torch.device("cpu"),
) -> pd.DataFrame:
    """
    Step 4:
      Rerun `reward_swap` design sensitivity (`step_cost in {-0.01, -0.05, -0.10}` x
      `gamma in {0.90, 0.95, 0.99}`, n=20 seeds) with post-change step_cost (-0.08)
      preserved, write to `results/controls_design_sensitivity_reward_swap_fixed08.csv`,
      and run an exact consistency check verifying `sc=-0.05, gamma=0.95` equals
      `main_comparison.csv` `reward_swap` identically across all 20 seeds.
    """
    agents = ("q_learning", "sarsa", "dqn")
    explorations = ("ucb", "adaptive_epsilon", "epsilon_greedy")
    step_costs = (-0.01, -0.05, -0.10)
    gammas = (0.90, 0.95, 0.99)
    n_seeds = 20

    tot = len(step_costs) * len(gammas) * len(agents) * len(explorations) * n_seeds
    rows: List[Dict[str, Any]] = []
    done = 0
    t0 = time.perf_counter()

    for sc in step_costs:
        for gm in gammas:
            for ag in agents:
                hp = TUNED_HPS[ag]
                for ex in explorations:
                    for s_i in range(n_seeds):
                        es, ags = _seeds_pair(s_i)
                        res = run_single_trial(
                            "reward_swap", ag, ex, env_seed=es, agent_seed=ags,
                            total_steps=5000, eval_interval=200,
                            gamma=gm,
                            alpha=hp.get("alpha", 0.35),
                            lr_dqn=hp.get("lr_dqn", 2e-3),
                            eps_decay_steps=hp["eps_decay_steps"],
                            step_cost_override=sc,
                            device=device,
                        )
                        rows.append({
                            "scenario": "reward_swap",
                            "pre_step_cost": sc,
                            "post_step_cost": -0.08,
                            "gamma": gm,
                            "agent": ag,
                            "exploration": ex,
                            "seed_idx": s_i,
                            **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
                        })
                        done += 1
                    if ag == "dqn" or done % 120 == 0 or done == tot:
                        el = time.perf_counter() - t0
                        eta = (el / done) * (tot - done)
                        print(f"  [Task 4 reward_swap-fixed08 | {done:4d}/{tot} | ETA {eta:.0f}s] sc={sc} g={gm} | {ag} | {ex}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "controls_design_sensitivity_reward_swap_fixed08.csv"), index=False)

    # Automated exact consistency check against `main_comparison.csv`
    ref = updated_main[updated_main["scenario"] == "reward_swap"].set_index(["agent", "exploration", "seed_idx"])
    chk = df[(df["pre_step_cost"] == -0.05) & (df["gamma"] == 0.95)]
    max_diff = 0.0
    for _, row in chk.iterrows():
        key = (row["agent"], row["exploration"], int(row["seed_idx"]))
        r_ref = ref.loc[key]
        for col in ("post_change_greedy_return", "final_greedy_return", "cumulative_regret"):
            d = abs(float(row[col]) - float(r_ref[col]))
            if d > max_diff:
                max_diff = d
        assert bool(row["recovered"]) == bool(r_ref["recovered"]), f"Recovery mismatch at {key}"
        if not np.isnan(row["adaptation_steps"]):
            assert abs(float(row["adaptation_steps"]) - float(r_ref["adaptation_steps"])) < 1e-9

    assert max_diff < 1e-6, f"Consistency check failed: max_diff={max_diff}"
    print(f"  [Task 4 Consistency Check] PASSED! All 180 rows at (sc=-0.05, gamma=0.95) match main_comparison.csv (max_abs_diff={max_diff:.2e}).", flush=True)
    return df


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()
    timings: Dict[str, float] = {}

    print("=" * 74, flush=True)
    print("Section 3 Phase-2 Fixes & 20-Seed Equalization Runner", flush=True)
    print("=" * 74, flush=True)

    t0 = time.perf_counter()
    updated_main, recomp_df, cache = extend_dqn_20_seeds_and_oracle_recompute(OUT_DIR, device=device)
    timings["dqn20_and_oracle_recompute_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    regenerate_20seed_figures_1_2_3_4_6(updated_main, recomp_df, cache, OUT_DIR, device=device)
    timings["regen_20seed_curves_and_plots_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    run_reward_swap_design_sensitivity_fixed08(updated_main, OUT_DIR, device=device)
    timings["reward_swap_design_fixed08_s"] = round(time.perf_counter() - t0, 2)

    timings["total_phase2_s"] = round(time.perf_counter() - t_all, 2)
    pd.DataFrame([timings]).to_csv(os.path.join(OUT_DIR, "controls_phase2_timings.csv"), index=False)
    print("\nALL PHASE-2 FIXES COMPLETED IN {:.2f}s!".format(timings["total_phase2_s"]), flush=True)


if __name__ == "__main__":
    main()
