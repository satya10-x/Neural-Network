"""
experiments.py — Complete Experimental Suite for Non-Stationary RL (Section 3).

Course: Neural Processing & Systems (B.Tech)
Topic: Reinforcement Learning under Changing Environmental Conditions

Includes:
  1. Fair Tuning (equal 9-config budget per agent on a separate `tuning_layout`)
  2. Main Comparison across 5 non-stationary regimes x 4 agents x exploration strategies
  3. Ablations (DQN no-replay, no-target, Double DQN; oracle reset, adaptive eps, fast-decay failure)
  4. Parameter Studies (alpha, gamma, eps_decay, tau, buffer_size, target_freq, timing, magnitude)
  5. Generalization (unseen layouts, high slip 0.30, two sequential changes)
  6. Qualitative trajectory & policy snapshots for arrow heatmaps & GIF animation
"""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from agents import (
    DQNAgent,
    ExplorationPlugin,
    RandomAgent,
    TabularQLearning,
    TabularSARSA,
)
from env import (
    GridWorld,
    build_scenario_env,
    exact_expected_return,
    solve_value_iteration,
)
from metrics import (
    bootstrap_ci95,
    compute_adaptation_time,
    compute_cumulative_regret,
    compute_policy_stability,
    evaluate_forgetting,
    evaluate_greedy_policy,
)


# ==============================================================================
# 1. SINGLE-RUN ROLLOUT & EVALUATION ENGINE
# ==============================================================================

def _build_agent(
    agent_type: str,
    exploration: str,
    agent_seed: int,
    n_states: int = 64,
    n_actions: int = 4,
    alpha: float = 0.35,
    lr_dqn: float = 2e-3,
    gamma: float = 0.95,
    eps_end: float = 0.05,
    eps_decay_steps: int = 1400,
    tau_end: float = 0.20,
    buffer_size: int = 1000,
    target_update_freq: int = 25,
    double_dqn: bool = False,
    use_replay: bool = True,
    use_target: bool = True,
    eps_boost: float = 0.80,
    td_ema_fast: float = 0.35,
    td_ema_slow: float = 0.02,
    prior_ret_thresh: float = 3.0,
    boost_cooldown: int = 400,
    device: torch.device = torch.device("cpu"),
) -> Any:
    """Construct an agent with the requested exploration plug-in."""
    if agent_type == "random":
        return RandomAgent(n_states=n_states, n_actions=n_actions, seed=agent_seed)

    explorer = ExplorationPlugin(
        strategy=exploration,
        n_states=n_states,
        n_actions=n_actions,
        eps_start=1.0,
        eps_end=eps_end,
        eps_decay_steps=eps_decay_steps,
        tau_start=2.0,
        tau_end=tau_end,
        ucb_c=1.5,
        eps_boost=eps_boost,
        td_ema_fast=td_ema_fast,
        td_ema_slow=td_ema_slow,
        prior_ret_thresh=prior_ret_thresh,
        boost_cooldown=boost_cooldown,
        seed=agent_seed,
    )
    if agent_type == "q_learning":
        return TabularQLearning(n_states, n_actions, alpha=alpha, gamma=gamma, explorer=explorer, seed=agent_seed)
    elif agent_type == "sarsa":
        return TabularSARSA(n_states, n_actions, alpha=alpha, gamma=gamma, explorer=explorer, seed=agent_seed)
    elif agent_type == "dqn":
        return DQNAgent(
            n_states=n_states, n_actions=n_actions, lr=lr_dqn, gamma=gamma,
            buffer_size=buffer_size, batch_size=32, target_update_freq=target_update_freq,
            tau_polyak=1.0, double_dqn=double_dqn, use_replay=use_replay, use_target=use_target,
            train_every=1, explorer=explorer, device=device, seed=agent_seed,
        )
    else:
        raise ValueError(f"Unknown agent_type: {agent_type!r}")


def rollout_episode_trace(env: GridWorld, policy: np.ndarray, seed: int = 42) -> List[Tuple[int, int]]:
    """Run one deterministic/greedy episode on a clone and return visited (r, c) coords."""
    sim = GridWorld.from_snapshot(env.snapshot(), seed=seed)
    s = sim.reset()
    path = [sim.state_to_coord(s)]
    done = False
    while not done:
        a = int(policy[s])
        s, _, done, _ = sim.step(a)
        path.append(sim.state_to_coord(s))
    return path


def run_single_trial(
    scenario: str,
    agent_type: str,
    exploration: str,
    env_seed: int,
    agent_seed: int,
    total_steps: int = 4000,
    eval_interval: int = 100,
    gamma: float = 0.95,
    alpha: float = 0.35,
    lr_dqn: float = 2e-3,
    eps_end: float = 0.05,
    eps_decay_steps: int = 1400,
    tau_end: float = 0.20,
    buffer_size: int = 1000,
    target_update_freq: int = 25,
    double_dqn: bool = False,
    use_replay: bool = True,
    use_target: bool = True,
    oracle_reset_on_change: bool = False,
    change_step_override: Optional[int] = None,
    slip_override: Optional[float] = None,
    target_goal_override: Optional[Tuple[int, int]] = None,
    step_cost_override: Optional[float] = None,
    eps_boost: float = 0.80,
    td_ema_fast: float = 0.35,
    td_ema_slow: float = 0.02,
    prior_ret_thresh: float = 3.0,
    boost_cooldown: int = 400,
    record_traces: bool = False,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Run one complete training + periodic greedy evaluation trial of an agent
    on a non-stationary GridWorld schedule.
    """
    env, change_points = build_scenario_env(
        scenario=scenario,
        total_steps=total_steps,
        seed=env_seed,
        change_step=change_step_override,
        slip_override=slip_override,
        target_goal_override=target_goal_override,
        step_cost_override=step_cost_override,
    )
    t_first_change = change_points[0]
    t_primary_change = change_points[-1]  # For adaptation target after full/final shift

    agent = _build_agent(
        agent_type=agent_type,
        exploration=exploration,
        agent_seed=agent_seed,
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=alpha,
        lr_dqn=lr_dqn,
        gamma=gamma,
        eps_end=eps_end,
        eps_decay_steps=eps_decay_steps,
        tau_end=tau_end,
        buffer_size=buffer_size,
        target_update_freq=target_update_freq,
        double_dqn=double_dqn,
        use_replay=use_replay,
        use_target=use_target,
        eps_boost=eps_boost,
        td_ema_fast=td_ema_fast,
        td_ema_slow=td_ema_slow,
        prior_ret_thresh=prior_ret_thresh,
        boost_cooldown=boost_cooldown,
        device=device,
    )

    # Cache exact Value Iteration oracle & recompute only when environment mutates
    _, opt_pi, _ = solve_value_iteration(env, gamma=gamma)
    opt_ret = exact_expected_return(env, opt_pi)
    old_snap = env.snapshot()
    pre_change_policy: Optional[np.ndarray] = None

    eval_steps: List[int] = []
    greedy_rets: List[float] = []
    opt_rets: List[float] = []
    succ_rates: List[float] = []
    goal_steps_list: List[float] = []
    policies_list: List[np.ndarray] = []

    ep_rewards: List[float] = []
    ep_end_steps: List[int] = []

    s = env.reset()
    a = agent.act(s, eval_mode=False)
    cur_ep_ret = 0.0
    cum_train_reward = 0.0

    pre_trace: Optional[List[Tuple[int, int]]] = None
    post_trace: Optional[List[Tuple[int, int]]] = None
    pre_V: Optional[np.ndarray] = None
    post_V: Optional[np.ndarray] = None
    pre_snap_vis: Optional[Dict[str, Any]] = None

    for step_idx in range(1, total_steps + 1):
        ns, r, done, info = env.step(a)
        cur_ep_ret += r
        cum_train_reward += r

        # Recompute oracle only when schedule actually mutated env
        if info["changes_fired"]:
            if pre_change_policy is None:
                pre_change_policy = agent.greedy_policy()
            if record_traces and pre_trace is None:
                # Snapshot pre-change state right before shift would apply; re-create cleanly from old_snap
                old_e = GridWorld.from_snapshot(old_snap, seed=env_seed)
                pre_V_arr, _, _ = solve_value_iteration(old_e, gamma=gamma)
                pre_V = pre_V_arr
                pre_snap_vis = dict(old_snap)
                pre_trace = rollout_episode_trace(old_e, pre_change_policy, seed=env_seed)

            _, opt_pi, _ = solve_value_iteration(env, gamma=gamma)
            opt_ret = exact_expected_return(env, opt_pi)
            if oracle_reset_on_change and hasattr(agent, "explorer"):
                agent.explorer.trigger_boost(env.global_step)

        if done:
            na = agent.act(ns, eval_mode=False)
            if agent_type == "q_learning":
                agent.update(s, a, r, ns, done=True, global_step=step_idx)
            elif agent_type == "sarsa":
                agent.update(s, a, r, ns, na, done=True, global_step=step_idx)
            elif agent_type == "dqn":
                agent.step_update(s, a, r, ns, done=True, global_step=step_idx)

            ep_rewards.append(cur_ep_ret)
            ep_end_steps.append(step_idx)
            if hasattr(agent, "explorer"):
                agent.explorer.observe_episode_return(cur_ep_ret, step_idx)

            cur_ep_ret = 0.0
            s = env.reset()
            a = agent.act(s, eval_mode=False)
        else:
            na = agent.act(ns, eval_mode=False)
            if agent_type == "q_learning":
                agent.update(s, a, r, ns, done=False, global_step=step_idx)
            elif agent_type == "sarsa":
                agent.update(s, a, r, ns, na, done=False, global_step=step_idx)
            elif agent_type == "dqn":
                agent.step_update(s, a, r, ns, done=False, global_step=step_idx)
            s = ns
            a = na

        # Periodic GREEDY evaluation (epsilon = 0) on current environment snapshot
        if step_idx % eval_interval == 0:
            pi_g = agent.greedy_policy()
            ev = evaluate_greedy_policy(env, pi_g, seed=env_seed + step_idx)
            eval_steps.append(step_idx)
            greedy_rets.append(ev["greedy_return"])
            opt_rets.append(opt_ret)
            succ_rates.append(ev["success_rate"])
            goal_steps_list.append(ev["steps_to_goal"])
            policies_list.append(pi_g)

    eval_steps_arr = np.asarray(eval_steps, dtype=np.int64)
    greedy_arr = np.asarray(greedy_rets, dtype=np.float64)
    opt_arr = np.asarray(opt_rets, dtype=np.float64)
    policies_arr = np.asarray(policies_list, dtype=np.int64)

    _, cum_regret = compute_cumulative_regret(greedy_arr, opt_arr)
    adapt = compute_adaptation_time(eval_steps_arr, greedy_arr, opt_arr, t_change=t_primary_change, recovery_frac=0.90)

    # Non-wall state mask based on union of initial & final walls
    valid_mask = np.ones(env.n_states, dtype=bool)
    for wr, wc in env.walls:
        valid_mask[env.coord_to_state((wr, wc))] = False
    stab = compute_policy_stability(eval_steps_arr, policies_arr, valid_mask, t_change=t_first_change)

    if pre_change_policy is None:
        pre_change_policy = policies_arr[0]
    post_policy = policies_arr[-1]
    forg = evaluate_forgetting(old_snap, pre_change_policy, post_policy, seed=env_seed)

    post_mask = eval_steps_arr >= t_primary_change
    mean_post_greedy = float(greedy_arr[post_mask].mean()) if post_mask.any() else float(greedy_arr[-1])
    mean_post_succ = float(np.asarray(succ_rates)[post_mask].mean()) if post_mask.any() else float(succ_rates[-1])
    mean_post_steps = float(np.asarray(goal_steps_list)[post_mask].mean()) if post_mask.any() else float(goal_steps_list[-1])

    out: Dict[str, Any] = {
        "cumulative_train_reward": round(cum_train_reward, 4),
        "mean_greedy_return": round(float(greedy_arr.mean()), 6),
        "post_change_greedy_return": round(mean_post_greedy, 6),
        "final_greedy_return": round(float(greedy_arr[-1]), 6),
        "final_optimal_return": round(float(opt_arr[-1]), 6),
        "cumulative_regret": round(cum_regret, 6),
        "recovered": bool(adapt["recovered"]),
        "adaptation_steps": adapt["adaptation_steps"],
        "immediate_drop": adapt["immediate_drop"],
        "post_success_rate": round(mean_post_succ, 6),
        "post_steps_to_goal": round(mean_post_steps, 6),
        "flip_before": stab["flip_before"],
        "flip_right_after": stab["flip_right_after"],
        "flip_long_after": stab["flip_long_after"],
        "oscillation_count": stab["oscillation_count"],
        "forgetting_drop": forg["forgetting_drop"],
        "old_env_post_return": forg["old_env_post_return"],
        "change_detections": int(agent.explorer.change_detections) if hasattr(agent, "explorer") else 0,
    }

    if record_traces:
        post_V_arr, _, _ = solve_value_iteration(env, gamma=gamma)
        post_trace = rollout_episode_trace(env, post_policy, seed=env_seed + 999)
        out["curves"] = {
            "eval_steps": eval_steps_arr,
            "greedy_returns": greedy_arr,
            "optimal_returns": opt_arr,
            "ep_end_steps": np.asarray(ep_end_steps, dtype=np.int64),
            "ep_rewards": np.asarray(ep_rewards, dtype=np.float64),
        }
        out["visuals"] = {
            "pre_policy": pre_change_policy,
            "post_policy": post_policy,
            "pre_V": pre_V if pre_V is not None else np.zeros(env.n_states),
            "post_V": post_V_arr,
            "pre_snap": pre_snap_vis if pre_snap_vis is not None else old_snap,
            "post_snap": env.snapshot(),
            "pre_trace": pre_trace if pre_trace is not None else [],
            "post_trace": post_trace,
        }

    return out


# ==============================================================================
# 2. FAIR HYPERPARAMETER TUNING ON SEPARATE TUNING LAYOUT
# ==============================================================================

def run_fair_tuning(
    n_tune_seeds: int = 3,
    tune_steps: int = 3000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    [MY IMPLEMENTATION]
    Equal-budget (9-config grid) tuning on `tuning_layout` with separate seeds (9001..9003)
    so NO hyperparameter tuning touches evaluation scenarios or evaluation seeds.
    """
    tab_grid = [
        (a, dec)
        for a in (0.20, 0.35, 0.55)
        for dec in (800, 1400, 2000)
    ]
    dqn_grid = [
        (lr, dec)
        for lr in (1e-3, 2e-3, 4e-3)
        for dec in (800, 1400, 2000)
    ]

    tune_rows: List[Dict[str, Any]] = []
    chosen: Dict[str, Dict[str, Any]] = {}

    for agent_type in ("q_learning", "sarsa"):
        best_score = -1e18
        best_cfg: Dict[str, Any] = {"alpha": 0.25, "eps_decay_steps": 1200}
        for alpha_v, dec_v in tab_grid:
            scores = []
            for s_i in range(n_tune_seeds):
                res = run_single_trial(
                    "tuning_layout", agent_type, "epsilon_greedy",
                    env_seed=9001 + s_i, agent_seed=9501 + s_i,
                    total_steps=tune_steps, eval_interval=100,
                    alpha=alpha_v, eps_decay_steps=dec_v, device=device,
                )
                scores.append(res["post_change_greedy_return"])
                tune_rows.append({
                    "agent": agent_type, "lr_or_alpha": alpha_v, "eps_decay_steps": dec_v,
                    "seed": 9001 + s_i, "post_change_greedy_return": res["post_change_greedy_return"],
                    "cumulative_regret": res["cumulative_regret"],
                })
            mean_sc = float(np.mean(scores))
            if mean_sc > best_score:
                best_score = mean_sc
                best_cfg = {"alpha": alpha_v, "eps_decay_steps": dec_v}
        chosen[agent_type] = best_cfg

    # Equal 9-config budget for DQN
    best_score = -1e18
    best_dqn: Dict[str, Any] = {"lr_dqn": 1e-3, "eps_decay_steps": 1200}
    for lr_v, dec_v in dqn_grid:
        scores = []
        for s_i in range(n_tune_seeds):
            res = run_single_trial(
                "tuning_layout", "dqn", "epsilon_greedy",
                env_seed=9001 + s_i, agent_seed=9501 + s_i,
                total_steps=tune_steps, eval_interval=100,
                lr_dqn=lr_v, eps_decay_steps=dec_v, device=device,
            )
            scores.append(res["post_change_greedy_return"])
            tune_rows.append({
                "agent": "dqn", "lr_or_alpha": lr_v, "eps_decay_steps": dec_v,
                "seed": 9001 + s_i, "post_change_greedy_return": res["post_change_greedy_return"],
                "cumulative_regret": res["cumulative_regret"],
            })
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_dqn = {"lr_dqn": lr_v, "eps_decay_steps": dec_v}
    chosen["dqn"] = best_dqn

    return pd.DataFrame(tune_rows), chosen


# ==============================================================================
# 3. MASTER EXPERIMENT RUNNER
# ==============================================================================

def run_all_experiments(
    mode: str = "quick",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Execute all Section 3 experiments:
      - quick:  5 tabular / 3 DQN seeds, 2000 steps (~1-2 min)
      - medium: 20 tabular / 10 DQN seeds, 4000 steps (~8-16 min)
      - full:   30 tabular / 15 DQN seeds, 6000 steps (longest)
    """
    os.makedirs(out_dir, exist_ok=True)

    if mode == "quick":
        n_tab_seeds, n_dqn_seeds = 5, 2
        total_steps, eval_interval = 4000, 200
        tune_steps, n_tune_seeds = 2000, 2
    elif mode == "medium":
        n_tab_seeds, n_dqn_seeds = 20, 10
        total_steps, eval_interval = 5000, 200
        tune_steps, n_tune_seeds = 3000, 3
    else:
        n_tab_seeds, n_dqn_seeds = 30, 15
        total_steps, eval_interval = 8000, 200
        tune_steps, n_tune_seeds = 4000, 3

    print(f"[1/5] Running fair equal-budget hyperparameter tuning (mode={mode})...", flush=True)
    tuning_df, best_hps = run_fair_tuning(
        n_tune_seeds=n_tune_seeds, tune_steps=tune_steps, device=device
    )
    print(f"  Tuned HPs -> Q-learning: {best_hps['q_learning']} | SARSA: {best_hps['sarsa']} | DQN: {best_hps['dqn']}", flush=True)

    scenarios = ["sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip"]
    explorations = ["epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon"]

    # Calculate total experiment runs for accurate ETA tracking
    n_main_runs = len(scenarios) * (2 * len(explorations) * n_tab_seeds + len(explorations) * n_dqn_seeds + n_tab_seeds)
    n_abl_runs = 2 * (4 * n_tab_seeds + 4 * n_dqn_seeds)
    n_param_runs = (4 + 3 + 3 + 4 + 3 + 2) * n_tab_seeds + (3 + 3) * n_dqn_seeds
    n_gen_runs = 4 * (2 * n_tab_seeds + n_tab_seeds + 2 * n_dqn_seeds)
    total_runs = n_main_runs + n_abl_runs + n_param_runs + n_gen_runs

    prog = {"done": 0, "t0": time.perf_counter(), "last_print": 0.0}

    def _tick(label: str, force: bool = False) -> None:
        prog["done"] += 1
        d = prog["done"]
        now = time.perf_counter()
        if not force and d < total_runs and (now - prog["last_print"]) < 3.0 and (d % 40 != 0):
            return
        prog["last_print"] = now
        el = now - prog["t0"]
        pct = 100.0 * d / max(1, total_runs)
        if d >= 5 and el > 0:
            eta_s = (el / d) * max(0, total_runs - d)
            m, s = divmod(int(eta_s), 60)
            eta_str = f"{m}m{s:02d}s"
        else:
            eta_str = "..."
        print(f"  [{d:4d}/{total_runs} | {pct:5.1f}% | ETA {eta_str}] {label}", flush=True)

    main_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    ep_curve_rows: List[Dict[str, Any]] = []
    abl_rows: List[Dict[str, Any]] = []
    param_rows: List[Dict[str, Any]] = []
    gen_rows: List[Dict[str, Any]] = []

    saved_visuals = False

    def _seeds_pair(s_i: int) -> Tuple[int, int]:
        # Strictly separate environment seeds from agent seeds
        return base_seed + 1000 + s_i * 17, base_seed + 5000 + s_i * 31

    # ------------------------------------------------------------------
    # [2/5] MAIN COMPARISON (5 scenarios x 4 agents x 4 explorations)
    # ------------------------------------------------------------------
    for scen in scenarios:
        for agent_type in ("q_learning", "sarsa", "dqn"):
            seeds_n = n_dqn_seeds if agent_type == "dqn" else n_tab_seeds
            hp = best_hps[agent_type]
            for expl in explorations:
                # Aggregate curves cleanly across seeds
                greedy_mat = []
                opt_mat = []
                ep_bin_mat = []
                eval_steps_ref = None

                for s_i in range(seeds_n):
                    es, ags = _seeds_pair(s_i)
                    want_trace = (scen == "sudden_goal_move" and agent_type == "q_learning" and expl == "adaptive_epsilon" and s_i == 0)
                    res = run_single_trial(
                        scen, agent_type, expl, env_seed=es, agent_seed=ags,
                        total_steps=total_steps, eval_interval=eval_interval,
                        alpha=hp.get("alpha", 0.25), lr_dqn=hp.get("lr_dqn", 1e-3),
                        eps_decay_steps=hp["eps_decay_steps"],
                        record_traces=True, device=device,
                    )
                    if want_trace and not saved_visuals and "visuals" in res:
                        v = res["visuals"]
                        np.savez(
                            os.path.join(out_dir, "policy_snapshots.npz"),
                            pre_policy=v["pre_policy"],
                            post_policy=v["post_policy"],
                            pre_V=v["pre_V"],
                            post_V=v["post_V"],
                            pre_goal=np.array(v["pre_snap"]["goal"]),
                            post_goal=np.array(v["post_snap"]["goal"]),
                            pre_walls=np.array(sorted(list(v["pre_snap"]["walls"])) or [(-1, -1)]),
                            post_walls=np.array(sorted(list(v["post_snap"]["walls"])) or [(-1, -1)]),
                            pre_traps=np.array(sorted(list(v["pre_snap"]["traps"])) or [(-1, -1)]),
                            post_traps=np.array(sorted(list(v["post_snap"]["traps"])) or [(-1, -1)]),
                            pre_trace=np.array(v["pre_trace"]),
                            post_trace=np.array(v["post_trace"]),
                        )
                        saved_visuals = True

                    c = res["curves"]
                    eval_steps_ref = c["eval_steps"]
                    greedy_mat.append(c["greedy_returns"])
                    opt_mat.append(c["optimal_returns"])

                    # Bin episode training rewards onto the same `eval_steps_ref` bins for clean curve averaging
                    if scen == "sudden_goal_move":
                        ep_s = c["ep_end_steps"]
                        ep_r = c["ep_rewards"]
                        binned = np.zeros(len(eval_steps_ref), dtype=np.float64)
                        for b_i, st_b in enumerate(eval_steps_ref):
                            prev_b = 0 if b_i == 0 else eval_steps_ref[b_i - 1]
                            m = (ep_s > prev_b) & (ep_s <= st_b)
                            binned[b_i] = float(ep_r[m].mean()) if m.any() else (binned[b_i - 1] if b_i > 0 else 0.0)
                        ep_bin_mat.append(binned)

                    main_rows.append({
                        "scenario": scen, "agent": agent_type, "exploration": expl,
                        "seed_idx": s_i, "env_seed": es, "agent_seed": ags,
                        **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
                    })
                    _tick(f"Main | {scen:16s} | {agent_type:10s} | {expl}")

                # Save mean/CI greedy curve for every (scenario, agent, exploration)
                g_m = np.asarray(greedy_mat, dtype=np.float64)
                o_m = np.asarray(opt_mat, dtype=np.float64)
                for k_i, st_v in enumerate(eval_steps_ref):
                    gm, _, glo, ghi = bootstrap_ci95(g_m[:, k_i], n_boot=300, seed=base_seed)
                    curve_rows.append({
                        "scenario": scen, "agent": agent_type, "exploration": expl,
                        "step": int(st_v),
                        "greedy_mean": round(gm, 6), "greedy_ci_low": round(glo, 6), "greedy_ci_high": round(ghi, 6),
                        "optimal_mean": round(float(o_m[:, k_i].mean()), 6),
                    })
                if scen == "sudden_goal_move" and ep_bin_mat:
                    em = np.asarray(ep_bin_mat, dtype=np.float64)
                    for k_i, st_v in enumerate(eval_steps_ref):
                        tm, _, tlo, thi = bootstrap_ci95(em[:, k_i], n_boot=300, seed=base_seed)
                        ep_curve_rows.append({
                            "scenario": scen, "agent": agent_type, "exploration": expl,
                            "step": int(st_v),
                            "train_ep_return_mean": round(tm, 6),
                            "train_ci_low": round(tlo, 6),
                            "train_ci_high": round(thi, 6),
                        })

        # Random baseline per scenario
        g_rnd = []
        o_rnd = []
        eval_steps_ref = None
        for s_i in range(n_tab_seeds):
            es, ags = _seeds_pair(s_i)
            res = run_single_trial(
                scen, "random", "random", env_seed=es, agent_seed=ags,
                total_steps=total_steps, eval_interval=eval_interval, record_traces=True, device=device,
            )
            eval_steps_ref = res["curves"]["eval_steps"]
            g_rnd.append(res["curves"]["greedy_returns"])
            o_rnd.append(res["curves"]["optimal_returns"])
            main_rows.append({
                "scenario": scen, "agent": "random", "exploration": "random",
                "seed_idx": s_i, "env_seed": es, "agent_seed": ags,
                **{k: v for k, v in res.items() if k not in ("curves", "visuals")},
            })
            _tick(f"Main | {scen:16s} | random")
        g_m = np.asarray(g_rnd, dtype=np.float64)
        o_m = np.asarray(o_rnd, dtype=np.float64)
        for k_i, st_v in enumerate(eval_steps_ref):
            gm, _, glo, ghi = bootstrap_ci95(g_m[:, k_i], n_boot=300, seed=base_seed)
            curve_rows.append({
                "scenario": scen, "agent": "random", "exploration": "random",
                "step": int(st_v), "greedy_mean": round(gm, 6),
                "greedy_ci_low": round(glo, 6), "greedy_ci_high": round(ghi, 6),
                "optimal_mean": round(float(o_m[:, k_i].mean()), 6),
            })

    # ------------------------------------------------------------------
    # [3/5] ABLATIONS (DQN architecture + Exploration reset ablations)
    # ------------------------------------------------------------------
    hp_q = best_hps["q_learning"]
    hp_dqn = best_hps["dqn"]
    for scen in ("sudden_goal_move", "wall_opens"):
        # DQN ablations (10 seeds)
        dqn_abls = [
            ("dqn_full", False, True, True),
            ("dqn_no_replay", False, False, True),
            ("dqn_no_target", False, True, False),
            ("double_dqn", True, True, True),
        ]
        for lbl, dbl, rep, tgt in dqn_abls:
            for s_i in range(n_dqn_seeds):
                es, ags = _seeds_pair(s_i)
                res = run_single_trial(
                    scen, "dqn", "epsilon_greedy", env_seed=es, agent_seed=ags,
                    total_steps=total_steps, eval_interval=eval_interval,
                    lr_dqn=hp_dqn["lr_dqn"], eps_decay_steps=hp_dqn["eps_decay_steps"],
                    double_dqn=dbl, use_replay=rep, use_target=tgt, device=device,
                )
                abl_rows.append({"scenario": scen, "variant": lbl, "seed_idx": s_i, **res})
                _tick(f"Ablation | {scen} | {lbl}")

        # Q-learning exploration / reset ablations (20 seeds)
        q_abls = [
            ("q_eps_fixed", "epsilon_greedy", False, hp_q["eps_decay_steps"], 0.05),
            ("q_eps_fast_decay_trap", "epsilon_greedy", False, max(200, total_steps // 6), 0.005),
            ("q_eps_oracle_reset", "epsilon_greedy", True, hp_q["eps_decay_steps"], 0.05),
            ("q_adaptive_epsilon", "adaptive_epsilon", False, hp_q["eps_decay_steps"], 0.05),
        ]
        for lbl, expl, o_rst, dec, e_end in q_abls:
            for s_i in range(n_tab_seeds):
                es, ags = _seeds_pair(s_i)
                res = run_single_trial(
                    scen, "q_learning", expl, env_seed=es, agent_seed=ags,
                    total_steps=total_steps, eval_interval=eval_interval,
                    alpha=hp_q["alpha"], eps_decay_steps=dec, eps_end=e_end,
                    oracle_reset_on_change=o_rst, device=device,
                )
                abl_rows.append({"scenario": scen, "variant": lbl, "seed_idx": s_i, **res})
                _tick(f"Ablation | {scen} | {lbl}")

    # ------------------------------------------------------------------
    # [4/5] PARAMETER STUDIES (sudden_goal_move)
    # ------------------------------------------------------------------
    # 4a. Tabular alpha, gamma, eps_decay, tau_end, change_timing, change_magnitude
    tab_param_specs: List[Tuple[str, str, Dict[str, Any]]] = []
    for v in (0.05, 0.10, 0.30, 0.60):
        tab_param_specs.append(("alpha", str(v), {"alpha": v}))
    for v in (0.85, 0.95, 0.99):
        tab_param_specs.append(("gamma", str(v), {"gamma": v}))
    for v in (max(250, total_steps // 6), total_steps // 3, int(0.75 * total_steps)):
        tab_param_specs.append(("eps_decay_steps", str(v), {"eps_decay_steps": v}))
    for v in (0.05, 0.20, 0.50, 1.00):
        tab_param_specs.append(("boltzmann_tau_end", str(v), {"exploration": "boltzmann", "tau_end": v}))
    for v in (int(0.25 * total_steps), int(0.50 * total_steps), int(0.75 * total_steps)):
        tab_param_specs.append(("change_timing", str(v), {"change_step_override": v}))
    for lbl, g_dest in [("near_(6,4)", (6, 4)), ("far_(0,7)", (0, 7))]:
        tab_param_specs.append(("change_magnitude", lbl, {"target_goal_override": g_dest}))

    for pname, pval, kw in tab_param_specs:
        for s_i in range(n_tab_seeds):
            es, ags = _seeds_pair(s_i)
            expl_use = kw.get("exploration", "epsilon_greedy")
            res = run_single_trial(
                "sudden_goal_move", "q_learning", expl_use, env_seed=es, agent_seed=ags,
                total_steps=total_steps, eval_interval=eval_interval,
                alpha=kw.get("alpha", hp_q["alpha"]),
                gamma=kw.get("gamma", 0.95),
                eps_decay_steps=kw.get("eps_decay_steps", hp_q["eps_decay_steps"]),
                tau_end=kw.get("tau_end", 0.20),
                change_step_override=kw.get("change_step_override"),
                target_goal_override=kw.get("target_goal_override"),
                device=device,
            )
            param_rows.append({"agent": "q_learning", "param_name": pname, "param_value": pval, "seed_idx": s_i, **res})
            _tick(f"ParamStudy | Q | {pname}={pval}")

    # 4b. DQN buffer_size and target_update_freq
    dqn_param_specs = (
        [("buffer_size", str(b), {"buffer_size": b}) for b in (200, 1000, 4000)]
        + [("target_update_freq", str(tf), {"target_update_freq": tf}) for tf in (10, 25, 100)]
    )
    for pname, pval, kw in dqn_param_specs:
        for s_i in range(n_dqn_seeds):
            es, ags = _seeds_pair(s_i)
            res = run_single_trial(
                "sudden_goal_move", "dqn", "epsilon_greedy", env_seed=es, agent_seed=ags,
                total_steps=total_steps, eval_interval=eval_interval,
                lr_dqn=hp_dqn["lr_dqn"], eps_decay_steps=hp_dqn["eps_decay_steps"],
                buffer_size=kw.get("buffer_size", 1000),
                target_update_freq=kw.get("target_update_freq", 25),
                device=device,
            )
            param_rows.append({"agent": "dqn", "param_name": pname, "param_value": pval, "seed_idx": s_i, **res})
            _tick(f"ParamStudy | DQN | {pname}={pval}")

    # ------------------------------------------------------------------
    # [5/5] GENERALIZATION: Unseen layouts, high slip 0.30, two changes
    # ------------------------------------------------------------------
    gen_configs = [
        ("unseen_maze_1", None, total_steps),
        ("unseen_maze_2", None, total_steps),
        ("sudden_goal_move", 0.30, total_steps),
        ("two_changes", None, int(1.05 * total_steps)),
    ]
    for scen_g, slip_g, steps_g in gen_configs:
        scen_lbl = "high_slip_0.30" if slip_g is not None else scen_g
        for agent_type, expl in [
            ("q_learning", "epsilon_greedy"),
            ("q_learning", "adaptive_epsilon"),
            ("sarsa", "adaptive_epsilon"),
            ("dqn", "epsilon_greedy"),
            ("dqn", "adaptive_epsilon"),
        ]:
            seeds_n = n_dqn_seeds if agent_type == "dqn" else n_tab_seeds
            hp = best_hps[agent_type]
            for s_i in range(seeds_n):
                es, ags = _seeds_pair(s_i)
                res = run_single_trial(
                    scen_g, agent_type, expl, env_seed=es, agent_seed=ags,
                    total_steps=steps_g, eval_interval=eval_interval,
                    alpha=hp.get("alpha", 0.25), lr_dqn=hp.get("lr_dqn", 1e-3),
                    eps_decay_steps=hp["eps_decay_steps"],
                    slip_override=slip_g, device=device,
                )
                gen_rows.append({
                    "scenario": scen_lbl, "agent": agent_type, "exploration": expl,
                    "seed_idx": s_i, **res,
                })
                _tick(f"Gen | {scen_lbl} | {agent_type}+{expl}")

    print(f"  [All {total_runs}/{total_runs} | 100.0%] Runs finished; saving CSVs...", flush=True)

    dfs = {
        "tuning_results": tuning_df,
        "main_comparison": pd.DataFrame(main_rows),
        "eval_curves": pd.DataFrame(curve_rows),
        "episode_curves": pd.DataFrame(ep_curve_rows),
        "ablations": pd.DataFrame(abl_rows),
        "parameter_study": pd.DataFrame(param_rows),
        "generalization": pd.DataFrame(gen_rows),
    }
    for name, df in dfs.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

    return dfs
