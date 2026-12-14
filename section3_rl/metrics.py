"""
metrics.py — Quantitative Evaluation Metrics for Non-Stationary RL (Section 3).

Course: Neural Processing & Systems (B.Tech)
Topic: Reinforcement Learning under Changing Environmental Conditions

ALL functions here are [MY IMPLEMENTATION].
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from env import GridWorld


def evaluate_greedy_policy(
    env: GridWorld,
    policy: np.ndarray,
    seed: int = 42,
    n_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Evaluate fixed deterministic greedy policy (epsilon = 0) on a fresh clone
    of the CURRENT `env` snapshot (leaving training state/RNG untouched).
    Uses 1 episode when deterministic (slip_prob == 0) and 5 episodes when stochastic.
    """
    n_ep = (1 if env.slip_prob <= 0.0 else 5) if n_episodes is None else int(n_episodes)
    snap = env.snapshot()
    returns: List[float] = []
    successes: List[float] = []
    steps_to_goal: List[float] = []

    for ep in range(n_ep):
        sim = GridWorld.from_snapshot(snap, seed=seed + ep)
        s = sim.reset()
        ep_ret = 0.0
        done = False
        info: Dict[str, Any] = {}
        while not done:
            a = int(policy[s])
            s, r, done, info = sim.step(a)
            ep_ret += r
        returns.append(ep_ret)
        reached = bool(info.get("reached_goal", False))
        successes.append(1.0 if reached else 0.0)
        steps_to_goal.append(float(sim.episode_steps) if reached else float(sim.max_steps_per_episode))

    return {
        "greedy_return": float(np.mean(returns)),
        "success_rate": float(np.mean(successes)),
        "steps_to_goal": float(np.mean(steps_to_goal)),
    }


def compute_cumulative_regret(
    greedy_returns: np.ndarray,
    optimal_returns: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    [MY IMPLEMENTATION]
    Compute per-evaluation regret `G*_t - G_greedy_t` and cumulative regret
    summed over evaluation checkpoints. Exact optimal policy gives regret = 0.0.
    """
    g_arr = np.asarray(greedy_returns, dtype=np.float64)
    o_arr = np.asarray(optimal_returns, dtype=np.float64)
    per_eval = o_arr - g_arr
    cum_curve = np.cumsum(per_eval)
    return cum_curve, float(cum_curve[-1]) if len(cum_curve) > 0 else 0.0


def compute_adaptation_time(
    eval_steps: np.ndarray,
    greedy_returns: np.ndarray,
    optimal_returns: np.ndarray,
    t_change: int,
    recovery_frac: float = 0.90,
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Measure environment steps after `t_change` until greedy return reaches
    >= `recovery_frac` (90%) of the post-change optimal return:
        threshold = G* - (1 - recovery_frac) * |G*|
    Also computes immediate drop = return(just before t_change) - return(just after t_change).
    Explicitly flags `recovered = False` (`did_not_recover = True`) when never reached.
    """
    steps = np.asarray(eval_steps, dtype=np.int64)
    g_ret = np.asarray(greedy_returns, dtype=np.float64)
    o_ret = np.asarray(optimal_returns, dtype=np.float64)

    pre_mask = steps < t_change
    post_mask = steps >= t_change

    ret_before = float(g_ret[pre_mask][-1]) if pre_mask.any() else float(g_ret[0])
    post_steps = steps[post_mask]
    post_g = g_ret[post_mask]
    post_o = o_ret[post_mask]

    if len(post_steps) == 0:
        return {
            "recovered": False,
            "adaptation_steps": float("nan"),
            "immediate_drop": 0.0,
            "final_post_return": ret_before,
        }

    ret_right_after = float(post_g[0])
    immediate_drop = ret_before - ret_right_after

    adapted = False
    adapt_steps = float("nan")
    for st, gr, opt in zip(post_steps, post_g, post_o):
        thresh = float(opt) - (1.0 - recovery_frac) * abs(float(opt))
        if gr >= thresh:
            adapted = True
            adapt_steps = float(st - t_change)
            break

    return {
        "recovered": bool(adapted),
        "adaptation_steps": adapt_steps,
        "immediate_drop": round(float(immediate_drop), 6),
        "final_post_return": round(float(post_g[-1]), 6),
    }


def compute_policy_stability(
    eval_steps: np.ndarray,
    policies: np.ndarray,
    valid_state_mask: np.ndarray,
    t_change: int,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Measure policy stability across consecutive greedy evaluations (T, n_states):
      - flip_fraction_before:     mean fraction of states changing action for t < t_change
      - flip_fraction_right_after:mean flip fraction in [t_change, t_change + 500)
      - flip_fraction_long_after: mean flip fraction for t >= t_change + 1000
      - oscillation_count:        total A -> B -> A action reversals across all states
    """
    T = len(eval_steps)
    if T < 2:
        return {
            "flip_before": 0.0,
            "flip_right_after": 0.0,
            "flip_long_after": 0.0,
            "oscillation_count": 0.0,
        }

    mask = np.asarray(valid_state_mask, dtype=bool)
    flips_before: List[float] = []
    flips_after: List[float] = []
    flips_long: List[float] = []

    for i in range(1, T):
        diff = float(np.mean(policies[i, mask] != policies[i - 1, mask]))
        st = int(eval_steps[i])
        if st < t_change:
            flips_before.append(diff)
        elif st < t_change + 500:
            flips_after.append(diff)
        if st >= t_change + 1000:
            flips_long.append(diff)

    osc = 0
    for i in range(2, T):
        p0 = policies[i - 2, mask]
        p1 = policies[i - 1, mask]
        p2 = policies[i, mask]
        osc += int(np.sum((p1 != p0) & (p2 == p0)))

    return {
        "flip_before": round(float(np.mean(flips_before)) if flips_before else 0.0, 6),
        "flip_right_after": round(float(np.mean(flips_after)) if flips_after else 0.0, 6),
        "flip_long_after": round(float(np.mean(flips_long)) if flips_long else 0.0, 6),
        "oscillation_count": float(osc),
    }


def evaluate_forgetting(
    old_env_snapshot: Dict[str, Any],
    pre_policy: np.ndarray,
    post_policy: np.ndarray,
    seed: int = 42,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Evaluate catastrophic forgetting: compare greedy return on the OLD pre-change
    environment BEFORE adaptation vs AFTER adapting to the new environment.
    """
    old_env = GridWorld.from_snapshot(old_env_snapshot, seed=seed)
    pre_res = evaluate_greedy_policy(old_env, pre_policy, seed=seed)
    post_res = evaluate_greedy_policy(old_env, post_policy, seed=seed + 100)
    return {
        "old_env_pre_return": round(pre_res["greedy_return"], 6),
        "old_env_post_return": round(post_res["greedy_return"], 6),
        "forgetting_drop": round(pre_res["greedy_return"] - post_res["greedy_return"], 6),
    }


def bootstrap_ci95(
    values: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """
    [MY IMPLEMENTATION]
    Non-parametric bootstrap 95% confidence interval over finite non-NaN values:
        returns (mean, sample_std, ci_low, ci_high)
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        return m, s, m, m

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return m, s, float(lo), float(hi)
