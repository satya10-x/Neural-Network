"""
plots.py — High-resolution (300 DPI) plots + episode GIF animation for Section 3.

Generates 9 PNG figures + 1 animated GIF in `results/` directly from CSVs and NPZ snapshots.
"""

import os
import tempfile
from typing import Dict, List

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_default = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_mpl_default) and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig_section3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from env import ACTION_ARROWS
from metrics import bootstrap_ci95


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

AGENT_COLORS = {
    "q_learning": "#1f77b4",
    "sarsa": "#2ca02c",
    "dqn": "#ff7f0e",
    "random": "#7f7f7f",
}
AGENT_LABELS = {
    "q_learning": "Q-Learning",
    "sarsa": "SARSA",
    "dqn": "DQN (MLP)",
    "random": "Random Baseline",
}
EXPL_COLORS = {
    "epsilon_greedy": "#1f77b4",
    "boltzmann": "#ff7f0e",
    "ucb": "#2ca02c",
    "adaptive_epsilon": "#d62728",
}
EXPL_LABELS = {
    "epsilon_greedy": "ε-greedy",
    "boltzmann": "Boltzmann",
    "ucb": "UCB Bonus",
    "adaptive_epsilon": "Adaptive ε (Detector)",
}


def plot_episode_training_rewards(ep_df: pd.DataFrame, out_dir: str) -> None:
    """Training episode reward curves (contaminated by exploration) on sudden_goal_move."""
    if ep_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    max_step = int(ep_df["step"].max())
    t_ch = max_step // 2

    for agent, expl, ls, lbl in [
        ("q_learning", "epsilon_greedy", "--", "Q-learning (ε-greedy)"),
        ("q_learning", "adaptive_epsilon", "-", "Q-learning (Adaptive ε)"),
        ("sarsa", "adaptive_epsilon", "-", "SARSA (Adaptive ε)"),
        ("dqn", "epsilon_greedy", "--", "DQN (ε-greedy)"),
        ("dqn", "adaptive_epsilon", "-", "DQN (Adaptive ε)"),
    ]:
        sub = ep_df[(ep_df["agent"] == agent) & (ep_df["exploration"] == expl)].sort_values("step")
        if sub.empty:
            continue
        ax.plot(sub["step"], sub["train_ep_return_mean"], color=AGENT_COLORS[agent], linestyle=ls, linewidth=2.0, label=lbl)
        ax.fill_between(sub["step"], sub["train_ci_low"], sub["train_ci_high"], color=AGENT_COLORS[agent], alpha=0.12)

    ax.axvline(t_ch, color="black", linestyle=":", linewidth=1.4, label=f"Change step ({t_ch})")
    ax.set_xlabel("Environment Step")
    ax.set_ylabel("Training Episode Return (with Exploration, 95% CI)")
    ax.set_title("Training Episode Reward Curves (`sudden_goal_move`, n = 20 Seeds, Exploration Noise)")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_episode_training_rewards.png"))
    plt.close(fig)


def plot_greedy_eval_curves(eval_df: pd.DataFrame, out_dir: str) -> None:
    """Greedy evaluation return (epsilon=0) vs environment steps across 5 scenarios with oracle."""
    scenarios = ["sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip"]
    titles = ["Sudden Goal Move", "Wall Opens (Gate)", "Reward Swap", "Gradual Drift", "Stochastic Slip (0.25)"]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8), sharey=False)
    axes_flat = axes.ravel()

    for idx, (scen, title) in enumerate(zip(scenarios, titles)):
        ax = axes_flat[idx]
        s_df = eval_df[eval_df["scenario"] == scen]
        if s_df.empty:
            continue
        opt_sub = s_df[s_df["agent"] == "q_learning"].groupby("step")["optimal_mean"].first().reset_index()
        ax.plot(opt_sub["step"], opt_sub["optimal_mean"], color="black", linestyle=":", linewidth=1.6, label="Optimal Oracle")

        for agent, expl, ls, lbl in [
            ("q_learning", "epsilon_greedy", "--", "Q (ε-greedy)"),
            ("q_learning", "adaptive_epsilon", "-", "Q (Adaptive ε)"),
            ("sarsa", "adaptive_epsilon", "-", "SARSA (Adaptive ε)"),
            ("dqn", "epsilon_greedy", "--", "DQN (ε-greedy)"),
            ("dqn", "adaptive_epsilon", "-", "DQN (Adaptive ε)"),
        ]:
            sub = s_df[(s_df["agent"] == agent) & (s_df["exploration"] == expl)].sort_values("step")
            if sub.empty:
                continue
            ax.plot(sub["step"], sub["greedy_mean"], color=AGENT_COLORS[agent], linestyle=ls, linewidth=1.8, label=lbl)
            ax.fill_between(sub["step"], sub["greedy_ci_low"], sub["greedy_ci_high"], color=AGENT_COLORS[agent], alpha=0.10)

        max_st = int(s_df["step"].max())
        ax.axvline(max_st // 2, color="gray", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Environment Step")
        if idx % 3 == 0:
            ax.set_ylabel("Greedy Return (ε = 0)")

    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, loc="center", fontsize=9.0, title="Agents & Exploration")

    fig.suptitle("Greedy Evaluation Return (ε = 0) vs. True Optimal Oracle Across 5 Scenarios (n = 20 Seeds)", fontsize=11.5, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_greedy_eval_curves.png"))
    plt.close(fig)


def plot_cumulative_regret(main_df: pd.DataFrame, out_dir: str) -> None:
    """Cumulative greedy regret vs Value Iteration oracle across scenarios."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    scenarios = ["sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip"]
    scen_lbls = ["Goal Move", "Wall Opens", "Reward Swap", "Gradual Drift", "Slip 0.25"]
    configs = [
        ("q_learning", "epsilon_greedy", "#1f77b4", "Q (ε-greedy)"),
        ("q_learning", "adaptive_epsilon", "#2ca02c", "Q (Adaptive ε)"),
        ("sarsa", "adaptive_epsilon", "#17becf", "SARSA (Adaptive ε)"),
        ("dqn", "epsilon_greedy", "#ff7f0e", "DQN (ε-greedy)"),
        ("dqn", "adaptive_epsilon", "#d62728", "DQN (Adaptive ε)"),
    ]
    x = np.arange(len(scenarios))
    bw = 0.15

    for idx, (ag, ex, col, lbl) in enumerate(configs):
        means, err_lo, err_hi = [], [], []
        for sc in scenarios:
            vals = main_df[(main_df["scenario"] == sc) & (main_df["agent"] == ag) & (main_df["exploration"] == ex)]["cumulative_regret"].values
            m, _, lo, hi = bootstrap_ci95(vals, seed=42)
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
        ax.bar(
            x + (idx - 2.0) * bw, means, bw, yerr=[err_lo, err_hi], capsize=2,
            color=col, alpha=0.88, label=lbl,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scen_lbls)
    ax.set_ylabel("Cumulative Greedy Regret vs Oracle (↓ better, 95% CI)")
    ax.set_title("Cumulative Regret Across Non-Stationary Scenarios (n = 20 Seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_cumulative_regret.png"))
    plt.close(fig)


def plot_adaptation_time_bars(main_df: pd.DataFrame, out_dir: str) -> None:
    """Adaptation steps to 90% post-change optimal return + did-not-recover counts."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for ax, scen, title in [
        (axes[0], "sudden_goal_move", "Sudden Goal Move: Adaptation Time"),
        (axes[1], "wall_opens", "Wall Opens: Adaptation Time"),
    ]:
        configs = [
            ("q_learning", "epsilon_greedy", "Q (ε-gr)"),
            ("q_learning", "adaptive_epsilon", "Q (Adapt)"),
            ("sarsa", "adaptive_epsilon", "SARSA (Ad)"),
            ("dqn", "epsilon_greedy", "DQN (ε-gr)"),
            ("dqn", "adaptive_epsilon", "DQN (Adapt)"),
        ]
        x = np.arange(len(configs))
        means, elo, ehi, notes = [], [], [], []
        for ag, ex, _ in configs:
            sub = main_df[(main_df["scenario"] == scen) & (main_df["agent"] == ag) & (main_df["exploration"] == ex)]
            n_tot = len(sub)
            n_fail = int((~sub["recovered"]).sum())
            rec_steps = sub[sub["recovered"]]["adaptation_steps"].values
            if len(rec_steps) > 0:
                m, _, lo, hi = bootstrap_ci95(rec_steps, seed=42)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            else:
                means.append(0.0)
                elo.append(0.0)
                ehi.append(0.0)
            notes.append(f"DNR:\n{n_fail}/{n_tot}")

        colors = [AGENT_COLORS[ag] for ag, _, _ in configs]
        bars = ax.bar(x, means, yerr=[elo, ehi], capsize=3, color=colors, alpha=0.88)
        ymax = max([m + eh for m, eh in zip(means, ehi)] + [200.0])
        ax.set_ylim(0, ymax * 1.25)
        for rect, txt in zip(bars, notes):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + ymax * 0.03,
                txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in configs], fontsize=8)
        ax.set_ylabel("Steps to Recover ≥ 90% Greedy Optimal (↓ better)")
        ax.set_title(title)

    fig.suptitle("Post-Change Adaptation Time & 'Did Not Recover' (DNR) Counts (Greedy Eval, n = 20 Seeds)", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_adaptation_time_bars.png"))
    plt.close(fig)


def plot_policy_heatmaps_arrows(out_dir: str) -> None:
    """Plot optimal value heatmaps + agent greedy arrow policy BEFORE and AFTER change."""
    npz_path = os.path.join(out_dir, "policy_snapshots.npz")
    if not os.path.exists(npz_path):
        return
    d = np.load(npz_path, allow_pickle=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    panels = [
        (axes[0], d["pre_V"].reshape(8, 8), d["pre_policy"].reshape(8, 8),
         tuple(d["pre_goal"]), set(map(tuple, d["pre_walls"])), set(map(tuple, d["pre_traps"])),
         "Before Change: Policy & Optimal V*(s)"),
        (axes[1], d["post_V"].reshape(8, 8), d["post_policy"].reshape(8, 8),
         tuple(d["post_goal"]), set(map(tuple, d["post_walls"])), set(map(tuple, d["post_traps"])),
         "After Sudden Goal Move: Adapted Policy & V*(s)"),
    ]
    for ax, Vg, pol, goal, walls, traps, title in panels:
        im = ax.imshow(Vg, cmap="viridis", origin="upper")
        for r in range(8):
            for c in range(8):
                if (r, c) in walls:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#222222"))
                    ax.text(c, r, "W", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
                elif (r, c) == goal:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#2ecc71", alpha=0.85))
                    ax.text(c, r, "G", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
                elif (r, c) in traps:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#e74c3c", alpha=0.85))
                    ax.text(c, r, "T", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
                else:
                    lbl = ACTION_ARROWS[int(pol[r, c])]
                    if (r, c) == (0, 0):
                        lbl = f"S:{lbl}"
                    ax.text(c, r, lbl, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Greedy Policy Arrow Maps (`Q-learning + Adaptive ε`, `sudden_goal_move`)", fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_policy_heatmaps_arrows.png"))
    plt.close(fig)


def plot_policy_stability_bars(main_df: pd.DataFrame, out_dir: str) -> None:
    """Fraction of states flipping greedy action before, right after, and long after change."""
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    sub = main_df[main_df["scenario"] == "sudden_goal_move"]
    configs = [
        ("q_learning", "epsilon_greedy", "Q (ε-greedy)"),
        ("q_learning", "adaptive_epsilon", "Q (Adaptive ε)"),
        ("sarsa", "adaptive_epsilon", "SARSA (Adaptive ε)"),
        ("dqn", "epsilon_greedy", "DQN (ε-greedy)"),
        ("dqn", "adaptive_epsilon", "DQN (Adaptive ε)"),
    ]
    x = np.arange(len(configs))
    bw = 0.26
    for idx, (col, color, lbl) in enumerate([
        ("flip_before", "#1f77b4", "Before Change"),
        ("flip_right_after", "#d62728", "Right After Change (+0..500)"),
        ("flip_long_after", "#2ca02c", "Long After Change (+1000..end)"),
    ]):
        means, elo, ehi = [], [], []
        for ag, ex, _ in configs:
            vals = sub[(sub["agent"] == ag) & (sub["exploration"] == ex)][col].values * 100.0
            m, _, lo, hi = bootstrap_ci95(vals, seed=42)
            means.append(m)
            elo.append(max(0.0, m - lo))
            ehi.append(max(0.0, hi - m))
        ax.bar(x + (idx - 1) * bw, means, bw, yerr=[elo, ehi], capsize=2, color=color, alpha=0.88, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in configs])
    ax.set_ylabel("Policy Flip Rate Between Greedy Evals (% states, 95% CI)")
    ax.set_title("Policy Stability Before, Right After, and Long After Sudden Goal Move (n = 20 Seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_policy_stability_bars.png"))
    plt.close(fig)


def plot_exploration_comparison(main_df: pd.DataFrame, out_dir: str) -> None:
    """Compare all 4 exploration strategies on post-change greedy return and regret (Q-learning)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    scenarios = ["sudden_goal_move", "wall_opens", "reward_swap", "gradual_drift", "stochastic_slip"]
    scen_lbls = ["Goal Move", "Wall Opens", "Reward Swap", "Gradual Drift", "Slip 0.25"]
    expls = ["epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon"]
    x = np.arange(len(scenarios))
    bw = 0.19

    q_sub = main_df[main_df["agent"] == "q_learning"]
    for ax, metric, ylabel, title in [
        (axes[0], "post_change_greedy_return", "Post-Change Greedy Return (↑ better, 95% CI)",
         "Exploration Strategies: Post-Change Greedy Return (Q-Learning)"),
        (axes[1], "cumulative_regret", "Cumulative Regret vs Oracle (↓ better, 95% CI)",
         "Exploration Strategies: Cumulative Regret (Q-Learning)"),
    ]:
        for idx, ex in enumerate(expls):
            means, elo, ehi = [], [], []
            for sc in scenarios:
                vals = q_sub[(q_sub["scenario"] == sc) & (q_sub["exploration"] == ex)][metric].values
                m, _, lo, hi = bootstrap_ci95(vals, seed=42)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            ax.bar(
                x + (idx - 1.5) * bw, means, bw, yerr=[elo, ehi], capsize=2,
                color=EXPL_COLORS[ex], alpha=0.88, label=EXPL_LABELS[ex],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(scen_lbls, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_exploration_comparison.png"))
    plt.close(fig)


def plot_ablations(abl_df: pd.DataFrame, out_dir: str) -> None:
    """DQN architectural ablations (left) and Q-learning exploration/reset ablations (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    scens = [("sudden_goal_move", "#1f77b4", "Sudden Goal Move"), ("wall_opens", "#ff7f0e", "Wall Opens")]
    bw = 0.35

    dqn_order = [
        ("dqn_full", "DQN Full"),
        ("dqn_no_replay", "No Replay\nBuffer"),
        ("dqn_no_target", "No Target\nNet"),
        ("double_dqn", "Double\nDQN"),
    ]
    q_order = [
        ("q_eps_fixed", "Fixed ε\nDecay"),
        ("q_eps_fast_decay_trap", "Fast Decay\nTrap (ε=0.005)"),
        ("q_eps_oracle_reset", "Oracle ε\nReset"),
        ("q_adaptive_epsilon", "Adaptive ε\n(Detector)"),
    ]

    for ax, order, title in [
        (axes[0], dqn_order, "DQN Component Ablations (Greedy Return)"),
        (axes[1], q_order, "Exploration Reset & Decay Trap Ablations (Greedy Return)"),
    ]:
        x = np.arange(len(order))
        for idx, (sc, col, slbl) in enumerate(scens):
            means, elo, ehi = [], [], []
            for var, _ in order:
                vals = abl_df[(abl_df["scenario"] == sc) & (abl_df["variant"] == var)]["post_change_greedy_return"].values
                m, _, lo, hi = bootstrap_ci95(vals, seed=42)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            ax.bar(x + (idx - 0.5) * bw, means, bw, yerr=[elo, ehi], capsize=2, color=col, alpha=0.88, label=slbl)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=8)
        ax.set_ylabel("Post-Change Greedy Return (↑ better, 95% CI)")
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_ablations.png"))
    plt.close(fig)


def plot_episode_frames_and_gif(out_dir: str) -> None:
    """Create both a crisp frame-strip PNG and animated GIF of episodes before and after change."""
    npz_path = os.path.join(out_dir, "policy_snapshots.npz")
    if not os.path.exists(npz_path):
        return
    d = np.load(npz_path, allow_pickle=False)
    pre_trace = [tuple(p) for p in d["pre_trace"].tolist()]
    post_trace = [tuple(p) for p in d["post_trace"].tolist()]
    pre_goal = tuple(d["pre_goal"].tolist())
    post_goal = tuple(d["post_goal"].tolist())
    walls = set(map(tuple, d["post_walls"].tolist()))
    traps = set(map(tuple, d["post_traps"].tolist()))

    # 1. Static frame strip PNG showing pre-change trajectory vs post-change adapted trajectory
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, trace, goal, title in [
        (axes[0], pre_trace, pre_goal, f"Before Change: Greedy Trajectory ({len(pre_trace)-1} steps)"),
        (axes[1], post_trace, post_goal, f"After Change: Adapted Trajectory ({len(post_trace)-1} steps)"),
    ]:
        grid = np.zeros((8, 8, 3), dtype=np.float32) + 0.95
        for r, c in walls:
            if 0 <= r < 8 and 0 <= c < 8:
                grid[r, c] = [0.2, 0.2, 0.2]
        for r, c in traps:
            if 0 <= r < 8 and 0 <= c < 8:
                grid[r, c] = [0.9, 0.3, 0.3]
        grid[goal] = [0.2, 0.85, 0.4]
        ax.imshow(grid, origin="upper")
        if trace:
            rs = [p[0] for p in trace]
            cs = [p[1] for p in trace]
            ax.plot(cs, rs, marker="o", color="#1f77b4", linewidth=2.5, markersize=5)
            ax.scatter([cs[0]], [rs[0]], color="gold", edgecolor="black", s=110, zorder=5, label="Start")
            ax.scatter([goal[1]], [goal[0]], color="lime", edgecolor="black", marker="*", s=160, zorder=6, label="Goal")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=7.5)

    fig.suptitle("Greedy Episode Trajectories Before & After `sudden_goal_move` (Q + Adaptive ε)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_episode_frames.png"))
    plt.close(fig)

    # 2. Animated GIF stepping through pre-change then post-change episode
    cell = 44
    pad_top = 34
    frames: List[Image.Image] = []
    for phase_lbl, trace, goal in [
        ("BEFORE CHANGE -> Goal (7,7)", pre_trace, pre_goal),
        ("AFTER CHANGE -> Goal (0,7)", post_trace, post_goal),
    ]:
        for step_i, pos in enumerate(trace):
            img = Image.new("RGB", (8 * cell, 8 * cell + pad_top), (245, 247, 250))
            draw = ImageDraw.Draw(img)
            draw.text((8, 8), f"{phase_lbl} | Step {step_i}", fill=(20, 20, 30))
            for r in range(8):
                for c in range(8):
                    x0, y0 = c * cell, pad_top + r * cell
                    fill = (255, 255, 255)
                    if (r, c) in walls:
                        fill = (45, 50, 60)
                    elif (r, c) == goal:
                        fill = (60, 200, 100)
                    elif (r, c) in traps:
                        fill = (225, 80, 80)
                    draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=fill, outline=(210, 215, 220))
            ar, ac = pos
            ax0, ay0 = ac * cell + 8, pad_top + ar * cell + 8
            draw.ellipse([ax0, ay0, ax0 + cell - 16, ay0 + cell - 16], fill=(31, 119, 180), outline=(0, 0, 0))
            frames.append(img)

    if frames:
        frames[0].save(
            os.path.join(out_dir, "episode_before_after.gif"),
            save_all=True, append_images=frames[1:], duration=220, loop=0,
        )


def generate_all_plots(dfs: Dict[str, pd.DataFrame], out_dir: str = "results") -> None:
    """Generate all 9 300-DPI PNG plots + 1 animated GIF in `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    plot_episode_training_rewards(dfs["episode_curves"], out_dir)
    plot_greedy_eval_curves(dfs["eval_curves"], out_dir)
    plot_cumulative_regret(dfs["main_comparison"], out_dir)
    plot_adaptation_time_bars(dfs["main_comparison"], out_dir)
    plot_policy_heatmaps_arrows(out_dir)
    plot_policy_stability_bars(dfs["main_comparison"], out_dir)
    plot_exploration_comparison(dfs["main_comparison"], out_dir)
    plot_ablations(dfs["ablations"], out_dir)
    plot_episode_frames_and_gif(out_dir)
