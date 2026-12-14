"""
test_rl.py — Unit tests for GridWorld, Value Iteration oracle, Q-learning Bellman
update, DQN target/replay buffer, and regret / adaptation time metrics.

Run with:
    python3 -m unittest test_rl.py -v
"""

import unittest

import numpy as np
import torch

from agents import DQNAgent, ReplayBuffer, TabularQLearning
from env import ChangeEvent, GridWorld, exact_expected_return, solve_value_iteration
from metrics import compute_adaptation_time, compute_cumulative_regret, evaluate_greedy_policy


class TestSection3RL(unittest.TestCase):
    def test_q_learning_matches_hand_bellman_update_2state_mdp(self) -> None:
        """(a) Tabular Q-learning update equals exact hand-computed Bellman update."""
        agent = TabularQLearning(n_states=2, n_actions=2, alpha=0.5, gamma=0.9, seed=42)
        agent.Q[1, 0] = 4.0
        agent.Q[1, 1] = 2.0
        agent.Q[0, 1] = 1.0

        # Non-terminal: target = r + gamma * max_a' Q(1, a') = 2.0 + 0.9 * 4.0 = 5.6
        # New Q(0, 1) = 1.0 + 0.5 * (5.6 - 1.0) = 3.3
        agent.update(state=0, action=1, reward=2.0, next_state=1, done=False, global_step=1)
        self.assertAlmostEqual(float(agent.Q[0, 1]), 3.3, places=9)

        # Terminal: target = r = 10.0; Q(1, 0) = 4.0 + 0.5 * (10.0 - 4.0) = 7.0
        agent.update(state=1, action=0, reward=10.0, next_state=0, done=True, global_step=2)
        self.assertAlmostEqual(float(agent.Q[1, 0]), 7.0, places=9)

    def test_value_iteration_optimal_policy_on_tiny_grid(self) -> None:
        """(b) Value Iteration returns known shortest safe path on a 3x3 grid."""
        # Start (0,0), Goal (2,2), Wall (1,1), Trap (1,0) -> must go Right (1) from (0,0) -> (0,1) -> (0,2) -> Down -> (2,2)
        env = GridWorld(
            n_rows=3, n_cols=3, start=(0, 0), goal=(2, 2),
            walls={(1, 1)}, traps={(1, 0)},
            goal_reward=10.0, trap_reward=-10.0, step_cost=-0.1, slip_prob=0.0,
        )
        _, policy, _ = solve_value_iteration(env, gamma=0.99)
        # From (0,0) action must be Right (1); from (0,2) Down (2); from (1,2) Down (2)
        self.assertEqual(int(policy[env.coord_to_state((0, 0))]), 1)
        self.assertEqual(int(policy[env.coord_to_state((0, 2))]), 2)
        self.assertEqual(int(policy[env.coord_to_state((1, 2))]), 2)
        # Verify exact optimal return: 3 steps * (-0.1) + 10.0 = 9.7
        self.assertAlmostEqual(exact_expected_return(env, policy), 9.7, places=6)

    def test_environment_deterministic_seed_and_schedule_trigger(self) -> None:
        """(c) Fixed seed yields identical stochastic trajectories; schedule fires at exact step."""
        def _build():
            e = GridWorld(slip_prob=0.35, seed=123)
            e.set_schedule([ChangeEvent(5, "goal_shift", lambda w: setattr(w, "goal", (0, 5)))])
            return e

        e1, e2 = _build(), _build()
        e1.reset()
        e2.reset()
        traj1, traj2 = [], []
        for step_i, act in enumerate([1, 2, 1, 2, 1, 0, 1]):
            o1 = e1.step(act)
            o2 = e2.step(act)
            traj1.append((o1[0], o1[1], o1[2], o1[3]["changes_fired"]))
            traj2.append((o2[0], o2[1], o2[2], o2[3]["changes_fired"]))
            if step_i < 4:
                self.assertEqual(e1.goal, (7, 7))
            else:
                # 5th step brings global_step == 5 -> trigger fires cleanly!
                self.assertEqual(e1.goal, (0, 5))

        self.assertEqual(traj1, traj2)

    def test_dqn_target_updates_and_replay_buffer_shapes(self) -> None:
        """(d) ReplayBuffer shapes and DQN hard/soft target updates work cleanly."""
        buf = ReplayBuffer(capacity=50, seed=42)
        for i in range(20):
            buf.push(i % 16, i % 4, float(i), (i + 1) % 16, i % 5 == 0)
        sb, ab, rb, nsb, db = buf.sample(8)
        self.assertEqual(sb.shape, (8,))
        self.assertEqual(ab.shape, (8,))
        self.assertEqual(rb.shape, (8,))
        self.assertEqual(nsb.shape, (8,))
        self.assertEqual(db.shape, (8,))

        dqn = DQNAgent(n_states=16, n_actions=4, tau_polyak=0.25, seed=42)
        with torch.no_grad():
            for p in dqn.q_net.parameters():
                p.add_(2.0)
        diff_before = float(sum((op - tp).abs().sum().item() for op, tp in zip(dqn.q_net.parameters(), dqn.target_net.parameters())))
        self.assertGreater(diff_before, 1.0)

        dqn.soft_update_target(tau=0.5)
        diff_mid = float(sum((op - tp).abs().sum().item() for op, tp in zip(dqn.q_net.parameters(), dqn.target_net.parameters())))
        self.assertAlmostEqual(diff_mid, 0.5 * diff_before, places=4)

        dqn.sync_target_hard()
        diff_after = float(sum((op - tp).abs().sum().item() for op, tp in zip(dqn.q_net.parameters(), dqn.target_net.parameters())))
        self.assertAlmostEqual(diff_after, 0.0, places=6)

    def test_optimal_policy_zero_regret_and_adaptation_time_curve(self) -> None:
        """(e) Optimal policy achieves zero regret; adaptation time works on synthetic curve."""
        env = GridWorld(n_rows=4, n_cols=4, goal=(3, 3), walls={(1, 1)}, traps={(2, 1)}, slip_prob=0.0)
        _, pi_star, _ = solve_value_iteration(env)
        opt_ret = exact_expected_return(env, pi_star)
        ev_res = evaluate_greedy_policy(env, pi_star, seed=42)
        _, cum_reg = compute_cumulative_regret([ev_res["greedy_return"]] * 5, [opt_ret] * 5)
        self.assertAlmostEqual(cum_reg, 0.0, places=9)

        # Synthetic curve: change at t=500, optimal=10.0, threshold=9.0 -> recovers at step 800 (300 steps)
        steps = np.array([200, 400, 500, 600, 700, 800, 900])
        g_ret = np.array([9.5, 9.6, 1.0, 4.0, 8.5, 9.1, 9.8])
        o_ret = np.array([10.0] * 7)
        res_ok = compute_adaptation_time(steps, g_ret, o_ret, t_change=500, recovery_frac=0.90)
        self.assertTrue(res_ok["recovered"])
        self.assertEqual(res_ok["adaptation_steps"], 300.0)
        self.assertAlmostEqual(res_ok["immediate_drop"], 8.6, places=6)

        # Non-recovery case
        res_fail = compute_adaptation_time(steps, np.array([9.5, 9.5, 1.0, 2.0, 3.0, 4.0, 5.0]), o_ret, t_change=500)
        self.assertFalse(res_fail["recovered"])
        self.assertTrue(np.isnan(res_fail["adaptation_steps"]))

    def test_greedy_evaluation_leaves_env_state_and_rng_untouched(self) -> None:
        """(f) Greedy evaluation does not alter training env position, step counters, or RNG stream."""
        env = GridWorld(n_rows=6, n_cols=6, start=(0, 0), goal=(5, 5), slip_prob=0.30, seed=777)
        env.reset()
        for act in (1, 2, 1):
            env.step(act)

        saved_pos = env.pos
        saved_global_step = env.global_step
        saved_episode_steps = env.episode_steps
        saved_rng_state = env.rng.bit_generator.state
        saved_next_draw = float(np.random.default_rng(777).random()) if False else None

        # Clone exact RNG stream right before evaluation so we can assert identical future draws
        env_clone = GridWorld.from_snapshot(env.snapshot(), seed=1)
        env_clone.rng.bit_generator.state = saved_rng_state
        env_clone.pos = saved_pos
        env_clone.global_step = saved_global_step
        env_clone.episode_steps = saved_episode_steps

        policy = np.ones(env.n_states, dtype=np.int64)
        ev = evaluate_greedy_policy(env, policy, seed=999, n_episodes=5)
        self.assertIn("greedy_return", ev)

        # Position, counters, and bit-generator internal state must be completely unchanged
        self.assertEqual(env.pos, saved_pos)
        self.assertEqual(env.global_step, saved_global_step)
        self.assertEqual(env.episode_steps, saved_episode_steps)
        self.assertEqual(env.rng.bit_generator.state, saved_rng_state)

        # Verify subsequent stochastic steps match the untouched clone exactly
        self.assertEqual(env.step(2)[:3], env_clone.step(2)[:3])

    def test_reward_swap_step_cost_override_matches_default(self) -> None:
        """(g) reward_swap with step_cost_override=-0.05 preserves -0.08 post-change and matches default."""
        from env import build_scenario_env
        e_def, _ = build_scenario_env("reward_swap", total_steps=200, seed=42)
        e_ovr, _ = build_scenario_env("reward_swap", total_steps=200, seed=42, step_cost_override=-0.05)
        self.assertEqual(e_def.step_cost, e_ovr.step_cost)
        for st in range(1, 201):
            o1 = e_def.step(1)
            o2 = e_ovr.step(1)
            self.assertEqual(o1[:3], o2[:3])
            if e_def.global_step >= 100:
                self.assertAlmostEqual(e_def.step_cost, -0.08, places=9)
                self.assertAlmostEqual(e_ovr.step_cost, -0.08, places=9)
            if o1[2]:
                e_def.reset()
                e_ovr.reset()


if __name__ == "__main__":
    unittest.main()
