"""
agents.py — Tabular Q-learning, SARSA, DQN (+ Double DQN), Random baseline,
and plug-in Exploration Strategies for Section 3.

Course: Neural Processing & Systems (B.Tech)
Topic: Reinforcement Learning under Changing Environmental Conditions

ALL RL algorithms and exploration plug-ins are [MY IMPLEMENTATION] (PyTorch + NumPy only).
[LIBRARY] applies strictly to PyTorch primitives (`nn.Module`, `nn.Linear`, `F.smooth_l1_loss`, `Adam`).
"""

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. PLUG-IN EXPLORATION STRATEGIES (EPSILON-GREEDY, BOLTZMANN, UCB, ADAPTIVE)
# ==============================================================================

class ExplorationPlugin:
    """
    [MY IMPLEMENTATION]
    Modular exploration controller supporting four strategies:
      - 'epsilon_greedy': exponentially decaying random exploration
      - 'boltzmann':      softmax action probabilities with decaying temperature tau
      - 'ucb':            greedy Q + upper-confidence count bonus c * sqrt(ln(N(s)+2)/(N(s,a)+1))
      - 'adaptive_epsilon': epsilon-greedy augmented with an online change detector
                            (monitors return drop + TD-error spike -> boosts epsilon)
    """

    def __init__(
        self,
        strategy: str = "epsilon_greedy",
        n_states: int = 64,
        n_actions: int = 4,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 1200,
        tau_start: float = 2.0,
        tau_end: float = 0.2,
        ucb_c: float = 1.5,
        eps_boost: float = 0.65,
        td_ema_fast: float = 0.35,
        td_ema_slow: float = 0.02,
        prior_ret_thresh: float = 3.0,
        boost_cooldown: int = 400,
        seed: int = 42,
    ) -> None:
        if strategy not in ("epsilon_greedy", "boltzmann", "ucb", "adaptive_epsilon"):
            raise ValueError(f"Unknown exploration strategy: {strategy!r}")
        self.strategy = strategy
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.ucb_c = float(ucb_c)
        self.eps_boost = min(1.0, float(eps_boost))
        self.td_ema_fast = float(td_ema_fast)
        self.td_ema_slow = float(td_ema_slow)
        self.prior_ret_thresh = float(prior_ret_thresh)
        self.boost_cooldown = int(boost_cooldown)
        self.rng = np.random.default_rng(seed)

        self.epsilon = self.eps_start
        self.tau = self.tau_start
        self.steps_since_reset = 0

        # Visitation counts for UCB
        self.sa_counts = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.s_counts = np.zeros(self.n_states, dtype=np.float64)

        # Online change-detector state (used by `adaptive_epsilon`)
        self.ep_returns: Deque[float] = deque(maxlen=25)
        self.td_fast = 0.0
        self.td_slow = 0.0
        self.total_updates = 0
        self.last_boost_step = -10000
        self.change_detections = 0

    def _update_schedules(self) -> None:
        frac = min(1.0, self.steps_since_reset / float(self.eps_decay_steps))
        # Linear-exponential hybrid: smooth decay down to eps_end / tau_end
        cur_start = self.eps_boost if self.change_detections > 0 else self.eps_start
        self.epsilon = max(self.eps_end, cur_start - frac * (cur_start - self.eps_end))
        self.tau = max(self.tau_end, self.tau_start * ((self.tau_end / max(1e-6, self.tau_start)) ** frac))

    def select_action(self, state: int, q_values: np.ndarray, eval_mode: bool = False) -> int:
        """Choose action given current state index and Q(s, :) array."""
        if eval_mode:
            # Deterministic greedy with random tie-breaking across equal max Q-values
            max_q = float(np.max(q_values))
            best = np.flatnonzero(q_values >= max_q - 1e-12)
            return int(self.rng.choice(best))

        if self.strategy in ("epsilon_greedy", "adaptive_epsilon"):
            if self.rng.random() < self.epsilon:
                act = int(self.rng.integers(0, self.n_actions))
            else:
                max_q = float(np.max(q_values))
                best = np.flatnonzero(q_values >= max_q - 1e-12)
                act = int(self.rng.choice(best))
        elif self.strategy == "boltzmann":
            scaled = (q_values - np.max(q_values)) / max(1e-4, self.tau)
            probs = np.exp(np.clip(scaled, -30.0, 0.0))
            probs = probs / np.sum(probs)
            act = int(self.rng.choice(self.n_actions, p=probs))
        else:  # ucb
            s_tot = self.s_counts[state]
            bonus = self.ucb_c * np.sqrt(np.log(s_tot + 2.0) / (self.sa_counts[state] + 1.0))
            ucb_scores = q_values + bonus
            max_u = float(np.max(ucb_scores))
            best = np.flatnonzero(ucb_scores >= max_u - 1e-12)
            act = int(self.rng.choice(best))

        self.s_counts[state] += 1.0
        self.sa_counts[state, act] += 1.0
        self.steps_since_reset += 1
        self._update_schedules()
        return act

    def observe_td_error(self, td_abs: float, global_step: int) -> bool:
        """Track TD errors; fires boost after warm-up convergence if TD spikes abruptly."""
        self.total_updates += 1
        if self.total_updates == 1:
            self.td_fast = td_abs
            self.td_slow = td_abs
            return False
        self.td_fast = self.td_ema_fast * td_abs + (1.0 - self.td_ema_fast) * self.td_fast
        self.td_slow = self.td_ema_slow * td_abs + (1.0 - self.td_ema_slow) * self.td_slow

        # Only trigger TD spike after the agent solved the task AND recent episodes degraded
        arr = np.asarray(self.ep_returns, dtype=np.float64)
        ready = (
            len(arr) >= 6
            and float(np.median(arr[:-2])) > self.prior_ret_thresh
            and float(np.mean(arr[-2:])) < float(np.median(arr[:-2])) - 2.5
        )
        if (
            self.strategy == "adaptive_epsilon"
            and self.epsilon <= 0.40
            and ready
            and (global_step - self.last_boost_step) > self.boost_cooldown
            and self.td_fast > max(2.2 * self.td_slow, 1.5)
        ):
            self.trigger_boost(global_step)
            return True
        return False

    def observe_episode_return(self, ep_ret: float, global_step: int) -> bool:
        """Track completed episode returns; fires boost if recent mean drops sharply."""
        self.ep_returns.append(float(ep_ret))
        if (
            self.strategy == "adaptive_epsilon"
            and self.epsilon <= 0.40
            and len(self.ep_returns) >= 8
            and (global_step - self.last_boost_step) > self.boost_cooldown
        ):
            arr = np.asarray(self.ep_returns, dtype=np.float64)
            recent = float(arr[-3:].mean())
            prior_med = float(np.median(arr[:-3]))
            if prior_med > self.prior_ret_thresh and (prior_med - recent) > 4.0:
                self.trigger_boost(global_step)
                return True
        return False

    def trigger_boost(self, global_step: int) -> None:
        """Reset/boost exploration rate upon change detection or oracle reset."""
        self.epsilon = max(self.epsilon, self.eps_boost)
        self.steps_since_reset = 0
        self.last_boost_step = global_step
        self.change_detections += 1
        # Halve counts partially so UCB can also re-explore shifted corridors cleanly
        self.sa_counts *= 0.25
        self.s_counts *= 0.25


# ==============================================================================
# 2. TABULAR AGENTS (Q-LEARNING, SARSA, RANDOM)
# ==============================================================================

class TabularQLearning:
    """
    [MY IMPLEMENTATION]
    Off-policy Tabular Q-learning:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * (1 - done) * max_{a'} Q(s',a') - Q(s,a)]
    """

    def __init__(
        self,
        n_states: int = 64,
        n_actions: int = 4,
        alpha: float = 0.2,
        gamma: float = 0.99,
        explorer: Optional[ExplorationPlugin] = None,
        seed: int = 42,
    ) -> None:
        self.name = "q_learning"
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.explorer = explorer or ExplorationPlugin("epsilon_greedy", n_states, n_actions, seed=seed)

    def act(self, state: int, eval_mode: bool = False) -> int:
        return self.explorer.select_action(int(state), self.Q[int(state)], eval_mode=eval_mode)

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool, global_step: int = 0) -> float:
        target = reward + (0.0 if done else self.gamma * float(np.max(self.Q[next_state])))
        td_err = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_err
        self.explorer.observe_td_error(abs(td_err), global_step)
        return float(abs(td_err))

    def greedy_policy(self) -> np.ndarray:
        return np.argmax(self.Q, axis=1).astype(np.int64)


class TabularSARSA:
    """
    [MY IMPLEMENTATION]
    On-policy Tabular SARSA:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * (1 - done) * Q(s',a') - Q(s,a)]
    """

    def __init__(
        self,
        n_states: int = 64,
        n_actions: int = 4,
        alpha: float = 0.2,
        gamma: float = 0.99,
        explorer: Optional[ExplorationPlugin] = None,
        seed: int = 42,
    ) -> None:
        self.name = "sarsa"
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.explorer = explorer or ExplorationPlugin("epsilon_greedy", n_states, n_actions, seed=seed)

    def act(self, state: int, eval_mode: bool = False) -> int:
        return self.explorer.select_action(int(state), self.Q[int(state)], eval_mode=eval_mode)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        done: bool,
        global_step: int = 0,
    ) -> float:
        target = reward + (0.0 if done else self.gamma * float(self.Q[next_state, next_action]))
        td_err = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_err
        self.explorer.observe_td_error(abs(td_err), global_step)
        return float(abs(td_err))

    def greedy_policy(self) -> np.ndarray:
        return np.argmax(self.Q, axis=1).astype(np.int64)


class RandomAgent:
    """[MY IMPLEMENTATION] Uniform random policy baseline."""

    def __init__(self, n_states: int = 64, n_actions: int = 4, seed: int = 42) -> None:
        self.name = "random"
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.rng = np.random.default_rng(seed)

    def act(self, _state: int, eval_mode: bool = False) -> int:
        return int(self.rng.integers(0, self.n_actions))

    def greedy_policy(self) -> np.ndarray:
        return self.rng.integers(0, self.n_actions, size=self.n_states, dtype=np.int64)


# ==============================================================================
# 3. DEEP Q-NETWORK (REPLAY BUFFER, TARGET NETWORK, OPTIONAL DOUBLE DQN)
# ==============================================================================

class ReplayBuffer:
    """[MY IMPLEMENTATION] Circular NumPy experience replay buffer."""

    def __init__(self, capacity: int = 2000, seed: int = 42) -> None:
        self.capacity = max(1, int(capacity))
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros(self.capacity, dtype=np.int64)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros(self.capacity, dtype=np.int64)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s: int, a: int, r: float, ns: int, done: bool) -> None:
        self.states[self.ptr] = int(s)
        self.actions[self.ptr] = int(a)
        self.rewards[self.ptr] = float(r)
        self.next_states[self.ptr] = int(ns)
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


class QNetwork(nn.Module):
    """[MY IMPLEMENTATION] Compact 3-layer MLP mapping one-hot state -> Q(s, a)."""

    def __init__(self, n_states: int = 64, hidden_dim: int = 64, n_actions: int = 4) -> None:
        super().__init__()
        # [LIBRARY] nn.Linear, nn.ReLU
        self.fc1 = nn.Linear(n_states, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


class DQNAgent:
    """
    [MY IMPLEMENTATION]
    Deep Q-Network with experience replay, target network (hard or Polyak soft update),
    optional Double DQN targets, and ablations (`use_replay`, `use_target`).
    """

    def __init__(
        self,
        n_states: int = 64,
        n_actions: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 2000,
        batch_size: int = 32,
        target_update_freq: int = 100,
        tau_polyak: float = 1.0,
        double_dqn: bool = False,
        use_replay: bool = True,
        use_target: bool = True,
        train_every: int = 1,
        explorer: Optional[ExplorationPlugin] = None,
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
    ) -> None:
        self.name = "double_dqn" if double_dqn else "dqn"
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_freq = max(1, int(target_update_freq))
        self.tau_polyak = float(tau_polyak)
        self.double_dqn = bool(double_dqn)
        self.use_replay = bool(use_replay)
        self.use_target = bool(use_target)
        self.train_every = max(1, int(train_every))
        self.device = device

        torch.manual_seed(seed)
        self.q_net = QNetwork(self.n_states, hidden_dim=64, n_actions=self.n_actions).to(device)
        self.target_net = QNetwork(self.n_states, hidden_dim=64, n_actions=self.n_actions).to(device)
        self.sync_target_hard()
        self.target_net.eval()

        # [LIBRARY] torch.optim.Adam
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity=buffer_size, seed=seed)
        self.explorer = explorer or ExplorationPlugin("epsilon_greedy", n_states, n_actions, seed=seed)

        # Precompute identity matrix for instant O(1) one-hot lookup
        self._eye = torch.eye(self.n_states, dtype=torch.float32, device=device)
        self.update_steps = 0
        self.env_steps = 0

    def sync_target_hard(self) -> None:
        """[MY IMPLEMENTATION] Copy online weights directly to target network."""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def soft_update_target(self, tau: Optional[float] = None) -> None:
        """[MY IMPLEMENTATION] Polyak averaging: target = tau*online + (1-tau)*target."""
        t = self.tau_polyak if tau is None else float(tau)
        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.q_net.parameters()):
                tp.data.mul_(1.0 - t).add_(op.data, alpha=t)

    @torch.no_grad()
    def _q_single(self, state: int) -> np.ndarray:
        self.q_net.eval()
        q = self.q_net(self._eye[int(state)].unsqueeze(0)).squeeze(0)
        return q.cpu().numpy()

    def act(self, state: int, eval_mode: bool = False) -> int:
        return self.explorer.select_action(int(state), self._q_single(state), eval_mode=eval_mode)

    def step_update(self, s: int, a: int, r: float, ns: int, done: bool, global_step: int = 0) -> float:
        """Push transition to replay buffer and perform gradient update if scheduled."""
        self.env_steps += 1
        if self.use_replay:
            self.buffer.push(s, a, r, ns, done)
            if self.buffer.size < self.batch_size or (self.env_steps % self.train_every != 0):
                return 0.0
            sb, ab, rb, nsb, db = self.buffer.sample(self.batch_size)
        else:
            # No replay buffer ablation: train immediately on single current transition
            sb = np.array([s], dtype=np.int64)
            ab = np.array([a], dtype=np.int64)
            rb = np.array([r], dtype=np.float32)
            nsb = np.array([ns], dtype=np.int64)
            db = np.array([1.0 if done else 0.0], dtype=np.float32)

        s_t = self._eye[torch.as_tensor(sb, dtype=torch.long, device=self.device)]
        ns_t = self._eye[torch.as_tensor(nsb, dtype=torch.long, device=self.device)]
        a_t = torch.as_tensor(ab, dtype=torch.long, device=self.device).unsqueeze(1)
        r_t = torch.as_tensor(rb, dtype=torch.float32, device=self.device)
        d_t = torch.as_tensor(db, dtype=torch.float32, device=self.device)

        self.q_net.train()
        q_pred = self.q_net(s_t).gather(1, a_t).squeeze(1)

        target_source = self.target_net if self.use_target else self.q_net
        with torch.no_grad():
            if self.double_dqn and self.use_target:
                best_next_a = self.q_net(ns_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(ns_t).gather(1, best_next_a).squeeze(1)
            else:
                next_q = target_source(ns_t).max(dim=1).values
            y_target = r_t + self.gamma * (1.0 - d_t) * next_q

        td_abs = float((y_target - q_pred.detach()).abs().mean().item())
        loss = F.smooth_l1_loss(q_pred, y_target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.update_steps += 1
        if self.use_target:
            if self.tau_polyak < 1.0:
                self.soft_update_target(self.tau_polyak)
            elif self.update_steps % self.target_update_freq == 0:
                self.sync_target_hard()

        self.explorer.observe_td_error(td_abs, global_step)
        return td_abs

    @torch.no_grad()
    def greedy_policy(self) -> np.ndarray:
        self.q_net.eval()
        return self.q_net(self._eye).argmax(dim=1).cpu().numpy().astype(np.int64)
