"""
env.py — Custom non-stationary GridWorld environment & Value Iteration oracle.

Course: Neural Processing & Systems (B.Tech)
Topic: Reinforcement Learning under Changing Environmental Conditions

All components here are [MY IMPLEMENTATION] using pure Python + NumPy (no RL library).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np


# Action mapping: 0=Up, 1=Right, 2=Down, 3=Left
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}
ACTION_ARROWS: Dict[int, str] = {0: "^", 1: ">", 2: "v", 3: "<"}


@dataclass
class ChangeEvent:
    """Single scheduled environmental shift occurring at `trigger_step`."""
    trigger_step: int
    description: str
    apply_fn: Callable[["GridWorld"], None]
    triggered: bool = False


class GridWorld:
    """
    [MY IMPLEMENTATION]
    Configurable 8x8 GridWorld supporting:
      - Start, goal, wall obstacles, trap cells, step cost, and stochastic slip
      - Scheduled SUDDEN and GRADUAL changes keyed by global environment steps
      - Exact transition distribution P(s', r, done | s, a) shared by `step()` and
        the exact Value Iteration oracle.
    """

    def __init__(
        self,
        n_rows: int = 8,
        n_cols: int = 8,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (7, 7),
        walls: Optional[Set[Tuple[int, int]]] = None,
        traps: Optional[Set[Tuple[int, int]]] = None,
        goal_reward: float = 10.0,
        trap_reward: float = -10.0,
        step_cost: float = -0.1,
        slip_prob: float = 0.0,
        max_steps_per_episode: int = 80,
        seed: int = 42,
    ) -> None:
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4

        self.start = tuple(start)
        self.goal = tuple(goal)
        self.walls: Set[Tuple[int, int]] = set(walls) if walls is not None else set()
        self.traps: Set[Tuple[int, int]] = set(traps) if traps is not None else set()

        self.goal_reward = float(goal_reward)
        self.trap_reward = float(trap_reward)
        self.step_cost = float(step_cost)
        self.slip_prob = float(slip_prob)
        self.max_steps_per_episode = int(max_steps_per_episode)

        self.rng = np.random.default_rng(seed)
        self.schedule: List[ChangeEvent] = []
        self.global_step = 0
        self.episode_steps = 0
        self.pos = self.start

    def coord_to_state(self, pos: Tuple[int, int]) -> int:
        return pos[0] * self.n_cols + pos[1]

    def state_to_coord(self, state: int) -> Tuple[int, int]:
        return divmod(int(state), self.n_cols)

    def state_to_onehot(self, state: int) -> np.ndarray:
        """Return float32 one-hot vector of length `n_states` for MLP/DQN input."""
        vec = np.zeros(self.n_states, dtype=np.float32)
        vec[int(state)] = 1.0
        return vec

    def set_schedule(self, events: List[ChangeEvent]) -> None:
        """Attach sorted list of non-stationary ChangeEvents."""
        self.schedule = sorted(events, key=lambda e: e.trigger_step)

    def check_schedule(self) -> List[str]:
        """Apply any scheduled change whose `trigger_step <= global_step`."""
        fired: List[str] = []
        for ev in self.schedule:
            if not ev.triggered and self.global_step >= ev.trigger_step:
                ev.apply_fn(self)
                ev.triggered = True
                fired.append(ev.description)
        return fired

    def reset(self) -> int:
        """Reset agent position to `self.start` for a new episode."""
        self.pos = self.start
        self.episode_steps = 0
        return self.coord_to_state(self.pos)

    def _move_single(self, pos: Tuple[int, int], action: int) -> Tuple[Tuple[int, int], float, bool]:
        """Deterministic outcome of executing concrete direction `action` from `pos`."""
        if pos == self.goal:
            return pos, 0.0, True
        dr, dc = ACTION_DELTAS[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if (
            nr < 0 or nr >= self.n_rows or nc < 0 or nc >= self.n_cols
            or (nr, nc) in self.walls
        ):
            nxt = pos  # Bump off boundary or wall -> stay in place
        else:
            nxt = (nr, nc)

        if nxt == self.goal:
            return nxt, self.goal_reward, True
        if nxt in self.traps:
            # Trap incurs penalty and terminates the episode cleanly
            return nxt, self.trap_reward, True
        return nxt, self.step_cost, False

    def get_transition_outcomes(self, state: int, action: int) -> List[Tuple[float, int, float, bool]]:
        """
        [MY IMPLEMENTATION]
        Exact MDP transition list [(prob, next_state, reward, done), ...] for (state, action).
        Used by BOTH `step()` and the Value Iteration oracle so DP matches simulation exactly.
        """
        pos = self.state_to_coord(state)
        if pos in self.walls:
            return [(1.0, state, 0.0, False)]

        if self.slip_prob <= 0.0:
            nxt, rew, done = self._move_single(pos, action)
            return [(1.0, self.coord_to_state(nxt), rew, done)]

        # Stochastic transitions: intended with 1-slip, perpendicular left/right with slip/2
        perp_left = (action - 1) % 4
        perp_right = (action + 1) % 4
        outcomes: Dict[Tuple[int, float, bool], float] = {}
        for act, p in [
            (action, 1.0 - self.slip_prob),
            (perp_left, 0.5 * self.slip_prob),
            (perp_right, 0.5 * self.slip_prob),
        ]:
            nxt, rew, done = self._move_single(pos, act)
            key = (self.coord_to_state(nxt), rew, done)
            outcomes[key] = outcomes.get(key, 0.0) + p
        return [(p, ns, rw, dn) for (ns, rw, dn), p in outcomes.items()]

    def step(self, action: int) -> Tuple[int, float, bool, Dict[str, Any]]:
        """
        Advance environment by 1 step, increment `global_step`, apply any scheduled
        environmental changes, and return `(next_state, reward, done, info)`.
        """
        s = self.coord_to_state(self.pos)
        outcomes = self.get_transition_outcomes(s, int(action))
        if len(outcomes) == 1:
            _, next_s, reward, reached_terminal = outcomes[0]
        else:
            probs = [o[0] for o in outcomes]
            idx = int(self.rng.choice(len(outcomes), p=probs))
            _, next_s, reward, reached_terminal = outcomes[idx]

        self.pos = self.state_to_coord(next_s)
        self.episode_steps += 1
        self.global_step += 1

        timeout = (not reached_terminal) and (self.episode_steps >= self.max_steps_per_episode)
        done = reached_terminal or timeout
        fired = self.check_schedule()

        return next_s, float(reward), bool(done), {
            "reached_goal": (self.pos == self.goal),
            "hit_trap": (self.pos in self.traps),
            "timeout": timeout,
            "changes_fired": fired,
        }

    def snapshot(self) -> Dict[str, Any]:
        """Save a lightweight snapshot of static layout parameters (for cloning/forgetting checks)."""
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "start": self.start,
            "goal": self.goal,
            "walls": set(self.walls),
            "traps": set(self.traps),
            "goal_reward": self.goal_reward,
            "trap_reward": self.trap_reward,
            "step_cost": self.step_cost,
            "slip_prob": self.slip_prob,
            "max_steps_per_episode": self.max_steps_per_episode,
        }

    @classmethod
    def from_snapshot(cls, snap: Dict[str, Any], seed: int = 42) -> "GridWorld":
        return cls(**snap, seed=seed)


# ==============================================================================
# EXACT DYNAMIC PROGRAMMING / VALUE ITERATION ORACLE
# ==============================================================================

def solve_value_iteration(
    env: GridWorld,
    gamma: float = 0.99,
    tol: float = 1e-8,
    max_iters: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [MY IMPLEMENTATION]
    Exact Value Iteration on the CURRENT `env` snapshot:
        V(s) <- max_a sum_{s',r} P(s',r | s,a) * [r + gamma * (1 - done) * V(s')]

    Returns
    -------
    V      : (n_states,) optimal discounted value function
    policy : (n_states,) optimal deterministic greedy action per state
    Q      : (n_states, n_actions) optimal Q-values
    """
    n_s, n_a = env.n_states, env.n_actions
    V = np.zeros(n_s, dtype=np.float64)
    Q = np.zeros((n_s, n_a), dtype=np.float64)

    for _ in range(max_iters):
        delta = 0.0
        V_new = np.zeros_like(V)
        for s in range(n_s):
            pos = env.state_to_coord(s)
            if pos in env.walls or pos == env.goal or pos in env.traps:
                continue
            best_q = -1e18
            for a in range(n_a):
                q_sa = 0.0
                for p, ns, rew, done in env.get_transition_outcomes(s, a):
                    q_sa += p * (rew + (0.0 if done else gamma * V[ns]))
                Q[s, a] = q_sa
                if q_sa > best_q:
                    best_q = q_sa
            V_new[s] = best_q
            delta = max(delta, abs(best_q - V[s]))
        V = V_new
        if delta < tol:
            break

    policy = np.argmax(Q, axis=1).astype(np.int64)
    return V, policy, Q


def exact_expected_return(env: GridWorld, policy: np.ndarray) -> float:
    """
    [MY IMPLEMENTATION]
    Compute EXACT finite-horizon (T = max_steps_per_episode) expected UNDISCOUNTED
    episode return from `env.start` under fixed policy `policy` (zero Monte Carlo variance).
    Matches greedy evaluation return directly so optimal policy regret equals 0.
    """
    n_s = env.n_states
    H = env.max_steps_per_episode
    # Backward DP: J_t(s) = expected remaining undiscounted reward with t steps left
    J = np.zeros(n_s, dtype=np.float64)
    for _ in range(H):
        J_next = np.zeros(n_s, dtype=np.float64)
        for s in range(n_s):
            pos = env.state_to_coord(s)
            if pos in env.walls or pos == env.goal or pos in env.traps:
                continue
            a = int(policy[s])
            val = 0.0
            for p, ns, rew, done in env.get_transition_outcomes(s, a):
                val += p * (rew + (0.0 if done else J[ns]))
            J_next[s] = val
        J = J_next
    return float(J[env.coord_to_state(env.start)])


def exact_finite_horizon_optimal_return(
    env: GridWorld, horizon: Optional[int] = None
) -> Tuple[float, np.ndarray]:
    """
    [MY IMPLEMENTATION]
    Exact finite-horizon (H = max_steps_per_episode, undiscounted gamma = 1.0)
    backward dynamic programming OPTIMAL return J*_0(start) and t=0 optimal policy:
        J_{t+1}(s) = max_a sum_{s',r} P(s',r | s,a) * [r + (1 - done) * J_t(s')]
    Used to verify whether the discounted Value Iteration stationary policy attains
    the exact finite-horizon undiscounted optimum on every scenario.
    """
    n_s, n_a = env.n_states, env.n_actions
    H = int(env.max_steps_per_episode if horizon is None else horizon)
    J = np.zeros(n_s, dtype=np.float64)
    pi_t0 = np.zeros(n_s, dtype=np.int64)
    for _ in range(H):
        J_next = np.zeros(n_s, dtype=np.float64)
        for s in range(n_s):
            pos = env.state_to_coord(s)
            if pos in env.walls or pos == env.goal or pos in env.traps:
                continue
            best_val = -1e18
            best_a = 0
            for a in range(n_a):
                val = 0.0
                for p, ns, rew, done in env.get_transition_outcomes(s, a):
                    val += p * (rew + (0.0 if done else J[ns]))
                if val > best_val + 1e-12:
                    best_val = val
                    best_a = a
            J_next[s] = best_val
            pi_t0[s] = best_a
        J = J_next
    return float(J[env.coord_to_state(env.start)]), pi_t0


# ==============================================================================
# SCENARIO & CHANGE-SCHEDULE FACTORY
# ==============================================================================

def _base_walls() -> Set[Tuple[int, int]]:
    """Standard 8x8 layout with partial interior barriers leaving two corridors."""
    return {(2, 3), (3, 3), (4, 3)}


def _base_traps() -> Set[Tuple[int, int]]:
    return {(2, 6), (6, 1), (4, 6)}


def build_scenario_env(
    scenario: str,
    total_steps: int,
    seed: int = 42,
    change_step: Optional[int] = None,
    slip_override: Optional[float] = None,
    target_goal_override: Optional[Tuple[int, int]] = None,
    step_cost_override: Optional[float] = None,
) -> Tuple[GridWorld, List[int]]:
    """
    [MY IMPLEMENTATION]
    Construct an 8x8 GridWorld with a specified non-stationary change schedule.
    Returns `(env, change_steps_list)`.
    """
    t_ch = total_steps // 2 if change_step is None else int(change_step)
    walls = _base_walls()
    traps = _base_traps()
    start = (1, 1)
    goal = (5, 5)
    slip = 0.0 if slip_override is None else float(slip_override)
    events: List[ChangeEvent] = []
    change_points: List[int] = [t_ch]

    if scenario == "sudden_goal_move":
        new_goal = (1, 6) if target_goal_override is None else tuple(target_goal_override)
        traps.discard(new_goal)
        traps.add((4, 5))  # Guard near old goal path
        def _move_goal(e: GridWorld) -> None:
            e.goal = new_goal
            e.traps.discard(new_goal)
        events.append(ChangeEvent(t_ch, f"sudden_goal_move->{new_goal}", _move_goal))

    elif scenario == "wall_opens":
        # Initially a central wall seals column 3 except top gate (0,3); at t_ch the top
        # gate closes while central gate (3,3)-(4,3) opens, forcing true policy adaptation!
        walls = {(r, 3) for r in range(1, 8)}
        def _open_gate(e: GridWorld) -> None:
            e.walls.discard((3, 3))
            e.walls.discard((4, 3))
            e.walls.add((0, 3))
        events.append(ChangeEvent(t_ch, "wall_opens_gate@(3,3),(4,3)", _open_gate))

    elif scenario == "reward_swap":
        # Old goal (5,5) turns into a -10 trap while former hazard cell (2,6) becomes +12 goal!
        def _swap_rewards(e: GridWorld) -> None:
            old_g = e.goal
            e.traps.discard((2, 6))
            e.goal = (2, 6)
            e.traps.add(old_g)
            e.goal_reward = 12.0
            e.step_cost = -0.08
        events.append(ChangeEvent(t_ch, "reward_swap_goal(5,5)<->(2,6)", _swap_rewards))

    elif scenario == "gradual_drift":
        # Goal slides gradually over 4 shifts around t_ch while a trap zone grows
        start_g = t_ch - max(200, total_steps // 10)
        step_inc = max(100, total_steps // 20)
        drift_goals = [(4, 6), (3, 6), (2, 6), (1, 6)]
        drift_traps = [(4, 4), (3, 4), (2, 4), (1, 4)]
        change_points = [start_g + i * step_inc for i in range(len(drift_goals))]
        for idx, (dg, dt) in enumerate(zip(drift_goals, drift_traps)):
            t_ev = change_points[idx]
            def _drift_step(e: GridWorld, _g=dg, _t=dt) -> None:
                e.traps.discard(_g)
                e.goal = _g
                if _t != e.start and _t != e.goal:
                    e.traps.add(_t)
            events.append(ChangeEvent(t_ev, f"gradual_drift_stage{idx+1}->{dg}", _drift_step))

    elif scenario == "stochastic_slip":
        # Begins deterministic; at t_ch transitions become stochastic (slip=0.25) AND
        # goal shifts to (1, 5) near traps so cliff-hugging policies incur high slip penalty
        if slip_override is None:
            slip = 0.0
        traps = {(0, 4), (2, 5), (3, 4), (6, 6)}
        def _slip_and_shift(e: GridWorld) -> None:
            e.slip_prob = 0.25 if slip_override is None else float(slip_override)
            e.goal = (1, 5)
        events.append(ChangeEvent(t_ch, "stochastic_slip_0.25+goal(1,5)", _slip_and_shift))

    elif scenario == "tuning_layout":
        # Separate tuning layout (distinct walls & goal target (6, 0)) so evaluation is zero-leakage
        walls = {(1, 2), (2, 2), (5, 4)}
        traps = {(3, 5), (6, 2)}
        def _tune_shift(e: GridWorld) -> None:
            e.goal = (6, 0)
        events.append(ChangeEvent(t_ch, "tuning_goal_move->(6,0)", _tune_shift))

    elif scenario == "tuning_layout_2":
        # Second independent tuning layout (horizontal barriers, upper-right shift (0, 6))
        walls = {(2, 1), (2, 2), (4, 4), (4, 5)}
        traps = {(1, 4), (6, 3)}
        def _tune2(e: GridWorld) -> None:
            e.goal = (0, 6)
            e.traps.discard((0, 6))
        events.append(ChangeEvent(t_ch, "tuning2_goal_move->(0,6)", _tune2))

    elif scenario == "tuning_layout_3":
        # Third independent tuning layout (right corridor shift (6, 6))
        walls = {(1, 4), (2, 4), (3, 4), (5, 2)}
        traps = {(4, 2), (2, 6)}
        def _tune3(e: GridWorld) -> None:
            e.goal = (6, 6)
            e.traps.discard((6, 6))
        events.append(ChangeEvent(t_ch, "tuning3_goal_move->(6,6)", _tune3))

    elif scenario == "unseen_maze_1":
        walls = {(2, 2), (2, 3), (4, 4), (5, 4)}
        traps = {(2, 6), (5, 1)}
        goal = (6, 5)
        def _u1(e: GridWorld) -> None:
            e.goal = (1, 5)
        events.append(ChangeEvent(t_ch, "unseen1_goal->(1,5)", _u1))

    elif scenario == "unseen_maze_2":
        walls = {(r, 3) for r in range(8)} - {(6, 3)}
        traps = {(3, 6), (4, 1)}
        goal = (5, 6)
        def _u2(e: GridWorld) -> None:
            e.walls.discard((2, 3))
            e.walls.add((6, 3))
            e.goal = (0, 5)
        events.append(ChangeEvent(t_ch, "unseen2_gate+goal(0,5)", _u2))

    elif scenario == "two_changes":
        # First shift at t1 (35% of steps), second shift at t2 (68% of steps)
        t1 = max(200, int(0.35 * total_steps))
        t2 = max(t1 + 200, int(0.68 * total_steps))
        change_points = [t1, t2]
        def _c1(e: GridWorld) -> None:
            e.goal = (1, 6)
            e.traps.discard((1, 6))
        def _c2(e: GridWorld) -> None:
            e.goal = (6, 1)
            e.traps.discard((6, 1))
            e.traps.add((2, 6))
        events.append(ChangeEvent(t1, "two_changes_1->(1,6)", _c1))
        events.append(ChangeEvent(t2, "two_changes_2->(6,1)", _c2))

    else:
        raise ValueError(f"Unknown GridWorld scenario: {scenario!r}")

    base_cost = -0.05 if step_cost_override is None else float(step_cost_override)
    env = GridWorld(
        n_rows=8, n_cols=8, start=start, goal=goal,
        walls=walls, traps=traps, goal_reward=10.0, trap_reward=-10.0,
        step_cost=base_cost, slip_prob=slip, max_steps_per_episode=50, seed=seed,
    )
    env.set_schedule(events)
    return env, change_points
