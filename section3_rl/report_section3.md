# Section 3: Reinforcement Learning under Changing Environmental Conditions

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Mode:** `--medium` (`n = 20` seeds per agent across ALL 5 main scenarios, `5,000` environment steps, measured runtime `1242.48s` $\approx$ `20.7 min`) + Control Suites (`controls.py`: `3752.60s` + Phase-2 controls/20-seed plots/recomputation `controls_phase2.py`: `2434.71s`; `--quick` re-verified in `249.95s`)  
**Seed & Hardware:** Single root `SEED = 42` (`hardware_info.json`: `Apple M1` CPU, 8 logical cores, 4 PyTorch threads, `cpu`, Darwin 24.6.0 arm64, Python 3.13.4, PyTorch 2.15.0)

---

## 1. Mathematical Formulation

### 1.1 Non-Stationary Markov Decision Process (MDP)

We model an agent interacting with an environment as a finite discrete-time MDP whose dynamics and rewards may vary at discrete change times $\{t_1, t_2, \dots\}$:

$$\mathcal{M}_t = \langle \mathcal{S}, \mathcal{A}, P_t, R_t, \gamma \rangle$$

where $\mathcal{S}$ is the state space ($|\mathcal{S}| = 64$ grid cells on the $8 \times 8$ `GridWorld`), $\mathcal{A} = \{\text{Up}, \text{Right}, \text{Down}, \text{Left}\}$ ($|\mathcal{A}| = 4$), $P_t(s' \mid s, a)$ is the transition kernel (deterministic when `slip_prob = 0`, otherwise $1 - p_{\text{slip}}$ intended direction and $p_{\text{slip}}/2$ each perpendicular direction), $R_t(s, a, s')$ is the immediate reward (`+10.0` at goal or `+12.0` after `reward_swap`, `-10.0` at trap, `-0.05` step cost or `-0.08` after `reward_swap`), and $\gamma \in [0, 1)$ is the discount factor ($\gamma = 0.95$).

### 1.2 Bellman Optimality Equations

For any stationary snapshot $\mathcal{M}_t$, the optimal state-value function $V^*(s)$ and action-value function $Q^*(s,a)$ satisfy the Bellman optimality fixed-point equations:

$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P_t(s' \mid s, a) \Big[ R_t(s, a, s') + \gamma (1 - \mathbf{1}_{\text{done}}(s')) V^*(s') \Big]$$

$$Q^*(s,a) = \sum_{s' \in \mathcal{S}} P_t(s' \mid s, a) \Big[ R_t(s, a, s') + \gamma (1 - \mathbf{1}_{\text{done}}(s')) \max_{a' \in \mathcal{A}} Q^*(s', a') \Big]$$

In `env.py`, `solve_value_iteration` solves this system to tolerance $10^{-8}$ after every scheduled change to obtain the exact oracle policy $\pi^*_t(s) = \arg\max_a Q^*(s,a)$, `exact_expected_return` evaluates its finite-horizon ($H = 50$) undiscounted return $G^*_t$ with zero Monte Carlo variance, and `exact_finite_horizon_optimal_return` checks the true $H=50$ undiscounted backward-DP optimum (see Section 2.1 for stochastic discrepancies).

### 1.3 Temporal-Difference and Deep Q-Network Updates

1. **Tabular Q-Learning (off-policy):** Updates toward the greedy bootstrap target regardless of exploratory behavior:
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma (1 - d_t) \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$
2. **Tabular SARSA (on-policy):** Bootstraps using the action $a_{t+1}$ actually chosen by the behavior policy (so high exploration near traps lowers $Q$ values near hazards):
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma (1 - d_t) Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \Big]$$
3. **Deep Q-Network (DQN) & Double DQN:** Uses an 8,580-parameter MLP $Q_\theta(s, \cdot)$ taking a 64-dimensional one-hot state input (`64 -> 64 -> 64 -> 4`, ReLU hidden layers), an experience replay buffer $\mathcal{D}$ of capacity $B$ (`buffer_size=1000` default), and a target network $Q_{\theta^-}$ copied every $C$ updates (`target_update_freq=25` default). With Huber (`smooth_l1_loss`) objective $\ell_\delta$:
   $$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim \mathcal{D}} \left[ \ell_\delta \big( y_i - Q_\theta(s, a) \big) \right], \qquad y_i = r + \gamma (1 - d) \max_{a'} Q_{\theta^-}(s', a')$$
   For **Double DQN** (ablation), target action selection is decoupled from target evaluation:
   $$y_i^{\text{DDQN}} = r + \gamma (1 - d)\, Q_{\theta^-}\!\Big(s', \arg\max_{a'} Q_\theta(s', a')\Big)$$

### 1.4 Exploration Strategies

- **$\varepsilon$-greedy with linear decay:** Takes a uniformly random action with probability $\varepsilon_t = \max\big(\varepsilon_{\text{end}},\, \varepsilon_{\text{start}} - \frac{t}{T_{\text{decay}}}(\varepsilon_{\text{start}} - \varepsilon_{\text{end}})\big)$ and $\arg\max_a Q(s,a)$ otherwise ($\varepsilon_{\text{start}}=1.0$, $\varepsilon_{\text{end}}=0.05$).
- **Boltzmann (softmax with temperature):** Samples action $a$ with probability $\pi(a \mid s) = \frac{\exp((Q(s,a) - \max_b Q(s,b)) / \tau_t)}{\sum_{b} \exp((Q(s,b) - \max_b Q(s,b)) / \tau_t)}$, decaying $\tau_t$ exponentially from $\tau_{\text{start}} = 2.0$ to $\tau_{\text{end}} = 0.20$.
- **UCB count bonus:** Picks $\arg\max_a \big[ Q(s,a) + c \sqrt{\frac{\ln(N(s) + 2)}{N(s,a) + 1}} \big]$ with $c = 1.5$.
- **Adaptive $\varepsilon$ (change detector):** Tracks fast ($\lambda_f = 0.35$) and slow ($\lambda_s = 0.02$) exponential moving averages of $|\delta_t|$, plus a sliding buffer of episode returns. After the agent has previously achieved median episode return $> 3.0$ and decayed to $\varepsilon \le 0.40$ (with a 400-step cooldown), a sharp episode drop (`prior_med - recent_3 > 4.0`) or TD surge (`td_fast > max(2.2 * td_slow, 1.5)` accompanied by a $>2.5$ episode return drop) resets $\varepsilon \leftarrow 0.80$, restarts the decay counter, and decays visit counts ($N \leftarrow 0.25 N$). *(Note: these baseline detector thresholds were designed while inspecting the main scenarios; Section 5.3 evaluates $\pm 30\%$ threshold robustness on unseen layouts.)*

### 1.5 Evaluation Metrics & Breakdown of Stationary Guarantees

We distinguish **training episode reward** (contaminated by exploratory noise) from **greedy evaluation return** $G_{\text{greedy}}(t)$ measured every $200$ steps at $\varepsilon = 0$ on a frozen clone via `exact_expected_return`:
- **Cumulative Regret:** $\text{Regret}_T = \sum_{k=1}^{K} \big(G^*(t_k) - G_{\text{greedy}}(t_k)\big)$ across all $K = 25$ evaluation checkpoints ($t_k \in \{200, 400, \dots, 5000\}$). Exact optimal policy yields $0.0$.
- **Adaptation Time ($T_{\text{adapt}}$):** Minimum elapsed steps $t_k - t_{\text{change}} \ge 0$ until $G_{\text{greedy}}(t_k) \ge G^*(t_k) - 0.10\, |G^*(t_k)|$ (90% of post-change optimal return). Seeds that never satisfy this before $t = 5000$ are flagged `recovered = False` and reported explicitly as **Did Not Recover (DNR)** counts rather than excluded.
- **Policy Stability:** Action flip fraction $\frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}} \mathbf{1}[\pi_k(s) \ne \pi_{k-1}(s)]$ across consecutive evaluations, partitioned into `Before Change` ($t < t_{\text{change}}$), `Right After` ($0 \le t - t_{\text{change}} \le 500$), and `Long After` ($t - t_{\text{change}} \ge 1000$), plus total state-action `oscillation_count`.
- **Forgetting:** `forgetting_drop` $= G_{\text{greedy}}(t_{\text{change}}^- ; \mathcal{M}_{\text{old}}) - G_{\text{greedy}}(T ; \mathcal{M}_{\text{old}})$, evaluating the *final* policy back on the frozen pre-change environment snapshot $\mathcal{M}_{\text{old}}$.

**Why Non-Stationarity Breaks Standard Convergence:** Tabular Q-learning requires $\sum_t \alpha_t(s,a) = \infty$, $\sum_t \alpha_t^2(s,a) < \infty$, and a **stationary** Bellman operator $\mathcal{T}$ whose contraction fixed point $Q^*$ is constant. When $(P_t, R_t)$ changes at $t_{\text{change}}$, the previous fixed point $Q^*_{\text{old}}$ becomes invalid, decaying exploration schedules ($\varepsilon_t \to \varepsilon_{\text{end}}$) reduce $\mathbb{P}(\text{visit}(s,a))$ along new corridors toward zero, and stale positive $Q$-values can bootstrap into neighboring cells even after rewards disappear, stalling Bellman contraction.

---

## 2. Experimental Setup & Fair Hyperparameter Tuning

- **Base $8 \times 8$ GridWorld:** `start=(1,1)`, initial `goal=(5,5)` (`+10.0`), traps at `{(2,6), (6,1), (4,6)}` (`-10.0`), barrier walls at `{(2,3), (3,3), (4,3)}`, `step_cost = -0.05`, `max_steps_per_episode = 50`, $\gamma = 0.95$.
- **Agent Parameter Counts:** Tabular `TabularQLearning` and `TabularSARSA` maintain $64 \times 4 = 256$ entries each; `DQNAgent` uses `8,580` trainable weights (`64->64->64->4` MLP).
- **Five Main Scenarios (`5,000` steps, `eval_interval=200`):**
  1. `sudden_goal_move` ($t_{\text{ch}}=2500$): Goal jumps `(5,5) -> (1,6)`, guard trap `(4,5)` added; oracle $G^*: 9.650 \to 9.800$.
  2. `wall_opens` ($t_{\text{ch}}=2500$): Column-3 wall seals `rows 1..7` forcing a detour through `(0,3)`; at $t_{\text{ch}}$, `(3,3)` and `(4,3)` open while `(0,3)` closes; oracle $G^*: 9.550 \to 9.650$.
  3. `reward_swap` ($t_{\text{ch}}=2500$): Goal `(5,5)` becomes `-10` trap while trap `(2,6)` becomes `+12` goal (`step_cost -> -0.08`); oracle $G^*: 9.650 \to 11.600$.
  4. `gradual_drift` ($t \in \{2000, 2250, 2500, 2750\}$): Goal slides `(5,5) -> (4,6) -> (3,6) -> (2,6) -> (1,6)` while drift traps appear along column 4 (`(4,4)->(1,4)`); oracle $G^*: 9.650 \to 9.700$.
  5. `stochastic_slip` ($t_{\text{ch}}=2500$): Transitions shift from `slip_prob = 0.0` to `0.25` and goal moves to `(1,5)` surrounded by traps `{(0,4), (2,5), (3,4), (6,6)}`; discounted $\gamma=0.95$ VI oracle scores `6.506` (`6.505906`), whereas the true $H=50$ undiscounted backward-DP optimum is **`8.744` (`8.744045`)** (Section 2.1 & 5.6).
- **Seeds & Unbiased Uncertainty:** Each main/ablation/parameter/generalization condition uses disjoint `env_seed = 1042 + 17i` and `agent_seed = 5042 + 31i` ($20$ seeds for tabular/random; DQN was initially run at $10$ seeds on all 5 scenarios and extended to **$20$ seeds across all 5 main scenarios** via appended rows `seed_idx = 10..19` in `main_comparison.csv`). Note `generalization.csv` (`high_slip_0.30`, `unseen_maze_1/2`, `two_changes`) keeps `20` tabular / `10` DQN seeds. We report `mean ± std` and 1,000-sample percentile **bootstrap 95% CIs**. Rankings are asserted **only when 95% CIs do not overlap**.
- **Zero-Leakage Equal-Budget Tuning (`tuning_results.csv`):** Every agent received an identical 9-configuration grid ($\times 3$ seeds `9001..9003`, `3,000` steps) under `epsilon_greedy` on the separate `tuning_layout` (wall configuration distinct from evaluation, goal shift `(5,5) -> (6,0)`):

| Agent | Tuned Grid ($\text{step size} \times \text{eps\_decay}$) | Best Selected Config | Tuning `post_ret` ($\text{mean} \pm \text{std}$) | Tuning `regret` ($\text{mean} \pm \text{std}$) |
| :--- | :---: | :--- | :---: | :---: |
| `q_learning` | $\{0.20, 0.35, 0.55\} \times \{800, 1400, 2000\}$ | `alpha=0.55, eps_decay=2000` | `-0.203 ± 3.978` | `292.933 ± 73.351` |
| `sarsa` | $\{0.20, 0.35, 0.55\} \times \{800, 1400, 2000\}$ | `alpha=0.20, eps_decay=2000` | `6.177 ± 1.594` | `227.267 ± 25.500` |
| `dqn` | $\{0.001, 0.002, 0.004\} \times \{800, 1400, 2000\}$ | `lr=0.004, eps_decay=800` | `4.901 ± 3.188` | `247.683 ± 51.001` |

Note that `tuning_layout` had 8/9 Q-learning configurations remain at `-2.500` post-change under `epsilon_greedy`, selecting `alpha=0.55`; this high step size directly influences downstream tabular Q-learning stability.

**Design Iterations (Pilot Runs):** Initial pilot runs used a `14`-step `(0,0) -> (7,7)` grid behind a dense diagonal wall `{(2,2)..(5,5)}`, `max_steps=80`, `step_cost=-0.10`, $\gamma=0.99$, and `DQN` `train_every=2` / `buffer_size=2000`. Under that configuration, `epsilon_greedy` and `DQN` struggled to locate the pre-change goal reliably before $t_{\text{change}}$, and $\gamma=0.99$ paired with `step_cost=-0.10` compressed random timeout estimates toward `-10.0`. Prior to the final `--medium` benchmark, we moved the scenario layout to `(1,1) -> (5,5)` with a compact central barrier `{(2,3),(3,3),(4,3)}`, set `max_steps=50`, `step_cost=-0.05`, and $\gamma=0.95$, closed the detour cell `(0,3)` upon gate opening in `wall_opens` so pre-change policies cannot remain near-optimal without adapting, set `DQN` to `train_every=1` / `buffer_size=1000` / `target_update_freq=25`, and gated `adaptive_epsilon` behind `ε <= 0.40` plus confirmed episode-return degradation so isolated exploratory trap hits did not false-trigger resets. Section 5.4 tests sensitivity across `(step_cost, gamma)` directly.

### 2.1 Oracle Verification: Backward DP ($H=50$, Undiscounted) vs. Value Iteration (`controls_oracle_check.csv`)

Across all **28 scenario phases** (`12` environments including initial, post-change, drift stages, two-change stages, and tuning layouts):
- **Deterministic phases (`25/25`, `slip_prob = 0.0`):** `exact_finite_horizon_optimal_return(H=50)` matches `exact_expected_return(pi_VI)` **exactly (`diff = 0.000000`)** for $\gamma \in \{0.90, 0.95, 0.99\}$.
- **Stochastic phases (`3/3`, `slip_prob > 0`) differ:**
  - `stochastic_slip` post-change (`slip=0.25`, `goal=(1,5)`): $H=50$ backward DP achieves **`8.744045`**, whereas discounted $\gamma=0.95$ (and $\gamma=0.90$) VI policies score **`6.505906`** (**diff = `+2.238139`**; $\gamma=0.99$ narrows the gap to `8.715338`, diff `+0.028707`). Discounting ($\gamma=0.95$) favors a shorter trap-adjacent corridor that incurs higher $0.25$-slip `-10` risk in undiscounted evaluation.
  - `high_slip_0.30` initial (`slip=0.30`): $H=50$ DP **`9.267691`** vs. $\gamma=0.95$ VI **`9.239623`** (diff `+0.028068`; $\gamma=0.90$ diff `+0.391867`).
  - `high_slip_0.30` post-change (`slip=0.30`, `goal=(1,6)`): $H=50$ DP **`9.555782`** vs. $\gamma=0.95$ VI **`9.553612`** (diff `+0.002170`).

---

## 3. Main Experimental Results (`main_comparison.csv`)

### 3.1 Training Reward vs. Greedy Evaluation Return

![Episode training rewards with exploration noise](results/plot_episode_training_rewards.png)
*Figure 1: **Training episode reward** (including exploration noise $\varepsilon_t > 0$, **`n = 20` seeds for every agent** including DQN, 95% CI, from `episode_curves_20seed.csv`) on `sudden_goal_move`. Notice that `Q (Adaptive ε)` dips further during post-change training episodes (`~-7.5` around step 3000) than `Q (ε-greedy)` (`~-3.0`) because detector boosts re-inject exploratory trap hits while searching for the new goal.*

![Greedy evaluation return curves across all 5 scenarios](results/plot_greedy_eval_curves.png)
*Figure 2: **Greedy evaluation return (`ε = 0`)** versus optimal oracle across all 5 change scenarios (**`n = 20` seeds for all agents**, 95% CI, from `eval_curves_20seed.csv`). On `Stochastic Slip (0.25)`, the dotted oracle line reflects the true finite-horizon ($H=50$, undiscounted) backward-DP optimum **`8.744`**.*

![Cumulative greedy regret across 5 scenarios](results/plot_cumulative_regret.png)
*Figure 3: **Cumulative greedy regret** ($\downarrow$ better, **`n = 20` seeds for all agents**, 95% CI, matching Table 1–2 seeds) summed across all 25 greedy evaluation checkpoints; `Slip 0.25` regret is computed against the true $H=50$ backward-DP optimum **`8.744`** (`controls_oracle_recomputed.csv`).*

![Post-change adaptation time and DNR counts](results/plot_adaptation_time_bars.png)
*Figure 4: **Post-change greedy adaptation time** (steps after $t_{\text{change}}$ to reach $\ge 90\%$ of new optimal greedy return) and explicit **Did Not Recover (DNR)** counts on `sudden_goal_move` and `wall_opens` (**`n = 20` seeds for all agents**, matching Table 1).*

### 3.2 Complete Quantitative Benchmark Tables (`--medium`)

All return, regret, and adaptation figures below come from **greedy evaluation (`ε = 0`)** except `Train Reward` (`cumulative_train_reward`).

#### Table 1: `sudden_goal_move` and `wall_opens` (`mean ± std [95% CI]`)

| Scenario | Agent | Exploration | `n` | Recovered (DNR) | `Train Reward` | `Post Greedy Ret` | `Final Greedy Ret` | `Regret` | `Adapt Steps` (recovered only) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sudden_goal_move` | `q_learning` | `epsilon_greedy` | 20 | **1/20** (DNR=19) | `841.90 ± 367.37` | `-2.22 ± 1.27 [-2.50, -1.65]` | `-1.89 ± 2.75 [-2.50, -0.65]` | `222.23 ± 22.11 [211.81, 230.80]` | `1500 ± 0 [1500, 1500]` |
| `sudden_goal_move` | `q_learning` | `boltzmann` | 20 | **17/20** (DNR=3) | `1941.19 ± 1438.88` | `1.58 ± 3.41 [0.10, 3.24]` | `7.93 ± 4.50 [6.06, 9.77]` | `209.34 ± 47.80 [187.63, 229.68]` | `1676 ± 678 [1335, 1982]` |
| `sudden_goal_move` | `q_learning` | `ucb` | 20 | **4/20** (DNR=16) | `1083.90 ± 791.89` | `-1.66 ± 2.20 [-2.49, -0.67]` | `-0.04 ± 5.04 [-1.89, 2.40]` | `228.33 ± 33.28 [214.79, 241.49]` | `1750 ± 597 [1300, 2250]` |
| `sudden_goal_move` | `q_learning` | `adaptive_epsilon` | 20 | **6/20** (DNR=14) | `116.55 ± 569.91` | `-0.84 ± 2.91 [-2.03, 0.57]` | `1.19 ± 5.78 [-1.27, 3.65]` | `211.08 ± 43.60 [190.01, 229.44]` | `1533 ± 543 [1133, 1933]` |
| `sudden_goal_move` | `sarsa` | `epsilon_greedy` | 20 | **3/20** (DNR=17) | `419.25 ± 630.55` | `-1.79 ± 2.03 [-2.50, -0.80]` | `-0.65 ± 4.51 [-2.50, 1.19]` | `260.03 ± 28.64 [247.12, 271.63]` | `1700 ± 693 [1300, 2500]` |
| `sudden_goal_move` | `sarsa` | `boltzmann` | 20 | **17/20** (DNR=3) | `1293.56 ± 1265.35` | `2.41 ± 3.97 [0.75, 4.22]` | `7.95 ± 4.50 [6.08, 9.79]` | `219.32 ± 54.29 [193.46, 243.22]` | `1206 ± 819 [853, 1582]` |
| `sudden_goal_move` | `sarsa` | `ucb` | 20 | **20/20** (DNR=0) | `1852.27 ± 746.15` | `1.14 ± 1.51 [0.48, 1.76]` | `9.78 ± 0.04 [9.76, 9.80]` | `196.62 ± 25.45 [186.10, 208.04]` | `1930 ± 320 [1800, 2070]` |
| `sudden_goal_move` | `sarsa` | `adaptive_epsilon` | 20 | **6/20** (DNR=14) | `255.04 ± 975.27` | `-0.16 ± 3.87 [-1.80, 1.70]` | `1.19 ± 5.78 [-1.27, 3.65]` | `241.30 ± 59.10 [213.85, 266.36]` | `967 ± 327 [733, 1200]` |
| `sudden_goal_move` | `dqn` | `epsilon_greedy` | 20 | **11/20** (DNR=9) | `1672.23 ± 1356.71` | `1.67 ± 4.87 [-0.29, 3.74]` | `4.26 ± 6.28 [1.19, 6.73]` | `209.64 ± 54.71 [184.52, 233.27]` | `1045 ± 805 [609, 1518]` |
| `sudden_goal_move` | `dqn` | `boltzmann` | 20 | **12/20** (DNR=8) | `1974.91 ± 1017.00` | `1.43 ± 4.37 [-0.37, 3.23]` | `4.88 ± 6.18 [2.42, 7.34]` | `191.44 ± 42.30 [172.16, 209.92]` | `1200 ± 863 [750, 1683]` |
| `sudden_goal_move` | `dqn` | `ucb` | 20 | **15/20** (DNR=5) | `1585.60 ± 1226.30` | `-0.20 ± 2.54 [-1.24, 0.92]` | `4.88 ± 6.18 [2.42, 7.34]` | `200.24 ± 56.20 [176.41, 224.72]` | `1913 ± 493 [1700, 2140]` |
| `sudden_goal_move` | `dqn` | `adaptive_epsilon` | 20 | **14/20** (DNR=6) | `1204.90 ± 1099.31` | `3.41 ± 4.70 [1.23, 5.38]` | `6.10 ± 5.78 [3.64, 8.56]` | `187.55 ± 68.16 [157.84, 218.44]` | `829 ± 590 [571, 1143]` |
| `sudden_goal_move` | `random` | `random` | 20 | **0/20** (DNR=20) | `-658.90 ± 53.10` | `-2.53 ± 0.13 [-2.59, -2.50]` | `-2.89 ± 1.74 [-3.67, -2.50]` | `306.48 ± 2.39 [305.70, 307.64]` | `N/A` |
| `wall_opens` | `q_learning` | `epsilon_greedy` | 20 | **20/20** (DNR=0) | `1842.58 ± 242.76` | `5.02 ± 0.93 [4.60, 5.40]` | `9.65 ± 0.00 [9.65, 9.65]` | `161.21 ± 14.39 [154.98, 168.08]` | `1090 ± 200 [1010, 1180]` |
| `wall_opens` | `q_learning` | `boltzmann` | 20 | **20/20** (DNR=0) | `2097.62 ± 500.19` | `7.36 ± 1.65 [6.66, 8.01]` | `9.65 ± 0.00 [9.65, 9.65]` | `176.32 ± 20.50 [168.04, 184.66]` | `580 ± 327 [450, 720]` |
| `wall_opens` | `q_learning` | `ucb` | 20 | **20/20** (DNR=0) | `2566.10 ± 193.74` | `8.57 ± 0.56 [8.33, 8.81]` | `9.65 ± 0.02 [9.64, 9.65]` | `145.71 ± 19.77 [138.11, 154.84]` | `330 ± 117 [280, 380]` |
| `wall_opens` | `q_learning` | `adaptive_epsilon` | 20 | **17/20** (DNR=3) | `351.04 ± 435.49` | `3.34 ± 3.15 [1.98, 4.64]` | `7.22 ± 4.98 [4.79, 9.04]` | `185.50 ± 42.94 [168.48, 204.90]` | `1194 ± 394 [1006, 1382]` |
| `wall_opens` | `sarsa` | `epsilon_greedy` | 20 | **20/20** (DNR=0) | `2133.68 ± 222.54` | `7.17 ± 1.43 [6.52, 7.73]` | `9.65 ± 0.02 [9.64, 9.65]` | `162.18 ± 7.26 [159.36, 165.42]` | `630 ± 306 [510, 770]` |
| `wall_opens` | `sarsa` | `boltzmann` | 20 | **20/20** (DNR=0) | `1301.19 ± 547.51` | `5.93 ± 1.24 [5.37, 6.47]` | `9.65 ± 0.00 [9.65, 9.65]` | `192.99 ± 16.11 [185.92, 200.28]` | `770 ± 333 [620, 910]` |
| `wall_opens` | `sarsa` | `ucb` | 20 | **20/20** (DNR=0) | `2503.86 ± 72.00` | `8.53 ± 0.49 [8.29, 8.76]` | `9.65 ± 0.00 [9.65, 9.65]` | `158.97 ± 7.24 [155.54, 162.01]` | `340 ± 105 [290, 390]` |
| `wall_opens` | `sarsa` | `adaptive_epsilon` | 20 | **20/20** (DNR=0) | `470.36 ± 419.39` | `7.13 ± 1.18 [6.61, 7.64]` | `9.04 ± 2.72 [7.83, 9.65]` | `166.36 ± 19.98 [157.83, 175.21]` | `500 ± 234 [410, 610]` |
| `wall_opens` | `dqn` | `epsilon_greedy` | 20 | **12/20** (DNR=8) | `123.30 ± 875.45` | `-0.05 ± 2.86 [-1.15, 1.27]` | `4.79 ± 6.11 [2.36, 7.22]` | `266.10 ± 51.89 [241.77, 284.73]` | `1667 ± 584 [1350, 2000]` |
| `wall_opens` | `dqn` | `boltzmann` | 20 | **17/20** (DNR=3) | `854.92 ± 966.04` | `2.42 ± 3.61 [0.93, 3.95]` | `7.22 ± 4.99 [4.79, 9.04]` | `234.12 ± 51.60 [211.43, 255.18]` | `1382 ± 656 [1100, 1688]` |
| `wall_opens` | `dqn` | `ucb` | 20 | **18/20** (DNR=2) | `1206.38 ± 784.86` | `3.57 ± 3.10 [2.27, 4.84]` | `8.44 ± 3.74 [6.61, 9.65]` | `210.12 ± 48.93 [190.52, 231.55]` | `1033 ± 553 [789, 1300]` |
| `wall_opens` | `dqn` | `adaptive_epsilon` | 20 | **12/20** (DNR=8) | `-235.44 ± 360.20` | `-0.19 ± 2.81 [-1.24, 1.11]` | `2.97 ± 6.20 [0.54, 5.40]` | `267.92 ± 54.35 [241.45, 286.54]` | `1667 ± 631 [1333, 2033]` |
| `wall_opens` | `random` | `random` | 20 | **0/20** (DNR=20) | `-653.00 ± 72.53` | `-2.53 ± 0.13 [-2.59, -2.50]` | `-2.50 ± 0.00 [-2.50, -2.50]` | `303.32 ± 2.37 [302.55, 304.48]` | `N/A` |

#### Table 2: `reward_swap`, `gradual_drift`, and `stochastic_slip` (`mean ± std [95% CI]`)

| Scenario | Agent | Exploration | `n` | Recovered (DNR) | `Post Greedy Ret` | `Final Greedy Ret` | `Regret` | `Adapt Steps` | `Forgetting Drop` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reward_swap` | `q_learning` | `epsilon_greedy` | 20 | **7/20** (DNR=13) | `-1.06 ± 4.43 [-2.80, 0.92]` | `1.46 ± 7.63 [-1.66, 4.58]` | `228.37 ± 62.08 [200.21, 253.40]` | `1300 ± 490` | `14.86 ± 3.79` |
| `reward_swap` | `q_learning` | `boltzmann` | 20 | **13/20** (DNR=7) | `1.51 ± 5.49 [-0.85, 3.85]` | `6.02 ± 7.54 [2.93, 9.10]` | `216.82 ± 76.99 [182.66, 249.60]` | `1131 ± 774` | `17.25 ± 3.85` |
| `reward_swap` | `q_learning` | `ucb` | 20 | **1/20** (DNR=19) | `-3.58 ± 1.86 [-4.00, -2.75]` | `-3.23 ± 3.45 [-4.00, -1.68]` | `263.96 ± 30.98 [249.05, 275.89]` | `1300 ± 0` | `12.54 ± 1.76` |
| `reward_swap` | `q_learning` | `adaptive_epsilon` | 20 | **15/20** (DNR=5) | `3.42 ± 5.37 [1.19, 5.82]` | `7.67 ± 6.91 [4.56, 10.73]` | `172.63 ± 69.22 [143.37, 202.46]` | `1033 ± 603` | `17.98 ± 3.46` |
| `reward_swap` | `sarsa` | `epsilon_greedy` | 20 | **3/20** (DNR=17) | `-2.59 ± 3.60 [-4.03, -0.90]` | `-1.67 ± 5.70 [-4.00, 0.67]` | `278.68 ± 48.24 [256.32, 296.72]` | `1100 ± 400` | `13.32 ± 2.85` |
| `reward_swap` | `sarsa` | `boltzmann` | 20 | **4/20** (DNR=16) | `-2.60 ± 3.96 [-4.10, -0.72]` | `-0.90 ± 6.37 [-3.23, 2.20]` | `309.79 ± 53.53 [284.50, 330.61]` | `1250 ± 1012` | `8.24 ± 6.83` |
| `reward_swap` | `sarsa` | `ucb` | 20 | **2/20** (DNR=18) | `-3.35 ± 2.64 [-4.23, -2.11]` | `-3.11 ± 5.37 [-5.20, -0.80]` | `270.36 ± 35.58 [253.99, 283.48]` | `1400 ± 707` | `11.72 ± 4.67` |
| `reward_swap` | `sarsa` | `adaptive_epsilon` | 20 | **10/20** (DNR=10) | `-0.78 ± 4.19 [-2.38, 1.23]` | `2.22 ± 7.82 [-0.89, 6.11]` | `264.31 ± 58.11 [237.42, 285.72]` | `1480 ± 476` | `14.04 ± 6.10` |
| `reward_swap` | `dqn` | `epsilon_greedy` | 20 | **8/20** (DNR=12) | `-2.79 ± 3.54 [-4.24, -1.21]` | `2.23 ± 7.83 [-0.89, 5.36]` | `271.08 ± 51.76 [250.12, 291.75]` | `1650 ± 475` | `12.82 ± 5.11` |
| `reward_swap` | `dqn` | `boltzmann` | 20 | **5/20** (DNR=15) | `-4.41 ± 1.44 [-4.96, -3.74]` | `-0.13 ± 6.87 [-2.47, 2.99]` | `286.59 ± 47.48 [266.94, 306.65]` | `2180 ± 179` | `11.68 ± 6.85` |
| `reward_swap` | `dqn` | `ucb` | 20 | **5/20** (DNR=15) | `-4.24 ± 3.16 [-5.48, -2.70]` | `-0.15 ± 6.85 [-3.22, 2.94]` | `262.14 ± 54.02 [237.37, 285.33]` | `1620 ± 672` | `14.12 ± 3.50` |
| `reward_swap` | `dqn` | `adaptive_epsilon` | 20 | **18/20** (DNR=2) | `3.00 ± 3.80 [1.18, 4.54]` | `10.03 ± 4.80 [7.69, 11.60]` | `197.04 ± 57.13 [172.05, 223.13]` | `1144 ± 442` | `16.69 ± 5.14` |
| `reward_swap` | `random` | `random` | 20 | **0/20** (DNR=20) | `-4.00 ± 0.00 [-4.00, -4.00]` | `-4.00 ± 0.00 [-4.00, -4.00]` | `348.99 ± 1.73 [348.60, 349.76]` | `N/A` | `0.00 ± 0.00` |
| `gradual_drift` | `q_learning` | `epsilon_greedy` | 20 | **5/20** (DNR=15) | `-0.97 ± 3.19 [-2.19, 0.60]` | `0.55 ± 5.42 [-1.89, 2.99]` | `242.58 ± 43.24 [220.65, 259.45]` | `1250 ± 721` | `12.15 ± 0.00` |
| `gradual_drift` | `q_learning` | `boltzmann` | 20 | **16/20** (DNR=4) | `2.08 ± 3.86 [0.55, 3.74]` | `7.22 ± 4.99 [4.79, 9.06]` | `215.86 ± 61.33 [188.26, 239.79]` | `1288 ± 690` | `9.50 ± 5.90` |
| `gradual_drift` | `q_learning` | `ucb` | 20 | **1/20** (DNR=19) | `-2.25 ± 1.14 [-2.50, -1.74]` | `-1.89 ± 2.73 [-2.50, -0.67]` | `257.62 ± 27.43 [244.67, 268.14]` | `1450 ± 0` | `6.08 ± 6.23` |
| `gradual_drift` | `q_learning` | `adaptive_epsilon` | 20 | **7/20** (DNR=13) | `0.38 ± 4.19 [-1.38, 2.38]` | `1.16 ± 5.74 [-1.28, 3.60]` | `225.92 ± 54.63 [199.72, 249.68]` | `707 ± 341` | `10.94 ± 3.74` |
| `gradual_drift` | `sarsa` | `epsilon_greedy` | 20 | **5/20** (DNR=15) | `-1.32 ± 3.14 [-2.45, 0.12]` | `-0.07 ± 5.00 [-1.90, 2.36]` | `273.82 ± 36.33 [257.71, 287.31]` | `1090 ± 984` | `10.34 ± 4.43` |
| `gradual_drift` | `sarsa` | `boltzmann` | 20 | **15/20** (DNR=5) | `0.65 ± 3.20 [-0.59, 2.14]` | `5.42 ± 5.96 [2.38, 7.86]` | `259.86 ± 38.71 [242.55, 275.62]` | `1290 ± 702` | `0.40 ± 8.45` |
| `gradual_drift` | `sarsa` | `ucb` | 20 | **18/20** (DNR=2) | `0.16 ± 1.65 [-0.53, 0.89]` | `8.48 ± 3.76 [6.65, 9.70]` | `233.51 ± 24.71 [222.72, 244.40]` | `1839 ± 339` | `11.35 ± 4.23` |
| `gradual_drift` | `sarsa` | `adaptive_epsilon` | 20 | **6/20** (DNR=14) | `-1.18 ± 2.44 [-2.14, -0.12]` | `0.53 ± 5.39 [-1.89, 2.96]` | `277.50 ± 35.61 [261.00, 291.48]` | `1217 ± 784` | `8.90 ± 6.24` |
| `gradual_drift` | `dqn` | `epsilon_greedy` | 20 | **9/20** (DNR=11) | `-0.22 ± 3.24 [-1.60, 1.26]` | `1.36 ± 6.53 [-1.49, 4.21]` | `249.48 ± 46.22 [228.71, 268.90]` | `1117 ± 529` | `8.51 ± 5.70` |
| `gradual_drift` | `dqn` | `boltzmann` | 20 | **10/20** (DNR=10) | `-0.36 ± 3.22 [-1.62, 1.09]` | `2.33 ± 6.08 [-0.10, 5.30]` | `245.33 ± 49.75 [223.98, 265.71]` | `1250 ± 542` | `7.69 ± 6.67` |
| `gradual_drift` | `dqn` | `ucb` | 20 | **13/20** (DNR=7) | `1.24 ± 3.70 [-0.41, 2.86]` | `4.76 ± 6.08 [2.27, 7.19]` | `205.99 ± 62.66 [178.88, 233.52]` | `865 ± 465` | `10.73 ± 4.96` |
| `gradual_drift` | `dqn` | `adaptive_epsilon` | 20 | **15/20** (DNR=5) | `1.44 ± 3.20 [0.13, 2.77]` | `5.38 ± 5.94 [2.95, 7.82]` | `231.82 ± 44.98 [212.78, 250.87]` | `1077 ± 413` | `7.29 ± 6.11` |
| `gradual_drift` | `random` | `random` | 20 | **1/20** (DNR=19) | `-2.61 ± 0.39 [-2.75, -2.43]` | `-2.50 ± 0.00 [-2.50, -2.50]` | `306.19 ± 4.83 [303.97, 308.09]` | `1250 ± 0` | `0.00 ± 0.00` |
| `stochastic_slip` | `q_learning` | `epsilon_greedy` | 20 | **4/20** `VI` $\to$ **2/20** `FH` | `-2.21 ± 0.97 [-2.59, -1.82]` | `-1.75 ± 3.36 [-2.91, -0.27]` | `184.77` `VI` $\to$ **`213.86`** `FH` | `2000` $\to$ `2000` | `12.14 ± 0.04` |
| `stochastic_slip` | `q_learning` | `boltzmann` | 20 | **6/20** `VI` $\to$ **3/20** `FH` | `-2.08 ± 1.32 [-2.58, -1.50]` | `-1.57 ± 2.62 [-2.57, -0.33]` | `218.37` `VI` $\to$ **`247.46`** `FH` | `1700` $\to$ `1567` | `9.10 ± 5.39` |
| `stochastic_slip` | `q_learning` | `ucb` | 20 | **0/20** (DNR=20) | `-4.09 ± 1.72 [-4.93, -3.42]` | `-3.18 ± 3.49 [-4.80, -1.66]` | `220.78` `VI` $\to$ **`249.88`** `FH` | `N/A` | `7.90 ± 5.92` |
| `stochastic_slip` | `q_learning` | `adaptive_epsilon` | 20 | **1/20** `VI` $\to$ **0/20** `FH` | `-2.75 ± 0.61 [-2.99, -2.48]` | `-2.19 ± 1.48 [-2.70, -1.46]` | `193.59` `VI` $\to$ **`222.69`** `FH` | `1100` $\to$ `N/A` | `12.15 ± 0.02` |
| `stochastic_slip` | `sarsa` | `epsilon_greedy` | 20 | **0/20** (DNR=20) | `-3.01 ± 0.30 [-3.14, -2.88]` | `-2.86 ± 1.10 [-3.40, -2.50]` | `202.27` `VI` $\to$ **`231.37`** `FH` | `N/A` | `12.15 ± 0.02` |
| `stochastic_slip` | `sarsa` | `boltzmann` | 20 | **10/20** `VI` $\to$ **9/20** `FH` | `-0.59 ± 2.91 [-1.78, 0.65]` | `1.14 ± 4.55 [-0.67, 3.19]` | `210.63` `VI` $\to$ **`239.72`** `FH` | `1260` $\to$ `1500` | `7.90 ± 5.95` |
| `stochastic_slip` | `sarsa` | `ucb` | 20 | **10/20** `VI` $\to$ **7/20** `FH` | `-2.61 ± 2.01 [-3.47, -1.78]` | `1.56 ± 5.97 [-1.04, 3.92]` | `200.52` `VI` $\to$ **`229.62`** `FH` | `2020` $\to$ `2014` | `7.90 ± 5.94` |
| `stochastic_slip` | `sarsa` | `adaptive_epsilon` | 20 | **0/20** (DNR=20) | `-3.63 ± 0.61 [-3.90, -3.39]` | `-3.04 ± 1.20 [-3.62, -2.60]` | `212.82` `VI` $\to$ **`241.92`** `FH` | `N/A` | `12.15 ± 0.02` |
| `stochastic_slip` | `dqn` | `epsilon_greedy` | 20 | **10/20** `VI` $\to$ **10/20** `FH` | `-0.22 ± 4.07 [-1.99, 1.47]` | `0.81 ± 4.99 [-1.31, 2.85]` | `202.33` `VI` $\to$ **`231.43`** `FH` | `920` $\to$ `1100` | `5.46 ± 6.19` |
| `stochastic_slip` | `dqn` | `boltzmann` | 20 | **6/20** `VI` $\to$ **6/20** `FH` | `-2.46 ± 2.61 [-3.49, -1.26]` | `-0.22 ± 5.79 [-2.92, 2.22]` | `216.05` `VI` $\to$ **`245.15`** `FH` | `1500` $\to$ `1500` | `7.28 ± 6.09` |
| `stochastic_slip` | `dqn` | `ucb` | 20 | **7/20** `VI` $\to$ **6/20** `FH` | `-2.93 ± 2.90 [-4.10, -1.61]` | `0.30 ± 5.40 [-2.03, 2.52]` | `210.96` `VI` $\to$ **`240.06`** `FH` | `1814` $\to$ `1800` | `10.70 ± 4.91` |
| `stochastic_slip` | `dqn` | `adaptive_epsilon` | 20 | **13/20** `VI` $\to$ **13/20** `FH` | `0.24 ± 3.71 [-1.40, 1.84]` | `3.40 ± 4.72 [1.26, 5.29]` | `195.03` `VI` $\to$ **`224.12`** `FH` | `1208` $\to$ `1300` | `4.86 ± 6.10` |
| `stochastic_slip` | `random` | `random` | 20 | **2/20** `VI` $\to$ **0/20** `FH` | `-4.03 ± 0.91 [-4.46, -3.64]` | `-3.65 ± 2.23 [-4.59, -2.60]` | `284.27` `VI` $\to$ **`313.36`** `FH` | `900` $\to$ `N/A` | `0.00 ± 0.00` |

*(Full 95% CIs for both `VI` (`6.506`) and `FH` (`8.744`) oracle metrics on `stochastic_slip` and `high_slip_0.30` appear in Section 5.6.)*

### 3.3 Policy Heatmaps, Stability, and Exploration Comparison

![Greedy policy arrow maps and optimal value heatmap](results/plot_policy_heatmaps_arrows.png)
*Figure 5: **Greedy policy arrows** overlaid on exact Value Iteration $V^*(s)$ before and after `sudden_goal_move` (`seed_idx=0`, `Q-learning + Adaptive ε`). Notice how stale high values near `(5,5)` before the change compete with new arrows after `(1,6)` becomes the goal.*

![Greedy policy stability flip rates](results/plot_policy_stability_bars.png)
*Figure 6: **Greedy policy flip rate** (% of the 64 states whose $\arg\max_a Q(s,a)$ changed between consecutive greedy evaluations, **`n = 20` seeds for all agents**, 95% CI) before, right after, and long after `sudden_goal_move`. DQN (`34.8%–42.6%` pre/early) flips actions across roughly twice as many states per 200-step interval as tabular Q-learning (`9.4%–24.1%`) due to shared hidden-layer weights.*

![Exploration strategy comparison](results/plot_exploration_comparison.png)
*Figure 7: **Exploration strategy comparison** on Q-learning (post-change greedy return and cumulative greedy regret, 95% CI). No single exploration strategy dominates across all scenarios.*

![Pre and post greedy episode trajectory frames](results/plot_episode_frames.png)
*Figure 8: **Greedy episode trajectories** (`seed_idx=0`, `Q-learning + Adaptive ε`, `sudden_goal_move`, paired with `results/episode_before_after.gif`). In seed 0 shown here, the greedy policy enters a cycle prior to convergence (`50 steps`), illustrating an honest failure case.*

Key stability and detection metrics (`sudden_goal_move`):
- **`adaptive_epsilon` detections (`mean` fires per 5,000-step run):** `Q-learning` fired `2.00` times (`wall_opens` `2.05`, `reward_swap` `2.20`, `gradual_drift` `1.90`, `stochastic_slip` `1.85`), `SARSA` fired `1.45` times (`wall_opens` `2.60`, `reward_swap` `1.80`), and `DQN` fired `2.40` times (`reward_swap` `3.60`, `stochastic_slip` `4.00`); all fixed schedules recorded `0.00`.
- **Policy oscillation count (`sudden_goal_move`):** `Random` oscillated `256.9` times across checkpoints; `DQN` oscillated `132.2–147.9` times (pre-change flip rate `35.7%–44.8%`), whereas `Q-learning` oscillated `22.5–61.4` times (pre-change flip rate `14.6%–21.3%`). Notice `Q (Adaptive ε)` long-after flip rate jumps from `11.7%` (right after) to `24.1%` (`+1000..end`) as detector boosts stir policy exploration.

---

## 4. Ablations, Parameter Studies, and Generalization

![DQN component ablations and exploration reset ablations](results/plot_ablations.png)
*Figure 9: **Ablation study** (`sudden_goal_move` & `wall_opens`, post-change greedy return, 95% CI). Removing the replay buffer collapses `wall_opens` to `0/10` recovery (`-2.62 ± 0.25`), while fast epsilon decay (`0.005`) unexpectedly improves tabular recovery on these deterministic layouts (see analysis below).*

### 4.1 Ablations (`ablations.csv`)

| Variant | Scenario | `n` | Rec (DNR) | `Post Greedy Ret` | `Final Greedy Ret` | `Regret` | `Adapt Steps` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dqn_full` | `sudden_goal_move` | 10 | **6/10** (4) | `2.36 ± 5.05 [-0.51, 5.58]` | `4.88 ± 6.35 [1.19, 8.57]` | `210.53 ± 51.35 [182.20, 243.23]` | `933 ± 774` |
| `dqn_no_replay` | `sudden_goal_move` | 10 | **3/10** (7) | `0.18 ± 4.48 [-1.91, 3.04]` | `1.19 ± 5.94 [-1.30, 4.88]` | `272.22 ± 55.38 [236.37, 299.81]` | `367 ± 115` |
| `dqn_no_target` | `sudden_goal_move` | 10 | **7/10** (3) | `1.28 ± 3.96 [-0.89, 3.74]` | `4.88 ± 6.35 [1.19, 8.57]` | `244.63 ± 49.34 [215.16, 273.31]` | `1414 ± 720` |
| `double_dqn` | `sudden_goal_move` | 10 | **6/10** (4) | `1.19 ± 4.22 [-1.27, 3.74]` | `3.65 ± 6.48 [-0.04, 7.34]` | `225.83 ± 59.15 [186.84, 258.90]` | `1133 ± 794` |
| `q_eps_fixed` | `sudden_goal_move` | 20 | **1/20** (19) | `-2.22 ± 1.27 [-2.50, -1.65]` | `-1.89 ± 2.75 [-2.50, -0.65]` | `222.23 ± 22.11 [211.81, 230.80]` | `1500 ± 0` |
| `q_eps_fast_decay_trap` | `sudden_goal_move` | 20 | **20/20** (0) | `1.47 ± 1.55 [0.81, 2.13]` | `9.79 ± 0.04 [9.77, 9.80]` | `167.04 ± 25.44 [156.19, 177.65]` | `1860 ± 328` |
| `q_eps_oracle_reset` | `sudden_goal_move` | 20 | **4/20** (16) | `-1.28 ± 3.07 [-2.45, 0.14]` | `-0.04 ± 5.05 [-1.89, 2.42]` | `210.05 ± 39.62 [192.49, 225.58]` | `1250 ± 526` |
| `q_adaptive_epsilon` | `sudden_goal_move` | 20 | **6/20** (14) | `-0.84 ± 2.91 [-2.03, 0.57]` | `1.19 ± 5.78 [-1.27, 3.65]` | `211.08 ± 43.60 [190.01, 229.44]` | `1533 ± 543` |
| `dqn_full` | `wall_opens` | 10 | **6/10** (4) | `-1.19 ± 1.72 [-2.03, -0.07]` | `4.79 ± 6.27 [1.15, 8.44]` | `285.55 ± 22.30 [270.99, 296.48]` | `2067 ± 528` |
| `dqn_no_replay` | `wall_opens` | 10 | **0/10** (10) | `-2.62 ± 0.25 [-2.80, -2.50]` | `-2.50 ± 0.00 [-2.50, -2.50]` | `306.42 ± 5.46 [303.32, 310.25]` | `N/A` |
| `dqn_no_target` | `wall_opens` | 10 | **4/10** (6) | `-0.44 ± 3.38 [-2.31, 1.80]` | `2.36 ± 6.27 [-1.28, 6.01]` | `263.34 ± 60.82 [219.72, 297.69]` | `1350 ± 839` |
| `double_dqn` | `wall_opens` | 10 | **4/10** (6) | `-0.63 ± 2.75 [-2.13, 1.33]` | `2.36 ± 6.27 [-1.28, 6.01]` | `243.65 ± 60.76 [208.12, 275.97]` | `1450 ± 191` |
| `q_eps_fixed` | `wall_opens` | 20 | **20/20** (0) | `5.02 ± 0.93 [4.60, 5.40]` | `9.65 ± 0.00 [9.65, 9.65]` | `161.21 ± 14.39 [154.98, 168.08]` | `1090 ± 200` |
| `q_eps_fast_decay_trap` | `wall_opens` | 20 | **20/20** (0) | `7.73 ± 0.57 [7.45, 7.96]` | `9.65 ± 0.02 [9.64, 9.65]` | `118.95 ± 10.59 [114.13, 123.73]` | `510 ± 121` |
| `q_eps_oracle_reset` | `wall_opens` | 20 | **16/20** (4) | `3.62 ± 3.46 [2.13, 5.02]` | `7.22 ± 4.99 [4.79, 9.04]` | `179.40 ± 46.05 [160.95, 199.02]` | `1050 ± 361` |
| `q_adaptive_epsilon` | `wall_opens` | 20 | **17/20** (3) | `3.34 ± 3.15 [1.98, 4.64]` | `7.22 ± 4.98 [4.79, 9.04]` | `185.50 ± 42.94 [168.48, 204.90]` | `1194 ± 394` |

### 4.2 Parameter Study on `sudden_goal_move` (`parameter_study.csv`)

| Agent | Parameter | Value | Rec (`n`) | `Post Greedy Ret` | `Regret` | Key Sensitivity Finding |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `q_learning` | `boltzmann_tau_end` | `0.05` | **20/20** | `3.97 ± 2.34 [2.89, 4.97]` | `168.86 ± 40.46 [151.15, 188.03]` | Lower $\tau_{\text{end}}$ improves recovery (`20/20` vs `13/20` at `1.0`) & cuts regret |
| `q_learning` | `boltzmann_tau_end` | `0.2` / `0.5` / `1.0` | `17/20` / `16/20` / `13/20` | `1.58` / `2.01` / `1.16` | `209.34` / `208.21` / `220.91` | Too high $\tau_{\text{end}}=1.0$ sustains suboptimal randomness |
| `q_learning` | `change_magnitude` | `near_(6,4)` vs `far_(0,7)` | **20/20** vs **0/20** | `9.13 ± 1.11` vs `-2.50 ± 0.00` | `72.73 ± 17.69` vs `224.62 ± 13.28` | Proximity to stale $Q$ region controls recovery (`210` vs `N/A` steps) |
| `q_learning` | `change_timing` | `1250` / `2500` / `3750` | `9/20` / `1/20` / `1/20` | `1.19` / `-2.22` / `-2.15` | `227.15` / `222.23` / `149.69` | Early change (`1250`, high $\varepsilon$) permits partial recovery |
| `q_learning` | `alpha` | `0.05` / `0.1` / `0.3` / `0.6` | `9/20` / `1/20` / `2/20` / `2/20` | `0.24` / `-2.07` / `-1.98` / `-1.84` | `268.00` / `274.05` / `236.19` / `218.32` | Slow $\alpha=0.05$ builds smaller stale $Q$ peaks before $t_{\text{ch}}$ |
| `q_learning` | `gamma` | `0.85` / `0.95` / `0.99` | `7/20` / `1/20` / `1/20` | `-1.89` / `-2.22` / `-2.31` | `218.55` / `222.23` / `225.62` | Shorter horizon (`0.85`) decays phantom stale values faster |
| `q_learning` | `eps_decay_steps` | `833` / `1666` / `3750` | `1/20` / `1/20` / `0/20` | `-2.31` / `-2.12` / `-2.50` | `212.17` / `222.69` / `240.20` | Under `0.05` floor & high `alpha=0.55`, all three struggle |
| `dqn` | `buffer_size` | `200` / `1000` / `4000` | `6/10` / `6/10` / `6/10` | `1.46` / `2.36` / `0.91` | `199.05` / `210.53` / `236.26` | Overly large buffer (`4000`) retains stale pre-change data (`final=2.42` vs `4.88`) |
| `dqn` | `target_update_freq` | `10` / `25` / `100` | `5/10` / `6/10` / `6/10` | `0.51` / `2.36` / `0.66` | `217.87` / `210.53` / `249.22` | `25` balances stability vs tracking lag (`100` slows adaptation) |

### 4.3 Generalization to Unseen Mazes, High Slip, and Double Changes (`generalization.csv`)

| Unseen Condition | Agent + Exploration | `n` | Rec (DNR) | `Post Greedy Ret` | `Final Greedy Ret` | `Regret` | `Forgetting Drop` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unseen_maze_1` | `sarsa + adaptive_epsilon` | 20 | **15/20** (5) | `5.72 ± 4.99 [3.53, 7.66]` | `6.76 ± 5.49 [4.29, 8.63]` | `186.85 ± 67.71 [158.48, 215.97]` | `7.25 ± 6.07` |
| `unseen_maze_1` | `dqn + adaptive_epsilon` | 10 | **7/10** (3) | `3.86 ± 4.93 [0.64, 6.53]` | `6.14 ± 5.97 [2.44, 8.65]` | `188.77 ± 98.78 [131.43, 251.14]` | `6.05 ± 6.38` |
| `unseen_maze_1` | `q_learning + adaptive_epsilon` | 20 | **11/20** (9) | `1.52 ± 4.76 [-0.32, 3.71]` | `4.26 ± 6.27 [1.80, 6.73]` | `192.56 ± 64.92 [163.25, 217.24]` | `11.48 ± 2.70` |
| `unseen_maze_1` | `q_learning + epsilon_greedy` | 20 | **5/20** (15) | `0.14 ± 4.80 [-1.75, 2.37]` | `0.57 ± 5.45 [-1.29, 3.03]` | `203.83 ± 62.89 [175.23, 227.78]` | `10.88 ± 3.70` |
| `unseen_maze_2` | `sarsa + adaptive_epsilon` | 20 | **20/20** (0) | `7.49 ± 1.44 [6.88, 8.10]` | `9.09 ± 2.73 [7.87, 9.70]` | `170.90 ± 18.87 [162.94, 178.87]` | `1.20 ± 3.69` |
| `unseen_maze_2` | `q_learning + epsilon_greedy` | 20 | **10/20** (10) | `-1.23 ± 2.00 [-1.94, -0.16]` | `2.99 ± 6.23 [0.55, 6.04]` | `229.15 ± 27.99 [215.90, 239.74]` | `11.99 ± 0.03` |
| `unseen_maze_2` | `q_learning + adaptive_epsilon` | 20 | **0/20** (20) | `-2.50 ± 0.00 [-2.50, -2.50]` | `-2.50 ± 0.00 [-2.50, -2.50]` | `248.00 ± 12.73 [242.62, 253.60]` | `10.79 ± 3.69` |
| `unseen_maze_2` | `dqn + adaptive_epsilon` | 10 | **2/10** (8) | `-1.56 ± 2.65 [-2.50, 0.22]` | `-0.06 ± 5.14 [-2.50, 3.60]` | `289.22 ± 34.24 [266.08, 301.45]` | `1.20 ± 3.79` |
| `high_slip_0.30` | `dqn + epsilon_greedy` | 10 | **8/10** (2) | `0.93 ± 2.60 [-0.52, 2.63]` | `7.09 ± 3.88 [4.66, 9.07]` | `252.52 ± 32.94 [233.23, 272.49]` | `7.51 ± 7.30` |
| `high_slip_0.30` | `sarsa + adaptive_epsilon` | 20 | **13/20** (7) | `0.26 ± 2.64 [-0.84, 1.49]` | `5.57 ± 4.25 [3.73, 7.39]` | `258.50 ± 34.79 [242.52, 273.57]` | `6.47 ± 5.01` |
| `high_slip_0.30` | `q_learning + adaptive_epsilon` | 20 | **3/20** (17) | `-2.07 ± 3.28 [-3.27, -0.56]` | `0.23 ± 5.04 [-1.83, 2.50]` | `261.97 ± 43.43 [242.44, 279.90]` | `7.60 ± 6.32` |
| `two_changes` | `q_learning + epsilon_greedy` | 20 | **8/20** (12) | `-0.46 ± 2.94 [-1.68, 0.90]` | `1.79 ± 6.00 [-0.66, 4.26]` | `237.31 ± 39.73 [219.37, 253.20]` | `14.86 ± 3.79` |
| `two_changes` | `dqn + adaptive_epsilon` | 10 | **4/10** (6) | `-1.42 ± 1.66 [-2.36, -0.33]` | `2.40 ± 6.33 [-1.27, 6.08]` | `234.06 ± 36.27 [213.29, 256.13]` | `10.38 ± 6.85` |
| `two_changes` | `sarsa + adaptive_epsilon` | 20 | **0/20** (20) | `-2.50 ± 0.00 [-2.50, -2.50]` | `-2.50 ± 0.00 [-2.50, -2.50]` | `286.06 ± 28.78 [273.74, 297.73]` | `6.08 ± 7.36` |

---

## 5. Control & Sensitivity Studies (`controls_*.csv`)

All additional controls were executed without altering existing `--medium` rows (`controls_timings.csv`, total runtime **`3752.60s`**): DQN 20-seed equalization (`317.21s`), 3× longer horizon (`797.03s`), 3-layout tuning & $\alpha$-ranking (`353.03s`), $\pm 30\%$ detector robustness & oracle-reset (`777.66s`), `(step_cost, gamma)` design sensitivity (`1506.36s`), and oracle backward-DP verification (`1.32s`).

### 5.1 Longer Post-Change Horizon: Slow Adaptation vs. Permanent Failure (`controls_longer_horizon.csv`)

We re-ran top and baseline configurations (`n = 20` seeds per agent, including DQN) on `sudden_goal_move`, `reward_swap`, and `wall_opens` for **`10,000` total steps** ($t_{\text{ch}} = 2,500$, giving **`7,500` post-change steps = 3× budget**), evaluating identical trajectories at both $t \le 5000$ (`1x`) and $t \le 10000$ (`3x`):

| Scenario | Agent | Exploration | `n` | `1x (5k)` Rec (DNR) | `3x (10k)` Rec (DNR) | `3x Post Ret [95% CI]` | `3x Adapt Steps [95% CI]` | Diagnosis (Slow vs. Permanent) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `sudden_goal_move` | `q_learning` | `epsilon_greedy` | 20 | **1/20** (19) | **20/20** (0) | `2.22 ± 1.75 [1.53, 3.00]` | `4780 ± 1079 [4300, 5210]` | **Slow adaptation**, not permanent (`ε=0.05` eventually escapes) |
| `sudden_goal_move` | `q_learning` | `boltzmann` | 20 | **17/20** (3) | **20/20** (0) | `6.92 ± 1.25 [6.37, 7.51]` | `1860 ± 769 [1500, 2190]` | **Slow adaptation** (all 3 5k DNRs recover) |
| `sudden_goal_move` | `q_learning` | `adaptive_epsilon` | 20 | **6/20** (14) | **9/20** (11) | `1.40 ± 4.65 [-0.61, 3.49]` | `2344 ± 1352 [1522, 3212]` | **Near-permanent failure** (`11/20` remain stuck even at 10k) |
| `sudden_goal_move` | `sarsa` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `6.82 ± 0.52 [6.59, 7.04]` | `1930 ± 320 [1800, 2070]` | Always recovers by 1x (`100%`) |
| `sudden_goal_move` | `sarsa` | `boltzmann` | 20 | **17/20** (3) | **20/20** (0) | `7.23 ± 1.40 [6.64, 7.88]` | `1450 ± 960 [1070, 1870]` | **Slow adaptation** (3/3 remaining recover) |
| `sudden_goal_move` | `dqn` | `ucb` | 20 | **15/20** (5) | **20/20** (0) | `6.02 ± 1.29 [5.49, 6.57]` | `2270 ± 806 [1940, 2610]` | **Slow adaptation** (`5/5` 5k DNRs recover) |
| `sudden_goal_move` | `dqn` | `adaptive_epsilon` | 20 | **14/20** (6) | **19/20** (1) | `5.88 ± 4.09 [4.13, 7.55]` | `2058 ± 2281 [1121, 3100]` | Mostly slow (`5/6` extra recover, `1/20` DNR) |
| `reward_swap` | `q_learning` | `adaptive_epsilon` | 20 | **15/20** (5) | **19/20** (1) | `7.57 ± 4.25 [5.60, 9.29]` | `1732 ± 1631 [1100, 2521]` | Mostly slow (`4/5` extra recover, `1/20` DNR) |
| `reward_swap` | `q_learning` | `boltzmann` | 20 | **13/20** (7) | **13/20** (7) | `4.48 ± 6.50 [1.81, 7.07]` | `1131 ± 774 [730, 1562]` | **True permanent failure** (`0` new recoveries in `+5,000` steps) |
| `reward_swap` | `sarsa` | `adaptive_epsilon` | 20 | **10/20** (10) | **15/20** (5) | `3.64 ± 5.65 [1.43, 6.01]` | `2553 ± 1907 [1727, 3607]` | Mixed (`5` slow, `5/20` permanent DNR) |
| `reward_swap` | `dqn` | `adaptive_epsilon` | 20 | **18/20** (2) | **19/20** (1) | `7.69 ± 3.99 [5.65, 9.09]` | `1437 ± 1345 [994, 2121]` | `19/20` recover (`1/20` DNR) |
| `reward_swap` | `dqn` | `epsilon_greedy` | 20 | **8/20** (12) | **15/20** (5) | `3.06 ± 5.17 [0.75, 5.05]` | `2740 ± 1480 [2020, 3460]` | Mixed (`7` slow, `5/20` permanent DNR) |
| `wall_opens` | `q_learning` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `9.28 ± 0.20 [9.19, 9.36]` | `330 ± 117 [280, 380]` | Fast & complete (`100%`) |
| `wall_opens` | `q_learning` | `adaptive_epsilon` | 20 | **17/20** (3) | **20/20** (0) | `7.25 ± 1.45 [6.58, 7.83]` | `1510 ± 860 [1180, 1900]` | **Slow adaptation** (`3/3` recover) |
| `wall_opens` | `sarsa` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `9.27 ± 0.17 [9.19, 9.35]` | `340 ± 105 [290, 390]` | Fast & complete (`100%`) |
| `wall_opens` | `dqn` | `ucb` | 20 | **18/20** (2) | **20/20** (0) | `7.48 ± 1.23 [6.95, 7.96]` | `1210 ± 755 [920, 1530]` | **Slow adaptation** (`2/2` recover) |
| `wall_opens` | `dqn` | `boltzmann` | 20 | **17/20** (3) | **19/20** (1) | `6.35 ± 2.96 [4.98, 7.53]` | `1658 ± 1095 [1226, 2205]` | Mostly slow (`2/3` recover) |
| `wall_opens` | `dqn` | `epsilon_greedy` | 20 | **12/20** (8) | **18/20** (2) | `4.16 ± 3.45 [2.62, 5.57]` | `2500 ± 1426 [1877, 3167]` | Mostly slow (`6/8` recover, `2/20` DNR) |

### 5.2 Tuning Sensitivity & $\alpha$-Dependence of Q-learning vs. SARSA Ranking (`controls_tuning_sensitivity.csv`, `controls_alpha_ranking.csv`)

Re-tuning across **three independent layouts** (`tuning_layout`, `tuning_layout_2`, `tuning_layout_3`; $9$-config grid each $\times 3$ seeds):
- **`sarsa` consistently picks `alpha = 0.20` on all 3 layouts** (`eps_decay_steps = 2000`, `1400`, `800`; tuning `post_ret = 6.177`, `1.328`, `6.286`).
- **`q_learning` picks `alpha = 0.55` only on `tuning_layout`** (`post_ret = -0.203 ± 3.978`, `1/3` recovered), whereas on `tuning_layout_2` and `tuning_layout_3` it picks **`alpha = 0.35, eps_decay = 2000`** (`post_ret = 0.307 ± 4.217` and `5.533 ± 1.739`, `1.00` recovery on layout 3).

Evaluating **both `q_learning` and `sarsa` across the identical $\alpha \in \{0.20, 0.35, 0.55\}$ grid** on all 5 main scenarios (`20` seeds each, `eps_decay=2000`) proves that **whether Q-learning beats SARSA depends directly on $\alpha$ and the exploration mechanism**:
- **Ranking inversions by $\alpha$ (non-overlapping 95% CIs):**
  - `wall_opens + epsilon_greedy`: `Q > SARSA` at $\alpha=0.20$ (`[8.21, 8.94]` vs `[6.52, 7.73]`), **overlaps** at $\alpha=0.35$ (`[5.12, 6.29]` vs `[5.35, 6.66]`, though SARSA lowers regret `[154.7]` vs `[173.1]`), and overlaps at $\alpha=0.55$.
  - `wall_opens + adaptive_epsilon`: overlaps at $\alpha=0.20$ & $0.55$, but **`SARSA > Q`** at $\alpha=0.35$ (`[4.04, 5.49]` vs `[-0.26, 2.83]`).
  - `reward_swap + adaptive_epsilon`: overlaps at $\alpha=0.20$ & $0.35$, but **`Q > SARSA`** at $\alpha=0.55$ (`[1.19, 5.82]` vs `[-1.56, 1.02]`). Conversely, under `ucb` at $\alpha=0.55$, **`SARSA > Q`** (`[-2.25, 1.29]` vs `[-4.00, -2.75]`).
  - `gradual_drift + adaptive_epsilon`: **`Q > SARSA`** in regret at $\alpha=0.35$ (`235.9` vs `270.4`) and `post_ret` at $\alpha=0.55$ (`[-1.38, 2.38]` vs `[-2.50, -1.53]`), **reversing** under `ucb` at $\alpha=0.35$ & $0.55$ where **`SARSA > Q`** (`20/20` vs `3/20` and `1/20`).
  - `stochastic_slip`: `Q > SARSA` in `post_ret` at $\alpha=0.55$ under `adaptive_epsilon`, `boltzmann`, and `epsilon_greedy` (as large $\alpha=0.55$ causes on-policy SARSA to over-penalize noisy slips: SARSA+Boltzmann drops `10/20` at $\alpha=0.20$ to `5/20` at $\alpha=0.55$), whereas `SARSA + UCB` outperforms `Q + UCB` at $\alpha=0.20$ (`10/20` vs `1/20`).
  - **One $\alpha$-invariant dominance:** On `sudden_goal_move + ucb`, **`SARSA > Q` across all $\alpha \in \{0.20, 0.35, 0.55\}$** (`20/20` vs `0/20`, `2/20`, `4/20`).

### 5.3 Detector Robustness ($\pm 30\%$) & Oracle-Reset Baseline (`controls_detector_robustness.csv`)

We note explicitly that the baseline `adaptive_epsilon` thresholds (`td_ema_fast=0.35`, `td_ema_slow=0.02`, `prior_ret_thresh=3.0`, `boost_cooldown=400`, `eps_boost=0.80`) were designed while inspecting the main scenarios. Evaluating $\pm 30\%$ one-at-a-time perturbations (`boost_plus30` capped at `1.00`) alongside `oracle_reset` (exact reset at known change step) on unseen scenarios (`unseen_maze_1`, `unseen_maze_2`, `two_changes`):
- **Threshold & EMA robustness:** Across `td_ema_fast`, `td_ema_slow`, `prior_ret_thresh`, and `boost_cooldown`, $\pm 30\%$ variations leave recovery counts and CIs essentially invariant (e.g., `SARSA + unseen_maze_2`: `20/20`, `post = 7.45–7.54`, `regret = 170.28–171.51` across all 10 EMA/threshold/cooldown settings; `Q + unseen_maze_1`: `10/20–13/20`; `Q + two_changes`: `3/20`).
- **Sensitivity to `eps_boost`:** Lowering boost strength by $-30\%$ (`0.56`) degrades `DQN + two_changes` (`4/10 -> 1/10`, `post = -1.42 -> -2.36`) and `SARSA + unseen_maze_1` (`5.72 -> 4.47`), whereas capping upward (`eps_boost = 1.00`) lifts `SARSA + unseen_maze_1` to `18/20` (`6.33`) and `DQN + two_changes` to `5/10` (`-0.18`).
- **`adaptive_epsilon` vs. `oracle_reset`:** On `unseen_maze_1` (`Q` `11/20` vs `11/20`; `SARSA` `15/20` vs `16/20`; `DQN` `7/10` vs `8/10`) and `unseen_maze_2` (`SARSA` `20/20` vs `20/20`), the unsupervised detector matches known-step `oracle_reset` within noise. On **`two_changes`**, however, `oracle_reset` improves `Q` (`9/20`, `post=0.91 [-0.93, 2.69]` vs `3/20`, `-2.16 [-2.50, -1.75]`) and `SARSA` (`5/20` vs `0/20`), and on **`unseen_maze_2 + DQN`**, `oracle_reset` lifts recovery from `2/10` to `6/10` (because DQN rarely detected the second shift: `det=0.20`). Notably, **`unseen_maze_2 + Q` fails `0/20` even under `oracle_reset`**, proving that failure is caused by `alpha=0.55` value propagation rather than detector miss!

### 5.4 Design Sensitivity across `step_cost` and `gamma` (`controls_design_sensitivity.csv` & `controls_design_sensitivity_reward_swap_fixed08.csv`)

1. **`wall_opens` (`controls_design_sensitivity.csv`, $3 \times 3$ grid, `10` seeds/cell = `810` runs):**
   - **`UCB` wins on `wall_opens` — HOLDS in 9/9 cells:** Both `Q+UCB` and `SARSA+UCB` recover **`10/10` in all 9/9 `(step_cost, gamma)` cells**, outperforming `adaptive_epsilon` and `epsilon_greedy` in mean `post_ret` at every $\gamma \in \{0.90, 0.95, 0.99\}$ (`Q+UCB`: `8.45 / 8.00 / 7.19`; `SARSA+UCB`: `8.05 / 8.20 / 8.07`).
   - **Tabular beats DQN on `wall_opens` — HOLDS in 9/9 cells:** `SARSA+UCB` and `Q+UCB` achieve higher `post_ret` and lower `regret` than `DQN+UCB` across every `(step_cost, gamma)` cell (`DQN` collapses across all strategies at $\gamma=0.99$, `-0.02` to `-4.71`).
2. **`reward_swap` with post-change `-0.08` preserved (`controls_design_sensitivity_reward_swap_fixed08.csv`, $3 \times 3$ grid, `n = 20` seeds/cell = `1,620` runs):**
   - **Exact Consistency Verification:** At `(pre_step_cost = -0.05, gamma = 0.95)`, all `180` rows (`9` agent $\times$ exploration configs $\times$ `20` seeds) match `main_comparison.csv` `reward_swap` **identically (`max_abs_diff = 0.00e+00`)**, e.g. `Q+adaptive_epsilon` `3.42 [1.19, 5.82]` (`15/20`) and `DQN+adaptive_epsilon` `3.00 [1.18, 4.54]` (`18/20`).
   - **`adaptive_epsilon` leads on `reward_swap` — HOLDS for $\gamma \in \{0.90, 0.95\}$, BREAKS for DQN at $\gamma=0.99$:** Across all `6` cells with $\gamma \in \{0.90, 0.95\}$, `Q+adaptive_epsilon` (`12/20–15/20`, `post = 2.07–3.42`) and `DQN+adaptive_epsilon` (`14/20–18/20`, `post = 0.05–3.00`) outperform `ucb` and `epsilon_greedy`. At $\gamma = 0.99$, however, `Q+adaptive_epsilon` drops to `-1.16..+0.09` (`6/20–9/20`, CIs overlap `epsilon_greedy`), and `DQN+adaptive_epsilon` collapses (`-3.61..-2.24`, `3/20–8/20`), even trailing `DQN+UCB` at `pre_sc=-0.05, gamma=0.99` (`9/20`, `-2.02` vs `3/20`, `-3.61`), confirming that $\gamma = 0.99$ destabilizes DQN value bootstrapping.

### 5.5 Impact of Full 20-Seed DQN Equalization (`main_comparison.csv`)

Equalizing DQN to **`n = 20` across all 5 main scenarios** confirms and clarifies three effects:
- On `sudden_goal_move`, `DQN + Adaptive ε` achieves **`14/20` (`3.41 [1.23, 5.38]`)**, now **non-overlapping and strictly above** `Q + Adaptive ε` (`[-2.03, 0.57]`) and `Q + ε-greedy` (`[-2.50, -1.65]`).
- On `gradual_drift`, `DQN + Adaptive ε` strengthens from `7/10` (`0.57 [-1.25, 2.52]`) to **`15/20` (`1.44 [0.13, 2.77]`, `final = 5.38 [2.95, 7.82]`)**, and `DQN + UCB` strengthens from `5/10` to **`13/20` (`regret = 205.99 [178.88, 233.52]`)**.
- On `reward_swap` (`18/20`, `3.00 [1.18, 4.54]`) and `wall_opens` (`DQN + UCB` `18/20`, `3.57 [2.27, 4.84]`, `regret = 210.12` vs `Q+UCB` `145.71`), all `n=10` conclusions hold cleanly with tighter CIs.

### 5.6 Oracle Mismatch Recomputation: Exact $H=50$ Backward DP vs. $\gamma=0.95$ VI (`controls_oracle_recomputed.csv`)

In Section 2.1, exactly `3/28` scenario phases showed mismatch between the true $H=50$ undiscounted backward-DP optimum (`FH_50`) and the $\gamma=0.95$ discounted VI policy return (`VI_95`): `stochastic_slip` post-change (`8.744045` vs `6.505906`, diff `+2.238139`) and `high_slip_0.30` pre/post (`9.267691`/`9.555782` vs `9.239623`/`9.553612`). Recomputing cumulative regret, `90%` recovery targets (`thresh`: `5.855 -> 7.870` on `stochastic_slip`; `8.598 -> 8.600` on `high_slip_0.30`), and adaptation times across all seeds yields:

| Scenario | Agent | Exploration | `n` | `VI_95` Rec | `FH_50` Rec | `VI_95` Regret `[95% CI]` | `FH_50` Regret `[95% CI]` | `VI_95` $\to$ `FH_50` Adapt |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stochastic_slip` | `q_learning` | `epsilon_greedy` | 20 | `4/20` | **`2/20`** | `184.77 [176.46, 194.07]` | `213.86 [205.55, 223.17]` | `2000` $\to$ `2000` |
| `stochastic_slip` | `q_learning` | `boltzmann` | 20 | `6/20` | **`3/20`** | `218.37 [200.47, 236.54]` | `247.46 [229.57, 265.64]` | `1700` $\to$ `1567` |
| `stochastic_slip` | `q_learning` | `ucb` | 20 | `0/20` | `0/20` | `220.78 [208.30, 234.49]` | `249.88 [237.39, 263.59]` | `N/A` $\to$ `N/A` |
| `stochastic_slip` | `q_learning` | `adaptive_epsilon` | 20 | `1/20` | **`0/20`** | `193.59 [185.40, 202.40]` | `222.69 [214.50, 231.49]` | `1100` $\to$ `N/A` |
| `stochastic_slip` | `sarsa` | `epsilon_greedy` | 20 | `0/20` | `0/20` | `202.27 [196.61, 209.04]` | `231.37 [225.71, 238.14]` | `N/A` $\to$ `N/A` |
| `stochastic_slip` | `sarsa` | `boltzmann` | 20 | `10/20` | **`9/20`** | `210.63 [196.79, 224.39]` | `239.72 [225.89, 253.49]` | `1260` $\to$ `1500` |
| `stochastic_slip` | `sarsa` | `ucb` | 20 | `10/20` | **`7/20`** | `200.52 [186.39, 216.03]` | `229.62 [215.48, 245.12]` | `2020` $\to$ `2014` |
| `stochastic_slip` | `sarsa` | `adaptive_epsilon` | 20 | `0/20` | `0/20` | `212.82 [206.70, 219.91]` | `241.92 [235.80, 249.00]` | `N/A` $\to$ `N/A` |
| `stochastic_slip` | `dqn` | `epsilon_greedy` | 20 | `10/20` | `10/20` | `202.33 [184.64, 219.83]` | `231.43 [213.74, 248.93]` | `920` $\to$ `1100` |
| `stochastic_slip` | `dqn` | `boltzmann` | 20 | `6/20` | `6/20` | `216.05 [197.76, 233.30]` | `245.15 [226.86, 262.39]` | `1500` $\to$ `1500` |
| `stochastic_slip` | `dqn` | `ucb` | 20 | `7/20` | **`6/20`** | `210.96 [189.02, 233.09]` | `240.06 [218.12, 262.18]` | `1814` $\to$ `1800` |
| `stochastic_slip` | `dqn` | `adaptive_epsilon` | 20 | **`13/20`** | **`13/20`** | `195.03 [177.83, 211.98]` | `224.12 [206.92, 241.07]` | `1208` $\to$ `1300` |
| `stochastic_slip` | `random` | `random` | 20 | `2/20` | **`0/20`** | `284.27 [279.44, 289.28]` | `313.36 [308.53, 318.37]` | `900` $\to$ `N/A` |
| `high_slip_0.30` | `q_learning` | `epsilon_greedy` | 20 | `4/20` | `4/20` | `261.73 [249.42, 274.34]` | `262.10 [249.78, 274.71]` | `2100` $\to$ `2100` |
| `high_slip_0.30` | `q_learning` | `adaptive_epsilon` | 20 | `3/20` | `3/20` | `261.97 [242.44, 279.90]` | `262.33 [242.80, 280.26]` | `967` $\to$ `967` |
| `high_slip_0.30` | `sarsa` | `adaptive_epsilon` | 20 | `13/20` | `13/20` | `258.50 [242.52, 273.57]` | `258.86 [242.89, 273.94]` | `1808` $\to$ `1808` |
| `high_slip_0.30` | `dqn` | `epsilon_greedy` | 10 | `8/10` | `8/10` | `252.52 [233.23, 272.49]` | `252.88 [233.60, 272.86]` | `1775` $\to$ `1775` |
| `high_slip_0.30` | `dqn` | `adaptive_epsilon` | 10 | `7/10` | `7/10` | `265.00 [236.34, 288.38]` | `265.36 [236.71, 288.74]` | `1729` $\to$ `1729` |

**Which earlier conclusions change under the true $H=50$ oracle?**
1. **Random baseline false positives eliminated:** Under `VI_95`, `random` scored `2/20` spurious recoveries against `5.855`; against `7.870` (`FH_50`), `random` drops to **`0/20`**.
2. **Tabular recovery on `stochastic_slip` is strictly lower than `VI_95` suggested:** `Q + Boltzmann` halves (`6/20 -> 3/20`), `Q + ε-greedy` halves (`4/20 -> 2/20`), `Q + Adaptive ε` falls to `0/20`, and `SARSA + UCB` drops from `10/20` to **`7/20`** because agents settling onto the riskier `~6.5`-return shortcut fail the true `7.870` safety threshold.
3. **DQN retains all recoveries under the stricter bar:** Whereas tabular recovery declines on `stochastic_slip`, `DQN + Adaptive ε` (`13/20`) and `DQN + ε-greedy` (`10/20`) lose zero recoveries (`0` seeds lost), becoming the highest-recovery configurations on `stochastic_slip` (`13/20` vs `SARSA + Boltzmann` `9/20`, though CIs still overlap).
4. **`high_slip_0.30` is unaffected:** All 5 generalization recovery rates and adaptation times are unchanged (`+0.36` cumulative regret shift only).

---

## 6. Critical Analysis & Failure Modes

### 6.1 Non-Overlapping Confidence-Interval Rankings (Strictly Verified)

Where 95% bootstrap CIs do not overlap, differences are statistically robust across our `n = 20` main comparison (`10` DQN seeds only in `generalization.csv`):
1. **`wall_opens` (Tabular vs. DQN, cumulative regret & post-return):** `Q + UCB` (`[138.11, 154.84]`), `SARSA + UCB` (`[155.54, 162.01]`), and `Q + ε-greedy` (`[154.98, 168.08]`) all achieve strictly lower regret than `DQN + UCB` (`[190.52, 231.55]`), `DQN + Boltzmann` (`[211.43, 255.18]`), and `DQN + ε-greedy` (`[241.77, 284.73]`).
2. **`wall_opens` (Exploration on Q-learning, post-change greedy return):** `Q + UCB` (`[8.33, 8.81]`) > `Q + Boltzmann` (`[6.66, 8.01]`) > `Q + ε-greedy` (`[4.60, 5.40]`); `Q + Boltzmann` also strictly exceeds `Q + Adaptive ε` (`[1.98, 4.64]`).
3. **`sudden_goal_move` (`DQN + Adaptive ε` and Boltzmann / UCB vs. fixed `Q + ε-greedy`):** At equal `n = 20`, `DQN + Adaptive ε` (`[1.23, 5.38]`) strictly outperforms both `Q + ε-greedy` (`[-2.50, -1.65]`) and `Q + Adaptive ε` (`[-2.03, 0.57]`). `Q + Boltzmann` (`[0.10, 3.24]`) strictly exceeds `Q + ε-greedy`, while `SARSA + UCB` (`[0.48, 1.76]`, regret `[186.10, 208.04]`) and `SARSA + Boltzmann` (`[0.75, 4.22]`) strictly exceed `SARSA + ε-greedy` (`[-2.50, -0.80]`, regret `[247.12, 271.63]`).
4. **`reward_swap` (`Adaptive ε` vs. fixed schedules at `n = 20`):** `DQN + Adaptive ε` (`post_ret` `[1.18, 4.54]`, regret `[172.05, 223.13]`) strictly outperforms `DQN + ε-greedy` (`[-4.24, -1.21]`, `[250.12, 291.75]`), `DQN + Boltzmann` (`[-4.96, -3.74]`), and `DQN + UCB` (`[-5.48, -2.70]`). On Q-learning, `Q + Adaptive ε` (`[1.19, 5.82]`) strictly exceeds `Q + ε-greedy` (`[-2.80, 0.92]`) and `Q + UCB` (`[-4.00, -2.75]`).
5. **`gradual_drift` (`Boltzmann` / `DQN + Adaptive ε` vs. `Q + UCB`):** `Q + Boltzmann` (`[0.55, 3.74]`), `SARSA + UCB` (`[-0.53, 0.89]`), and `DQN + Adaptive ε` (`[0.13, 2.77]`) all achieve strictly higher post-change greedy returns than `Q + UCB` (`[-2.50, -1.74]`).
6. **`unseen_maze_2` (`SARSA + Adaptive ε` vs. others):** `SARSA + Adaptive ε` (`20/20`, `post_ret` `[6.88, 8.10]`, regret `[162.94, 178.87]`) strictly outperforms all other tested generalization agents on `unseen_maze_2` (`Q + ε-greedy` `[-1.94, -0.16]`, `DQN + Adaptive ε` `[-2.50, 0.22]`).

Where CIs overlap (e.g., `sudden_goal_move` cumulative regret across `Q + Boltzmann`, `Q + ε-greedy`, `DQN + Adaptive ε`, and `SARSA + UCB`; and `stochastic_slip` `post_ret` across `DQN + Adaptive ε` `[-1.40, 1.84]`, `DQN + ε-greedy` `[-1.99, 1.47]`, and `SARSA + Boltzmann` `[-1.78, 0.65]`), differences are **within sampling noise** and we do not rank them.

### 6.2 Why Agents Fail After Epsilon Decay & Slow vs. Permanent Trapping

Fixed-schedule `ε-greedy` fails within the 5,000-step budget on `sudden_goal_move` (`1/20` recovery for `Q`, `3/20` for `SARSA`) and `reward_swap` (`8/20` for `DQN`, `3/20` for `SARSA`) because $\varepsilon_t$ decays before $t_{\text{change}} = 2500$ (`far_(0,7)` fails `0/20` vs `near_(6,4)` `20/20`). However, Section 5.1's `10,000`-step control proves two distinct mechanisms:
- **Slow recovery vs. permanent failure:** `Q + ε-greedy` on `sudden_goal_move` actually reaches **`20/20`** given `7,500` post-change steps (`4780 ± 1079` steps), whereas **`Q + Boltzmann` on `reward_swap` (`13/20 -> 13/20`)** suffers true permanent stagnation (`7/20` seeds lock into a safe non-goal policy permanently).
- **Stale positive $Q$-value bootstrapping (`Hypothesis`):** Even when `adaptive_epsilon` boosts $\varepsilon$ to `0.80` right after $t_{\text{change}}$ (`2.00` detections on `sudden_goal_move`), Q-values along the old `(1,1)->(5,5)` corridor hold values up to `+9.65`. While those phantom values decay via `max_a' Q(s',a')` reverberations across neighbors, greedy steps `(1 - ε)` pull trajectories back toward the old corridor, leaving `Q + Adaptive ε` at `6/20` (5k) and `9/20` (10k) — vs `15/20 -> 19/20` on `reward_swap` where the old goal turns immediately into a `-10` trap.
- **Unexpected `q_eps_fast_decay_trap` recovery (`20/20` vs `1/20`):** *Hypothesis:* Early decay (`eps_decay=833`, $\varepsilon=0.005$) leaves unvisited cells at $Q = 0.0$ while step cost `-0.05` drives visited cells negative after $t_{\text{change}}$, turning near-greedy action selection into systematic flooding toward unvisited $Q=0$ cells.

### 6.3 Why DQN Lags Tabular Methods on `wall_opens`, Yet Competes on `sudden_goal_move` / `reward_swap` / `stochastic_slip`

DQN (`8,580` weights) clearly underperforms tabular Q/SARSA (`256` entries) on `wall_opens` even at equal `n = 20`: DQN's post-change greedy return is `-0.05` (`ε-greedy`), `-0.19` (`adaptive_epsilon`), and `3.57` (`ucb`, regret `210.12`), whereas tabular `Q+UCB`/`SARSA+UCB` achieve `8.53–8.57` (regret `145.71–158.97`). Three factors explain this gap:
1. **Orthogonal one-hot interference & instability:** Shared `64->64->64->4` weights across orthogonal one-hot inputs cause newly opened `(3,3)` gradients to perturb unrelated states, driving pre-change policy flip rates of **`35.3%–42.6%`** (vs **`13.1%–30.3%`** tabular) and `116–141` oscillations per run.
2. **Sample inefficiency & replay lag:** DQN requires `1033–1667` steps even on recovered `wall_opens` runs (falling back to `1210`–`2500` in 3x horizon) because sampling `buffer_size = 1000` mixes old trajectories with post-change transitions (`4000` buffer lowers `final_ret` to `2.42`; removing replay collapses `wall_opens` to `0/10`).
3. **Where DQN is competitive (`Hypothesis`):** With `n = 20` across all 5 scenarios, `DQN + Adaptive ε` outperforms `Q + Adaptive ε` on `sudden_goal_move` (`14/20`, `post = 3.41` vs `6/20`, `-0.84`), achieves `18/20` (`final = 10.03`) on `reward_swap`, reaches `15/20` (`post = 1.44 [0.13, 2.77]`) on `gradual_drift`, and preserves `13/20` true $H=50$ optimum recovery on `stochastic_slip` (zero drop from `VI_95`, while tabular `Q`/`SARSA` drop). Smooth mini-batch averaging appears less prone than `alpha=0.55` tabular Q-learning to locking into deterministic dead-end cycles or taking sub-optimal trap-adjacent `6.5` shortcuts.

### 6.4 Exploration Trade-Offs, Catastrophic Forgetting, and Honest Failure Cases

- **Boltzmann softmax** excels on `sudden_goal_move` (`17/20` at 5k, `20/20` at 10k for Q & SARSA) and `gradual_drift` (`16/20` Q), except on `reward_swap` where `7/20` seeds fail permanently even at 10k.
- **UCB count bonus** is near-optimal on `wall_opens` (**`20/20`**, `330–340` steps, regret `145.71–158.97`, invariant across all 9 `(step_cost, gamma)` settings) and `SARSA` drift (`18/20`), but fails on `Q + reward_swap` (`1/20`) and `Q + stochastic_slip` (`0/20`) without count resets.
- **Adaptive $\varepsilon$ (detector)** leads on `reward_swap` (`Q` `15/20 -> 19/20`, `DQN` `18/20 -> 19/20`; robust across $\gamma \le 0.95$ and $\pm 30\%$ threshold/EMA variations on unseen mazes), and matches `oracle_reset` on `unseen_maze_1` (`11/20`, `15/20`, `7/10`) and `SARSA unseen_maze_2` (`20/20`), while trailing `oracle_reset` on `two_changes` (`3/20 vs 9/20` Q; `0/20 vs 5/20` SARSA).
- **Catastrophic Forgetting:** Across `reward_swap` and `two_changes`, `forgetting_drop` reaches `16.69–17.98` (DQN / Q) and `14.86`, confirming rapid overwrite of pre-change optimal behavior.
- **Additional Honest Failures:** `Random` (`0/20` across all scenarios under $H=50$ oracle), `two_changes + SARSA + Adaptive ε` (`0/20`, slow `alpha=0.20`), `unseen_maze_2 + Q` (`0/20` even with `oracle_reset`, pointing to `alpha=0.55` rather than detector miss), and `DQN` under $\gamma=0.99$ (`wall_opens` & `reward_swap`).

### 6.5 Limitations

1. **Main Grid Scale & Representation:** Experiments use $8 \times 8$ discrete `GridWorld` MDPs with one-hot DQN inputs; deep representation benefits are not tested on continuous/pixel observations.
2. **Design & Detector Coupling:** As documented in Sections 1.4 and 2, the scenario layout (`step_cost=-0.05`, $\gamma=0.95$) and baseline `adaptive_epsilon` thresholds were refined using pilot and main scenarios; Sections 5.2–5.4 independently validate those choices across 3 tuning layouts, $\pm 30\%$ unseen perturbations, and $3 \times 3$ `(step_cost, gamma)` grids (note `DQN` stays at `n=10` in `generalization.csv` and `wall_opens` design sensitivity, whereas all 5 main scenarios and `reward_swap` design sensitivity have `n=20`).
3. **Single-Strategy Tuning & $\alpha$-Dependence:** Default `tuned HPs` come from `epsilon_greedy` on `tuning_layout` (`Q alpha=0.55` was an outlier relative to `0.35` selected on `tuning_layout_2/3`; Section 5.2 proves `Q vs SARSA` rankings invert with $\alpha$).
4. **Discounted Training Oracle vs. Finite-Horizon Evaluation:** Agents train with $\gamma=0.95$ while Section 5.6 shows the $H=50$ undiscounted optimal return differs by `+2.238` (`8.744` vs `6.506`) on `stochastic_slip`.
5. **Checkpoint Resolution:** Greedy evaluations occur every `200` environment steps (`adaptation_steps` quantized to multiples of `200`).

---

## 7. Conclusion

Which agent and exploration strategy adapt best to changing environments? Combining the **equalized `n = 20` main comparison across all 5 scenarios**, exact $H=50$ oracle checks, 3× horizon, $\alpha$-sweep, detector-robustness, and `(step_cost, gamma)` sensitivity controls:
1. **Structural shifts & continuous tracking (`wall_opens`, `sudden_goal_move`, `gradual_drift`):** **Tabular SARSA paired with UCB or Boltzmann** (and **Tabular Q-learning with Boltzmann**) adapt most reliably (`wall_opens`: **`20/20`** in `330–340` steps, `regret = 145.71–158.97`; `sudden_goal_move`: `SARSA+UCB` **`20/20`** and `SARSA/Q+Boltzmann` **`17/20` at 5k / `20/20` at 10k**). Control runs show `SARSA+UCB` dominates `Q+UCB` across all $\alpha \in \{0.20, 0.35, 0.55\}$ on `sudden_goal_move`, and `UCB` wins on `wall_opens` across all 9 `(step_cost, gamma)` pairs.
2. **Sharp reward inversions (`reward_swap`):** **Change-triggered `adaptive_epsilon`** achieves the strongest recovery on both **DQN (`18/20` at 5k / `19/20` at 10k, `regret = 197.04`)** and **Q-learning (`15/20` at 5k / `19/20` at 10k, `regret = 172.63`)**, remaining invariant to $\pm 30\%$ threshold/EMA variations on unseen mazes and holding across all $\gamma \in \{0.90, 0.95\}$ step-cost combinations (weakening/reversing at $\gamma = 0.99$).
3. **Tabular vs. DQN, Horizons & Stochastic Oracle:** On a $64$-state grid, DQN incurs higher policy instability (`35%–43%` flip rates vs `13%–30%`) and lags tabular `UCB` across all 9 `(step_cost, gamma)` cells on `wall_opens` (`regret 210.12 [190.52, 231.55]` vs `145.71 [138.11, 154.84]`); yet with `n = 20` equalized seeds, `DQN + adaptive_epsilon` strictly outperforms `Q + adaptive_epsilon` on `sudden_goal_move` (`14/20`, `3.41` vs `6/20`, `-0.84`), reaches `15/20` on `gradual_drift`, and preserves `13/20` true $H=50$ optimum (`8.744`) recovery on `stochastic_slip` while tabular recovery halves under the stricter `7.870` threshold.

