# Section 3: Reinforcement Learning under Changing Environmental Conditions

**Course:** Neural Processing & Systems (B.Tech)

An adaptive decision-making benchmark implementing tabular **Q-learning**, **SARSA**, **Deep Q-Networks (DQN / Double DQN)**, and a **Random** baseline from scratch in PyTorch/NumPy (zero external RL agent libraries), paired with four plug-in exploration strategies (`epsilon_greedy`, `boltzmann`, `ucb`, `adaptive_epsilon`) and an exact **Value Iteration oracle** on non-stationary `8×8` GridWorlds.

## Setup

```bash
cd section3_rl
python3 -m pip install -r requirements.txt
```

## Run Instructions

1. **Unit tests:**
```bash
python3 -m unittest test_rl.py -v
```
2. **Quick run (~3.5 minutes on Apple M1 CPU, measured `216.63s`):** `5` tabular / `2` DQN seeds, `4,000` steps (`504` runs + `2×9×2 = 36` tuning runs).
```bash
python3 -u main.py --quick
```
3. **Medium run (~21 minutes on Apple M1 CPU, measured `1242.48s`):** `20` tabular / `10` DQN seeds, `5,000` steps across `5` change scenarios, `4` exploration strategies, ablations, parameter studies, and unseen generalization layouts (`2,100` evaluation runs + `81` tuning runs).
```bash
python3 -u main.py --medium
```
4. **Full run (~45–60 minutes on Apple M1 CPU):** `30` tabular / `15` DQN seeds, `8,000` steps.
```bash
python3 -u main.py --full
```
5. **Live Viva Demo (prints pre/post ASCII policy & episode trace):**
```bash
python3 -u main.py --demo
```
