# Viva Cheatsheet — TEC-323 Term Assignment (`NPS_Assignment`, Problem 4 Track)

*Formatted one section per page for quick viva review.*

---

## Page 1 — Section I.4: Model Compression & Knowledge Distillation (`section1_compression/`)

- **Problem (1 line):** Can physically structured-pruned or knowledge-distilled MLPs match a 1.46M-parameter Fashion-MNIST teacher in accuracy, calibration, and robustness while delivering real CPU wall-clock speedups?
- **Key Formulas:**
  1. **Parameter Count & Compression Ratio:** $P = \sum_{l=1}^L (n_{\text{in}}^{(l)} n_{\text{out}}^{(l)} + n_{\text{out}}^{(l)})$, $\mathrm{CR} = P_{\text{teacher}} / P_{\text{student}}$
  2. **Distillation Loss ($T^2$ gradient scaling):** $\mathcal{L}_{\text{KD}} = \alpha\,\mathrm{CE}(y, p_s) + (1-\alpha)\,T^2\,\mathrm{KL}(p_t^T \,\|\, p_s^T)$ — because $\frac{\partial}{\partial z_s}\mathrm{KL}(p_t^T \| p_s^T) = \frac{1}{T}(p_s^T - p_t^T)$ scales by $1/T^2$ at the high-temperature limit, multiplying by $T^2$ keeps gradient magnitudes balanced.
  3. **Expected Calibration Error:** $\mathrm{ECE} = \sum_{b=1}^{15} \frac{|B_b|}{N}|\mathrm{acc}(B_b) - \mathrm{conf}(B_b)|$
- **3 Most Important Numbers (+ CSVs):**
  1. `pruned_l2_ft (50%)`: **`89.52 ± 0.25%`** test acc (`567,434` params, `2.1676 MB`) matches `teacher_finetuned` (**`89.57 ± 0.07%`**, `1,462,538` params) within noise at **`2.81×`** single-session `B=256` speedup (`0.4443 ms` vs `1.2481 ms`) — `results/compression_main.csv`, `results/latency_single_session_summary.csv`.
  2. `pruned_l2_ft (25%)`: **`89.32 ± 0.04%`** test acc (`242,762` params, **`6.02×`** compression) is the smallest model within `1%` validation accuracy of `teacher_finetuned` (`90.45%` vs `90.98%`) at **`4.76×`** `B=256` speedup (`0.2622 ms`) — `results/smallest_within_threshold.csv`, `results/latency_single_session_summary.csv`.
  3. `unstructured_ft (95% / 99%)`: **`88.52 ± 0.19%`** / **`83.47 ± 0.15%`** accuracy yields **`1.02×` / `1.00×`** `B=256` speedup (`1.2254 ms` / `1.2435 ms` vs `1.2481 ms`) and unchanged `5.5822 MB` serialized size — `results/unstructured_sparsity.csv`, `results/latency_single_session_summary.csv`.
- **1 Failed Hypothesis / Correction:** *Teacher fine-tuning confound (`compression_main.csv`):* `pruned_l2_ft` (`50%`, `25%`) initially beat the 12-epoch `teacher` (`88.62 ± 0.18%`), suggesting pruning acted as a regularizer. Running the control `teacher_finetuned` (same `5` extra FT epochs at `lr=5e-4`) raised the teacher to `89.57 ± 0.07%`, eliminating the advantage; also KD at `5%` width failed to beat `scratch` across all `(T, alpha)` pairs (`kd_param_study.csv`).
- **1 Limitation:** Evaluated only on Fashion-MNIST with dense MLPs on CPU (all models drop to `~55–57%` under `±30°` rotation), cross-session `B=256` teacher latency drifted (`1.9914 -> 1.4622 -> 1.2481 ms`), and `B=1` timings (`<0.1 ms`) sit near timer granularity.
- **Exact Commands & Runtimes:** `python3 -u main.py --quick --out-dir results_quick` (**`17.51 s`**); main stored run `python3 -u main.py --medium` (**`1055.59 s`**) + `--controls-only` (**`164.20 s`**) + `--followup` (**`433.27 s`**); tests `python3 -m unittest test_compression.py -v` (`0.13 s`).
- **Files to Explain Line-by-Line:** `models.py` (`ConfigurableMLP`, `build_student_by_width`, `analytical_param_count`), `compression.py` (`compute_neuron_keep_indices`, `build_physically_pruned_mlp`, `unstructured_prune_mlp`, `distillation_loss`), `measure.py` (`measure_memory_breakdown`, `measure_inference_latency_ms`), `experiments.py` (`run_teacher_controls`, `run_followup_experiments`), `test_compression.py`.

<div style="page-break-after: always;"></div>

---

## Page 2 — Section II.4: Residual Connections & Deep Network Performance (`section2_residual/`)

- **Problem (1 line):** When do identity skip connections ($h_{l+1} = h_l + \alpha F_l(h_l)$) fix gradient degradation in deep MLPs ($L = 5..50$), and when do they still fail or diverge?
- **Key Formulas:**
  1. **Residual Block:** $h_{l+1} = h_l + \alpha\,F_l(h_l)$, $F_l(h_l) = W_{l,2}\sigma(\mathrm{BN}(W_{l,1}h_l + b_{l,1})) + b_{l,2}$.
  2. **Backprop Identity Highway:** $\frac{\partial L}{\partial h_l} = \frac{\partial L}{\partial h_L}\prod_{k=l}^{L-1}\left(I + \alpha\frac{\partial F_k}{\partial h_k}\right)$ vs. Plain $\frac{\partial L}{\partial h_L}\prod_{k=l}^{L-1} J_k$.
  3. **Variance Propagation (He init, no BN):** $\mathrm{Var}(h_L) \approx (1 + 2\alpha^2)^L \mathrm{Var}(h_0)$ ($\alpha=1 \implies 3^L$ explosion; $\alpha=1/\sqrt{L} \implies (1+2/L)^L \le e^2 \approx 7.39$).
- **3 Most Important Numbers (+ CSVs):**
  1. Two-Spirals $L=50$ test error (`results/depth_sweep_spirals.csv`): `residual_scaled` ($\alpha=1/\sqrt{L}$) achieves **`0.00 ± 0.00%`** (`init_grad_ratio = 2.75`) and `residual+BN` **`5.00 ± 4.09%`**, outperforming `plain+BN` (**`29.12 ± 10.39%`**, `init_grad_ratio = 3.82e4`) and `plain` (**`50.00 ± 0.00%`**).
  2. Fashion-MNIST $L=50$ test error (`results/depth_sweep_fmnist.csv`): `residual_scaled` (**`17.36 ± 0.57%`**) and `residual+BN` (**`18.20 ± 1.51%`**) strongly outperform `plain+BN` (**`71.51 ± 12.00%`**) and `plain` (**`82.29 ± 7.68%`**).
  3. Naive `residual` ($\alpha=1.0$, He init, no BN) diverges (`0/3` ok, chance error `50.00%` / `90.00%`) at every depth $L \in \{5,10,20,50\}$, with `init_grad_ratio` blowing up to **`8.43e11`** (Spirals) and **`9.48e11`** (FMNIST) — `results/depth_sweep_spirals.csv`, `results/depth_sweep_fmnist.csv`.
- **1 Failed Hypothesis / Correction:** *$\alpha = 0.1$ branch-usage hypothesis (`results/alpha_usage.csv`):* Single-seed `--quick` (`n=1500`) gave `36.22%` error at `L=20`, suggesting `alpha=0.1` blocks were barely used. Over 3 `--medium` seeds (`n=2400`), `alpha=0.1` hit **`7.92 ± 7.81%`** at `L=20` (vs `30.00 ± 5.91%` at `alpha=0.0`) and **`0.00 ± 0.00%`** at `L=50` while `||alpha F(h)||/||h||` stayed **`0.138–0.143`**, showing scalar norm ratio alone does not explain convergence. *(Also `residual_zeroinit` diverged `0/3` ok at `L=50`.)*
- **1 Limitation:** Depth $L=100$ was skipped in `--medium` due to CPU compute limits; `dead_relu_diagnostics.csv`, `param_study.csv`, and `gen_subsize` are single-seed (`seed=42`); models are 64-wide MLPs rather than ConvNets.
- **Exact Commands & Runtimes:** `python3 -u main.py --quick --out-dir results_quick` (~1 min est.); stored run `python3 -u main.py --medium` (**`302.81 s`** reported / `265.59 s` CSV train sum); tests `python3 -m unittest test_residual.py -v` (**`0.08 s`**).
- **Files to Explain Line-by-Line:** `models.py` (`PlainBlock`, `ResBlock`, `DeepMLP.apply_initialization`, `forward_with_hidden`), `gradient_tools.py` (`GradientRecorder`, `measure_gradients_once`, `classify_gradient_health`, `measure_residual_branch_usage`, `measure_dead_relu_fraction`), `experiments.py` (`make_two_spirals`, `train_and_evaluate`).

<div style="page-break-after: always;"></div>

---

## Page 3 — Section III.4: Non-Stationary Reinforcement Learning (`section3_rl/`)

- **Problem (1 line):** How do tabular Q-learning, SARSA, and Deep Q-Networks compare across four exploration mechanisms when MDP goals, obstacles, reward scales, or transition dynamics change during training?
- **Key Formulas:**
  1. **Tabular Q-Learning:** $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha [r_t + \gamma(1-d_t)\max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)]$
  2. **Tabular SARSA:** $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha [r_t + \gamma(1-d_t) Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)]$
  3. **DQN Huber Loss:** $\mathcal{L}(\theta) = \mathbb{E}[\ell_\delta(y_i - Q_\theta(s,a))]$, $y_i = r + \gamma(1-d)\max_{a'} Q_{\theta^-}(s', a')$, plus UCB count bonus $c/\sqrt{N(s,a)}$.
- **3 Most Important Numbers (+ CSVs):**
  1. `wall_opens` (`results/main_comparison.csv`, $n=20$): `Q + UCB` recovers **`20/20`** in **`330 ± 117`** steps (`regret = 145.71 [138.11, 154.84]`) vs `DQN + UCB` `18/20` (`regret = 210.12 [190.52, 231.55]`).
  2. `reward_swap` (`results/main_comparison.csv`, $n=20$): `DQN + Adaptive ε` recovers **`18/20`** (`final = 10.03 ± 4.80`, `regret = 197.04`) and `Q + Adaptive ε` **`15/20`** (`regret = 172.63`), whereas `Q + UCB` recovers **`1/20`**.
  3. `stochastic_slip` oracle fix (`results/controls_oracle_check.csv`, `controls_oracle_recomputed.csv`): Finite-horizon ($H=50$) backward-DP optimum is **`8.744045`** vs discounted ($\gamma=0.95$) VI **`6.505906`**, dropping `SARSA + UCB` `10/20 -> 7/20` and `random` `2/20 -> 0/20` while `DQN + Adaptive ε` holds **`13/20`**.
- **1 Failed Hypothesis / Correction:** *Slow adaptation vs permanent trapping (`results/controls_longer_horizon.csv`):* At the original `5,000`-step budget (`2,500` post-change), `Q + ε-greedy` on `sudden_goal_move` scored only **`1/20`**, looking permanently trapped; tripling the post-change budget to `10,000` (`7,500` post-change) revealed **`20/20`** slow recovery (`4780 ± 1079` steps), whereas `Q + Boltzmann` on `reward_swap` remained **`13/20 -> 13/20`** (`did not recover even at the extended horizon`).
- **1 Limitation:** Small $8 \times 8$ discrete GridWorld with one-hot DQN inputs and single-strategy (`ε-greedy`) tuning on `tuning_layout` (which selected `Q alpha=0.55`, whereas `Q vs SARSA` rankings invert across $\alpha \in \{0.20, 0.35, 0.55\}$).
- **Exact Commands & Runtimes:** Viva demo `python3 -u main.py --demo` (~5 s); `--quick --out-dir results_quick` (**`249.95 s`**); stored `--medium` (**`1242.48 s`**) + `controls.py` (**`3752.60 s`**) + `controls_phase2.py` (**`2434.71 s`**); tests `python3 -m unittest test_rl.py -v` (**`0.68 s`**).
- **Files to Explain Line-by-Line:** `env.py` (`GridWorld`, `get_transition_outcomes`, `solve_value_iteration`, `exact_finite_horizon_optimal_return`), `agents.py` (`ExplorationPlugin` adaptive change detector, `TabularQLearning`, `TabularSARSA`, `DQNAgent`), `metrics.py` (`evaluate_greedy_policy`, `compute_adaptation_time`, `bootstrap_ci95`).

<div style="page-break-after: always;"></div>

---

## Page 4 — Section IV.4: Computational Complexity of Self-Attention (`section4_attention/`)

- **Problem (1 line):** Empirically measure wall-clock latency, peak tensor memory, and task accuracy across $O(n^2 d)$ full attention, chunked $O(n w d)$ sliding-window sparse attention, and associative $O(n d^2 / h)$ linear attention, and verify $1/\sqrt{d_k}$ scaling.
- **Key Formulas:**
  1. **Scaled Dot-Product Attention:** $\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$
  2. **Associative Kernel Linear Attention ($\phi(x)=\mathrm{elu}(x)+1$):** $\mathrm{LinAttn}(Q,K,V)_i = \frac{\phi(q_i)^\top \sum_j \phi(k_j) v_j^\top}{\phi(q_i)^\top \sum_j \phi(k_j)}$
  3. **Softmax Variance Scaling:** $q,k \sim \mathcal{N}(0, I_{d_k}) \implies \mathrm{Var}(q \cdot k) = d_k \implies \mathrm{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1$
- **3 Most Important Numbers (+ CSVs):**
  1. Empirical log-log time slopes (`results/regression_summary.csv`, `--full` $n \in [128..4096]$): `full = 2.0163` ($R^2 = 0.9992$), `sparse = 1.0079` ($R^2 = 0.9997$), `linear = 0.6871` ($R^2 = 0.9672$).
  2. Largest sequence `n=4096` (`results/benchmark.csv`): `full = 112.13 ms / 258.00 MB`, `sparse = 10.22 ms / 7.98 MB` (**`10.97×`** faster, **`32.31×`** less peak tensor memory), `linear = 2.13 ms / 4.06 MB` (**`52.65×`** faster than `full`).
  3. Unscaled $d_k=1024$ ablation (`results/ablation_scaling.csv`): softmax saturation hits **`68.16%`** of rows, and `median_row_grad_S` collapses **`135×`** (`3.09e-4` at $d_k=32$ $\to$ `2.29e-6` at $d_k=1024$).
- **1 Failed Hypothesis / Correction:** *Linear attention sub-1.0 slope & `--quick` truncation (`results/regression_summary.csv`, `results/benchmark.csv`):* Even up to $n=4096$, `linear` gives time slope **`0.6871`** (vs theoretical `1.0`) because sub-millisecond runtimes (`0.1570–0.9815 ms` for $n \le 2048$) are dispatch-overhead bound; similarly, extending `--quick` ($n \le 1024$) to `--full` ($n = 4096$) corrected `full` (`1.6107 -> 2.0163`) and `sparse` (`0.9154 -> 1.0079`) onto theory. *(Bonus: sparse `w=64` collapses to `23.83–29.69%` chance retrieval for $n \ge 64$ in `retrieval_task.csv`.)*
- **1 Limitation:** CPU-only Apple M1 evaluation (`cuda_available = False` in `results/hardware_info.json`), where `bfloat16`/`float16` slowed `full` attention by `15.74×`/`15.79×` (`93.03 / 93.33 ms` vs `5.91 ms` in `results/benchmark.csv`) due to missing CPU half-precision acceleration.
- **Exact Commands & Runtimes:** Stored **`--full`** run `python3 -u main.py --full` (**`~101 s`** inferred from `results/` file mtimes); `python3 -u main.py --quick --out-dir results_quick` (< 2 min est.); tests `python3 -m unittest test_attention.py -v` (**`0.04 s`**, `8` tests).
- **Files to Explain Line-by-Line:** `attention.py` (`full_attention`, chunked banded `sparse_attention`, associative `linear_attention`, `split_heads`/`merge_heads`/`MultiHeadAttentionLayer`, `simple_rnn_baseline`), `benchmark.py` (`measure_wall_time_ms`, `measure_memory_bytes`, `estimate_analytical_flops`), `analysis.py` (`fit_loglog`, `run_scaling_ablation`, `run_synthetic_retrieval_task`).

<div style="page-break-after: always;"></div>

---

## Page 5 — Section V.4: Neural Network Explainability (`section5_explainability/`)

- **Problem (1 line):** Build an empirical evaluation framework testing whether Grad-CAM, Vanilla Saliency, Integrated Gradients, SHAP, and LIME are faithful, perturbation-stable, model-sensitive (sanity checks), seed-consistent, and able to expose Clever Hans shortcuts.
- **Key Formulas:**
  1. **Grad-CAM:** $\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A_{ij}^k}$, $L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$
  2. **Integrated Gradients:** $\mathrm{IG}_i(x) = (x_i - x'_i)\int_0^1 \frac{\partial F(x' + \alpha(x-x'))}{\partial x_i}\,d\alpha$
  3. **SHAP Additivity (KernelSHAP efficiency):** $\phi_0 + \sum_{i=1}^F \phi_i(x) = f(x)$, plus Spearman $\rho$ (tie-averaged ranks) and Deletion/Insertion AUC.
- **3 Most Important Numbers (+ CSVs):**
  1. Baseline faithfulness rank reversal (`results/faithfulness_summary.csv`): `SmallCNN_A` `IG` Deletion AUC jumps from **`0.2126 ± 0.0008`** (`zero`, partly circular because IG uses the same zero baseline) to **`0.6067 ± 0.0160`** (`blurred`), losing to `saliency` (**`0.5088 ± 0.0089`**).
  2. Masked IG sanity check (`results/sanity_check_masked.csv`): `IG` `rand_through_conv1` Spearman drops from **`0.7422 ± 0.0035`** (all `784` pixels) to **`0.3178 ± 0.0070`** (non-background pixels only), vs `saliency` **`0.0199 ± 0.0114`** — partially failing via both background ties and input-brightness scaling.
  3. Clever Hans detection (`results/spurious_clever_hans.csv`, `results/spurious_gradcam_layers.csv`): `spurious_cnn` accuracy drops **`97.20 ± 0.33% -> 53.85 ± 1.92%`** under reversed patch; `IG` puts **`12.58 ± 0.52%`** mass on the `3×3` patch (`3.06 ± 1.99%` clean control), while `grad_cam` misses it even at `conv1` (`4.36 ± 1.27%` vs `3.31 ± 1.04%`).
- **1 Failed Hypothesis / Correction:** *Grad-CAM resolution hypothesis (`results/spurious_gradcam_layers.csv`):* Moving Grad-CAM from `14×14` `conv2` (`3.43 ± 0.65%`) up to un-pooled `28×28` `conv1` (`4.36 ± 1.27%`) still overlapped `clean_control_cnn` (`3.31 ± 1.04%`), refuting `conv2` spatial coarseness as the sole cause. *(Also unnormalized correct-vs-incorrect Deletion `0.2080` vs `0.1659` reversed under random-baseline normalization `ΔIns`: `+0.3043` vs `+0.2187`.)*
- **1 Limitation:** Spatial shift stability (`shift_1px`/`shift_2px`) compares attributions without inverse-aligning coordinates (conflating model shift-equivariance with explanation noise), and counterfactual deletion curves test OOD masked inputs on compact `28×28` CNNs.
- **Exact Commands & Runtimes:** `python3 -u main.py --quick --out-dir results_quick` (**`38.06 s`**); stored `--medium` (**`1221.88 s`**) + `--controls-only` (**`290.80 s`**) + `--control-plots-only` (~3 s est.); tests `python3 -m unittest test_explainability.py -v` (**`0.11 s`**, `5` tests).
- **Files to Explain Line-by-Line:** `explainers.py` (custom `grad_cam` hooks, `vanilla_gradient_saliency` vs Captum/SHAP/LIME), `metrics.py` (`deletion_insertion_auc`, tie-aware `spearman_rank_corr_batch`, `cascading_weight_randomization`, `tabular_topk_deletion_check`, `spurious_patch_mass`), `models.py` (`SmallCNN`, `DeeperCNN`, `TabularMLP`).

<div style="page-break-after: always;"></div>

---

## Page 6 — Section VI.4: Intelligent Agriculture & Multi-Sensor Monitoring (`section6_agriculture/`)

- **Problem (1 line):** Can 18 multi-sensor indoor climate, radiation, and canopy features predict tomato fresh biomass (`log(1+FW)` / `FW`) and a stage-derived `low_growth_alert` across unseen chambers under missingness, faults, and cost-sensitive decision thresholds?
- **Key Formulas:**
  1. **Derived Growth-Deficit Alert (train-only KNN curve):** $z_i = \frac{\log(1+\text{FW}_i) - \hat{\mu}_{\text{train}}(\text{DAS}_i)}{\max(\hat{\sigma}_{\text{train}}(\text{DAS}_i), 0.10)}$, $y_i = \mathbb{I}[z_i < q_{0.30}^{\text{train}}]$.
  2. **Masked PyTorch MLP Input:** $\tilde{\mathbf{x}}_i = [\mathbf{x}_i^{\text{scaled}} \odot \mathbf{m}_i;\, \mathbf{m}_i] \in \mathbb{R}^{2F}$, trained with class-weighted BCE ($w_+ = N_- / N_+$).
  3. **Bayes Cost-Sensitive Alert Threshold:** $\tau_{\text{theory}} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$.
- **3 Most Important Numbers (+ CSVs):**
  1. Gram-scale biomass gain over `DAS`-only (`results/controls_rf_vs_das.csv`, `controls_chamber_bootstrap_reg.csv`): `RF - das_only_gbr` `fw_g_r2` diff = **`+0.086 ± 0.083`** (**95% chamber CI `[+0.023, +0.141]`**; `RF = 0.781`, `MLP = 0.847`, `DAS-only = 0.695`).
  2. 7-chamber LOCO classification (`results/controls_chamber_bootstrap_cls.csv`, `controls_single_feature_das_summary.csv`): `RF` ROC-AUC = **`0.769 [0.633, 0.885]`**, overlapping `das_only_knn_cls` (**`0.733 [0.587, 0.848]`**) **within noise**; missingness/imputation/ablation CIs also overlap (`loco_*_summary.csv`).
  3. Cost threshold crossover (`results/controls_cost_calibrated_summary.csv`): `RF uncal (tau_theory)` beats `never_alert` point-wise at `C_FN/C_FP = 2` (`0.326` vs `0.659`) and with non-overlapping 95% chamber CIs starting at **`C_FN/C_FP = 5`** (**`0.463 [0.360, 0.578]`** vs **`1.648 [0.829, 2.543]`**).
- **1 Failed Hypothesis / Correction:** *5-seed `drop_climate` artifact & `2021 -> 2022` inversion (`results/ablations_summary.csv` -> `loco_ablations_summary.csv`, `controls_year_transfer.csv`):* The `--medium` 5-seed `drop_climate` AUC jump (`0.756 -> 0.805`) vanished under 7-chamber LOCO (`0.769 -> 0.756 [0.645, 0.863]`), showing dependent chamber partitions caused it. Moreover, `2021 -> 2022` systematic inversion (`ROC-AUC = 0.190–0.212`) persisted across all `density`/`radiation`/`climate` ablations (`0.184–0.244`).
- **1 Limitation:** Only **7 independent chambers** ($N=465$ samples) from one vertical-farm dataset (wide chamber bootstrap CIs, `low_growth_alert` is a derived stage residual rather than an external field stress label, and `cum_par`/`rad_cum_sum` correlate at $\rho \ge 0.902$ with `DAS`).
- **Exact Commands & Runtimes:** Viva demo `python3 -u main.py --demo` (~3–5 s); `--quick --out-dir results_quick` (~30–60 s est.); stored `--medium` (**`105.81 s`**) + `--controls` (**`136.08 s`**) + `--loco-sweeps` (**`123.56 s`**); tests `python3 -m unittest test_agri.py -v` (**`0.91 s`**, `6` tests).
- **Files to Explain Line-by-Line:** `data.py` (4TU auto-download, causal telemetry alignment, `derive_growth_alert_labels`, `TrainOnlyPreprocessor`), `models.py` (`CropSensorMLPNet`, `PyTorchCropMLPClassifier`), `missingness.py` (5 mechanisms + faults), `decision_support.py` (`SensorQualityGate`, `optimize_cost_threshold`), `controls.py` & `loco_sweeps.py`.
