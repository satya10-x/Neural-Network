# TEC-323 Neural Processing & Systems — Consolidated Term Assignment Report

> **Course:** TEC-323: Neural Processing & Systems (B.Tech)  
> **Assignment Title:** Consolidated Term Assignment Report (Sections I.4 – VI.4)  
> **Submission Archive:** `NPS_Assignment`

---

## Abstract

This report presents six reproducible empirical investigations across core neural network architectures, training dynamics, sequential adaptation, computational scaling, post-hoc explainability, and multi-sensor agricultural decision support (Problems I.4 through VI.4):

1. **Model Compression (Section I.4):** On Fashion-MNIST across 3 seeds, resolving a fine-tuning-budget confound (`teacher_finetuned` `89.57 ± 0.07%` vs. 12-epoch `teacher` `88.62 ± 0.18%`) shows that `50%`-width L2 structured pruning (`89.52 ± 0.25%`) matches the fine-tuned teacher within noise at `2.81×` single-session batched (`B=256`) speedup, and `25%`-width pruning (`6.02×` smaller) stays within `1%` validation accuracy at `4.76×` speedup, while unstructured magnitude sparsity up to `98.88%` delivers `1.00×` dense speedup and Knowledge Distillation never exceeds scratch training within `mean ± std`.
2. **Residual Connections & Depth (Section II.4):** Naive unnormalized residuals ($\alpha=1.0$, He init) diverge (`0/3` ok) at every tested depth $L \in \{5, 10, 20, 50\}$ due to exponential variance growth ($\sim 3^L$), whereas $\alpha=1/\sqrt{L}$ (`residual_scaled`) and `residual+BN` remain trainable at $L=50$ (`0.00 ± 0.00%` / `5.00 ± 4.09%` Two-Spirals; `17.36 ± 0.57%` / `18.20 ± 1.51%` Fashion-MNIST), strictly beating `plain` and `plain+BN`.
3. **Non-Stationary Reinforcement Learning (Section III.4):** Equalized `n=20` seed benchmarks with exact dynamic-programming oracles show that exploration suitability depends on change structure: `UCB` adapts fastest to newly opened shortcuts (`wall_opens`: `20/20`, `330–340` steps), change-triggered `adaptive_epsilon` leads under reward inversions (`reward_swap`: DQN `18/20`, Q `15/20`), `3×` extended horizons separate slow `ε-greedy` recovery (`1/20 -> 20/20`) from persistent non-recovery (`Q+Boltzmann` on `reward_swap`: `13/20 -> 13/20`), and exact $H=50$ backward DP (`8.744`) removes spurious stochastic-slip recoveries seen under $\gamma=0.95$ value iteration (`6.506`).
4. **Self-Attention Complexity (Section IV.4):** Benchmarking `--full` up to $n=4096$ (`10` repeats) confirms quadratic full attention (`slope = 2.0163`, `112.13 ms`, `258.00 MB`) versus linear chunked sliding-window sparse attention (`slope = 1.0079`, `10.97×` faster, `32.31×` less peak tensor memory) and kernel linear attention (`52.65×` faster, dispatch-bound slope `0.6871`), while $1/\sqrt{d_k}$ scaling prevents `68.16%` softmax saturation and `135×` median score-gradient collapse at $d_k=1024$.
5. **Neural Network Explainability (Section V.4):** No single post-hoc method succeeds on all axes: removing `zero`-baseline circularity reverses `Integrated Gradients` (`0.2126 -> 0.6067` `blurred` Deletion AUC) behind `Saliency` (`0.5088`), masking zero-tied background cuts `IG` Adebayo randomization correlation (`0.7422 -> 0.3178`, still above `Saliency` `0.0199`), and `Grad-CAM` misses a `3×3` Clever Hans shortcut (`97.20% -> 53.85%` reversed) even at `28×28` `conv1` (`4.36%` vs `3.31%` clean control).
6. **Intelligent Agriculture (Section VI.4):** Evaluating 465 Wageningen vertical-farm dwarf tomato samples strictly across **7 independent chambers** (LOCO + cluster bootstrap) reveals that multi-sensor classification gains over `DAS`-only (`RF` `0.769 [0.633, 0.885]` vs `das_only_knn_cls` `0.733 [0.587, 0.848]`) and sweep differences are **within noise**, leaving gram-scale fresh biomass regression (`RF - DAS = +0.086`, CI `[+0.023, +0.141]`) as the clear improvement, alongside cost savings starting at $C_{\text{FN}}/C_{\text{FP}}=5$ and persistent `2021->2022` systematic year inversion (`ROC-AUC ~ 0.19–0.21`).

---

## Common Introduction & Unified Experimental Protocol

Across modern neural processing systems, deploying models safely requires simultaneously understanding **capacity–efficiency trade-offs** (I.4), **architectural trainability at depth** (II.4), **adaptation under non-stationarity** (III.4), **asymptotic compute and memory scaling** (IV.4), **explanation faithfulness and shortcut vulnerability** (V.4), and **robust real-world sensor fusion under cluster shift and corruption** (VI.4).

To ensure statistical rigor and prevent confirmation bias across all six sections, every study enforces a common empirical protocol:
1. **Reproducible Seeding & Hardware Logging:** Every section fixes a root `SEED = 42` in a single place and records exact CPU/OS/Python/PyTorch metadata to `results/hardware_info.json` (`Apple M1` CPU, `cuda_available = False`, `Python 3.13.4`, `PyTorch 2.15.0`).
2. **Uncertainty & Non-Overlapping Claim Rule:** Multi-seed or multi-cluster experiments report `mean ± std` (`3` seeds in Sections I, II, V; `20` seeds per agent in Section III main comparisons; `10` repeats in Section IV `--full`; `5` splits plus `7`-chamber LOCO cluster bootstrap in Section VI). Method rankings are claimed **only when error intervals (`mean ± std` or 95% bootstrap CIs) do not overlap**; overlapping comparisons are reported explicitly as **within noise**.
3. **Zero-Leakage Tuning, Validation Selection & Controls:** Hyperparameters, preprocessors (`StandardScaler`, imputers), derived label thresholds (`derive_growth_alert_labels`), and model/decision thresholds (`smallest_within_threshold`, Grad-CAM layers, `SensorQualityGate`) are selected strictly on training/validation splits—never on test sets. Every section includes negative/reference controls (`teacher_finetuned`, `plain` vs `naive residual`, `random` agent + exact backward-DP oracle, `F.scaled_dot_product_attention` oracle, `clean_control_cnn` + random-normalized faithfulness + masked Adebayo checks, and `shuffled_label` + `DAS`-only controls).
4. **Clear Attribution & Honest Failure Reporting:** Custom from-scratch code (`[MY IMPLEMENTATION]`) is isolated from PyTorch/library calls (`[PYTORCH PRIMITIVE]` / `[LIBRARY]`), failed hypotheses and confounds are investigated with targeted controls rather than hidden, and speculative mechanistic explanations are explicitly tagged **`Hypothesis`**.
5. **Executed Modes:** Section IV ran in **`--full`** mode (`n` up to `4096`); Sections I, II, III, V, and VI ran in **`--medium`** mode supplemented by full additive control and LOCO suites (as documented in Appendix A, `--full` was not run for Sections I, II, III, V, VI due to Apple M1 CPU compute budget).

---


---

## Chapter I (Section I.4): Can a Smaller Neural Network Learn as Effectively as a Larger Network?

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section1_compression/` (Run mode: `--medium` + `--controls-only` + `--followup`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

### 1. Mathematical Formulation & Derivations

#### 1.1 Parameter Count, Compression Ratio & Memory

For an $L$-layer dense MLP with input dimension $n_{\text{in}}^{(1)}$, hidden widths $\{n_{\text{out}}^{(l)}\}$, and bias on every linear layer, total scalar parameters are:

$$P = \sum_{l=1}^{L} \big(n_{\text{in}}^{(l)} n_{\text{out}}^{(l)} + n_{\text{out}}^{(l)}\big), \qquad \mathrm{CR} = \frac{P_{\text{teacher}}}{P_{\text{student}}}.$$

In `float32` (`4` bytes/parameter), raw parameter memory is $4 P$ bytes, while analytical single-sample Multiply-Accumulates are $\mathrm{MACs} = \sum_{l=1}^L n_{\text{in}}^{(l)} n_{\text{out}}^{(l)}$ ($\approx 2\,\mathrm{MACs}$ FLOPs).

#### 1.2 Temperature-Scaled Softmax & Distillation Loss

Given student logits $z_s \in \mathbb{R}^C$ and frozen teacher logits $z_t \in \mathbb{R}^C$, softmax with temperature $T > 0$ produces softened class probabilities:

$$p_{s,i}^T = \frac{\exp(z_{s,i} / T)}{\sum_{j=1}^C \exp(z_{s,j} / T)}, \qquad p_{t,i}^T = \frac{\exp(z_{t,i} / T)}{\sum_{j=1}^C \exp(z_{t,j} / T)}.$$

The Hinton et al. (2015) Knowledge Distillation objective combines hard-label cross-entropy ($T=1$) with temperature-scaled Kullback–Leibler divergence:

$$\mathcal{L}_{\text{KD}} = \alpha\,\mathrm{CE}(y, p_s) + (1 - \alpha)\,T^2\,\mathrm{KL}(p_t^T \,\|\, p_s^T), \qquad \mathrm{KL}(p_t^T \,\|\, p_s^T) = \sum_{i=1}^C p_{t,i}^T \log\frac{p_{t,i}^T}{p_{s,i}^T}.$$

At $T = 1$ and $\alpha = 1$, $(1 - \alpha) = 0$ so $\mathcal{L}_{\text{KD}} = \mathrm{CE}(y, p_s)$ identically.

#### 1.3 Gradient Derivation & Why the KL Term Is Multiplied by $T^2$

Differentiating the unscaled KL term $\mathrm{KL}(p_t^T \,\|\, p_s^T) = \text{const} - \sum_{j=1}^C p_{t,j}^T \log p_{s,j}^T$ with respect to student logit $z_{s,i}$:

$$\frac{\partial\,\mathrm{KL}(p_t^T \,\|\, p_s^T)}{\partial z_{s,i}} = -\sum_{j=1}^C p_{t,j}^T \frac{\partial \log p_{s,j}^T}{\partial z_{s,i}}.$$

Using $\log p_{s,j}^T = \frac{z_{s,j}}{T} - \log \sum_m \exp(z_{s,m}/T)$, we have $\frac{\partial \log p_{s,j}^T}{\partial z_{s,i}} = \frac{1}{T}(\delta_{ij} - p_{s,i}^T)$. Substituting and using $\sum_{j=1}^C p_{t,j}^T = 1$:

$$\frac{\partial\,\mathrm{KL}(p_t^T \,\|\, p_s^T)}{\partial z_{s,i}} = -\frac{1}{T}\left(p_{t,i}^T - p_{s,i}^T \sum_{j=1}^C p_{t,j}^T\right) = \frac{1}{T}\big(p_{s,i}^T - p_{t,i}^T\big).$$

For large temperature $T$ (and zero-meaned logits $\sum_j z_j = 0$), expanding $e^{z_i/T} \approx 1 + z_i / T$ gives:

$$p_{s,i}^T \approx \frac{1 + z_{s,i}/T}{C} \implies \frac{1}{T}\big(p_{s,i}^T - p_{t,i}^T\big) \approx \frac{z_{s,i} - z_{t,i}}{C T^2}.$$

Thus the unscaled KL gradient shrinks by **$1 / T^2$** relative to the hard-label cross-entropy gradient $(p_{s,i} - y_i)$. Multiplying the KL term by **$T^2$** cancels this $1/T^2$ attenuation and keeps soft-target and hard-target gradient magnitudes balanced across temperatures.

---

### 2. Experimental Setup & Datasets

1. **Dataset (`load_fashion_mnist_splits`):** Zalando Research Fashion-MNIST (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`) via `torchvision`. The full 60,000-image training set is split stratified into **`54,000` train** and **`6,000` validation** samples, evaluated on the full **`10,000`-sample test set**, with 784 flattened pixels normalized via `(pixel/255 - 0.2860) / 0.3530`.
2. **Corrupted Generalization Sets (`build_generalization_test_sets`):** Built from clean `[0, 1]` test images prior to normalization (never used in training): Gaussian noise ($\sigma \in \{0.10, 0.25, 0.40\}$), random rotation ($\pm 15^\circ, \pm 30^\circ$), and brightness/contrast shift (`contrast=1.4`, `brightness=+0.20`, clamped to `[0, 1]`).
3. **Architectures, Students & Teacher Controls:**
   - **Teacher Controls (`100%`, `784-1024-512-256-10`, `1,462,538` params, `5.5822 MB`):**
     - `teacher` (original baseline): `12` epochs at Adam `lr = 1e-3`.
     - `teacher_finetuned`: trained `12`-epoch `teacher` given the **same `5` extra fine-tuning epochs at `lr = 5e-4`** that `pruned_l2_ft` received (`17` epochs total).
     - `teacher_long`: trained from initialization for `20` epochs at `lr = 1e-3` (`--full` training budget).
   - **Width Students (`50%, 25%, 10%, 5%`):** `scratch` (hard CE, `12` epochs, `lr = 1e-3`), `pruned_l2_ft` (structured L2-norm neuron pruning of the `12`-epoch `teacher` into a physically smaller dense MLP + `5` epochs fine-tuning at `lr = 5e-4`), `distilled` (KD from `teacher` with `T=4.0, alpha=0.5`, `12` epochs), and `pruned_distilled` (L2 structured prune + `5` epochs KD fine-tuning at `lr = 5e-4`).
   - **Unstructured Pruning:** Global magnitude pruning at `50%, 70%, 90%, 95%, 99%` sparsity (zero-shot and `4`-epoch masked fine-tuning at `lr = 5e-4`).
   - **5%-Width Follow-Up Hypothesis Controls (`kd_param_study.csv`):** `hyp_5pct_ft_20ep` (`pruned_l2_ft` at `5%` with `20` FT epochs at `lr = 5e-4`) and `hyp_5pct_kd_grid` (`distilled` at `5%` across $T \in \{2, 4, 8\}$ and $\alpha \in \{0.1, 0.5, 0.9\}$).
4. **Hardware, Mode & Runtime (`results/hardware_info.json`):** Mode **`medium`**, Darwin `24.6.0` (`arm64`), Apple M1 CPU (8 logical cores, `torch_num_threads = 4`), `cuda_available = False`, Python `3.13.4`, PyTorch `2.15.0`, 3 seeds (`42, 43, 44`). All 5 unit tests in `test_compression.py` passed (`0.126s`); `--quick` finished in `17.51s`, `--medium` (`132` runs) in **`1055.59s` (`17m 36s`)**, `--medium --controls-only` (`6` teacher controls) in **`164.20s` (`2m 44s`)**, and `--medium --followup` (`3` seeds `teacher_finetuned` generalization, `30` 5%-width hypothesis runs, `5`-round single-session latency, and re-plotted PNGs) in **`433.27s` (`7m 13s`)**.
5. **Memory & Latency Protocol (`measure.py`, `latency_single_session.csv`):** We do **not** use `tracemalloc` for tensor memory (it misses C++ ATen buffers); instead we report `param_bytes`, `act_bytes_b256`, and `profiler_bytes_b256` (`torch.profiler`). Notice that across separate runs, identical `100%`-width dense teachers drifted from `1.9914 ms` (`--medium` sweep) to `1.4622 ms` (`--controls-only`) to `1.2481 ms` (`--followup` single-session). To eliminate cross-session drift, **`latency_single_session.csv` re-measures all `24` models (`teacher`, `teacher_finetuned`, `teacher_long`, `scratch`, `pruned_l2_ft`, `distilled`, `pruned_distilled` at all widths, plus `unstructured_ft` at `50%–99%`) in ONE Python process**, interleaved in randomized order across **`5` rounds** (`warmup = 5`, `repeats = 25` per round). We report both IQRs and round-to-round spreads (`max - min` across the 5 rounds). Because `B=1` timings (`0.0337–0.0798 ms`) fall below `0.1 ms` near timer granularity, all speedup comparisons use **`B=256` single-session medians relative to `teacher_finetuned` (`1.2481 ms`, spread `0.1568 ms`)**, and differences smaller than the round-to-round spread are never claimed as speedups. *(Note: `compression_main.csv` and `smallest_within_threshold.csv` on disk still retain the earlier cross-session latency columns; Tables 3.2–3.4 below use the unified `latency_single_session_summary.csv` timings.)*

---

### 3. Results

#### 3.1 Main Compression, Teacher Controls & Quality (`results/compression_main.csv`, 3 Seeds `mean ± std`)

| Width | Method | Params | Size (MB) | MACs | Prof. Mem B=256 (KB) | Val Acc (% ± std) | Test Acc (% ± std) | Macro-F1 (%) | Test NLL | ECE |
| :---: | :--- | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 100% | `teacher` (12 ep) | 1,462,538 | 5.5822 | 1,460,736 | 1,802 | 90.17 ± 0.43 | 88.62 ± 0.18 | 88.56 | 0.3771 | 0.0442 |
| 100% | `teacher_finetuned` (12+5 FT) | 1,462,538 | 5.5822 | 1,460,736 | 1,802 | **90.98 ± 0.19** | **89.57 ± 0.07** | **89.57** | 0.4452 | 0.0576 |
| 100% | `teacher_long` (20 ep) | 1,462,538 | 5.5822 | 1,460,736 | 1,802 | 90.61 ± 0.45 | 89.24 ± 0.25 | 89.22 | 0.4395 | 0.0571 |
| 50% | `scratch` | 567,434 | 2.1676 | 566,528 | 906 | 90.11 ± 0.45 | 88.52 ± 0.56 | 88.53 | 0.3631 | 0.0395 |
| 50% | `pruned_l2_ft` | 567,434 | 2.1676 | 566,528 | 906 | 90.72 ± 0.18 | 89.52 ± 0.25 | 89.51 | 0.3908 | 0.0514 |
| 50% | `distilled` | 567,434 | 2.1676 | 566,528 | 906 | 90.63 ± 0.22 | 88.91 ± 0.17 | 88.84 | 0.3653 | 0.0419 |
| 50% | `pruned_distilled` | 567,434 | 2.1676 | 566,528 | 906 | 90.85 ± 0.52 | 89.40 ± 0.26 | 89.38 | 0.3528 | 0.0379 |
| 25% | `scratch` | 242,762 | 0.9290 | 242,304 | 458 | 89.65 ± 0.61 | 88.52 ± 0.38 | 88.45 | 0.3490 | 0.0377 |
| 25% | `pruned_l2_ft` | 242,762 | 0.9290 | 242,304 | 458 | 90.45 ± 0.14 | 89.32 ± 0.04 | 89.33 | 0.3297 | 0.0334 |
| 25% | `distilled` | 242,762 | 0.9290 | 242,304 | 458 | 90.14 ± 0.14 | 88.64 ± 0.33 | 88.60 | 0.3742 | 0.0429 |
| 25% | `pruned_distilled` | 242,762 | 0.9290 | 242,304 | 458 | 90.24 ± 0.22 | 88.87 ± 0.27 | 88.83 | 0.3631 | 0.0418 |
| 10% | `scratch` | 86,945 | 0.3349 | 86,756 | 189 | 89.21 ± 0.25 | 87.80 ± 0.51 | 87.72 | 0.3523 | 0.0307 |
| 10% | `pruned_l2_ft` | 86,945 | 0.3349 | 86,756 | 189 | 89.16 ± 0.18 | 87.82 ± 0.20 | 87.74 | 0.3445 | 0.0124 |
| 10% | `distilled` | 86,945 | 0.3349 | 86,756 | 189 | 89.11 ± 0.27 | 87.57 ± 0.31 | 87.51 | 0.4124 | 0.0509 |
| 10% | `pruned_distilled` | 86,945 | 0.3349 | 86,756 | 189 | 88.47 ± 0.54 | 87.00 ± 0.30 | 86.94 | 0.4278 | 0.0516 |
| 5% | `scratch` | 41,878 | 0.1629 | 41,778 | 100 | 88.69 ± 0.16 | 87.22 ± 0.38 | 87.21 | 0.3601 | 0.0194 |
| 5% | `pruned_l2_ft` | 41,878 | 0.1629 | 41,778 | 100 | 87.04 ± 0.64 | 85.36 ± 0.44 | 85.41 | 0.4076 | **0.0083** |
| 5% | `distilled` | 41,878 | 0.1629 | 41,778 | 100 | 88.39 ± 0.39 | 86.62 ± 0.13 | 86.55 | 0.4427 | 0.0540 |
| 5% | `pruned_distilled` | 41,878 | 0.1629 | 41,778 | 100 | 85.74 ± 0.88 | 83.92 ± 0.61 | 83.80 | 0.5203 | 0.0667 |

*(Exact `param_bytes` is `4 * total_params`, e.g., `5,850,152 B` teacher vs `167,512 B` at `5%`; `act_bytes_b256` drops from `2,648,064 B` teacher to `905,216 B` at `5%`.)*

#### 3.2 Single-Session Interleaved Latency Benchmark (`results/latency_single_session_summary.csv`, 5 Randomized Rounds)

| Model Group / Width | Method | Params | B=1 Med (ms) | B=1 Mean IQR (ms) | B=1 Spread (ms) | B=256 Med (ms) | B=256 Mean IQR (ms) | B=256 Spread (ms) | B=256 Speedup vs `teacher_finetuned` |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100% | `teacher` | 1,462,538 | 0.0734 | 0.0007 | 0.0006 | 1.2270 | 0.1319 | 0.0593 | 1.02× *(within spread)* |
| 100% | `teacher_finetuned` | 1,462,538 | 0.0798 | 0.0009 | 0.0005 | 1.2481 | 0.1583 | 0.1568 | **1.00× (ref)** |
| 100% | `teacher_long` | 1,462,538 | 0.0740 | 0.0028 | 0.0005 | 1.2806 | 0.1694 | 0.1140 | 0.97× *(within spread)* |
| 50% | `scratch` | 567,434 | 0.0481 | 0.0003 | 0.0004 | 0.4585 | 0.0589 | 0.0363 | **2.72×** |
| 50% | `pruned_l2_ft` | 567,434 | 0.0480 | 0.0006 | 0.0002 | 0.4443 | 0.0447 | 0.0365 | **2.81×** |
| 50% | `distilled` | 567,434 | 0.0480 | 0.0004 | 0.0002 | 0.4535 | 0.0375 | 0.0355 | **2.75×** |
| 50% | `pruned_distilled` | 567,434 | 0.0480 | 0.0003 | 0.0002 | 0.4437 | 0.0409 | 0.0145 | **2.81×** |
| 25% | `scratch` | 242,762 | 0.0399 | 0.0003 | 0.0002 | 0.2526 | 0.0437 | 0.0446 | **4.94×** |
| 25% | `pruned_l2_ft` | 242,762 | 0.0399 | 0.0003 | 0.0002 | 0.2622 | 0.0224 | 0.0382 | **4.76×** |
| 25% | `distilled` | 242,762 | 0.0399 | 0.0004 | 0.0003 | 0.2358 | 0.0261 | 0.0525 | **5.29×** |
| 25% | `pruned_distilled` | 242,762 | 0.0400 | 0.0003 | 0.0003 | 0.2597 | 0.0247 | 0.0240 | **4.81×** |
| 10% | `scratch` | 86,945 | 0.0356 | 0.0003 | 0.0002 | 0.1367 | 0.0068 | 0.0253 | **9.13×** |
| 10% | `pruned_l2_ft` | 86,945 | 0.0356 | 0.0004 | 0.0002 | 0.1362 | 0.0081 | 0.0256 | **9.16×** |
| 10% | `distilled` | 86,945 | 0.0357 | 0.0011 | 0.0016 | 0.1118 | 0.0058 | 0.0251 | **11.16×** |
| 10% | `pruned_distilled` | 86,945 | 0.0356 | 0.0003 | 0.0002 | 0.1113 | 0.0054 | 0.0348 | **11.21×** |
| 5% | `scratch` | 41,878 | 0.0339 | 0.0008 | 0.0006 | 0.0809 | 0.0073 | 0.0310 | **15.43×** |
| 5% | `pruned_l2_ft` | 41,878 | 0.0339 | 0.0004 | 0.0003 | 0.0807 | 0.0017 | 0.0006 | **15.47×** |
| 5% | `distilled` | 41,878 | 0.0337 | 0.0004 | 0.0002 | 0.0806 | 0.0075 | 0.0201 | **15.49×** |
| 5% | `pruned_distilled` | 41,878 | 0.0339 | 0.0003 | 0.0001 | 0.0807 | 0.0046 | 0.0310 | **15.47×** |

*(Within any fixed student width—e.g. `25%` (`0.2358–0.2622 ms`, spread up to `0.0525 ms`) or `10%` (`0.1113–0.1367 ms`, spread up to `0.0348 ms`)—differences between methods are smaller than or equal to the round-to-round spread and are not claimed as real runtime differences, since all four methods execute identically shaped dense GEMMs.)*

#### 3.3 Smallest Models Within 1% and 2% of Teacher (Validation-Selected, `results/smallest_within_threshold.csv`)

We select the smallest candidate on **validation accuracy** (`val_accuracy`), then report its **test accuracy** and **single-session `B=256` speedup vs `teacher_finetuned`**:

| Reference Teacher (Val / Test) | Threshold (on Val) | Chosen Model | Val Acc (% ± std) | Test Acc (% ± std) | Params (CR) | Size (MB) | Single-Sess B=256 (ms, Spread) | B=256 Speedup vs `teacher_finetuned` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher` (`90.17%` / `88.62%`) | Within 1% | `scratch` (`w = 10%`) | 89.21 ± 0.25 | **87.80 ± 0.51** | 86,945 (16.82×) | 0.3349 | 0.1367 (0.0253) | **9.13×** |
| `teacher` (`90.17%` / `88.62%`) | Within 2% | `scratch` (`w = 5%`) | 88.69 ± 0.16 | **87.22 ± 0.38** | 41,878 (34.92×) | 0.1629 | 0.0809 (0.0310) | **15.43×** |
| `strongest_teacher`: `teacher_finetuned` (`90.98%` / `89.57%`) | Within 1% | `pruned_l2_ft` (`w = 25%`) | 90.45 ± 0.14 | **89.32 ± 0.04** | 242,762 (6.02×) | 0.9290 | 0.2622 (0.0382) | **4.76×** |
| `strongest_teacher`: `teacher_finetuned` (`90.98%` / `89.57%`) | Within 2% | `scratch` (`w = 10%`) | 89.21 ± 0.25 | **87.80 ± 0.51** | 86,945 (16.82×) | 0.3349 | 0.1367 (0.0253) | **9.13×** |

![Accuracy vs parameters Pareto curve](../section1_compression/results/plot_accuracy_vs_params.png)
*Figure 1: Test accuracy (`mean ± std`) vs total parameters with `teacher_finetuned` (`89.57%`, red star and `-1% / -2%` reference lines) alongside the original `12`-epoch `teacher` (`88.62%`, hollow star).*

![Latency vs parameters](../section1_compression/results/plot_latency_vs_params.png)
*Figure 2: Single-session interleaved latency (`5` rounds, `median ± std` across rounds, `--medium --followup`, `3` seeds) vs parameters with `teacher_finetuned` reference line (`0.080 ms` at `B=1`, `1.248 ms` at `B=256`). All `B=1` values lie below the `0.1 ms` timer-granularity floor.*

![Accuracy vs serialized size](../section1_compression/results/plot_accuracy_vs_size_mb.png)
*Figure 3: Test accuracy vs serialized `state_dict` size (`--medium`, `3` seeds; `5.5822 MB` `12`-epoch `teacher` reference at `88.62%` down to `0.1629 MB` at `5%`).*

![Learning curves](../section1_compression/results/plot_learning_curves.png)
*Figure 4: Validation accuracy (left) and training loss (right) curves for seed `42` (`12`-epoch sweep).*

#### 3.4 Unstructured Magnitude Sparsity (`results/unstructured_sparsity.csv` + Single-Session Latency)

Accuracy (`mean ± std`, 3 seeds) comes from `unstructured_sparsity.csv`; single-session dense latencies (`5` rounds) come from `latency_single_session_summary.csv`:

| Target Sparsity | Actual Sparsity | Non-Zero Params | Size (MB) | Zero-Shot Acc (% ± std) | Masked-FT Acc (% ± std) | Sess B=1 Med (ms, Spread) | Sess B=256 Med (ms, Spread) | Speedup vs `teacher_finetuned` |
| :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% (`teacher` / `teacher_finetuned`*) | 0.00% | 1,462,538 | 5.5822 | 88.62 ± 0.18* | 89.57 ± 0.07 | 0.0798 (0.0005) | 1.2481 (0.1568) | 1.00× (ref) |
| 50% | 49.94% | 732,170 | 5.5822 | 88.34 ± 0.25 | 89.81 ± 0.26 | 0.0761 (0.0023) | 1.2278 (0.0884) | 1.02× *(within spread)* |
| 70% | 69.91% | 440,023 | 5.5822 | 87.40 ± 0.76 | 89.88 ± 0.30 | 0.0765 (0.0015) | 1.2647 (0.1084) | 0.99× *(within spread)* |
| 90% | 89.89% | 147,876 | 5.5822 | 69.65 ± 4.01 | 89.60 ± 0.02 | 0.0743 (0.0005) | 1.2298 (0.0749) | 1.01× *(within spread)* |
| 95% | 94.88% | 74,839 | 5.5822 | 50.42 ± 6.74 | 88.52 ± 0.19 | 0.0755 (0.0004) | 1.2254 (0.0839) | 1.02× *(within spread)* |
| 99% | 98.88% | 16,409 | 5.5822 | 16.72 ± 1.00 | 83.47 ± 0.15 | 0.0748 (0.0003) | 1.2435 (0.1748) | 1.00× *(within spread)* |

*(Row 0% shows 12-ep `teacher` `88.62 ± 0.18%` in the Zero-Shot column from `unstructured_sparsity.csv`, paired with `teacher_finetuned` `89.57 ± 0.07%` and single-session latencies as the fine-tuned reference. All `unstructured_ft` latencies at `B=256`, `1.2254–1.2647 ms`, sit squarely within the `0.1568 ms` round-to-round spread of `teacher_finetuned`. Accuracy-wise, `50%` (`89.81 ± 0.26%`), `70%` (`89.88 ± 0.30%`), and `90%` (`89.60 ± 0.02%`) are **within noise** of `teacher_finetuned` (`89.57 ± 0.07%`).)*

![Unstructured sparsity vs accuracy and latency](../section1_compression/results/plot_sparsity_acc_latency.png)
*Figure 5: Unstructured magnitude pruning (`--medium`, `3` seeds) retains accuracy near the 12-ep `teacher` (`88.62%` plotted at `0%`) up to `95%` sparsity (`88.52 ± 0.19%`, `-1.05%` vs `teacher_finetuned` `89.57%`) after masked fine-tuning while zero-shot pruning collapses above `70%`. Right: single-session dense CPU latency stays flat along the `teacher_finetuned` `B=256` reference line (`1.248 ms`) up to `98.88%` sparsity.*

#### 3.5 Parameter Studies, Ablations & 5%-Width Hypothesis Tests (`results/kd_param_study.csv`, `results/ablations.csv`, 3 Seeds)

- **KD Grid at `w=25%`:** Accuracy spans `87.90 ± 0.09%` (`T=8, alpha=0.1`) to `88.83 ± 0.23%` (`T=4, alpha=0.9`); fine-tuning `pruned_l2_ft (25%)` from `1 -> 3 -> 6 -> 10` epochs rises from `88.54 ± 0.09% -> 88.87 ± 0.36% -> 89.12 ± 0.16% -> 89.22 ± 0.27%`.
- **Pairwise Ablation Rankings (`ablations.csv`, checking 3-seed `mean ± std` interval overlap; note that with `n = 3`, wider 95% t-intervals overlap on some marginal pairs such as `25%` L2 vs Random, `5%` scratch vs distilled, and `distilled_soft_only`):**
  - **Fine-tuning removal:** `pruned_l2_ft` (`89.32 ± 0.04%` at `25%`, `87.82 ± 0.20%` at `10%`) **strictly beats** `pruned_l2_no_ft` (`50.26 ± 2.00%` at `25%`, `16.65 ± 4.62%` at `10%`).
  - **L2 vs. Random pruning (`+FT`):** `pruned_l2_ft` **strictly beats** `pruned_random_ft` at both `w=25%` (`89.32 ± 0.04%` vs `88.68 ± 0.38%`) and `w=10%` (`87.82 ± 0.20%` vs `86.87 ± 0.18%`).
  - **Distilled vs. Scratch (`T=4, alpha=0.5`):** `w=50%` (`88.91 ± 0.17%` vs `88.52 ± 0.56%`), `w=25%` (`88.64 ± 0.33%` vs `88.52 ± 0.38%`), and `w=10%` (`87.57 ± 0.31%` vs `87.80 ± 0.51%`) are all **within noise**; at `w=5%`, `scratch` (`87.22 ± 0.38%`) **strictly beats** `distilled` (`86.62 ± 0.13%`).
  - **Soft targets only (`alpha=0, T=4`):** `distilled_soft_only` (`87.82 ± 0.19%` at `25%`, `86.74 ± 0.17%` at `10%`) **strictly trails** both `distilled` (`88.64 ± 0.33%`, `87.57 ± 0.31%`) and `scratch` (`88.52 ± 0.38%`, `87.80 ± 0.51%`).
- **Testing the Two Open Hypotheses at `w = 5%` (`41,878` params, `kd_param_study.csv`, 3 seeds):**
  1. **Hypothesis (a) — Longer fine-tuning (`hyp_5pct_ft_20ep`):** Giving `pruned_l2_ft (5%)` `20` FT epochs instead of `5` raises test accuracy from `85.36 ± 0.44%` (`val = 87.04 ± 0.64%`, `ECE = 0.0083`) to **`87.27 ± 0.48%`** (`val = 89.10 ± 0.32%`, `ECE = 0.0226`). Because the `mean ± std` intervals (`[84.92, 85.80]` vs `[86.79, 87.75]`) do not overlap, this **refutes `5` FT epochs being near convergence**: `20` FT epochs recovers `+1.91%` and lands **within noise** of `scratch (5%)` (`87.22 ± 0.38%`).
  2. **Hypothesis (b) — KD `(T, alpha)` sweep at `5%` (`hyp_5pct_kd_grid`):** Across $T \in \{2, 4, 8\}$ and $\alpha \in \{0.1, 0.5, 0.9\}$:

| `5%` KD Setting | Val Acc (% ± std) | Test Acc (% ± std) | ECE (± std) | Comparison vs `scratch (5%)` (`87.22 ± 0.38%`) |
| :---: | :---: | :---: | :---: | :--- |
| `T=2, alpha=0.1` | 88.40 ± 0.11 | 86.41 ± 0.11 | 0.0556 ± 0.0032 | Strictly below `scratch` |
| `T=2, alpha=0.5` | 88.90 ± 0.38 | 86.98 ± 0.12 | 0.0454 ± 0.0033 | Within noise |
| `T=2, alpha=0.9` | 88.86 ± 0.06 | **87.26 ± 0.24** | 0.0290 ± 0.0032 | Within noise |
| `T=4, alpha=0.1` | 87.68 ± 0.47 | 86.04 ± 0.17 | 0.0648 ± 0.0033 | Strictly below `scratch` |
| `T=4, alpha=0.5` | 88.39 ± 0.39 | 86.62 ± 0.13 | 0.0540 ± 0.0047 | Strictly below `scratch` |
| `T=4, alpha=0.9` | 88.81 ± 0.21 | 86.86 ± 0.03 | 0.0409 ± 0.0030 | Within noise |
| `T=8, alpha=0.1` | 87.21 ± 0.48 | 85.46 ± 0.29 | 0.0685 ± 0.0053 | Strictly below `scratch` |
| `T=8, alpha=0.5` | 87.87 ± 0.35 | 86.11 ± 0.15 | 0.0597 ± 0.0056 | Strictly below `scratch` |
| `T=8, alpha=0.9` | 88.54 ± 0.32 | 86.70 ± 0.12 | 0.0441 ± 0.0045 | Strictly below `scratch` |

At fixed temperature, higher $\alpha$ strictly or monotonically raises accuracy (`T=2, alpha=0.9`: `87.26 ± 0.24%` strictly beats `T=2, alpha=0.1`: `86.41 ± 0.11%`); at fixed $\alpha$, higher $T$ monotonically lowers accuracy. No `(T, alpha)` pair beats `scratch (5%)` (`87.22 ± 0.38%`), remaining **consistent with the capacity-gap hypothesis**.

![KD heatmap and fine-tuning epochs](../section1_compression/results/plot_kd_heatmap.png)
*Figure 6: Left: `(T, alpha)` accuracy heatmap on `25%` student (`T=4, alpha=0.9` peaks at `88.83 ± 0.23%`). Right: Accuracy vs fine-tuning epochs after L2 pruning (`25%`).*

![Ablation bar chart](../section1_compression/results/plot_ablations.png)
*Figure 7: Compression and distillation ablations (`mean ± std` across 3 seeds) at `25%` and `10%` student widths.*

#### 3.6 Generalization Under Unseen Corruptions (`results/generalization.csv`, 3 Seeds `mean ± std`)

| Model (Width) | Clean (%) | Noise 0.10 (%) | Noise 0.25 (%) | Noise 0.40 (%) | Rot ±15° (%) | Rot ±30° (%) | Bright/Contrast (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher_finetuned` (100%) | **89.57 ± 0.07** | **88.71 ± 0.08** | **83.85 ± 0.09** | 74.38 ± 0.93 | 74.31 ± 0.67 | 54.95 ± 0.96 | **88.87 ± 0.34** |
| `teacher` (100%, 12 ep) | 88.62 ± 0.18 | 87.83 ± 0.03 | 83.64 ± 0.34 | 75.23 ± 1.76 | 74.70 ± 0.71 | 55.03 ± 1.27 | 87.99 ± 0.18 |
| `pruned_l2_ft` (50%) | 89.52 ± 0.25 | 88.48 ± 0.35 | 83.56 ± 0.43 | 73.74 ± 0.22 | 74.66 ± 0.54 | 55.41 ± 0.30 | 88.76 ± 0.39 |
| `scratch` (25%) | 88.52 ± 0.38 | 87.65 ± 0.39 | 82.97 ± 0.47 | 73.90 ± 1.51 | 74.25 ± 0.60 | 55.77 ± 0.44 | 88.12 ± 0.50 |
| `pruned_l2_ft` (25%) | 89.32 ± 0.04 | 88.38 ± 0.08 | 83.30 ± 0.18 | 73.15 ± 0.90 | 74.59 ± 0.22 | 54.71 ± 0.18 | **88.89 ± 0.10** |
| `distilled` (25%) | 88.64 ± 0.33 | 87.72 ± 0.20 | 82.55 ± 0.29 | 73.47 ± 1.33 | 73.98 ± 1.24 | 54.05 ± 1.31 | 88.10 ± 0.19 |
| `pruned_l2_ft` (10%) | 87.82 ± 0.20 | 87.16 ± 0.18 | 83.16 ± 0.23 | **75.82 ± 0.86** | **75.18 ± 1.03** | **56.90 ± 0.71** | 87.34 ± 0.29 |

Comparing pruned models directly against **`teacher_finetuned`**:
- `pruned_l2_ft (50%)` is **within noise** of `teacher_finetuned` on **every single shift** (`clean` `89.52 ± 0.25%` vs `89.57 ± 0.07%`; `noise_0.10` `88.48 ± 0.35%` vs `88.71 ± 0.08%`; `noise_0.25` `83.56 ± 0.43%` vs `83.85 ± 0.09%`; `noise_0.40` `73.74 ± 0.22%` vs `74.38 ± 0.93%`; `rot_15` `74.66 ± 0.54%` vs `74.31 ± 0.67%`; `rot_30` `55.41 ± 0.30%` vs `54.95 ± 0.96%`; `bright_contrast` `88.76 ± 0.39%` vs `88.87 ± 0.34%`).
- `pruned_l2_ft (25%)` matches `teacher_finetuned` **within noise** on `noise_0.40`, `rot_15`, `rot_30`, and `bright_contrast` (`88.89 ± 0.10%` vs `88.87 ± 0.34%`), and trails slightly (non-overlapping) on `clean` (`-0.25%`), `noise_0.10` (`-0.33%`), and `noise_0.25` (`-0.55%`). Its earlier apparent lead over the `12`-epoch `teacher` on `clean`, `noise_0.10`, and `bright_contrast` disappears against `teacher_finetuned`.
- `pruned_l2_ft (10%)` matches `teacher_finetuned` **within noise** on `noise_0.40` (`75.82 ± 0.86%` vs `74.38 ± 0.93%`) and `rot_15` (`75.18 ± 1.03%` vs `74.31 ± 0.67%`), and sits slightly above on `rot_30` (`56.90 ± 0.71%` vs `54.95 ± 0.96%`, both near ~`55–57%`).

![Generalization under shifts](../section1_compression/results/plot_generalization.png)
*Figure 8: Robustness under Gaussian noise (left) and rotation / brightness-contrast shifts (right), now including `teacher_finetuned` alongside the `12`-epoch `teacher` and `25%` students.*

---

### 4. Critical Analysis

1. **Single-Session Latency & Zero Speedup from Unstructured Sparsity:**  
   Within one randomized, interleaved 5-round session (`latency_single_session_summary.csv`), `unstructured_ft` models (`50%–99%` sparsity) run in `1.2254–1.2647 ms` at `B=256` (`0.99×–1.02×` vs `teacher_finetuned` `1.2481 ms`, spread `0.1568 ms`), showing **zero speedup** because weights remain stored and multiplied as dense matrices. Physically shrinking dense dimensions yields true `B=256` speedups of **`2.72×–2.81×`** (`50%`), **`4.76×–5.29×`** (`25%`), **`9.13×–11.21×`** (`10%`), and **`15.43×–15.49×`** (`5%`). Speedup variations across methods at identical width (`e.g., 4.76×–5.29×` at `25%`) lie inside the `0.024–0.053 ms` round-to-round spread.
2. **Why `pruned_l2_ft` Beat the Original `12`-Epoch Teacher — Training-Budget Confound Resolved:**  
   - In Table 3.1, `pruned_l2_ft` (`50%` and `25%`) beat the `12`-epoch `teacher` (`88.62 ± 0.18%`), but `pruned_l2_ft` received **`5` extra fine-tuning epochs at `lr = 5e-4`** (`17` epochs total).
   - Giving the unpruned teacher those same `5` extra FT epochs at `lr = 5e-4` (`teacher_finetuned`) raises test accuracy to **`89.57 ± 0.07%`** (`val = 90.98 ± 0.19%`), and `20` epochs at `1e-3` (`teacher_long`) reaches **`89.24 ± 0.25%`**.
   - Compared against `teacher_finetuned` (`89.57 ± 0.07%`), **`pruned_l2_ft (50%)` (`89.52 ± 0.25%`) is within noise** on clean accuracy and on every generalization corruption, while **`pruned_l2_ft (25%)` (`89.32 ± 0.04%`) is strictly below `teacher_finetuned`**. Thus, the apparent gain over the `12`-epoch teacher came from the extra fine-tuning schedule rather than pruning outperforming a properly converged full-size network.
3. **Why Extreme `5%` Compression Fails Under `5`-Epoch Pruning and Heavy KD:**  
   Our targeted `5%`-width controls directly test both earlier hypotheses:
   - Giving `pruned_l2_ft (5%)` `20` FT epochs recovers `+1.91%` (`85.36 ± 0.44% -> 87.27 ± 0.48%`), matching `scratch (5%)` (`87.22 ± 0.38%`) **within noise**.
   - Sweeping `(T, alpha)` at `5%` shows soft-target-heavy settings degrade accuracy (`T=8, alpha=0.1` drops to `85.46 ± 0.29%`), whereas emphasizing hard labels (`T=2, alpha=0.9`, `87.26 ± 0.24%`) merely recovers parity (`within noise`) with `scratch (5%)` — consistent with the **capacity-gap hypothesis** where a `35×`-smaller student cannot exploit high-temperature teacher dark knowledge beyond what hard labels already provide.

#### Limitations

1. **Cross-session CPU timing drift:** Measured `B=256` latency of the identical dense teacher drifted across separate invocations (`1.9914 ms` in `--medium`, `1.4622 ms` in `--controls-only`, `1.2481 ms` in `--followup`) due to CPU thermal/background load variance, and `B=1` timings (`< 0.1 ms`) sit near timer granularity. Interleaving models in a single session controlled within-session drift (`B=256` spread `0.0006–0.1748 ms` across 5 rounds; `B=1` spread `0.0001–0.0023 ms`).
2. **Scope:** Single dataset (Fashion-MNIST), dense MLPs only (all drop to `~55–57%` under `±30°` rotation), CPU only, and `--medium` `12`-epoch student training (`teacher_long` tested `20` epochs only at `100%` width; `5%` FT tested `20` epochs at `5%`).

---

### 5. Conclusion

**Can a smaller neural network learn as effectively as a larger network?**  
**Yes — up to `2×` compression (`50%` width) it matches our strongest fine-tuned teacher within noise across both clean accuracy and unseen corruptions, and at `6×–17×` compression it stays within `1%–2%` validation accuracy with `4.8×–9.1×` measured batched CPU speedups.** Across 3 seeds on Fashion-MNIST, `teacher_finetuned` (`89.57 ± 0.07%` test, `90.98 ± 0.19%` val) shows that the earlier lead of `pruned_l2_ft` over the `12`-epoch `teacher` (`88.62 ± 0.18%`) was a fine-tuning-schedule confound. Against `teacher_finetuned`, `pruned_l2_ft (50%)` (`567,434` params, `2.1676 MB`, `2.81×` faster at `B=256`) matches **within noise** at **`89.52 ± 0.25%`**, `pruned_l2_ft (25%)` (`242,762` params, `6.02×` smaller, `0.9290 MB`, `4.76×` faster) stays **within `1%` validation accuracy** at **`89.32 ± 0.04%`**, and `scratch (10%)` (`86,945` params, `16.82×` smaller, `0.3349 MB`, `9.13×` faster) stays **within `2%` validation accuracy** at **`87.80 ± 0.51%`**. Meanwhile, unstructured sparsity up to `98.88%` delivers zero single-session dense speedup (`1.00×`, within `0.1568 ms` spread), and Knowledge Distillation never beats scratch training within `mean ± std` at any width or `(T, alpha)` setting tested.


<div style="page-break-after: always;"></div>

---

## Chapter II (Section II.4): Investigating Residual Connections and Their Effect on Deep Network Performance

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section2_residual/` (Run mode: `--medium`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

### 1. Mathematical Formulation & Gradient Propagation Derivation

#### 1.1 Plain Feedforward vs. Residual Variants

Let $h_0 \in \mathbb{R}^d$ be the output of the input projection stem. Over $L$ blocks ($l = 0, \dots, L-1$):

- **Plain Block (`PlainBlock`):**
  $$h_{l+1} = \sigma\big(\mathrm{BN}(W_l h_l + b_l)\big)$$
  (omitting $\mathrm{BN}$ when `use_bn=False`). Let $J_l = \frac{\partial h_{l+1}}{\partial h_l}$ denote the $d \times d$ Jacobian of block $l$.

- **Residual Block (`ResBlock`):**
  $$h_{l+1} = h_l + \alpha\,F_l(h_l), \qquad F_l(h_l) = W_{l,2}\,\sigma\big(\mathrm{BN}(W_{l,1} h_l + b_{l,1})\big) + b_{l,2}.$$
  We evaluate four residual configurations alongside `plain` and `plain+BN`:
  1. `residual` (naive residual): $\alpha = 1.0$, He init, no BatchNorm.
  2. `residual_zeroinit`: $\alpha = 1.0$, He init on $W_{l,1}$, **zero initialization** ($W_{l,2} = 0, b_{l,2} = 0$) so $F_l(h_l) = 0$ and $h_{l+1} = h_l$ at initialization (no BN).
  3. `residual_scaled`: $\alpha = 1 / \sqrt{L}$, He init, no BN.
  4. `residual+BN`: $\alpha = 1.0$, He init, with BatchNorm.

#### 1.2 Backpropagation Gradient Derivation

Applying the chain rule from $h_L$ back to any intermediate state $h_l$ ($0 \le l < L$):

- **Plain Network:**
  $$\frac{\partial L}{\partial h_l} = \frac{\partial L}{\partial h_L} \prod_{k=l}^{L-1} J_k = \frac{\partial L}{\partial h_L}\, J_{L-1} J_{L-2} \cdots J_l, \qquad \left\|\frac{\partial L}{\partial h_l}\right\| \le \left\|\frac{\partial L}{\partial h_L}\right\| \prod_{k=l}^{L-1} \|J_k\|.$$
  If $\|J_k\| < 1$, the bound shrinks exponentially (**vanishing gradients**); if $\|J_k\| > 1$, it can grow exponentially (**exploding gradients**).

- **Residual Network:**
  Differentiating $h_{k+1} = h_k + \alpha F_k(h_k)$ gives Jacobian $I + \alpha \frac{\partial F_k}{\partial h_k}$:
  $$\frac{\partial L}{\partial h_l} = \frac{\partial L}{\partial h_L} \prod_{k=l}^{L-1} \left(I + \alpha \frac{\partial F_k}{\partial h_k}\right) = \frac{\partial L}{\partial h_L}\left(I + \alpha\sum_{k=l}^{L-1}\frac{\partial F_k}{\partial h_k} + \dots\right).$$
  The additive identity path $I$ lets gradient flow directly from $h_L$ to $h_l$.

#### 1.3 Forward/Backward Variance Growth & Stabilization ($\alpha = 1/\sqrt{L}$, Zero-Init, BN)

Under He ReLU initialization without BN, $W_{l,1}$ and $W_{l,2}$ each have variance $2/d$; because $W_{l,2}$ has no ReLU after it, $\mathrm{Var}(F_l(h_l)) \approx 2\,\mathrm{Var}(h_l)$. Assuming approximate independence between $h_l$ and $F_l(h_l)$:

$$\mathrm{Var}(h_{l+1}) \approx (1 + 2\alpha^2)\,\mathrm{Var}(h_l) \implies \mathrm{Var}(h_L) \approx (1 + 2\alpha^2)^L\,\mathrm{Var}(h_0).$$

- In naive residual ($\alpha = 1.0$, He init, no normalization), variance grows by approximately $(1 + 2\alpha^2) = 3$ per block ($3^{50} \approx 7.18 \times 10^{23}$), causing divergence (`diverged_nan`).
- When $\alpha = 1/\sqrt{L}$ (`residual_scaled`), $(1 + 2/L)^L \to e^2 \approx 7.39$, bounding variance by a depth-independent constant.
- When $W_{l,2} = 0$ (`residual_zeroinit`), $\mathrm{Var}(h_{l+1}) = \mathrm{Var}(h_l)$ and $\|\nabla_{h_0} L\| / \|\nabla_{h_L} L\| = 1.0$ exactly at initialization (though weights can still grow unstably later in training without BN).

---

### 2. Experimental Setup & Datasets

1. **Synthetic Two-Spirals (`make_two_spirals`):** `n_samples = 2400` (`--medium`), noise `0.20`, stratified 70%/30% split (`1680` train / `720` test), standardized with `StandardScaler` fit on train only.
2. **Real Fashion-MNIST (`load_fashion_mnist_subset`):** Zalando Research Fashion-MNIST (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`) via `torchvision`, normalized by `(pixel/255 - 0.2860) / 0.3530` and flattened to 784 features (`5,000` train / `1,500` test in `--medium`).
3. **Hardware, Mode & Runtime (`results/hardware_info.json`):** Mode **`medium`**, Darwin `24.6.0` (`arm64`), Apple M1 CPU (8 logical cores, `torch_num_threads = 4`), `cuda_available = False`, Python `3.13.4`, PyTorch `2.15.0`, base `SEED = 42`. All 6 unit tests in `test_residual.py` passed (`0.074s`), and `python3 -u main.py --medium` completed all `256` training runs in `302.81s` (`5m 03s`) as recorded during the `--medium` run (`265.59s` sum of logged CSV `train_time_sec`; note `full_run_log.txt` on disk is 0 bytes).
4. **`--medium` Protocol:** Depths **$L \in \{5, 10, 20, 50\}$** across **3 seeds (`42, 43, 44`)**, reporting `mean ± std`; `width = 64`, SGD with momentum `0.9`, `lr = 0.02`, ReLU, He initialization (`35` epochs / batch `128` on Two-Spirals, target loss `0.25`; `12` epochs / batch `256` on Fashion-MNIST, target loss `0.60`). Depth $L = 100$ was skipped due to compute budget.
5. **Diagnostic Thresholds (`gradient_tools.py`):** $R = \|\nabla_{h_0} L\|_2 / (\|\nabla_{h_L} L\|_2 + 10^{-12})$; flagged `vanishing` if $R < 10^{-3}$ or $\|\nabla_{h_0} L\|_2 < 10^{-7}$, `exploding` if $R > 10^3$, $\max_l \|\nabla_{h_l} L\|_2 > 10^4$, or non-finite values occur. Dead ReLU fraction measures the percentage of ReLU units whose output is $\le 0$ for *every* sample in the 128-sample probe batch.

---

### 3. Results

#### 3.1 Depth Sweep Across All 6 Variants (3 Seeds, `mean ± std`)

##### Two-Spirals (`results/depth_sweep_spirals.csv`)

| $L$ | Variant | Params | Mean Loss | Train Err (% ± std) | Test Err (% ± std) | Gen Gap (%) | Med. Init $R$ | Conv. Ep | Time (s) | OK |
| ---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `plain` | 21,122 | 0.0008 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `7.68e-01` | 13.0 | 0.367 | 3/3 |
| 5 | `residual` | 41,922 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `1.74e+01` | — | 0.005 | 0/3 |
| 5 | `residual_zeroinit` | 41,922 | 0.0004 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `1.00e+00` | 15.0 | 0.524 | 3/3 |
| 5 | `residual_scaled` | 41,922 | 0.0006 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `2.41e+00` | 16.7 | 0.524 | 3/3 |
| 5 | `plain+BN` | 21,890 | 0.0096 | 0.02 ± 0.03 | 0.00 ± 0.00 | -0.02 | `5.90e+00` | 2.3 | 0.837 | 3/3 |
| 5 | `residual+BN` | 42,690 | 0.0039 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `8.93e+00` | 3.0 | 0.998 | 3/3 |
| 10 | `plain` | 41,922 | 0.1828 | 9.48 ± 16.02 | 9.54 ± 16.16 | +0.05 | `1.08e+00` | 10.0 | 0.516 | 3/3 |
| 10 | `residual` | 83,522 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `3.42e+02` | — | 0.003 | 0/3 |
| 10 | `residual_zeroinit` | 83,522 | 0.0002 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `1.00e+00` | 15.3 | 0.811 | 3/3 |
| 10 | `residual_scaled` | 83,522 | 0.0004 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `2.42e+00` | 16.0 | 0.809 | 3/3 |
| 10 | `plain+BN` | 43,330 | 0.0083 | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | `1.79e+01` | 2.7 | 1.341 | 3/3 |
| 10 | `residual+BN` | 84,930 | 0.0022 | 0.06 ± 0.06 | 0.00 ± 0.00 | -0.06 | `1.41e+01` | 3.7 | 1.670 | 3/3 |
| 20 | `plain` | 83,522 | 0.6634 | 46.03 ± 6.87 | 45.74 ± 7.38 | -0.29 | `1.28e+00` | 19.0 (1/3) | 0.793 | 3/3 |
| 20 | `residual` | 166,722 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `3.56e+04` | — | 0.004 | 0/3 |
| 20 | `residual_zeroinit` | 166,722 | 0.0002 (1/3) | 33.33 ± 28.87 | 33.33 ± 28.87 | +0.00 | `1.00e+00` | 11.7 *(crossed before NaN)* | 0.893 | 1/3 |
| 20 | `residual_scaled` | 166,722 | 0.0003 | 0.00 ± 0.00 | **0.00 ± 0.00** | +0.00 | `2.47e+00` | 15.7 | 1.384 | 3/3 |
| 20 | `plain+BN` | 86,210 | 0.0170 | 0.08 ± 0.07 | 0.09 ± 0.16 | +0.01 | `1.10e+02` | 4.7 | 2.351 | 3/3 |
| 20 | `residual+BN` | 169,410 | 0.1359 | 5.26 ± 8.59 | 4.95 ± 8.22 | -0.30 | `3.12e+01` | 4.7 | 3.016 | 3/3 |
| 50 | `plain` | 208,322 | 0.6926 | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `8.55e-01` | — | 1.641 | 3/3 |
| 50 | `residual` | 416,322 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `8.43e+11` | — | 0.007 | 0/3 |
| 50 | `residual_zeroinit` | 416,322 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `1.00e+00` | — | 0.031 | 0/3 |
| 50 | `residual_scaled` | 416,322 | 0.0003 | 0.00 ± 0.00 | **0.00 ± 0.00** | +0.00 | `2.75e+00` | 15.0 | 3.186 | 3/3 |
| 50 | `plain+BN` | 214,850 | 0.5279 | 28.55 ± 8.67 | 29.12 ± 10.39 | +0.57 | `3.82e+04` | — | 5.459 | 3/3 |
| 50 | `residual+BN` | 422,850 | 0.1299 | 5.95 ± 4.57 | **5.00 ± 4.09** | -0.95 | `6.02e+01` | 22.3 | 7.226 | 3/3 |

##### Fashion-MNIST (`results/depth_sweep_fmnist.csv`)

| $L$ | Variant | Params | Mean Loss | Train Err (% ± std) | Test Err (% ± std) | Gen Gap (%) | Med. Init $R$ | Conv. Ep | Time (s) | OK |
| ---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `plain` | 71,690 | 0.2529 | 9.26 ± 0.20 | 16.98 ± 0.74 | +7.72 | `1.07e+00` | 3.0 | 0.376 | 3/3 |
| 5 | `residual` | 92,490 | NaN | 90.00 ± 0.00 | 90.00 ± 0.00 | +0.00 | `1.84e+01` | — | 0.007 | 0/3 |
| 5 | `residual_zeroinit` | 92,490 | 0.2241 | 8.24 ± 1.06 | 16.33 ± 0.88 | +8.09 | `1.00e+00` | 2.0 | 0.479 | 3/3 |
| 5 | `residual_scaled` | 92,490 | 0.2447 | 8.98 ± 1.56 | 18.13 ± 1.42 | +9.15 | `2.42e+00` | 2.3 | 0.478 | 3/3 |
| 5 | `plain+BN` | 72,458 | 0.1654 | 5.21 ± 0.56 | 16.56 ± 0.28 | +11.34 | `2.84e+00` | 2.3 | 0.626 | 3/3 |
| 5 | `residual+BN` | 93,258 | 0.1641 | 5.87 ± 0.64 | 17.49 ± 1.67 | +11.62 | `5.02e+00` | 2.0 | 0.745 | 3/3 |
| 10 | `plain` | 92,490 | 0.3487 | 12.51 ± 1.78 | 18.31 ± 0.38 | +5.80 | `8.94e-01` | 5.3 | 0.458 | 3/3 |
| 10 | `residual` | 134,090 | NaN | 90.00 ± 0.00 | 90.00 ± 0.00 | +0.00 | `2.68e+02` | — | 0.006 | 0/3 |
| 10 | `residual_zeroinit` | 134,090 | 0.2098 | 7.65 ± 1.36 | 15.91 ± 0.27 | +8.26 | `1.00e+00` | 2.3 | 0.666 | 3/3 |
| 10 | `residual_scaled` | 134,090 | 0.2299 | 8.01 ± 0.90 | 17.00 ± 1.54 | +8.99 | `2.49e+00` | 2.3 | 0.666 | 3/3 |
| 10 | `plain+BN` | 93,898 | 0.2772 | 9.91 ± 0.96 | 19.29 ± 1.65 | +9.38 | `7.55e+00` | 4.0 | 0.956 | 3/3 |
| 10 | `residual+BN` | 135,498 | 0.1595 | 5.62 ± 1.42 | 16.98 ± 1.02 | +11.36 | `8.01e+00` | 2.0 | 1.172 | 3/3 |
| 20 | `plain` | 134,090 | 1.3496 | 54.49 ± 22.61 | 56.76 ± 23.25 | +2.27 | `7.07e-01` | — | 0.633 | 3/3 |
| 20 | `residual` | 217,290 | NaN | 90.00 ± 0.00 | 90.00 ± 0.00 | +0.00 | `6.07e+04` | — | 0.005 | 0/3 |
| 20 | `residual_zeroinit` | 217,290 | 0.2675 | 9.87 ± 1.85 | 17.33 ± 1.57 | +7.47 | `1.00e+00` | 2.7 | 1.046 | 3/3 |
| 20 | `residual_scaled` | 217,290 | 0.2564 | 9.25 ± 2.14 | **16.42 ± 2.21** | +7.17 | `2.72e+00` | 2.7 | 1.034 | 3/3 |
| 20 | `plain+BN` | 136,778 | 0.6134 | 23.18 ± 1.04 | 25.42 ± 1.21 | +2.24 | `5.28e+01` | 12.0 (1/3) | 1.579 | 3/3 |
| 20 | `residual+BN` | 219,978 | 0.2143 | 8.09 ± 0.38 | 17.44 ± 0.90 | +9.35 | `1.20e+01` | 2.7 | 2.033 | 3/3 |
| 50 | `plain` | 258,890 | 45.0329 | 82.16 ± 7.31 | 82.29 ± 7.68 | +0.13 | `4.58e-01` | — | 1.248 | 3/3 |
| 50 | `residual` | 466,890 | NaN | 90.00 ± 0.00 | 90.00 ± 0.00 | +0.00 | `9.48e+11` | — | 0.012 | 0/3 |
| 50 | `residual_zeroinit` | 466,890 | NaN | 90.00 ± 0.00 | 90.00 ± 0.00 | +0.00 | `1.00e+00` | — | 0.047 | 0/3 |
| 50 | `residual_scaled` | 466,890 | 0.2583 | 9.33 ± 1.18 | **17.36 ± 0.57** | +8.02 | `2.72e+00` | 2.7 | 2.482 | 3/3 |
| 50 | `plain+BN` | 265,418 | 2.1684 | 71.77 ± 11.41 | 71.51 ± 12.00 | -0.26 | `1.52e+04` | — | 3.948 | 3/3 |
| 50 | `residual+BN` | 473,418 | 0.2953 | 10.97 ± 0.44 | **18.20 ± 1.51** | +7.23 | `2.64e+01` | 4.3 | 4.927 | 3/3 |

![All 6 variants test error vs depth](../section2_residual/results/plot_all_variants_error_vs_depth.png)
*Figure 1: Test error (`mean ± std` over 3 seeds) vs depth $L \in \{5, 10, 20, 50\}$ for all 6 variants. At $L=50$, naive `residual` ($\alpha=1.0$, He init, no normalization) and `residual_zeroinit` both diverged (`diverged_nan`, chance level `50.0%` Spirals / `90.0%` Fashion-MNIST), `plain` collapsed (`50.0%` / `82.3%`), and `plain+BN` degraded (`29.1%` / `71.5%`), whereas `residual_scaled` (`0.00 ± 0.00%` / `17.36 ± 0.57%`) and `residual+BN` (`5.00 ± 4.09%` / `18.20 ± 1.51%`) remained trainable.*

![Layer-wise initialization gradients](../section2_residual/results/plot_init_gradients.png)
*Figure 2: Layer-wise activation gradient norms $\|\nabla_{h_l} L\|_2$ at initialization ($L \in \{5, 10, 20, 50\}$). At $L=50$, naive `residual` reaches `5.28e10` and `plain+BN` reaches `3.33e3` at $l=0$, while `residual_zeroinit` (`R = 1.00`) and `residual_scaled` (`R = 2.75`) remain bounded.*

![Training loss convergence curves](../section2_residual/results/plot_train_loss_curves.png)
*Figure 3: Training cross-entropy loss curves (seed `42`, Two-Spirals). At $L=20$, `residual_zeroinit` reaches `0.0642` at epoch 15 before spiking to `6.24` at epoch 16 and diverging (`NaN`) at epoch 17; at $L=50$, `plain+BN` (seed `42`) spikes to `3.17e6` on epoch 1 before settling at `0.42` (`0.4152` in `train_curves.csv`; 3-seed mean final loss is `0.5279`).*

![Train and test error vs depth grid](../section2_residual/results/plot_error_vs_depth.png)
*Figure 4: Final train error (left) and test error (right) vs depth (`mean ± std` over 3 seeds) on Two-Spirals and Fashion-MNIST.*

![Gradient ratio vs depth](../section2_residual/results/plot_grad_ratio_vs_depth.png)
*Figure 5: Median initialization gradient ratio $R = \|g_{\text{first}}\| / \|g_{\text{last}}\|$ vs depth. Both naive `residual` (`8.43e11` / `9.48e11`) and `plain+BN` (`3.82e4` / `1.52e4`) exceed the `1e3` exploding threshold at $L=50$, whereas `residual_scaled` stays at $R = 2.41–2.75$.*

![Decision boundaries on Two-Spirals](../section2_residual/results/plot_decision_boundaries.png)
*Figure 6: Decision boundaries (seed `42`) for `Plain (no BN)`, naive `Residual (no BN, alpha=1.0)`, and `Residual + BN` at $L=5$ (top) and $L=50$ (bottom). At $L=50$, `Plain` collapses, naive `Residual` diverged (`diverged_nan`), and `Residual + BN` learns the spiral boundary.*

#### 3.2 Residual Branch Usage Analysis ($\|F(h)\| / \|h\|$, `results/alpha_usage.csv`)

| Group | Variant / $\alpha$ | $\alpha$ | Init $\|F\|/\|h\|$ | Final $\|F\|/\|h\|$ | Init $\|\alpha F\|/\|h\|$ | Final $\|\alpha F\|/\|h\|$ | Test Err (% ± std) | OK |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L=20` | `alpha=0.0 (no BN)` | 0.000 | 1.408 | 1.411 | 0.000 | 0.000 | 30.00 ± 5.91 | 3/3 |
| `L=20` | `alpha=0.1 (no BN)` | 0.100 | 1.406 | 1.383 | 0.141 | **0.138** | **7.92 ± 7.81** | 3/3 |
| `L=20` | `alpha=0.5 (no BN)` | 0.500 | 1.409 | NaN | 0.704 | NaN | 50.00 ± 0.00 | 0/3 |
| `L=20` | `alpha=1.0 (no BN)` | 1.000 | 1.441 | NaN | 1.441 | NaN | 50.00 ± 0.00 | 0/3 |
| `L=50` | `alpha=0.1 (L=50, no BN)` | 0.100 | 1.423 | 1.427 | 0.142 | **0.143** | **0.00 ± 0.00** | 3/3 |
| `L=50` | `alpha=0.5 (L=50, no BN)` | 0.500 | 1.399 | NaN | 0.699 | NaN | 50.00 ± 0.00 | 0/3 |
| `L=50` | `alpha=1.0 (L=50, no BN)` | 1.000 | 1.389 | NaN | 1.389 | NaN | 50.00 ± 0.00 | 0/3 |
| `L=20` | `residual_zeroinit` | 1.000 | 0.000 | 0.377 (1/3) | 0.000 | 0.377 (1/3) | 33.33 ± 28.87 | 1/3 |
| `L=20` | `residual_scaled` | 0.224 | 1.398 | 1.400 | 0.313 | **0.313** | **0.00 ± 0.00** | 3/3 |
| `L=20` | `residual+BN` | 1.000 | 1.007 | 0.367 | 1.007 | **0.367** | 4.95 ± 8.22 | 3/3 |

**Observed Branch-Usage Findings ($\alpha = 0.1$):**  
In `--medium` (`2,400` Two-Spirals samples, 3 seeds), `alpha = 0.1` at $L=20$ reached **`7.92 ± 7.81%`** test error (strictly lower than **`30.00 ± 5.91%`** at `alpha = 0.0`, non-overlapping intervals), while `||alpha * F(h)|| / ||h||` remained around **`0.138`** (`||F||/||h|| = 1.383` vs `1.406` at init); at $L=50$, `alpha = 0.1` reached **`0.00 ± 0.00%`** with `||alpha * F(h)|| / ||h|| = 0.143`. Thus, **the scalar branch-usage norm ratio `||alpha * F(h)|| / ||h||` alone does not explain the large error drop**, and the earlier single-seed `--quick` result (`36.22%` at $L=20$ with `n=1500`) is not representative of the 3-seed `--medium` run. **Hypothesis:** small `~0.14` residual updates per block may suffice because directional changes across 20–50 blocks accumulate smoothly without triggering variance explosion.

#### 3.3 Dead-ReLU Diagnostics (`results/dead_relu_diagnostics.csv`, $L=20$, single seed `42`)

| Variant | `lr` | Init Dead ReLU (%) | Final Dead ReLU (%) | Max Layer Dead (%) | Final Grad Ratio $R$ | Test Err (%) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `plain` | 0.005 | 25.7 | **26.4** | 51.6 | `9.45e-01` | 30.28 | ok |
| `plain` | 0.020 | 25.7 | **58.0** | 78.1 | `2.43e-02` | 50.00 | ok |
| `plain` | 0.050 | 25.7 | **61.1** | 84.4 | `9.98e-06` (vanishing) | 50.00 | ok |
| `plain` | 0.200 | 25.7 | NaN | NaN | NaN | 50.00 | `diverged_nan` |
| `residual+BN` | 0.005 | 19.4 | **0.0** | 0.0 | `1.33e+01` | 0.00 | ok |
| `residual+BN` | 0.020 | 19.4 | **0.0** | 0.0 | `4.14e+00` | 14.44 | ok |
| `residual+BN` | 0.050 | 19.4 | **66.7** | 93.8 | `1.25e+00` | 12.78 | ok |
| `residual+BN` | 0.200 | 19.4 | NaN | NaN | NaN | 50.00 | `diverged_nan` |

*(Naive `residual` with $\alpha=1.0$, He init, no normalization diverged to `NaN` at all 4 learning rates; init dead ReLU was `26.0%`.)*

**What the table shows:** On this single seed (`42`) at $L=20$, `plain` has `30.28%` test error at `lr = 0.005`, and its dead-ReLU fraction increases with learning rate (`26.4%` at `lr=0.005` $\to$ `58.0%` at `lr=0.020` $\to$ `61.1%` at `lr=0.050`, reaching `84.4%` in the worst layer with `vanishing` ratio `9.98e-6`), while test error reaches chance level (`50.00%`) at `lr >= 0.020`. Meanwhile, `residual+BN` at `lr=0.050` exhibits `66.7%` dead ReLUs (`93.8%` max layer) alongside `12.78%` test error. **Hypothesis (supported by correlation from a single seed):** dying ReLUs contribute to the `plain` network collapse at `lr >= 0.020`, whereas the identity skip path in `residual+BN` allows signal propagation past inactive residual branches.

#### 3.4 Extra `residual_zeroinit` Check (`lr = 0.01`), Ablations & Generalization

- **`residual_zeroinit` at $L=20$ (`lr = 0.01` vs `lr = 0.02`) and $L=50$:**  
  At `lr = 0.02`, `residual_zeroinit` at $L=20$ on Two-Spirals diverged on `2/3` seeds (`33.33 ± 28.87%`), and at $L=50$ **`0/3` seeds succeeded (`3/3` failed with `diverged_nan`, chance level)** on both Two-Spirals (`50.00%`) and Fashion-MNIST (`90.00%`). In `failure_cases.csv`, lowering the learning rate to **`lr = 0.01`** at $L=20$ on Two-Spirals produced `status = ok` on **`3/3` seeds (`42, 43, 44`) with `0.00 ± 0.00%` test error** (`train_error = 0.06%, 0.00%, 0.00%`, converging in `10–11` epochs, `final ||F||/||h|| = 0.243–0.289`). **Important scope:** the `lr = 0.01` fix was tested **only at $L = 20$** on Two-Spirals; we make no claim that `lr = 0.01` fixes $L = 50$.
- **Ablations at $L=20$ (`ablations.csv`, 3 seeds):** `Plain + BN` (`0.09 ± 0.16%`) vs `Residual + BN` (`4.95 ± 8.22%`) are **within noise**; `Plain + Xavier` (`39.31 ± 10.49%`), `Plain + He` (`45.74 ± 7.38%`), and `Plain + Tanh` (`38.98 ± 2.60%`) are all **within noise**; `Residual + Tanh` (`16.71 ± 28.83%`: seed `42` stuck at `50.00%`, `loss = 24.99`, `status = ok`; seeds `43, 44` at `0.00%, 0.14%`) also overlaps `Plain + Tanh` (**within noise**). Naive `Residual + Xavier` and `Residual + He` (`alpha=1.0`, no BN) succeeded on `0/3` seeds (`3/3` diverged to `NaN`, `50.00%` chance error).
- **Generalization (`generalization.csv`, $L=20$):** Under unseen test Gaussian noise ($\sigma = 0.0, 0.15, 0.30, 0.60, 1.00$), `plain+BN` (`0.09 ± 0.16%`, `7.64 ± 1.08%`, `26.34 ± 1.21%`, `39.40 ± 1.13%`, `43.06 ± 4.68%`) and `residual+BN` (`4.95 ± 8.22%`, `11.16 ± 6.83%`, `28.94 ± 1.76%`, `40.32 ± 3.99%`, `43.15 ± 2.23%`) have overlapping `mean ± std` intervals at every $\sigma$ (**within noise**). Across reduced training fractions (`10%, 25%, 50%, 100%`, single seed `42`), `residual+BN` got `6.94%, 0.97%, 0.00%, 14.44%` vs `plain` (`41.39%, 24.86%, 15.28%, 50.00%`).
- **Other Failure Cases (`failure_cases.csv`, single seed `42`):** `shallow_L3_plain` (`0.00%`) matches `shallow_L3_residual` (`0.00%`); `bad_alpha_2.0_L20` (`init_ratio = 5.56e9`, `diverged_nan`); `zero_alpha_0.0_L20` (`36.81%`); `lr = 0.50` diverges (`diverged_nan`) for `plain`, naive `residual`, and `residual+BN`.

![Ablations and alpha sweep](../section2_residual/results/plot_ablations.png)
*Figure 7: Ablations at $L=20$ (`mean ± std` over 3 seeds, left) and $\alpha$ sweep at $L=20$ and $L=50$ without BatchNorm (right).*

![Parameter study width and learning rate](../section2_residual/results/plot_param_study.png)
*Figure 8: Width and learning-rate sweeps at $L=20$ (single seed `42`).*

![Generalization under noise and sample size](../section2_residual/results/plot_generalization.png)
*Figure 9: Generalization under unseen Gaussian noise (`mean ± std` over 3 seeds, left) and reduced training fraction (single seed `42`, right).*

---

### 4. Critical Analysis (Observed Results vs. Hypotheses)

1. **Depth Comparisons Respecting `mean ± std` Intervals:**  
   - At $L=5$ on Two-Spirals, all five non-diverged variants (`plain`, `residual_zeroinit`, `residual_scaled`, `plain+BN`, `residual+BN`) achieve `0.00 ± 0.00%`; on Fashion-MNIST at $L=5$, all five non-diverged variants (`16.33%–18.13%`) are **within noise** of one another, while naive `residual` ($\alpha=1.0$, He init, no normalization) diverged (chance level, `50.00%` / `90.00%`, `diverged_nan`).
   - At $L=10$ on Two-Spirals, `plain` (`9.54 ± 16.16%`) is **within noise** of the `0.00 ± 0.00%` variants; on Fashion-MNIST at $L=10$, `residual_zeroinit` (`15.91 ± 0.27%`) strictly beats `plain` (`18.31 ± 0.38%`) and `plain+BN` (`19.29 ± 1.65%`), while `residual+BN` (`16.98 ± 1.02%`) and `residual_scaled` (`17.00 ± 1.54%`) are **within noise** of `plain` and `plain+BN`.
   - At $L=20$ on Two-Spirals, `residual_scaled` (`0.00 ± 0.00%`), `plain+BN` (`0.09 ± 0.16%`), and `residual+BN` (`4.95 ± 8.22%`) are **within noise** of each other; on Fashion-MNIST at $L=20$, `residual_scaled` (`16.42 ± 2.21%`), `residual_zeroinit` (`17.33 ± 1.57%`), and `residual+BN` (`17.44 ± 0.90%`) are **within noise** among themselves and strictly outperform `plain+BN` (`25.42 ± 1.21%`), `plain` (`56.76 ± 23.25%`), and diverged naive `residual` (chance level `90.00%`).
   - At **$L=50$**, `residual_scaled` (`0.00 ± 0.00%`) strictly outperforms `residual+BN` (`5.00 ± 4.09%`) on Two-Spirals, and both are **within noise** of each other on Fashion-MNIST (`17.36 ± 0.57%` vs `18.20 ± 1.51%`), while **both strictly outperform** `plain+BN` (`29.12 ± 10.39%` Spirals, `71.51 ± 12.00%` Fashion-MNIST), `plain` (`50.00%` / `82.29 ± 7.68%`), and the diverged runs (chance level: naive `residual` `0/3` and `residual_zeroinit` `0/3`).
2. **Naive Residual Divergence vs. Stabilized Residual Variants:**  
   Naive `residual` ($\alpha = 1.0$, He init, no normalization) diverges (`0/3` ok / `3/3` `diverged_nan`) across all depths $L \in \{5, 10, 20, 50\}$ because forward/backward variance grows by approximately $(1 + 2\alpha^2) = 3$ per block (`init_ratio` grows `17.4 -> 342 -> 3.56e4 -> 8.43e11` on Spirals). Residual architectures with BatchNorm (`residual+BN`), $\alpha = 1/\sqrt{L}$ (`residual_scaled`), or $\alpha = 0.1$ do **not** diverge (`3/3` seeds `status = ok`). `residual_zeroinit` stabilizes initialization (`init_ratio = 1.00`), succeeds `3/3` at $L=5, 10$ on Spirals and $L=5, 10, 20$ on Fashion-MNIST, fails `2/3` at $L=20$ on Spirals at `lr=0.02` (`3/3` `0.00%` when `lr=0.01` is used at $L=20$), and succeeds on `0/3` seeds (`3/3` fail with `diverged_nan`, chance level) at $L=50$ on both datasets.
3. **`plain+BN` at $L=50$ (Observed vs. Hypothesis):**  
   At $L=50$, it is **observed** in the CSVs that `plain+BN` exhibits large initialization gradient ratios (`3.82e4` on Two-Spirals, `1.52e4` on Fashion-MNIST) and degraded test error (`29.12 ± 10.39%` and `71.51 ± 12.00%`). The mechanistic claim that **BatchNorm causes gradient explosion in deep plain networks** is a **Hypothesis** (consistent with the observed `init_ratio` spike, but not isolated experimentally via BN ablation of running/batch Jacobian terms).
4. **Additional Hypotheses (Not Verified in `--medium`):**  
   - **Hypothesis 1 ($L=100$):** `residual_scaled` ($\alpha=0.1$) and `residual+BN` are *hypothesized* to remain trainable at $L=100$, whereas `plain+BN` is *hypothesized* to collapse to chance level.
   - **Hypothesis 2 (`residual_zeroinit` at $L=50$):** Reducing learning rate to `lr <= 0.005` is *hypothesized* to stabilize `residual_zeroinit` at $L=50$, though this was not tested (`lr=0.01` was tested only at $L=20$).
   - **Hypothesis 3 (`gen_subsize` 100% spike on `seed=42`):** `residual+BN` jumping to `14.44%` at `100%` data on `seed=42` is *hypothesized* to reflect `lr=0.02` BN/SGD oscillation rather than overfitting (`lr=0.005` gave `0.00%` on the same seed).

#### Limitations

Depth $L = 100$ was not run in `--medium` due to CPU compute budget; depth sweeps cover $L \in \{5, 10, 20, 50\}$ across 3 seeds (`42, 43, 44`), whereas several diagnostics (`dead_relu_diagnostics.csv`, `param_width`, `gen_subsize`, and most `failure_cases`) are single-seed (`seed = 42`). All networks are small 64-wide MLPs (not convolutional ResNets) executed on CPU only (Apple M1), and Fashion-MNIST is evaluated on a 5,000-sample training subset (`1,500` test samples) for `12` epochs.

---

### 5. Conclusion

**Does adding residual connections *consistently* improve trainability across 3 seeds?**  
- **Not unconditionally:** Naive residual ($\alpha = 1.0$, He init, no normalization) diverges (`0/3` ok / `3/3` chance level) at every depth $L \in \{5, 10, 20, 50\}$; `residual_zeroinit` fails `2/3` seeds at $L=20$ (`lr=0.02`, fixed to `3/3` ok at $L=20$ only when `lr=0.01`) and succeeds on `0/3` seeds (`3/3` fail) at $L=50$; and at $L \le 20$ on Two-Spirals, stabilized residual variants are within noise of `plain` ($L=5, 10$) or `plain+BN` ($L=5, 10, 20$).
- **Yes at depth $L=50$ when variance is controlled:** Across **3 seeds**, both **`residual_scaled`** ($\alpha = 1/\sqrt{L}$, no BN: `0.00 ± 0.00%` Spirals, `17.36 ± 0.57%` Fashion-MNIST) and **`residual+BN`** (`5.00 ± 4.09%` Spirals, `18.20 ± 1.51%` Fashion-MNIST) stay trainable and strictly outperform `plain` (`50.00%` / `82.29 ± 7.68%`) and `plain+BN` (`29.12 ± 10.39%` / `71.51 ± 12.00%`).


<div style="page-break-after: always;"></div>

---

## Chapter III (Section III.4): Reinforcement Learning under Changing Environmental Conditions

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Mode:** `--medium` (`n = 20` seeds per agent across ALL 5 main scenarios, `5,000` environment steps, measured runtime `1242.48s` $\approx$ `20.7 min`) + Control Suites (`controls.py`: `3752.60s` + Phase-2 controls/20-seed plots/recomputation `controls_phase2.py`: `2434.71s`; `--quick` re-verified in `249.95s`)  
**Seed & Hardware:** Single root `SEED = 42` (`hardware_info.json`: `Apple M1` CPU, 8 logical cores, 4 PyTorch threads, `cpu`, Darwin 24.6.0 arm64, Python 3.13.4, PyTorch 2.15.0)

---

### 1. Mathematical Formulation

#### 1.1 Non-Stationary Markov Decision Process (MDP)

We model an agent interacting with an environment as a finite discrete-time MDP whose dynamics and rewards may vary at discrete change times $\{t_1, t_2, \dots\}$:

$$\mathcal{M}_t = \langle \mathcal{S}, \mathcal{A}, P_t, R_t, \gamma \rangle$$

where $\mathcal{S}$ is the state space ($|\mathcal{S}| = 64$ grid cells on the $8 \times 8$ `GridWorld`), $\mathcal{A} = \{\text{Up}, \text{Right}, \text{Down}, \text{Left}\}$ ($|\mathcal{A}| = 4$), $P_t(s' \mid s, a)$ is the transition kernel (deterministic when `slip_prob = 0`, otherwise $1 - p_{\text{slip}}$ intended direction and $p_{\text{slip}}/2$ each perpendicular direction), $R_t(s, a, s')$ is the immediate reward (`+10.0` at goal or `+12.0` after `reward_swap`, `-10.0` at trap, `-0.05` step cost or `-0.08` after `reward_swap`), and $\gamma \in [0, 1)$ is the discount factor ($\gamma = 0.95$).

#### 1.2 Bellman Optimality Equations

For any stationary snapshot $\mathcal{M}_t$, the optimal state-value function $V^*(s)$ and action-value function $Q^*(s,a)$ satisfy the Bellman optimality fixed-point equations:

$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P_t(s' \mid s, a) \Big[ R_t(s, a, s') + \gamma (1 - \mathbf{1}_{\text{done}}(s')) V^*(s') \Big]$$

$$Q^*(s,a) = \sum_{s' \in \mathcal{S}} P_t(s' \mid s, a) \Big[ R_t(s, a, s') + \gamma (1 - \mathbf{1}_{\text{done}}(s')) \max_{a' \in \mathcal{A}} Q^*(s', a') \Big]$$

In `env.py`, `solve_value_iteration` solves this system to tolerance $10^{-8}$ after every scheduled change to obtain the exact oracle policy $\pi^*_t(s) = \arg\max_a Q^*(s,a)$, `exact_expected_return` evaluates its finite-horizon ($H = 50$) undiscounted return $G^*_t$ with zero Monte Carlo variance, and `exact_finite_horizon_optimal_return` checks the true $H=50$ undiscounted backward-DP optimum (see Section 2.1 for stochastic discrepancies).

#### 1.3 Temporal-Difference and Deep Q-Network Updates

1. **Tabular Q-Learning (off-policy):** Updates toward the greedy bootstrap target regardless of exploratory behavior:
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma (1 - d_t) \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$
2. **Tabular SARSA (on-policy):** Bootstraps using the action $a_{t+1}$ actually chosen by the behavior policy (so high exploration near traps lowers $Q$ values near hazards):
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_t + \gamma (1 - d_t) Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \Big]$$
3. **Deep Q-Network (DQN) & Double DQN:** Uses an 8,580-parameter MLP $Q_\theta(s, \cdot)$ taking a 64-dimensional one-hot state input (`64 -> 64 -> 64 -> 4`, ReLU hidden layers), an experience replay buffer $\mathcal{D}$ of capacity $B$ (`buffer_size=1000` default), and a target network $Q_{\theta^-}$ copied every $C$ updates (`target_update_freq=25` default). With Huber (`smooth_l1_loss`) objective $\ell_\delta$:
   $$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim \mathcal{D}} \left[ \ell_\delta \big( y_i - Q_\theta(s, a) \big) \right], \qquad y_i = r + \gamma (1 - d) \max_{a'} Q_{\theta^-}(s', a')$$
   For **Double DQN** (ablation), target action selection is decoupled from target evaluation:
   $$y_i^{\text{DDQN}} = r + \gamma (1 - d)\, Q_{\theta^-}\!\Big(s', \arg\max_{a'} Q_\theta(s', a')\Big)$$

#### 1.4 Exploration Strategies

- **$\varepsilon$-greedy with linear decay:** Takes a uniformly random action with probability $\varepsilon_t = \max\big(\varepsilon_{\text{end}},\, \varepsilon_{\text{start}} - \frac{t}{T_{\text{decay}}}(\varepsilon_{\text{start}} - \varepsilon_{\text{end}})\big)$ and $\arg\max_a Q(s,a)$ otherwise ($\varepsilon_{\text{start}}=1.0$, $\varepsilon_{\text{end}}=0.05$).
- **Boltzmann (softmax with temperature):** Samples action $a$ with probability $\pi(a \mid s) = \frac{\exp((Q(s,a) - \max_b Q(s,b)) / \tau_t)}{\sum_{b} \exp((Q(s,b) - \max_b Q(s,b)) / \tau_t)}$, decaying $\tau_t$ exponentially from $\tau_{\text{start}} = 2.0$ to $\tau_{\text{end}} = 0.20$.
- **UCB count bonus:** Picks $\arg\max_a \big[ Q(s,a) + c \sqrt{\frac{\ln(N(s) + 2)}{N(s,a) + 1}} \big]$ with $c = 1.5$.
- **Adaptive $\varepsilon$ (change detector):** Tracks fast ($\lambda_f = 0.35$) and slow ($\lambda_s = 0.02$) exponential moving averages of $|\delta_t|$, plus a sliding buffer of episode returns. After the agent has previously achieved median episode return $> 3.0$ and decayed to $\varepsilon \le 0.40$ (with a 400-step cooldown), a sharp episode drop (`prior_med - recent_3 > 4.0`) or TD surge (`td_fast > max(2.2 * td_slow, 1.5)` accompanied by a $>2.5$ episode return drop) resets $\varepsilon \leftarrow 0.80$, restarts the decay counter, and decays visit counts ($N \leftarrow 0.25 N$). *(Note: these baseline detector thresholds were designed while inspecting the main scenarios; Section 5.3 evaluates $\pm 30\%$ threshold robustness on unseen layouts.)*

#### 1.5 Evaluation Metrics & Breakdown of Stationary Guarantees

We distinguish **training episode reward** (contaminated by exploratory noise) from **greedy evaluation return** $G_{\text{greedy}}(t)$ measured every $200$ steps at $\varepsilon = 0$ on a frozen clone via `exact_expected_return`:
- **Cumulative Regret:** $\text{Regret}_T = \sum_{k=1}^{K} \big(G^*(t_k) - G_{\text{greedy}}(t_k)\big)$ across all $K = 25$ evaluation checkpoints ($t_k \in \{200, 400, \dots, 5000\}$). Exact optimal policy yields $0.0$.
- **Adaptation Time ($T_{\text{adapt}}$):** Minimum elapsed steps $t_k - t_{\text{change}} \ge 0$ until $G_{\text{greedy}}(t_k) \ge G^*(t_k) - 0.10\, |G^*(t_k)|$ (90% of post-change optimal return). Seeds that never satisfy this before $t = 5000$ are flagged `recovered = False` and reported explicitly as **Did Not Recover (DNR)** counts rather than excluded.
- **Policy Stability:** Action flip fraction $\frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}} \mathbf{1}[\pi_k(s) \ne \pi_{k-1}(s)]$ across consecutive evaluations, partitioned into `Before Change` ($t < t_{\text{change}}$), `Right After` ($0 \le t - t_{\text{change}} \le 500$), and `Long After` ($t - t_{\text{change}} \ge 1000$), plus total state-action `oscillation_count`.
- **Forgetting:** `forgetting_drop` $= G_{\text{greedy}}(t_{\text{change}}^- ; \mathcal{M}_{\text{old}}) - G_{\text{greedy}}(T ; \mathcal{M}_{\text{old}})$, evaluating the *final* policy back on the frozen pre-change environment snapshot $\mathcal{M}_{\text{old}}$.

**Why Non-Stationarity Breaks Standard Convergence:** Tabular Q-learning requires $\sum_t \alpha_t(s,a) = \infty$, $\sum_t \alpha_t^2(s,a) < \infty$, and a **stationary** Bellman operator $\mathcal{T}$ whose contraction fixed point $Q^*$ is constant. When $(P_t, R_t)$ changes at $t_{\text{change}}$, the previous fixed point $Q^*_{\text{old}}$ becomes invalid, decaying exploration schedules ($\varepsilon_t \to \varepsilon_{\text{end}}$) reduce $\mathbb{P}(\text{visit}(s,a))$ along new corridors toward zero, and stale positive $Q$-values can bootstrap into neighboring cells even after rewards disappear, stalling Bellman contraction.

---

### 2. Experimental Setup & Fair Hyperparameter Tuning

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

#### 2.1 Oracle Verification: Backward DP ($H=50$, Undiscounted) vs. Value Iteration (`controls_oracle_check.csv`)

Across all **28 scenario phases** (`12` environments including initial, post-change, drift stages, two-change stages, and tuning layouts):
- **Deterministic phases (`25/25`, `slip_prob = 0.0`):** `exact_finite_horizon_optimal_return(H=50)` matches `exact_expected_return(pi_VI)` **exactly (`diff = 0.000000`)** for $\gamma \in \{0.90, 0.95, 0.99\}$.
- **Stochastic phases (`3/3`, `slip_prob > 0`) differ:**
  - `stochastic_slip` post-change (`slip=0.25`, `goal=(1,5)`): $H=50$ backward DP achieves **`8.744045`**, whereas discounted $\gamma=0.95$ (and $\gamma=0.90$) VI policies score **`6.505906`** (**diff = `+2.238139`**; $\gamma=0.99$ narrows the gap to `8.715338`, diff `+0.028707`). Discounting ($\gamma=0.95$) favors a shorter trap-adjacent corridor that incurs higher $0.25$-slip `-10` risk in undiscounted evaluation.
  - `high_slip_0.30` initial (`slip=0.30`): $H=50$ DP **`9.267691`** vs. $\gamma=0.95$ VI **`9.239623`** (diff `+0.028068`; $\gamma=0.90$ diff `+0.391867`).
  - `high_slip_0.30` post-change (`slip=0.30`, `goal=(1,6)`): $H=50$ DP **`9.555782`** vs. $\gamma=0.95$ VI **`9.553612`** (diff `+0.002170`).

---

### 3. Main Experimental Results (`main_comparison.csv`)

#### 3.1 Training Reward vs. Greedy Evaluation Return

![Episode training rewards with exploration noise](../section3_rl/results/plot_episode_training_rewards.png)
*Figure 1: **Training episode reward** (including exploration noise $\varepsilon_t > 0$, **`n = 20` seeds for every agent** including DQN, 95% CI, from `episode_curves_20seed.csv`) on `sudden_goal_move`. Notice that `Q (Adaptive ε)` dips further during post-change training episodes (`~-7.5` around step 3000) than `Q (ε-greedy)` (`~-3.0`) because detector boosts re-inject exploratory trap hits while searching for the new goal.*

![Greedy evaluation return curves across all 5 scenarios](../section3_rl/results/plot_greedy_eval_curves.png)
*Figure 2: **Greedy evaluation return (`ε = 0`)** versus optimal oracle across all 5 change scenarios (**`n = 20` seeds for all agents**, 95% CI, from `eval_curves_20seed.csv`). On `Stochastic Slip (0.25)`, the dotted oracle line reflects the true finite-horizon ($H=50$, undiscounted) backward-DP optimum **`8.744`**.*

![Cumulative greedy regret across 5 scenarios](../section3_rl/results/plot_cumulative_regret.png)
*Figure 3: **Cumulative greedy regret** ($\downarrow$ better, **`n = 20` seeds for all agents**, 95% CI, matching Table 1–2 seeds) summed across all 25 greedy evaluation checkpoints; `Slip 0.25` regret is computed against the true $H=50$ backward-DP optimum **`8.744`** (`controls_oracle_recomputed.csv`).*

![Post-change adaptation time and DNR counts](../section3_rl/results/plot_adaptation_time_bars.png)
*Figure 4: **Post-change greedy adaptation time** (steps after $t_{\text{change}}$ to reach $\ge 90\%$ of new optimal greedy return) and explicit **Did Not Recover (DNR)** counts on `sudden_goal_move` and `wall_opens` (**`n = 20` seeds for all agents**, matching Table 1).*

#### 3.2 Complete Quantitative Benchmark Tables (`--medium`)

All return, regret, and adaptation figures below come from **greedy evaluation (`ε = 0`)** except `Train Reward` (`cumulative_train_reward`).

##### Table 1: `sudden_goal_move` and `wall_opens` (`mean ± std [95% CI]`)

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

##### Table 2: `reward_swap`, `gradual_drift`, and `stochastic_slip` (`mean ± std [95% CI]`)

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

#### 3.3 Policy Heatmaps, Stability, and Exploration Comparison

![Greedy policy arrow maps and optimal value heatmap](../section3_rl/results/plot_policy_heatmaps_arrows.png)
*Figure 5: **Greedy policy arrows** overlaid on exact Value Iteration $V^*(s)$ before and after `sudden_goal_move` (`seed_idx=0`, `Q-learning + Adaptive ε`). Notice how stale high values near `(5,5)` before the change compete with new arrows after `(1,6)` becomes the goal.*

![Greedy policy stability flip rates](../section3_rl/results/plot_policy_stability_bars.png)
*Figure 6: **Greedy policy flip rate** (% of the 64 states whose $\arg\max_a Q(s,a)$ changed between consecutive greedy evaluations, **`n = 20` seeds for all agents**, 95% CI) before, right after, and long after `sudden_goal_move`. DQN (`34.8%–42.6%` pre/early) flips actions across roughly twice as many states per 200-step interval as tabular Q-learning (`9.4%–24.1%`) due to shared hidden-layer weights.*

![Exploration strategy comparison](../section3_rl/results/plot_exploration_comparison.png)
*Figure 7: **Exploration strategy comparison** on Q-learning (`n = 20` seeds, post-change greedy return and cumulative greedy regret, 95% CI; note this summary figure was generated before `controls_phase2.py`, so its `Slip 0.25` regret bars reflect the `VI_95` oracle while Figure 3 uses `FH_50` `8.744`). No single exploration strategy dominates across all scenarios.*

![Pre and post greedy episode trajectory frames](../section3_rl/results/plot_episode_frames.png)
*Figure 8: **Greedy episode trajectories** (`seed_idx=0`, `Q-learning + Adaptive ε`, `sudden_goal_move`, paired with `results/episode_before_after.gif`). In seed 0 shown here, the greedy policy enters a cycle prior to convergence (`50 steps`), illustrating an honest failure case.*

Key stability and detection metrics (`sudden_goal_move`):
- **`adaptive_epsilon` detections (`mean` fires per 5,000-step run):** `Q-learning` fired `2.00` times (`wall_opens` `2.05`, `reward_swap` `2.20`, `gradual_drift` `1.90`, `stochastic_slip` `1.85`), `SARSA` fired `1.45` times (`wall_opens` `2.60`, `reward_swap` `1.80`), and `DQN` (`n = 20`) fired `2.95` times (`reward_swap` `3.50`, `stochastic_slip` `3.70`); all fixed schedules recorded `0.00`.
- **Policy oscillation count (`sudden_goal_move`):** `Random` oscillated `256.9` times across checkpoints; `DQN` (`n = 20`) oscillated `128.2–140.8` times (pre-change flip rate `35.3%–42.6%`), whereas `Q-learning` oscillated `22.5–61.4` times (pre-change flip rate `14.6%–21.3%`). Notice `Q (Adaptive ε)` long-after flip rate jumps from `11.7%` (right after) to `24.1%` (`+1000..end`) as detector boosts stir policy exploration.

---

### 4. Ablations, Parameter Studies, and Generalization

![DQN component ablations and exploration reset ablations](../section3_rl/results/plot_ablations.png)
*Figure 9: **Ablation study** (`sudden_goal_move` & `wall_opens`, post-change greedy return, 95% CI). Removing the replay buffer collapses `wall_opens` to `0/10` recovery (`-2.62 ± 0.25`), while fast epsilon decay (`0.005`) unexpectedly improves tabular recovery on these deterministic layouts (see analysis below).*

#### 4.1 Ablations (`ablations.csv`)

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

#### 4.2 Parameter Study on `sudden_goal_move` (`parameter_study.csv`)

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

#### 4.3 Generalization to Unseen Mazes, High Slip, and Double Changes (`generalization.csv`)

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

### 5. Control & Sensitivity Studies (`controls_*.csv`)

All additional controls were executed without altering existing `--medium` rows (`controls_timings.csv`, total runtime **`3752.60s`**): DQN 20-seed equalization (`317.21s`), 3× longer horizon (`797.03s`), 3-layout tuning & $\alpha$-ranking (`353.03s`), $\pm 30\%$ detector robustness & oracle-reset (`777.66s`), `(step_cost, gamma)` design sensitivity (`1506.36s`), and oracle backward-DP verification (`1.32s`).

#### 5.1 Longer Post-Change Horizon: Slow Adaptation vs. Extended-Horizon Non-Recovery (`controls_longer_horizon.csv`)

We re-ran top and baseline configurations (`n = 20` seeds per agent, including DQN) on `sudden_goal_move`, `reward_swap`, and `wall_opens` for **`10,000` total steps** ($t_{\text{ch}} = 2,500$, giving **`7,500` post-change steps = 3× budget**), evaluating identical trajectories at both $t \le 5000$ (`1x`) and $t \le 10000$ (`3x`):

| Scenario | Agent | Exploration | `n` | `1x (5k)` Rec (DNR) | `3x (10k)` Rec (DNR) | `3x Post Ret [95% CI]` | `3x Adapt Steps [95% CI]` | Diagnosis (1x vs. 3x Horizon) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `sudden_goal_move` | `q_learning` | `epsilon_greedy` | 20 | **1/20** (19) | **20/20** (0) | `2.22 ± 1.75 [1.53, 3.00]` | `4780 ± 1079 [4300, 5210]` | **Slow adaptation** (`ε=0.05` eventually recovers by 10k) |
| `sudden_goal_move` | `q_learning` | `boltzmann` | 20 | **17/20** (3) | **20/20** (0) | `6.92 ± 1.25 [6.37, 7.51]` | `1860 ± 769 [1500, 2190]` | **Slow adaptation** (all 3 5k DNRs recover) |
| `sudden_goal_move` | `q_learning` | `adaptive_epsilon` | 20 | **6/20** (14) | **9/20** (11) | `1.40 ± 4.65 [-0.61, 3.49]` | `2344 ± 1352 [1522, 3212]` | **Did not recover even at extended horizon** (`11/20` still unrecovered at 10k) |
| `sudden_goal_move` | `sarsa` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `6.82 ± 0.52 [6.59, 7.04]` | `1930 ± 320 [1800, 2070]` | Always recovers by 1x (`100%`) |
| `sudden_goal_move` | `sarsa` | `boltzmann` | 20 | **17/20** (3) | **20/20** (0) | `7.23 ± 1.40 [6.64, 7.88]` | `1450 ± 960 [1070, 1870]` | **Slow adaptation** (3/3 remaining recover) |
| `sudden_goal_move` | `dqn` | `ucb` | 20 | **15/20** (5) | **20/20** (0) | `6.02 ± 1.29 [5.49, 6.57]` | `2270 ± 806 [1940, 2610]` | **Slow adaptation** (`5/5` 5k DNRs recover) |
| `sudden_goal_move` | `dqn` | `adaptive_epsilon` | 20 | **14/20** (6) | **19/20** (1) | `5.88 ± 4.09 [4.13, 7.55]` | `2058 ± 2281 [1121, 3100]` | Mostly slow (`5/6` extra recover, `1/20` DNR) |
| `reward_swap` | `q_learning` | `adaptive_epsilon` | 20 | **15/20** (5) | **19/20** (1) | `7.57 ± 4.25 [5.60, 9.29]` | `1732 ± 1631 [1100, 2521]` | Mostly slow (`4/5` extra recover, `1/20` DNR) |
| `reward_swap` | `q_learning` | `boltzmann` | 20 | **13/20** (7) | **13/20** (7) | `4.48 ± 6.50 [1.81, 7.07]` | `1131 ± 774 [730, 1562]` | **Did not recover even at the extended horizon** (`0` new recoveries in `+5,000` steps; `7/20` remain DNR) |
| `reward_swap` | `sarsa` | `adaptive_epsilon` | 20 | **10/20** (10) | **15/20** (5) | `3.64 ± 5.65 [1.43, 6.01]` | `2553 ± 1907 [1727, 3607]` | Mixed (`5` slow, `5/20` DNR at extended horizon) |
| `reward_swap` | `dqn` | `adaptive_epsilon` | 20 | **18/20** (2) | **19/20** (1) | `7.69 ± 3.99 [5.65, 9.09]` | `1437 ± 1345 [994, 2121]` | `19/20` recover (`1/20` DNR) |
| `reward_swap` | `dqn` | `epsilon_greedy` | 20 | **8/20** (12) | **15/20** (5) | `3.06 ± 5.17 [0.75, 5.05]` | `2740 ± 1480 [2020, 3460]` | Mixed (`7` slow, `5/20` DNR at extended horizon) |
| `wall_opens` | `q_learning` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `9.28 ± 0.20 [9.19, 9.36]` | `330 ± 117 [280, 380]` | Fast & complete (`100%`) |
| `wall_opens` | `q_learning` | `adaptive_epsilon` | 20 | **17/20** (3) | **20/20** (0) | `7.25 ± 1.45 [6.58, 7.83]` | `1510 ± 860 [1180, 1900]` | **Slow adaptation** (`3/3` recover) |
| `wall_opens` | `sarsa` | `ucb` | 20 | **20/20** (0) | **20/20** (0) | `9.27 ± 0.17 [9.19, 9.35]` | `340 ± 105 [290, 390]` | Fast & complete (`100%`) |
| `wall_opens` | `dqn` | `ucb` | 20 | **18/20** (2) | **20/20** (0) | `7.48 ± 1.23 [6.95, 7.96]` | `1210 ± 755 [920, 1530]` | **Slow adaptation** (`2/2` recover) |
| `wall_opens` | `dqn` | `boltzmann` | 20 | **17/20** (3) | **19/20** (1) | `6.35 ± 2.96 [4.98, 7.53]` | `1658 ± 1095 [1226, 2205]` | Mostly slow (`2/3` recover) |
| `wall_opens` | `dqn` | `epsilon_greedy` | 20 | **12/20** (8) | **18/20** (2) | `4.16 ± 3.45 [2.62, 5.57]` | `2500 ± 1426 [1877, 3167]` | Mostly slow (`6/8` recover, `2/20` DNR) |

#### 5.2 Tuning Sensitivity & $\alpha$-Dependence of Q-learning vs. SARSA Ranking (`controls_tuning_sensitivity.csv`, `controls_alpha_ranking.csv`)

Re-tuning across **three independent layouts** (`tuning_layout`, `tuning_layout_2`, `tuning_layout_3`; $9$-config grid each $\times 3$ seeds):
- **`sarsa` consistently picks `alpha = 0.20` on all 3 layouts** (`eps_decay_steps = 2000`, `1400`, `800`; tuning `post_ret = 6.177`, `1.328`, `6.286`).
- **`q_learning` picks `alpha = 0.55` only on `tuning_layout`** (`post_ret = -0.203 ± 3.978`, `1/3` recovered), whereas on `tuning_layout_2` and `tuning_layout_3` it picks **`alpha = 0.35, eps_decay = 2000`** (`post_ret = 0.307 ± 4.217` and `5.533 ± 1.739`, `1.00` recovery on layout 3).

Evaluating **both `q_learning` and `sarsa` across the identical $\alpha \in \{0.20, 0.35, 0.55\}$ grid** on all 5 main scenarios (`20` seeds each, `eps_decay=2000`) shows that **whether Q-learning beats SARSA depends directly on $\alpha$ and the exploration mechanism**:
- **Ranking inversions by $\alpha$ (non-overlapping 95% CIs):**
  - `wall_opens + epsilon_greedy`: `Q > SARSA` at $\alpha=0.20$ (`[8.21, 8.94]` vs `[6.52, 7.73]`), **overlaps** at $\alpha=0.35$ (`[5.12, 6.29]` vs `[5.35, 6.66]`, though SARSA lowers regret `[154.7]` vs `[173.1]`), and overlaps at $\alpha=0.55$.
  - `wall_opens + adaptive_epsilon`: overlaps at $\alpha=0.20$ & $0.55$, but **`SARSA > Q`** at $\alpha=0.35$ (`[4.04, 5.49]` vs `[-0.26, 2.83]`).
  - `reward_swap + adaptive_epsilon`: overlaps at $\alpha=0.20$ & $0.35$, but **`Q > SARSA`** at $\alpha=0.55$ (`[1.19, 5.82]` vs `[-1.56, 1.02]`). Conversely, under `ucb` at $\alpha=0.55$, **`SARSA > Q`** (`[-2.25, 1.29]` vs `[-4.00, -2.75]`).
  - `gradual_drift + adaptive_epsilon`: **`Q > SARSA`** in regret at $\alpha=0.35$ (`235.9` vs `270.4`) and `post_ret` at $\alpha=0.55$ (`[-1.38, 2.38]` vs `[-2.50, -1.53]`), **reversing** under `ucb` at $\alpha=0.35$ & $0.55$ where **`SARSA > Q`** (`20/20` vs `3/20` and `1/20`).
  - `stochastic_slip`: `Q > SARSA` in `post_ret` at $\alpha=0.55$ under `adaptive_epsilon`, `boltzmann`, and `epsilon_greedy` (as large $\alpha=0.55$ causes on-policy SARSA to over-penalize noisy slips: SARSA+Boltzmann drops `10/20` at $\alpha=0.20$ to `5/20` at $\alpha=0.55$), whereas `SARSA + UCB` outperforms `Q + UCB` at $\alpha=0.20$ (`10/20` vs `1/20`).
  - **One $\alpha$-invariant dominance:** On `sudden_goal_move + ucb`, **`SARSA > Q` across all $\alpha \in \{0.20, 0.35, 0.55\}$** (`20/20` vs `0/20`, `2/20`, `4/20`).

#### 5.3 Detector Robustness ($\pm 30\%$) & Oracle-Reset Baseline (`controls_detector_robustness.csv`)

We note explicitly that the baseline `adaptive_epsilon` thresholds (`td_ema_fast=0.35`, `td_ema_slow=0.02`, `prior_ret_thresh=3.0`, `boost_cooldown=400`, `eps_boost=0.80`) were designed while inspecting the main scenarios. Evaluating $\pm 30\%$ one-at-a-time perturbations (`boost_plus30` capped at `1.00`) alongside `oracle_reset` (exact reset at known change step) on unseen scenarios (`unseen_maze_1`, `unseen_maze_2`, `two_changes`):
- **Threshold & EMA robustness:** Across `td_ema_fast`, `td_ema_slow`, `prior_ret_thresh`, and `boost_cooldown`, $\pm 30\%$ variations leave recovery counts and CIs essentially invariant (e.g., `SARSA + unseen_maze_2`: `20/20`, `post = 7.45–7.54`, `regret = 170.28–171.51` across all 10 EMA/threshold/cooldown settings; `Q + unseen_maze_1`: `10/20–13/20`; `Q + two_changes`: `3/20`).
- **Sensitivity to `eps_boost`:** Lowering boost strength by $-30\%$ (`0.56`) degrades `DQN + two_changes` (`4/10 -> 1/10`, `post = -1.42 -> -2.36`) and `SARSA + unseen_maze_1` (`5.72 -> 4.47`), whereas capping upward (`eps_boost = 1.00`) lifts `SARSA + unseen_maze_1` to `18/20` (`6.33`) and `DQN + two_changes` to `5/10` (`-0.18`).
- **`adaptive_epsilon` vs. `oracle_reset`:** On `unseen_maze_1` (`Q` `11/20` vs `11/20`; `SARSA` `15/20` vs `16/20`; `DQN` `7/10` vs `8/10`) and `unseen_maze_2` (`SARSA` `20/20` vs `20/20`), the unsupervised detector matches known-step `oracle_reset` within noise. On **`two_changes`**, however, `oracle_reset` improves `Q` (`9/20`, `post=0.91 [-0.93, 2.69]` vs `3/20`, `-2.16 [-2.50, -1.75]`) and `SARSA` (`5/20` vs `0/20`), and on **`unseen_maze_2 + DQN`**, `oracle_reset` lifts recovery from `2/10` to `6/10` (because DQN rarely detected the second shift: `det=0.20`). Notably, **`unseen_maze_2 + Q` fails `0/20` even under `oracle_reset`**, showing the failure is not a detector miss (*Hypothesis:* driven by `alpha=0.55` value propagation).

#### 5.4 Design Sensitivity across `step_cost` and `gamma` (`controls_design_sensitivity.csv` & `controls_design_sensitivity_reward_swap_fixed08.csv`)

1. **`wall_opens` (`controls_design_sensitivity.csv`, $3 \times 3$ grid, `10` seeds/cell = `810` runs):**
   - **`UCB` wins on `wall_opens` — HOLDS in 9/9 cells:** Both `Q+UCB` and `SARSA+UCB` recover **`10/10` in all 9/9 `(step_cost, gamma)` cells**, outperforming `adaptive_epsilon` and `epsilon_greedy` in mean `post_ret` at every $\gamma \in \{0.90, 0.95, 0.99\}$ (`Q+UCB`: `8.45 / 8.00 / 7.19`; `SARSA+UCB`: `8.05 / 8.20 / 8.07`).
   - **Tabular beats DQN on `wall_opens` — HOLDS in 9/9 cells:** `SARSA+UCB` and `Q+UCB` achieve higher `post_ret` and lower `regret` than `DQN+UCB` across every `(step_cost, gamma)` cell (`DQN` collapses across all strategies at $\gamma=0.99$, `-0.02` to `-4.71`).
2. **`reward_swap` with post-change `-0.08` preserved (`controls_design_sensitivity_reward_swap_fixed08.csv`, $3 \times 3$ grid, `n = 20` seeds/cell = `1,620` runs):**
   - **Exact Consistency Verification:** At `(pre_step_cost = -0.05, gamma = 0.95)`, all `180` rows (`9` agent $\times$ exploration configs $\times$ `20` seeds) match `main_comparison.csv` `reward_swap` **identically (`max_abs_diff = 0.00e+00`)**, e.g. `Q+adaptive_epsilon` `3.42 [1.19, 5.82]` (`15/20`) and `DQN+adaptive_epsilon` `3.00 [1.18, 4.54]` (`18/20`).
   - **`adaptive_epsilon` leads on `reward_swap` — HOLDS for $\gamma \in \{0.90, 0.95\}$, BREAKS for DQN at $\gamma=0.99$:** Across all `6` cells with $\gamma \in \{0.90, 0.95\}$, `Q+adaptive_epsilon` (`12/20–15/20`, `post = 2.07–3.42`) and `DQN+adaptive_epsilon` (`14/20–18/20`, `post = 0.05–3.00`) outperform `ucb` and `epsilon_greedy`. At $\gamma = 0.99$, however, `Q+adaptive_epsilon` drops to `-1.16..+0.09` (`6/20–9/20`, CIs overlap `epsilon_greedy`), and `DQN+adaptive_epsilon` collapses (`-3.61..-2.24`, `3/20–8/20`), even trailing `DQN+UCB` at `pre_sc=-0.05, gamma=0.99` (`9/20`, `-2.02` vs `3/20`, `-3.61`), confirming that $\gamma = 0.99$ destabilizes DQN value bootstrapping.

#### 5.5 Impact of Full 20-Seed DQN Equalization (`main_comparison.csv`)

Equalizing DQN to **`n = 20` across all 5 main scenarios** confirms and clarifies three effects:
- On `sudden_goal_move`, `DQN + Adaptive ε` achieves **`14/20` (`3.41 [1.23, 5.38]`)**, now **non-overlapping and strictly above** `Q + Adaptive ε` (`[-2.03, 0.57]`) and `Q + ε-greedy` (`[-2.50, -1.65]`).
- On `gradual_drift`, `DQN + Adaptive ε` strengthens from `7/10` (`0.57 [-1.25, 2.52]`) to **`15/20` (`1.44 [0.13, 2.77]`, `final = 5.38 [2.95, 7.82]`)**, and `DQN + UCB` strengthens from `5/10` to **`13/20` (`regret = 205.99 [178.88, 233.52]`)**.
- On `reward_swap` (`18/20`, `3.00 [1.18, 4.54]`) and `wall_opens` (`DQN + UCB` `18/20`, `3.57 [2.27, 4.84]`, `regret = 210.12` vs `Q+UCB` `145.71`), all `n=10` conclusions hold cleanly with tighter CIs.

#### 5.6 Oracle Mismatch Recomputation: Exact $H=50$ Backward DP vs. $\gamma=0.95$ VI (`controls_oracle_recomputed.csv`)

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

### 6. Critical Analysis & Failure Modes

#### 6.1 Non-Overlapping Confidence-Interval Rankings (Strictly Verified)

Where 95% bootstrap CIs do not overlap, differences are statistically robust across our `n = 20` main comparison (`10` DQN seeds only in `generalization.csv`):
1. **`wall_opens` (Tabular vs. DQN, cumulative regret & post-return):** `Q + UCB` (`[138.11, 154.84]`), `SARSA + UCB` (`[155.54, 162.01]`), and `Q + ε-greedy` (`[154.98, 168.08]`) all achieve strictly lower regret than `DQN + UCB` (`[190.52, 231.55]`), `DQN + Boltzmann` (`[211.43, 255.18]`), and `DQN + ε-greedy` (`[241.77, 284.73]`).
2. **`wall_opens` (Exploration on Q-learning, post-change greedy return):** `Q + UCB` (`[8.33, 8.81]`) > `Q + Boltzmann` (`[6.66, 8.01]`) > `Q + ε-greedy` (`[4.60, 5.40]`); `Q + Boltzmann` also strictly exceeds `Q + Adaptive ε` (`[1.98, 4.64]`).
3. **`sudden_goal_move` (`DQN + Adaptive ε` and Boltzmann / UCB vs. fixed `Q + ε-greedy`):** At equal `n = 20`, `DQN + Adaptive ε` (`[1.23, 5.38]`) strictly outperforms both `Q + ε-greedy` (`[-2.50, -1.65]`) and `Q + Adaptive ε` (`[-2.03, 0.57]`). `Q + Boltzmann` (`[0.10, 3.24]`) strictly exceeds `Q + ε-greedy`, while `SARSA + UCB` (`[0.48, 1.76]`, regret `[186.10, 208.04]`) and `SARSA + Boltzmann` (`[0.75, 4.22]`) strictly exceed `SARSA + ε-greedy` (`[-2.50, -0.80]`, regret `[247.12, 271.63]`).
4. **`reward_swap` (`Adaptive ε` vs. fixed schedules at `n = 20`):** `DQN + Adaptive ε` (`post_ret` `[1.18, 4.54]`, regret `[172.05, 223.13]`) strictly outperforms `DQN + ε-greedy` (`[-4.24, -1.21]`, `[250.12, 291.75]`), `DQN + Boltzmann` (`[-4.96, -3.74]`), and `DQN + UCB` (`[-5.48, -2.70]`). On Q-learning, `Q + Adaptive ε` (`[1.19, 5.82]`) strictly exceeds `Q + ε-greedy` (`[-2.80, 0.92]`) and `Q + UCB` (`[-4.00, -2.75]`).
5. **`gradual_drift` (`Boltzmann` / `DQN + Adaptive ε` vs. `Q + UCB`):** `Q + Boltzmann` (`[0.55, 3.74]`), `SARSA + UCB` (`[-0.53, 0.89]`), and `DQN + Adaptive ε` (`[0.13, 2.77]`) all achieve strictly higher post-change greedy returns than `Q + UCB` (`[-2.50, -1.74]`).
6. **`unseen_maze_2` (`SARSA + Adaptive ε` vs. others):** `SARSA + Adaptive ε` (`20/20`, `post_ret` `[6.88, 8.10]`, regret `[162.94, 178.87]`) strictly outperforms all other tested generalization agents on `unseen_maze_2` (`Q + ε-greedy` `[-1.94, -0.16]`, `DQN + Adaptive ε` `[-2.50, 0.22]`).

Where CIs overlap (e.g., `sudden_goal_move` cumulative regret across `Q + Boltzmann`, `Q + ε-greedy`, `DQN + Adaptive ε`, and `SARSA + UCB`; and `stochastic_slip` `post_ret` across `DQN + Adaptive ε` `[-1.40, 1.84]`, `DQN + ε-greedy` `[-1.99, 1.47]`, and `SARSA + Boltzmann` `[-1.78, 0.65]`), differences are **within sampling noise** and we do not rank them.

#### 6.2 Why Agents Fail After Epsilon Decay & Slow Adaptation vs. Extended-Horizon Non-Recovery

Fixed-schedule `ε-greedy` fails within the 5,000-step budget on `sudden_goal_move` (`1/20` recovery for `Q`, `3/20` for `SARSA`) and `reward_swap` (`8/20` for `DQN`, `3/20` for `SARSA`) because $\varepsilon_t$ decays before $t_{\text{change}} = 2500$ (`far_(0,7)` fails `0/20` vs `near_(6,4)` `20/20`). However, Section 5.1's `10,000`-step control distinguishes two patterns:
- **Slow recovery vs. non-recovery at the extended horizon:** `Q + ε-greedy` on `sudden_goal_move` reaches **`20/20`** given `7,500` post-change steps (`4780 ± 1079` steps), whereas **`Q + Boltzmann` on `reward_swap` (`13/20 -> 13/20`)** did not recover even at the extended horizon (`7/20` seeds stayed locked in a safe non-goal policy through step `10,000`).
- **Stale positive $Q$-value bootstrapping (`Hypothesis`):** Even when `adaptive_epsilon` boosts $\varepsilon$ to `0.80` right after $t_{\text{change}}$ (`2.00` detections on `sudden_goal_move`), Q-values along the old `(1,1)->(5,5)` corridor hold values up to `+9.65`. While those phantom values decay via `max_a' Q(s',a')` reverberations across neighbors, greedy steps `(1 - ε)` pull trajectories back toward the old corridor, leaving `Q + Adaptive ε` at `6/20` (5k) and `9/20` (10k) — vs `15/20 -> 19/20` on `reward_swap` where the old goal turns immediately into a `-10` trap.
- **Unexpected `q_eps_fast_decay_trap` recovery (`20/20` vs `1/20`):** *Hypothesis:* Early decay (`eps_decay=833`, $\varepsilon=0.005$) leaves unvisited cells at $Q = 0.0$ while step cost `-0.05` drives visited cells negative after $t_{\text{change}}$, turning near-greedy action selection into systematic flooding toward unvisited $Q=0$ cells.

#### 6.3 Why DQN Lags Tabular Methods on `wall_opens`, Yet Competes on `sudden_goal_move` / `reward_swap` / `stochastic_slip`

DQN (`8,580` weights) clearly underperforms tabular Q/SARSA (`256` entries) on `wall_opens` even at equal `n = 20`: DQN's post-change greedy return is `-0.05` (`ε-greedy`), `-0.19` (`adaptive_epsilon`), and `3.57` (`ucb`, regret `210.12`), whereas tabular `Q+UCB`/`SARSA+UCB` achieve `8.53–8.57` (regret `145.71–158.97`). Three factors explain this gap:
1. **Orthogonal one-hot interference & instability:** Shared `64->64->64->4` weights across orthogonal one-hot inputs cause newly opened `(3,3)` gradients to perturb unrelated states, driving pre-change policy flip rates of **`39.1%–42.4%`** on `wall_opens` (`35.3%–42.6%` on `sudden_goal_move`) vs **`15.8%–30.1%`** tabular (`14.6%–30.3%` on `sudden_goal_move`), and `127.1–135.8` oscillations per run (`128.2–140.8` on `sudden_goal_move`).
2. **Sample inefficiency & replay lag:** DQN requires `1033–1667` steps even on recovered `wall_opens` runs (falling back to `1210`–`2500` in 3x horizon) because sampling `buffer_size = 1000` mixes old trajectories with post-change transitions (`4000` buffer lowers `final_ret` to `2.42`; removing replay collapses `wall_opens` to `0/10`).
3. **Where DQN is competitive (`Hypothesis`):** With `n = 20` across all 5 scenarios, `DQN + Adaptive ε` outperforms `Q + Adaptive ε` on `sudden_goal_move` (`14/20`, `post = 3.41` vs `6/20`, `-0.84`), achieves `18/20` (`final = 10.03`) on `reward_swap`, reaches `15/20` (`post = 1.44 [0.13, 2.77]`) on `gradual_drift`, and preserves `13/20` true $H=50$ optimum recovery on `stochastic_slip` (zero drop from `VI_95`, while tabular `Q`/`SARSA` drop). Smooth mini-batch averaging appears less prone than `alpha=0.55` tabular Q-learning to locking into deterministic dead-end cycles or taking sub-optimal trap-adjacent `6.5` shortcuts.

#### 6.4 Exploration Trade-Offs, Catastrophic Forgetting, and Honest Failure Cases

- **Boltzmann softmax** excels on `sudden_goal_move` (`17/20` at 5k, `20/20` at 10k for Q & SARSA) and `gradual_drift` (`16/20` Q), except on `reward_swap` where `7/20` seeds did not recover even at the extended `10,000`-step horizon.
- **UCB count bonus** is near-optimal on `wall_opens` (**`20/20`**, `330–340` steps, regret `145.71–158.97`, invariant across all 9 `(step_cost, gamma)` settings) and `SARSA` drift (`18/20`), but fails on `Q + reward_swap` (`1/20`) and `Q + stochastic_slip` (`0/20`) without count resets.
- **Adaptive $\varepsilon$ (detector)** leads on `reward_swap` (`Q` `15/20 -> 19/20`, `DQN` `18/20 -> 19/20`; robust across $\gamma \le 0.95$ and $\pm 30\%$ threshold/EMA variations on unseen mazes), and matches `oracle_reset` on `unseen_maze_1` (`11/20`, `15/20`, `7/10`) and `SARSA unseen_maze_2` (`20/20`), while trailing `oracle_reset` on `two_changes` (`3/20 vs 9/20` Q; `0/20 vs 5/20` SARSA).
- **Catastrophic Forgetting:** Across `reward_swap` and `two_changes`, `forgetting_drop` reaches `16.69–17.98` (DQN / Q) and `14.86`, confirming rapid overwrite of pre-change optimal behavior.
- **Additional Honest Failures:** `Random` (`0/20` across all scenarios under $H=50$ oracle), `two_changes + SARSA + Adaptive ε` (`0/20`, slow `alpha=0.20`), `unseen_maze_2 + Q` (`0/20` even with `oracle_reset`, pointing to `alpha=0.55` rather than detector miss), and `DQN` under $\gamma=0.99$ (`wall_opens` & `reward_swap`).

#### 6.5 Limitations

1. **Main Grid Scale & Representation:** Experiments use $8 \times 8$ discrete `GridWorld` MDPs with one-hot DQN inputs; deep representation benefits are not tested on continuous/pixel observations.
2. **Design & Detector Coupling:** As documented in Sections 1.4 and 2, the scenario layout (`step_cost=-0.05`, $\gamma=0.95$) and baseline `adaptive_epsilon` thresholds were refined using pilot and main scenarios; Sections 5.2–5.4 independently validate those choices across 3 tuning layouts, $\pm 30\%$ unseen perturbations, and $3 \times 3$ `(step_cost, gamma)` grids (note `DQN` stays at `n=10` in `generalization.csv` and `wall_opens` design sensitivity, whereas all 5 main scenarios and `reward_swap` design sensitivity have `n=20`).
3. **Single-Strategy Tuning & $\alpha$-Dependence:** Default `tuned HPs` come from `epsilon_greedy` on `tuning_layout` (`Q alpha=0.55` was an outlier relative to `0.35` selected on `tuning_layout_2/3`; Section 5.2 shows `Q vs SARSA` rankings invert with $\alpha$).
4. **Discounted Training Oracle vs. Finite-Horizon Evaluation:** Agents train with $\gamma=0.95$ while Section 5.6 shows the $H=50$ undiscounted optimal return differs by `+2.238` (`8.744` vs `6.506`) on `stochastic_slip`.
5. **Checkpoint Resolution:** Greedy evaluations occur every `200` environment steps (`adaptation_steps` quantized to multiples of `200`).

---

### 7. Conclusion

Which agent and exploration strategy adapt best to changing environments? Combining the **equalized `n = 20` main comparison across all 5 scenarios**, exact $H=50$ oracle checks, 3× horizon, $\alpha$-sweep, detector-robustness, and `(step_cost, gamma)` sensitivity controls:
1. **Structural shifts & continuous tracking (`wall_opens`, `sudden_goal_move`, `gradual_drift`):** **Tabular SARSA paired with UCB or Boltzmann** (and **Tabular Q-learning with Boltzmann**) adapt most reliably (`wall_opens`: **`20/20`** in `330–340` steps, `regret = 145.71–158.97`; `sudden_goal_move`: `SARSA+UCB` **`20/20`** and `SARSA/Q+Boltzmann` **`17/20` at 5k / `20/20` at 10k**). Control runs show `SARSA+UCB` dominates `Q+UCB` across all $\alpha \in \{0.20, 0.35, 0.55\}$ on `sudden_goal_move`, and `UCB` wins on `wall_opens` across all 9 `(step_cost, gamma)` pairs.
2. **Sharp reward inversions (`reward_swap`):** **Change-triggered `adaptive_epsilon`** achieves the strongest recovery on both **DQN (`18/20` at 5k / `19/20` at 10k, `regret = 197.04`)** and **Q-learning (`15/20` at 5k / `19/20` at 10k, `regret = 172.63`)**, remaining invariant to $\pm 30\%$ threshold/EMA variations on unseen mazes and holding across all $\gamma \in \{0.90, 0.95\}$ step-cost combinations (weakening/reversing at $\gamma = 0.99$).
3. **Tabular vs. DQN, Horizons & Stochastic Oracle:** On a $64$-state grid, DQN incurs higher policy instability (`35.3%–42.6%` pre-change flip rates vs `14.6%–30.3%` tabular) and lags tabular `UCB` across all 9 `(step_cost, gamma)` cells on `wall_opens` (`regret 210.12 [190.52, 231.55]` vs `145.71 [138.11, 154.84]`); yet with `n = 20` equalized seeds, `DQN + adaptive_epsilon` strictly outperforms `Q + adaptive_epsilon` on `sudden_goal_move` (`14/20`, `3.41` vs `6/20`, `-0.84`), reaches `15/20` on `gradual_drift`, and preserves `13/20` true $H=50$ optimum (`8.744`) recovery on `stochastic_slip` while tabular recovery halves under the stricter `7.870` threshold.


<div style="page-break-after: always;"></div>

---

## Chapter IV (Section IV.4): Investigating the Computational Complexity of Self-Attention

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section4_attention/` (Seed = `42`, PyTorch `2.15.0`)

---

### 1. Mathematical Formulation & Theoretical Derivations

#### 1.1 Scaled Dot-Product Self-Attention

Given an input sequence $X \in \mathbb{R}^{n \times d}$ of $n$ tokens with embedding dimension $d$ (or per-head projections $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{n \times d_k}$, $V \in \mathbb{R}^{n \times d_v}$ with $d_k = d_v = d / h$ for $h$ heads), standard full self-attention computes:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

where the row-wise softmax for query $i \in \{1, \dots, n\}$ and key $j \in \{1, \dots, n\}$ is:

$$A_{ij} = \frac{\exp(S_{ij})}{\sum_{m=1}^{n} \exp(S_{im})}, \qquad S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{n \times n}.$$

#### 1.2 Why Divide by $\sqrt{d_k}$? (Variance & Softmax Saturation Proof)

Suppose the components of query vector $q \in \mathbb{R}^{d_k}$ and key vector $k \in \mathbb{R}^{d_k}$ are independent zero-mean, unit-variance random variables:

$$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0, \qquad \mathrm{Var}(q_r) = \mathrm{Var}(k_r) = 1 \quad (r = 1, \dots, d_k).$$

Because $q_r$ and $k_r$ are independent, $\mathbb{E}[q_r k_r] = 0$ and:

$$\mathrm{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - (\mathbb{E}[q_r k_r])^2 = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = 1.$$

Summing over all $d_k$ independent terms gives the dot product $q \cdot k = \sum_{r=1}^{d_k} q_r k_r$:

$$\mathbb{E}[q \cdot k] = 0, \qquad \mathrm{Var}(q \cdot k) = \sum_{r=1}^{d_k} \mathrm{Var}(q_r k_r) = d_k.$$

Thus the standard deviation of raw attention logits grows as $\sqrt{d_k}$. Without scaling, large $d_k$ pushes the largest logit far above the others, driving softmax toward a one-hot vector ($A_{i, j^*} \to 1$, others $\to 0$). Since the softmax Jacobian is:

$$\frac{\partial A_{ij}}{\partial S_{im}} = A_{ij}(\delta_{jm} - A_{im}),$$

when $A_{i, j^*} \to 1$, both $1 - A_{i, j^*} \to 0$ and $A_{im} \to 0$ ($m \neq j^*$), causing gradients through softmax to vanish on saturated rows. Dividing $Q K^\top$ by $\sqrt{d_k}$ rescales variance back to $\mathrm{Var}((q \cdot k)/\sqrt{d_k}) = d_k / (\sqrt{d_k})^2 = 1$, independent of $d_k$.

#### 1.3 Time & Memory Complexity Derivations

Let batch size be $B$, sequence length $n$, total embedding dimension $d$, and number of heads $h$ ($d_k = d/h$). Ignoring input/output projection layers $O(B n d^2)$ (which are identical across attention kernels), the kernel costs are:

1. **Full Self-Attention:**
   - $S = Q K^\top / \sqrt{d_k}$: per head, multiplies $(n \times d_k)$ by $(d_k \times n)$, costing $2 B h n^2 d_k = 2 B n^2 d$ FLOPs.
   - Row-wise $\text{softmax}(S)$: ~5 ops/element across $(B, h, n, n)$ $\implies 5 B h n^2$ FLOPs.
   - $A V$: multiplies $(n \times n)$ by $(n \times d_k)$ per head $\implies 2 B h n^2 d_k = 2 B n^2 d$ FLOPs.
   - **Total Time:** $\mathcal{O}(B n^2 d + B h n^2) = \mathcal{O}(n^2 d)$.
   - **Peak Memory:** Materializing the score matrix $S$ and attention weight matrix $A$ requires storing $2 B h n^2$ floats, i.e., **$\mathcal{O}(n^2)$** memory (in addition to $\mathcal{O}(n d)$ activations).

2. **Sparse Local Sliding-Window Attention (Chunked Banded):**
   - Each query $i$ attends only to keys $j$ with $|i - j| \le \lfloor w/2 \rfloor$ (local span $\approx w$).
   - Processing queries in chunks of size $L$ slices key blocks of size at most $L + 2\lfloor w/2 \rfloor$.
   - Across $n / L$ chunks, total $(q, k)$ pairs evaluated are $\approx n (L + w)$, giving **Time $\mathcal{O}(n w d)$** (linear in $n$ for fixed $w$).
   - Because each chunk's score tensor has size $B h \times L \times (L + w)$, intermediate score memory is **$\mathcal{O}(w^2)$** (constant in $n$!), while total activation memory (input/output tensors) is **$\mathcal{O}(n d)$**.

3. **Kernel Linear Attention ($\phi(x) = \text{elu}(x) + 1$):**
   - Using associativity of matrix multiplication, $\text{LinAttn}(Q, K, V) = \frac{\phi(Q)(\phi(K)^\top V)}{\phi(Q)\sum_j \phi(k_j)}$.
   - Computing $M = \phi(K)^\top V \in \mathbb{R}^{d_k \times d_k}$ per head takes $2 B h n d_k^2 = 2 B n d^2 / h$ FLOPs; multiplying $\phi(Q) M$ takes another $2 B n d^2 / h$ FLOPs.
   - **Total Time:** **$\mathcal{O}(n d^2 / h)$** (linear in $n$, quadratic in $d$).
   - **Memory:** Compact state $M$ uses $\mathcal{O}(d^2 / h)$ bytes plus $\mathcal{O}(n d)$ activations $\implies$ **$\mathcal{O}(n d + d^2 / h)$** (linear in $n$).

4. **Simple Elman RNN & Token-Wise Linear Baselines:**
   - **Simple RNN:** $h_t = \tanh(x_t W_{ih}^\top + h_{t-1} W_{hh}^\top)$ requires $4 B n d^2$ FLOPs (**Time $\mathcal{O}(n d^2)$**, **Memory $\mathcal{O}(n d)$**), matching linear attention asymptotically, *but* has a sequential dependency across $t = 1 \dots n$ that blocks parallelism.
   - **Linear Layer:** $Y = X W^\top$ requires $2 B n d^2$ FLOPs (**Time $\mathcal{O}(n d^2)$**, **Memory $\mathcal{O}(n d)$**) with full parallelism across $n$.

| Mechanism | Time Complexity (Kernel) | Intermediate Score / State Memory | Total Peak Activation Memory | Parallel Across $n$? |
| :--- | :---: | :---: | :---: | :---: |
| Full Attention | $\mathcal{O}(n^2 d)$ | $\mathcal{O}(h n^2)$ | $\mathcal{O}(n^2 + n d)$ | Yes |
| Sparse Window ($w$) | $\mathcal{O}(n w d)$ | $\mathcal{O}(h w^2)$ | $\mathcal{O}(n d + w^2)$ | Yes |
| Linear Attention | $\mathcal{O}(n d^2 / h)$ | $\mathcal{O}(d^2 / h)$ | $\mathcal{O}(n d + d^2 / h)$ | Yes |
| Simple RNN Baseline | $\mathcal{O}(n d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(n d)$ | No (Sequential) |
| Linear Layer Baseline | $\mathcal{O}(n d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(n d)$ | Yes |

---

### 2. Experimental Setup

All experiments were executed reproducibly using `python3 main.py --full` (`SEED = 42`) on the hardware/software configuration logged in `results/hardware_info.json`:

- **OS / Architecture:** Darwin 24.6.0 (`arm64`)
- **CPU:** Apple M1 (8 logical cores; `torch.get_num_threads() = 4`)
- **GPU:** None (`cuda_available = False`, active device = `cpu`)
- **Python / PyTorch:** Python `3.13.4`, PyTorch `2.15.0`
- **Correctness Verification:** All 8 unit tests in `test_attention.py` passed (`full_attention` matches `torch.nn.functional.scaled_dot_product_attention` to $< 10^{-5}$ on 3D, 4D, and causal-masked inputs; chunked `sparse_attention` matches an explicit banded mask to $< 10^{-5}$; associative `linear_attention` matches the explicit $n \times n$ kernel matrix to $< 10^{-5}$).
- **Timing, Memory & Completion Scope:** Median and IQR of `time.perf_counter()` over **10 repeats** after **2 warm-up runs** (`--full` mode). The sequence-length sweep ran across **$n \in \{128, 256, 512, 1024, 2048, 4096\}$** (`d = 128, h = 4, w = 32, B = 1`), and the dimension, head, window, precision, batch, and input-structure sweeps used **$n = 1024$**. All **99 benchmark rows** completed with `status = ok` up to the largest length **$n = 4096$**; **no configurations were skipped due to OOM** on this machine (peak tensor memory at $n = 4096$ for `full` was `258.00 MB`, well within system RAM). Because Python's `tracemalloc` only captures Python heap objects (`392 B – 328.9 KB`) and misses C++ ATen tensor buffers on CPU, empirical peak tensor memory was recorded via `torch.profiler(..., profile_memory=True)` alongside exact analytical `score_matrix_bytes`.

---

### 3. Results & Empirical Complexity Fitting

#### 3.1 Sequence Length Scaling ($d=128, h=4, w=32, B=1$)

| $n$ | Full Time (ms) | Sparse Time (ms) | Linear Time (ms) | RNN Time (ms) | Linear Layer (ms) | Full Mem (MB) | Sparse Mem (MB) | Linear Mem (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.0974 | 0.2987 | 0.1570 | 0.7600 | 0.0147 | 0.3125 | 0.2344 | 0.1270 |
| 256 | 0.4203 | 0.6379 | 0.3101 | 1.4662 | 0.0188 | 1.1250 | 0.4844 | 0.2539 |
| 512 | 1.4033 | 1.2463 | 0.4540 | 3.1602 | 0.0318 | 4.2500 | 0.9844 | 0.5078 |
| 1024 | 6.2230 | 2.4547 | 0.5403 | 6.0134 | 0.0542 | 16.5000 | 1.9844 | 1.0156 |
| 2048 | 24.4049 | 4.8936 | 0.9815 | 12.0280 | 0.0675 | 65.0000 | 3.9844 | 2.0312 |
| 4096 | 112.1251 | 10.2182 | 2.1298 | 24.5185 | 0.2111 | 258.0000 | 7.9844 | 4.0625 |

At the largest sequence length **$n = 4096$**:
- **Sparse vs Full:** `10.97×` faster (`10.2182 ms` vs `112.1251 ms`), `32.31×` lower empirical peak tensor memory (`7.9844 MB` vs `258.0000 MB`), and `8192×` smaller intermediate score matrix (`32 KB` vs `256 MB`).
- **Linear vs Full:** `52.65×` faster (`2.1298 ms` vs `112.1251 ms`) and `63.51×` lower empirical peak tensor memory (`4.0625 MB` vs `258.0000 MB`).
- **Linear vs RNN:** `11.51×` faster (`2.1298 ms` vs `24.5185 ms`), aided by $3.86\times$ fewer FLOPs (`69.73M` vs `269.48M`) from $\mathcal{O}(n d^2 / h)$ multi-head linear scaling plus parallel sequence execution.

#### 3.2 Log-Log Linear Regression ($\log_{10} y = \alpha \log_{10} n + \beta$)

| Method | Time Slope (All $n$) | $R^2$ (All) | Time Slope ($n \ge 256$) | $R^2$ (Tail) | Theory Time Slope | Empirical Mem Slope | Mem $R^2$ | Score Bytes Slope | Theory Mem Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | **2.0163** | 0.9992 | **2.0239** | 0.9986 | 2.0 | **1.9417** | 0.9998 | 2.0000 | 2.0 |
| `sparse` | **1.0079** | 0.9997 | **0.9977** | 0.9997 | 1.0 | **1.0167** | 0.9999 | 0.0000 | 1.0 (act) / 0.0 (chunk) |
| `linear` | **0.6871** | 0.9672 | **0.6672** | 0.9426 | 1.0 | **1.0000** | 1.0000 | 0.0000 | 1.0 |
| `rnn` | **1.0027** | 0.9996 | **1.0056** | 0.9994 | 1.0 | **1.0000** | 1.0000 | — | 1.0 |
| `linear_layer` | **0.7292** | 0.9481 | **0.8064** | 0.9461 | 1.0 | **1.0000** | 1.0000 | — | 1.0 |

![Log-log execution time scaling vs sequence length n](../section4_attention/results/plot_loglog_time_vs_n.png)
*Figure 1: Log-log wall-clock execution time vs sequence length $n \in [128, 4096]$ (`--full`, `10` repeats, `seed=42`, $d=128, h=4, w=32$). Full attention achieves slope `2.02` ($R^2 = 0.999$), Sparse achieves `1.01` ($R^2 = 1.000$), crossing over Full at $n=512$, and Simple RNN achieves `1.00` ($R^2 = 1.000$), crossing below Full at $n=1024$.*

![Log-log memory scaling vs sequence length n](../section4_attention/results/plot_loglog_memory_vs_n.png)
*Figure 2: Left: Empirical peak CPU tensor memory (via `torch.profiler`) confirms quadratic growth for Full (slope `1.94`, reaching `258.0 MB` at $n=4096$) vs linear growth for Sparse (`1.02`, `7.98 MB`) and Linear (`1.00`, `4.06 MB`). Right: Intermediate score/state matrix bytes stay constant for chunked Sparse (`32 KB`, slope `0.00`) and Linear (`16 KB`, slope `0.00`), while Full grows quadratically (`0.25 MB` $\to$ `256.0 MB`, slope `2.00`).*

![Theory vs empirical overlay](../section4_attention/results/plot_theory_vs_empirical.png)
*Figure 3: Normalized theoretical FLOP growth (dashed) vs empirical wall-clock growth relative to $n=128$ (left), and wall-clock time against analytical MFLOPs (right). Full and Sparse track their theoretical FLOP slopes tightly up to $n=4096$, whereas Linear sits below its theoretical growth line (*Hypothesis:* fixed PyTorch dispatch overhead at sub-millisecond runtimes).*

![Sparse speedup and memory reduction](../section4_attention/results/plot_sparse_speedup.png)
*Figure 4: Speedup over full attention ($T_{\text{full}} / T_{\text{method}}$, left) and memory reduction factor (right). At $n=4096$, Sparse reaches a `10.97×` wall-clock speedup and `8192×` score-matrix byte reduction (`32.31×` empirical tensor memory reduction); Linear reaches a `52.65×` speedup.*

#### 3.3 Embedding Dimension ($d$) and Head Count ($h$) Sweeps ($n=1024$)

At fixed $n=1024, h=4$, sweeping $d \in \{64, 128, 256, 512\}$ showed:
- **`rnn`:** `4.5130 ms` ($d=64$) $\to$ `5.8117 ms` ($d=128$) $\to$ `7.5831 ms` ($d=256$) $\to$ `14.8390 ms` ($d=512$), reflecting $\mathcal{O}(n d^2)$ scaling.
- **`linear`:** `0.4764 ms` $\to$ `0.5578 ms` $\to$ `0.9460 ms` $\to$ `2.3430 ms` (`4.92×` increase from $d=64$ to $d=512$).
- **`full`:** `5.7646 ms` ($d=64$) $\to$ `5.7231 ms` ($d=128$) $\to$ `6.4835 ms` ($d=256$) $\to$ `7.7149 ms` ($d=512$). Notice that between $d=64$ and $d=128$, runtime is essentially flat (`5.76 ms` vs `5.72 ms`) because the $16\text{ MB}$ $n \times n$ score matrix and softmax are memory-bandwidth bound at small $d$.
- **`sparse`:** `2.3877 ms` $\to$ `2.4591 ms` $\to$ `2.5657 ms` $\to$ `3.0317 ms` (gentle growth).

At fixed $n=1024, d=256$, sweeping $h \in \{1, 2, 4, 8, 16\}$ revealed a sharp divergence between FLOPs and wall-clock time:
- **Full Attention:** Analytical FLOPs increase by only **7.3%** (`1079.0 MFLOPs` at $h=1$ to `1157.6 MFLOPs` at $h=16$), yet median runtime **jumps $9.51\times$** (`2.4230 ms` $\to$ `23.0474 ms`) as score-matrix bytes scale $16\times$ (`4.00 MB` $\to$ `64.00 MB`).
- **Sparse Attention:** Runtime rises $2.19\times$ (`2.0610 ms` $\to$ `4.5045 ms`; FLOPs `66.4` $\to$ `71.2 MFLOPs`).
- **Linear Attention:** Analytical FLOPs **drop $14.9\times$** (`269.7` $\to$ `18.1 MFLOPs`) because $d_k = d/h$ shrinks the $(d_k \times d_k)$ state (`0.25 MB` $\to$ `0.02 MB`), keeping runtime flat/slightly lower (`1.0213 ms` at $h=1$, peaking slightly at `1.4627 ms` at $h=2$, then `0.8977 ms` at $h=16$).

![Time vs embedding dimension d](../section4_attention/results/plot_time_vs_d.png)
*Figure 5: Execution time vs embedding dimension $d$ ($n=1024, h=4$). Sequential RNN grows steeply with $d^2$ and crosses above Full Attention for $d \ge 128$.*

![Time vs number of heads h](../section4_attention/results/plot_time_vs_heads.png)
*Figure 6: Execution time (left) and analytical FLOPs (right) vs head count $h$ at fixed $n=1024, d=256$. Full attention runtime climbs $9.51\times$ despite nearly flat FLOPs because $h$ multiplies the $n \times n$ score tensor size by $h$ (`4 MB` $\to$ `64 MB`) and shrinks $d_k$.*

#### 3.4 Approximation Error vs Window Size ($n=1024, d=128, h=4$)

| Window $w$ | Random Input Rel. Error | Structured Input Rel. Error | Sparse Time (ms, Random) | Sparse Time (ms, Structured) |
| ---: | :---: | :---: | :---: | :---: |
| 16 | 6.7250 | 1.3492 | 2.4769 | 2.3924 |
| 32 | 4.9000 | 1.1634 | 2.4944 | 2.4228 |
| 64 | 3.7058 | 0.9637 | 2.5001 | 1.9588 |
| 128 | 2.6507 | 0.8216 | 2.8528 | 2.8381 |

Full attention reference runtimes at $n=1024$ were `6.2036 ms` (random) and `5.9913 ms` (structured), averaging `6.10 ms`.

![Approximation error vs window size](../section4_attention/results/plot_error_vs_window.png)
*Figure 7: Relative error $\|O_{\text{full}} - O_{\text{sparse}}\|_F / \|O_{\text{full}}\|_F$ vs window $w$ at $n=1024$ (left) and runtime vs $w$ (right, full baseline $= 6.10\text{ ms}$).*

#### 3.5 Ablations: Removing $1/\sqrt{d_k}$ Scaling & Synthetic Long-Range Retrieval

| $d_k$ | Scaled Var | Unscaled Var | Scaled Entropy | Unscaled Entropy | Unscaled Sat. Rows ($p_{\max}>0.99$) | Scaled Med. $\|\nabla_S L\|_2$ | Unscaled Med. $\|\nabla_S L\|_2$ |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 1.0464 | 7.9709 | 4.3469 | 2.4833 | 0.39% | $2.43 \times 10^{-5}$ | $1.98 \times 10^{-4}$ |
| 16 | 1.0135 | 15.7449 | 4.3425 | 1.6933 | 0.78% | $2.09 \times 10^{-5}$ | $2.91 \times 10^{-4}$ |
| 32 | 0.9962 | 31.9094 | 4.3703 | 1.0216 | 5.86% | $1.62 \times 10^{-5}$ | $3.09 \times 10^{-4}$ |
| 64 | 1.0109 | 63.9276 | 4.3602 | 0.6859 | 17.19% | $1.51 \times 10^{-5}$ | $2.75 \times 10^{-4}$ |
| 128 | 1.0344 | 128.8469 | 4.3498 | 0.4484 | 25.39% | $1.46 \times 10^{-5}$ | $2.30 \times 10^{-4}$ |
| 256 | 0.9994 | 258.1651 | 4.3662 | 0.2943 | 43.95% | $1.30 \times 10^{-5}$ | $8.89 \times 10^{-5}$ |
| 512 | 1.0093 | 516.7407 | 4.3649 | 0.2104 | 56.25% | $1.30 \times 10^{-5}$ | $1.68 \times 10^{-5}$ |
| 1024 | 1.0104 | 1031.9816 | 4.3633 | 0.1440 | **68.16%** | $1.28 \times 10^{-5}$ | **$2.29 \times 10^{-6}$** |

In the synthetic 4-class first-token retrieval task (`w = 64`, half-window $= 32$), test accuracy across $n \in \{16, 32, 64, 128, 256, 512\}$ was:
- $n=16$ (dist 15): Full `100.00%`, Sparse `100.00%`, Linear `99.61%`
- $n=32$ (dist 31): Full `100.00%`, Sparse `100.00%`, Linear `99.61%`
- $n=64$ (dist 63 > 32): Full `100.00%`, **Sparse `29.69%`** (random chance), Linear `96.48%`
- $n=128$ (dist 127 > 32): Full `100.00%`, **Sparse `23.83%`**, Linear `92.19%`
- $n=256$ (dist 255 > 32): Full `100.00%`, **Sparse `25.00%`**, Linear `78.52%`
- $n=512$ (dist 511 > 32): Full `100.00%`, **Sparse `25.39%`**, Linear `55.47%`

![Ablations and retrieval task](../section4_attention/results/plot_ablations.png)
*Figure 8: (a) Empirical $\mathrm{Var}(q \cdot k) \approx d_k$ without scaling; (b) Softmax entropy collapses without scaling; (c) Median per-row score gradient drops $135\times$ from $d_k=32$ (`3.09e-4`) to $1024$ (`2.29e-6`) as `68.16%` of rows saturate; (d) Long-range retrieval accuracy up to $n=512$ collapses sharply at $n > w/2$ for 1-layer sparse attention and decays steadily to `55.47%` for linear attention.*

#### 3.6 Generalization Tests ($n=1024, d=128, h=4, w=32$)

- **Precision (`dtype_sweep`):**
  - `float32`: Full `5.9095 ms` (`16.50 MB`), Sparse `2.4265 ms` (`1.98 MB`), Linear `0.5362 ms` (`1.02 MB`).
  - `bfloat16`: Full `93.0319 ms` (`8.25 MB`, **15.74× slower**), Sparse `7.3691 ms` (`0.99 MB`, `3.04×` slower), Linear `1.8900 ms` (`0.51 MB`, `3.52×` slower). Relative errors vs `bfloat16` full attention (`5.0017` sparse, `0.7770` linear) match `float32` (`5.0173` sparse, `0.7763` linear).
  - `float16`: Full `93.3302 ms` (`8.25 MB`, **15.79× slower**), Sparse `7.2945 ms` (`0.99 MB`, `3.01×` slower), Linear `2.2242 ms` (`0.51 MB`, `4.15×` slower).
- **Batch Size (`batch_sweep`, $B \in \{1, 4, 8\}$):**
  - `full`: `5.8801 ms` (`16.50 MB`) $\to$ `24.3682 ms` (`66.00 MB`) $\to$ `52.6366 ms` (`132.00 MB`).
  - `sparse`: `2.4285 ms` (`1.98 MB`) $\to$ `6.5735 ms` (`17.81 MB`) $\to$ `11.3344 ms` (`35.63 MB`).
  - `linear`: `0.6215 ms` (`1.02 MB`) $\to$ `3.0234 ms` (`10.00 MB`) $\to$ `6.1373 ms` (`20.00 MB`).
- **Input Structure (`device_input_sweep`, CPU only):** Runtime is virtually invariant to input structure (`full`: `6.0756 ms` random vs `6.1034 ms` structured; `sparse`: `2.4435 ms` vs `2.4257 ms`; `linear`: `0.5272 ms` vs `0.4993 ms`), while Sparse approximation error drops `4.48×` on structured inputs (`5.2006` $\to$ `1.1621`), whereas Linear error increases slightly (`0.7636` $\to$ `0.9177`).

![Precision and batch size generalization](../section4_attention/results/plot_generalization.png)
*Figure 9: Left: Precision sweep on Apple M1 CPU (`n=1024, d=128, h=4`) shows `bfloat16` and `float16` are ~15.8× slower for full attention despite halving memory. Right: Batch size scaling ($B \in \{1, 4, 8\}$) scales runtime roughly linearly (`8.95×` for Full, `4.67×` for Sparse, `9.87×` for Linear from $B=1$ to $B=8$).*

---

### 4. Critical Analysis

1. **Asymptotic Slopes vs Small-$n$ Dispatch Overhead:**  
   Extending $n$ to `4096` puts `full` (`2.0163`, $R^2 = 0.9992$; tail `2.0239`) and `sparse` (`1.0079`, $R^2 = 0.9997$; tail `0.9977`) directly onto their theoretical exponents of `2.0` and `1.0`. At $n = 2048$ and $4096$, quadratic compute (`24.4 ms` and `112.1 ms`) completely swamps sub-millisecond PyTorch dispatch overhead. By contrast, **`linear` attention** still yields a sub-linear log-log slope of **`0.6871`** ($R^2 = 0.9672$; tail `0.6672`) even up to $n = 4096$, because its total FLOP count is so low that runtime remains under `1 ms` through $n = 2048$ (`0.157 ms` $\to$ `0.982 ms`) and only enters true $2\times$ linear doubling between $n = 2048 \to 4096$ (`0.982 ms` $\to$ `2.130 ms`, `2.17×`). Similarly, `linear_layer` stays under `0.22 ms` at $n = 4096$ (slope `0.7292`). Meanwhile, empirical peak tensor memory matches theory cleanly across all methods (`1.94` full, `1.02` sparse, `1.00` linear/RNN/linear_layer).

2. **Cache, Bandwidth, and Parallelism Effects:**  
   - **RNN vs Linear Attention:** Both are $\mathcal{O}(n d^2)$, yet at $n=4096$ `simple_rnn_baseline` takes `24.52 ms` vs `2.13 ms` for `linear_attention` (**$11.51\times$ slower**), because RNN's $t$-loop cannot parallelize across sequence tokens and incurs 4096 Python loop iterations.
   - **Head Count Explosion in Full Attention:** Splitting $d=256$ into $h=16$ heads ($d_k=16$) at $n=1024$ increases score-matrix memory $16\times$ (`4.0 MB` $\to$ `64.0 MB`), (*Hypothesis:* overflowing CPU caches and making row-wise `softmax` memory-bandwidth bound while shrinking per-head $d_k$), causing a **$9.51\times$ slowdown** despite only `+7.3%` more FLOPs.
   - **Crossover Point of Chunked Sparse Attention:** For $n \le 256$, chunked `sparse_attention` is *slower* than `full_attention` (`0.299 ms` vs `0.097 ms` at $n=128$; `0.638 ms` vs `0.420 ms` at $n=256$) due to Python chunk-loop overhead (`n / chunk_size` iterations + mask creation). It crosses over at $n = 512$ (`1.246 ms` vs `1.403 ms`) and achieves a `10.97×` speedup by $n = 4096$.

3. **Memory Limits & OOM Behavior:**  
   Full attention allocates $4 B h n^2$ bytes in `fp32` for scores alone (plus $4 B h n^2$ for softmax weights). In this run (`B = 1, h = 4, n = 4096`), `full` used `256 MB` for scores and `258 MB` empirical peak tensor memory, so zero configurations hit OOM. However, scaling to a realistic training batch (`B = 8, h = 8, n = 4096`) requires `4.29 GB` (`4.0 GiB`) for forward scores alone (`~8.59 GB` / `8.0 GiB` for forward scores + softmax weights combined, before backward gradients), whereas chunked `sparse_attention` ($w=32$) holds intermediate score memory constant at `32 KB` (for `B=1, h=4`) regardless of $n$. Our benchmark handles `RuntimeError`/`MemoryError` cleanly by logging `status="OOM"`.

4. **Where Sparse and Linear Attention Lose Accuracy:**  
   - On random i.i.d. inputs at $n=1024$, attention weights are diffuse across all 1024 tokens, so truncating to a local window yields large approximation error (`2.65–6.73`); on locally structured inputs, error drops `3.2×–5.0×` (`0.82–1.35`).
   - In the 1-layer retrieval task, local sparse attention has a **hard receptive-field horizon** of $\lfloor w/2 \rfloor = 32$: any dependency farther than 32 tokens collapses to chance (`23.8%–29.7%` for $n \ge 64$), requiring $L$ stacked layers to reach distance $L \cdot \lfloor w/2 \rfloor$. Linear attention reaches globally, but its compressed $(d_k \times d_k)$ state suffers worsening distractor interference as $n$ increases, dropping from `99.61%` ($n=16, 32$) to `78.52%` ($n=256$) and `55.47%` ($n=512$).

---

### 5. Honest Limitations & Unexpected Results

1. **Reduced Precision (`fp16` / `bf16`) Was Nearly 16× Slower on CPU:**  
   Although `bfloat16` and `float16` halved empirical peak tensor memory at $n=1024$ (`16.50 MB` $\to$ `8.25 MB` for full attention), wall-clock time *increased* from `5.91 ms` (`fp32`) to `93.03 ms` (`bf16`) and `93.33 ms` (`fp16`) on Apple M1 CPU. Unlike NVIDIA Tensor Cores, (*Hypothesis:* CPU PyTorch lacks native half-precision acceleration here and incurs software emulation/upcast overhead).
2. **Sparse Runtime Dip at $w=64$ on Structured Inputs:**  
   In the window sweep ($n=1024$), structured `w=64` (`1.9588 ms`) ran faster than `w=16` (`2.3924 ms`) and `w=32` (`2.4228 ms`), while random `w=64` (`2.5001 ms`) stayed flat relative to `w=32` (`2.4944 ms`). This occurs because `chunk_size = max(32, min(N, w))` halves Python chunk-loop iterations from 32 (`w=16, 32`) to 16 (`w=64`), offsetting the wider local matmul (plus minor CPU measurement variance on the single structured `w=64` sweep).
3. **`tracemalloc` Blind Spot & CPU-Only Run:**  
   Standard Python `tracemalloc` reported `392 B – 2.2 KB` for attention kernels (`11–329 KB` for the Python-loop RNN) because PyTorch allocates C++ tensor buffers outside Python's allocator; `torch.profiler` was needed to capture real tensor scaling. Additionally, no CUDA GPU was available (`cuda_available = False`), so CPU-vs-GPU device comparisons and GPU `fp16` speedups remain untested on this machine.
4. **Unscaled $\|\nabla_Q L\|_F$ vs $\|\nabla_S L\|_2$ in Scaling Ablation:**  
   While median per-row score gradient $\|\nabla_S L\|_2$ dropped **$135\times$** from $d_k=32$ (`3.09e-4`) to $d_k=1024$ (`2.29e-6`) as `68.16%` of rows saturated, aggregate $\|\nabla_Q L\|_F$ *increased* from $d_k=8$ (`0.0225`) and $d_k=32$ (`0.0495`) to $d_k=1024$ (`0.1518`) because the remaining ~32% unsaturated rows lacked $1/\sqrt{d_k}$ attenuation and scaled with $\|K\|_F \propto \sqrt{d_k}$ — showing that unscaled attention suffers simultaneously from **vanishing gradients on saturated rows and large spiky gradients on unsaturated rows**.

---

### 6. Conclusion

Full-scale benchmarking up to $n=4096$ confirms the theoretical complexity hierarchy of self-attention: standard full attention exhibits $\mathcal{O}(n^2 d)$ time (empirical slope `2.02`, $R^2 = 0.999$) and $\mathcal{O}(n^2)$ memory (slope `1.94`), reaching `112.1 ms` and `258.0 MB` at $n=4096$ and slowing `9.51×` when split across 16 heads due to cache/bandwidth pressure. Chunked sliding-window sparse attention genuinely eliminates the $n \times n$ matrix, scaling linearly in time (slope `1.01`, $R^2 = 1.000$) with constant `32 KB` chunk-score memory to deliver a `10.97×` speedup and `32.31×` tensor memory reduction at $n=4096$, while sacrificing single-layer retrieval beyond $w/2$. Kernel linear attention achieves `52.65×` speedup over full attention and `11.51×` over an $\mathcal{O}(n d^2)$ sequential RNN at $n=4096$, though finite-state interference degrades retrieval accuracy to `55.47%` at $n=512$. Finally, the $1/\sqrt{d_k}$ scaling factor is empirically confirmed to keep logit variance at $\approx 1.0$, prevent softmax saturation, and stabilize attention gradients.

---

### 7. Quick vs Full Run Comparison

*(Note: `--full` overwrote `results/`, so the `--quick` column below is retained as a historical baseline and cannot be re-verified from files currently in `results/`.)*

| Metric | `--quick` Run ($n \le 1024$, 3 repeats) | `--full` Run ($n \le 4096$, 10 repeats) |
| :--- | :---: | :---: |
| Full Attention Time Slope ($R^2$) | `1.6107` (`0.9533`) | **`2.0163`** (`0.9992`) |
| Full Attention Tail Time Slope ($n \ge 256$) | `2.0473` (`1.0000`) | **`2.0239`** (`0.9986`) |
| Full Attention Empirical Mem Slope | `1.9085` (`0.9998`) | **`1.9417`** (`0.9998`) |
| Sparse Attention Time Slope ($R^2$) | `0.9154` (`0.9997`) | **`1.0079`** (`0.9997`) |
| Sparse Attention Empirical Mem Slope | `1.0268` (`0.9999`) | **`1.0167`** (`0.9999`) |
| Linear Attention Time Slope ($R^2$) | `0.6123` (`0.9434`) | **`0.6871`** (`0.9672`) |
| Simple RNN Time Slope ($R^2$) | `0.9983` (`0.9999`) | **`1.0027`** (`0.9996`) |
| Sparse Speedup over Full (at max $n$) | `2.57×` ($n = 1024$) | **`10.97×`** ($n = 4096$) |
| Linear Speedup over Full (at max $n$) | `10.52×` ($n = 1024$) | **`52.65×`** ($n = 4096$) |

**Why they differ:** In `--quick` mode ($n \in [128, 1024]$), the smallest point ($n=128$, ~0.1–0.24 ms) carries heavy fixed PyTorch dispatcher and thread-pool overhead relative to compute, pulling the 4-point `full` slope down to `1.61` and `sparse` to `0.92`, and limiting `sparse` speedup to `2.57×` at $n=1024$. Adding $n=2048$ and $n=4096$ with 10 repeats in `--full` mode pushes full and sparse well into their asymptotic regimes (tens to hundreds of milliseconds), lifting `full` to `2.02` and `sparse` to `1.01`, expanding speedups to `10.97×` (`sparse`) and `52.65×` (`linear`), and also tightening median timings (`full` at $n=128$ dropped from `0.2375 ms` in `--quick` to `0.0974 ms` in `--full` due to 2 warm-ups + 10 repeats smoothing cold-start jitter).


<div style="page-break-after: always;"></div>

---

## Chapter V (Section V.4): Can a Neural Network Explain Its Own Predictions?

**Course:** Neural Processing & Systems (B.Tech)  
**Evaluation Framework:** `section5_explainability/` (Mode: `--medium` + `--controls-only`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

### 1. Mathematical Formulation

#### 1.1 Grad-CAM (Implemented from Scratch)
For a class logit $y^c$ and a convolutional feature map $A \in \mathbb{R}^{K \times H_f \times W_f}$ (`Z = H_f \cdot W_f` spatial locations) at `target_layer`, neuron importance weights average spatial gradients across each channel $k$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{H_f} \sum_{j=1}^{W_f} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_{k=1}^K \alpha_k^c A^k\right).$$

`grad_cam` upsamples $L_{\text{Grad-CAM}}^c$ bilinearly to $(H, W)$ and normalizes per image by $\max L^c$. Vanilla saliency computes $| \partial y^c / \partial x |$ pixel-wise (`vanilla_gradient_saliency`).

#### 1.2 Shapley Values & Additivity (SHAP)
For a feature subset $S \subseteq F \setminus \{i\}$, Shapley attribution quantifies marginal contribution across all coalitions:

$$\phi_i(f, x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \Big[f_{S \cup \{i\}}(x_{S \cup \{i\}}) - f_S(x_S)\Big].$$

By the **efficiency (local accuracy / additivity)** axiom, feature attributions plus the baseline expectation $E[f(X)]$ reconstruct the prediction exactly:

$$\phi_0 + \sum_{i=1}^{|F|} \phi_i(f, x) = f(x), \qquad \phi_0 = \mathbb{E}_{X_{\text{bg}}}[f(X_{\text{bg}})].$$

#### 1.3 LIME Local Surrogate Objective
Given an interpretable surrogate $g \in G$ (sparse linear model) trained on perturbed binary coalition vectors $z' \in \{0, 1\}^{d'}$ mapped back to feature space around $x$, LIME minimizes locality-weighted fidelity plus complexity:

$$\xi(x) = \arg\min_{g \in G} \;\mathcal{L}(f, g, \pi_x) + \Omega(g), \qquad \pi_x(z) = \exp\!\left(-\frac{D(x, z)^2}{\sigma^2}\right).$$

#### 1.4 Integrated Gradients (Path Integral)
Integrated Gradients integrates path derivatives along the straight line from a counterfactual baseline $x'$ to input $x$:

$$\mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial F\big(x' + \alpha (x - x')\big)}{\partial x_i}\,d\alpha, \qquad \sum_{i=1}^D \mathrm{IG}_i(x) = F(x) - F(x').$$

Notice the input-difference factor $(x_i - x'_i)$ forces $\mathrm{IG}_i(x) = 0$ wherever $x_i = x'_i$, regardless of network weights.

#### 1.5 Faithfulness & Rank Stability Definitions
Sorting pixels descending by attribution $a_{(1)} \ge \dots \ge a_{(M)}$, let $x_{\text{del}}(f)$ replace the top fraction $f \in [0, 1]$ with counterfactual baseline $b$, and $x_{\text{ins}}(f)$ reveal top fraction $f$ of $x$ on top of $b$:

$$\mathrm{AUC}_{\text{del}} = \int_0^1 P\big(y = c \mid x_{\text{del}}(f)\big)\,df \;\; (\downarrow \text{ better}), \qquad \mathrm{AUC}_{\text{ins}} = \int_0^1 P\big(y = c \mid x_{\text{ins}}(f)\big)\,df \;\; (\uparrow \text{ better}).$$

Between two attribution vectors $(a, b)$ of length $M$, **Spearman rank correlation** converts values to **mean/average ranks for ties** $r(a), r(b)$ and takes Pearson correlation over valid entries (all $M$ pixels, or masked non-background pixels $|x_i - x'_i| > 10^{-4}$), and **Top-$k$ overlap** measures $|T_k(a) \cap T_k(b)| / k$ at $k = 0.10 M$.

---

### 2. Experimental Setup, Attribution Disclosure & Datasets

1. **Custom vs. Library Separation (`explainers.py`, `metrics.py`):**
   - **[MY IMPLEMENTATION]:** `grad_cam` (selectable target layer via forward/full-backward hooks), `vanilla_gradient_saliency`, `random_attribution_baseline`, plus all evaluation metrics (`deletion_insertion_auc` across `zero`, `blurred`, `dataset_mean` baselines, `evaluate_stability`, `cascading_weight_randomization`, `spurious_patch_mass`, `spearman_rank_corr_batch`, `topk_overlap_batch`, `mean_std_ci95`).
   - **[LIBRARY]:** `captum.attr.IntegratedGradients`, `shap.GradientExplainer` (image subset), `shap.KernelExplainer` (tabular), `lime.lime_tabular.LimeTabularExplainer`, and `sklearn.inspection.permutation_importance`.
2. **Datasets:**
   - **Fashion-MNIST** (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`) via `torchvision`: stratified `54,000` train / `6,000` val / `10,000` test, normalized `(pixel/255 - 0.2860) / 0.3530` (`zero_pixel = -0.8102`).
   - **Clever Hans Fashion-MNIST:** Binary `Pullover (y=0)` vs `Coat (y=1)` with a `3×3` bright patch (`1.0`) at top-left `[1:4, 1:4]` correlated at `p = 0.95` (`Coat`) / `p = 0.05` (`Pullover`) in train/val; evaluated on `aligned`, `clean_removed` (`0%` patch), and `reversed` (`0.05 / 0.95`) test sets, plus a clean-trained control (`clean_control_cnn`).
   - **UCI Breast Cancer Wisconsin** (`sklearn.datasets.load_breast_cancer`): `569` samples, `30` features, stratified `60/15/25` split with `StandardScaler` fit only on `X_train`.
3. **Models & Protocol (`results/hardware_info.json`, `results/model_performance.csv`):**
   - Apple M1 CPU (8 logical cores, `torch_num_threads = 4`, Python `3.13.4`, PyTorch `2.15.0`, `cuda_available = False`), 3 seeds (`42, 43, 44`). All 5 unit tests in `test_explainability.py` passed (`0.112s`); `--quick` ran in **`38.06s`**; `--medium` (`N = 200` eval images for faithfulness/stability/consistency, `N = 60` sanity images, `N = 40` image SHAP, `N = 60` tabular SHAP/LIME) completed in **`1221.88s` (`20m 22s`)**, and `--medium --controls-only` (`conv1` vs `conv2` Grad-CAM test, non-background masked Adebayo sanity check, normalized correct-vs-incorrect AUCs, and tabular SHAP top-$k$ deletion) completed in **`290.80s` (`4m 51s`)**.
   - **Model Accuracies (3 seeds, `mean ± std`):** `SmallCNN_A` reaches `89.77 ± 0.27%` test (`91.18 ± 0.10%` val); `DeeperCNN_B` reaches `92.05 ± 0.21%` test (`92.89 ± 0.13%` val); `TabularMLP` reaches `97.20 ± 0.70%` test (`AUC 0.9955 ± 0.0002`); `LogisticRegression` reaches `98.60 ± 0.00%` test (`AUC 0.9975`).

---

### 3. Experimental Results (`results/*.csv`, 3 Seeds `mean ± std`)

#### 3.1 Faithfulness Across Three Removal Baselines (`results/faithfulness_summary.csv`, `N = 200`, `shap_image` `N = 40`)

| Model | Baseline | Method | Deletion AUC (↓ Better) | Insertion AUC (↑ Better) |
| :--- | :--- | :--- | :---: | :---: |
| `SmallCNN_A` | `zero` (`-0.8102`) | `integrated_gradients` | **0.2126 ± 0.0008** | **0.7890 ± 0.0032** |
| `SmallCNN_A` | `zero` (`-0.8102`) | `shap_image` (`N=40`) | 0.2653 ± 0.0053 | 0.6540 ± 0.0266 |
| `SmallCNN_A` | `zero` (`-0.8102`) | `saliency` | 0.3954 ± 0.0363 | 0.6111 ± 0.0116 |
| `SmallCNN_A` | `zero` (`-0.8102`) | `random` | 0.4940 ± 0.0231 | 0.5014 ± 0.0305 |
| `SmallCNN_A` | `zero` (`-0.8102`) | `grad_cam` | 0.6165 ± 0.0320 | 0.4508 ± 0.0142 |
| `SmallCNN_A` | `blurred` (`σ=3.0`) | `shap_image` (`N=40`) | **0.4218 ± 0.0221** | 0.7862 ± 0.0124 |
| `SmallCNN_A` | `blurred` (`σ=3.0`) | `saliency` | **0.5088 ± 0.0089** | **0.8602 ± 0.0055** |
| `SmallCNN_A` | `blurred` (`σ=3.0`) | `integrated_gradients` | 0.6067 ± 0.0160 | 0.7992 ± 0.0119 |
| `SmallCNN_A` | `blurred` (`σ=3.0`) | `grad_cam` | 0.6934 ± 0.0067 | 0.7579 ± 0.0031 |
| `SmallCNN_A` | `blurred` (`σ=3.0`) | `random` | 0.7046 ± 0.0065 | 0.7091 ± 0.0127 |
| `SmallCNN_A` | `dataset_mean` | `shap_image` (`N=40`) | **0.1518 ± 0.0066** | **0.7000 ± 0.0128** *(N=40)* |
| `SmallCNN_A` | `dataset_mean` | `saliency` | **0.2477 ± 0.0047** | **0.6844 ± 0.0055** |
| `SmallCNN_A` | `dataset_mean` | `integrated_gradients` | 0.3898 ± 0.0036 | 0.6468 ± 0.0294 |
| `SmallCNN_A` | `dataset_mean` | `random` | 0.4498 ± 0.0012 | 0.4557 ± 0.0182 |
| `SmallCNN_A` | `dataset_mean` | `grad_cam` | 0.4919 ± 0.0326 | 0.6349 ± 0.0046 |
| `DeeperCNN_B` | `zero` | `integrated_gradients` | **0.2483 ± 0.0154** | **0.7775 ± 0.0099** |
| `DeeperCNN_B` | `zero` | `saliency` | 0.4468 ± 0.0275 | 0.5713 ± 0.0260 |
| `DeeperCNN_B` | `zero` | `grad_cam` | 0.4653 ± 0.0156 | 0.5893 ± 0.0098 |
| `DeeperCNN_B` | `blurred` | `saliency` | **0.5885 ± 0.0180** | 0.8169 ± 0.0171 |
| `DeeperCNN_B` | `blurred` | `integrated_gradients` | 0.6159 ± 0.0111 | **0.8467 ± 0.0043** |
| `DeeperCNN_B` | `blurred` | `grad_cam` | 0.6741 ± 0.0273 | 0.7640 ± 0.0144 |

**Baseline-induced rank reversal & `zero`-baseline circularity (`SmallCNN_A`, `N = 200` methods):** Because `integrated_gradients` integrates from the exact same `zero_pixel` (`-0.8102`) baseline used by `zero` Deletion/Insertion, **evaluating `IG` with `zero` removal is partly circular** (replacing pixels with `x'` collapses the remaining path integral directly). On the `zero` baseline, `integrated_gradients` (`0.2126 ± 0.0008` Del, `0.7890 ± 0.0032` Ins) strictly beats `saliency` (`0.3954 ± 0.0363` Del, `0.6111 ± 0.0116` Ins), while `grad_cam` (`0.6165 ± 0.0320` Del) is strictly worse than `random` (`0.4940 ± 0.0231`). On the non-circular `blurred` (`σ=3.0`) and `dataset_mean` baselines, rankings reverse: `saliency` (`0.5088 ± 0.0089` Del / `0.8602 ± 0.0055` Ins on `blurred`; `0.2477 ± 0.0047` Del / `0.6844 ± 0.0055` Ins on `dataset_mean`) strictly beats `integrated_gradients` (`0.6067 ± 0.0160` Del / `0.7992 ± 0.0119` Ins on `blurred`; `0.3898 ± 0.0036` Del on `dataset_mean`), while `grad_cam` matches `random` within noise on `blurred` Deletion (`0.6934 ± 0.0067` vs `0.7046 ± 0.0065`) and exceeds `random` on Insertion under `blurred` (`0.7579 ± 0.0031` vs `0.7091 ± 0.0127`) and `dataset_mean` (`0.6349 ± 0.0046` vs `0.4557 ± 0.0182`). On `DeeperCNN_B` under `blurred` Deletion, `saliency` (`0.5885 ± 0.0180`) vs `integrated_gradients` (`0.6159 ± 0.0111`) is **within noise**.

![Deletion and insertion curves across baselines](../section5_explainability/results/plot_deletion_insertion_curves.png)
*Figure 1: Deletion (top) and Insertion (bottom) curves (`--medium`, seed `42` curves) across `zero`, `blurred`, and `dataset_mean` baselines on `SmallCNN_A`. Changing the counterfactual baseline swaps whether `Integrated Gradients` (`zero`) or `Saliency` (`blurred`, `dataset_mean`) achieves the best AUC.*

#### 3.2 Correct vs. Incorrect Predictions (`correct_vs_incorrect.csv` & `correct_vs_incorrect_normalized.csv`, `N = 200`, `zero` Baseline)

| Group | Method | Zero Del AUC (↓) | ΔDel vs Random (↓ Better) | Zero Ins AUC (↑) | ΔIns vs Random (↑ Better) | Noise `0.15` Spearman (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `correct` | `grad_cam` | 0.6036 ± 0.0252 | +0.1067 ± 0.0055 | 0.4905 ± 0.0188 | -0.0131 ± 0.0389 | **0.8914 ± 0.0096** |
| `incorrect` | `grad_cam` | 0.4121 ± 0.0356 | +0.0367 ± 0.0246 | 0.3162 ± 0.0319 | -0.0579 ± 0.0376 | 0.8900 ± 0.0106 |
| `correct` | `integrated_gradients` | 0.2080 ± 0.0052 | **-0.2889 ± 0.0295** | **0.8079 ± 0.0067** | **+0.3043 ± 0.0174** | 0.7315 ± 0.0064 |
| `incorrect` | `integrated_gradients` | 0.1659 ± 0.0122 | -0.2095 ± 0.0122 | 0.5928 ± 0.0175 | +0.2187 ± 0.0304 | 0.7616 ± 0.0075 |
| `correct` | `saliency` | 0.3869 ± 0.0406 | -0.1100 ± 0.0130 | 0.6250 ± 0.0023 | +0.1214 ± 0.0217 | 0.4096 ± 0.0195 |
| `incorrect` | `saliency` | 0.2970 ± 0.0182 | -0.0784 ± 0.0124 | 0.4578 ± 0.0286 | +0.0836 ± 0.0420 | 0.4136 ± 0.0229 |
| `correct` | `random` | 0.4969 ± 0.0288 | 0.0000 ± 0.0000 | 0.5036 ± 0.0229 | 0.0000 ± 0.0000 | -0.0004 ± 0.0037 |
| `incorrect` | `random` | 0.3754 ± 0.0122 | 0.0000 ± 0.0000 | 0.3741 ± 0.0138 | 0.0000 ± 0.0000 | 0.0008 ± 0.0026 |

Without baseline normalization, `incorrect` predictions misleadingly exhibit lower raw Deletion AUC (`0.1659` vs `0.2080` for `IG` under `zero`), merely because misclassified images start at lower predicted confidence (`random` Del drops `0.4969 -> 0.3754`). **Normalizing each method by the `random` baseline on the exact same images (`Δ = method − random`) removes this confidence artifact:** `integrated_gradients` (`zero` baseline, partly circular) achieves a **strictly larger Insertion gain on `correct` predictions (`+0.3043 ± 0.0174` vs `+0.2187 ± 0.0304` on `incorrect`)** and larger Deletion gain (`-0.2889 ± 0.0295` vs `-0.2095 ± 0.0122`, non-overlapping under 3-seed std though 95% t-CIs overlap), `saliency` differences between `correct` and `incorrect` are **within noise** (`ΔDel -0.1100 ± 0.0130` vs `-0.0784 ± 0.0124`; `ΔIns +0.1214 ± 0.0217` vs `+0.0836 ± 0.0420`), and `grad_cam` performs worse than or within noise of `random` on `zero` removal in both groups (`ΔDel +0.1067` / `+0.0367`, `ΔIns -0.0131` / `-0.0579`). Noise stability (`noise_0.15`) is **within noise** between `correct` and `incorrect` for `grad_cam` (`0.8914 ± 0.0096` vs `0.8900 ± 0.0106`) and `saliency` (`0.4096 ± 0.0195` vs `0.4136 ± 0.0229`).

![Normalized correct vs incorrect faithfulness](../section5_explainability/results/plot_correct_vs_incorrect_normalized.png)
*Figure 2: Random-normalized Deletion gain (`ΔDel = Method − Random`, left) and Insertion gain (`ΔIns = Method − Random`, right) evaluated on identical `N = 200` `correct` and `incorrect` Fashion-MNIST test images using the `zero` removal baseline (`-0.8102`, partly circular for `Integrated Gradients`). Error bars show `mean ± std` across `3` training seeds (`42, 43, 44`).*

![Qualitative heatmaps](../section5_explainability/results/plot_heatmaps_correct_incorrect_spurious.png)
*Figure 3: Heatmaps on `SmallCNN_A` (rows 1, 2, 4) and `spurious_cnn` (row 3). On the Clever Hans reversed sample (`Clean Pullover -> Patch Coat`), `Vanilla Saliency` and `Integrated Gradients` highlight the `3×3` bright patch (green box), whereas `Grad-CAM` highlights the garment torso while ignoring the shortcut.*

#### 3.3 Explanation Stability Under Perturbations (`results/stability_results.csv`, `N = 200` per seed)

| Perturbation | `grad_cam` ($\rho$, Top-k) | `integrated_gradients` ($\rho$, Top-k) | `saliency` ($\rho$, Top-k) | `random` ($\rho$, Top-k) |
| :--- | :---: | :---: | :---: | :---: |
| `noise_0.05` | **0.9567 ± 0.0095**, 0.8574 | 0.8270 ± 0.0057, 0.7619 | 0.5610 ± 0.0192, 0.6170 | -0.0006 ± 0.0036, 0.0999 |
| `noise_0.15` | **0.8784 ± 0.0209**, 0.7272 | 0.7403 ± 0.0051, 0.6216 | 0.4089 ± 0.0231, 0.4858 | 0.0019 ± 0.0009, 0.1010 |
| `noise_0.30` | **0.7733 ± 0.0217**, 0.5845 | 0.6454 ± 0.0058, 0.5093 | 0.3127 ± 0.0224, 0.3939 | 0.0011 ± 0.0023, 0.1007 |
| `noise_0.50` | **0.6661 ± 0.0271**, 0.4703 | 0.5451 ± 0.0053, 0.4167 | 0.2524 ± 0.0214, 0.3338 | 0.0020 ± 0.0022, 0.1015 |
| `shift_1px` | 0.6980 ± 0.0135, **0.4970** | 0.6732 ± 0.0054, 0.2769 | 0.2393 ± 0.0115, 0.2776 | 0.0017 ± 0.0027, 0.1009 |
| `shift_2px` | 0.4689 ± 0.0560, 0.3141 | 0.5418 ± 0.0048, 0.2081 | 0.1796 ± 0.0052, 0.2156 | 0.0021 ± 0.0013, 0.1005 |
| `bright_contrast` | **0.9243 ± 0.0142**, 0.8222 | 0.8740 ± 0.0018, 0.7340 | 0.6115 ± 0.0071, 0.6650 | -0.0002 ± 0.0019, 0.0972 |

*(Note: In `--medium`, per-image `spearman_ci95` across `N = 200` images is tight, e.g. at `noise_0.15` for seed `42` `saliency`/`IG` are `±0.007–0.009` and `grad_cam` is `±0.018`; table above reports 3-seed `mean ± std`.)* Across all Gaussian noise levels and `bright_contrast`, `grad_cam` strictly outperforms `integrated_gradients`, which strictly outperforms `saliency` (non-overlapping). On `shift_1px` (`0.6980 ± 0.0135` vs `0.6732 ± 0.0054`) and `shift_2px` (`0.4689 ± 0.0560` vs `0.5418 ± 0.0048`), 3-seed `mean ± std` intervals do not touch, though per-image / 95% t-CIs overlap (**within noise** overall at `shift_2px`), while `saliency` collapses to `0.2393 ± 0.0115` (`1px`) and `0.1796 ± 0.0052` (`2px`).

![Stability under noise and shifts](../section5_explainability/results/plot_stability_vs_noise.png)
*Figure 4: Explanation Spearman rank stability (left) and Top-10% overlap (right) across Gaussian noise (`0.05–0.50`), `1–2 px` shifts, and brightness/contrast shift (`N = 200`, `mean ± std` over `3` training seeds).*

#### 3.4 Sanity Check & Cross-Model Consistency (`sanity_check_adebayo.csv`, `sanity_check_masked.csv`, `consistency_results.csv`)

- **Adebayo Cascading Weight Randomization (`SmallCNN_A`, `N = 60` images × `3` seeds, explicit mean-rank tie handling):**  
  Here `seed std` denotes standard deviation across the `3` training seeds (`42, 43, 44`), while `img std` denotes the mean within-seed per-image standard deviation across the `N = 60` images:

| Randomization Stage | Method | (a) All Pixels ρ (mean ± seed std) | All-Pix Img Std | (b) Non-Background ρ (mean ± seed std) | Non-BG Img Std |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `rand_through_fc2` | `integrated_gradients` | 0.7964 ± 0.0027 | 0.0502 | 0.4611 ± 0.0127 | 0.1347 |
| `rand_through_fc1` | `integrated_gradients` | 0.7587 ± 0.0047 | 0.0532 | 0.3506 ± 0.0039 | 0.1382 |
| `rand_through_conv2` | `integrated_gradients` | 0.7467 ± 0.0042 | 0.0564 | 0.3219 ± 0.0138 | 0.1393 |
| `rand_through_conv1` | `integrated_gradients` | **0.7422 ± 0.0035** | 0.0573 | **0.3178 ± 0.0070** | 0.1404 |
| `rand_through_fc2` | `saliency` | 0.2679 ± 0.0194 | 0.0923 | 0.2523 ± 0.0457 | 0.1133 |
| `rand_through_conv1` | `saliency` | **0.0412 ± 0.0098** | 0.0407 | **0.0199 ± 0.0114** | 0.0618 |
| `rand_through_fc2` | `grad_cam` | -0.0019 ± 0.3336 | 0.5395 | 0.0449 ± 0.2987 | 0.4424 |
| `rand_through_conv1` | `grad_cam` | **0.1208 ± 0.0270** | 0.4580 | **0.1058 ± 0.0241** | 0.3556 |
| `rand_through_conv1` | `random` | 0.0029 ± 0.0040 | 0.0328 | 0.0046 ± 0.0053 | 0.0495 |

  Masking out pixels equal to the `zero_pixel` baseline (`|x - (-0.8102)| > 10^-4`) drops `integrated_gradients`'s final `conv1` correlation from **`0.7422 ± 0.0035`** (all pixels) to **`0.3178 ± 0.0070`** (non-background only) — confirming that over half of IG's apparent invariance under weight randomization came from zero-tied background masking. Even within non-background garment pixels, however, `IG` (`0.3178 ± 0.0070`) still retains substantially higher residual correlation than `saliency` (`0.0199 ± 0.0114`) and `random` (`0.0046 ± 0.0053`) because the $(x_i - x'_i)$ factor scales attributions by pixel brightness regardless of randomized weights. Meanwhile `saliency` and `grad_cam` pass the sanity check on both unmasked and masked evaluations (`0.0199` and `0.1058` final masked ρ, though `grad_cam` has high image-level variance `0.3556–0.5395`).

![Adebayo cascading sanity check](../section5_explainability/results/plot_sanity_check_cascade.png)
*Figure 5: Original unmasked Adebayo top-down weight randomization curves (`N = 60`, `mean ± std` over `3` training seeds).*

![Adebayo masked vs unmasked sanity check](../section5_explainability/results/plot_sanity_cascade_masked.png)
*Figure 6: Adebayo cascading randomization comparing `(a)` all `784` pixels against `(b)` non-background pixels only (`|x - zero_pixel| > 1e-4`, where `zero_pixel = -0.8102` matches the `zero` baseline). Removing zero-tied background drops `IG` from `0.7422` to `0.3178`; error bars show `mean ± std` across `3` training seeds (`42, 43, 44`).*

- **Seed-to-Seed & Cross-Architecture Consistency (`N = 200`):**
  - Off-diagonal seed-to-seed Spearman (`SmallCNN_A`): `integrated_gradients` (`0.7933 ± 0.0008`), `grad_cam` (`0.3959 ± 0.0797`), `saliency` (`0.2064 ± 0.0050`), `random` (`0.0004 ± 0.0020`). On `DeeperCNN_B`: `integrated_gradients` (`0.7850 ± 0.0022`), `grad_cam` (`0.3577 ± 0.0206`), `saliency` (`0.1787 ± 0.0050`).
  - Cross-architecture (`SmallCNN_A` vs `DeeperCNN_B`): `integrated_gradients` (`0.7750 ± 0.0027`) strictly exceeds `saliency` (`0.1374 ± 0.0161`), which strictly exceeds `grad_cam` (`0.0680 ± 0.0331`) and `random` (`0.0024 ± 0.0016`). Notice `Grad-CAM` drops sharply across architectures (`0.3959 -> 0.0680`) because `conv2` (`SmallCNN`) and `conv3` (`DeeperCNN`) align different intermediate spatial representations.

![Seed and model agreement](../section5_explainability/results/plot_seed_model_agreement.png)
*Figure 7: Left: `3×3` seed-to-seed Spearman agreement matrix for `SmallCNN_A` Saliency (`~0.202–0.213`). Right: Off-diagonal seed agreement vs cross-model (`SmallCNN_A` vs `DeeperCNN_B`) agreement (`mean ± std` across seeds/pairs).*

#### 3.5 Clever Hans Spurious-Feature Benchmark (`spurious_clever_hans.csv` & `spurious_gradcam_layers.csv`, 3 Seeds)

We train `spurious_cnn` (`97.20 ± 0.33%` `aligned` -> `72.93 ± 4.35%` `clean_removed` -> `53.85 ± 1.92%` `reversed`) and `clean_control_cnn` (`85.27 ± 5.65%` `aligned` -> `91.85 ± 0.15%` `clean_removed` -> `94.02 ± 1.52%` `reversed`), and measure `3×3` patch mass across ALL methods (uniform-area expectation `9 / 784 = 1.15%`). **Criterion:** a method **detects** the shortcut only if its `spurious_cnn` patch mass strictly exceeds its own `clean_control_cnn` mass with **non-overlapping `mean ± std`** over `3` seeds:

| Method (Layer) | Condition | `spurious_cnn` Patch Mass (% ± std) | `clean_control_cnn` Patch Mass (% ± std) | Strictly Exceeds Own Control? |
| :--- | :--- | :---: | :---: | :--- |
| `integrated_gradients` | `aligned_patch` | **12.58 ± 0.52%** | 3.06 ± 1.99% | **Yes** (`12.06 > 5.05`, detects) |
| `integrated_gradients` | `reversed_patch` | **13.05 ± 0.47%** | 3.40 ± 2.35% | **Yes** (`12.58 > 5.75`, detects) |
| `saliency` | `aligned_patch` | **5.00 ± 1.05%** | 1.54 ± 0.71% | **Yes** (`3.95 > 2.25`, detects) |
| `saliency` | `reversed_patch` | **4.64 ± 0.83%** | 1.46 ± 0.67% | **Yes** (`3.81 > 2.13`, detects) |
| `grad_cam` (`conv2`, `14×14`) | `aligned_patch` | 3.43 ± 0.65% | 2.66 ± 0.89% | **No (within noise)** (`2.78 ≤ 3.55`) |
| `grad_cam` (`conv2`, `14×14`) | `reversed_patch` | 2.56 ± 0.25% | 1.07 ± 0.79% | Weak (`2.31 > 1.86`, only ~2.6% mass) |
| `grad_cam_conv1` (`28×28` earliest) | `aligned_patch` | 4.36 ± 1.27% | 3.31 ± 1.04% | **No (within noise)** (`3.09 ≤ 4.35`) |
| `grad_cam_conv1` (`28×28` earliest) | `reversed_patch` | 2.98 ± 0.07% | 1.23 ± 0.40% | Weak (`2.91 > 1.63`, only ~3.0% mass) |
| `random` (uniform ref `1.15%`) | `aligned_patch` | 1.14 ± 0.01% | 1.14 ± 0.01% | No (matches `9/784 = 1.15%`) |

*(When the patch is removed on `clean_removed`, `IG` drops identically to `0.00 ± 0.00%` because `x - baseline = 0` inside the black corner, while `saliency` drops to `1.76 ± 1.39%` / `0.73 ± 0.11%` and `grad_cam conv2` to `1.35 ± 0.20%` / `0.37 ± 0.27%`.)*
- **Grad-CAM Resolution Control (`conv1` 28×28 vs `conv2` 14×14):** Moving Grad-CAM from `conv2` (`14×14`) to the earliest un-pooled `conv1` (`28×28`, 1:1 pixel resolution) yields `4.36 ± 1.27%` vs `3.43 ± 0.65%` on `aligned_patch` (**within noise** of each other AND **within noise** of `clean_control_cnn` `conv1` `3.31 ± 1.04%`). Thus **spatial coarseness alone does not explain why Grad-CAM fails to isolate the patch on `aligned_patch`**: even at full `28×28` resolution, Grad-CAM overlaps its clean control (`Figure 3, Row 3`), leaving a misleading torso-focused heatmap on a Clever Hans model.

![Spurious mass and Clever Hans accuracy](../section5_explainability/results/plot_spurious_mass_on_patch.png)
*Figure 8: Left: `spurious_cnn` collapses from `97.20%` (`aligned`) to `53.85%` (`reversed`), while `clean_control_cnn` scores `85.27 ± 5.65%` (`aligned`), `91.85%` (`clean_removed`), and `94.02%` (`reversed`). Right: original `3×3` corner patch mass on `aligned_patch` (`mean ± std` over `3` seeds, dashed line = `9/784 = 1.15%` uniform expectation).*

![Spurious patch mass across all methods and Grad-CAM layers](../section5_explainability/results/plot_spurious_mass_all_methods.png)
*Figure 9: Control comparison of `3×3` corner patch attribution mass across all `5` methods (`Grad-CAM conv1` `28×28`, `Grad-CAM conv2` `14×14`, `Saliency`, `Integrated Gradients` using `zero_pixel = -0.8102` baseline, and `Random`) on `spurious_cnn` vs `clean_control_cnn` under `aligned_patch` (left) and `reversed_patch` (right). Dashed line marks the `9/784 = 1.15%` uniform-area baseline; error bars show `mean ± std` over `3` training seeds (`42, 43, 44`).*

#### 3.6 Parameter Studies & Tabular Comparison (`parameter_study.csv`, `tabular_comparison.csv`)

- **Grad-CAM Target Layer (chosen on validation `zero`-baseline Insertion AUC):**
  - `SmallCNN_A`: `conv2` (`0.4644 ± 0.0073` val Ins) strictly beats `conv1` (`0.3813 ± 0.0565` val Ins) and gives better `zero`-baseline test Deletion (`0.6165 ± 0.0320` vs `0.7200 ± 0.0076`) and Insertion (`0.4508 ± 0.0142` vs `0.3687 ± 0.0615`).
  - `DeeperCNN_B`: deeper `conv3` (`0.5920 ± 0.0251` val Ins) strictly beats `conv2` (`0.5262 ± 0.0235`) and `conv1` (`0.4948 ± 0.0497`), achieving `0.4653 ± 0.0156` `zero`-baseline test Deletion vs `0.5880 ± 0.0186` (`conv2`) and `0.6405 ± 0.0104` (`conv1`).
- **LIME `num_samples`, SHAP `background_size`, Efficiency Caveat & Independent Top-$k$ Deletion (`TabularMLP`):**
  - Increasing LIME `num_samples` (`100 -> 300 -> 500 -> 1000`) boosts repeat-run Spearman consistency monotonically from **`0.1303 ± 0.0368 -> 0.3464 ± 0.0545 -> 0.5094 ± 0.0447 -> 0.6154 ± 0.0398`** and SHAP alignment from `0.1547 ± 0.0319 -> 0.3162 ± 0.0135`.
  - Increasing SHAP `background_size` (`10 -> 30 -> 50 -> 100`) increases Spearman correlation with the `100`-background reference from `0.8017 ± 0.0234 -> 0.9012 ± 0.0220 -> 0.9361 ± 0.0303 -> 1.0000`, while SHAP additivity max error stays `0.000000`. **Important caveat:** `shap.KernelExplainer` enforces local efficiency/additivity ($\phi_0 + \sum_i \phi_i = f(x)$) **by construction** inside its weighted regression, so `0.000000` additivity error verifies correct usage of the API rather than explanation quality.
  - **Independent SHAP Faithfulness Check (`tabular_shap_deletion.csv`, `60` test patients × `3` seeds, initial `P(y=c|x) = 0.9901 ± 0.0032`):** Deleting top-$k$ features ranked by `|SHAP|` or positive supporting-class `SHAP` (replaced with training mean `0.0`) drops predicted-class probability **strictly more than deleting $k$ random features** (`non-overlapping mean ± std` at every $k$):
    - `k = 1`: `shap_top_abs` **`0.0175 ± 0.0083`** (`shap_top_supporting` **`0.0184 ± 0.0067`**) vs `random` `-0.0013 ± 0.0011`.
    - `k = 3`: `shap_top_abs` **`0.0769 ± 0.0049`** (`shap_top_supporting` **`0.0798 ± 0.0085`**) vs `random` `0.0078 ± 0.0027` (`~10×`).
    - `k = 5`: `shap_top_abs` **`0.1294 ± 0.0046`** (`shap_top_supporting` **`0.1330 ± 0.0104`**) vs `random` `0.0110 ± 0.0072` (`~12×`).
    - `k = 10`: `shap_top_abs` **`0.3676 ± 0.0439`** (`shap_top_supporting` **`0.3719 ± 0.0365`**) vs `random` `0.0364 ± 0.0152` (`~10×`).
- **Tabular Cross-Method Agreement (`30` features, 3 seeds):** `LogReg_Coef` aligns closely with `LogReg_PermImp` (`0.9066 ± 0.0088` Spearman, `0.6000 ± 0.0000` Top-5) and `LogReg_SHAP` (`0.8674 ± 0.0206`). On `TabularMLP`, `MLP_SHAP` vs `MLP_LIME` reaches `0.8770 ± 0.0229` (`Top-5 = 0.7333 ± 0.1155`) and `MLP_SHAP` vs `MLP_Saliency` `0.8352 ± 0.0183`, while `MLP_SHAP` vs `MLP_PermImp` (`0.7422 ± 0.0856`) and `MLP_LIME` vs `MLP_PermImp` (`0.7408 ± 0.1149`) are within noise, and `MLP_SHAP` vs `LogReg_Coef` drops to `0.7348 ± 0.0152` (`Top-5 = 0.3333 ± 0.1155`).

![Tabular SHAP top-k deletion check](../section5_explainability/results/plot_tabular_shap_deletion.png)
*Figure 10: Independent `KernelSHAP` faithfulness check on `TabularMLP` (UCI Breast Cancer, `60` test samples). Features are deleted using the standardized training-set mean baseline (`0.0`), showing strictly larger probability drops for top-$k$ `SHAP` (`|SHAP|` and supporting-class `SHAP`) than `k` random features; error bars show `mean ± std` over `3` training seeds (`42, 43, 44`).*

![Method comparison scorecard](../section5_explainability/results/plot_method_comparison_table.png)
*Figure 11: Side-by-side scorecard summarizing Faithfulness (`Zero` and `Blurred` removal baselines), Noise Stability (`σ=0.15`), unmasked Adebayo Final Rank Correlation, Spurious Patch Mass (`aligned_patch`), and Cross-Model Agreement (`SmallCNN_A` vs `DeeperCNN_B`), with `mean ± std` over `3` training seeds.*

---

### 4. Critical Analysis

1. **No Single Explainer Dominates Every Criterion:**
   - **Integrated Gradients** leads on `zero`-baseline Deletion/Insertion (`0.2126` / `0.7890`, though **partly circular** with its own `zero` path baseline), detects the Clever Hans shortcut (`12.58 ± 0.52%` vs `3.06 ± 1.99%` clean control), and shows the highest cross-seed/cross-model rank correlation (`0.7933` / `0.7750`). Under Adebayo randomization, unmasked correlation stays high (`0.7422 ± 0.0035`) largely because zero-tied background pixels stay fixed; restricting to **non-background pixels only** cuts residual correlation more than in half (`0.3178 ± 0.0070`), though $(x_i - x'_i)$ intensity weighting still keeps it above `saliency` (`0.0199 ± 0.0114`).
   - **Grad-CAM** achieves the highest perturbation stability (`0.8784` at `noise_0.15`), passes Adebayo randomization (`-0.0019` once `fc2` is randomized; `0.1058` masked final), and produces visually smooth maps, **yet trails `random` on `zero` Deletion (`0.6165` vs `0.4940`), fails cross-model consistency (`0.0680`), and fails to exceed its clean control on `aligned_patch` even at un-pooled `28×28` `conv1` (`4.36 ± 1.27%` vs `3.31 ± 1.04%`)**.
   - **Vanilla Saliency** passes Adebayo (`0.0412` unmasked, `0.0199` masked final), detects the Clever Hans patch (`5.00 ± 1.05%` vs `1.54 ± 0.71%` control), and wins `blurred` / `dataset_mean` faithfulness (`0.5088` / `0.2477` Del), **yet is brittle under noise/shifts (`0.4089` at `noise_0.15`, `0.1796` at `shift_2px`) and inconsistent across seeds (`0.2064`)**.
2. **Why Faithfulness Depends on the Removal Baseline & Circularity:**  
   Replacing pixels with `zero`, `blurred`, or `dataset_mean` pushes Fashion-MNIST images onto different out-of-distribution (OOD) manifolds, and `IG` on `zero` removal is **partly circular** because `IG` integrates directly from that same `zero_pixel` baseline. **Hypothesis:** sharp black holes inside strokes trigger edge artifacts in CNN filters differently than smooth Gaussian blurring (`blurred`), explaining why `saliency` beats `IG` on `blurred`/`dataset_mean` Deletion (`0.5088` vs `0.6067`; `0.2477` vs `0.3898`) while `IG` leads on `zero` Deletion (`0.2126` vs `0.3954`).
3. **Why Grad-CAM Misleads on Small Clever Hans Shortcuts (Resolution Control Result):**  
   Our `conv1` (`28×28`) vs `conv2` (`14×14`) control (`4.36 ± 1.27%` vs `3.43 ± 0.65%`, both overlapping `clean_control_cnn` `3.31 ± 1.04%` / `2.66 ± 0.89%` on `aligned_patch`) rules out spatial downsampling alone as the cause. **Hypothesis:** because Grad-CAM pools gradients spatially across the full map ($\alpha_k^c = \frac{1}{Z}\sum_{ij}\partial y^c / \partial A^k_{ij}$) and applies `ReLU` after linear combination, channel weights favor broadly activated garment torso features over a tiny `9/784`-area corner trigger even when the patch flips predictions (`97.20% -> 53.85%`).
4. **Why Tabular Explanations Still Disagree:**  
   Correlated clinical features in UCI Breast Cancer (e.g. `radius`, `perimeter`, `area`) allow `TabularMLP` and `LogisticRegression` (`97.20%` vs `98.60%` test accuracy) to allocate credit across collinear substitutes (`MLP_SHAP` vs `LogReg_Coef` Top-5 overlap = `0.3333 ± 0.1155`), and `KernelExplainer` / `LIME` marginal sampling violates feature correlations ("off-manifold" perturbations).

#### Limitations

This evaluation uses compact CNNs (`SmallCNN`, `DeeperCNN`) on 28×28 Fashion-MNIST and a 30-feature tabular benchmark (`569` samples) on CPU (`--medium` mode, `N = 200` images for faithfulness/stability, `N = 60` for sanity checks/tabular explanations, `N = 40` for image SHAP). Spatial shift stability used un-aligned `1–2 px` coordinate comparison (mixing model shift-equivariance with explanation noise), and counterfactual deletion curves necessarily evaluate OOD partially masked inputs.

---

### 5. Conclusion

**Can a neural network explain its own predictions?**  
**Not reliably with any single post-hoc method — post-hoc attributions capture real predictive signal (`12.58%` vs `3.06%` clean-control patch mass for `IG`; `0.88` noise stability for `Grad-CAM`; `10×–12×` higher probability drop on top-$k$ `KernelSHAP` deletion vs random), but routinely disagree, flip rankings across baselines, break under perturbation, or hide Clever Hans shortcuts.** On Fashion-MNIST across 3 seeds (`N = 200`), choosing `zero` (partly circular with `IG`) vs `blurred` removal reverses `IG` (`0.2126 -> 0.6067` Del) and `Saliency` (`0.3954 -> 0.5088` Del); masking zero-tied background drops `IG` randomization correlation from `0.7422` to `0.3178` (still above `Saliency` `0.0199`); `Saliency` drops to `ρ = 0.4089` under `0.15` noise and `ρ = 0.2064` across seeds; and `Grad-CAM` appears plausible on a Clever Hans model (`3.43 ± 0.65%` patch mass at `conv2`, `4.36 ± 1.27%` at `conv1`, both within noise of clean controls `2.66%` / `3.31%`) whose accuracy crashes from `97.20%` to `53.85%` when the `3×3` patch reverses. Trustworthy deployment therefore requires **multi-metric explainability audits** (faithfulness across multiple baselines normalized to random, stability CIs, non-background-masked randomization checks, and shortcut controls) rather than isolated heatmaps—and, on low-dimensional tabular tasks where linear accuracy matches deep MLPs (`LogisticRegression` `98.60%` vs `TabularMLP` `97.20%`), an **inherently interpretable model** avoids post-hoc fragility altogether.


<div style="page-break-after: always;"></div>

---

## Chapter VI (Section VI.4): Intelligent Agriculture — Can Multiple Sensor Measurements Predict Crop Growth Deficit and Biomass Yield?

### 1. Problem Formulation and Mathematical Framework

Consider an agricultural monitoring problem where each sample $i \in \{1, \dots, N\}$ is described by an $F$-dimensional sensor and crop-state feature vector $\mathbf{x}_i \in \mathbb{R}^F$ partitioned into three semantic groups:
1. **Microclimate telemetry** (`climate`, 10 features): 7-day rolling mean, standard deviation, and range of air temperature ($T_{\text{air}}$), relative humidity ($\text{RH}$), computed Vapor Pressure Deficit ($\text{VPD}$), ambient $\text{CO}_2$, and reported 24 h mean air temperature.
2. **Radiative / light energy** (`radiation`, 3 features): 7-day mean indoor radiation ($\text{Rad}_{\text{in}}$), cumulative chamber radiation ($\sum \text{Rad}_{\text{in}}$), and cumulative Photosynthetically Active Radiation per plant ($\text{Cum PAR}$).
3. **Crop stage & canopy state** (`canopy`, 5 features): Days After Sowing ($\text{DAS}$), planting density ($\text{p/m}^2$), cultivar indicator (`cultivar_red`), plant height ($\text{cm}$), and leaf count ($n_{\text{leaves}}$).

We formulate two complementary prediction tasks over these measurements:

#### 1.1 Regression and Derived Growth-Deficit Classification
- **Continuous Biomass Regression:** Directly predicts $\log(1 + \text{FW}_i)$ and back-transformed fresh whole-plant biomass $\widehat{\text{FW}}_i = \exp(\hat{z}_i) - 1$ ($\text{g/plant}$), evaluated via RMSE, MAE, and $R^2$.
- **Derived Growth-Deficit Alert ($y_i \in \{0, 1\}$):** Importantly, **`low_growth_alert` is a derived operational growth-deficit alert, not an externally annotated field or physiological crop-stress label**. Because the authentic WUR dataset records continuous harvested biomass (`FW Whole plants calc (g)`) rather than categorical plant stress, we fit a non-parametric stage growth expectation curve $\hat{\mu}_{\text{train}}(\text{DAS})$ and local spread $\hat{\sigma}_{\text{train}}(\text{DAS})$ strictly on the **training chambers** via $K$-Nearest Neighbors ($K=25$ and $K=30$). A sample is labeled $y_i = 1$ (*growth deficit alert*) if its stage-standardized residual falls below the training quantile $q_{\alpha}^{\text{train}}$ (default $\alpha = 0.30$; sensitivity tested at $\alpha \in \{0.20, 0.30, 0.40\}$):
  $$z_i = \frac{\log(1 + \text{FW}_i) - \hat{\mu}_{\text{train}}(\text{DAS}_i)}{\max(\hat{\sigma}_{\text{train}}(\text{DAS}_i),\, 0.10)}, \qquad y_i = \mathbb{I}\!\left[z_i < q_{\alpha}^{\text{train}}\right].$$
  Because $\hat{\mu}_{\text{train}}$, $\hat{\sigma}_{\text{train}}$, and $q_{\alpha}^{\text{train}}$ are frozen from training chambers alone, zero validation or test distribution information leaks into the labels.

#### 1.2 Imbalanced Learning Loss, Missingness Model, and Noise Model
For binary probability estimation $\hat{p}_i = f_\theta(\mathbf{x}_i) = \sigma(\ell_i)$, our custom PyTorch MLP minimizes class-weighted binary cross-entropy:
$$\mathcal{L}_{\text{BCE-w}}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \left[ w_{+} y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i) \right], \qquad w_{+} = \frac{N_{-}}{N_{+}}.$$
Missingness masking appends a binary indicator $\mathbf{m}_i \in \{0, 1\}^F$ ($m_{ij} = 1$ if observed, $0$ if missing) after training-set standardization (`MLP + Mask`):
$$\tilde{\mathbf{x}}_i = \left[\, \mathbf{x}^{\text{scaled}}_i \odot \mathbf{m}_i \;;\; \mathbf{m}_i \,\right] \in \mathbb{R}^{2F}.$$
Under sensor faults, inputs experience additive Gaussian noise $\epsilon_{ij} \sim \mathcal{N}(0, (\sigma \cdot s_j)^2)$, gradual linear drift $x'_{ij} = x_{ij} + \delta \cdot s_j \cdot \frac{i}{N}$, block missingness, or stuck-at flat-line faults ($x'_{ij} = c_j$).

#### 1.3 Cost-Sensitive Decision Thresholding and Calibration Metrics
Under false-alarm cost $C_{\text{FP}} > 0$ and missed-deficit cost $C_{\text{FN}} > C_{\text{FP}}$ ($C_{\text{TP}} = C_{\text{TN}} = 0$), issuing an alert reduces expected risk whenever:
$$C_{\text{FP}}(1 - p) < C_{\text{FN}} p \iff p > \tau_{\text{theory}} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}.$$
Because finite-sample probabilities can be miscalibrated, we evaluate both uncalibrated probabilities and validation-fit **Platt (logistic)** and **Isotonic** calibration paired with $\tau_{\text{theory}}$, alongside **Expected Calibration Error (ECE)** across $B=10$ bins:
$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} \left|\,\text{acc}(b) - \text{conf}(b)\,\right|.$$

---

### 2. Dataset Provenance, Label Audit, and Chamber-Grouped Splitting

#### 2.1 Candidate Screening and Dataset Selection
Public agricultural datasets were audited prior to modeling and rejected where flawed:
- Kaggle `plant_health_data.csv` (documented simulated biosensors), GitHub `plant_vase1` (`100%` negative `irrgation`), UCI `1186` (*Paddy*, `2,378/2,789` repeated feature tuples), Zenodo `18891490` (*Olive*, static SoilGrids + single weather station giving `R² = -0.245`), and Zenodo `3885844` (*Cocoa*, post-stress missingness `78.8%` vs `0.4%` leaking mortality `alive=0`).

**Verified Real Dataset:**
- **Dataset:** *Dwarf tomato trials in a research vertical farm facility: climate, yield and crop related data* (I. Righini, M. Karpe, & L. F. M. Marcelis, Wageningen University & Research).
- **Source & License:** [4TU.ResearchData Record](https://data.4tu.nl/datasets/1ab846cb-c590-4220-9da7-f17e2217f96c/1) (DOI: `10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1`, `CC BY 4.0`).
- **Structure:** **465** destructive crop samples (`0` exact duplicate rows; `plant_height` has `69` natural `NaN`s) across **14 cultivar runs** (`Red` F12414: 231 rows; `Orange` F13469B: 234 rows) over **2021** (177 rows) and **2022** (288 rows), merged with causal 7-day trailing and cumulative summaries from **40,044** non-header hourly `IndoorClimate` rows (`40,046` before skipping 2 blank subheaders; `20,022` unique chamber-hours across the 7 shared compartments) (`18` features across `climate`, `radiation`, `canopy`).

#### 2.2 Chamber-Level Grouping and Cluster-Aware Uncertainty
Because Red and Orange cultivars in the same compartment share identical climate telemetry, all splits group strictly by **`chamber_id`** (**7 independent chamber experiments**).
- **Important statistical note:** The `5` random seeds (`42–46`) in [clean_classification_summary.csv](../section6_agriculture/results/clean_classification_summary.csv) and [clean_regression_summary.csv](../section6_agriculture/results/clean_regression_summary.csv) create overlapping 4-train / 1-val / 2-test **partitions of the same 7 chambers**, so those 5 splits are **not statistically independent**.
- **Cluster-aware evaluation:** To obtain valid cluster-level uncertainty, we added **Leave-One-Chamber-Out (LOCO)** across all **7 chambers** (`5` train / `1` val / `1` test) and **chamber-level bootstrap 95% confidence intervals** (`2,000` resamples over the 7 independent chamber metric values) in [controls_loco_classification.csv](../section6_agriculture/results/controls_loco_classification.csv), [controls_chamber_bootstrap_cls.csv](../section6_agriculture/results/controls_chamber_bootstrap_cls.csv), [controls_loco_regression.csv](../section6_agriculture/results/controls_loco_regression.csv), and [controls_chamber_bootstrap_reg.csv](../section6_agriculture/results/controls_chamber_bootstrap_reg.csv). Headline claims below use these **chamber-level CIs**, never row-level or dependent 5-seed partition CIs.

#### 2.3 One-Feature Label Audit and Correlation Check
From [label_audit.csv](../section6_agriculture/results/label_audit.csv) and [controls_das_correlations.csv](../section6_agriculture/results/controls_das_correlations.csv):

| Feature | Missing Count | 1-Feat Alert ROC-AUC (5-Fold GKF) | 1-Feat `log1p(FW)` $R^2$ | Pearson $r$ with `DAS` | Spearman $\rho$ with `DAS` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rad_7d_mean` | 0 | $0.803 \pm 0.097$ | $0.780 \pm 0.031$ | `0.466` | `0.631` |
| `density` | 0 | $0.791 \pm 0.091$ | $0.983 \pm 0.007$ | `-0.665` | `-0.955` |
| `cum_par` | 0 | $0.775 \pm 0.072$ | $0.965 \pm 0.021$ | `0.906` | `0.916` |
| `DAS` | 0 | $0.771 \pm 0.097$ | $0.980 \pm 0.011$ | `1.000` | `1.000` |
| `n_leaves` | 0 | $0.767 \pm 0.053$ | $0.976 \pm 0.011$ | `0.798` | `0.930` |
| `rad_cum_sum` | 0 | $0.760 \pm 0.083$ | $0.963 \pm 0.016$ | `0.906` | `0.902` |
| `tair_7d_std` | 0 | $0.730 \pm 0.113$ | $0.695 \pm 0.045$ | — | — |
| `plant_height` | 69 | $0.729 \pm 0.091$ | $0.841 \pm 0.062$ | — | — |
| `co2_7d_mean` | 0 | $0.717 \pm 0.183$ | $0.519 \pm 0.817$ | — | — |
| `vpd_7d_mean` | 0 | $0.476 \pm 0.178$ | $0.462 \pm 0.368$ | — | — |

Cumulative radiation features (`cum_par` Spearman $\rho=0.916$; `rad_cum_sum` $\rho=0.902$) act strongly as monotonic proxies for plant age `DAS`.

---

### 3. Experimental Setup

Main multi-seed sweeps (`python3 -u main.py --medium`, **$105.81\text{ s}$**, [hardware_info.json](../section6_agriculture/results/hardware_info.json)), additive control runs (`python3 -u main.py --controls`, **$136.08\text{ s}$**, [controls_hardware_info.json](../section6_agriculture/results/controls_hardware_info.json)), and 7-chamber LOCO robustness sweeps (`python3 -u main.py --loco-sweeps`, **$123.56\text{ s}$**, [loco_sweep_hardware_info.json](../section6_agriculture/results/loco_sweep_hardware_info.json)) ran on an Apple Silicon ARM CPU (`macOS 15.6.1`, `Python 3.13.4`, `PyTorch 2.15.0`). Every model family received an equal 6-configuration hyperparameter budget tuned via 3-fold chamber `GroupKFold` CV strictly inside training chambers ([tuning_cv.csv](../section6_agriculture/results/tuning_cv.csv)), with preprocessors and label thresholds fit on training chambers only. Rankings between models are claimed **only when chamber-level 95% bootstrap CIs do not overlap**.

---

### 4. Empirical Results (Chamber-Level Evaluation and Controls)

#### 4.1 Leave-One-Chamber-Out Regression vs. `DAS`-Only Baseline
From [controls_chamber_bootstrap_reg.csv](../section6_agriculture/results/controls_chamber_bootstrap_reg.csv), [controls_loco_regression.csv](../section6_agriculture/results/controls_loco_regression.csv), and [controls_rf_vs_das.csv](../section6_agriculture/results/controls_rf_vs_das.csv) ($N=7$ chambers):

| Model | $\log(1+\text{FW})$ $R^2$ [Chamber 95% CI] | Raw $\text{FW}$ RMSE ($\text{g}$) | Raw $\text{FW}$ MAE ($\text{g}$) | Raw $\text{FW}$ $R^2$ [Chamber 95% CI] | Direct Residual $R^2$ over `DAS` | $R^2_{\text{resid}}$ (`1 - MSE/Var(r)`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`das_only_gbr` (Baseline)** | $0.973 \pm 0.023$ `[0.955, 0.986]` | $86.86 \pm 23.45$ | $48.94 \pm 15.87$ | $0.695 \pm 0.170$ `[0.567, 0.804]` | `0.000` | `0.000` |
| **PyTorch MLP** | $0.928 \pm 0.160$ `[0.805, 0.992]` | **$59.95 \pm 22.37$** | **$33.40 \pm 12.58$** | **$0.847 \pm 0.088$** `[0.786, 0.907]` | $-0.354 \pm 0.682$ `[-0.893, 0.041]` | $-1.157 \pm 3.107$ |
| **Random Forest** | **$0.980 \pm 0.013$** `[0.970, 0.988]` | $71.20 \pm 17.81$ | $39.72 \pm 10.52$ | $0.781 \pm 0.153$ `[0.660, 0.864]` | $-0.207 \pm 0.457$ `[-0.553, 0.089]` | $-0.361 \pm 0.752$ |
| **HistGB** | $0.977 \pm 0.010$ `[0.970, 0.983]` | $74.09 \pm 18.96$ | $39.72 \pm 9.42$ | $0.773 \pm 0.113$ `[0.695, 0.848]` | $-0.235 \pm 0.448$ `[-0.576, 0.066]` | $-0.764 \pm 1.096$ |
| **Ridge** | $0.669 \pm 0.493$ `[0.309, 0.939]` | $365.87 \pm 537.10$ | $201.26 \pm 300.24$ | $-17.006 \pm 43.269$ `[-50.058, 0.653]` | $-0.226 \pm 0.511$ `[-0.616, 0.078]` | $-22.433 \pm 40.170$ |

- **Does RF beat the `DAS`-only baseline?** In paired chamber-by-chamber bootstrap comparisons ([controls_rf_vs_das.csv](../section6_agriculture/results/controls_rf_vs_das.csv)), `RF - DAS_only` on $\log(1+\text{FW})$ $R^2$ is **`+0.007 ± 0.015`** (`chamber 95% CI: [-0.004, +0.018]`, **within noise** because `DAS` alone already captures $0.973$ of log-scale exponential growth). On raw gram-scale **$\text{FW}$ $R^2$**, however, `RF` improves over `das_only_gbr` by **`+0.086 ± 0.083`** (`chamber 95% CI: [+0.023, +0.141]`, strictly above zero!), reducing mean RMSE from $86.86\text{ g}$ to $71.20\text{ g}$ (and `MLP` reaches `0.847` gram-scale $R^2$, RMSE $59.95\text{ g}$).
- **Per-Chamber Residual $R^2$ (`controls_loco_regression.csv`):** Predicting the pure stage residual $r_i = \log(1+\text{FW}_i) - \hat{\mu}_{\text{DAS}}$ across unseen chambers produces negative mean `direct_resid_r2` (`RF`: $-0.207$, `[-0.553, +0.089]`), succeeding on `Exp2022_2219_697` (`+0.319`) and `Exp2021_3225_697` (`+0.188`) while failing on `Exp2022_2724_348` (`-1.064`). *Hypothesis:* Slight chamber-wide bias in predicted biomass is negligible relative to the full growth curve ($R^2 = 0.980$), yet larger than within-stage variance on certain chambers.

![LOCO Regression Parity](../section6_agriculture/results/plot_loco_parity.png)
*Figure 1: Leave-One-Chamber-Out (LOCO) predicted vs. actual fresh whole-plant biomass $\text{FW}$ ($\text{g/plant}$) pooled across all 7 held-out chambers ($N=465$ samples), showing chamber-level mean $\pm$ std $R^2$ (`RF`: $0.781 \pm 0.153$, `PyTorch MLP`: $0.847 \pm 0.088$, `HistGB`: $0.773 \pm 0.113$).*

#### 4.2 Leave-One-Chamber-Out Classification and Single-Feature / `DAS`-Only Controls
From [controls_chamber_bootstrap_cls.csv](../section6_agriculture/results/controls_chamber_bootstrap_cls.csv), [controls_loco_classification.csv](../section6_agriculture/results/controls_loco_classification.csv), and [controls_single_feature_das_summary.csv](../section6_agriculture/results/controls_single_feature_das_summary.csv) ($N=7$ independent chambers):

| Model / Control | ROC-AUC Mean ± Std | Chamber 95% CI | Macro-F1 Mean ± Std | Chamber 95% CI | Balanced Acc. [Chamber CI] | ECE [Chamber CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | $0.769 \pm 0.174$ | `[0.633, 0.885]` | $0.606 \pm 0.188$ | `[0.469, 0.735]` | $0.679 \pm 0.154$ `[0.559, 0.774]` | $0.251 \pm 0.115$ `[0.177, 0.338]` |
| **MLP + Mask** | $0.764 \pm 0.180$ | `[0.633, 0.880]` | **$0.610 \pm 0.191$** | `[0.479, 0.741]` | **$0.692 \pm 0.164$** `[0.570, 0.799]` | **$0.224 \pm 0.108$** `[0.152, 0.305]` |
| **PyTorch MLP** | $0.760 \pm 0.175$ | `[0.632, 0.874]` | $0.606 \pm 0.185$ | `[0.481, 0.737]` | $0.655 \pm 0.175$ `[0.532, 0.777]` | $0.231 \pm 0.119$ `[0.153, 0.319]` |
| **HistGB** | $0.746 \pm 0.137$ | `[0.647, 0.841]` | $0.609 \pm 0.159$ | `[0.500, 0.720]` | $0.629 \pm 0.151$ `[0.523, 0.733]` | $0.254 \pm 0.092$ `[0.193, 0.324]` |
| **Logistic Reg.** | $0.617 \pm 0.222$ | `[0.465, 0.768]` | $0.477 \pm 0.121$ | `[0.394, 0.559]` | $0.539 \pm 0.150$ `[0.436, 0.636]` | $0.289 \pm 0.095$ `[0.229, 0.357]` |
| *Control: `das_only_knn_cls`* | $0.733 \pm 0.185$ | `[0.587, 0.848]` | $0.531 \pm 0.185$ | `[0.416, 0.675]` | $0.568 \pm 0.165$ `[0.454, 0.688]` | — |
| *Control: `val_selected_1feat`* | $0.699 \pm 0.158$ | `[0.585, 0.812]` | $0.445 \pm 0.169$ | `[0.341, 0.569]` | $0.536 \pm 0.090$ `[0.500, 0.605]` | — |
| *Control: `das_only_dt_cls`* | $0.664 \pm 0.163$ | `[0.555, 0.779]` | $0.388 \pm 0.101$ | `[0.319, 0.453]` | $0.500 \pm 0.000$ `[0.500, 0.500]` | — |

Per-chamber breakdown ([controls_loco_classification.csv](../section6_agriculture/results/controls_loco_classification.csv)) reveals extreme chamber-to-chamber heterogeneity:
- High-deficit 2021 chambers score strongly (`Exp2021_1815_488`, 66.1% deficit: `MLP+Mask` AUC $= 0.955$, `RF` $= 0.887$; `Exp2021_3225_348`, 67.8% deficit: `MLP` $= 0.951$, `HistGB` $= 0.924$), and `Exp2022_2219_348` (`RF` $= 0.950$).
- Conversely, `Exp2022_2724_348` (13.9% deficit) drops near chance (`RF` AUC $= 0.471$, `MLP` $= 0.506$), and `Exp2022_2724_697` has only $2.8\%$ positives ($2/72$ samples).
- **Revised Statistical Conclusion (replacing earlier 5-seed claims):** Under true 7-chamber cluster bootstrap CIs, **every active multi-feature classifier overlaps with every other model AND overlaps with both `das_only_knn_cls` (`[0.587, 0.848]`) and `val_selected_1feat` (`[0.585, 0.812]`) on ROC-AUC and Macro-F1**. Only `HistGB` Macro-F1 (`[0.500, 0.720]`) strictly exceeds `das_only_dt_cls` (`[0.319, 0.453]`). Meanwhile, `--medium` 5-seed controls (`shuffled_label_control`: `0.535 [0.362, 0.688]` ROC-AUC; `majority_baseline`: `0.375` Macro-F1) verify non-random learning relative to chance ([clean_classification_summary.csv](../section6_agriculture/results/clean_classification_summary.csv)).

![Confusion Matrices](../section6_agriculture/results/plot_confusion_matrices.png)
*Figure 2: Seed-42 held-out confusion matrices across the 5 classifiers (`--medium` cache, $N=131$ test plants).*

![LOCO ROC and PR Curves](../section6_agriculture/results/plot_loco_roc_pr.png)
*Figure 3: Leave-One-Chamber-Out (LOCO) ROC and Precision-Recall curves pooled across all 7 independent chambers ($N=465$ out-of-chamber samples; curve coordinates come from `loco_sweeps.py` while legend AUCs quote `controls_chamber_bootstrap_cls.csv`).*

![Reliability Diagram](../section6_agriculture/results/plot_reliability_calibration.png)
*Figure 4: Seed-42 reliability curves (`--medium` cache, 8-bin ECE displayed on plot). Across 7 LOCO chambers, 10-bin uncalibrated ECE CIs overlap across all 5 families (`0.224–0.289`).*

---

#### 4.3 Cumulative-Feature Check and Label Sensitivity
From [controls_cumulative_ablation_summary.csv](../section6_agriculture/results/controls_cumulative_ablation_summary.csv) and [controls_label_sensitivity_summary.csv](../section6_agriculture/results/controls_label_sensitivity_summary.csv) ($N=7$ LOCO chambers):

- **Removing Cumulative Features (`cum_par`, `rad_cum_sum`):** Keeping only trailing 7-day sensor measurements (`no_cumulative_16`) preserves Random Forest performance essentially unchanged (`ROC-AUC`: `0.769 [0.633, 0.885]` $\to$ `0.763 [0.654, 0.858]`; `Macro-F1`: `0.606` $\to$ `0.620`; `log_r2`: `0.980` $\to$ `0.980`). For PyTorch MLP, `ROC-AUC` shifts slightly (`0.760` $\to$ `0.728`, overlapping CIs) while `log_r2` improves (`0.928` $\to$ `0.963`). Dropping `DAS` in addition (`no_das_no_cumulative_15`) leaves `RF` at `0.750` AUC / `0.978` `log_r2` and `MLP` at `0.780` AUC / `0.910` `log_r2` because `density` ($\rho=-0.955$) and `n_leaves` ($\rho=0.930$) remain correlated with growth stage. Because `cum_par` and `rad_cum_sum` correlate at $\rho \ge 0.902$ with `DAS` yet add zero `log_r2` gain on `RF`, **cumulative radiation variables primarily act as age (`DAS`) proxies rather than unique cumulative stress signals**.
- **Label Cutoff Sensitivity (20th, 30th, 40th percentile):** Across 7 LOCO chambers:
  - **20th pct (`pos_rate = 0.262`):** `RF` AUC $= 0.827$ `[0.743, 0.908]`, `MLP` $= 0.796$ `[0.661, 0.913]`, `HistGB` $= 0.760$ `[0.621, 0.889]`, `LogReg` $= 0.658$ `[0.488, 0.817]`.
  - **30th pct (`pos_rate = 0.330`):** `RF` AUC $= 0.769$ `[0.633, 0.885]`, `MLP+Mask` $= 0.764$ `[0.633, 0.880]`, `MLP` $= 0.760$ `[0.632, 0.874]`.
  - **40th pct (`pos_rate = 0.386`):** `RF` AUC $= 0.765$ `[0.644, 0.869]`, `MLP` $= 0.732$ `[0.614, 0.847]`, `HistGB` $= 0.725$ `[0.593, 0.832]`.
  Qualitative model behavior persists across cutoffs (`RF` and `MLP` lead point-wise over `LogReg`, all CIs overlapping), and raw `FW` regression remains threshold-free (`log_r2 = 0.980`).

---

#### 4.4 Robustness to Missing Data, Imputation, Noise, and Ablations (LOCO, 7 Chambers)
From [loco_missingness_summary.csv](../section6_agriculture/results/loco_missingness_summary.csv), [loco_noise_summary.csv](../section6_agriculture/results/loco_noise_summary.csv), [loco_imputation_summary.csv](../section6_agriculture/results/loco_imputation_summary.csv), and [loco_ablations_summary.csv](../section6_agriculture/results/loco_ablations_summary.csv) evaluated strictly under Leave-One-Chamber-Out across all **7 chambers** for `RF`, `HistGB`, `PyTorch MLP`, and `MLP + Mask` (`2,000` chamber-cluster bootstrap resamples):

| Condition (7-Chamber LOCO) | HistGB ROC-AUC [Chamber 95% CI] | PyTorch MLP ROC-AUC [Chamber 95% CI] | MLP + Mask ROC-AUC [Chamber 95% CI] | Random Forest ROC-AUC [Chamber 95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Clean (0% missing)** | $0.753 \pm 0.141$ `[0.651, 0.851]` | $0.760 \pm 0.175$ `[0.632, 0.874]` | $0.787 \pm 0.138$ `[0.683, 0.872]` | $0.769 \pm 0.174$ `[0.633, 0.885]` |
| **MCAR 40%** | $0.718 \pm 0.084$ `[0.664, 0.776]` | $0.703 \pm 0.110$ `[0.624, 0.777]` | $0.754 \pm 0.146$ `[0.642, 0.849]` | $0.785 \pm 0.108$ `[0.707, 0.858]` |
| **MAR 40%** | $0.697 \pm 0.120$ `[0.609, 0.768]` | $0.694 \pm 0.177$ `[0.577, 0.816]` | $0.738 \pm 0.139$ `[0.638, 0.830]` | $0.772 \pm 0.139$ `[0.674, 0.860]` |
| **MNAR 40%** | $0.730 \pm 0.095$ `[0.662, 0.796]` | $0.680 \pm 0.118$ `[0.602, 0.766]` | $0.717 \pm 0.091$ `[0.650, 0.777]` | $0.774 \pm 0.144$ `[0.669, 0.873]` |
| **Block Drop 40%** | $0.769 \pm 0.169$ `[0.642, 0.869]` | $0.695 \pm 0.178$ `[0.567, 0.815]` | $0.730 \pm 0.206$ `[0.580, 0.863]` | $0.775 \pm 0.173$ `[0.638, 0.874]` |
| **Sensor Fail 40%** | $0.783 \pm 0.143$ `[0.687, 0.878]` | $0.704 \pm 0.176$ `[0.589, 0.826]` | $0.730 \pm 0.152$ `[0.621, 0.832]` | $0.809 \pm 0.113$ `[0.728, 0.881]` |
| **Gaussian Noise ($\sigma=1.0$)** | $0.577 \pm 0.080$ `[0.524, 0.634]` | $0.718 \pm 0.151$ `[0.613, 0.820]` | $0.718 \pm 0.092$ `[0.656, 0.784]` | $0.614 \pm 0.073$ `[0.563, 0.665]` |
| **Gaussian Noise ($\sigma=1.5$)** | $0.607 \pm 0.115$ `[0.526, 0.685]` | $0.664 \pm 0.076$ `[0.610, 0.714]` | $0.671 \pm 0.107$ `[0.596, 0.742]` | $0.634 \pm 0.129$ `[0.553, 0.723]` |
| **Drift Fault ($4\sigma$)** | $0.743 \pm 0.075$ `[0.693, 0.794]` | $0.768 \pm 0.167$ `[0.653, 0.880]` | $0.756 \pm 0.132$ `[0.655, 0.843]` | $0.765 \pm 0.100$ `[0.694, 0.829]` |
| **Stuck-at Fault (50% rows)** | $0.752 \pm 0.142$ `[0.650, 0.852]` | $0.731 \pm 0.201$ `[0.581, 0.860]` | $0.756 \pm 0.173$ `[0.625, 0.860]` | $0.763 \pm 0.173$ `[0.630, 0.878]` |

- **Missingness & Imputation (`loco_missingness_summary.csv`, `loco_imputation_summary.csv`):** Across all `4` model families and `5` mechanisms up to $40\%$ missingness, every 95% chamber CI overlaps cleanly (`within noise`). At $20\%$ missingness, `KNN` imputation reaches higher point estimates (`20% MCAR`: `MLP` $0.767$ `[0.668, 0.849]`, `RF` $0.761$ `[0.689, 0.843]` vs `median` `MLP` $0.693$ `[0.601, 0.785]` and `RF` $0.733$ `[0.633, 0.836]`; `20% MNAR`: `RF KNN` $0.778$ `[0.691, 0.861]` vs `RF median` $0.742$ `[0.634, 0.849]`, `HistGB native_nan` $0.739$ `[0.644, 0.826]`, `MLP+Mask mask_zero` $0.737$ `[0.638, 0.809]`), **but all chamber CIs overlap across imputers and models (`within noise`)**.
- **Noise & Faults (`loco_noise_summary.csv`):** At $\sigma=1.0$, `HistGB` (`0.577` `[0.524, 0.634]`) drops cleanly below its clean baseline (`0.753` `[0.651, 0.851]`) and below `MLP+Mask` (`0.718` `[0.656, 0.784]`) with non-overlapping CIs; at $\sigma=1.5$, differences across all four models overlap **within noise** (`0.607–0.671`). Drift ($2\sigma, 4\sigma$) and `stuck_50pct` differences are also **within noise**.
- **LOCO Ablations (`loco_ablations_summary.csv`):** Under true 7-chamber LOCO, **all feature-group, class-weight, and mask-indicator ablations overlap within noise**: `drop_radiation` lowers `RF` point-wise (`0.769` `[0.633, 0.885]` $\to$ `0.708` `[0.575, 0.828]`, `HistGB` $0.753 \to 0.645$ `[0.547, 0.750]`), `drop_canopy` lowers `MLP` (`0.760` $\to$ `0.698` `[0.576, 0.812]`), `drop_climate` leaves `RF` at $0.756$ `[0.645, 0.863]` and lowers `MLP` to $0.691$ `[0.587, 0.798]` (note: the `--medium` `drop_climate` AUC bump disappears under LOCO), `no_class_weight` trims `RF` Macro-F1 (`0.606` `[0.469, 0.735]` $\to$ `0.556` `[0.417, 0.694]`), and `with_mask_indicator_mnar20` (`0.766` `[0.674, 0.852]`) edges `no_mask_indicator_mnar20` (`0.734` `[0.647, 0.812]`), **all within noise**.

![LOCO Missingness Mechanisms](../section6_agriculture/results/plot_loco_missingness.png)
*Figure 5: Leave-One-Chamber-Out (LOCO) test ROC-AUC vs. missingness rate across 5 mechanisms over all 7 chambers (`RF`, `HistGB`, `PyTorch MLP`, `MLP + Mask`), with 95% chamber-cluster bootstrap error bars.*

![Noise and Faults](../section6_agriculture/results/plot_noise_faults.png)
*Figure 6: Robustness to Gaussian sensor noise, drift, and stuck-at faults (`--medium`, 5 chamber splits; see `loco_noise_summary.csv` for 7-chamber LOCO CIs).*

![Imputation Comparison](../section6_agriculture/results/plot_imputation_comparison.png)
*Figure 7: Imputation comparison at $20\%$ MCAR and $20\%$ MNAR (`--medium`; all LOCO 7-chamber imputation CIs overlap within noise in `loco_imputation_summary.csv`).*

![Ablations](../section6_agriculture/results/plot_ablations.png)
*Figure 8: Ablations over feature groups, class weighting, and mask indicator (`--medium`; all LOCO 7-chamber ablation CIs overlap within noise in `loco_ablations_summary.csv`).*

![Permutation Importance](../section6_agriculture/results/plot_permutation_importance.png)
*Figure 9: Held-out permutation importance for Random Forest (`--medium`).*

---

#### 4.5 Year Transfer and Systematic Inversion Diagnosis
From [controls_year_transfer.csv](../section6_agriculture/results/controls_year_transfer.csv) and [generalization.csv](../section6_agriculture/results/generalization.csv):

| Transfer Direction | Ablation | Model | Train/Test $N$ | Test True Pos. | ROC-AUC | `1 - AUC` | Systematic Inversion? | Macro-F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2021 -> 2022` (all train)** | `full_18` | `rf` | `118 / 288` | `0.205` | `0.212` | `0.788` | **True** | `0.269` |
| **`2021 -> 2022` (all train)** | `full_18` | `mlp` | `118 / 288` | `0.205` | `0.200` | `0.800` | **True** | `0.220` |
| **`2021 -> 2022` (all train)** | `drop_density` | `rf` | `118 / 288` | `0.205` | `0.215` | `0.785` | **True** | `0.221` |
| **`2021 -> 2022` (all train)** | `drop_radiation` | `rf` | `118 / 288` | `0.205` | `0.208` | `0.792` | **True** | `0.249` |
| **`2021 -> 2022` (all train)** | `drop_density_and_radiation` | `rf` | `118 / 288` | `0.205` | `0.215` | `0.785` | **True** | `0.247` |
| **`2021 -> 2022` (all train)** | `drop_climate` | `rf` | `118 / 288` | `0.205` | `0.244` | `0.756` | **True** | `0.223` |
| **`2022 -> 2021` (all train)** | `full_18` | `rf` | `216 / 177` | `0.469` | **`0.894`** | `0.106` | False | `0.560` |
| **`2022 -> 2021` (all train)** | `full_18` | `mlp` | `216 / 177` | `0.469` | **`0.874`** | `0.126` | False | `0.565` |
| **`2022 -> 2021` (all train)** | `drop_climate` | `mlp` | `216 / 177` | `0.469` | **`0.928`** | `0.072` | False | `0.744` |

- **Systematic Inversion (`ROC-AUC < 0.5`):** `2021 -> 2022` exhibits severe **systematic inversion** (`ROC-AUC = 0.190–0.212`, i.e., `1 - AUC = 0.788–0.810`, predicting `52.1%–66.7%` alerts on a `20.5%` positive test year). Crucially, ablating `density`, `radiation`, `density + radiation`, or `climate` **fails to eliminate the inversion** (`AUC = 0.184–0.244`, all `systematic_inversion = True`). Thus, the hypothesis that light/density confounding with `DAS` solely caused the inversion is **not supported by the ablation**; residual year-level shifts across only `2` 2021 training chambers invert predictions across all feature subsets (*exact causal mechanism remains a hypothesis*). Conversely, `2022 -> 2021` succeeds strongly (`RF` $0.894$, `MLP` $0.874$; `0.928` with `drop_climate`).

![Generalization](../section6_agriculture/results/plot_generalization.png)
*Figure 10: Cross-year, cross-cultivar, and clean-to-corrupted generalization (`--medium`; note y-axis lower limit `0.45` clips the inverted `2021->2022` bars at `0.173–0.238` and two `Red->Orange` bars at `0.306, 0.426`, reported numerically in the table above).*

---

#### 4.6 Decision Support: Calibration, Cost Baselines, and Quality Gate Controls
From [controls_cost_calibrated_summary.csv](../section6_agriculture/results/controls_cost_calibrated_summary.csv) and [controls_threshold_stability_summary.csv](../section6_agriculture/results/controls_threshold_stability_summary.csv) ($N=7$ LOCO chambers, $C_{\text{FP}} = 1.0$):

| Cost Ratio ($C_{\text{FN}}/C_{\text{FP}}$) | `always_alert` Cost [Chamber CI] | `never_alert` Cost [Chamber CI] | RF `default_0.5` Cost | RF `uncal` (`tau_theory`) | RF `platt_val` (`tau_theory`) | RF `isotonic_val` (`tau_theory`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** ($\tau_{\text{th}}=0.500$) | `0.670` `[0.491, 0.834]` | `0.330` `[0.166, 0.509]` | `0.333` `[0.230, 0.452]` | `0.333` `[0.230, 0.452]` | **`0.226`** `[0.156, 0.316]` | `0.285` `[0.166, 0.433]` |
| **`2`** ($\tau_{\text{th}}=0.333$) | `0.670` `[0.491, 0.834]` | `0.659` `[0.332, 1.017]` | `0.450` `[0.367, 0.550]` | **`0.326`** `[0.210, 0.440]` | `0.369` `[0.267, 0.481]` | `0.343` `[0.218, 0.473]` |
| **`5`** ($\tau_{\text{th}}=0.167$) | `0.670` `[0.491, 0.834]` | `1.648` `[0.829, 2.543]` | `0.801` `[0.637, 0.947]` | `0.463` `[0.360, 0.578]` | `0.469` `[0.323, 0.606]` | **`0.448`** `[0.304, 0.581]` |
| **`10`** ($\tau_{\text{th}}=0.091$) | `0.670` `[0.491, 0.834]` | `3.297` `[1.659, 5.086]` | `1.387` `[0.994, 1.747]` | **`0.481`** `[0.386, 0.586]` | `0.612` `[0.345, 0.964]` | `0.549` `[0.412, 0.701]` |
| **`20`** ($\tau_{\text{th}}=0.048$) | `0.670` `[0.491, 0.834]` | `6.593` `[3.317, 10.171]` | `2.559` `[1.678, 3.386]` | `0.522` `[0.404, 0.659]` | **`0.498`** `[0.358, 0.646]` | `0.729` `[0.415, 1.128]` |

- **Crossover Ratio vs. `never_alert` & `always_alert`:** Point-wise, `RF uncal (tau_theory)` starts beating `never_alert` at **$C_{\text{FN}}/C_{\text{FP}} = 2$** (`0.326` vs. `0.659`, though 95% CIs `[0.210, 0.440]` and `[0.332, 1.017]` still overlap within noise) and achieves **strictly non-overlapping improvement over both `never_alert` (`1.648 [0.829, 2.543]`) and `default_0.5` (`0.801 [0.637, 0.947]`) starting at $C_{\text{FN}}/C_{\text{FP}} = 5$** (`RF uncal`: `0.463 [0.360, 0.578]`; `RF isotonic_val`: `0.448 [0.304, 0.581]`). Against `always_alert` (`0.670 [0.491, 0.834]`), `RF` yields lower mean cost at ratios `2–20`, with overlapping CIs (`within noise`). Validation-fit calibration improves ECE point estimates (`RF`: `0.251` $\to$ `0.205` isotonic / `0.224` Platt; `MLP`: `0.231` $\to$ `0.147` isotonic / `0.186` Platt), while `tau_val` fluctuates widely across single validation chambers (`RF` at $C_{\text{FN}}=10$: `0.275 ± 0.168 [0.154, 0.393]` vs. theoretical `0.091`; *hypothesis:* single-chamber validation base-rate shifts destabilize empirical threshold search).

**Quality Gate Sensitivity (`controls_quality_gate_chambers.csv`, `controls_quality_gate_summary.csv`, `controls_quality_gate_sweep.csv`):**
- **Per-chamber clean FPR:** `0.000` on 5 of 7 chambers (`Exp2021_3225_348`, `Exp2021_3225_697`, `Exp2022_2219_697`, `Exp2022_2724_348`, `Exp2022_2724_697`), `0.083` on `Exp2022_2219_348` (`stuck`), and `0.390` on `Exp2021_1815_488` (`drift`); LOCO mean clean FPR = **`0.068 ± 0.145 [0.000, 0.179]`**.
- **Fault detection by type and severity:** `out_of_range`: **`1.000 ± 0.000`**; `stuck_10pct` / `25pct`: **`0.857 ± 0.378`**, `stuck_50pct`: **`1.000 ± 0.000`**; `block_missing`: `20%` $\to$ **`0.300 ± 0.181`**, `40%` $\to$ **`0.768 ± 0.103`**, `60%` $\to$ **`0.855 ± 0.061`**; `drift`: `1.5–2.0 std` $\to$ **`0.047`**, `3.0 std` $\to$ **`0.060`**, `4.0 std` $\to$ **`0.124`**, `6.0 std` $\to$ **`0.533 ± 0.154`**.
- **Threshold trade-off (train/val chosen):** Sweeping `drift_z_thresh` from `2.5` to `6.0` trades `test_drift3_tpr` (`0.479` $\to$ `0.047`) against `test_clean_fpr` (`0.279` $\to$ `0.068`). Selecting `drift_z_thresh` strictly on validation (`val_chosen_thresh` $\in \{2.5, 3.0, 3.5\}$, [controls_quality_gate_val_selected.csv](../section6_agriculture/results/controls_quality_gate_val_selected.csv)) boosts test `drift_3.0std` detection up to `0.711` on `Exp2021_3225_348` while raising `test_clean_fpr` to `0.492` on `Exp2021_1815_488`.

![LOCO Cost vs Ratio](../section6_agriculture/results/plot_loco_cost_vs_ratio.png)
*Figure 11: Leave-One-Chamber-Out (LOCO) mean test cost per sample over $C_{\text{FN}}/C_{\text{FP}} \in \{1, 2, 5, 10, 20\}$ across all 7 chambers, comparing `RF` (`tau_theory` uncalibrated and Platt-calibrated) with `always-alert` and `never-alert` baselines (`95%` chamber CIs).*

![LOCO Quality Gate](../section6_agriculture/results/plot_loco_quality_gate.png)
*Figure 12: Leave-One-Chamber-Out (LOCO) sensor quality-gate clean false-alarm rate vs. fault detection rate by fault type and severity across all 7 chambers (`95%` chamber CIs).*

![Coverage vs Accuracy](../section6_agriculture/results/plot_coverage_accuracy.png)
*Figure 13: Coverage vs. selective accuracy (`--medium`, 5 chamber splits), reaching $>95\%$ selective accuracy at $25\%$–$30\%$ coverage.*

---

### 5. Critical Analysis and Limitations

1. **Multi-Sensor Models vs. `DAS`-Only Controls:** On continuous biomass regression, Random Forest (`fw_g_r2 = 0.781`) beats the `DAS`-only baseline (`0.695`) with a positive chamber-level difference (`+0.086`, CI `[+0.023, +0.141]`), whereas `log_r2` differences (`+0.007`, CI `[-0.004, +0.018]`) and derived binary `low_growth_alert` AUCs (`[0.633, 0.885]` vs `das_only_knn_cls` `[0.587, 0.848]`) overlap across 7 chambers. *Hypothesis:* Multi-sensor climate/light signals improve gram-scale biomass accuracy at mature stages (`Exp`), while stage-residual classification suffers from chamber-to-chamber baseline shifts across only 7 chambers.
2. **Study Limitations:** Only **7 independent chambers** ($N=465$ samples) from one vertical-farm tomato dataset; `5`-seed splits share chambers; `low_growth_alert` is a derived stage-residual target rather than an external field stress label; `cum_par`/`rad_cum_sum` correlate at $\rho \ge 0.902$ with `DAS`; CPU-only small-batch evaluation without field deployment.

---

### 6. Conclusion

Across **7 independent chambers** (Leave-One-Chamber-Out), multi-sensor indoor telemetry predicts fresh tomato biomass accurately (`RF log_r2 = 0.980 ± 0.013`, raw `FW R² = 0.781 ± 0.153`, while `PyTorch MLP` reaches `FW R² = 0.847 ± 0.088`). Crucially, **classification gains on the derived `low_growth_alert` task over the `DAS`-only baseline (`RF` `0.769 [0.633, 0.885]` vs. `das_only_knn_cls` `0.733 [0.587, 0.848]`) and across missingness, imputation, noise, and ablation sweeps are within noise under 7-chamber cluster-level CIs; the gram-scale regression gain (`RF - DAS = +0.086`, chamber CI `[+0.023, +0.141]`) is the only clear improvement over `DAS` alone**. In decision support, Bayes thresholding (`tau_theory`) cuts high-penalty costs relative to `never_alert` starting at $C_{\text{FN}}/C_{\text{FP}} = 5$ (`0.463 [0.360, 0.578]` vs. `1.648 [0.829, 2.543]`, evaluated across all test rows in `controls_cost_calibrated_summary.csv`), while `SensorQualityGate` catches `100%` of out-of-range and `50%`-stuck faults (`1.000 ± 0.000`), while `2021 -> 2022` systematic year inversion (`ROC-AUC ~ 0.19–0.21`) persists across ablations and shows the need for multi-year, multi-chamber training coverage.


<div style="page-break-after: always;"></div>

---

## 7. Consolidated Negative Results, Failed Hypotheses & Corrections

| Section | Initial Expectation / Hypothesis | Observed Evidence (What Happened) | Correction / Resolution | Source CSV(s) |
| :--- | :--- | :--- | :--- | :--- |
| **I.4** | `pruned_l2_ft` (`50%`, `25%`) improves accuracy over the `100%` `teacher` (`89.52%` / `89.32%` vs `88.62%`). | Unfair training budget: pruned models got `5` extra FT epochs (`lr=5e-4`). `teacher_finetuned` reached **`89.57 ± 0.07%`**. | `50%` only matches `teacher_finetuned` within noise (`89.52%`); `25%` (`89.32%`) is below `teacher_finetuned`. | `section1_compression/results/compression_main.csv`, `smallest_within_threshold.csv` |
| **I.4** | High unstructured magnitude sparsity speeds up CPU inference; KD helps extreme `5%` compression. | At `98.88%` sparsity (`83.47%` acc), `size_mb=5.5822 MB` and `B=256` latency stayed **`1.2435 ms`** (`1.00×` vs `1.2481 ms`). At `5%`, all 9 KD `(T,α)` pairs (`85.46–87.26%`) never beat `scratch` (`87.22%`), while `20`-ep FT recovered `+1.91%`. | Documented zero speedup on dense hardware; retained capacity-gap hypothesis for `5%` KD; refuted 5-ep FT convergence. | `section1_compression/results/unstructured_sparsity.csv`, `latency_single_session_summary.csv`, `kd_param_study.csv` |
| **II.4** | Single-seed `--quick` (`L=20`, `36.22%`) suggested $\alpha=0.1$ residual blocks barely contribute. | Over 3 `--medium` seeds (`n=2400`), $\alpha=0.1$ achieved **`7.92 ± 7.81%`** at `L=20` (vs `30.00%` at `α=0`) and **`0.00 ± 0.00%`** at `L=50` while `||αF(h)||/||h||` stayed **`0.138–0.143`**. | Corrected claim: scalar branch-norm ratio alone does not explain accuracy gains; non-representative `--quick` impression retired. | `section2_residual/results/alpha_usage.csv`, `ablations.csv` |
| **II.4** | Residual connections unconditionally prevent gradient pathologies; `zeroinit` (`lr=0.02`) trains cleanly at depth. | Naive `residual` (`α=1.0`, He, no BN) diverged **`0/3` ok** (`init_ratio = 8.43e11` at `L=50`). `residual_zeroinit` failed `2/3` at `L=20` (`lr=0.02`, fixed at `L=20` by `lr=0.01`) and **`0/3` ok** at `L=50`. | Restricted claims to variance-controlled variants (`residual_scaled`, `residual+BN`, `α=0.1`) and scoped `lr=0.01` fix to `L=20` only. | `section2_residual/results/depth_sweep_spirals.csv`, `depth_sweep_fmnist.csv`, `failure_cases.csv` |
| **III.4** | `Q + ε-greedy` (`1/20` on `sudden_goal_move` at `5k` steps) suffers permanent trapping; $\gamma=0.95$ VI oracle (`6.506`) matches undiscounted optimum. | Extending post-change budget `3×` (`10k`) let `Q + ε-greedy` reach **`20/20`** (`4780` steps), whereas `Q + Boltzmann` on `reward_swap` stayed **`13/20 -> 13/20`**. True $H=50$ DP optimum on `stochastic_slip` is **`8.744`**, dropping `SARSA+UCB` `10/20 -> 7/20` and `random` `2/20 -> 0/20`. | Replaced `"permanent failure"` with slow adaptation vs `"did not recover even at the extended horizon"`, and recomputed `stochastic_slip` metrics against `FH_50 = 8.744`. | `section3_rl/results/controls_longer_horizon.csv`, `controls_oracle_check.csv`, `controls_oracle_recomputed.csv` |
| **IV.4** | `linear` attention should show empirical time slope `1.0`; `--quick` (`n<=1024`) suffices; `fp16` saves time as well as memory. | Even up to `n=4096` (`--full`), `linear` time slope stayed **`0.6871`** (sub-ms dispatch overhead through `n=2048`). `fp16`/`bf16` on Apple M1 CPU slowed `full` **`15.74×–15.79×`**. Chunked `sparse` ran slower than `full` for `n <= 256` and collapsed to `~25%` chance retrieval at `n >= 64`. | Upgraded to `--full` (`n=4096`), raising `full` slope `1.6107 -> 2.0163` and `sparse` `0.9154 -> 1.0079`; reported `linear` sub-ms regime and CPU `fp16` slowdown honestly. | `section4_attention/results/regression_summary.csv`, `benchmark.csv`, `retrieval_task.csv` |
| **V.4** | Grad-CAM (`conv2`, `14×14`) missed the `3×3` Clever Hans corner patch purely due to spatial coarseness; `IG` passed `zero` Deletion & Adebayo sanity checks cleanly. | At un-pooled `28×28` `conv1`, Grad-CAM `aligned_patch` mass (`4.36 ± 1.27%`) still overlapped `clean_control_cnn` (`3.31 ± 1.04%`). On `blurred` Deletion, `IG` (`0.6067`) lost to `saliency` (`0.5088`); masking zero-tied background dropped `IG` `rand_through_conv1` Spearman **`0.7422 -> 0.3178`** (`saliency = 0.0199`). | Falsified resolution-only Grad-CAM hypothesis; documented `IG` `zero`-baseline circularity, non-background partial sanity failure, and random-normalized correct/incorrect AUCs. | `section5_explainability/results/spurious_gradcam_layers.csv`, `faithfulness_summary.csv`, `sanity_check_masked.csv`, `correct_vs_incorrect_normalized.csv` |
| **VI.4** | Candidate public crop datasets represent real stress; `drop_climate` improved RF AUC (`0.756 -> 0.805`); `2021->2022` inversion was light/density confounding with `DAS`. | Five candidate datasets failed provenance/leak audits (`78.8%` vs `0.4%`Cocoa mortality leak, simulated Kaggle data, etc.). Under 7-chamber LOCO, `drop_climate` dropped (`0.769 -> 0.756`), all classification & sweep CIs overlapped `DAS`-only, and `2021->2022` inversion (`AUC ~ 0.19–0.21`) survived all feature ablations. | Switched to WUR `4TU` dataset, redefined headline inference on 7-chamber LOCO CIs (`within noise` for classification), and documented only gram-scale regression (`+0.086`) as clearly beating `DAS`. | `section6_agriculture/results/controls_chamber_bootstrap_cls.csv`, `loco_ablations_summary.csv`, `controls_rf_vs_das.csv`, `controls_year_transfer.csv` |

---

## 8. Consolidated Own Implementation vs. Library Functionality

| Section | Core Algorithms Written From Scratch (`[MY IMPLEMENTATION]`) | External Library Primitives Used (`[PYTORCH PRIMITIVE]` / `[LIBRARY]`) |
| :--- | :--- | :--- |
| **I.4** (`section1_compression`) | `ConfigurableMLP`, `build_student_by_width`, `analytical_param_count`; L2/random `compute_neuron_keep_indices`, physical tensor slicing (`build_physically_pruned_mlp`), magnitude masking (`unstructured_prune_mlp`), `distillation_loss`; serialized MB, analytic MACs/FLOPs, `torch.profiler` memory breakdown, latency median/IQR, ECE. | `nn.Linear`, `nn.ReLU`, `F.cross_entropy`, `F.kl_div`, `torch.optim.Adam`, `torch.profiler`, `torchvision.datasets.FashionMNIST`, `TF.rotate`, `sklearn.metrics.f1_score`. |
| **II.4** (`section2_residual`) | `PlainBlock`, `ResBlock` ($h + \alpha F(h)$), `DeepMLP` (`residual_zeroinit`, `residual_scaled`), `count_parameters`; backward-hook `GradientRecorder`, gradient health classifier, branch-usage norm ratio, dead-ReLU probe fraction; `make_two_spirals`. | `nn.Linear`, `nn.BatchNorm1d`, `nn.ReLU`, `nn.Tanh`, `nn.init.*`, `torch.optim.SGD`, tensor `.register_hook()`, `FashionMNIST`, `StandardScaler`, `train_test_split`. |
| **III.4** (`section3_rl`) | `GridWorld`, `ChangeEvent` (5 change schedules + 3 generalization mazes), exact transition outcomes, `solve_value_iteration`, `exact_finite_horizon_optimal_return`; `ExplorationPlugin` (`ε-greedy`, Boltzmann, UCB, `adaptive_epsilon`), `TabularQLearning`, `TabularSARSA`, `ReplayBuffer`, `QNetwork`, `DQNAgent`, Double DQN; greedy eval isolation, regret, adaptation time, stability & forgetting. | `nn.Module`, `nn.Linear`, `F.relu`, `F.smooth_l1_loss`, `torch.optim.Adam`, `clip_grad_norm_`, `torch.eye`, `numpy`, `pandas`, `matplotlib`, `Pillow` *(zero RL agent libraries)*. |
| **IV.4** (`section4_attention`) | `full_attention`, chunked banded `sparse_attention` (avoids $n \times n$ matrix), associative `linear_attention` ($\mathrm{elu}(x)+1$), `split_heads`/`merge_heads`/`MultiHeadAttentionLayer`, `simple_rnn_baseline`, `linear_layer_baseline`; FLOP/byte estimators, log-log fitter, scaling ablation, synthetic retrieval task. | `torch.matmul`, `torch.softmax`, `F.elu`, `torch.tanh`, `nn.Linear`, `torch.profiler`, `tracemalloc`, `numpy.polyfit`; `F.scaled_dot_product_attention` used **only** as unit-test oracle. |
| **V.4** (`section5_explainability`) | `SmallCNN`, `DeeperCNN`, `TabularMLP`; custom hook-based `grad_cam`, `vanilla_gradient_saliency`, `random_attribution_baseline`; 3-baseline deletion/insertion AUCs, tie-averaged masked Spearman $\rho$, top-$k$ overlap, Adebayo weight cascade, `spurious_patch_mass`, `tabular_topk_deletion_check`. | `captum.attr.IntegratedGradients`, `shap.GradientExplainer`, `shap.KernelExplainer`, `lime.lime_tabular.LimeTabularExplainer`, `LogisticRegression`, `permutation_importance`, `scipy.stats.rankdata`. |
| **VI.4** (`section6_agriculture`) | 4TU auto-downloader & causal 7-day climate alignment (`_compute_vpd_kpa`, `load_tomato_sensor_dataset`), train-only KNN `derive_growth_alert_labels`, `TrainOnlyPreprocessor`, `CropSensorMLPNet` + class-weighted training loop, 5 missingness/fault injectors, ECE, cluster bootstrap, `SensorQualityGate`, Bayes cost optimizer, 7-chamber LOCO harnesses. | `LogisticRegression`, `RandomForest*`, `HistGradientBoosting*`, `Ridge`, `GradientBoostingRegressor`, `KNeighbors*`, `SimpleImputer`, `KNNImputer`, `IterativeImputer`, `StandardScaler`, `GroupKFold`, `IsotonicRegression`, `permutation_importance`. |

---

## 9. Consolidated Limitations & Threats to Validity

### Internal & Measurement Validity
- **CPU-Only Single-Precision Hardware (`cuda_available = False`):** All runs executed on Apple M1 CPU. GPU Tensor Core speedups (`fp16`/`bf16`), GPU VRAM fragmentation, and large-batch CNN/Transformer scaling remain untested; `bf16`/`fp16` ran ~15.8× slower than `fp32` on CPU in Section IV.
- **CPU Wall-Clock Drift & Timer Floor (Section I & IV):** Cross-session teacher `B=256` latency drifted `1.9914 -> 1.4622 -> 1.2481 ms` across runs, requiring randomized single-session interleaving (`spread 0.0006–0.1748 ms`), while `B=1` timings (`< 0.1 ms`) sit near timer granularity. Python `tracemalloc` misses C++ ATen allocations (`392 B – 328.9 KB` vs `258.0 MB` via `torch.profiler`).
- **Training-Budget & Hyperparameter Confounds (Sections I, II, III):** In Section I, `pruned_l2_ft` initially looked stronger only until matched with `teacher_finetuned`; in Section III, `epsilon_greedy` tuning on `tuning_layout` selected `Q alpha=0.55` (an outlier vs `0.35` on `tuning_layout_2/3`), while `Q vs SARSA` rankings invert across $\alpha \in \{0.20, 0.35, 0.55\}$.
- **Compute-Bounded `--medium` Scope & Incomplete `--full` Coverage:** Only Section IV ran `--full` (`n <= 4096`). Sections I, II, III, V, VI ran `--medium` plus controls (skipping `L=100` in Section II; keeping `n=10` DQN on Section III `generalization.csv`/`wall_opens` design grid; using 5k Fashion-MNIST in Section II and `N=40` image SHAP in Section V). Several diagnostics (`dead_relu_diagnostics`, Section IV quick table) are single-seed or unpersisted in CSVs.

### Construct & External Validity
- **Construct Proxies & Circularity (Sections V & VI):** In Section V, `zero`-baseline deletion (`-0.8102`) is partly circular with `IG`'s baseline, unaligned `1–2 px` shifts conflate model shift sensitivity with explanation instability, and counterfactual deletion creates OOD inputs. In Section VI, `low_growth_alert` is a derived stage residual rather than an externally measured stress diagnosis, `cum_par`/`rad_cum_sum` act strongly as `DAS` proxies ($\rho \ge 0.902$), and `controls_cost_calibrated_summary.csv` evaluates `tau_theory` without `SensorQualityGate` filtering.
- **Cluster Size, Model Scale & Single-Domain Limits:** Sections I, II, and V evaluate compact MLPs/CNNs on 28×28 Fashion-MNIST (all MLPs fail `±30°` rotation at `~55–57%`); Section III studies $8 \times 8$ discrete GridWorlds with `200`-step quantized evaluation resolution; Section VI spans only **7 independent chambers** ($N=465$ samples) from one tomato facility, resulting in wide chamber bootstrap CIs (`within noise` across classifiers) and asymmetric `2021 -> 2022` transfer inversion.

---

## 10. Overall Conclusion

Across all six empirical studies, three unifying engineering conclusions emerge:
1. **Structural inductive bias and proper normalization govern efficiency and depth:** Physically removing parameters (`Section I.4`: `25%` L2-pruned MLP, `6.02×` smaller, `4.76×` faster) and avoiding $n \times n$ score tensors (`Section IV.4`: chunked sparse attention, `10.97×` faster, `32.31×` less tensor memory at $n=4096$) deliver genuine wall-clock and memory gains, whereas mask-based sparsity (`Section I.4`: `1.00×`) and unscaled residual accumulation (`Section II.4`: naive `residual` `0/3` ok vs `residual_scaled` `0.00%` / `17.36%` at `L=50`) fail when variance and memory layout are ignored.
2. **Adaptation and interpretability depend on matching the mechanism to the shift and baseline:** No single exploration schedule dominates non-stationary MDPs (`Section III.4`: `UCB` `20/20` on `wall_opens`, `adaptive_epsilon` `18/20` on `reward_swap`), just as no post-hoc explainer satisfies every trustworthiness criterion (`Section V.4`: baseline flips, background-masked sanity drop, and Grad-CAM's blind spot on `3×3` shortcuts).
3. **Strong baselines, cluster-aware intervals, and matched controls are essential to avoid false discoveries:** Matched fine-tuning controls overturned pruning's apparent regularization lead (`Section I.4`), `3×` horizon and backward-DP controls overturned "permanent" RL trapping and noisy-slip targets (`Section III.4`), non-background masking exposed hidden IG invariance (`Section V.4`), and 7-chamber LOCO bootstrap showed multi-sensor agricultural classification improvements over `DAS` alone are within noise while gram-scale regression (`+0.086`, CI `[+0.023, +0.141]`) holds (`Section VI.4`).

---

## 11. References

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity Checks for Saliency Maps. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv preprint arXiv:1503.02531*.
- Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *International Conference on Machine Learning (ICML)*, 5156–5165.
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
- Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., ... & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
- Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. *British Machine Vision Conference (BMVC)*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144.
- Righini, I., Karpe, M., & Marcelis, L. F. M. (Wageningen University & Research). *Dwarf tomato trials in a research vertical farm facility: climate, yield and crop related data*. 4TU.ResearchData. DOI: `10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1` (CC BY 4.0).
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Simonyan, K., Vedaldi, A., & Zisserman, A. (2014). Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps. *ICLR Workshop*.
- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Biomedical Image Processing and Biomedical Visualization (SPIE)*, 1905, 861–870. *(UCI Breast Cancer Wisconsin Diagnostic, ID 17).*
- Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. *International Conference on Machine Learning (ICML)*, 3319–3328.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep Reinforcement Learning with Double Q-Learning. *AAAI Conference on Artificial Intelligence*, 2094–2100.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
- Watkins, C. J., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. *arXiv preprint arXiv:1708.07747*.

---

## Appendix A: Execution Times, Hardware/Software Environment, and Submission File Map

### A.1 Hardware & Package Versions
- **System:** Apple M1 CPU (`Darwin 24.6.0 arm64`, macOS `15.6.1`, `8` logical cores, `torch.get_num_threads() = 4`, `active_device = cpu`, `cuda_available = False`)
- **Python & Seed:** `Python 3.13.4`, root `SEED = 42`
- **Verified Packages (`requirements.txt`):** `torch==2.15.0`, `torchvision==0.29.2`, `numpy==2.5.1`, `pandas==3.0.5`, `matplotlib==3.11.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `pillow==13.0.0`, `captum==0.9.0`, `shap==0.54.1`, `lime==0.2.0.1` *(fresh-venv check installed `numpy==2.5.5`, `pandas==3.1.2`)*

### A.2 Measured Run Times by Section & Mode
*(Note: Alongside main stored runs, a clean-cache fresh-venv `verify_all.py` run executed all 6 unit-test suites and `--quick` runs: **12/12 PASSED in 706.70 s total**, downloading Fashion-MNIST and 4TU Tomato automatically.)*
- **Section I.4 (`section1_compression`):** Unit tests (`5`): `0.13s` (`2.24s` fresh venv); `--quick`: `17.51s` (`191.17s` cold w/ Fashion-MNIST download, `188.12s` internal); `--medium`: `1055.59s`; `--controls-only`: `164.20s`; `--followup`: `433.27s`; `--full`: ~25–35 min est. *(not run)*.
- **Section II.4 (`section2_residual`):** Unit tests (`6`): `0.08s` (`0.96s` fresh venv); `--quick`: `92.41s` cold w/ Fashion-MNIST download (`89.53s` internal); `--medium`: `302.81s` reported (`265.59s` CSV sum); `--full`: ~20–30 min est. *(not run)*.
- **Section III.4 (`section3_rl`):** Unit tests (`7`): `0.68s` (`1.60s` fresh venv); `--quick`: `230.69s` verified (`229.30s` internal; `249.95s` earlier); `--medium`: `1242.48s`; `controls.py`: `3752.60s`; `controls_phase2.py`: `2434.71s`; `--demo`: ~5s est.; `--full`: ~45–60 min est. *(not run)*.
- **Section IV.4 (`section4_attention`):** Unit tests (`8`): `0.04s` (`0.92s` fresh venv); `--quick`: `35.65s` verified (`34.26s` internal); **`--full` (active `results/`)**: ~101s inferred from `results/` mtimes.
- **Section V.4 (`section5_explainability`):** Unit tests (`5`): `0.11s` (`2.86s` fresh venv); `--quick`: `38.06s` warm (`102.11s` cold w/ Fashion-MNIST download); `--medium`: `1221.88s`; `--medium --controls-only`: `290.80s`; `--full`: ~35–45 min est. *(not run)*.
- **Section VI.4 (`section6_agriculture`):** Unit tests (`6`): `0.91s` (`5.50s` cold w/ 4TU `.7z` download & extract); `--quick`: `40.57s` verified (`38.4s` internal); `--medium`: `105.81s`; `--controls`: `136.08s`; `--loco-sweeps`: `123.56s`; `--demo`: ~3–5s est.; `--full`: ~4–7 min est. *(not run)*.

### A.3 Submission Package File Map (`NPS_Assignment/`)
- **Top-Level Files:** `README.md`, `requirements.txt`, `verify_all.py`, `verification_log.txt`, `VIVA_CHEATSHEET.md`, `LICENSES_AND_DATA.md`
- **`report/`:** `NPS_Term_Assignment.md`, `NPS_Term_Assignment.pdf`
- **`section1_compression/`:** `main.py`, `models.py`, `compression.py`, `measure.py`, `experiments.py`, `plots.py`, `test_compression.py`, `README.md`, `requirements.txt`, `report_section1.md`, `results/` (`18` files)
- **`section2_residual/`:** `main.py`, `models.py`, `gradient_tools.py`, `experiments.py`, `plots.py`, `test_residual.py`, `README.md`, `requirements.txt`, `report_section2.md`, `results/` (`21` files)
- **`section3_rl/`:** `main.py`, `env.py`, `agents.py`, `metrics.py`, `experiments.py`, `controls.py`, `controls_phase2.py`, `plots.py`, `test_rl.py`, `README.md`, `requirements.txt`, `report_section3.md`, `results/` (`31` files)
- **`section4_attention/`:** `main.py`, `attention.py`, `benchmark.py`, `analysis.py`, `test_attention.py`, `README.md`, `requirements.txt`, `report_section4.md`, `results/` (`14` files)
- **`section5_explainability/`:** `main.py`, `models.py`, `explainers.py`, `metrics.py`, `experiments.py`, `plots.py`, `test_explainability.py`, `README.md`, `requirements.txt`, `report_section5.md`, `results/` (`27` files)
- **`section6_agriculture/`:** `main.py`, `data.py`, `models.py`, `missingness.py`, `metrics.py`, `decision_support.py`, `experiments.py`, `controls.py`, `loco_sweeps.py`, `plots.py`, `test_agri.py`, `README.md`, `requirements.txt`, `report_section6.md`, `results/` (`74` files)
