# Section 1: Can a Smaller Neural Network Learn as Effectively as a Larger Network?

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section1_compression/` (Run mode: `--medium` + `--controls-only` + `--followup`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

## 1. Mathematical Formulation & Derivations

### 1.1 Parameter Count, Compression Ratio & Memory

For an $L$-layer dense MLP with input dimension $n_{\text{in}}^{(1)}$, hidden widths $\{n_{\text{out}}^{(l)}\}$, and bias on every linear layer, total scalar parameters are:

$$P = \sum_{l=1}^{L} \big(n_{\text{in}}^{(l)} n_{\text{out}}^{(l)} + n_{\text{out}}^{(l)}\big), \qquad \mathrm{CR} = \frac{P_{\text{teacher}}}{P_{\text{student}}}.$$

In `float32` (`4` bytes/parameter), raw parameter memory is $4 P$ bytes, while analytical single-sample Multiply-Accumulates are $\mathrm{MACs} = \sum_{l=1}^L n_{\text{in}}^{(l)} n_{\text{out}}^{(l)}$ ($\approx 2\,\mathrm{MACs}$ FLOPs).

### 1.2 Temperature-Scaled Softmax & Distillation Loss

Given student logits $z_s \in \mathbb{R}^C$ and frozen teacher logits $z_t \in \mathbb{R}^C$, softmax with temperature $T > 0$ produces softened class probabilities:

$$p_{s,i}^T = \frac{\exp(z_{s,i} / T)}{\sum_{j=1}^C \exp(z_{s,j} / T)}, \qquad p_{t,i}^T = \frac{\exp(z_{t,i} / T)}{\sum_{j=1}^C \exp(z_{t,j} / T)}.$$

The Hinton et al. (2015) Knowledge Distillation objective combines hard-label cross-entropy ($T=1$) with temperature-scaled Kullback–Leibler divergence:

$$\mathcal{L}_{\text{KD}} = \alpha\,\mathrm{CE}(y, p_s) + (1 - \alpha)\,T^2\,\mathrm{KL}(p_t^T \,\|\, p_s^T), \qquad \mathrm{KL}(p_t^T \,\|\, p_s^T) = \sum_{i=1}^C p_{t,i}^T \log\frac{p_{t,i}^T}{p_{s,i}^T}.$$

At $T = 1$ and $\alpha = 1$, $(1 - \alpha) = 0$ so $\mathcal{L}_{\text{KD}} = \mathrm{CE}(y, p_s)$ identically.

### 1.3 Gradient Derivation & Why the KL Term Is Multiplied by $T^2$

Differentiating the unscaled KL term $\mathrm{KL}(p_t^T \,\|\, p_s^T) = \text{const} - \sum_{j=1}^C p_{t,j}^T \log p_{s,j}^T$ with respect to student logit $z_{s,i}$:

$$\frac{\partial\,\mathrm{KL}(p_t^T \,\|\, p_s^T)}{\partial z_{s,i}} = -\sum_{j=1}^C p_{t,j}^T \frac{\partial \log p_{s,j}^T}{\partial z_{s,i}}.$$

Using $\log p_{s,j}^T = \frac{z_{s,j}}{T} - \log \sum_m \exp(z_{s,m}/T)$, we have $\frac{\partial \log p_{s,j}^T}{\partial z_{s,i}} = \frac{1}{T}(\delta_{ij} - p_{s,i}^T)$. Substituting and using $\sum_{j=1}^C p_{t,j}^T = 1$:

$$\frac{\partial\,\mathrm{KL}(p_t^T \,\|\, p_s^T)}{\partial z_{s,i}} = -\frac{1}{T}\left(p_{t,i}^T - p_{s,i}^T \sum_{j=1}^C p_{t,j}^T\right) = \frac{1}{T}\big(p_{s,i}^T - p_{t,i}^T\big).$$

For large temperature $T$ (and zero-meaned logits $\sum_j z_j = 0$), expanding $e^{z_i/T} \approx 1 + z_i / T$ gives:

$$p_{s,i}^T \approx \frac{1 + z_{s,i}/T}{C} \implies \frac{1}{T}\big(p_{s,i}^T - p_{t,i}^T\big) \approx \frac{z_{s,i} - z_{t,i}}{C T^2}.$$

Thus the unscaled KL gradient shrinks by **$1 / T^2$** relative to the hard-label cross-entropy gradient $(p_{s,i} - y_i)$. Multiplying the KL term by **$T^2$** cancels this $1/T^2$ attenuation and keeps soft-target and hard-target gradient magnitudes balanced across temperatures.

---

## 2. Experimental Setup & Datasets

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
5. **Memory & Latency Protocol (`measure.py`, `latency_single_session.csv`):** We do **not** use `tracemalloc` for tensor memory (it misses C++ ATen buffers); instead we report `param_bytes`, `act_bytes_b256`, and `profiler_bytes_b256` (`torch.profiler`). Notice that across separate runs, identical `100%`-width dense teachers drifted from `1.9914 ms` (`--medium` sweep) to `1.4622 ms` (`--controls-only`) to `1.2481 ms` (`--followup` single-session). To eliminate cross-session drift, **`latency_single_session.csv` re-measures all `24` models (`teacher`, `teacher_finetuned`, `teacher_long`, `scratch`, `pruned_l2_ft`, `distilled`, `pruned_distilled` at all widths, plus `unstructured_ft` at `50%–99%`) in ONE Python process**, interleaved in randomized order across **`5` rounds** (`warmup = 5`, `repeats = 25` per round). We report both IQRs and round-to-round spreads (`max - min` across the 5 rounds). Because `B=1` timings (`0.0337–0.0798 ms`) fall below `0.1 ms` near timer granularity, all speedup comparisons use **`B=256` single-session medians relative to `teacher_finetuned` (`1.2481 ms`, spread `0.1568 ms`)**, and differences smaller than the round-to-round spread are never claimed as speedups.

---

## 3. Results

### 3.1 Main Compression, Teacher Controls & Quality (`results/compression_main.csv`, 3 Seeds `mean ± std`)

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

### 3.2 Single-Session Interleaved Latency Benchmark (`results/latency_single_session_summary.csv`, 5 Randomized Rounds)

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

### 3.3 Smallest Models Within 1% and 2% of Teacher (Validation-Selected, `results/smallest_within_threshold.csv`)

We select the smallest candidate on **validation accuracy** (`val_accuracy`), then report its **test accuracy** and **single-session `B=256` speedup vs `teacher_finetuned`**:

| Reference Teacher (Val / Test) | Threshold (on Val) | Chosen Model | Val Acc (% ± std) | Test Acc (% ± std) | Params (CR) | Size (MB) | Single-Sess B=256 (ms, Spread) | B=256 Speedup vs `teacher_finetuned` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher` (`90.17%` / `88.62%`) | Within 1% | `scratch` (`w = 10%`) | 89.21 ± 0.25 | **87.80 ± 0.51** | 86,945 (16.82×) | 0.3349 | 0.1367 (0.0253) | **9.13×** |
| `teacher` (`90.17%` / `88.62%`) | Within 2% | `scratch` (`w = 5%`) | 88.69 ± 0.16 | **87.22 ± 0.38** | 41,878 (34.92×) | 0.1629 | 0.0809 (0.0310) | **15.43×** |
| `strongest_teacher`: `teacher_finetuned` (`90.98%` / `89.57%`) | Within 1% | `pruned_l2_ft` (`w = 25%`) | 90.45 ± 0.14 | **89.32 ± 0.04** | 242,762 (6.02×) | 0.9290 | 0.2622 (0.0382) | **4.76×** |
| `strongest_teacher`: `teacher_finetuned` (`90.98%` / `89.57%`) | Within 2% | `scratch` (`w = 10%`) | 89.21 ± 0.25 | **87.80 ± 0.51** | 86,945 (16.82×) | 0.3349 | 0.1367 (0.0253) | **9.13×** |

![Accuracy vs parameters Pareto curve](results/plot_accuracy_vs_params.png)
*Figure 1: Test accuracy (`mean ± std`) vs total parameters with `teacher_finetuned` (`89.57%`, red star and `-1% / -2%` reference lines) alongside the original `12`-epoch `teacher` (`88.62%`, hollow star).*

![Latency vs parameters](results/plot_latency_vs_params.png)
*Figure 2: Single-session interleaved latency (`5` rounds, `mean ± std` across rounds) vs parameters with `teacher_finetuned` reference line (`0.080 ms` at `B=1`, `1.248 ms` at `B=256`). All `B=1` values lie below the `0.1 ms` timer-granularity floor.*

![Accuracy vs serialized size](results/plot_accuracy_vs_size_mb.png)
*Figure 3: Test accuracy vs serialized `state_dict` size (`5.5822 MB` teacher down to `0.1629 MB` at `5%`).*

![Learning curves](results/plot_learning_curves.png)
*Figure 4: Validation accuracy (left) and training loss (right) curves for seed `42` (`12`-epoch sweep).*

### 3.4 Unstructured Magnitude Sparsity (`results/unstructured_sparsity.csv` + Single-Session Latency)

Accuracy (`mean ± std`, 3 seeds) comes from `unstructured_sparsity.csv`; single-session dense latencies (`5` rounds) come from `latency_single_session_summary.csv`:

| Target Sparsity | Actual Sparsity | Non-Zero Params | Size (MB) | Zero-Shot Acc (% ± std) | Masked-FT Acc (% ± std) | Sess B=1 Med (ms, Spread) | Sess B=256 Med (ms, Spread) | Speedup vs `teacher_finetuned` |
| :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% (`teacher_finetuned`) | 0.00% | 1,462,538 | 5.5822 | 88.62 ± 0.18 | 89.57 ± 0.07 | 0.0798 (0.0005) | 1.2481 (0.1568) | 1.00× (ref) |
| 50% | 49.94% | 732,170 | 5.5822 | 88.34 ± 0.25 | 89.81 ± 0.26 | 0.0761 (0.0023) | 1.2278 (0.0884) | 1.02× *(within spread)* |
| 70% | 69.91% | 440,023 | 5.5822 | 87.40 ± 0.76 | 89.88 ± 0.30 | 0.0765 (0.0015) | 1.2647 (0.1084) | 0.99× *(within spread)* |
| 90% | 89.89% | 147,876 | 5.5822 | 69.65 ± 4.01 | 89.60 ± 0.02 | 0.0743 (0.0005) | 1.2298 (0.0749) | 1.01× *(within spread)* |
| 95% | 94.88% | 74,839 | 5.5822 | 50.42 ± 6.74 | 88.52 ± 0.19 | 0.0755 (0.0004) | 1.2254 (0.0839) | 1.02× *(within spread)* |
| 99% | 98.88% | 16,409 | 5.5822 | 16.72 ± 1.00 | 83.47 ± 0.15 | 0.0748 (0.0003) | 1.2435 (0.1748) | 1.00× *(within spread)* |

*(All `unstructured_ft` latencies at `B=256`, `1.2254–1.2647 ms`, sit squarely within the `0.1568 ms` round-to-round spread of `teacher_finetuned`. Accuracy-wise, `50%` (`89.81 ± 0.26%`), `70%` (`89.88 ± 0.30%`), and `90%` (`89.60 ± 0.02%`) are **within noise** of `teacher_finetuned` (`89.57 ± 0.07%`).)*

![Unstructured sparsity vs accuracy and latency](results/plot_sparsity_acc_latency.png)
*Figure 5: Unstructured magnitude pruning retains accuracy up to `95%` sparsity (`88.52 ± 0.19%`) after masked fine-tuning while zero-shot pruning collapses above `70%`. Right: single-session dense CPU latency stays flat along the `teacher_finetuned` `B=256` reference line (`1.248 ms`) up to `98.88%` sparsity.*

### 3.5 Parameter Studies, Ablations & 5%-Width Hypothesis Tests (`results/kd_param_study.csv`, `results/ablations.csv`, 3 Seeds)

- **KD Grid at `w=25%`:** Accuracy spans `87.90 ± 0.09%` (`T=8, alpha=0.1`) to `88.83 ± 0.23%` (`T=4, alpha=0.9`); fine-tuning `pruned_l2_ft (25%)` from `1 -> 3 -> 6 -> 10` epochs rises from `88.54 ± 0.09% -> 88.87 ± 0.36% -> 89.12 ± 0.16% -> 89.22 ± 0.27%`.
- **Pairwise Ablation Rankings (`ablations.csv`, checking `mean ± std` interval overlap):**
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

![KD heatmap and fine-tuning epochs](results/plot_kd_heatmap.png)
*Figure 6: Left: `(T, alpha)` accuracy heatmap on `25%` student (`T=4, alpha=0.9` peaks at `88.83 ± 0.23%`). Right: Accuracy vs fine-tuning epochs after L2 pruning (`25%`).*

![Ablation bar chart](results/plot_ablations.png)
*Figure 7: Compression and distillation ablations (`mean ± std` across 3 seeds) at `25%` and `10%` student widths.*

### 3.6 Generalization Under Unseen Corruptions (`results/generalization.csv`, 3 Seeds `mean ± std`)

| Model (Width) | Clean (%) | Noise 0.10 (%) | Noise 0.25 (%) | Noise 0.40 (%) | Rot ±15° (%) | Rot ±30° (%) | Bright/Contrast (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher_finetuned` (100%) | **89.57 ± 0.07** | **88.71 ± 0.08** | 83.85 ± 0.09 | 74.38 ± 0.93 | 74.31 ± 0.67 | 54.95 ± 0.96 | **88.87 ± 0.34** |
| `teacher` (100%, 12 ep) | 88.62 ± 0.18 | 87.83 ± 0.03 | 83.64 ± 0.34 | 75.23 ± 1.76 | 74.70 ± 0.71 | 55.03 ± 1.27 | 87.99 ± 0.18 |
| `pruned_l2_ft` (50%) | 89.52 ± 0.25 | 88.48 ± 0.35 | 83.56 ± 0.43 | 73.74 ± 0.22 | 74.66 ± 0.54 | 55.41 ± 0.30 | 88.76 ± 0.39 |
| `scratch` (25%) | 88.52 ± 0.38 | 87.65 ± 0.39 | 82.97 ± 0.47 | 73.90 ± 1.51 | 74.25 ± 0.60 | 55.77 ± 0.44 | 88.12 ± 0.50 |
| `pruned_l2_ft` (25%) | 89.32 ± 0.04 | 88.38 ± 0.08 | 83.30 ± 0.18 | 73.15 ± 0.90 | 74.59 ± 0.22 | 54.71 ± 0.18 | **88.89 ± 0.10** |
| `distilled` (25%) | 88.64 ± 0.33 | 87.72 ± 0.20 | 82.55 ± 0.29 | 73.47 ± 1.33 | 73.98 ± 1.24 | 54.05 ± 1.31 | 88.10 ± 0.19 |
| `pruned_l2_ft` (10%) | 87.82 ± 0.20 | 87.16 ± 0.18 | 83.16 ± 0.23 | 75.82 ± 0.86 | 75.18 ± 1.03 | **56.90 ± 0.71** | 87.34 ± 0.29 |

Comparing pruned models directly against **`teacher_finetuned`**:
- `pruned_l2_ft (50%)` is **within noise** of `teacher_finetuned` on **every single shift** (`clean` `89.52 ± 0.25%` vs `89.57 ± 0.07%`; `noise_0.10` `88.48 ± 0.35%` vs `88.71 ± 0.08%`; `noise_0.25` `83.56 ± 0.43%` vs `83.85 ± 0.09%`; `noise_0.40` `73.74 ± 0.22%` vs `74.38 ± 0.93%`; `rot_15` `74.66 ± 0.54%` vs `74.31 ± 0.67%`; `rot_30` `55.41 ± 0.30%` vs `54.95 ± 0.96%`; `bright_contrast` `88.76 ± 0.39%` vs `88.87 ± 0.34%`).
- `pruned_l2_ft (25%)` matches `teacher_finetuned` **within noise** on `noise_0.40`, `rot_15`, `rot_30`, and `bright_contrast` (`88.89 ± 0.10%` vs `88.87 ± 0.34%`), and trails slightly (non-overlapping) on `clean` (`-0.25%`), `noise_0.10` (`-0.33%`), and `noise_0.25` (`-0.55%`). Its earlier apparent lead over the `12`-epoch `teacher` on `clean`, `noise_0.10`, and `bright_contrast` disappears against `teacher_finetuned`.
- `pruned_l2_ft (10%)` matches `teacher_finetuned` **within noise** on `noise_0.40` (`75.82 ± 0.86%` vs `74.38 ± 0.93%`) and `rot_15` (`75.18 ± 1.03%` vs `74.31 ± 0.67%`), and sits slightly above on `rot_30` (`56.90 ± 0.71%` vs `54.95 ± 0.96%`, both near ~`55–57%`).

![Generalization under shifts](results/plot_generalization.png)
*Figure 8: Robustness under Gaussian noise (left) and rotation / brightness-contrast shifts (right), now including `teacher_finetuned` alongside the `12`-epoch `teacher` and `25%` students.*

---

## 4. Critical Analysis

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

### Limitations

1. **Cross-session CPU timing drift:** Measured `B=256` latency of the identical dense teacher drifted across separate invocations (`1.9914 ms` in `--medium`, `1.4622 ms` in `--controls-only`, `1.2481 ms` in `--followup`) due to CPU thermal/background load variance, and `B=1` timings (`< 0.1 ms`) sit near timer granularity. Interleaving models in a single session controlled within-session drift (`spread 0.0006–0.1748 ms` across 5 rounds).
2. **Scope:** Single dataset (Fashion-MNIST), dense MLPs only (all drop to `~55–57%` under `±30°` rotation), CPU only, and `--medium` `12`-epoch student training (`teacher_long` tested `20` epochs only at `100%` width; `5%` FT tested `20` epochs at `5%`).

---

## 5. Conclusion

**Can a smaller neural network learn as effectively as a larger network?**  
**Yes — up to `2×` compression (`50%` width) it matches our strongest fine-tuned teacher within noise across both clean accuracy and unseen corruptions, and at `6×–17×` compression it stays within `1%–2%` validation accuracy with `4.8×–9.1×` measured batched CPU speedups.** Across 3 seeds on Fashion-MNIST, `teacher_finetuned` (`89.57 ± 0.07%` test, `90.98 ± 0.19%` val) shows that the earlier lead of `pruned_l2_ft` over the `12`-epoch `teacher` (`88.62 ± 0.18%`) was a fine-tuning-schedule confound. Against `teacher_finetuned`, `pruned_l2_ft (50%)` (`567,434` params, `2.1676 MB`, `2.81×` faster at `B=256`) matches **within noise** at **`89.52 ± 0.25%`**, `pruned_l2_ft (25%)` (`242,762` params, `6.02×` smaller, `0.9290 MB`, `4.76×` faster) stays **within `1%` validation accuracy** at **`89.32 ± 0.04%`**, and `scratch (10%)` (`86,945` params, `16.82×` smaller, `0.3349 MB`, `9.13×` faster) stays **within `2%` validation accuracy** at **`87.80 ± 0.51%`**. Meanwhile, unstructured sparsity up to `98.88%` delivers zero single-session dense speedup (`1.00×`, within `0.1568 ms` spread), and Knowledge Distillation never beats scratch training within `mean ± std` at any width or `(T, alpha)` setting tested.
