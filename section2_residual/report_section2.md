# Section 2: Investigating Residual Connections and Their Effect on Deep Network Performance

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section2_residual/` (Run mode: `--medium`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

## 1. Mathematical Formulation & Gradient Propagation Derivation

### 1.1 Plain Feedforward vs. Residual Variants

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

### 1.2 Backpropagation Gradient Derivation

Applying the chain rule from $h_L$ back to any intermediate state $h_l$ ($0 \le l < L$):

- **Plain Network:**
  $$\frac{\partial L}{\partial h_l} = \frac{\partial L}{\partial h_L} \prod_{k=l}^{L-1} J_k = \frac{\partial L}{\partial h_L}\, J_{L-1} J_{L-2} \cdots J_l, \qquad \left\|\frac{\partial L}{\partial h_l}\right\| \le \left\|\frac{\partial L}{\partial h_L}\right\| \prod_{k=l}^{L-1} \|J_k\|.$$
  If $\|J_k\| < 1$, the bound shrinks exponentially (**vanishing gradients**); if $\|J_k\| > 1$, it can grow exponentially (**exploding gradients**).

- **Residual Network:**
  Differentiating $h_{k+1} = h_k + \alpha F_k(h_k)$ gives Jacobian $I + \alpha \frac{\partial F_k}{\partial h_k}$:
  $$\frac{\partial L}{\partial h_l} = \frac{\partial L}{\partial h_L} \prod_{k=l}^{L-1} \left(I + \alpha \frac{\partial F_k}{\partial h_k}\right) = \frac{\partial L}{\partial h_L}\left(I + \alpha\sum_{k=l}^{L-1}\frac{\partial F_k}{\partial h_k} + \dots\right).$$
  The additive identity path $I$ lets gradient flow directly from $h_L$ to $h_l$.

### 1.3 Forward/Backward Variance Growth & Stabilization ($\alpha = 1/\sqrt{L}$, Zero-Init, BN)

Under He ReLU initialization without BN, $W_{l,1}$ and $W_{l,2}$ each have variance $2/d$; because $W_{l,2}$ has no ReLU after it, $\mathrm{Var}(F_l(h_l)) \approx 2\,\mathrm{Var}(h_l)$. Assuming approximate independence between $h_l$ and $F_l(h_l)$:

$$\mathrm{Var}(h_{l+1}) \approx (1 + 2\alpha^2)\,\mathrm{Var}(h_l) \implies \mathrm{Var}(h_L) \approx (1 + 2\alpha^2)^L\,\mathrm{Var}(h_0).$$

- In naive residual ($\alpha = 1.0$, He init, no normalization), variance grows by approximately $(1 + 2\alpha^2) = 3$ per block ($3^{50} \approx 7.18 \times 10^{23}$), causing divergence (`diverged_nan`).
- When $\alpha = 1/\sqrt{L}$ (`residual_scaled`), $(1 + 2/L)^L \to e^2 \approx 7.39$, bounding variance by a depth-independent constant.
- When $W_{l,2} = 0$ (`residual_zeroinit`), $\mathrm{Var}(h_{l+1}) = \mathrm{Var}(h_l)$ and $\|\nabla_{h_0} L\| / \|\nabla_{h_L} L\| = 1.0$ exactly at initialization (though weights can still grow unstably later in training without BN).

---

## 2. Experimental Setup & Datasets

1. **Synthetic Two-Spirals (`make_two_spirals`):** `n_samples = 2400` (`--medium`), noise `0.20`, stratified 70%/30% split (`1680` train / `720` test), standardized with `StandardScaler` fit on train only.
2. **Real Fashion-MNIST (`load_fashion_mnist_subset`):** Zalando Research Fashion-MNIST (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`) via `torchvision`, normalized by `(pixel/255 - 0.2860) / 0.3530` and flattened to 784 features (`5,000` train / `1,500` test in `--medium`).
3. **Hardware, Mode & Runtime (`results/hardware_info.json`):** Mode **`medium`**, Darwin `24.6.0` (`arm64`), Apple M1 CPU (8 logical cores, `torch_num_threads = 4`), `cuda_available = False`, Python `3.13.4`, PyTorch `2.15.0`, base `SEED = 42`. All 6 unit tests in `test_residual.py` passed (`0.074s`), and `python3 -u main.py --medium` completed all `256` training runs in **`302.81s` (`5m 03s`)**.
4. **`--medium` Protocol:** Depths **$L \in \{5, 10, 20, 50\}$** across **3 seeds (`42, 43, 44`)**, reporting `mean ± std`; `width = 64`, SGD with momentum `0.9`, `lr = 0.02`, ReLU, He initialization (`35` epochs / batch `128` on Two-Spirals, target loss `0.25`; `12` epochs / batch `256` on Fashion-MNIST, target loss `0.60`). Depth $L = 100$ was skipped due to compute budget.
5. **Diagnostic Thresholds (`gradient_tools.py`):** $R = \|\nabla_{h_0} L\|_2 / (\|\nabla_{h_L} L\|_2 + 10^{-12})$; flagged `vanishing` if $R < 10^{-3}$ or $\|\nabla_{h_0} L\|_2 < 10^{-7}$, `exploding` if $R > 10^3$, $\max_l \|\nabla_{h_l} L\|_2 > 10^4$, or non-finite values occur. Dead ReLU fraction measures the percentage of ReLU units whose output is $\le 0$ for *every* sample in the 128-sample probe batch.

---

## 3. Results

### 3.1 Depth Sweep Across All 6 Variants (3 Seeds, `mean ± std`)

#### Two-Spirals (`results/depth_sweep_spirals.csv`)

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
| 20 | `residual_zeroinit` | 166,722 | 0.0002 (1/3) | 33.33 ± 28.87 | 33.33 ± 28.87 | +0.00 | `1.00e+00` | 11.7 | 0.893 | 1/3 |
| 20 | `residual_scaled` | 166,722 | 0.0003 | 0.00 ± 0.00 | **0.00 ± 0.00** | +0.00 | `2.47e+00` | 15.7 | 1.384 | 3/3 |
| 20 | `plain+BN` | 86,210 | 0.0170 | 0.08 ± 0.07 | 0.09 ± 0.16 | +0.01 | `1.10e+02` | 4.7 | 2.351 | 3/3 |
| 20 | `residual+BN` | 169,410 | 0.1359 | 5.26 ± 8.59 | 4.95 ± 8.22 | -0.30 | `3.12e+01` | 4.7 | 3.016 | 3/3 |
| 50 | `plain` | 208,322 | 0.6926 | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `8.55e-01` | — | 1.641 | 3/3 |
| 50 | `residual` | 416,322 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `8.43e+11` | — | 0.007 | 0/3 |
| 50 | `residual_zeroinit` | 416,322 | NaN | 50.00 ± 0.00 | 50.00 ± 0.00 | +0.00 | `1.00e+00` | — | 0.031 | 0/3 |
| 50 | `residual_scaled` | 416,322 | 0.0003 | 0.00 ± 0.00 | **0.00 ± 0.00** | +0.00 | `2.75e+00` | 15.0 | 3.186 | 3/3 |
| 50 | `plain+BN` | 214,850 | 0.5279 | 28.55 ± 8.67 | 29.12 ± 10.39 | +0.57 | `3.82e+04` | — | 5.459 | 3/3 |
| 50 | `residual+BN` | 422,850 | 0.1299 | 5.95 ± 4.57 | **5.00 ± 4.09** | -0.95 | `6.02e+01` | 22.3 | 7.226 | 3/3 |

#### Fashion-MNIST (`results/depth_sweep_fmnist.csv`)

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

![All 6 variants test error vs depth](results/plot_all_variants_error_vs_depth.png)
*Figure 1: Test error (`mean ± std` over 3 seeds) vs depth $L \in \{5, 10, 20, 50\}$ for all 6 variants. At $L=50$, naive `residual` ($\alpha=1.0$, He init, no normalization) and `residual_zeroinit` both diverged (`diverged_nan`, chance level `50.0%` Spirals / `90.0%` Fashion-MNIST), `plain` collapsed (`50.0%` / `82.3%`), and `plain+BN` degraded (`29.1%` / `71.5%`), whereas `residual_scaled` (`0.00 ± 0.00%` / `17.36 ± 0.57%`) and `residual+BN` (`5.00 ± 4.09%` / `18.20 ± 1.51%`) remained trainable.*

![Layer-wise initialization gradients](results/plot_init_gradients.png)
*Figure 2: Layer-wise activation gradient norms $\|\nabla_{h_l} L\|_2$ at initialization ($L \in \{5, 10, 20, 50\}$). At $L=50$, naive `residual` reaches `5.28e10` and `plain+BN` reaches `3.33e3` at $l=0$, while `residual_zeroinit` (`R = 1.00`) and `residual_scaled` (`R = 2.75`) remain bounded.*

![Training loss convergence curves](results/plot_train_loss_curves.png)
*Figure 3: Training cross-entropy loss curves (seed `42`, Two-Spirals). At $L=20$, `residual_zeroinit` reaches `0.0642` at epoch 15 before spiking to `6.24` at epoch 16 and diverging (`NaN`) at epoch 17; at $L=50$, `plain+BN` spikes to `3.17e6` on epoch 1 before settling at `0.53`.*

![Train and test error vs depth grid](results/plot_error_vs_depth.png)
*Figure 4: Final train error (left) and test error (right) vs depth (`mean ± std` over 3 seeds) on Two-Spirals and Fashion-MNIST.*

![Gradient ratio vs depth](results/plot_grad_ratio_vs_depth.png)
*Figure 5: Median initialization gradient ratio $R = \|g_{\text{first}}\| / \|g_{\text{last}}\|$ vs depth. Both naive `residual` (`8.43e11` / `9.48e11`) and `plain+BN` (`3.82e4` / `1.52e4`) exceed the `1e3` exploding threshold at $L=50$, whereas `residual_scaled` stays at $R = 2.41–2.75$.*

![Decision boundaries on Two-Spirals](results/plot_decision_boundaries.png)
*Figure 6: Decision boundaries (seed `42`) for `Plain (no BN)`, naive `Residual (no BN, alpha=1.0)`, and `Residual + BN` at $L=5$ (top) and $L=50$ (bottom). At $L=50$, `Plain` collapses, naive `Residual` diverged (`diverged_nan`), and `Residual + BN` learns the spiral boundary.*

### 3.2 Residual Branch Usage Analysis ($\|F(h)\| / \|h\|$, `results/alpha_usage.csv`)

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

### 3.3 Dead-ReLU Diagnostics (`results/dead_relu_diagnostics.csv`, $L=20$, single seed `42`)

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

### 3.4 Extra `residual_zeroinit` Check (`lr = 0.01`), Ablations & Generalization

- **`residual_zeroinit` at $L=20$ (`lr = 0.01` vs `lr = 0.02`) and $L=50$:**  
  At `lr = 0.02`, `residual_zeroinit` at $L=20$ on Two-Spirals diverged on `2/3` seeds (`33.33 ± 28.87%`), and at $L=50$ it failed on **`0/3` seeds (`diverged_nan`, chance level)** on both Two-Spirals (`50.00%`) and Fashion-MNIST (`90.00%`). In `failure_cases.csv`, lowering the learning rate to **`lr = 0.01`** at $L=20$ on Two-Spirals produced `status = ok` on **`3/3` seeds (`42, 43, 44`) with `0.00 ± 0.00%` test error** (`train_error = 0.06%, 0.00%, 0.00%`, converging in `10–11` epochs, `final ||F||/||h|| = 0.243–0.289`). **Important scope:** the `lr = 0.01` fix was tested **only at $L = 20$** on Two-Spirals; we make no claim that `lr = 0.01` fixes $L = 50$.
- **Ablations at $L=20$ (`ablations.csv`, 3 seeds):** `Plain + BN` (`0.09 ± 0.16%`) vs `Residual + BN` (`4.95 ± 8.22%`) are **within noise**; `Plain + Xavier` (`39.31 ± 10.49%`), `Plain + He` (`45.74 ± 7.38%`), and `Plain + Tanh` (`38.98 ± 2.60%`) are all **within noise**; `Residual + Tanh` (`16.71 ± 28.83%`: seed `42` stuck at `50.00%`, `loss = 24.99`, `status = ok`; seeds `43, 44` at `0.00%, 0.14%`) also overlaps `Plain + Tanh` (**within noise**). Naive `Residual + Xavier` and `Residual + He` (`alpha=1.0`, no BN) diverged on `0/3` seeds (`50.00%`, `diverged_nan`).
- **Generalization (`generalization.csv`, $L=20$):** Under unseen test Gaussian noise ($\sigma = 0.0, 0.15, 0.30, 0.60, 1.00$), `plain+BN` (`0.09 ± 0.16%`, `7.64 ± 1.08%`, `26.34 ± 1.21%`, `39.40 ± 1.13%`, `43.06 ± 4.68%`) and `residual+BN` (`4.95 ± 8.22%`, `11.16 ± 6.83%`, `28.94 ± 1.76%`, `40.32 ± 3.99%`, `43.15 ± 2.23%`) have overlapping `mean ± std` intervals at every $\sigma$ (**within noise**). Across reduced training fractions (`10%, 25%, 50%, 100%`, single seed `42`), `residual+BN` got `6.94%, 0.97%, 0.00%, 14.44%` vs `plain` (`41.39%, 24.86%, 15.28%, 50.00%`).
- **Other Failure Cases (`failure_cases.csv`, single seed `42`):** `shallow_L3_plain` (`0.00%`) matches `shallow_L3_residual` (`0.00%`); `bad_alpha_2.0_L20` (`init_ratio = 5.56e9`, `diverged_nan`); `zero_alpha_0.0_L20` (`36.81%`); `lr = 0.50` diverges (`diverged_nan`) for `plain`, naive `residual`, and `residual+BN`.

![Ablations and alpha sweep](results/plot_ablations.png)
*Figure 7: Ablations at $L=20$ (`mean ± std` over 3 seeds, left) and $\alpha$ sweep at $L=20$ and $L=50$ without BatchNorm (right).*

![Parameter study width and learning rate](results/plot_param_study.png)
*Figure 8: Width and learning-rate sweeps at $L=20$ (single seed `42`).*

![Generalization under noise and sample size](results/plot_generalization.png)
*Figure 9: Generalization under unseen Gaussian noise (`mean ± std` over 3 seeds, left) and reduced training fraction (single seed `42`, right).*

---

## 4. Critical Analysis (Observed Results vs. Hypotheses)

1. **Depth Comparisons Respecting `mean ± std` Intervals:**  
   - At $L=5$ on Two-Spirals, all five non-diverged variants (`plain`, `residual_zeroinit`, `residual_scaled`, `plain+BN`, `residual+BN`) achieve `0.00 ± 0.00%`; on Fashion-MNIST at $L=5$, all five non-diverged variants (`16.33%–18.13%`) are **within noise** of one another, while naive `residual` ($\alpha=1.0$, He init, no normalization) diverged (chance level, `50.00%` / `90.00%`, `diverged_nan`).
   - At $L=10$ on Two-Spirals, `plain` (`9.54 ± 16.16%`) is **within noise** of the `0.00 ± 0.00%` variants; on Fashion-MNIST at $L=10$, `residual_zeroinit` (`15.91 ± 0.27%`) strictly beats `plain` (`18.31 ± 0.38%`) and `plain+BN` (`19.29 ± 1.65%`), while `residual+BN` (`16.98 ± 1.02%`) and `residual_scaled` (`17.00 ± 1.54%`) are **within noise** of `plain` and `plain+BN`.
   - At $L=20$ on Two-Spirals, `residual_scaled` (`0.00 ± 0.00%`), `plain+BN` (`0.09 ± 0.16%`), and `residual+BN` (`4.95 ± 8.22%`) are **within noise** of each other; on Fashion-MNIST at $L=20$, `residual_scaled` (`16.42 ± 2.21%`), `residual_zeroinit` (`17.33 ± 1.57%`), and `residual+BN` (`17.44 ± 0.90%`) are **within noise** among themselves and strictly outperform `plain+BN` (`25.42 ± 1.21%`), `plain` (`56.76 ± 23.25%`), and diverged naive `residual` (chance level `90.00%`).
   - At **$L=50$**, `residual_scaled` (`0.00 ± 0.00%`) strictly outperforms `residual+BN` (`5.00 ± 4.09%`) on Two-Spirals, and both are **within noise** of each other on Fashion-MNIST (`17.36 ± 0.57%` vs `18.20 ± 1.51%`), while **both strictly outperform** `plain+BN` (`29.12 ± 10.39%` Spirals, `71.51 ± 12.00%` Fashion-MNIST), `plain` (`50.00%` / `82.29 ± 7.68%`), and the diverged runs (chance level: naive `residual` `0/3` and `residual_zeroinit` `0/3`).
2. **Naive Residual Divergence vs. Stabilized Residual Variants:**  
   Naive `residual` ($\alpha = 1.0$, He init, no normalization) diverges (`0/3` seeds, `diverged_nan`) across all depths $L \in \{5, 10, 20, 50\}$ because forward/backward variance grows by approximately $(1 + 2\alpha^2) = 3$ per block (`init_ratio` grows `17.4 -> 342 -> 3.56e4 -> 8.43e11` on Spirals). Residual architectures with BatchNorm (`residual+BN`), $\alpha = 1/\sqrt{L}$ (`residual_scaled`), or $\alpha = 0.1$ do **not** diverge (`3/3` seeds `status = ok`). `residual_zeroinit` stabilizes initialization (`init_ratio = 1.00`), succeeds `3/3` at $L=5, 10$ on Spirals and $L=5, 10, 20$ on Fashion-MNIST, fails `2/3` at $L=20$ on Spirals at `lr=0.02` (`3/3` `0.00%` when `lr=0.01` is used at $L=20$), and fails `0/3` seeds at $L=50$ on both datasets (`diverged_nan`, chance level).
3. **`plain+BN` at $L=50$ (Observed vs. Hypothesis):**  
   At $L=50$, it is **observed** in the CSVs that `plain+BN` exhibits large initialization gradient ratios (`3.82e4` on Two-Spirals, `1.52e4` on Fashion-MNIST) and degraded test error (`29.12 ± 10.39%` and `71.51 ± 12.00%`). The mechanistic claim that **BatchNorm causes gradient explosion in deep plain networks** is a **Hypothesis** (consistent with the observed `init_ratio` spike, but not isolated experimentally via BN ablation of running/batch Jacobian terms).
4. **Additional Hypotheses (Not Verified in `--medium`):**  
   - **Hypothesis 1 ($L=100$):** `residual_scaled` ($\alpha=0.1$) and `residual+BN` are *hypothesized* to remain trainable at $L=100$, whereas `plain+BN` is *hypothesized* to collapse to chance level.
   - **Hypothesis 2 (`residual_zeroinit` at $L=50$):** Reducing learning rate to `lr <= 0.005` is *hypothesized* to stabilize `residual_zeroinit` at $L=50$, though this was not tested (`lr=0.01` was tested only at $L=20$).
   - **Hypothesis 3 (`gen_subsize` 100% spike on `seed=42`):** `residual+BN` jumping to `14.44%` at `100%` data on `seed=42` is *hypothesized* to reflect `lr=0.02` BN/SGD oscillation rather than overfitting (`lr=0.005` gave `0.00%` on the same seed).

### Limitations

Depth $L = 100$ was not run in `--medium` due to CPU compute budget; depth sweeps cover $L \in \{5, 10, 20, 50\}$ across 3 seeds (`42, 43, 44`), whereas several diagnostics (`dead_relu_diagnostics.csv`, `param_width`, `gen_subsize`, and most `failure_cases`) are single-seed (`seed = 42`). All networks are small 64-wide MLPs (not convolutional ResNets) executed on CPU only (Apple M1), and Fashion-MNIST is evaluated on a 5,000-sample training subset (`1,500` test samples) for `12` epochs.

---

## 5. Conclusion

**Does adding residual connections *consistently* improve trainability across 3 seeds?**  
- **Not unconditionally:** Naive residual ($\alpha = 1.0$, He init, no normalization) diverges (`0/3` seeds, chance level) at every depth $L \in \{5, 10, 20, 50\}$; `residual_zeroinit` fails `2/3` seeds at $L=20$ (`lr=0.02`, fixed to `3/3` at $L=20$ only when `lr=0.01`) and fails `0/3` seeds at $L=50$; and at $L \le 20$ on Two-Spirals, stabilized residual variants are within noise of `plain` ($L=5, 10$) or `plain+BN` ($L=5, 10, 20$).
- **Yes at depth $L=50$ when variance is controlled:** Across **3 seeds**, both **`residual_scaled`** ($\alpha = 1/\sqrt{L}$, no BN: `0.00 ± 0.00%` Spirals, `17.36 ± 0.57%` Fashion-MNIST) and **`residual+BN`** (`5.00 ± 4.09%` Spirals, `18.20 ± 1.51%` Fashion-MNIST) stay trainable and strictly outperform `plain` (`50.00%` / `82.29 ± 7.68%`) and `plain+BN` (`29.12 ± 10.39%` / `71.51 ± 12.00%`).
