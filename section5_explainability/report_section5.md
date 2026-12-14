# Section 5: Can a Neural Network Explain Its Own Predictions?

**Course:** Neural Processing & Systems (B.Tech)  
**Evaluation Framework:** `section5_explainability/` (Mode: `--medium` + `--controls-only`, `SEED = 42`, 3 seeds `42, 43, 44`, PyTorch `2.15.0`)

---

## 1. Mathematical Formulation

### 1.1 Grad-CAM (Implemented from Scratch)
For a class logit $y^c$ and a convolutional feature map $A \in \mathbb{R}^{K \times H_f \times W_f}$ (`Z = H_f \cdot W_f` spatial locations) at `target_layer`, neuron importance weights average spatial gradients across each channel $k$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{H_f} \sum_{j=1}^{W_f} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_{k=1}^K \alpha_k^c A^k\right).$$

`grad_cam` upsamples $L_{\text{Grad-CAM}}^c$ bilinearly to $(H, W)$ and normalizes per image by $\max L^c$. Vanilla saliency computes $| \partial y^c / \partial x |$ pixel-wise (`vanilla_gradient_saliency`).

### 1.2 Shapley Values & Additivity (SHAP)
For a feature subset $S \subseteq F \setminus \{i\}$, Shapley attribution quantifies marginal contribution across all coalitions:

$$\phi_i(f, x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \Big[f_{S \cup \{i\}}(x_{S \cup \{i\}}) - f_S(x_S)\Big].$$

By the **efficiency (local accuracy / additivity)** axiom, feature attributions plus the baseline expectation $E[f(X)]$ reconstruct the prediction exactly:

$$\phi_0 + \sum_{i=1}^{|F|} \phi_i(f, x) = f(x), \qquad \phi_0 = \mathbb{E}_{X_{\text{bg}}}[f(X_{\text{bg}})].$$

### 1.3 LIME Local Surrogate Objective
Given an interpretable surrogate $g \in G$ (sparse linear model) trained on perturbed binary coalition vectors $z' \in \{0, 1\}^{d'}$ mapped back to feature space around $x$, LIME minimizes locality-weighted fidelity plus complexity:

$$\xi(x) = \arg\min_{g \in G} \;\mathcal{L}(f, g, \pi_x) + \Omega(g), \qquad \pi_x(z) = \exp\!\left(-\frac{D(x, z)^2}{\sigma^2}\right).$$

### 1.4 Integrated Gradients (Path Integral)
Integrated Gradients integrates path derivatives along the straight line from a counterfactual baseline $x'$ to input $x$:

$$\mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial F\big(x' + \alpha (x - x')\big)}{\partial x_i}\,d\alpha, \qquad \sum_{i=1}^D \mathrm{IG}_i(x) = F(x) - F(x').$$

Notice the input-difference factor $(x_i - x'_i)$ forces $\mathrm{IG}_i(x) = 0$ wherever $x_i = x'_i$, regardless of network weights.

### 1.5 Faithfulness & Rank Stability Definitions
Sorting pixels descending by attribution $a_{(1)} \ge \dots \ge a_{(M)}$, let $x_{\text{del}}(f)$ replace the top fraction $f \in [0, 1]$ with counterfactual baseline $b$, and $x_{\text{ins}}(f)$ reveal top fraction $f$ of $x$ on top of $b$:

$$\mathrm{AUC}_{\text{del}} = \int_0^1 P\big(y = c \mid x_{\text{del}}(f)\big)\,df \;\; (\downarrow \text{ better}), \qquad \mathrm{AUC}_{\text{ins}} = \int_0^1 P\big(y = c \mid x_{\text{ins}}(f)\big)\,df \;\; (\uparrow \text{ better}).$$

Between two attribution vectors $(a, b)$ of length $M$, **Spearman rank correlation** converts values to **mean/average ranks for ties** $r(a), r(b)$ and takes Pearson correlation over valid entries (all $M$ pixels, or masked non-background pixels $|x_i - x'_i| > 10^{-4}$), and **Top-$k$ overlap** measures $|T_k(a) \cap T_k(b)| / k$ at $k = 0.10 M$.

---

## 2. Experimental Setup, Attribution Disclosure & Datasets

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

## 3. Experimental Results (`results/*.csv`, 3 Seeds `mean ± std`)

### 3.1 Faithfulness Across Three Removal Baselines (`results/faithfulness_summary.csv`, `N = 200`, `shap_image` `N = 40`)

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
| `SmallCNN_A` | `dataset_mean` | `shap_image` (`N=40`) | **0.1518 ± 0.0066** | 0.7000 ± 0.0128 |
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

![Deletion and insertion curves across baselines](results/plot_deletion_insertion_curves.png)
*Figure 1: Deletion (top) and Insertion (bottom) curves across `zero`, `blurred`, and `dataset_mean` baselines on `SmallCNN_A`. Changing the counterfactual baseline swaps whether `Integrated Gradients` (`zero`) or `Saliency` (`blurred`, `dataset_mean`) achieves the best AUC.*

### 3.2 Correct vs. Incorrect Predictions (`correct_vs_incorrect.csv` & `correct_vs_incorrect_normalized.csv`, `N = 200`, `zero` Baseline)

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

Without baseline normalization, `incorrect` predictions misleadingly exhibit lower raw Deletion AUC (`0.1659` vs `0.2080` for `IG` under `zero`), merely because misclassified images start at lower predicted confidence (`random` Del drops `0.4969 -> 0.3754`). **Normalizing each method by the `random` baseline on the exact same images (`Δ = method − random`) removes this confidence artifact:** `integrated_gradients` (`zero` baseline, partly circular) achieves a **strictly larger Insertion gain on `correct` predictions (`+0.3043 ± 0.0174` vs `+0.2187 ± 0.0304` on `incorrect`)** and larger mean Deletion gain (`-0.2889 ± 0.0295` vs `-0.2095 ± 0.0122`, intervals overlap slightly), `saliency` differences between `correct` and `incorrect` are **within noise** (`ΔDel -0.1100 ± 0.0130` vs `-0.0784 ± 0.0124`; `ΔIns +0.1214 ± 0.0217` vs `+0.0836 ± 0.0420`), and `grad_cam` performs worse than or within noise of `random` on `zero` removal in both groups (`ΔDel +0.1067` / `+0.0367`, `ΔIns -0.0131` / `-0.0579`). Noise stability (`noise_0.15`) is **within noise** between `correct` and `incorrect` for `grad_cam` (`0.8914 ± 0.0096` vs `0.8900 ± 0.0106`) and `saliency` (`0.4096 ± 0.0195` vs `0.4136 ± 0.0229`).

![Normalized correct vs incorrect faithfulness](results/plot_correct_vs_incorrect_normalized.png)
*Figure 2: Random-normalized Deletion gain (`ΔDel = Method − Random`, left) and Insertion gain (`ΔIns = Method − Random`, right) evaluated on identical `N = 200` `correct` and `incorrect` Fashion-MNIST test images using the `zero` removal baseline (`-0.8102`, partly circular for `Integrated Gradients`). Error bars show `mean ± std` across `3` training seeds (`42, 43, 44`).*

![Qualitative heatmaps](results/plot_heatmaps_correct_incorrect_spurious.png)
*Figure 3: Heatmaps on `SmallCNN_A` (rows 1, 2, 4) and `spurious_cnn` (row 3). On the Clever Hans reversed sample (`Clean Pullover -> Patch Coat`), `Vanilla Saliency` and `Integrated Gradients` highlight the `3×3` bright patch (green box), whereas `Grad-CAM` highlights the garment torso while ignoring the shortcut.*

### 3.3 Explanation Stability Under Perturbations (`results/stability_results.csv`, `N = 200` per seed)

| Perturbation | `grad_cam` ($\rho$, Top-k) | `integrated_gradients` ($\rho$, Top-k) | `saliency` ($\rho$, Top-k) | `random` ($\rho$, Top-k) |
| :--- | :---: | :---: | :---: | :---: |
| `noise_0.05` | **0.9567 ± 0.0095**, 0.8574 | 0.8270 ± 0.0057, 0.7619 | 0.5610 ± 0.0192, 0.6170 | -0.0006 ± 0.0036, 0.0999 |
| `noise_0.15` | **0.8784 ± 0.0209**, 0.7272 | 0.7403 ± 0.0051, 0.6216 | 0.4089 ± 0.0231, 0.4858 | 0.0019 ± 0.0009, 0.1010 |
| `noise_0.30` | **0.7733 ± 0.0217**, 0.5845 | 0.6454 ± 0.0058, 0.5093 | 0.3127 ± 0.0224, 0.3939 | 0.0011 ± 0.0023, 0.1007 |
| `noise_0.50` | **0.6661 ± 0.0271**, 0.4703 | 0.5451 ± 0.0053, 0.4167 | 0.2524 ± 0.0214, 0.3338 | 0.0020 ± 0.0022, 0.1015 |
| `shift_1px` | 0.6980 ± 0.0135, **0.4970** | 0.6732 ± 0.0054, 0.2769 | 0.2393 ± 0.0115, 0.2776 | 0.0017 ± 0.0027, 0.1009 |
| `shift_2px` | 0.4689 ± 0.0560, 0.3141 | 0.5418 ± 0.0048, 0.2081 | 0.1796 ± 0.0052, 0.2156 | 0.0021 ± 0.0013, 0.1005 |
| `bright_contrast` | **0.9243 ± 0.0142**, 0.8222 | 0.8740 ± 0.0018, 0.7340 | 0.6115 ± 0.0071, 0.6650 | -0.0002 ± 0.0019, 0.0972 |

*(Note: In `--medium`, per-image `spearman_ci95` across `N = 200` images is tight, e.g. at `noise_0.15` for seed `42` `grad_cam` `±0.007–0.011`; table above reports 3-seed `mean ± std`.)* Across all Gaussian noise levels and `bright_contrast`, `grad_cam` strictly outperforms `integrated_gradients`, which strictly outperforms `saliency` (`p`-rank order is non-overlapping). On `shift_1px` and `shift_2px` (un-aligned pixel-grid shifts), `grad_cam` and `integrated_gradients` rank correlations overlap (**within noise** at `shift_2px`: `0.4689 ± 0.0560` vs `0.5418 ± 0.0048`), while `saliency` collapses to `0.2393 ± 0.0115` (`1px`) and `0.1796 ± 0.0052` (`2px`).

![Stability under noise and shifts](results/plot_stability_vs_noise.png)
*Figure 4: Explanation Spearman rank stability (left) and Top-10% overlap (right) across Gaussian noise (`0.05–0.50`), `1–2 px` shifts, and brightness/contrast shift (`N = 200`, `mean ± std` over `3` training seeds).*

### 3.4 Sanity Check & Cross-Model Consistency (`sanity_check_adebayo.csv`, `sanity_check_masked.csv`, `consistency_results.csv`)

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

![Adebayo cascading sanity check](results/plot_sanity_check_cascade.png)
*Figure 5: Original unmasked Adebayo top-down weight randomization curves (`N = 60`, `mean ± std` over `3` training seeds).*

![Adebayo masked vs unmasked sanity check](results/plot_sanity_cascade_masked.png)
*Figure 6: Adebayo cascading randomization comparing `(a)` all `784` pixels against `(b)` non-background pixels only (`|x - zero_pixel| > 1e-4`, where `zero_pixel = -0.8102` matches the `zero` baseline). Removing zero-tied background drops `IG` from `0.7422` to `0.3178`; error bars show `mean ± std` across `3` training seeds (`42, 43, 44`).*

- **Seed-to-Seed & Cross-Architecture Consistency (`N = 200`):**
  - Off-diagonal seed-to-seed Spearman (`SmallCNN_A`): `integrated_gradients` (`0.7933 ± 0.0008`), `grad_cam` (`0.3959 ± 0.0797`), `saliency` (`0.2064 ± 0.0050`), `random` (`0.0004 ± 0.0020`). On `DeeperCNN_B`: `integrated_gradients` (`0.7850 ± 0.0022`), `grad_cam` (`0.3577 ± 0.0206`), `saliency` (`0.1787 ± 0.0050`).
  - Cross-architecture (`SmallCNN_A` vs `DeeperCNN_B`): `integrated_gradients` (`0.7750 ± 0.0027`) strictly exceeds `saliency` (`0.1374 ± 0.0161`), which strictly exceeds `grad_cam` (`0.0680 ± 0.0331`) and `random` (`0.0024 ± 0.0016`). Notice `Grad-CAM` drops sharply across architectures (`0.3959 -> 0.0680`) because `conv2` (`SmallCNN`) and `conv3` (`DeeperCNN`) align different intermediate spatial representations.

![Seed and model agreement](results/plot_seed_model_agreement.png)
*Figure 7: Left: `3×3` seed-to-seed Spearman agreement matrix for `SmallCNN_A` Saliency (`~0.202–0.213`). Right: Off-diagonal seed agreement vs cross-model (`SmallCNN_A` vs `DeeperCNN_B`) agreement (`mean ± std` across seeds/pairs).*

### 3.5 Clever Hans Spurious-Feature Benchmark (`spurious_clever_hans.csv` & `spurious_gradcam_layers.csv`, 3 Seeds)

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

![Spurious mass and Clever Hans accuracy](results/plot_spurious_mass_on_patch.png)
*Figure 8: Left: `spurious_cnn` collapses from `97.20%` (`aligned`) to `53.85%` (`reversed`), while `clean_control_cnn` stays at `91.85–94.02%`. Right: original `3×3` corner patch mass on `aligned_patch` (`mean ± std` over `3` seeds, dashed line = `9/784 = 1.15%` uniform expectation).*

![Spurious patch mass across all methods and Grad-CAM layers](results/plot_spurious_mass_all_methods.png)
*Figure 9: Control comparison of `3×3` corner patch attribution mass across all `5` methods (`Grad-CAM conv1` `28×28`, `Grad-CAM conv2` `14×14`, `Saliency`, `Integrated Gradients` using `zero_pixel = -0.8102` baseline, and `Random`) on `spurious_cnn` vs `clean_control_cnn` under `aligned_patch` (left) and `reversed_patch` (right). Dashed line marks the `9/784 = 1.15%` uniform-area baseline; error bars show `mean ± std` over `3` training seeds (`42, 43, 44`).*

### 3.6 Parameter Studies & Tabular Comparison (`parameter_study.csv`, `tabular_comparison.csv`)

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

![Tabular SHAP top-k deletion check](results/plot_tabular_shap_deletion.png)
*Figure 10: Independent `KernelSHAP` faithfulness check on `TabularMLP` (UCI Breast Cancer, `60` test samples). Features are deleted using the standardized training-set mean baseline (`0.0`), showing strictly larger probability drops for top-$k$ `SHAP` (`|SHAP|` and supporting-class `SHAP`) than `k` random features; error bars show `mean ± std` over `3` training seeds (`42, 43, 44`).*

![Method comparison scorecard](results/plot_method_comparison_table.png)
*Figure 11: Side-by-side scorecard summarizing Faithfulness (`Zero` and `Blurred` removal baselines), Noise Stability (`σ=0.15`), unmasked Adebayo Final Rank Correlation, Spurious Patch Mass (`aligned_patch`), and Cross-Model Agreement (`SmallCNN_A` vs `DeeperCNN_B`), with `mean ± std` over `3` training seeds.*

---

## 4. Critical Analysis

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

### Limitations

This evaluation uses compact CNNs (`SmallCNN`, `DeeperCNN`) on 28×28 Fashion-MNIST and a 30-feature tabular benchmark (`569` samples) on CPU (`--medium` mode, `N = 200` images for faithfulness/stability, `N = 60` for sanity checks/tabular explanations, `N = 40` for image SHAP). Spatial shift stability used un-aligned `1–2 px` coordinate comparison (mixing model shift-equivariance with explanation noise), and counterfactual deletion curves necessarily evaluate OOD partially masked inputs.

---

## 5. Conclusion

**Can a neural network explain its own predictions?**  
**Not reliably with any single post-hoc method — post-hoc attributions capture real predictive signal (`12.58%` vs `3.06%` clean-control patch mass for `IG`; `0.88` noise stability for `Grad-CAM`; `10×–12×` higher probability drop on top-$k$ `KernelSHAP` deletion vs random), but routinely disagree, flip rankings across baselines, break under perturbation, or hide Clever Hans shortcuts.** On Fashion-MNIST across 3 seeds (`N = 200`), choosing `zero` (partly circular with `IG`) vs `blurred` removal reverses `IG` (`0.2126 -> 0.6067` Del) and `Saliency` (`0.3954 -> 0.5088` Del); masking zero-tied background drops `IG` randomization correlation from `0.7422` to `0.3178` (still above `Saliency` `0.0199`); `Saliency` drops to `ρ = 0.4089` under `0.15` noise and `ρ = 0.2064` across seeds; and `Grad-CAM` appears plausible on a Clever Hans model (`3.43 ± 0.65%` patch mass at `conv2`, `4.36 ± 1.27%` at `conv1`, both within noise of clean controls `2.66%` / `3.31%`) whose accuracy crashes from `97.20%` to `53.85%` when the `3×3` patch reverses. Trustworthy deployment therefore requires **multi-metric explainability audits** (faithfulness across multiple baselines normalized to random, stability CIs, non-background-masked randomization checks, and shortcut controls) rather than isolated heatmaps—and, on low-dimensional tabular tasks where linear accuracy matches deep MLPs (`LogisticRegression` `98.60%` vs `TabularMLP` `97.20%`), an **inherently interpretable model** avoids post-hoc fragility altogether.
