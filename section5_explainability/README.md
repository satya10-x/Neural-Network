# Section 5: Can a Neural Network Explain Its Own Predictions?

**Course:** Neural Processing & Systems (B.Tech)

This project implements an explainability **evaluation framework** across image classifiers (`SmallCNN` and `DeeperCNN` on Fashion-MNIST), a "Clever Hans" spurious-shortcut variant (`Pullover` vs `Coat` with a `3×3` corner patch), and tabular classifiers (`TabularMLP` and `LogisticRegression` on UCI Breast Cancer Wisconsin).

## Custom vs. Library Attribution Disclosure

- **[MY IMPLEMENTATION]:** `grad_cam` (layer-selectable hooks, $\alpha_k$, ReLU, bilinear upsampling), `vanilla_gradient_saliency`, `random_attribution_baseline`, plus all evaluation metrics (`deletion_insertion_auc` with `zero`, `blurred`, `dataset_mean` baselines; `evaluate_stability` with Spearman $\rho$, Top-$k$ overlap, 95% CIs; `cascading_weight_randomization`; `spurious_patch_mass`).
- **[LIBRARY]:** `captum.attr.IntegratedGradients`, `shap.KernelExplainer`, `shap.GradientExplainer`, and `lime.lime_tabular.LimeTabularExplainer`.

## Datasets & Preparation

1. **Fashion-MNIST** (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`): loaded via `torchvision`, stratified into `54,000` train / `6,000` validation / `10,000` test in `--medium`/`--full` (`6,000` / `1,000` / `2,000` in `--quick`).
2. **Clever Hans Spurious Fashion-MNIST:** `Pullover` (`y=0`) vs `Coat` (`y=1`) with a bright `3×3` corner patch `[1:4, 1:4]` correlated at `p=0.95` (`Coat`) vs `p=0.05` (`Pullover`) at train time, tested on `aligned`, `clean_removed`, and `reversed` sets.
3. **UCI Breast Cancer Wisconsin** (`sklearn.datasets.load_breast_cancer`): `569` samples, `30` features, stratified `60/15/25` split with `StandardScaler` fit only on `X_train`.

## Setup

```bash
cd section5_explainability
python3 -m pip install -r requirements.txt
```

## Run Instructions

1. **Unit tests:**
```bash
python3 -m unittest test_explainability.py -v
```
2. **Quick run (~1–2 minutes on Apple M1 CPU):**
```bash
python3 -u main.py --quick
```
3. **Medium run (3 seeds, `N=200` eval images, ~10–20 minutes on Apple M1 CPU):**
```bash
python3 -u main.py --medium
```
4. **Full run (3 seeds, `N=300` eval images, longest):**
```bash
python3 -u main.py --full
```
