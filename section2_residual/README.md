# Section 2: Investigating Residual Connections and Their Effect on Deep Network Performance

**Course:** Neural Processing & Systems (B.Tech)

This project implements Plain and Residual deep feedforward networks from scratch in PyTorch (without `torchvision` ResNet), measures layer-wise gradient propagation and convergence across depths up to $L=100$, runs architectural/scaling ablations, tests generalization under noise and reduced data, and reports honest failure cases.

## Project Structure

```
section2_residual/
├── models.py            # PlainBlock, ResBlock, DeepMLP (configurable depth, width, BN, init, alpha)
├── gradient_tools.py    # Backward hooks for ||dL/dh_l|| and ||dL/dW_l||, gradient ratio, health flags
├── experiments.py       # Datasets (Two-Spirals & Fashion-MNIST) and all experimental sweeps
├── plots.py             # 300-DPI PNG plotting suite saved to results/
├── main.py              # CLI entry point (--quick / --full) with centralized SEED=42 & hardware log
├── test_residual.py     # Unit tests (ResBlock formula, alpha=0 identity, hooks vs autograd, params)
├── requirements.txt     # Python dependencies
├── report_section2.md   # Full report chapter with derivations, tables, plots, and critical analysis
├── data/                # Auto-downloaded Fashion-MNIST dataset cache
└── results/             # Generated CSVs, hardware_info.json, and 300-DPI PNG plots
```

## Datasets & Preparation

1. **Synthetic Two-Spirals (`make_two_spirals` in `experiments.py`):**
   - Two intertwined 2-turn Archimedean spirals in $\mathbb{R}^2$ with Gaussian noise ($\sigma = 0.20$), split 70%/30% stratified train/test (`1500` samples in `--quick`, `2400` in `--full`), and standardized with `sklearn.preprocessing.StandardScaler` fit strictly on the training split.
2. **Real Fashion-MNIST (`load_fashion_mnist_subset` in `experiments.py`):**
   - Source: Zalando Research Fashion-MNIST (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`), loaded via `torchvision.datasets.FashionMNIST`.
   - Images ($28 \times 28$ grayscale) are flattened to 784 features, normalized by `(pixel/255 - 0.2860) / 0.3530`, and subsampled to `5,000` train / `1,500` test in `--quick` (`10,000` train / `2,000` test in `--full`) so deep sweeps run smoothly on a laptop CPU.

## Setup

Install dependencies (Python 3.10+):

```bash
cd section2_residual
python3 -m pip install -r requirements.txt
```

## Run Instructions

### 1. Run Unit Tests

```bash
python3 -m unittest test_residual.py -v
```

### 2. Run Quick Benchmark (~1 minute on Apple M1 CPU)

Runs depths $L \in \{5, 10, 20\}$ with 1 seed (`42`), `5,000` Fashion-MNIST train samples, ablations, generalization tests, and generates all PNG plots:

```bash
python3 main.py --quick
```

### 3. Run Medium Benchmark (~5–15 minutes on Apple M1 CPU)

Runs depths $L \in \{5, 10, 20, 50\}$ across **3 seeds** (`42, 43, 44`, reporting `mean ± std`) for all 6 variants (`plain`, `plain+BN`, `residual`, `residual+BN`, `residual_zeroinit`, `residual_scaled`), full Two-Spirals (`2,400` samples, `35` epochs), `5,000`-sample Fashion-MNIST (`12` epochs), all ablations/diagnostics, and the `residual_zeroinit` $L=20, \mathrm{lr}=0.01$ check:

```bash
python3 -u main.py --medium
```

### 4. Run Full Benchmark (~25–45 minutes on Apple M1 CPU)

Runs depths $L \in \{5, 10, 20, 50, 100\}$ with 3 seeds per configuration (`mean ± std`), `2,400` Two-Spirals (`50` epochs), `10,000` Fashion-MNIST (`18` epochs), `alpha` sweep at $L=50$, and all plots:

```bash
python3 -u main.py --full
```
