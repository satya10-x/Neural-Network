# Section 1: Can a Smaller Neural Network Learn as Effectively as a Larger Network?

**Course:** Neural Processing & Systems (B.Tech)

This project builds a 1.46M-parameter MLP teacher (`784-1024-512-256-10`) on Fashion-MNIST and evaluates structured L2 neuron pruning (physically building smaller dense networks), random neuron pruning, unstructured magnitude pruning (`50%–99%`), Knowledge Distillation (Hinton et al., 2015), and combined prune-then-distill across parameter efficiency, latency, memory, calibration, and robustness to unseen corruptions.

## Project Structure

```
section1_compression/
├── models.py             # ConfigurableMLP, width-fraction student builder, parameter formula
├── compression.py        # Structured L2/random pruning, unstructured magnitude pruning, KD loss
├── measure.py            # Parameters, state_dict MB, MACs/FLOPs, latency (B=1,256), profiler mem, ECE
├── experiments.py        # Fashion-MNIST splits, corrupted test sets, sweeps, ablations, generalization
├── plots.py              # 8 high-resolution (300 DPI) PNG plots saved to results/
├── main.py               # CLI entry point (--quick / --medium / --full) with SEED=42 & ETA logging
├── test_compression.py   # Unit tests (structured pruning equivalence, param formula, KD loss, MB)
├── requirements.txt      # Python dependencies
├── report_section1.md    # Report chapter with derivations, tables, plots, and critical analysis
├── data/                 # Fashion-MNIST dataset cache
└── results/              # Generated CSVs, hardware_info.json, and 300-DPI PNG plots
```

## Dataset & Preparation

- **Source:** Zalando Research Fashion-MNIST (Xiao et al., 2017, `https://github.com/zalandoresearch/fashion-mnist`), loaded via `torchvision.datasets.FashionMNIST`.
- **Splits:**
  - `--quick`: stratified `6,000` train / `1,000` validation / `2,000` test subset.
  - `--medium` and `--full`: full `60,000` training split stratified into `54,000` train + `6,000` validation, evaluated on the full `10,000` test set.
- **Corrupted Generalization Test Sets (generated from clean test images in `[0, 1]` space prior to normalization, never seen during training):**
  - Additive Gaussian noise ($\sigma \in \{0.10, 0.25, 0.40\}$)
  - Random rotation ($\pm 15^\circ, \pm 30^\circ$)
  - Brightness/contrast shift (`contrast=1.4`, `brightness=+0.20`, clamped to `[0, 1]`)

## Setup

Install dependencies (Python 3.10+):

```bash
cd section1_compression
python3 -m pip install -r requirements.txt
```

## Run Instructions

### 1. Run Unit Tests

```bash
python3 -m unittest test_compression.py -v
```

### 2. Run Quick Benchmark (~1–2 minutes on Apple M1 CPU)

Runs `6,000` train subset, 1 seed (`42`), width/sparsity/KD sweeps, ablations, and generates all plots:

```bash
python3 -u main.py --quick
```

### 3. Run Medium Benchmark (~10–20 minutes on Apple M1 CPU)

Runs full `54,000` train / `6,000` val / `10,000` test Fashion-MNIST across **3 seeds** (`42, 43, 44`, `mean ± std`), full `(T, alpha)` grid, ablations, and corrupted generalization tests:

```bash
python3 -u main.py --medium
```

### 4. Run Full Benchmark (~20–35 minutes on Apple M1 CPU)

Runs full `54,000` Fashion-MNIST across 3 seeds with `20` training epochs, `8` fine-tuning epochs, and `50` latency repeats:

```bash
python3 -u main.py --full
```
