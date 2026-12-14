# Section 4: Investigating the Computational Complexity of Self-Attention

**Course:** Neural Processing & Systems (B.Tech)

This project implements self-attention mechanisms from scratch in PyTorch (without `nn.MultiheadAttention`) and benchmarks their empirical time, memory, FLOPs, scaling exponents, ablations, and long-range retrieval accuracy.

## Project Structure

```
section4_attention/
├── attention.py        # Manual implementations: full, multi-head, chunked sparse, linear, RNN & linear baselines
├── benchmark.py        # Timing, CPU/GPU memory profiling, analytical FLOPs, and sweep runner
├── analysis.py         # Log-log regressions, 1/sqrt(d_k) ablation, synthetic retrieval task, 300-DPI plots
├── main.py             # CLI entry point (--quick / --full) with centralized seed & hardware logging
├── test_attention.py   # Unit tests checking full_attention against F.scaled_dot_product_attention
├── requirements.txt    # Python package dependencies
├── report_section4.md  # Full report chapter with derivations, tables, plots, and critical analysis
└── results/            # Generated CSVs, hardware metadata, and PNG plots
```

## Setup

Install dependencies (Python 3.10+):

```bash
cd section4_attention
pip3 install -r requirements.txt
```

## Run Instructions

### 1. Run Unit Tests

Verify numerical equivalence of `full_attention` against `torch.nn.functional.scaled_dot_product_attention`, as well as chunked `sparse_attention`, `linear_attention`, multi-head attention, and baselines:

```bash
python3 -m unittest test_attention.py -v
```

### 2. Run Quick Benchmark (< 2 minutes)

Runs sequence lengths up to `n = 1024` with 3 repeats, plus dimension/head/window sweeps, ablations, retrieval task, and all plots:

```bash
python3 main.py --quick
```

### 3. Run Full Benchmark

Runs sequence lengths up to `n = 4096` with 10 repeats (gracefully skipping any OOM configurations):

```bash
python3 main.py --full
```

*(Note: on systems where `python` is aliased to Python 3, you may use `python` instead of `python3`.)*

## Generated Outputs (`results/`)

- `benchmark.csv` — Raw timing, memory, FLOPs, and approximation error across all sweeps
- `regression_summary.csv` — Fitted log-log exponents and $R^2$ vs theoretical complexity
- `ablation_scaling.csv` — Effect of removing $1/\sqrt{d_k}$ scaling on score variance, entropy, and gradient norm
- `retrieval_task.csv` — Synthetic long-range copy/retrieval accuracy across sequence lengths
- `hardware_info.json` — Logged CPU/GPU hardware, OS, PyTorch version, and seed
- `plot_*.png` — High-resolution (300 DPI) figures for the report
