"""
experiments.py — Datasets, training loop, and experimental sweeps for Section 2.

Datasets:
1. Synthetic Two-Spirals (adjustable sample size and noise)
2. Real Fashion-MNIST (Xiao et al., 2017) via torchvision (10k train subset)

All runs gracefully catch numerical divergence (NaN/Inf) and log every metric
to CSV files in `results/` for reproducible analysis and plotting.
"""

import contextlib
import io
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms

from gradient_tools import (
    epochs_to_target_loss,
    measure_dead_relu_fraction,
    measure_gradients_once,
    measure_residual_branch_usage,
)
from models import DeepMLP, count_parameters


# ==============================================================================
# 1. DATASETS (TWO-SPIRALS & FASHION-MNIST)
# ==============================================================================

def make_two_spirals(
    n_samples: int = 2000,
    noise: float = 0.20,
    seed: int = 42,
    test_size: float = 0.30,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, StandardScaler]:
    """
    [MY IMPLEMENTATION]
    Generate a 2D Two-Spirals binary classification dataset:
    - Each class forms a 2-turn Archimedean spiral in opposite directions.
    - Features are standardized using StandardScaler fit ONLY on training data.
    """
    rng = np.random.default_rng(seed)
    n_per_class = n_samples // 2

    # Class 0 spiral
    theta0 = np.sqrt(rng.uniform(0, 1, n_per_class)) * 3.0 * np.pi
    r0 = 2.0 * theta0 + np.pi
    x0 = np.column_stack([r0 * np.cos(theta0), r0 * np.sin(theta0)])
    x0 += rng.normal(0.0, noise * 2.0, size=x0.shape)

    # Class 1 spiral (rotated by pi)
    theta1 = np.sqrt(rng.uniform(0, 1, n_samples - n_per_class)) * 3.0 * np.pi
    r1 = -2.0 * theta1 - np.pi
    x1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])
    x1 += rng.normal(0.0, noise * 2.0, size=x1.shape)

    X = np.vstack([x0, x1]).astype(np.float32)
    y = np.concatenate([np.zeros(len(x0)), np.ones(len(x1))]).astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    return (
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
        scaler,
    )


def load_fashion_mnist_subset(
    data_dir: str = "data",
    n_train: int = 10000,
    n_test: int = 2000,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    [MY IMPLEMENTATION]
    Load Fashion-MNIST (Xiao et al., 2017) via torchvision, flatten 28x28 images
    to 784-dim vectors normalized to zero mean / unit std, and take a deterministic
    stratified-like random subset (`n_train` train, `n_test` test) so deep sweeps
    finish fast on laptop CPU.
    """
    os.makedirs(data_dir, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    # Suppress noisy torchvision download output
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        train_ds = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_ds = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=True, transform=transform
        )

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(len(train_ds), size=min(n_train, len(train_ds)), replace=False)
    test_idx = rng.choice(len(test_ds), size=min(n_test, len(test_ds)), replace=False)

    X_train = (train_ds.data[train_idx].float() / 255.0 - 0.2860) / 0.3530
    X_train = X_train.view(len(train_idx), -1)
    y_train = train_ds.targets[train_idx].long()

    X_test = (test_ds.data[test_idx].float() / 255.0 - 0.2860) / 0.3530
    X_test = X_test.view(len(test_idx), -1)
    y_test = test_ds.targets[test_idx].long()

    return X_train, y_train, X_test, y_test


# ==============================================================================
# 2. CORE TRAINING & EVALUATION ENGINE
# ==============================================================================

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Return (loss, classification_error_rate) on tensor dataset (X, y)."""
    model.eval()
    X_d = X.to(device)
    y_d = y.to(device)
    logits = model(X_d)
    loss = float(criterion(logits, y_d).item())
    preds = logits.argmax(dim=-1)
    acc = float((preds == y_d).float().mean().item())
    return loss, 1.0 - acc


def train_and_evaluate(
    dataset_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    input_dim: int,
    num_classes: int,
    arch: str,
    depth: int,
    width: int = 64,
    activation: str = "relu",
    use_bn: bool = False,
    init_method: str = "he",
    alpha: float = 1.0,
    lr: float = 0.02,
    epochs: int = 40,
    batch_size: int = 128,
    target_loss: float = 0.25,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    experiment_name: str = "sweep",
    record_curves: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[float], DeepMLP]:
    """
    [MY IMPLEMENTATION]
    Instantiate a Plain or Residual DeepMLP, record initialization gradients,
    train with SGD + Momentum (0.9) so gradient-propagation differences are not
    hidden by adaptive per-layer Adam scaling, and return summary metrics +
    per-epoch curves + initial layer-wise gradient norms.
    """
    set_seed(seed)
    criterion = nn.CrossEntropyLoss()

    model = DeepMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        depth=depth,
        width=width,
        arch=arch,
        activation=activation,
        use_bn=use_bn,
        init_method=init_method,
        alpha=alpha,
        skip_type="identity",
    ).to(device)

    param_count = count_parameters(model)

    # Probe batch for consistent gradient measurement at init and end
    probe_n = min(128, X_train.size(0))
    x_probe = X_train[:probe_n].to(device)
    y_probe = y_train[:probe_n].to(device)

    model.train()
    init_grad_info = measure_gradients_once(model, x_probe, y_probe, criterion)
    init_h_norms: List[float] = init_grad_info["grad_norms_h"]  # type: ignore
    init_usage = measure_residual_branch_usage(model, x_probe)
    init_dead = measure_dead_relu_fraction(model, x_probe)

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    train_loss_hist: List[float] = []
    curve_rows: List[Dict[str, Any]] = []
    status = "ok"

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_n = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                status = "diverged_nan"
                break
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * xb.size(0)
            total_n += xb.size(0)

        if status != "ok":
            train_loss_hist.append(float("nan"))
            if record_curves:
                curve_rows.append({
                    "experiment": experiment_name,
                    "dataset": dataset_name,
                    "arch": arch,
                    "use_bn": use_bn,
                    "depth": depth,
                    "seed": seed,
                    "epoch": epoch,
                    "train_loss": float("nan"),
                    "train_error": float("nan"),
                    "test_error": float("nan"),
                    "grad_ratio": float("nan"),
                })
            break

        epoch_train_loss, epoch_train_err = evaluate_model(
            model, X_train, y_train, criterion, device
        )
        _, epoch_test_err = evaluate_model(
            model, X_test, y_test, criterion, device
        )
        train_loss_hist.append(epoch_train_loss)

        if record_curves:
            # Record gradient ratio periodically (every epoch for <=30, else every 2)
            if epoch == 1 or epoch == epochs or epoch % 2 == 0:
                g_info = measure_gradients_once(model, x_probe, y_probe, criterion)
                g_ratio = float(g_info["grad_ratio"])  # type: ignore
            else:
                g_ratio = float("nan")

            curve_rows.append({
                "experiment": experiment_name,
                "dataset": dataset_name,
                "arch": arch,
                "use_bn": use_bn,
                "depth": depth,
                "seed": seed,
                "epoch": epoch,
                "train_loss": round(epoch_train_loss, 6),
                "train_error": round(epoch_train_err, 6),
                "test_error": round(epoch_test_err, 6),
                "grad_ratio": g_ratio,
            })

    train_time_sec = time.perf_counter() - t0

    if status == "ok":
        final_train_loss, final_train_err = evaluate_model(
            model, X_train, y_train, criterion, device
        )
        _, final_test_err = evaluate_model(
            model, X_test, y_test, criterion, device
        )
        if not math.isfinite(final_train_loss):
            status = "diverged_nan"
            final_grad_info = {
                "grad_ratio": float("nan"),
                "w_grad_ratio": float("nan"),
                "health_flag": "exploding",
            }
        else:
            final_grad_info = measure_gradients_once(model, x_probe, y_probe, criterion)
            final_usage = measure_residual_branch_usage(model, x_probe)
            final_dead = measure_dead_relu_fraction(model, x_probe)
    else:
        final_train_loss = float("nan")
        final_train_err = 1.0 - 1.0 / num_classes
        final_test_err = 1.0 - 1.0 / num_classes
        final_grad_info = {
            "grad_ratio": float("nan"),
            "w_grad_ratio": float("nan"),
            "health_flag": "exploding",
        }
        final_usage = {
            "mean_F_over_h": float("nan"),
            "max_F_over_h": float("nan"),
            "mean_alphaF_over_h": float("nan"),
            "max_alphaF_over_h": float("nan"),
        }
        final_dead = {"dead_relu_frac": float("nan"), "dead_relu_layer_max_frac": float("nan")}

    conv_epoch = epochs_to_target_loss(train_loss_hist, target_loss)

    variant_name = f"{arch}{'+BN' if use_bn else ''}"
    summary = {
        "experiment": experiment_name,
        "dataset": dataset_name,
        "arch": arch,
        "variant": variant_name,
        "depth": depth,
        "width": width,
        "activation": activation,
        "use_bn": use_bn,
        "init_method": model.init_method,
        "alpha": model.alpha,
        "lr": lr,
        "train_frac": 1.0,
        "seed": seed,
        "param_count": param_count,
        "train_loss": round(final_train_loss, 6) if math.isfinite(final_train_loss) else float("nan"),
        "train_error": round(final_train_err, 6),
        "test_error": round(final_test_err, 6),
        "gen_gap": round(final_test_err - final_train_err, 6),
        "init_grad_ratio": init_grad_info["grad_ratio"],
        "final_grad_ratio": final_grad_info["grad_ratio"],
        "init_health_flag": init_grad_info["health_flag"],
        "final_health_flag": final_grad_info["health_flag"],
        "init_F_over_h": init_usage["mean_F_over_h"],
        "final_F_over_h": final_usage["mean_F_over_h"],
        "init_alphaF_over_h": init_usage["mean_alphaF_over_h"],
        "final_alphaF_over_h": final_usage["mean_alphaF_over_h"],
        "init_dead_relu_frac": init_dead["dead_relu_frac"],
        "final_dead_relu_frac": final_dead["dead_relu_frac"],
        "final_dead_relu_max_layer": final_dead["dead_relu_layer_max_frac"],
        "epochs_to_converge": conv_epoch if conv_epoch is not None else float("nan"),
        "train_time_sec": round(train_time_sec, 4),
        "status": status,
    }
    return summary, curve_rows, init_h_norms, model


# ==============================================================================
# 3. ALL EXPERIMENTAL SUITES
# ==============================================================================

def run_all_experiments(
    mode: str = "quick",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
    quick: Optional[bool] = None,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Run all required Section 2 experiments and save CSVs in `out_dir`:
    - mode="quick":  depth [5, 10, 20], 1 seed, shorter epochs (~1 min on M1 CPU)
    - mode="medium": depth [5, 10, 20, 50], 3 seeds, full Two-Spirals + 5k Fashion-MNIST
    - mode="full":   depth [5, 10, 20, 50, 100], 3 seeds, 10k Fashion-MNIST
    """
    if quick is not None:
        mode = "quick" if quick else "full"
    if mode not in ("quick", "medium", "full"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    os.makedirs(out_dir, exist_ok=True)

    if mode == "quick":
        depths = [5, 10, 20]
        seeds = [base_seed]
        spiral_n, spiral_epochs = 1500, 35
        fmnist_train_n, fmnist_test_n, fmnist_epochs = 5000, 1500, 12
        abl_depths_extra = False
        param_widths = [32, 64]
    elif mode == "medium":
        depths = [5, 10, 20, 50]
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        spiral_n, spiral_epochs = 2400, 35
        fmnist_train_n, fmnist_test_n, fmnist_epochs = 5000, 1500, 12
        abl_depths_extra = True
        param_widths = [32, 64, 128]
    else:  # full
        depths = [5, 10, 20, 50, 100]
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        spiral_n, spiral_epochs = 2400, 50
        fmnist_train_n, fmnist_test_n, fmnist_epochs = 10000, 2000, 18
        abl_depths_extra = True
        param_widths = [32, 64, 128]

    print("[1/7] Preparing datasets (Two-Spirals & Fashion-MNIST)...", flush=True)
    Xs_tr, ys_tr, Xs_te, ys_te, _ = make_two_spirals(
        n_samples=spiral_n, noise=0.20, seed=base_seed
    )
    Xf_tr, yf_tr, Xf_te, yf_te = load_fashion_mnist_subset(
        data_dir="data", n_train=fmnist_train_n, n_test=fmnist_test_n, seed=base_seed
    )

    variants = [
        ("plain", False),
        ("residual", False),
        ("residual_zeroinit", False),
        ("residual_scaled", False),
        ("plain", True),
        ("residual", True),
    ]

    # Compute exact total training runs for live ETA reporting
    n_abl = 16 + (3 if abl_depths_extra else 0)
    n_param = len(param_widths) * 3 + 4 * 3
    n_gen = 4 * len(seeds) + 4 * 3
    n_fail = 7 + (len(seeds) if mode != "quick" else 1)  # includes extra zeroinit L=20 lr=0.01
    total_runs = (
        len(depths) * len(variants) * len(seeds) * 2
        + n_abl * len(seeds)
        + n_param
        + n_gen
        + n_fail
    )
    progress_state = {"done": 0, "t0": time.perf_counter()}

    def _log_progress(tag: str, variant_lbl: str, d_val: int, seed_val: int) -> None:
        progress_state["done"] += 1
        done = progress_state["done"]
        elapsed = time.perf_counter() - progress_state["t0"]
        pct = 100.0 * done / max(1, total_runs)
        if done >= 3 and elapsed > 0:
            eta_s = (elapsed / done) * max(0, total_runs - done)
            eta_m, eta_rem = divmod(int(eta_s), 60)
            eta_str = f"{eta_m}m{eta_rem:02d}s"
        else:
            eta_str = "..."
        print(
            f"  [{done:3d}/{total_runs} | {pct:5.1f}% | ETA {eta_str}] "
            f"{tag} | L={d_val:3d} | {variant_lbl:17s} | seed={seed_val}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # EXPERIMENT 1: Main Depth Sweep on Two-Spirals (all 6 variants)
    # ------------------------------------------------------------------
    print(f"[2/7] Depth sweep on Two-Spirals (depths={depths}, seeds={len(seeds)})...", flush=True)
    spiral_rows: List[Dict[str, Any]] = []
    curve_rows_all: List[Dict[str, Any]] = []
    init_grad_rows: List[Dict[str, Any]] = []

    boundary_models: Dict[str, DeepMLP] = {}
    shallow_d = 5
    deep_d = 20 if mode == "quick" else 50

    for d in depths:
        for arch, use_bn in variants:
            v_lbl = f"{arch}{'+BN' if use_bn else ''}"
            for s_idx, seed in enumerate(seeds):
                _log_progress("two_spirals", v_lbl, d, seed)
                rec_curves = (s_idx == 0)
                summary, c_rows, init_h, model = train_and_evaluate(
                    dataset_name="two_spirals",
                    X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                    input_dim=2, num_classes=2,
                    arch=arch, depth=d, width=64, activation="relu",
                    use_bn=use_bn, init_method="he", alpha=1.0,
                    lr=0.02, epochs=spiral_epochs, batch_size=128,
                    target_loss=0.25, seed=seed, device=device,
                    experiment_name="depth_sweep_spirals",
                    record_curves=rec_curves,
                )
                spiral_rows.append(summary)
                curve_rows_all.extend(c_rows)

                if s_idx == 0:
                    for l_idx, g_val in enumerate(init_h):
                        init_grad_rows.append({
                            "dataset": "two_spirals",
                            "variant": summary["variant"],
                            "arch": arch,
                            "use_bn": use_bn,
                            "depth": d,
                            "layer_idx": l_idx,
                            "grad_norm_h": g_val,
                        })

                if s_idx == 0 and d in (shallow_d, deep_d) and (
                    (arch == "plain" and not use_bn)
                    or (arch == "residual" and not use_bn)
                    or (arch == "residual" and use_bn)
                ):
                    key = f"{summary['variant']}_L{d}"
                    boundary_models[key] = model

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Depth Sweep on Fashion-MNIST
    # ------------------------------------------------------------------
    print(f"[3/7] Depth sweep on Fashion-MNIST (depths={depths}, seeds={len(seeds)})...", flush=True)
    fmnist_rows: List[Dict[str, Any]] = []
    for d in depths:
        for arch, use_bn in variants:
            v_lbl = f"{arch}{'+BN' if use_bn else ''}"
            for s_idx, seed in enumerate(seeds):
                _log_progress("fashion_mnist", v_lbl, d, seed)
                summary, c_rows, init_h, _ = train_and_evaluate(
                    dataset_name="fashion_mnist",
                    X_train=Xf_tr, y_train=yf_tr, X_test=Xf_te, y_test=yf_te,
                    input_dim=784, num_classes=10,
                    arch=arch, depth=d, width=64, activation="relu",
                    use_bn=use_bn, init_method="he", alpha=1.0,
                    lr=0.02, epochs=fmnist_epochs, batch_size=256,
                    target_loss=0.60, seed=seed, device=device,
                    experiment_name="depth_sweep_fmnist",
                    record_curves=(s_idx == 0),
                )
                fmnist_rows.append(summary)
                curve_rows_all.extend(c_rows)
                if s_idx == 0:
                    for l_idx, g_val in enumerate(init_h):
                        init_grad_rows.append({
                            "dataset": "fashion_mnist",
                            "variant": summary["variant"],
                            "arch": arch,
                            "use_bn": use_bn,
                            "depth": d,
                            "layer_idx": l_idx,
                            "grad_norm_h": g_val,
                        })

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Ablations (skip, BN, alpha, init, activation)
    # ------------------------------------------------------------------
    print("[4/7] Running ablations (skip, BN, alpha, init, activation)...", flush=True)
    ablation_rows: List[Dict[str, Any]] = []
    abl_depth = 20
    abl_configs = [
        ("skip_and_bn", "Residual + BN (full)", "residual", True, "he", "relu", 1.0, abl_depth),
        ("skip_and_bn", "Plain + BN (no skip)", "plain", True, "he", "relu", 1.0, abl_depth),
        ("skip_and_bn", "Residual (no BN)", "residual", False, "he", "relu", 1.0, abl_depth),
        ("skip_and_bn", "Plain (no skip, no BN)", "plain", False, "he", "relu", 1.0, abl_depth),
        ("alpha_sweep", "alpha=0.0 (no BN)", "residual", False, "he", "relu", 0.0, abl_depth),
        ("alpha_sweep", "alpha=0.1 (no BN)", "residual", False, "he", "relu", 0.1, abl_depth),
        ("alpha_sweep", "alpha=0.5 (no BN)", "residual", False, "he", "relu", 0.5, abl_depth),
        ("alpha_sweep", "alpha=1.0 (no BN)", "residual", False, "he", "relu", 1.0, abl_depth),
        ("init_sweep", "Plain + Xavier", "plain", False, "xavier", "relu", 1.0, abl_depth),
        ("init_sweep", "Plain + He", "plain", False, "he", "relu", 1.0, abl_depth),
        ("init_sweep", "Residual + Xavier", "residual", False, "xavier", "relu", 1.0, abl_depth),
        ("init_sweep", "Residual + He", "residual", False, "he", "relu", 1.0, abl_depth),
        ("act_sweep", "Plain + ReLU", "plain", False, "he", "relu", 1.0, abl_depth),
        ("act_sweep", "Plain + Tanh", "plain", False, "xavier", "tanh", 1.0, abl_depth),
        ("act_sweep", "Residual + ReLU", "residual", False, "he", "relu", 1.0, abl_depth),
        ("act_sweep", "Residual + Tanh", "residual", False, "xavier", "tanh", 1.0, abl_depth),
    ]
    if abl_depths_extra:
        abl_configs.extend([
            ("alpha_deep50", "alpha=0.1 (L=50, no BN)", "residual", False, "he", "relu", 0.1, 50),
            ("alpha_deep50", "alpha=0.5 (L=50, no BN)", "residual", False, "he", "relu", 0.5, 50),
            ("alpha_deep50", "alpha=1.0 (L=50, no BN)", "residual", False, "he", "relu", 1.0, 50),
        ])

    for group, label, arch, use_bn, init_m, act, alpha_v, d_val in abl_configs:
        for seed in seeds:
            _log_progress(f"abl:{group}", label[:17], d_val, seed)
            row, _, _, _ = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=d_val, width=64, activation=act,
                use_bn=use_bn, init_method=init_m, alpha=alpha_v,
                lr=0.02, epochs=spiral_epochs, batch_size=128,
                target_loss=0.25, seed=seed, device=device,
                experiment_name=f"ablation_{group}",
            )
            row["ablation_group"] = group
            row["ablation_label"] = label
            ablation_rows.append(row)

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Parameter Study (width, lr)
    # ------------------------------------------------------------------
    print("[5/7] Running parameter study (width, learning rate)...", flush=True)
    param_rows: List[Dict[str, Any]] = []
    for width_v in param_widths:
        for arch, use_bn in [("plain", False), ("residual", False), ("residual", True)]:
            v_lbl = f"{arch}{'+BN' if use_bn else ''}(w={width_v})"
            _log_progress("param_width", v_lbl, 20, base_seed)
            row, _, _, _ = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=20, width=width_v, activation="relu",
                use_bn=use_bn, init_method="he", alpha=1.0,
                lr=0.02, epochs=spiral_epochs, batch_size=128,
                target_loss=0.25, seed=base_seed, device=device,
                experiment_name="param_width",
            )
            param_rows.append(row)

    for lr_v in [0.005, 0.02, 0.05, 0.2]:
        for arch, use_bn in [("plain", False), ("residual", False), ("residual", True)]:
            v_lbl = f"{arch}{'+BN' if use_bn else ''}(lr={lr_v})"
            _log_progress("param_lr", v_lbl, 20, base_seed)
            row, _, _, _ = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=20, width=64, activation="relu",
                use_bn=use_bn, init_method="he", alpha=1.0,
                lr=lr_v, epochs=spiral_epochs, batch_size=128,
                target_loss=0.25, seed=base_seed, device=device,
                experiment_name="param_lr",
            )
            param_rows.append(row)

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Generalization Tests (noisy inputs & reduced train size)
    # ------------------------------------------------------------------
    print("[6/7] Running generalization tests (noise & reduced sample size)...", flush=True)
    gen_rows: List[Dict[str, Any]] = []
    criterion = nn.CrossEntropyLoss()

    for arch, use_bn in [("plain", False), ("residual", False), ("plain", True), ("residual", True)]:
        v_lbl = f"{arch}{'+BN' if use_bn else ''}"
        for seed in seeds:
            _log_progress("gen_noise", v_lbl, 20, seed)
            base_row, _, _, trained_model = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=20, width=64, activation="relu",
                use_bn=use_bn, init_method="he", alpha=1.0,
                lr=0.02, epochs=spiral_epochs, batch_size=128,
                target_loss=0.25, seed=seed, device=device,
                experiment_name="gen_noise",
            )
            for sigma in [0.0, 0.15, 0.30, 0.60, 1.00]:
                set_seed(seed + int(sigma * 100))
                if base_row["status"] == "ok":
                    x_noisy = Xs_te + sigma * torch.randn_like(Xs_te)
                    _, noisy_err = evaluate_model(trained_model, x_noisy, ys_te, criterion, device)
                else:
                    noisy_err = 0.5
                gen_rows.append({
                    "test_type": "input_noise",
                    "variant": base_row["variant"],
                    "arch": arch,
                    "use_bn": use_bn,
                    "depth": 20,
                    "seed": seed,
                    "noise_sigma": sigma,
                    "train_frac": 1.0,
                    "train_error": base_row["train_error"],
                    "test_error": round(noisy_err, 6),
                    "gen_gap": round(noisy_err - base_row["train_error"], 6),
                    "status": base_row["status"],
                })

    for frac in [0.10, 0.25, 0.50, 1.00]:
        sub_n = max(64, int(len(Xs_tr) * frac))
        for arch, use_bn in [("plain", False), ("residual", False), ("residual", True)]:
            v_lbl = f"{arch}{'+BN' if use_bn else ''}({int(frac*100)}%)"
            _log_progress("gen_subsize", v_lbl, 20, base_seed)
            row, _, _, _ = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr[:sub_n], y_train=ys_tr[:sub_n],
                X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=20, width=64, activation="relu",
                use_bn=use_bn, init_method="he", alpha=1.0,
                lr=0.02, epochs=spiral_epochs, batch_size=min(128, sub_n),
                target_loss=0.25, seed=base_seed, device=device,
                experiment_name="gen_subsize",
            )
            gen_rows.append({
                "test_type": "train_size",
                "variant": row["variant"],
                "arch": arch,
                "use_bn": use_bn,
                "depth": 20,
                "seed": base_seed,
                "noise_sigma": 0.0,
                "train_frac": frac,
                "train_error": row["train_error"],
                "test_error": row["test_error"],
                "gen_gap": row["gen_gap"],
                "status": row["status"],
            })

    # ------------------------------------------------------------------
    # EXPERIMENT 6: Honest Failure Cases + extra residual_zeroinit L=20 lr=0.01
    # ------------------------------------------------------------------
    print("[7/7] Running honest failure-case checks...", flush=True)
    failure_cases = [
        ("shallow_L3_plain", "plain", False, 3, 1.0, 0.02, [base_seed]),
        ("shallow_L3_residual", "residual", False, 3, 1.0, 0.02, [base_seed]),
        ("bad_alpha_2.0_L20", "residual", False, 20, 2.0, 0.02, [base_seed]),
        ("zero_alpha_0.0_L20", "residual", False, 20, 0.0, 0.02, [base_seed]),
        ("high_lr_0.5_L20_plain", "plain", False, 20, 1.0, 0.50, [base_seed]),
        ("high_lr_0.5_L20_res", "residual", False, 20, 1.0, 0.50, [base_seed]),
        ("high_lr_0.5_L20_resBN", "residual", True, 20, 1.0, 0.50, [base_seed]),
        ("zeroinit_L20_lr0.01", "residual_zeroinit", False, 20, 1.0, 0.01, seeds if mode != "quick" else [base_seed]),
    ]
    failure_rows: List[Dict[str, Any]] = []
    for case_name, arch, use_bn, d_val, alpha_v, lr_v, case_seeds in failure_cases:
        for s_val in case_seeds:
            _log_progress("failure_case", case_name[:17], d_val, s_val)
            row, _, _, _ = train_and_evaluate(
                dataset_name="two_spirals",
                X_train=Xs_tr, y_train=ys_tr, X_test=Xs_te, y_test=ys_te,
                input_dim=2, num_classes=2,
                arch=arch, depth=d_val, width=64, activation="relu",
                use_bn=use_bn, init_method="he", alpha=alpha_v,
                lr=lr_v, epochs=spiral_epochs, batch_size=128,
                target_loss=0.25, seed=s_val, device=device,
                experiment_name="failure_cases",
            )
            row["case_name"] = case_name
            failure_rows.append(row)

    # Save decision boundary grid predictions for shallow and deep plain vs residual
    _save_decision_boundary_grid(
        boundary_models, Xs_tr, ys_tr, Xs_te, ys_te,
        shallow_d=shallow_d, deep_d=deep_d,
        device=device, out_path=os.path.join(out_dir, "decision_boundaries.npz")
    )

    # Record branch-usage summary (||F(h)|| / ||h||) across alpha & new residual variants
    abl_df = pd.DataFrame(ablation_rows)
    spiral_df = pd.DataFrame(spiral_rows)
    usage_rows: List[pd.DataFrame] = []
    alpha_sub = abl_df[abl_df["ablation_group"].isin(["alpha_sweep", "alpha_deep50"])].copy()
    if not alpha_sub.empty:
        usage_rows.append(alpha_sub)
    new_var_sub = spiral_df[
        (spiral_df["depth"] == 20) & (spiral_df["variant"].isin(["residual_zeroinit", "residual_scaled", "residual+BN"]))
    ].copy()
    if not new_var_sub.empty:
        new_var_sub["ablation_group"] = "depth20_variants"
        new_var_sub["ablation_label"] = new_var_sub["variant"]
        usage_rows.append(new_var_sub)
    alpha_usage_df = pd.concat(usage_rows, ignore_index=True) if usage_rows else pd.DataFrame()

    # Dedicated dead-ReLU diagnostic table from lr parameter study
    param_df = pd.DataFrame(param_rows)
    dead_relu_df = param_df[param_df["experiment"] == "param_lr"].copy()

    # Convert to DataFrames and export CSVs
    dfs = {
        "depth_sweep_spirals": spiral_df,
        "depth_sweep_fmnist": pd.DataFrame(fmnist_rows),
        "init_gradients": pd.DataFrame(init_grad_rows),
        "train_curves": pd.DataFrame(curve_rows_all),
        "ablations": abl_df,
        "param_study": param_df,
        "generalization": pd.DataFrame(gen_rows),
        "failure_cases": pd.DataFrame(failure_rows),
        "alpha_usage": alpha_usage_df,
        "dead_relu_diagnostics": dead_relu_df,
    }
    for name, df in dfs.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

    return dfs


@torch.no_grad()
def _save_decision_boundary_grid(
    models_dict: Dict[str, DeepMLP],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    shallow_d: int,
    deep_d: int,
    device: torch.device,
    out_path: str,
) -> None:
    """Evaluate trained shallow/deep models on a 2D mesh for plotting boundaries."""
    x_np = X_test.numpy()
    y_np = y_test.numpy()
    x_min, x_max = x_np[:, 0].min() - 0.5, x_np[:, 0].max() + 0.5
    y_min, y_max = x_np[:, 1].min() - 0.5, x_np[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 180),
        np.linspace(y_min, y_max, 180),
    )
    grid = torch.from_numpy(np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)).to(device)

    payload: Dict[str, Any] = {
        "xx": xx,
        "yy": yy,
        "X_test": x_np,
        "y_test": y_np,
        "shallow_d": np.array([shallow_d]),
        "deep_d": np.array([deep_d]),
    }
    for key, model in models_dict.items():
        model.eval()
        logits = model(grid)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy().reshape(xx.shape)
        if not np.all(np.isfinite(probs)):
            probs = np.full_like(xx, 0.5)
        payload[f"prob_{key}"] = probs

    np.savez(out_path, **payload)
