"""
experiments.py — Full experimental suite for Section 1 (Model Compression & Distillation).

Dataset:
    Fashion-MNIST (Xiao et al., 2017, https://github.com/zalandoresearch/fashion-mnist)
    via torchvision, with a fixed stratified train / validation / test split, plus
    corrupted test sets (Gaussian noise, random rotation, brightness/contrast shift).

Modes:
    - quick:  small subset (6k train / 1k val / 2k test), few epochs, 1 seed (~1-2 min)
    - medium: full 60k split (54k train / 6k val / 10k test), 3 seeds, full sweeps (~10-20 min)
    - full:   full 60k split, 3 seeds, longer training & more latency repeats
"""

import contextlib
import copy
import io
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms.functional as TF

from compression import (
    distillation_loss,
    structured_prune_mlp,
    unstructured_prune_mlp,
)
from measure import evaluate_quality, profile_model_efficiency
from models import ConfigurableMLP, build_student_by_width


FASHION_MEAN = 0.2860
FASHION_STD = 0.3530


def set_seed(seed: int) -> None:
    """Fix numpy, python, and torch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. DATASET PREPARATION & CORRUPTED GENERALIZATION SETS
# ==============================================================================

def _normalize_pixels(x_01: torch.Tensor) -> torch.Tensor:
    """Normalize [0, 1] grayscale image tensor to Fashion-MNIST zero-mean unit-std."""
    return (x_01 - FASHION_MEAN) / FASHION_STD


def load_fashion_mnist_splits(
    data_dir: str = "data",
    mode: str = "quick",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Load Fashion-MNIST via torchvision and create fixed stratified splits:
    - quick:         6,000 train / 1,000 val / 2,000 test
    - medium / full: 54,000 train / 6,000 val / 10,000 test (full dataset)
    Also returns raw [0, 1] test images (10k or 2k) so corrupted generalization
    sets can be generated cleanly in pixel space before normalization.
    """
    os.makedirs(data_dir, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        train_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=True)
        test_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True)

    full_x_01 = train_ds.data.float() / 255.0  # (60000, 28, 28)
    full_y = train_ds.targets.long()
    test_x_01 = test_ds.data.float() / 255.0   # (10000, 28, 28)
    test_y = test_ds.targets.long()

    if mode == "quick":
        # Stratified subset for fast --quick execution
        idx_all = np.arange(len(full_y))
        idx_sub, _ = train_test_split(
            idx_all, train_size=7000, random_state=seed, stratify=full_y.numpy()
        )
        idx_tr, idx_val = train_test_split(
            idx_sub, train_size=6000, random_state=seed, stratify=full_y.numpy()[idx_sub]
        )
        t_idx, _ = train_test_split(
            np.arange(len(test_y)), train_size=2000, random_state=seed, stratify=test_y.numpy()
        )
        test_x_01 = test_x_01[t_idx]
        test_y = test_y[t_idx]
    else:
        idx_all = np.arange(len(full_y))
        idx_tr, idx_val = train_test_split(
            idx_all, train_size=54000, test_size=6000, random_state=seed, stratify=full_y.numpy()
        )

    X_train = _normalize_pixels(full_x_01[idx_tr]).view(len(idx_tr), -1)
    y_train = full_y[idx_tr]
    X_val = _normalize_pixels(full_x_01[idx_val]).view(len(idx_val), -1)
    y_val = full_y[idx_val]
    X_test = _normalize_pixels(test_x_01).view(len(test_y), -1)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": test_y,
        "test_x_01": test_x_01,
    }


def build_generalization_test_sets(
    test_x_01: torch.Tensor,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    [MY IMPLEMENTATION]
    Construct shifted / corrupted test sets from clean [0, 1] test images (never
    seen during training):
    - clean:           unperturbed test set
    - noise_0.10/0.25/0.40: additive Gaussian noise in [0, 1] pixel space, clamped
    - rot_15 / rot_30: random rotation in [-deg, +deg]
    - bright_contrast: contrast * 1.4 + brightness shift +0.20, clamped to [0, 1]
    """
    set_seed(seed)
    sets: Dict[str, torch.Tensor] = {
        "clean": _normalize_pixels(test_x_01).view(test_x_01.size(0), -1)
    }

    for sigma in (0.10, 0.25, 0.40):
        noisy = torch.clamp(test_x_01 + sigma * torch.randn_like(test_x_01), 0.0, 1.0)
        sets[f"noise_{sigma:.2f}"] = _normalize_pixels(noisy).view(test_x_01.size(0), -1)

    for max_deg in (15, 30):
        angles = np.random.uniform(-max_deg, max_deg, size=test_x_01.size(0))
        rot_imgs = torch.empty_like(test_x_01)
        for i in range(test_x_01.size(0)):
            rot_imgs[i] = TF.rotate(test_x_01[i].unsqueeze(0), float(angles[i])).squeeze(0)
        sets[f"rot_{max_deg}"] = _normalize_pixels(rot_imgs).view(test_x_01.size(0), -1)

    bc_imgs = torch.clamp((test_x_01 - 0.5) * 1.4 + 0.5 + 0.20, 0.0, 1.0)
    sets["bright_contrast"] = _normalize_pixels(bc_imgs).view(test_x_01.size(0), -1)

    return sets


# ==============================================================================
# 2. TRAINING & DISTILLATION LOOPS
# ==============================================================================

def train_supervised(
    model: ConfigurableMLP,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    masks: Optional[Dict[int, torch.Tensor]] = None,
    record_curves: bool = False,
    curve_tag: str = "",
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """
    [MY IMPLEMENTATION]
    Train or fine-tune a ConfigurableMLP with Adam (`lr=1e-3`) using cross-entropy.
    If `masks` is provided (unstructured pruning), re-applies masks after each step
    so pruned weights stay strictly zero.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    curves: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            if masks is not None:
                with torch.no_grad():
                    for idx, layer in enumerate(model.layers):
                        layer.weight.mul_(masks[idx].to(layer.weight.dtype))
            running_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        if record_curves:
            val_q = evaluate_quality(model, X_val, y_val, device)
            curves.append({
                "tag": curve_tag,
                "epoch": epoch,
                "train_loss": round(running_loss / max(1, n_seen), 6),
                "val_accuracy": val_q["accuracy"],
                "val_nll": val_q["nll"],
            })

    train_time = time.perf_counter() - t0
    val_q = evaluate_quality(model, X_val, y_val, device)
    return val_q["accuracy"], round(train_time, 4), curves


def train_distilled(
    student: ConfigurableMLP,
    teacher: ConfigurableMLP,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    record_curves: bool = False,
    curve_tag: str = "",
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """
    [MY IMPLEMENTATION]
    Train `student` using Knowledge Distillation from frozen `teacher`.
    """
    student.to(device)
    teacher.to(device)
    teacher.eval()
    prev_req_grad = [p.requires_grad for p in teacher.parameters()]
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    curves: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for epoch in range(1, epochs + 1):
            student.train()
            running_loss = 0.0
            n_seen = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.no_grad():
                    t_logits = teacher(xb)
                optimizer.zero_grad(set_to_none=True)
                s_logits = student(xb)
                loss = distillation_loss(
                    s_logits, t_logits, yb, temperature=temperature, alpha=alpha
                )
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * xb.size(0)
                n_seen += xb.size(0)

            if record_curves:
                val_q = evaluate_quality(student, X_val, y_val, device)
                curves.append({
                    "tag": curve_tag,
                    "epoch": epoch,
                    "train_loss": round(running_loss / max(1, n_seen), 6),
                    "val_accuracy": val_q["accuracy"],
                    "val_nll": val_q["nll"],
                })
    finally:
        for p, rg in zip(teacher.parameters(), prev_req_grad):
            p.requires_grad_(rg)

    train_time = time.perf_counter() - t0
    val_q = evaluate_quality(student, X_val, y_val, device)
    return val_q["accuracy"], round(train_time, 4), curves


def _record_row(
    experiment: str,
    method: str,
    width_fraction: float,
    seed: int,
    model: ConfigurableMLP,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    val_acc: float,
    train_time: float,
    device: torch.device,
    lat_warmup: int,
    lat_repeats: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate quality + efficiency and return one tidy benchmark dictionary."""
    q = evaluate_quality(model, X_test, y_test, device)
    eff = profile_model_efficiency(model, device=device, warmup=lat_warmup, repeats=lat_repeats)
    row: Dict[str, Any] = {
        "experiment": experiment,
        "method": method,
        "width_fraction": width_fraction,
        "hidden_dims": str(model.hidden_dims),
        "seed": seed,
        "val_accuracy": round(val_acc, 6),
        "train_time_sec": train_time,
    }
    row.update(q)
    row.update(eff)
    if extra:
        row.update(extra)
    return row


# ==============================================================================
# 3. MAIN EXPERIMENT SUITE
# ==============================================================================

def run_all_experiments(
    mode: str = "quick",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Execute all Section 1 experiments and save CSVs in `out_dir`:
    - quick:  1 seed, 6k train, 5 train epochs / 3 FT epochs (~1-2 min)
    - medium: 3 seeds, 54k train, 12 train epochs / 5 FT epochs (~10-20 min)
    - full:   3 seeds, 54k train, 20 train epochs / 8 FT epochs (longest)
    """
    os.makedirs(out_dir, exist_ok=True)

    if mode == "quick":
        seeds = [base_seed]
        train_epochs, ft_epochs, sparse_ft_epochs = 5, 3, 2
        lat_warmup, lat_repeats = 3, 15
        kd_grid_T = [1.0, 4.0, 8.0]
        kd_grid_alpha = [0.1, 0.5, 0.9]
    elif mode == "medium":
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs, sparse_ft_epochs = 12, 5, 4
        lat_warmup, lat_repeats = 5, 25
        kd_grid_T = [1.0, 2.0, 4.0, 8.0]
        kd_grid_alpha = [0.1, 0.5, 0.9]
    else:  # full
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs, sparse_ft_epochs = 20, 8, 6
        lat_warmup, lat_repeats = 10, 50
        kd_grid_T = [1.0, 2.0, 4.0, 8.0]
        kd_grid_alpha = [0.1, 0.5, 0.9]

    print(f"[1/6] Loading Fashion-MNIST splits (mode={mode})...", flush=True)
    data = load_fashion_mnist_splits(data_dir="data", mode=mode, seed=base_seed)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    gen_sets = build_generalization_test_sets(data["test_x_01"], seed=base_seed)

    width_fractions = [0.50, 0.25, 0.10, 0.05]
    sparsities = [0.50, 0.70, 0.90, 0.95, 0.99]
    ft_epoch_list = [1, 3, 6] if mode == "quick" else [1, 3, 6, 10]

    # Count total training/pruning runs for live progress + ETA
    total_runs = len(seeds) * (
        1                       # teacher (100%)
        + len(width_fractions) * 4  # scratch, pruned_l2_ft, distilled, pruned_distilled
        + len(sparsities)       # unstructured sparsity sweep
        + len(kd_grid_T) * len(kd_grid_alpha)  # KD (T, alpha) grid on 25% student
        + len(ft_epoch_list)    # fine-tuning epochs study on 25% pruned
        + 6                     # ablations (25% & 10%: no_ft, random_ft, soft_only)
    )
    prog = {"done": 0, "t0": time.perf_counter()}

    def _log(stage: str, label: str, seed_v: int) -> None:
        prog["done"] += 1
        d = prog["done"]
        el = time.perf_counter() - prog["t0"]
        pct = 100.0 * d / max(1, total_runs)
        if d >= 2 and el > 0:
            eta_s = (el / d) * max(0, total_runs - d)
            m, s = divmod(int(eta_s), 60)
            eta_str = f"{m}m{s:02d}s"
        else:
            eta_str = "..."
        print(
            f"  [{d:3d}/{total_runs} | {pct:5.1f}% | ETA {eta_str}] {stage:14s} | {label:24s} | seed={seed_v}",
            flush=True,
        )

    main_rows: List[Dict[str, Any]] = []
    sparse_rows: List[Dict[str, Any]] = []
    kd_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    gen_rows: List[Dict[str, Any]] = []

    for s_idx, seed in enumerate(seeds):
        is_first_seed = (s_idx == 0)

        # --------------------------------------------------------------
        # 1. Train Teacher (100% width: 784-1024-512-256-10)
        # --------------------------------------------------------------
        _log("teacher", "width=100%", seed)
        set_seed(seed)
        teacher = build_student_by_width(1.0)
        t_val_acc, t_time, t_curves = train_supervised(
            teacher, X_tr, y_tr, X_val, y_val,
            epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
            record_curves=is_first_seed, curve_tag="teacher_100%",
        )
        curve_rows.extend(t_curves)
        main_rows.append(
            _record_row(
                "main_sweep", "teacher", 1.0, seed, teacher, X_te, y_te,
                t_val_acc, t_time, device, lat_warmup, lat_repeats,
            )
        )
        # Generalization for teacher
        for shift_name, x_shift in gen_sets.items():
            gq = evaluate_quality(teacher, x_shift, y_te, device)
            gen_rows.append({
                "method": "teacher", "width_fraction": 1.0, "seed": seed,
                "shift": shift_name, **gq,
            })

        # Unstructured sparsity 0% baseline (teacher copy)
        sparse_rows.append(
            _record_row(
                "unstructured", "unstructured_ft", 1.0, seed, teacher, X_te, y_te,
                t_val_acc, 0.0, device, lat_warmup, lat_repeats,
                extra={"target_sparsity": 0.0, "zero_shot_acc": main_rows[-1]["accuracy"]},
            )
        )

        # --------------------------------------------------------------
        # 2. Width Fractions: Scratch, Pruned+FT, Distilled, Prune+Distill
        # --------------------------------------------------------------
        for wf in width_fractions:
            # 2a. Student from scratch
            _log("scratch", f"width={int(wf*100)}%", seed)
            set_seed(seed)
            s_scratch = build_student_by_width(wf)
            rec = is_first_seed and wf in (0.25, 0.10, 0.05)
            v_acc, tr_t, c_list = train_supervised(
                s_scratch, X_tr, y_tr, X_val, y_val,
                epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
                record_curves=rec, curve_tag=f"scratch_{int(wf*100)}%",
            )
            curve_rows.extend(c_list)
            main_rows.append(
                _record_row(
                    "main_sweep", "scratch", wf, seed, s_scratch, X_te, y_te,
                    v_acc, tr_t, device, lat_warmup, lat_repeats,
                )
            )
            for shift_name, x_shift in gen_sets.items():
                gq = evaluate_quality(s_scratch, x_shift, y_te, device)
                gen_rows.append({
                    "method": "scratch", "width_fraction": wf, "seed": seed,
                    "shift": shift_name, **gq,
                })

            # 2b. Structured L2 pruning + fine-tune
            _log("prune_l2_ft", f"width={int(wf*100)}%", seed)
            set_seed(seed)
            s_pruned, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="l2", seed=seed)
            v_acc, ft_t, _ = train_supervised(
                s_pruned, X_tr, y_tr, X_val, y_val,
                epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
            )
            main_rows.append(
                _record_row(
                    "main_sweep", "pruned_l2_ft", wf, seed, s_pruned, X_te, y_te,
                    v_acc, ft_t, device, lat_warmup, lat_repeats,
                )
            )
            for shift_name, x_shift in gen_sets.items():
                gq = evaluate_quality(s_pruned, x_shift, y_te, device)
                gen_rows.append({
                    "method": "pruned_l2_ft", "width_fraction": wf, "seed": seed,
                    "shift": shift_name, **gq,
                })

            # 2c. Knowledge Distillation (T=4, alpha=0.5)
            _log("distilled", f"width={int(wf*100)}%", seed)
            set_seed(seed)
            s_kd = build_student_by_width(wf)
            v_acc, kd_t, c_list = train_distilled(
                s_kd, teacher, X_tr, y_tr, X_val, y_val,
                temperature=4.0, alpha=0.5, epochs=train_epochs,
                batch_size=256, lr=1e-3, device=device,
                record_curves=rec, curve_tag=f"distilled_{int(wf*100)}%",
            )
            curve_rows.extend(c_list)
            main_rows.append(
                _record_row(
                    "main_sweep", "distilled", wf, seed, s_kd, X_te, y_te,
                    v_acc, kd_t, device, lat_warmup, lat_repeats,
                )
            )
            for shift_name, x_shift in gen_sets.items():
                gq = evaluate_quality(s_kd, x_shift, y_te, device)
                gen_rows.append({
                    "method": "distilled", "width_fraction": wf, "seed": seed,
                    "shift": shift_name, **gq,
                })

            # 2d. Combined: Structured L2 prune then Distill
            _log("prune+distill", f"width={int(wf*100)}%", seed)
            set_seed(seed)
            s_pd, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="l2", seed=seed)
            v_acc, pd_t, _ = train_distilled(
                s_pd, teacher, X_tr, y_tr, X_val, y_val,
                temperature=4.0, alpha=0.5, epochs=ft_epochs,
                batch_size=256, lr=5e-4, device=device,
            )
            main_rows.append(
                _record_row(
                    "main_sweep", "pruned_distilled", wf, seed, s_pd, X_te, y_te,
                    v_acc, pd_t, device, lat_warmup, lat_repeats,
                )
            )
            for shift_name, x_shift in gen_sets.items():
                gq = evaluate_quality(s_pd, x_shift, y_te, device)
                gen_rows.append({
                    "method": "pruned_distilled", "width_fraction": wf, "seed": seed,
                    "shift": shift_name, **gq,
                })

        # --------------------------------------------------------------
        # 3. Unstructured Magnitude Pruning Sweep (50..99%)
        # --------------------------------------------------------------
        for sp in sparsities:
            _log("unstructured", f"sparsity={int(sp*100)}%", seed)
            set_seed(seed)
            u_model, u_masks = unstructured_prune_mlp(teacher, sparsity=sp)
            zs_q = evaluate_quality(u_model, X_te, y_te, device)
            v_acc, u_t, _ = train_supervised(
                u_model, X_tr, y_tr, X_val, y_val,
                epochs=sparse_ft_epochs, batch_size=256, lr=5e-4, device=device,
                masks=u_masks,
            )
            sparse_rows.append(
                _record_row(
                    "unstructured", "unstructured_ft", 1.0, seed, u_model, X_te, y_te,
                    v_acc, u_t, device, lat_warmup, lat_repeats,
                    extra={"target_sparsity": sp, "zero_shot_acc": zs_q["accuracy"]},
                )
            )

        # --------------------------------------------------------------
        # 4. KD Parameter Study (T x alpha grid on 25% student) + FT epochs
        # --------------------------------------------------------------
        for temp in kd_grid_T:
            for alpha_v in kd_grid_alpha:
                _log("kd_param", f"T={temp}, alpha={alpha_v}", seed)
                set_seed(seed)
                s_grid = build_student_by_width(0.25)
                v_acc, g_t, _ = train_distilled(
                    s_grid, teacher, X_tr, y_tr, X_val, y_val,
                    temperature=temp, alpha=alpha_v, epochs=train_epochs,
                    batch_size=256, lr=1e-3, device=device,
                )
                kd_rows.append(
                    _record_row(
                        "kd_grid", "distilled", 0.25, seed, s_grid, X_te, y_te,
                        v_acc, g_t, device, lat_warmup, lat_repeats,
                        extra={"temperature": temp, "alpha": alpha_v, "ft_epochs": train_epochs},
                    )
                )

        for n_ft in ft_epoch_list:
            _log("ft_epochs", f"width=25%, ft_ep={n_ft}", seed)
            set_seed(seed)
            s_ft, _ = structured_prune_mlp(teacher, keep_fraction=0.25, criterion="l2", seed=seed)
            v_acc, f_t, _ = train_supervised(
                s_ft, X_tr, y_tr, X_val, y_val,
                epochs=n_ft, batch_size=256, lr=5e-4, device=device,
            )
            kd_rows.append(
                _record_row(
                    "ft_epochs_study", "pruned_l2_ft", 0.25, seed, s_ft, X_te, y_te,
                    v_acc, f_t, device, lat_warmup, lat_repeats,
                    extra={"temperature": 0.0, "alpha": 1.0, "ft_epochs": n_ft},
                )
            )

        # --------------------------------------------------------------
        # 5. Ablations at width=25% and width=10%
        # --------------------------------------------------------------
        for wf in (0.25, 0.10):
            # Pruned L2 NO fine-tuning
            _log("ablation", f"no_ft w={int(wf*100)}%", seed)
            s_noft, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="l2", seed=seed)
            val_q_noft = evaluate_quality(s_noft, X_val, y_val, device)
            ablation_rows.append(
                _record_row(
                    "ablation", "pruned_l2_no_ft", wf, seed, s_noft, X_te, y_te,
                    val_q_noft["accuracy"], 0.0, device, lat_warmup, lat_repeats,
                )
            )

            # Pruned RANDOM + fine-tuning
            _log("ablation", f"rand_ft w={int(wf*100)}%", seed)
            set_seed(seed)
            s_rand, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="random", seed=seed)
            v_acc, r_t, _ = train_supervised(
                s_rand, X_tr, y_tr, X_val, y_val,
                epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
            )
            ablation_rows.append(
                _record_row(
                    "ablation", "pruned_random_ft", wf, seed, s_rand, X_te, y_te,
                    v_acc, r_t, device, lat_warmup, lat_repeats,
                )
            )

            # Soft targets ONLY (alpha=0.0, T=4.0)
            _log("ablation", f"soft_only w={int(wf*100)}%", seed)
            set_seed(seed)
            s_soft = build_student_by_width(wf)
            v_acc, so_t, _ = train_distilled(
                s_soft, teacher, X_tr, y_tr, X_val, y_val,
                temperature=4.0, alpha=0.0, epochs=train_epochs,
                batch_size=256, lr=1e-3, device=device,
            )
            ablation_rows.append(
                _record_row(
                    "ablation", "distilled_soft_only", wf, seed, s_soft, X_te, y_te,
                    v_acc, so_t, device, lat_warmup, lat_repeats,
                )
            )

    # Also copy matching main_sweep rows (scratch, pruned_l2_ft, distilled, pruned_distilled)
    # at 25% and 10% into ablation_rows for a unified ablation table!
    main_df = pd.DataFrame(main_rows)
    for r in main_rows:
        if r["width_fraction"] in (0.25, 0.10) and r["method"] in (
            "scratch", "pruned_l2_ft", "distilled", "pruned_distilled"
        ):
            r_copy = copy.deepcopy(r)
            r_copy["experiment"] = "ablation"
            ablation_rows.append(r_copy)

    # Compute smallest model within 1% and 2% of teacher mean accuracy
    threshold_rows = _compute_threshold_rows(main_df)

    dfs = {
        "compression_main": main_df,
        "unstructured_sparsity": pd.DataFrame(sparse_rows),
        "kd_param_study": pd.DataFrame(kd_rows),
        "ablations": pd.DataFrame(ablation_rows),
        "learning_curves": pd.DataFrame(curve_rows),
        "generalization": pd.DataFrame(gen_rows),
        "smallest_within_threshold": pd.DataFrame(threshold_rows),
    }
    for name, df in dfs.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

    return dfs


def _compute_threshold_rows(main_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    [MY IMPLEMENTATION]
    Compute smallest compressed student within 1% and 2% of a reference teacher:
    1. Legacy test-selected rows against original `teacher` (preserved for backwards compat).
    2. Validation-selected rows (`val_accuracy` chooses model, then TEST accuracy is reported)
       against original `teacher`.
    3. Validation-selected rows against the `strongest_teacher`
       (max mean val_accuracy among `teacher`, `teacher_finetuned`, `teacher_long`).
    """
    teacher_methods = {"teacher", "teacher_finetuned", "teacher_long"}
    summary_main = (
        main_df.groupby(["method", "width_fraction"], as_index=False)
        .agg(
            val_mean=("val_accuracy", "mean"),
            val_std=("val_accuracy", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            params=("total_params", "first"),
            size_mb=("size_mb", "first"),
            lat_b1=("latency_b1_ms", "mean"),
            lat_b1_iqr=("latency_b1_iqr_ms", "mean"),
            lat_b256=("latency_b256_ms", "mean"),
            lat_b256_iqr=("latency_b256_iqr_ms", "mean"),
        )
    )
    teacher_params = int(summary_main[summary_main["method"] == "teacher"]["params"].iloc[0])
    students = summary_main[~summary_main["method"].isin(teacher_methods)]
    teachers_df = summary_main[summary_main["method"].isin(teacher_methods)]

    def _pick_rows(
        ref_label: str,
        select_col: str,
        ref_score: float,
        ref_test_acc: float,
        ref_val_acc: float,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for tol in (0.01, 0.02):
            cands = students[students[select_col] >= ref_score - tol].sort_values(
                ["params", select_col], ascending=[True, False]
            )
            if not cands.empty:
                best = cands.iloc[0]
                rows.append({
                    "selection_basis": f"{select_col}_vs_{ref_label}",
                    "tolerance": f"within_{int(tol*100)}pct",
                    "reference_teacher": ref_label,
                    "teacher_val_acc": round(ref_val_acc, 6),
                    "teacher_acc": round(ref_test_acc, 6),
                    "method": best["method"],
                    "width_fraction": best["width_fraction"],
                    "val_acc_mean": round(float(best["val_mean"]), 6),
                    "val_acc_std": round(float(best["val_std"]) if pd.notna(best["val_std"]) else 0.0, 6),
                    "acc_mean": round(float(best["acc_mean"]), 6),
                    "acc_std": round(float(best["acc_std"]) if pd.notna(best["acc_std"]) else 0.0, 6),
                    "total_params": int(best["params"]),
                    "compression_ratio": round(teacher_params / int(best["params"]), 2),
                    "size_mb": round(float(best["size_mb"]), 4),
                    "latency_b1_ms": round(float(best["lat_b1"]), 4),
                    "latency_b1_iqr_ms": round(float(best["lat_b1_iqr"]), 4),
                    "latency_b256_ms": round(float(best["lat_b256"]), 4),
                    "latency_b256_iqr_ms": round(float(best["lat_b256_iqr"]), 4),
                })
            else:
                rows.append({
                    "selection_basis": f"{select_col}_vs_{ref_label}",
                    "tolerance": f"within_{int(tol*100)}pct",
                    "reference_teacher": ref_label,
                    "teacher_val_acc": round(ref_val_acc, 6),
                    "teacher_acc": round(ref_test_acc, 6),
                    "method": "none_met_threshold",
                    "width_fraction": float("nan"),
                    "val_acc_mean": float("nan"),
                    "val_acc_std": float("nan"),
                    "acc_mean": float("nan"),
                    "acc_std": float("nan"),
                    "total_params": 0,
                    "compression_ratio": float("nan"),
                    "size_mb": float("nan"),
                    "latency_b1_ms": float("nan"),
                    "latency_b1_iqr_ms": float("nan"),
                    "latency_b256_ms": float("nan"),
                    "latency_b256_iqr_ms": float("nan"),
                })
        return rows

    orig_t = teachers_df[teachers_df["method"] == "teacher"].iloc[0]
    out: List[Dict[str, Any]] = []
    # 1. Original test-selected thresholds vs teacher
    out.extend(_pick_rows("teacher", "acc_mean", float(orig_t["acc_mean"]), float(orig_t["acc_mean"]), float(orig_t["val_mean"])))
    # 2. Validation-selected thresholds vs original teacher
    out.extend(_pick_rows("teacher", "val_mean", float(orig_t["val_mean"]), float(orig_t["acc_mean"]), float(orig_t["val_mean"])))

    # 3. Validation-selected thresholds vs strongest teacher (max val_mean across teacher controls)
    strongest = teachers_df.sort_values("val_mean", ascending=False).iloc[0]
    strongest_label = f"strongest_teacher({strongest['method']})"
    out.extend(
        _pick_rows(
            strongest_label,
            "val_mean",
            float(strongest["val_mean"]),
            float(strongest["acc_mean"]),
            float(strongest["val_mean"]),
        )
    )
    return out


def run_teacher_controls(
    mode: str = "medium",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Run ONLY the two teacher control experiments across 3 seeds on the exact same
    data splits without touching any existing student/pruning/sparsity results:
      a) `teacher_finetuned`: trained teacher + same extra FT epochs and lr (5e-4)
         that pruned models received.
      b) `teacher_long`: teacher trained from init for 20 epochs (full-mode length).
    Appends new rows to `results/compression_main.csv` and updates
    `results/smallest_within_threshold.csv`.
    """
    main_csv = os.path.join(out_dir, "compression_main.csv")
    if not os.path.exists(main_csv):
        raise FileNotFoundError(f"Expected existing benchmark file at {main_csv}")

    existing_df = pd.read_csv(main_csv)

    if mode == "quick":
        seeds = [base_seed]
        train_epochs, ft_epochs = 5, 3
        lat_warmup, lat_repeats = 3, 15
    elif mode == "medium":
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs = 12, 5
        lat_warmup, lat_repeats = 5, 25
    else:
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs = 20, 8
        lat_warmup, lat_repeats = 10, 50

    print(f"[Controls] Loading exact Fashion-MNIST splits (mode={mode})...", flush=True)
    data = load_fashion_mnist_splits(data_dir="data", mode=mode, seed=base_seed)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    control_rows: List[Dict[str, Any]] = []
    total_runs = len(seeds) * 2
    done = 0
    t0 = time.perf_counter()

    for seed in seeds:
        # Step 1: Reproduce exact 12-epoch teacher from seed on same data split
        set_seed(seed)
        teacher = build_student_by_width(1.0)
        t_val_acc, t_time, _ = train_supervised(
            teacher, X_tr, y_tr, X_val, y_val,
            epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
        )
        t_q = evaluate_quality(teacher, X_te, y_te, device)
        orig_row = existing_df[(existing_df["method"] == "teacher") & (existing_df["seed"] == seed)]
        if not orig_row.empty:
            prev_acc = float(orig_row["accuracy"].iloc[0])
            print(
                f"  [verify] seed={seed} base teacher acc={t_q['accuracy']:.6f} "
                f"(existing CSV={prev_acc:.6f}, diff={abs(t_q['accuracy'] - prev_acc):.6f})",
                flush=True,
            )

        # Step 2a: teacher_finetuned (same extra FT epochs + lr=5e-4 as pruned models)
        done += 1
        set_seed(seed)
        t_ft = copy.deepcopy(teacher)
        ft_val_acc, ft_time, _ = train_supervised(
            t_ft, X_tr, y_tr, X_val, y_val,
            epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
        )
        row_ft = _record_row(
            "teacher_control", "teacher_finetuned", 1.0, seed, t_ft, X_te, y_te,
            ft_val_acc, round(t_time + ft_time, 4), device, lat_warmup, lat_repeats,
        )
        control_rows.append(row_ft)
        el = time.perf_counter() - t0
        eta = (el / done) * (total_runs - done)
        print(
            f"  [{done}/{total_runs} | ETA {int(eta)}s] teacher_finetuned | seed={seed} | "
            f"val={row_ft['val_accuracy']*100:.2f}% | test={row_ft['accuracy']*100:.2f}%",
            flush=True,
        )

        # Step 2b: teacher_long (trained from scratch for 20 epochs, full-mode length)
        done += 1
        set_seed(seed)
        t_long = build_student_by_width(1.0)
        long_val_acc, long_time, _ = train_supervised(
            t_long, X_tr, y_tr, X_val, y_val,
            epochs=20, batch_size=256, lr=1e-3, device=device,
        )
        row_long = _record_row(
            "teacher_control", "teacher_long", 1.0, seed, t_long, X_te, y_te,
            long_val_acc, long_time, device, lat_warmup, lat_repeats,
        )
        control_rows.append(row_long)
        el = time.perf_counter() - t0
        eta = (el / done) * (total_runs - done)
        print(
            f"  [{done}/{total_runs} | ETA {int(eta)}s] teacher_long      | seed={seed} | "
            f"val={row_long['val_accuracy']*100:.2f}% | test={row_long['accuracy']*100:.2f}%",
            flush=True,
        )

    # Preserve all prior rows verbatim; replace only previous teacher_control rows if re-run
    preserved_df = existing_df[~existing_df["method"].isin(["teacher_finetuned", "teacher_long"])]
    updated_main_df = pd.concat([preserved_df, pd.DataFrame(control_rows)], ignore_index=True)
    updated_main_df.to_csv(main_csv, index=False)

    threshold_df = pd.DataFrame(_compute_threshold_rows(updated_main_df))
    threshold_df.to_csv(os.path.join(out_dir, "smallest_within_threshold.csv"), index=False)

    return {
        "compression_main": updated_main_df,
        "smallest_within_threshold": threshold_df,
    }


def run_followup_experiments(
    mode: str = "medium",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Run targeted follow-up experiments WITHOUT changing any existing result rows:
      1. Single-session interleaved latency benchmark (5 randomized rounds) across
         teacher, teacher_finetuned, teacher_long, width students (scratch, pruned_l2_ft,
         distilled, pruned_distilled), and unstructured sparsity models ->
         results/latency_single_session.csv + results/latency_single_session_summary.csv.
      2. Generalization evaluation of `teacher_finetuned` across all 3 seeds ->
         appends new rows to results/generalization.csv.
      3. Open 5%-width hypotheses across 3 seeds ->
         (a) pruned_l2_ft with 20 fine-tuning epochs (instead of 5)
         (b) distillation at 5% width across T in {2,4,8} and alpha in {0.1,0.5,0.9}
         appends new rows to results/kd_param_study.csv.
    """
    from measure import count_parameters, measure_inference_latency_ms

    main_csv = os.path.join(out_dir, "compression_main.csv")
    gen_csv = os.path.join(out_dir, "generalization.csv")
    kd_csv = os.path.join(out_dir, "kd_param_study.csv")
    if not (os.path.exists(main_csv) and os.path.exists(gen_csv) and os.path.exists(kd_csv)):
        raise FileNotFoundError("Existing CSVs in results/ must exist before running --followup.")

    existing_main = pd.read_csv(main_csv)
    existing_gen = pd.read_csv(gen_csv)
    existing_kd = pd.read_csv(kd_csv)

    if mode == "quick":
        seeds = [base_seed]
        train_epochs, ft_epochs = 5, 3
        lat_warmup, lat_repeats, n_rounds = 3, 15, 3
    elif mode == "medium":
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs = 12, 5
        lat_warmup, lat_repeats, n_rounds = 5, 25, 5
    else:
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        train_epochs, ft_epochs = 20, 8
        lat_warmup, lat_repeats, n_rounds = 10, 50, 5

    print(f"[Followup 1/4] Loading Fashion-MNIST splits & generalization sets (mode={mode})...", flush=True)
    data = load_fashion_mnist_splits(data_dir="data", mode=mode, seed=base_seed)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    gen_sets = build_generalization_test_sets(data["test_x_01"], seed=base_seed)

    new_gen_rows: List[Dict[str, Any]] = []
    new_kd_rows: List[Dict[str, Any]] = []

    kd_T_list = [2.0, 4.0, 8.0]
    kd_alpha_list = [0.1, 0.5, 0.9]
    total_hyp_steps = len(seeds) * (2 + 1 + len(kd_T_list) * len(kd_alpha_list))
    prog = {"done": 0, "t0": time.perf_counter()}

    def _log_step(tag: str) -> None:
        prog["done"] += 1
        d = prog["done"]
        el = time.perf_counter() - prog["t0"]
        eta_s = (el / d) * max(0, total_hyp_steps - d) if d >= 2 else 0
        print(f"  [{d:2d}/{total_hyp_steps} | ETA {int(eta_s):3d}s] {tag}", flush=True)

    latency_models: List[Tuple[str, float, float, ConfigurableMLP]] = []

    for seed in seeds:
        # Rebuild exact trained teacher and teacher_finetuned for this seed
        set_seed(seed)
        teacher = build_student_by_width(1.0)
        train_supervised(
            teacher, X_tr, y_tr, X_val, y_val,
            epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
        )
        t_q = evaluate_quality(teacher, X_te, y_te, device)

        set_seed(seed)
        t_ft = copy.deepcopy(teacher)
        train_supervised(
            t_ft, X_tr, y_tr, X_val, y_val,
            epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
        )
        ft_q = evaluate_quality(t_ft, X_te, y_te, device)
        ref_ft = existing_main[(existing_main["method"] == "teacher_finetuned") & (existing_main["seed"] == seed)]
        diff_ft = abs(ft_q["accuracy"] - float(ref_ft["accuracy"].iloc[0])) if not ref_ft.empty else 0.0
        _log_step(f"teacher_finetuned seed={seed} acc={ft_q['accuracy']*100:.2f}% (diff={diff_ft:.6f})")

        # 3. Evaluate teacher_finetuned on all generalization sets
        for shift_name, x_shift in gen_sets.items():
            gq = evaluate_quality(t_ft, x_shift, y_te, device)
            new_gen_rows.append({
                "method": "teacher_finetuned",
                "width_fraction": 1.0,
                "seed": seed,
                "shift": shift_name,
                **gq,
            })

        # Keep seed-42 models for the single-session latency benchmark
        if seed == base_seed:
            latency_models.append(("teacher", 1.0, 0.0, copy.deepcopy(teacher)))
            latency_models.append(("teacher_finetuned", 1.0, 0.0, copy.deepcopy(t_ft)))

            set_seed(seed)
            t_long = build_student_by_width(1.0)
            train_supervised(
                t_long, X_tr, y_tr, X_val, y_val,
                epochs=20, batch_size=256, lr=1e-3, device=device,
            )
            latency_models.append(("teacher_long", 1.0, 0.0, t_long))

            for wf in (0.50, 0.25, 0.10, 0.05):
                set_seed(seed)
                s_sc = build_student_by_width(wf)
                train_supervised(
                    s_sc, X_tr, y_tr, X_val, y_val,
                    epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
                )
                latency_models.append(("scratch", wf, 0.0, s_sc))

                set_seed(seed)
                s_pr, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="l2", seed=seed)
                train_supervised(
                    s_pr, X_tr, y_tr, X_val, y_val,
                    epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
                )
                latency_models.append(("pruned_l2_ft", wf, 0.0, s_pr))

                set_seed(seed)
                s_kd = build_student_by_width(wf)
                train_distilled(
                    s_kd, teacher, X_tr, y_tr, X_val, y_val,
                    temperature=4.0, alpha=0.5, epochs=train_epochs, batch_size=256, lr=1e-3, device=device,
                )
                latency_models.append(("distilled", wf, 0.0, s_kd))

                set_seed(seed)
                s_pd, _ = structured_prune_mlp(teacher, keep_fraction=wf, criterion="l2", seed=seed)
                train_distilled(
                    s_pd, teacher, X_tr, y_tr, X_val, y_val,
                    temperature=4.0, alpha=0.5, epochs=ft_epochs, batch_size=256, lr=5e-4, device=device,
                )
                latency_models.append(("pruned_distilled", wf, 0.0, s_pd))

            for sp in (0.50, 0.70, 0.90, 0.95, 0.99):
                u_m, _ = unstructured_prune_mlp(teacher, sparsity=sp)
                latency_models.append(("unstructured_ft", 1.0, sp, u_m))

        # 4a. Hypothesis (a) at 5% width: pruned_l2_ft with 20 fine-tuning epochs
        set_seed(seed)
        s_5_ft20, _ = structured_prune_mlp(teacher, keep_fraction=0.05, criterion="l2", seed=seed)
        v_acc, f_t, _ = train_supervised(
            s_5_ft20, X_tr, y_tr, X_val, y_val,
            epochs=20, batch_size=256, lr=5e-4, device=device,
        )
        row_20 = _record_row(
            "hyp_5pct_ft_20ep", "pruned_l2_ft", 0.05, seed, s_5_ft20, X_te, y_te,
            v_acc, f_t, device, lat_warmup, lat_repeats,
            extra={"temperature": 0.0, "alpha": 1.0, "ft_epochs": 20},
        )
        new_kd_rows.append(row_20)
        _log_step(f"5% pruned_l2_ft (20 ep) seed={seed} acc={row_20['accuracy']*100:.2f}%")

        # 4b. Hypothesis (b) at 5% width: KD sweep across (T, alpha)
        for temp in kd_T_list:
            for alpha_v in kd_alpha_list:
                set_seed(seed)
                s_5_kd = build_student_by_width(0.05)
                v_acc, g_t, _ = train_distilled(
                    s_5_kd, teacher, X_tr, y_tr, X_val, y_val,
                    temperature=temp, alpha=alpha_v, epochs=train_epochs,
                    batch_size=256, lr=1e-3, device=device,
                )
                row_kd = _record_row(
                    "hyp_5pct_kd_grid", "distilled", 0.05, seed, s_5_kd, X_te, y_te,
                    v_acc, g_t, device, lat_warmup, lat_repeats,
                    extra={"temperature": temp, "alpha": alpha_v, "ft_epochs": train_epochs},
                )
                new_kd_rows.append(row_kd)
                _log_step(f"5% KD T={temp:.0f}, alpha={alpha_v:.1f} seed={seed} acc={row_kd['accuracy']*100:.2f}%")

    # 1. Single-session interleaved multi-round latency measurement
    print(f"[Followup 2/4] Running single-session interleaved latency ({n_rounds} rounds x {len(latency_models)} models)...", flush=True)
    lat_rows: List[Dict[str, Any]] = []
    rng = random.Random(base_seed + 999)
    for r_idx in range(1, n_rounds + 1):
        shuffled = list(latency_models)
        rng.shuffle(shuffled)
        for order_idx, (m_name, wf, sp, mdl) in enumerate(shuffled):
            p_tot, p_nz = count_parameters(mdl)
            b1_med, b1_iqr = measure_inference_latency_ms(
                mdl, batch_size=1, device=device, warmup=lat_warmup, repeats=lat_repeats
            )
            b256_med, b256_iqr = measure_inference_latency_ms(
                mdl, batch_size=256, device=device, warmup=lat_warmup, repeats=lat_repeats
            )
            lat_rows.append({
                "round": r_idx,
                "order_idx": order_idx,
                "method": m_name,
                "width_fraction": wf,
                "target_sparsity": sp,
                "total_params": p_tot,
                "nonzero_params": p_nz,
                "latency_b1_ms": b1_med,
                "latency_b1_iqr_ms": b1_iqr,
                "latency_b256_ms": b256_med,
                "latency_b256_iqr_ms": b256_iqr,
            })

    lat_df = pd.DataFrame(lat_rows)
    lat_df.to_csv(os.path.join(out_dir, "latency_single_session.csv"), index=False)

    # Summarize single-session latency with round-to-round spread & speedup vs teacher_finetuned
    lat_summary = (
        lat_df.groupby(["method", "width_fraction", "target_sparsity", "total_params"], as_index=False)
        .agg(
            b1_median_ms=("latency_b1_ms", "median"),
            b1_mean_ms=("latency_b1_ms", "mean"),
            b1_std_ms=("latency_b1_ms", "std"),
            b1_min_ms=("latency_b1_ms", "min"),
            b1_max_ms=("latency_b1_ms", "max"),
            b1_iqr_mean_ms=("latency_b1_iqr_ms", "mean"),
            b256_median_ms=("latency_b256_ms", "median"),
            b256_mean_ms=("latency_b256_ms", "mean"),
            b256_std_ms=("latency_b256_ms", "std"),
            b256_min_ms=("latency_b256_ms", "min"),
            b256_max_ms=("latency_b256_ms", "max"),
            b256_iqr_mean_ms=("latency_b256_iqr_ms", "mean"),
        )
    )
    lat_summary["b1_round_spread_ms"] = (lat_summary["b1_max_ms"] - lat_summary["b1_min_ms"]).round(4)
    lat_summary["b256_round_spread_ms"] = (lat_summary["b256_max_ms"] - lat_summary["b256_min_ms"]).round(4)
    ref_b256 = float(
        lat_summary[lat_summary["method"] == "teacher_finetuned"]["b256_median_ms"].iloc[0]
    )
    lat_summary["speedup_b256_vs_teacher_finetuned"] = (ref_b256 / lat_summary["b256_median_ms"]).round(2)
    lat_summary.to_csv(os.path.join(out_dir, "latency_single_session_summary.csv"), index=False)

    # Append new generalization rows cleanly (preserve all prior rows verbatim)
    print("[Followup 3/4] Updating generalization.csv and kd_param_study.csv (appending new rows only)...", flush=True)
    preserved_gen = existing_gen[existing_gen["method"] != "teacher_finetuned"]
    updated_gen = pd.concat([preserved_gen, pd.DataFrame(new_gen_rows)], ignore_index=True)
    updated_gen.to_csv(gen_csv, index=False)

    preserved_kd = existing_kd[~existing_kd["experiment"].isin(["hyp_5pct_ft_20ep", "hyp_5pct_kd_grid"])]
    updated_kd = pd.concat([preserved_kd, pd.DataFrame(new_kd_rows)], ignore_index=True)
    updated_kd.to_csv(kd_csv, index=False)

    return {
        "compression_main": existing_main,
        "unstructured_sparsity": pd.read_csv(os.path.join(out_dir, "unstructured_sparsity.csv")),
        "kd_param_study": updated_kd,
        "ablations": pd.read_csv(os.path.join(out_dir, "ablations.csv")),
        "learning_curves": pd.read_csv(os.path.join(out_dir, "learning_curves.csv")),
        "generalization": updated_gen,
        "smallest_within_threshold": pd.read_csv(os.path.join(out_dir, "smallest_within_threshold.csv")),
        "latency_single_session": lat_df,
        "latency_single_session_summary": lat_summary,
    }
