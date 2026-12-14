"""
experiments.py — Comprehensive Explainability Evaluation Suite for Section 5.

Course: Neural Processing & Systems (B.Tech)
Topic: Can a Neural Network Explain Its Own Predictions?

Datasets:
  1. Fashion-MNIST (Xiao et al., 2017, https://github.com/zalandoresearch/fashion-mnist)
     via torchvision, stratified into train / validation / test splits.
  2. Spurious "Clever Hans" Fashion-MNIST (Pullover class 2 vs Coat class 4):
     adds a 3x3 bright patch at top-left [1:4, 1:4] correlated at p=0.95 / 0.05
     during training, then evaluates on aligned, clean_removed, and reversed test sets.
  3. UCI Breast Cancer Wisconsin (sklearn.datasets.load_breast_cancer) for SHAP,
     LIME, Permutation Importance, and Logistic Regression coefficients.

Modes:
  - quick:  1 seed (42), small subset (6k/1k/2k), N=60 eval images (~1-2 min)
  - medium: 3 seeds (42,43,44), full 60k split (54k/6k/10k), N=200 eval images (~12-22 min)
  - full:   3 seeds, full 60k split, N=300 eval images, more epochs & LIME samples
"""

import contextlib
import copy
import io
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision

from explainers import (
    grad_cam,
    integrated_gradients_attr,
    lime_tabular_explain,
    random_attribution_baseline,
    shap_image_attr,
    shap_tabular_explain,
    vanilla_gradient_saliency,
)
from metrics import (
    cascading_weight_randomization,
    deletion_insertion_auc,
    evaluate_stability,
    mean_std_ci95,
    spearman_rank_corr_batch,
    spurious_patch_mass,
    tabular_topk_deletion_check,
    topk_overlap_batch,
)
from models import (
    DeeperCNN,
    SmallCNN,
    TabularMLP,
    build_interpretable_logistic_regression,
)


FASHION_MEAN = 0.2860
FASHION_STD = 0.3530
FASHION_CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
ZERO_PIXEL_NORM = (0.0 - FASHION_MEAN) / FASHION_STD  # -0.810198...


def set_seed(seed: int) -> None:
    """Fix python, numpy, and torch seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_img(x_01: torch.Tensor) -> torch.Tensor:
    return (x_01 - FASHION_MEAN) / FASHION_STD


# ==============================================================================
# 1. DATASETS (FASHION-MNIST, CLEVER HANS SPURIOUS VARIANT, UCI BREAST CANCER)
# ==============================================================================

def load_fashion_mnist_splits(
    data_dir: str = "data",
    mode: str = "quick",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Load Fashion-MNIST via torchvision and build stratified train / val / test tensors
    of shape (N, 1, 28, 28), plus raw [0, 1] tensors for the spurious-feature variant.
    """
    os.makedirs(data_dir, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        train_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=True)
        test_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True)

    train_x01 = (train_ds.data.float() / 255.0).unsqueeze(1)  # (60000, 1, 28, 28)
    train_y = train_ds.targets.long()
    test_x01 = (test_ds.data.float() / 255.0).unsqueeze(1)    # (10000, 1, 28, 28)
    test_y = test_ds.targets.long()

    if mode == "quick":
        idx_sub, _ = train_test_split(
            np.arange(len(train_y)), train_size=7000, random_state=seed, stratify=train_y.numpy()
        )
        idx_tr, idx_val = train_test_split(
            idx_sub, train_size=6000, random_state=seed, stratify=train_y.numpy()[idx_sub]
        )
        idx_te, _ = train_test_split(
            np.arange(len(test_y)), train_size=2000, random_state=seed, stratify=test_y.numpy()
        )
    else:
        idx_tr, idx_val = train_test_split(
            np.arange(len(train_y)), train_size=54000, test_size=6000,
            random_state=seed, stratify=train_y.numpy()
        )
        idx_te = np.arange(len(test_y))

    X_tr = _norm_img(train_x01[idx_tr])
    y_tr = train_y[idx_tr]
    X_val = _norm_img(train_x01[idx_val])
    y_val = train_y[idx_val]
    X_te = _norm_img(test_x01[idx_te])
    y_te = test_y[idx_te]

    return {
        "X_train": X_tr,
        "y_train": y_tr,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_te,
        "y_test": y_te,
        "train_x01": train_x01[idx_tr],
        "val_x01": train_x01[idx_val],
        "test_x01": test_x01[idx_te],
        "dataset_mean_img": X_tr.mean(dim=0, keepdim=True),  # (1, 1, 28, 28)
    }


def _apply_corner_patch(x01: torch.Tensor, mask_bool: torch.Tensor, patch_val: float = 1.0) -> torch.Tensor:
    """[MY IMPLEMENTATION] Set top-left 3x3 patch [1:4, 1:4] to bright intensity."""
    out = x01.clone()
    if mask_bool.any():
        out[mask_bool, :, 1:4, 1:4] = patch_val
    return out


def build_clever_hans_datasets(
    fashion_data: Dict[str, Any],
    seed: int = 42,
    p_pos_train: float = 0.95,
    p_neg_train: float = 0.05,
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Construct binary Clever Hans Fashion-MNIST task: Pullover (class 2 -> label 0)
    vs Coat (class 4 -> label 1).
    At training/validation time (`aligned`): Coat gets 3x3 bright patch [1:4,1:4]
    with p=0.95, Pullover with p=0.05.
    At test time, builds three conditions:
      - aligned:       same 0.95 / 0.05 shortcut correlation
      - clean_removed: 0% patch (shortcut removed)
      - reversed:      reversed 0.05 / 0.95 shortcut correlation
    Also returns unpatched `X_train_clean` / `X_val_clean` for the clean-training ablation.
    """
    rng = np.random.default_rng(seed)

    def _filter_pair(x01: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        keep = (y == 2) | (y == 4)
        xb = x01[keep]
        yb = (y[keep] == 4).long()  # 0 = Pullover, 1 = Coat
        return xb, yb

    tr_x01, tr_y = _filter_pair(fashion_data["train_x01"], fashion_data["y_train"])
    val_x01, val_y = _filter_pair(fashion_data["val_x01"], fashion_data["y_val"])
    te_x01, te_y = _filter_pair(fashion_data["test_x01"], fashion_data["y_test"])

    def _corrupt(x01: torch.Tensor, y: torch.Tensor, p1: float, p0: float) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = np.where(y.numpy() == 1, p1, p0)
        has_patch = torch.tensor(rng.random(len(y)) < probs, dtype=torch.bool)
        return _norm_img(_apply_corner_patch(x01, has_patch)), has_patch

    tr_spur, tr_mask = _corrupt(tr_x01, tr_y, p_pos_train, p_neg_train)
    val_spur, val_mask = _corrupt(val_x01, val_y, p_pos_train, p_neg_train)
    te_aligned, te_al_mask = _corrupt(te_x01, te_y, p_pos_train, p_neg_train)
    te_rev, te_rev_mask = _corrupt(te_x01, te_y, p_neg_train, p_pos_train)

    return {
        "X_train_spur": tr_spur,
        "y_train": tr_y,
        "X_val_spur": val_spur,
        "y_val": val_y,
        "X_train_clean": _norm_img(tr_x01),
        "X_val_clean": _norm_img(val_x01),
        "X_test_aligned": te_aligned,
        "mask_test_aligned": te_al_mask,
        "X_test_clean": _norm_img(te_x01),
        "X_test_reversed": te_rev,
        "mask_test_reversed": te_rev_mask,
        "y_test": te_y,
    }


def load_breast_cancer_splits(seed: int = 42) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Load UCI Breast Cancer Wisconsin via sklearn, create stratified 60/15/25
    train/val/test split, and fit StandardScaler on X_train only (zero leakage).
    """
    ds = load_breast_cancer()
    X = np.asarray(ds.data, dtype=np.float32)
    y = np.asarray(ds.target, dtype=np.int64)
    feature_names = [str(f) for f in ds.feature_names]

    X_trv, X_te, y_trv, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_trv, y_trv, test_size=0.20, random_state=seed, stratify=y_trv
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    return {
        "X_train": X_tr_s,
        "y_train": y_tr,
        "X_val": X_val_s,
        "y_val": y_val,
        "X_test": X_te_s,
        "y_test": y_te,
        "feature_names": feature_names,
    }


# ==============================================================================
# 2. TRAINING & PREDICTION HELPERS
# ==============================================================================

def train_cnn_best_val(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, float, float]:
    """
    [MY IMPLEMENTATION]
    Train CNN with Adam and select the best checkpoint strictly by VALIDATION accuracy.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

        val_acc = evaluate_cnn_accuracy(model, X_val, y_val, device)
        if val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, round(best_val, 6), round(time.perf_counter() - t0, 3)


@torch.no_grad()
def evaluate_cnn_accuracy(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 512,
) -> float:
    """Return classification accuracy on (X, y)."""
    model.eval()
    correct = 0
    total = 0
    for s in range(0, X.size(0), batch_size):
        xb = X[s : s + batch_size].to(device)
        yb = y[s : s + batch_size].to(device)
        preds = model(xb).argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += yb.size(0)
    return float(correct) / max(1, total)


def train_tabular_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 40,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> Tuple[TabularMLP, float]:
    """[MY IMPLEMENTATION] Train TabularMLP on UCI Breast Cancer with val selection."""
    model = TabularMLP(input_dim=X_tr.shape[1], hidden_dims=(64, 32), num_classes=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=32, shuffle=True,
    )
    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    xv = torch.tensor(X_val, device=device)
    yv = torch.tensor(y_val, dtype=torch.long, device=device)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va = float((model(xv).argmax(dim=1) == yv).float().mean().item())
        if va >= best_val:
            best_val = va
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, round(best_val, 6)


# ==============================================================================
# 3. ATTRIBUTION EXTRACTION DISPATCHER
# ==============================================================================

def _compute_image_attrs(
    method: str,
    model: nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor,
    seed: int = 42,
    layer_name: Optional[str] = None,
    shap_bg: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Compute (B, 28, 28) attribution map for a named explainer method."""
    if method == "grad_cam":
        lname = layer_name if layer_name is not None else ("conv3" if isinstance(model, DeeperCNN) else "conv2")
        return grad_cam(model, x, target_class=targets, layer_name=lname, normalize=True)
    elif method == "saliency":
        return vanilla_gradient_saliency(model, x, target_class=targets, use_abs=True)
    elif method == "integrated_gradients":
        base = torch.full((1, 1, x.size(2), x.size(3)), ZERO_PIXEL_NORM, device=x.device)
        return integrated_gradients_attr(
            model, x, target_class=targets, baseline=base, n_steps=24, use_abs=True
        )
    elif method == "random":
        return random_attribution_baseline(x, seed=seed)
    elif method == "shap_image":
        if shap_bg is None:
            shap_bg = x[: min(20, x.size(0))]
        return shap_image_attr(model, x, background=shap_bg, target_class=targets, nsamples=32, use_abs=True)
    else:
        raise ValueError(f"Unknown image explainer method: {method!r}")


# ==============================================================================
# 4. MASTER EXPERIMENT RUNNER
# ==============================================================================

def run_all_experiments(
    mode: str = "quick",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute the complete Section 5 explainability evaluation framework across modes:
      - quick:  1 seed, N=60 images, fewer epochs (~1-2 min)
      - medium: 3 seeds (42,43,44), full dataset, N=200 images (~12-22 min)
      - full:   3 seeds, N=300 images, more epochs & LIME samples
    """
    os.makedirs(out_dir, exist_ok=True)

    if mode == "quick":
        seeds = [base_seed]
        cnn_epochs = 4
        spur_epochs = 4
        n_eval = 60
        n_sanity = 30
        n_shap_img = 16
        n_tab_explain = 25
        lime_default_samples = 200
        lime_study_samples = [100, 300]
        shap_bg_sizes = [10, 30]
        shap_tab_nsamples = 100
        del_steps = 12
    elif mode == "medium":
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        cnn_epochs = 8
        spur_epochs = 8
        n_eval = 200
        n_sanity = 60
        n_shap_img = 40
        n_tab_explain = 60
        lime_default_samples = 500
        lime_study_samples = [100, 300, 500, 1000]
        shap_bg_sizes = [10, 30, 50, 100]
        shap_tab_nsamples = 200
        del_steps = 16
    else:  # full
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        cnn_epochs = 12
        spur_epochs = 10
        n_eval = 300
        n_sanity = 80
        n_shap_img = 60
        n_tab_explain = 100
        lime_default_samples = 1000
        lime_study_samples = [100, 300, 500, 1000]
        shap_bg_sizes = [10, 30, 50, 100]
        shap_tab_nsamples = 300
        del_steps = 20

    print(f"[1/6] Preparing Fashion-MNIST, Clever Hans, and Breast Cancer datasets (mode={mode})...", flush=True)
    fmnist = load_fashion_mnist_splits(data_dir="data", mode=mode, seed=base_seed)
    X_tr, y_tr = fmnist["X_train"], fmnist["y_train"]
    X_val, y_val = fmnist["X_val"], fmnist["y_val"]
    X_te, y_te = fmnist["X_test"], fmnist["y_test"]
    mean_img = fmnist["dataset_mean_img"]

    clever = build_clever_hans_datasets(fmnist, seed=base_seed)
    bc = load_breast_cancer_splits(seed=base_seed)

    # Fixed evaluation subset indices (same test images across seeds for fair consistency comparisons)
    rng_eval = np.random.default_rng(base_seed)
    eval_idx = torch.tensor(rng_eval.choice(len(y_te), size=min(n_eval, len(y_te)), replace=False), dtype=torch.long)
    X_eval = X_te[eval_idx].to(device)
    y_eval_true = y_te[eval_idx].to(device)

    val_idx = torch.tensor(rng_eval.choice(len(y_val), size=min(100, len(y_val)), replace=False), dtype=torch.long)
    X_val_sub = X_val[val_idx].to(device)

    shap_bg_img = X_tr[:50].to(device)

    image_methods = ["grad_cam", "saliency", "integrated_gradients", "random"]
    removal_baselines = ["zero", "blurred", "dataset_mean"]
    noise_levels = [0.05, 0.15, 0.30, 0.50]

    total_blocks = len(seeds) * 6 + 1
    prog = {"done": 0, "t0": time.perf_counter()}

    def _log(msg: str) -> None:
        prog["done"] += 1
        d = prog["done"]
        el = time.perf_counter() - prog["t0"]
        pct = 100.0 * d / max(1, total_blocks)
        if d >= 2 and el > 0:
            eta_s = (el / d) * max(0, total_blocks - d)
            m, s = divmod(int(eta_s), 60)
            eta_str = f"{m}m{s:02d}s"
        else:
            eta_str = "..."
        print(f"  [{d:2d}/{total_blocks} | {pct:5.1f}% | ETA {eta_str}] {msg}", flush=True)

    model_perf_rows: List[Dict[str, Any]] = []
    faith_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    stab_rows: List[Dict[str, Any]] = []
    corr_inc_rows: List[Dict[str, Any]] = []
    sanity_rows: List[Dict[str, Any]] = []
    spurious_rows: List[Dict[str, Any]] = []
    param_rows: List[Dict[str, Any]] = []
    tabular_rows: List[Dict[str, Any]] = []

    # Cache attributions across seeds for consistency & cross-architecture agreement
    seed_attrs_A: Dict[int, Dict[str, np.ndarray]] = {}
    seed_attrs_B: Dict[int, Dict[str, np.ndarray]] = {}
    visual_payload: Dict[str, Any] = {}

    for s_idx, seed in enumerate(seeds):
        is_first = (s_idx == 0)

        # ------------------------------------------------------------------
        # Stage 1: Train Model A (SmallCNN) and Model B (DeeperCNN)
        # ------------------------------------------------------------------
        set_seed(seed)
        model_A, val_A, time_A = train_cnn_best_val(
            SmallCNN(num_classes=10), X_tr, y_tr, X_val, y_val, epochs=cnn_epochs, device=device
        )
        test_A = evaluate_cnn_accuracy(model_A, X_te, y_te, device)
        model_perf_rows.append({
            "task": "fashion_mnist_10", "model": "SmallCNN_A", "seed": seed,
            "val_accuracy": val_A, "test_accuracy": round(test_A, 6), "train_time_sec": time_A,
        })

        set_seed(seed)
        model_B, val_B, time_B = train_cnn_best_val(
            DeeperCNN(num_classes=10), X_tr, y_tr, X_val, y_val, epochs=cnn_epochs, device=device
        )
        test_B = evaluate_cnn_accuracy(model_B, X_te, y_te, device)
        model_perf_rows.append({
            "task": "fashion_mnist_10", "model": "DeeperCNN_B", "seed": seed,
            "val_accuracy": val_B, "test_accuracy": round(test_B, 6), "train_time_sec": time_B,
        })
        _log(f"seed={seed} CNNs trained | SmallCNN={test_A*100:.2f}% | DeeperCNN={test_B*100:.2f}%")

        # Validation-based parameter study: Grad-CAM target layer selection
        with torch.no_grad():
            val_preds_A = model_A(X_val_sub).argmax(dim=1)
            val_preds_B = model_B(X_val_sub).argmax(dim=1)

        best_layer_A, best_ins_A = "conv2", -1.0
        for lname in ("conv1", "conv2"):
            v_attr = _compute_image_attrs("grad_cam", model_A, X_val_sub, val_preds_A, seed=seed, layer_name=lname)
            v_res = deletion_insertion_auc(
                model_A, X_val_sub, v_attr, val_preds_A, baseline_mode="zero",
                zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
            )
            t_attr = _compute_image_attrs("grad_cam", model_A, X_eval, model_A(X_eval).argmax(dim=1), seed=seed, layer_name=lname)
            with torch.no_grad():
                t_preds_A = model_A(X_eval).argmax(dim=1)
            t_res = deletion_insertion_auc(
                model_A, X_eval, t_attr, t_preds_A, baseline_mode="zero",
                zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
            )
            ins_v = float(v_res["ins_aucs"].mean())
            if ins_v > best_ins_A:
                best_ins_A = ins_v
                best_layer_A = lname
            dm, _, dci = mean_std_ci95(t_res["del_aucs"])
            im, _, ici = mean_std_ci95(t_res["ins_aucs"])
            param_rows.append({
                "study": "gradcam_layer_SmallCNN", "param_name": "target_layer", "param_value": lname,
                "seed": seed, "val_metric": round(ins_v, 6),
                "test_del_auc": round(dm, 6), "test_del_ci95": round(dci, 6),
                "test_ins_auc": round(im, 6), "test_ins_ci95": round(ici, 6),
                "extra_metric": 0.0,
            })

        for lname in ("conv1", "conv2", "conv3"):
            v_attr = _compute_image_attrs("grad_cam", model_B, X_val_sub, val_preds_B, seed=seed, layer_name=lname)
            v_res = deletion_insertion_auc(
                model_B, X_val_sub, v_attr, val_preds_B, baseline_mode="zero",
                zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
            )
            with torch.no_grad():
                t_preds_B = model_B(X_eval).argmax(dim=1)
            t_attr = _compute_image_attrs("grad_cam", model_B, X_eval, t_preds_B, seed=seed, layer_name=lname)
            t_res = deletion_insertion_auc(
                model_B, X_eval, t_attr, t_preds_B, baseline_mode="zero",
                zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
            )
            dm, _, dci = mean_std_ci95(t_res["del_aucs"])
            im, _, ici = mean_std_ci95(t_res["ins_aucs"])
            param_rows.append({
                "study": "gradcam_layer_DeeperCNN", "param_name": "target_layer", "param_value": lname,
                "seed": seed, "val_metric": round(float(v_res["ins_aucs"].mean()), 6),
                "test_del_auc": round(dm, 6), "test_del_ci95": round(dci, 6),
                "test_ins_auc": round(im, 6), "test_ins_ci95": round(ici, 6),
                "extra_metric": 0.0,
            })

        # ------------------------------------------------------------------
        # Stage 2: Faithfulness (3 baselines, Model A & B) + SHAP image subset
        # ------------------------------------------------------------------
        with torch.no_grad():
            preds_A = model_A(X_eval).argmax(dim=1)
            preds_B = model_B(X_eval).argmax(dim=1)

        seed_attrs_A[seed] = {}
        seed_attrs_B[seed] = {}

        for mname in image_methods:
            seed_attrs_A[seed][mname] = _compute_image_attrs(
                mname, model_A, X_eval, preds_A, seed=seed, layer_name=best_layer_A
            )
            seed_attrs_B[seed][mname] = _compute_image_attrs(
                mname, model_B, X_eval, preds_B, seed=seed + 5000, layer_name="conv3"
            )

        # Optional SHAP image subset on SmallCNN (GradientExplainer)
        X_shap_sub = X_eval[:n_shap_img]
        preds_shap = preds_A[:n_shap_img]
        attr_shap_sub = _compute_image_attrs(
            "shap_image", model_A, X_shap_sub, preds_shap, seed=seed, shap_bg=shap_bg_img
        )

        # Evaluate 3 baselines on Model A for all methods (and 'zero' + 'blurred' on Model B)
        for mname in image_methods:
            for bmode in removal_baselines:
                res = deletion_insertion_auc(
                    model_A, X_eval, seed_attrs_A[seed][mname], preds_A,
                    baseline_mode=bmode, dataset_mean_img=mean_img,
                    zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
                )
                dm, ds, dci = mean_std_ci95(res["del_aucs"])
                im, istd, ici = mean_std_ci95(res["ins_aucs"])
                faith_rows.append({
                    "model": "SmallCNN_A", "method": mname, "baseline": bmode, "seed": seed,
                    "n_images": len(X_eval),
                    "del_auc_mean": round(dm, 6), "del_auc_std": round(ds, 6), "del_auc_ci95": round(dci, 6),
                    "ins_auc_mean": round(im, 6), "ins_auc_std": round(istd, 6), "ins_auc_ci95": round(ici, 6),
                })
                if is_first:
                    for fr, dp, ip in zip(res["fractions"], res["del_curve_mean"], res["ins_curve_mean"]):
                        curve_rows.append({
                            "model": "SmallCNN_A", "method": mname, "baseline": bmode,
                            "fraction": round(float(fr), 4), "del_prob": round(float(dp), 6),
                            "ins_prob": round(float(ip), 6),
                        })

            # Model B faithfulness (zero and blurred baselines)
            for bmode in ("zero", "blurred"):
                resB = deletion_insertion_auc(
                    model_B, X_eval, seed_attrs_B[seed][mname], preds_B,
                    baseline_mode=bmode, dataset_mean_img=mean_img,
                    zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
                )
                dm, ds, dci = mean_std_ci95(resB["del_aucs"])
                im, istd, ici = mean_std_ci95(resB["ins_aucs"])
                faith_rows.append({
                    "model": "DeeperCNN_B", "method": mname, "baseline": bmode, "seed": seed,
                    "n_images": len(X_eval),
                    "del_auc_mean": round(dm, 6), "del_auc_std": round(ds, 6), "del_auc_ci95": round(dci, 6),
                    "ins_auc_mean": round(im, 6), "ins_auc_std": round(istd, 6), "ins_auc_ci95": round(ici, 6),
                })

        # Evaluate SHAP image subset on Model A across all 3 baselines
        for bmode in removal_baselines:
            res_sh = deletion_insertion_auc(
                model_A, X_shap_sub, attr_shap_sub, preds_shap,
                baseline_mode=bmode, dataset_mean_img=mean_img,
                zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps,
            )
            dm, ds, dci = mean_std_ci95(res_sh["del_aucs"])
            im, istd, ici = mean_std_ci95(res_sh["ins_aucs"])
            faith_rows.append({
                "model": "SmallCNN_A", "method": "shap_image", "baseline": bmode, "seed": seed,
                "n_images": len(X_shap_sub),
                "del_auc_mean": round(dm, 6), "del_auc_std": round(ds, 6), "del_auc_ci95": round(dci, 6),
                "ins_auc_mean": round(im, 6), "ins_auc_std": round(istd, 6), "ins_auc_ci95": round(ici, 6),
            })
        _log(f"seed={seed} faithfulness evaluated across 3 baselines (Model A + Model B)")

        # ------------------------------------------------------------------
        # Stage 3: Stability (noise, shifts, brightness) + Correct vs Incorrect
        # ------------------------------------------------------------------
        # Build full-test correct & incorrect pools for unbiased separate statistics
        with torch.no_grad():
            all_logits_A = []
            for s in range(0, X_te.size(0), 512):
                all_logits_A.append(model_A(X_te[s : s + 512].to(device)).cpu())
            all_preds_A = torch.cat(all_logits_A, dim=0).argmax(dim=1)
        correct_mask_all = (all_preds_A == y_te).numpy()
        corr_indices = np.where(correct_mask_all)[0]
        inc_indices = np.where(~correct_mask_all)[0]
        pick_c = torch.tensor(corr_indices[: min(n_eval, len(corr_indices))], dtype=torch.long)
        pick_i = torch.tensor(inc_indices[: min(n_eval, len(inc_indices))], dtype=torch.long)

        X_corr = X_te[pick_c].to(device)
        t_corr = all_preds_A[pick_c].to(device)
        X_inc = X_te[pick_i].to(device)
        t_inc = all_preds_A[pick_i].to(device)

        for mname in image_methods:
            _ctr_s = [0]
            def fn_m(mod, xb, tc, _m=mname, _s=seed, _l=best_layer_A, _c=_ctr_s):
                _c[0] += 1
                return _compute_image_attrs(_m, mod, xb, tc, seed=_s + _c[0] * 7919, layer_name=_l)
            orig_attr = seed_attrs_A[seed][mname]

            # Noise sweep
            for sigma in noise_levels:
                st = evaluate_stability(
                    model_A, fn_m, X_eval, preds_A, noise_sigma=sigma, shift_px=0, seed=seed, attr_orig=orig_attr
                )
                stab_rows.append({
                    "model": "SmallCNN_A", "method": mname, "perturbation": f"noise_{sigma:.2f}",
                    "param": sigma, "seed": seed, "n_images": len(X_eval),
                    "spearman_mean": round(float(st["spearman_mean"]), 6),
                    "spearman_std": round(float(st["spearman_std"]), 6),
                    "spearman_ci95": round(float(st["spearman_ci95"]), 6),
                    "topk_mean": round(float(st["topk_mean"]), 6),
                    "topk_std": round(float(st["topk_std"]), 6),
                    "topk_ci95": round(float(st["topk_ci95"]), 6),
                })

            # Spatial shift (1px, 2px)
            for spx in (1, 2):
                st = evaluate_stability(
                    model_A, fn_m, X_eval, preds_A, noise_sigma=0.0, shift_px=spx, seed=seed, attr_orig=orig_attr
                )
                stab_rows.append({
                    "model": "SmallCNN_A", "method": mname, "perturbation": f"shift_{spx}px",
                    "param": float(spx), "seed": seed, "n_images": len(X_eval),
                    "spearman_mean": round(float(st["spearman_mean"]), 6),
                    "spearman_std": round(float(st["spearman_std"]), 6),
                    "spearman_ci95": round(float(st["spearman_ci95"]), 6),
                    "topk_mean": round(float(st["topk_mean"]), 6),
                    "topk_std": round(float(st["topk_std"]), 6),
                    "topk_ci95": round(float(st["topk_ci95"]), 6),
                })

            # Generalization brightness/contrast shift in pixel space -> normalized
            x_eval_01 = torch.clamp(X_eval * FASHION_STD + FASHION_MEAN, 0.0, 1.0)
            x_bright = _norm_img(torch.clamp((x_eval_01 - 0.5) * 1.3 + 0.5 + 0.15, 0.0, 1.0))
            attr_bright = fn_m(model_A, x_bright, preds_A)
            sp_br = spearman_rank_corr_batch(orig_attr, attr_bright)
            tk_br = topk_overlap_batch(orig_attr, attr_bright, top_k_frac=0.10)
            bm, bs, bci = mean_std_ci95(sp_br)
            tkm, tks, tkci = mean_std_ci95(tk_br)
            stab_rows.append({
                "model": "SmallCNN_A", "method": mname, "perturbation": "bright_contrast",
                "param": 1.3, "seed": seed, "n_images": len(X_eval),
                "spearman_mean": round(bm, 6), "spearman_std": round(bs, 6), "spearman_ci95": round(bci, 6),
                "topk_mean": round(tkm, 6), "topk_std": round(tks, 6), "topk_ci95": round(tkci, 6),
            })

            # Correct vs Incorrect faithfulness & stability (noise=0.15)
            for grp_lbl, xg, tg in [("correct", X_corr, t_corr), ("incorrect", X_inc, t_inc)]:
                ag = fn_m(model_A, xg, tg)
                res_g = deletion_insertion_auc(
                    model_A, xg, ag, tg, baseline_mode="zero", zero_pixel_val=ZERO_PIXEL_NORM, steps=del_steps
                )
                st_g = evaluate_stability(
                    model_A, fn_m, xg, tg, noise_sigma=0.15, shift_px=0, seed=seed, attr_orig=ag
                )
                dm, _, dci = mean_std_ci95(res_g["del_aucs"])
                im, _, ici = mean_std_ci95(res_g["ins_aucs"])
                corr_inc_rows.append({
                    "model": "SmallCNN_A", "method": mname, "group": grp_lbl, "seed": seed,
                    "n_images": len(xg),
                    "del_auc_mean": round(dm, 6), "del_auc_ci95": round(dci, 6),
                    "ins_auc_mean": round(im, 6), "ins_auc_ci95": round(ici, 6),
                    "stab_spearman_mean": round(float(st_g["spearman_mean"]), 6),
                    "stab_spearman_ci95": round(float(st_g["spearman_ci95"]), 6),
                    "stab_topk_mean": round(float(st_g["topk_mean"]), 6),
                    "stab_topk_ci95": round(float(st_g["topk_ci95"]), 6),
                })
        _log(f"seed={seed} stability & correct-vs-incorrect split complete")

        # ------------------------------------------------------------------
        # Stage 4: Adebayo Cascading Weight Randomization Sanity Check
        # ------------------------------------------------------------------
        X_san = X_eval[:n_sanity]
        t_san = preds_A[:n_sanity]
        for mname in image_methods:
            _ctr_san = [0]
            def fn_m(mod, xb, tc, _m=mname, _s=seed, _l=best_layer_A, _c=_ctr_san):
                _c[0] += 1
                return _compute_image_attrs(_m, mod, xb, tc, seed=_s + _c[0] * 9973, layer_name=_l)
            cascade = cascading_weight_randomization(model_A, fn_m, X_san, t_san, seed=seed)
            for row in cascade:
                sanity_rows.append({
                    "model": "SmallCNN_A", "method": mname, "seed": seed, **row
                })
        _log(f"seed={seed} Adebayo cascading sanity check complete")

        # ------------------------------------------------------------------
        # Stage 5: Clever Hans Spurious-Patch Models & Patch Mass Evaluation
        # ------------------------------------------------------------------
        set_seed(seed)
        spurious_cnn, _, _ = train_cnn_best_val(
            SmallCNN(num_classes=2), clever["X_train_spur"], clever["y_train"],
            clever["X_val_spur"], clever["y_val"], epochs=spur_epochs, device=device,
        )
        set_seed(seed)
        clean_cnn, _, _ = train_cnn_best_val(
            SmallCNN(num_classes=2), clever["X_train_clean"], clever["y_train"],
            clever["X_val_clean"], clever["y_val"], epochs=spur_epochs, device=device,
        )

        # Evaluate classification accuracy across aligned, clean_removed, and reversed
        for m_lbl, mdl in [("spurious_cnn", spurious_cnn), ("clean_control_cnn", clean_cnn)]:
            for cond, xt in [
                ("aligned", clever["X_test_aligned"]),
                ("clean_removed", clever["X_test_clean"]),
                ("reversed", clever["X_test_reversed"]),
            ]:
                acc = evaluate_cnn_accuracy(mdl, xt, clever["y_test"], device)
                spurious_rows.append({
                    "record_type": "accuracy", "model": m_lbl, "condition": cond,
                    "method": "accuracy", "seed": seed, "accuracy": round(acc, 6),
                    "patch_mass_mean": float("nan"), "patch_mass_std": float("nan"), "patch_mass_ci95": float("nan"),
                })

        # Select test Coat (y=1) samples WITH the patch present in 'aligned' (max n_eval)
        coat_patched_idx = np.where((clever["y_test"].numpy() == 1) & clever["mask_test_aligned"].numpy())[0]
        coat_pick = torch.tensor(coat_patched_idx[: min(n_eval, len(coat_patched_idx))], dtype=torch.long)
        X_coat_aligned = clever["X_test_aligned"][coat_pick].to(device)
        X_coat_removed = clever["X_test_clean"][coat_pick].to(device)
        # Reversed set: Pullover (y=0) images WITH patch
        pull_rev_idx = np.where((clever["y_test"].numpy() == 0) & clever["mask_test_reversed"].numpy())[0]
        pull_pick = torch.tensor(pull_rev_idx[: min(n_eval, len(pull_rev_idx))], dtype=torch.long)
        X_pull_rev = clever["X_test_reversed"][pull_pick].to(device)

        for m_lbl, mdl in [("spurious_cnn", spurious_cnn), ("clean_control_cnn", clean_cnn)]:
            for cond, x_sub in [
                ("aligned_patch", X_coat_aligned),
                ("clean_removed", X_coat_removed),
                ("reversed_patch", X_pull_rev),
            ]:
                with torch.no_grad():
                    tc = mdl(x_sub).argmax(dim=1)
                for mname in image_methods:
                    attr_sp = _compute_image_attrs(mname, mdl, x_sub, tc, seed=seed, layer_name="conv2")
                    pmass = spurious_patch_mass(attr_sp, patch_rows=(1, 4), patch_cols=(1, 4))
                    pm, ps, pci = mean_std_ci95(pmass)
                    spurious_rows.append({
                        "record_type": "patch_mass", "model": m_lbl, "condition": cond,
                        "method": mname, "seed": seed, "accuracy": float("nan"),
                        "patch_mass_mean": round(pm, 6), "patch_mass_std": round(ps, 6),
                        "patch_mass_ci95": round(pci, 6),
                    })
        _log(f"seed={seed} Clever Hans spurious-feature tests complete")

        # Save concrete qualitative examples from seed 42 for plotting
        if is_first:
            # Find one confident correct & one confident incorrect example
            with torch.no_grad():
                logits_c0 = model_A(X_corr[:10])
                probs_c0 = torch.softmax(logits_c0, dim=1)
                c_pos = int(probs_c0.max(dim=1).values.argmax().item())
                logits_i0 = model_A(X_inc[:10])
                probs_i0 = torch.softmax(logits_i0, dim=1)
                i_pos = int(probs_i0.max(dim=1).values.argmax().item())

            x_ex_corr = X_corr[c_pos : c_pos + 1]
            pred_ex_corr = int(logits_c0[c_pos].argmax().item())
            true_ex_corr = int(y_te[pick_c[c_pos]].item())

            x_ex_inc = X_inc[i_pos : i_pos + 1]
            pred_ex_inc = int(logits_i0[i_pos].argmax().item())
            true_ex_inc = int(y_te[pick_i[i_pos]].item())

            # Find a Pullover reversed-patch image that flips from 0 (Pullover) to 1 (Coat) due to the corner patch!
            x_ch_clean = clever["X_test_clean"][pull_pick[:20]].to(device)
            x_ch_patch = clever["X_test_reversed"][pull_pick[:20]].to(device)
            with torch.no_grad():
                p_clean_ch = spurious_cnn(x_ch_clean).argmax(dim=1)
                p_patch_ch = spurious_cnn(x_ch_patch).argmax(dim=1)
            flip_mask = (p_clean_ch == 0) & (p_patch_ch == 1)
            ch_idx = int(torch.where(flip_mask)[0][0].item()) if flip_mask.any() else 0

            # Unstable example: clean image vs noise=0.30
            torch.manual_seed(seed)
            x_un_noisy = x_ex_corr + 0.30 * torch.randn_like(x_ex_corr)

            def _triple(mod: nn.Module, xb: torch.Tensor, cls_i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                tc_t = torch.tensor([cls_i], dtype=torch.long, device=xb.device)
                return (
                    _compute_image_attrs("grad_cam", mod, xb, tc_t, seed=seed, layer_name=best_layer_A)[0],
                    _compute_image_attrs("saliency", mod, xb, tc_t, seed=seed)[0],
                    _compute_image_attrs("integrated_gradients", mod, xb, tc_t, seed=seed)[0],
                )

            gc_c, sa_c, ig_c = _triple(model_A, x_ex_corr, pred_ex_corr)
            gc_i, sa_i, ig_i = _triple(model_A, x_ex_inc, pred_ex_inc)
            x_ch_img = x_ch_patch[ch_idx : ch_idx + 1]
            ch_pred = int(p_patch_ch[ch_idx].item())
            ch_clean_pred = int(p_clean_ch[ch_idx].item())
            gc_ch, sa_ch, ig_ch = _triple(spurious_cnn, x_ch_img, ch_pred)
            gc_un, sa_un, ig_un = _triple(model_A, x_un_noisy, pred_ex_corr)

            visual_payload = {
                "corr_img": x_ex_corr[0, 0].cpu().numpy(),
                "corr_true": FASHION_CLASSES[true_ex_corr],
                "corr_pred": FASHION_CLASSES[pred_ex_corr],
                "corr_gc": gc_c, "corr_sa": sa_c, "corr_ig": ig_c,
                "inc_img": x_ex_inc[0, 0].cpu().numpy(),
                "inc_true": FASHION_CLASSES[true_ex_inc],
                "inc_pred": FASHION_CLASSES[pred_ex_inc],
                "inc_gc": gc_i, "inc_sa": sa_i, "inc_ig": ig_i,
                "ch_img": x_ch_img[0, 0].cpu().numpy(),
                "ch_clean_pred": "Coat" if ch_clean_pred == 1 else "Pullover",
                "ch_patch_pred": "Coat" if ch_pred == 1 else "Pullover",
                "ch_gc": gc_ch, "ch_sa": sa_ch, "ch_ig": ig_ch,
                "un_img": x_un_noisy[0, 0].cpu().numpy(),
                "un_gc": gc_un, "un_sa": sa_un, "un_ig": ig_un,
            }
            np.savez(os.path.join(out_dir, "qualitative_examples.npz"), **visual_payload)

        # ------------------------------------------------------------------
        # Stage 6: Tabular Breast Cancer (MLP + LogReg: SHAP, LIME, PermImp)
        # ------------------------------------------------------------------
        set_seed(seed)
        tab_mlp, val_tab_mlp = train_tabular_mlp(
            bc["X_train"], bc["y_train"], bc["X_val"], bc["y_val"], epochs=40, device=device
        )
        X_bc_tr, y_bc_tr = bc["X_train"], bc["y_train"]
        X_bc_te, y_bc_te = bc["X_test"], bc["y_test"]
        feat_names = bc["feature_names"]

        mlp_probs_te = tab_mlp.predict_proba_np(X_bc_te, device=device)
        mlp_acc = float((mlp_probs_te.argmax(axis=1) == y_bc_te).mean())
        mlp_auc = float(roc_auc_score(y_bc_te, mlp_probs_te[:, 1]))

        logreg = build_interpretable_logistic_regression(seed=seed)
        logreg.fit(X_bc_tr, y_bc_tr)
        lr_probs_te = logreg.predict_proba(X_bc_te)
        lr_acc = float((lr_probs_te.argmax(axis=1) == y_bc_te).mean())
        lr_auc = float(roc_auc_score(y_bc_te, lr_probs_te[:, 1]))

        model_perf_rows.append({
            "task": "breast_cancer", "model": "TabularMLP", "seed": seed,
            "val_accuracy": val_tab_mlp, "test_accuracy": round(mlp_acc, 6), "train_time_sec": 0.0,
        })
        model_perf_rows.append({
            "task": "breast_cancer", "model": "LogisticRegression", "seed": seed,
            "val_accuracy": round(float(logreg.score(bc["X_val"], bc["y_val"])), 6),
            "test_accuracy": round(lr_acc, 6), "train_time_sec": 0.0,
        })

        # Explain fixed subset of test rows
        n_ex_tab = min(n_tab_explain, len(X_bc_te))
        X_bc_ex = X_bc_te[:n_ex_tab]
        X_bg_default = X_bc_tr[:50]

        def _f_mlp_pos(x_np: np.ndarray) -> np.ndarray:
            return tab_mlp.predict_proba_np(x_np, device=device)[:, 1]

        def _f_mlp_proba(x_np: np.ndarray) -> np.ndarray:
            return tab_mlp.predict_proba_np(x_np, device=device)

        def _f_lr_pos(x_np: np.ndarray) -> np.ndarray:
            return logreg.predict_proba(x_np)[:, 1]

        shap_mlp, ev_mlp = shap_tabular_explain(
            _f_mlp_pos, X_bg_default, X_bc_ex, nsamples=shap_tab_nsamples, seed=seed
        )
        add_err = float(np.max(np.abs((ev_mlp + shap_mlp.sum(axis=1)) - _f_mlp_pos(X_bc_ex))))

        lime_mlp = lime_tabular_explain(
            _f_mlp_proba, X_bc_tr, feat_names, X_bc_ex, num_samples=lime_default_samples, seed=seed
        )
        shap_lr, _ = shap_tabular_explain(
            _f_lr_pos, X_bg_default, X_bc_ex, nsamples=shap_tab_nsamples, seed=seed
        )

        # Global importance vectors (30 features): mean |attr|, PermImp, LogReg |coef|
        # sklearn accuracy scorer wrapper for PyTorch MLP via LogReg-like interface
        class _MLPWrapper(BaseEstimator, ClassifierMixin):
            classes_ = np.array([0, 1])
            def fit(self, X, y=None): return self
            def predict(self, X): return tab_mlp.predict_proba_np(X, device=device).argmax(axis=1)

        perm_mlp = permutation_importance(_MLPWrapper(), X_bc_te, y_bc_te, n_repeats=10, random_state=seed, scoring="accuracy")
        perm_lr = permutation_importance(logreg, X_bc_te, y_bc_te, n_repeats=10, random_state=seed, scoring="accuracy")

        # Input saliency on MLP for class 1
        xt_ex = torch.tensor(X_bc_ex, device=device)
        t1_tab = torch.ones(len(X_bc_ex), dtype=torch.long, device=device)
        sal_tab = vanilla_gradient_saliency(tab_mlp, xt_ex, target_class=t1_tab, use_abs=True)

        global_vecs = {
            "MLP_SHAP": np.abs(shap_mlp).mean(axis=0),
            "MLP_LIME": np.abs(lime_mlp).mean(axis=0),
            "MLP_PermImp": np.maximum(0.0, perm_mlp.importances_mean),
            "MLP_Saliency": np.abs(sal_tab).mean(axis=0),
            "LogReg_Coef": np.abs(logreg.coef_[0]),
            "LogReg_SHAP": np.abs(shap_lr).mean(axis=0),
            "LogReg_PermImp": np.maximum(0.0, perm_lr.importances_mean),
        }

        pairs = [
            ("MLP_SHAP", "MLP_LIME"),
            ("MLP_SHAP", "MLP_PermImp"),
            ("MLP_LIME", "MLP_PermImp"),
            ("MLP_SHAP", "MLP_Saliency"),
            ("MLP_SHAP", "LogReg_Coef"),
            ("MLP_LIME", "LogReg_Coef"),
            ("LogReg_SHAP", "LogReg_Coef"),
            ("LogReg_Coef", "LogReg_PermImp"),
        ]
        for a_name, b_name in pairs:
            va = global_vecs[a_name][None, :]
            vb = global_vecs[b_name][None, :]
            rho = float(spearman_rank_corr_batch(va, vb)[0])
            top5 = float(topk_overlap_batch(va, vb, top_k_frac=5.0 / 30.0)[0])
            tabular_rows.append({
                "pair": f"{a_name}_vs_{b_name}", "seed": seed,
                "spearman": round(rho, 6), "top5_overlap": round(top5, 6),
                "mlp_acc": round(mlp_acc, 6), "mlp_auc": round(mlp_auc, 6),
                "lr_acc": round(lr_acc, 6), "lr_auc": round(lr_auc, 6),
                "shap_additivity_max_err": round(add_err, 6),
            })

        # Parameter studies for LIME num_samples & SHAP background size (seed 42 / all seeds)
        lime_ref_500 = lime_mlp  # reference at default/max or repeat consistency
        for n_ls in lime_study_samples:
            l_a = lime_tabular_explain(
                _f_mlp_proba, X_bc_tr, feat_names, X_bc_ex[: min(25, len(X_bc_ex))],
                num_samples=n_ls, seed=seed,
            )
            l_b = lime_tabular_explain(
                _f_mlp_proba, X_bc_tr, feat_names, X_bc_ex[: min(25, len(X_bc_ex))],
                num_samples=n_ls, seed=seed + 100,
            )
            rep_rho = float(spearman_rank_corr_batch(np.abs(l_a), np.abs(l_b)).mean())
            vs_shap = float(spearman_rank_corr_batch(
                np.abs(l_a), np.abs(shap_mlp[: min(25, len(X_bc_ex))])
            ).mean())
            param_rows.append({
                "study": "lime_num_samples", "param_name": "num_samples", "param_value": str(n_ls),
                "seed": seed, "val_metric": round(rep_rho, 6),
                "test_del_auc": float("nan"), "test_del_ci95": float("nan"),
                "test_ins_auc": float("nan"), "test_ins_ci95": float("nan"),
                "extra_metric": round(vs_shap, 6),
            })

        # Reference large-bg SHAP on 20 samples
        X_bg_max = X_bc_tr[: max(shap_bg_sizes)]
        shap_ref, _ = shap_tabular_explain(
            _f_mlp_pos, X_bg_max, X_bc_ex[: min(20, len(X_bc_ex))], nsamples=shap_tab_nsamples, seed=seed
        )
        for bg_n in shap_bg_sizes:
            sh_b, ev_b = shap_tabular_explain(
                _f_mlp_pos, X_bc_tr[:bg_n], X_bc_ex[: min(20, len(X_bc_ex))],
                nsamples=shap_tab_nsamples, seed=seed,
            )
            err_b = float(np.max(np.abs((ev_b + sh_b.sum(axis=1)) - _f_mlp_pos(X_bc_ex[: min(20, len(X_bc_ex))]))))
            corr_ref = float(spearman_rank_corr_batch(np.abs(sh_b), np.abs(shap_ref)).mean())
            param_rows.append({
                "study": "shap_background_size", "param_name": "background_size", "param_value": str(bg_n),
                "seed": seed, "val_metric": round(corr_ref, 6),
                "test_del_auc": float("nan"), "test_del_ci95": float("nan"),
                "test_ins_auc": float("nan"), "test_ins_ci95": float("nan"),
                "extra_metric": round(err_b, 6),
            })

        _log(f"seed={seed} tabular SHAP/LIME/PermImp & param studies complete")

    # ------------------------------------------------------------------
    # Stage 7: Cross-Seed & Cross-Architecture Consistency
    # ------------------------------------------------------------------
    consistency_rows: List[Dict[str, Any]] = []
    # Cross-architecture agreement (Model A vs Model B) per seed
    for seed in seeds:
        for mname in image_methods:
            aA = seed_attrs_A[seed][mname]
            aB = seed_attrs_B[seed][mname]
            rho = spearman_rank_corr_batch(aA, aB)
            tk = topk_overlap_batch(aA, aB, top_k_frac=0.10)
            rm, rs, rci = mean_std_ci95(rho)
            km, ks, kci = mean_std_ci95(tk)
            consistency_rows.append({
                "comparison": "SmallCNN_vs_DeeperCNN", "model": "ModelA_vs_ModelB",
                "method": mname, "pair": f"seed_{seed}",
                "seed_a": seed, "seed_b": seed, "n_images": len(X_eval),
                "spearman_mean": round(rm, 6), "spearman_std": round(rs, 6), "spearman_ci95": round(rci, 6),
                "topk_mean": round(km, 6), "topk_std": round(ks, 6), "topk_ci95": round(kci, 6),
            })

    # Seed-to-seed consistency (when >= 2 seeds)
    for model_lbl, store in [("SmallCNN_A", seed_attrs_A), ("DeeperCNN_B", seed_attrs_B)]:
        for mname in image_methods:
            for i in range(len(seeds)):
                for j in range(len(seeds)):
                    si, sj = seeds[i], seeds[j]
                    if si == sj:
                        rm, rs, rci, km, ks, kci = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
                    else:
                        rho = spearman_rank_corr_batch(store[si][mname], store[sj][mname])
                        tk = topk_overlap_batch(store[si][mname], store[sj][mname], top_k_frac=0.10)
                        rm, rs, rci = mean_std_ci95(rho)
                        km, ks, kci = mean_std_ci95(tk)
                    consistency_rows.append({
                        "comparison": "seed_to_seed", "model": model_lbl,
                        "method": mname, "pair": f"{si}_vs_{sj}",
                        "seed_a": si, "seed_b": sj, "n_images": len(X_eval),
                        "spearman_mean": round(rm, 6), "spearman_std": round(rs, 6), "spearman_ci95": round(rci, 6),
                        "topk_mean": round(km, 6), "topk_std": round(ks, 6), "topk_ci95": round(kci, 6),
                    })
    _log("Cross-seed & cross-architecture consistency complete")

    dfs = {
        "model_performance": pd.DataFrame(model_perf_rows),
        "faithfulness_summary": pd.DataFrame(faith_rows),
        "deletion_insertion_curves": pd.DataFrame(curve_rows),
        "stability_results": pd.DataFrame(stab_rows),
        "correct_vs_incorrect": pd.DataFrame(corr_inc_rows),
        "consistency_results": pd.DataFrame(consistency_rows),
        "sanity_check_adebayo": pd.DataFrame(sanity_rows),
        "spurious_clever_hans": pd.DataFrame(spurious_rows),
        "parameter_study": pd.DataFrame(param_rows),
        "tabular_comparison": pd.DataFrame(tabular_rows),
    }
    for name, df in dfs.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

    return dfs


def run_control_experiments(
    mode: str = "medium",
    out_dir: str = "results",
    device: torch.device = torch.device("cpu"),
    base_seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    [MY IMPLEMENTATION]
    Run ONLY the new control experiments across 3 seeds WITHOUT altering any existing
    result rows in existing CSVs:
      1. Grad-CAM resolution test on Clever Hans (earliest `conv1` 28x28 vs last `conv2` 14x14)
         on both `spurious_cnn` and `clean_control_cnn` -> appends `grad_cam_conv1` rows to
         `spurious_clever_hans.csv` and writes `spurious_gradcam_layers.csv`.
      2. Adebayo sanity check with explicit mean-rank tie handling comparing:
         (a) all pixels vs (b) non-background pixels only (`|x - zero_pixel| > 1e-4`),
         reporting BOTH per-image std and cross-seed std -> `sanity_check_masked.csv`.
      3. Normalized Correct vs. Incorrect Deletion/Insertion AUC vs `random` on the exact
         same images -> `correct_vs_incorrect_normalized.csv`.
      4. Independent Tabular SHAP Top-k deletion check on `TabularMLP` (k=1,3,5,10 vs k random)
         -> `tabular_shap_deletion.csv`.
    """
    mp_csv = os.path.join(out_dir, "model_performance.csv")
    spur_csv = os.path.join(out_dir, "spurious_clever_hans.csv")
    ci_csv = os.path.join(out_dir, "correct_vs_incorrect.csv")
    if not (os.path.exists(mp_csv) and os.path.exists(spur_csv) and os.path.exists(ci_csv)):
        raise FileNotFoundError("Existing results/ CSVs must be present before --controls-only.")

    existing_mp = pd.read_csv(mp_csv)
    existing_spur = pd.read_csv(spur_csv)
    existing_ci = pd.read_csv(ci_csv)

    if mode == "quick":
        seeds = [base_seed]
        cnn_epochs, spur_epochs = 4, 4
        n_eval, n_sanity, n_tab_explain, shap_tab_nsamples = 60, 30, 25, 100
    elif mode == "medium":
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        cnn_epochs, spur_epochs = 8, 8
        n_eval, n_sanity, n_tab_explain, shap_tab_nsamples = 200, 60, 60, 200
    else:
        seeds = [base_seed, base_seed + 1, base_seed + 2]
        cnn_epochs, spur_epochs = 12, 10
        n_eval, n_sanity, n_tab_explain, shap_tab_nsamples = 300, 80, 100, 300

    print(f"[Controls 1/4] Loading Fashion-MNIST, Clever Hans, and Breast Cancer splits (mode={mode})...", flush=True)
    fmnist = load_fashion_mnist_splits(data_dir="data", mode=mode, seed=base_seed)
    X_tr, y_tr = fmnist["X_train"], fmnist["y_train"]
    X_val, y_val = fmnist["X_val"], fmnist["y_val"]
    X_te, y_te = fmnist["X_test"], fmnist["y_test"]
    clever = build_clever_hans_datasets(fmnist, seed=base_seed)
    bc = load_breast_cancer_splits(seed=base_seed)

    rng_eval = np.random.default_rng(base_seed)
    eval_idx = torch.tensor(rng_eval.choice(len(y_te), size=min(n_eval, len(y_te)), replace=False), dtype=torch.long)
    X_eval = X_te[eval_idx].to(device)
    X_san = X_eval[:n_sanity]
    nonbg_mask_san = (torch.abs(X_san - ZERO_PIXEL_NORM) > 1e-4).squeeze(1).cpu().numpy()

    coat_patched_idx = np.where((clever["y_test"].numpy() == 1) & clever["mask_test_aligned"].numpy())[0]
    coat_pick = torch.tensor(coat_patched_idx[: min(n_eval, len(coat_patched_idx))], dtype=torch.long)
    X_coat_aligned = clever["X_test_aligned"][coat_pick].to(device)
    X_coat_removed = clever["X_test_clean"][coat_pick].to(device)
    pull_rev_idx = np.where((clever["y_test"].numpy() == 0) & clever["mask_test_reversed"].numpy())[0]
    pull_pick = torch.tensor(pull_rev_idx[: min(n_eval, len(pull_rev_idx))], dtype=torch.long)
    X_pull_rev = clever["X_test_reversed"][pull_pick].to(device)

    gradcam_layer_rows: List[Dict[str, Any]] = []
    append_spur_rows: List[Dict[str, Any]] = []
    masked_sanity_rows: List[Dict[str, Any]] = []
    tab_del_rows: List[Dict[str, Any]] = []

    total_steps = len(seeds) * 3
    done = 0
    t0 = time.perf_counter()

    def _c_log(msg: str) -> None:
        nonlocal done
        done += 1
        el = time.perf_counter() - t0
        eta = (el / done) * max(0, total_steps - done) if done >= 1 else 0
        print(f"  [{done:2d}/{total_steps} | ETA {int(eta):3d}s] {msg}", flush=True)

    for seed in seeds:
        # 1. Clever Hans Grad-CAM conv1 (28x28) vs conv2 (14x14) resolution test
        set_seed(seed)
        spurious_cnn, _, _ = train_cnn_best_val(
            SmallCNN(num_classes=2), clever["X_train_spur"], clever["y_train"],
            clever["X_val_spur"], clever["y_val"], epochs=spur_epochs, device=device,
        )
        set_seed(seed)
        clean_cnn, _, _ = train_cnn_best_val(
            SmallCNN(num_classes=2), clever["X_train_clean"], clever["y_train"],
            clever["X_val_clean"], clever["y_val"], epochs=spur_epochs, device=device,
        )
        acc_al = evaluate_cnn_accuracy(spurious_cnn, clever["X_test_aligned"], clever["y_test"], device)
        ref_al = existing_spur[(existing_spur["model"] == "spurious_cnn") & (existing_spur["condition"] == "aligned") & (existing_spur["seed"] == seed)]
        diff_sp = abs(acc_al - float(ref_al["accuracy"].iloc[0])) if not ref_al.empty else 0.0

        for m_lbl, mdl in [("spurious_cnn", spurious_cnn), ("clean_control_cnn", clean_cnn)]:
            for cond, x_sub in [
                ("aligned_patch", X_coat_aligned),
                ("clean_removed", X_coat_removed),
                ("reversed_patch", X_pull_rev),
            ]:
                with torch.no_grad():
                    tc = mdl(x_sub).argmax(dim=1)
                for lname in ("conv1", "conv2"):
                    attr_gc = _compute_image_attrs("grad_cam", mdl, x_sub, tc, seed=seed, layer_name=lname)
                    pmass = spurious_patch_mass(attr_gc, patch_rows=(1, 4), patch_cols=(1, 4))
                    pm, ps, pci = mean_std_ci95(pmass)
                    gradcam_layer_rows.append({
                        "model": m_lbl, "condition": cond, "layer": lname,
                        "method": f"grad_cam_{lname}", "seed": seed, "n_images": len(x_sub),
                        "patch_mass_mean": round(pm, 6), "patch_mass_img_std": round(ps, 6),
                        "patch_mass_ci95": round(pci, 6),
                    })
                    if lname == "conv1":
                        append_spur_rows.append({
                            "record_type": "patch_mass", "model": m_lbl, "condition": cond,
                            "method": "grad_cam_conv1", "seed": seed, "accuracy": float("nan"),
                            "patch_mass_mean": round(pm, 6), "patch_mass_std": round(ps, 6),
                            "patch_mass_ci95": round(pci, 6),
                        })
        _c_log(f"seed={seed} Clever Hans Grad-CAM conv1 vs conv2 done (diff={diff_sp:.6f})")

        # 2. Adebayo Sanity Check: All pixels vs Non-background masked pixels
        set_seed(seed)
        model_A, _, _ = train_cnn_best_val(
            SmallCNN(num_classes=10), X_tr, y_tr, X_val, y_val, epochs=cnn_epochs, device=device
        )
        test_A = evaluate_cnn_accuracy(model_A, X_te, y_te, device)
        ref_A = existing_mp[(existing_mp["model"] == "SmallCNN_A") & (existing_mp["seed"] == seed)]
        diff_A = abs(test_A - float(ref_A["test_accuracy"].iloc[0])) if not ref_A.empty else 0.0

        with torch.no_grad():
            t_san = model_A(X_san).argmax(dim=1)

        for mname in ("integrated_gradients", "saliency", "grad_cam", "random"):
            _ctr = [0]
            def _fn(mod, xb, tc, _m=mname, _s=seed, _c=_ctr):
                _c[0] += 1
                return _compute_image_attrs(_m, mod, xb, tc, seed=_s + _c[0] * 9973, layer_name="conv2")

            cascade = cascading_weight_randomization(
                model_A, _fn, X_san, t_san, seed=seed, nonbg_mask=nonbg_mask_san
            )
            for row in cascade:
                masked_sanity_rows.append({
                    "model": "SmallCNN_A", "method": mname, "seed": seed, "n_images": len(X_san), **row
                })
        _c_log(f"seed={seed} Masked Adebayo sanity check done (SmallCNN diff={diff_A:.6f})")

        # 3. Tabular SHAP Top-k deletion check on TabularMLP (UCI Breast Cancer)
        set_seed(seed)
        tab_mlp, _ = train_tabular_mlp(
            bc["X_train"], bc["y_train"], bc["X_val"], bc["y_val"], epochs=40, device=device
        )
        X_bc_ex = bc["X_test"][: min(n_tab_explain, len(bc["X_test"]))]
        X_bg_default = bc["X_train"][:50]

        def _f_mlp_pos(x_np: np.ndarray) -> np.ndarray:
            return tab_mlp.predict_proba_np(x_np, device=device)[:, 1]

        def _f_mlp_proba(x_np: np.ndarray) -> np.ndarray:
            return tab_mlp.predict_proba_np(x_np, device=device)

        shap_mlp, _ = shap_tabular_explain(
            _f_mlp_pos, X_bg_default, X_bc_ex, nsamples=shap_tab_nsamples, seed=seed
        )
        del_rows = tabular_topk_deletion_check(
            _f_mlp_proba, X_bc_ex, shap_mlp, k_values=(1, 3, 5, 10), seed=seed, baseline_val=0.0
        )
        for dr in del_rows:
            tab_del_rows.append({"seed": seed, **dr})
        _c_log(f"seed={seed} Tabular SHAP Top-k deletion check done")

    # Append grad_cam_conv1 rows to spurious_clever_hans.csv without changing existing rows
    preserved_spur = existing_spur[existing_spur["method"] != "grad_cam_conv1"]
    updated_spur = pd.concat([preserved_spur, pd.DataFrame(append_spur_rows)], ignore_index=True)
    updated_spur.to_csv(spur_csv, index=False)

    gradcam_layers_df = pd.DataFrame(gradcam_layer_rows)
    gradcam_layers_df.to_csv(os.path.join(out_dir, "spurious_gradcam_layers.csv"), index=False)

    masked_sanity_df = pd.DataFrame(masked_sanity_rows)
    masked_sanity_df.to_csv(os.path.join(out_dir, "sanity_check_masked.csv"), index=False)

    # 4. Normalize Correct vs. Incorrect Deletion/Insertion AUC by Random baseline on SAME images
    rand_ci = existing_ci[existing_ci["method"] == "random"][
        ["model", "group", "seed", "del_auc_mean", "ins_auc_mean"]
    ].rename(columns={"del_auc_mean": "rand_del_auc", "ins_auc_mean": "rand_ins_auc"})
    ci_norm = existing_ci.merge(rand_ci, on=["model", "group", "seed"], how="left")
    ci_norm["del_diff_vs_random"] = (ci_norm["del_auc_mean"] - ci_norm["rand_del_auc"]).round(6)
    ci_norm["del_gain_over_random"] = (ci_norm["rand_del_auc"] - ci_norm["del_auc_mean"]).round(6)
    ci_norm["ins_diff_vs_random"] = (ci_norm["ins_auc_mean"] - ci_norm["rand_ins_auc"]).round(6)
    ci_norm.to_csv(os.path.join(out_dir, "correct_vs_incorrect_normalized.csv"), index=False)

    tab_del_df = pd.DataFrame(tab_del_rows)
    tab_del_df.to_csv(os.path.join(out_dir, "tabular_shap_deletion.csv"), index=False)

    return {
        "spurious_clever_hans": updated_spur,
        "spurious_gradcam_layers": gradcam_layers_df,
        "sanity_check_masked": masked_sanity_df,
        "correct_vs_incorrect_normalized": ci_norm,
        "tabular_shap_deletion": tab_del_df,
    }
