"""
metrics.py — Quantitative Explainability Evaluation Framework for Section 5.

Course: Neural Processing & Systems (B.Tech)
Topic: Can a Neural Network Explain Its Own Predictions?

ALL metrics in this module are [MY IMPLEMENTATION]:
  - make_removal_baseline: zero, Gaussian-blurred, and per-pixel dataset-mean baselines
  - deletion_insertion_auc: pixel-ranking Deletion AUC, Insertion AUC, and curves
  - spearman_rank_corr_batch / topk_overlap_batch: per-sample rank & top-k agreement
  - mean_std_ci95: mean, std, and 95% confidence interval over N test images
  - evaluate_stability: attribution stability under Gaussian noise & small spatial shifts
  - cascading_weight_randomization: Adebayo et al. (2018) top-down layer randomization
  - spurious_patch_mass: fraction of attribution mass inside the 3x3 spurious patch
"""

import copy
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_blur_2d(x: torch.Tensor, kernel_size: int = 9, sigma: float = 3.0) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Apply 2D Gaussian blur to (B, C, H, W) tensor using explicit kernel weights.
    Used for the `blurred` counterfactual removal baseline in Deletion/Insertion AUC.
    """
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, dtype=x.dtype, device=x.device)
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).view(1, 1, kernel_size, kernel_size)

    c = x.size(1)
    kernel = g2d.expand(c, 1, kernel_size, kernel_size).contiguous()
    return F.conv2d(x, kernel, padding=half, groups=c)


def make_removal_baseline(
    x: torch.Tensor,
    mode: str = "zero",
    dataset_mean_img: Optional[torch.Tensor] = None,
    zero_pixel_val: float = -0.2860 / 0.3530,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Construct counterfactual replacement pixels for Deletion / Insertion AUC:
      - 'zero':         raw pixel 0 mapped to normalized tensor space (`-0.8102`)
      - 'blurred':      strongly Gaussian-blurred version of `x` (sigma=3.0, k=9)
      - 'dataset_mean': per-pixel training-set average image `(1, H, W)` broadcast to batch
    """
    if mode == "zero":
        return torch.full_like(x, float(zero_pixel_val))
    elif mode == "blurred":
        return _gaussian_blur_2d(x, kernel_size=9, sigma=3.0)
    elif mode == "dataset_mean":
        if dataset_mean_img is None:
            return torch.zeros_like(x)
        mean_t = dataset_mean_img.to(device=x.device, dtype=x.dtype)
        while mean_t.dim() < x.dim():
            mean_t = mean_t.unsqueeze(0)
        return mean_t.expand_as(x)
    else:
        raise ValueError(f"Unknown removal baseline mode: {mode!r}")


@torch.no_grad()
def deletion_insertion_auc(
    model: nn.Module,
    x: torch.Tensor,
    attributions: np.ndarray,
    target_classes: torch.Tensor,
    baseline_mode: str = "zero",
    dataset_mean_img: Optional[torch.Tensor] = None,
    zero_pixel_val: float = -0.2860 / 0.3530,
    steps: int = 16,
) -> Dict[str, object]:
    """
    [MY IMPLEMENTATION]
    Compute Deletion AUC and Insertion AUC (Petsiuk et al., 2018) batched over N samples:
      - Sort pixels from highest attribution to lowest per image.
      - Deletion:  start from original x, replace top fraction `f` of pixels with
                   baseline at f = 0, 1/steps, ..., 1; integrate P(y=c | x_del) df.
                   LOWER Deletion AUC = faster confidence drop = MORE faithful.
      - Insertion: start from baseline, insert top fraction `f` of original pixels;
                   integrate P(y=c | x_ins) df.
                   HIGHER Insertion AUC = faster confidence recovery = MORE faithful.
    """
    model.eval()
    device = x.device
    b, c, h, w = x.shape
    n_pix = h * w

    base = make_removal_baseline(
        x, mode=baseline_mode, dataset_mean_img=dataset_mean_img, zero_pixel_val=zero_pixel_val
    )

    attr_flat = torch.tensor(
        np.asarray(attributions, dtype=np.float32).reshape(b, n_pix), device=device
    )
    order = torch.argsort(attr_flat, dim=1, descending=True)  # (B, H*W)

    x_flat = x.view(b, c, n_pix)
    base_flat = base.view(b, c, n_pix)
    targets = target_classes.to(device).long().view(b, 1)

    fractions = np.linspace(0.0, 1.0, steps + 1)
    del_probs = np.zeros((b, steps + 1), dtype=np.float64)
    ins_probs = np.zeros((b, steps + 1), dtype=np.float64)

    batch_idx = torch.arange(b, device=device).unsqueeze(1)
    for s_idx, frac in enumerate(fractions):
        k = int(round(frac * n_pix))
        mask_flat = torch.zeros((b, n_pix), dtype=torch.bool, device=device)
        if k > 0:
            top_cols = order[:, :k]
            mask_flat[batch_idx, top_cols] = True
        mask_img = mask_flat.unsqueeze(1).expand(b, c, n_pix)

        # Deletion: top-k replaced with baseline
        x_del = torch.where(mask_img, base_flat, x_flat).view(b, c, h, w)
        p_del = torch.softmax(model(x_del), dim=1).gather(1, targets).squeeze(1)
        del_probs[:, s_idx] = p_del.cpu().numpy()

        # Insertion: top-k revealed from original image on top of baseline
        x_ins = torch.where(mask_img, x_flat, base_flat).view(b, c, h, w)
        p_ins = torch.softmax(model(x_ins), dim=1).gather(1, targets).squeeze(1)
        ins_probs[:, s_idx] = p_ins.cpu().numpy()

    # Trapezoidal integration over fraction f in [0, 1]
    df = 1.0 / steps
    del_aucs = np.sum(0.5 * (del_probs[:, :-1] + del_probs[:, 1:]) * df, axis=1)
    ins_aucs = np.sum(0.5 * (ins_probs[:, :-1] + ins_probs[:, 1:]) * df, axis=1)

    return {
        "del_aucs": del_aucs,
        "ins_aucs": ins_aucs,
        "fractions": fractions,
        "del_curve_mean": del_probs.mean(axis=0),
        "ins_curve_mean": ins_probs.mean(axis=0),
    }


def spearman_rank_corr_batch(
    attr_a: np.ndarray,
    attr_b: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Per-sample Spearman rank correlation between two attribution batches (N, ...),
    explicitly computing average/mean ranks for ties (`rankdata(..., method='average')`)
    and optionally restricting to `valid_mask` (e.g., non-background pixels).
    Returns 0.0 when fewer than 3 valid elements or zero variance exist.
    """
    n = attr_a.shape[0]
    a_flat = attr_a.reshape(n, -1)
    b_flat = attr_b.reshape(n, -1)
    m_flat = valid_mask.reshape(n, -1).astype(bool) if valid_mask is not None else None
    corrs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if m_flat is not None:
            ai = a_flat[i][m_flat[i]]
            bi = b_flat[i][m_flat[i]]
        else:
            ai = a_flat[i]
            bi = b_flat[i]
        if len(ai) < 3 or np.std(ai) < 1e-12 or np.std(bi) < 1e-12:
            corrs[i] = 0.0
        else:
            # Explicit average ranks for tied values, then Pearson correlation on ranks
            ra = rankdata(ai, method="average")
            rb = rankdata(bi, method="average")
            ra_c = ra - ra.mean()
            rb_c = rb - rb.mean()
            denom = float(np.sqrt(np.sum(ra_c ** 2) * np.sum(rb_c ** 2)))
            corrs[i] = float(np.sum(ra_c * rb_c) / denom) if denom > 1e-12 else 0.0
    return corrs


def topk_overlap_batch(
    attr_a: np.ndarray,
    attr_b: np.ndarray,
    top_k_frac: float = 0.10,
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Per-sample Jaccard-normalized Top-k overlap |TopK(A) intersect TopK(B)| / k.
    """
    n = attr_a.shape[0]
    a_flat = attr_a.reshape(n, -1)
    b_flat = attr_b.reshape(n, -1)
    d = a_flat.shape[1]
    k = max(1, int(round(top_k_frac * d)))
    overlaps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if np.std(a_flat[i]) < 1e-12 or np.std(b_flat[i]) < 1e-12:
            overlaps[i] = 0.0
            continue
        top_a = set(np.argpartition(a_flat[i], -k)[-k:].tolist())
        top_b = set(np.argpartition(b_flat[i], -k)[-k:].tolist())
        overlaps[i] = len(top_a & top_b) / float(k)
    return overlaps


def mean_std_ci95(values: np.ndarray) -> Tuple[float, float, float]:
    """[MY IMPLEMENTATION] Return (mean, sample std, 95% normal CI half-width)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci = 1.96 * s / math.sqrt(n) if n > 1 else 0.0
    return m, s, ci


def evaluate_stability(
    model: nn.Module,
    explainer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], np.ndarray],
    x: torch.Tensor,
    target_classes: torch.Tensor,
    noise_sigma: float = 0.0,
    shift_px: int = 0,
    seed: int = 42,
    top_k_frac: float = 0.10,
    attr_orig: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    [MY IMPLEMENTATION]
    Measure explanation stability when perturbing inputs with additive Gaussian noise
    (std = `noise_sigma`) and/or small spatial shifts (`shift_px` pixels).
    Target classes are held fixed (`target_classes`) so class switches do not mask sensitivity.
    """
    if attr_orig is None:
        attr_orig = explainer_fn(model, x, target_classes)

    x_pert = x.clone()
    if shift_px != 0:
        x_pert = torch.roll(x_pert, shifts=(shift_px, shift_px), dims=(2, 3))
    if noise_sigma > 0.0:
        gen = torch.Generator(device=x.device).manual_seed(seed)
        noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * noise_sigma
        x_pert = x_pert + noise

    attr_pert = explainer_fn(model, x_pert, target_classes)
    spearman_vals = spearman_rank_corr_batch(attr_orig, attr_pert)
    topk_vals = topk_overlap_batch(attr_orig, attr_pert, top_k_frac=top_k_frac)

    sm, ss, sci = mean_std_ci95(spearman_vals)
    km, ks, kci = mean_std_ci95(topk_vals)
    return {
        "spearman_mean": sm,
        "spearman_std": ss,
        "spearman_ci95": sci,
        "topk_mean": km,
        "topk_std": ks,
        "topk_ci95": kci,
        "spearman_vals": spearman_vals,
        "topk_vals": topk_vals,
    }


def _reinit_module(mod: nn.Module) -> None:
    """[MY IMPLEMENTATION] Re-initialize layer parameters cleanly for sanity checks."""
    if isinstance(mod, nn.Conv2d):
        nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif isinstance(mod, nn.Linear):
        nn.init.xavier_normal_(mod.weight)
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)


def cascading_weight_randomization(
    model: nn.Module,
    explainer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], np.ndarray],
    x: torch.Tensor,
    target_classes: torch.Tensor,
    seed: int = 42,
    top_k_frac: float = 0.10,
    nonbg_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, object]]:
    """
    [MY IMPLEMENTATION]
    Adebayo et al. (2018) Cascading Model Parameter Randomization Sanity Check:
      Starting from the intact trained model, randomize weights layer-by-layer
      from TOP (logits layer) down to BOTTOM (first conv layer) and measure
      Spearman correlation & Top-k overlap with the original intact explanation.
      Optionally computes `masked_spearman_mean` over `nonbg_mask` (non-background pixels).
    """
    torch.manual_seed(seed)
    base_attr = explainer_fn(model, x, target_classes)

    results: List[Dict[str, object]] = [{
        "step_idx": 0,
        "stage": "intact",
        "spearman_mean": 1.0,
        "spearman_img_std": 0.0,
        "spearman_ci95": 0.0,
        "masked_spearman_mean": 1.0,
        "masked_spearman_img_std": 0.0,
        "masked_spearman_ci95": 0.0,
        "topk_mean": 1.0,
        "topk_ci95": 0.0,
    }]

    work_model = copy.deepcopy(model)
    layers = work_model.get_randomizable_layers()
    for step_idx, (layer_name, layer_mod) in enumerate(layers, start=1):
        _reinit_module(layer_mod)
        rand_attr = explainer_fn(work_model, x, target_classes)
        rho = spearman_rank_corr_batch(base_attr, rand_attr, valid_mask=None)
        tk = topk_overlap_batch(base_attr, rand_attr, top_k_frac=top_k_frac)
        rm, r_img_std, rci = mean_std_ci95(rho)
        km, _, kci = mean_std_ci95(tk)

        if nonbg_mask is not None:
            rho_m = spearman_rank_corr_batch(base_attr, rand_attr, valid_mask=nonbg_mask)
            mm, m_img_std, mci = mean_std_ci95(rho_m)
        else:
            mm, m_img_std, mci = rm, r_img_std, rci

        results.append({
            "step_idx": step_idx,
            "stage": f"rand_through_{layer_name}",
            "spearman_mean": rm,
            "spearman_img_std": r_img_std,
            "spearman_ci95": rci,
            "masked_spearman_mean": mm,
            "masked_spearman_img_std": m_img_std,
            "masked_spearman_ci95": mci,
            "topk_mean": km,
            "topk_ci95": kci,
        })
    return results


@torch.no_grad()
def tabular_topk_deletion_check(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    shap_pos_class1: np.ndarray,
    k_values: Tuple[int, ...] = (1, 3, 5, 10),
    seed: int = 42,
    baseline_val: float = 0.0,
) -> List[Dict[str, object]]:
    """
    [MY IMPLEMENTATION]
    Independent faithfulness check for KernelSHAP on tabular models:
    Delete the top-k features for each test sample's predicted class (replacing
    them with `baseline_val`, e.g., standardized training mean 0.0) and measure
    the drop in predicted-class probability:
        drop = P(y=c_pred | x) - P(y=c_pred | x_{-k})
    Compares top-k |SHAP| and top-k supporting-class SHAP against k random features.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    probs_orig = predict_proba_fn(X)
    pred_cls = probs_orig.argmax(axis=1)
    p_orig = probs_orig[np.arange(n), pred_cls]

    # Signed SHAP attribution supporting the predicted class: +phi if pred==1 else -phi
    shap_pred = np.where(pred_cls[:, None] == 1, shap_pos_class1, -shap_pos_class1)
    shap_abs = np.abs(shap_pos_class1)

    rows: List[Dict[str, object]] = []
    for k in k_values:
        k_use = min(int(k), d)
        for strat_name, scores in [
            ("shap_top_abs", shap_abs),
            ("shap_top_supporting", shap_pred),
            ("random_features", None),
        ]:
            X_mod = X.copy()
            for i in range(n):
                if scores is None:
                    cols = rng.choice(d, size=k_use, replace=False)
                else:
                    cols = np.argsort(-scores[i])[:k_use]
                X_mod[i, cols] = baseline_val
            p_after = predict_proba_fn(X_mod)[np.arange(n), pred_cls]
            drops = p_orig - p_after
            dm, ds, dci = mean_std_ci95(drops)
            rows.append({
                "k": k_use,
                "strategy": strat_name,
                "n_samples": n,
                "orig_prob_mean": float(p_orig.mean()),
                "after_prob_mean": float(p_after.mean()),
                "prob_drop_mean": dm,
                "prob_drop_sample_std": ds,
                "prob_drop_ci95": dci,
            })
    return rows


def spurious_patch_mass(
    attributions: np.ndarray,
    patch_rows: Tuple[int, int] = (1, 4),
    patch_cols: Tuple[int, int] = (1, 4),
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Fraction of total absolute attribution mass landing inside the spurious patch
    region `[r0:r1, c0:c1]`. For a 3x3 patch on 28x28, a uniform baseline yields
    9 / 784 = 1.148% (`0.0115`).
    """
    arr = np.abs(np.asarray(attributions, dtype=np.float64))
    if arr.ndim == 4:
        arr = arr.mean(axis=1)
    r0, r1 = patch_rows
    c0, c1 = patch_cols
    patch_sum = arr[:, r0:r1, c0:c1].sum(axis=(1, 2))
    total_sum = arr.sum(axis=(1, 2))
    return np.where(total_sum > 1e-12, patch_sum / total_sum, 0.0)
