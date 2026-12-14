"""
explainers.py — Explainability methods for Section 5 (image and tabular).

Course: Neural Processing & Systems (B.Tech)
Topic: Can a Neural Network Explain Its Own Predictions?

EXPLICIT ATTRIBUTION OF CODE ORIGIN (as required for viva & report):
  [MY IMPLEMENTATION]
    - grad_cam: Grad-CAM using forward/backward hooks + global average pooling
      of layer gradients + ReLU + bilinear upsampling
    - vanilla_gradient_saliency: |d(logit_c) / dx| input-gradient saliency map
    - random_attribution_baseline: uninformative Uniform(0, 1) attribution baseline

  [LIBRARY]
    - integrated_gradients_attr: Captum `captum.attr.IntegratedGradients`
    - shap_image_attr:           SHAP `shap.GradientExplainer` (optional image subset)
    - shap_tabular_explain:      SHAP `shap.KernelExplainer` (exact additivity check)
    - lime_tabular_explain:      LIME `lime.lime_tabular.LimeTabularExplainer`
"""

from typing import Callable, Dict, List, Optional, Tuple

from captum.attr import IntegratedGradients
import lime.lime_tabular
import numpy as np
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. [MY IMPLEMENTATION] IMAGE EXPLAINERS (NO ATTRIBUTION LIBRARIES)
# ==============================================================================

def grad_cam(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[torch.Tensor] = None,
    target_layer: Optional[nn.Module] = None,
    layer_name: str = "conv2",
    normalize: bool = True,
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017):
        1. Forward hook records feature maps A^k at `target_layer`.
        2. Full backward hook records gradients d(y^c) / d(A^k).
        3. Channel importance weights: alpha_k = (1 / Z) * sum_{i,j} (dy^c / dA^k_{ij}).
        4. Weighted sum + ReLU: L = ReLU(sum_k alpha_k * A^k).
        5. Bilinearly upsample L from feature spatial size to input (H, W).

    Parameters
    ----------
    model        : CNN returning logits (B, C).
    x            : Input image batch of shape (B, C_in, H, W).
    target_class : Tensor of shape (B,) with class indices; if None, uses argmax(logits).
    target_layer : Explicit nn.Module to hook; if None, resolves via `model.get_target_layer(layer_name)`.
    layer_name   : Layer name used when `target_layer` is None.
    normalize    : If True, scales each map by its per-image max (unless all zero).

    Returns
    -------
    np.ndarray of shape (B, H, W) with non-negative float32 Grad-CAM heatmaps.
    """
    model.eval()
    if target_layer is None:
        if hasattr(model, "get_target_layer"):
            target_layer = model.get_target_layer(layer_name)
        else:
            raise ValueError("Provide either `target_layer` or a model implementing `get_target_layer`.")

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def _fwd_hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_mod: nn.Module, _grad_in: Tuple[Optional[torch.Tensor], ...], grad_out: Tuple[Optional[torch.Tensor], ...]) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        x_req = x.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x_req)

        if target_class is None:
            targets = logits.detach().argmax(dim=1)
        else:
            targets = target_class.to(logits.device).long()

        # Sum selected class logits across batch (sample outputs are independent)
        selected = logits.gather(1, targets.view(-1, 1)).squeeze(1).sum()
        selected.backward()

        act = activations[0].detach()       # (B, K, H_f, W_f)
        grad = gradients[0].detach()        # (B, K, H_f, W_f)

        # Global average pooling over spatial dimensions -> (B, K, 1, 1)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))  # (B, 1, H_f, W_f)

        # Bilinear upsampling back to image spatial dimensions (H, W)
        cam_up = F.interpolate(
            cam, size=(x.size(2), x.size(3)), mode="bilinear", align_corners=False
        ).squeeze(1)  # (B, H, W)

        if normalize:
            max_vals = cam_up.amax(dim=(1, 2), keepdim=True)
            cam_up = torch.where(max_vals > 1e-12, cam_up / max_vals, cam_up)

        return cam_up.cpu().numpy().astype(np.float32)
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)


def vanilla_gradient_saliency(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[torch.Tensor] = None,
    use_abs: bool = True,
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Vanilla Gradient Saliency (Simonyan et al., 2014):
        S_c(x) = |d(y^c) / dx|   (or signed d(y^c)/dx if use_abs=False)

    Handles (B, 1, H, W) images -> returns (B, H, W),
    or (B, D) tabular -> returns (B, D).
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    x_in = x.detach().clone().requires_grad_(True)
    logits = model(x_in)

    if target_class is None:
        targets = logits.detach().argmax(dim=1)
    else:
        targets = target_class.to(logits.device).long()

    selected = logits.gather(1, targets.view(-1, 1)).squeeze(1).sum()
    selected.backward()

    grad = x_in.grad.detach()
    if use_abs:
        grad = grad.abs()
    if grad.dim() == 4:
        # Collapse input channels (1 for grayscale, max/sum across C if multi-channel)
        grad = grad.mean(dim=1)
    model.zero_grad(set_to_none=True)
    return grad.cpu().numpy().astype(np.float32)


def random_attribution_baseline(
    x: torch.Tensor,
    seed: int = 42,
) -> np.ndarray:
    """
    [MY IMPLEMENTATION]
    Uninformative control baseline: uniform random pixel scores in [0, 1].
    A valid explanation method must beat this on Deletion/Insertion AUC
    and change significantly more than random alignment under sanity checks.
    """
    rng = np.random.default_rng(seed)
    if x.dim() == 4:
        shape = (x.size(0), x.size(2), x.size(3))
    else:
        shape = (x.size(0), x.size(1))
    return rng.uniform(0.0, 1.0, size=shape).astype(np.float32)


# ==============================================================================
# 2. [LIBRARY] ATTRIBUTION METHODS (CAPTUM, SHAP, LIME)
# ==============================================================================

def integrated_gradients_attr(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[torch.Tensor] = None,
    baseline: Optional[torch.Tensor] = None,
    n_steps: int = 32,
    use_abs: bool = True,
) -> np.ndarray:
    """
    [LIBRARY: Captum `captum.attr.IntegratedGradients`]
    Computes Integrated Gradients (Sundararajan et al., 2017):
        IG_i(x) = (x_i - x'_i) * integral_{0}^{1} (dF(x' + a(x - x')) / dx_i) da
    evaluated via Gauss-Legendre quadrature over `n_steps`.
    """
    model.eval()
    ig = IntegratedGradients(model)  # [LIBRARY]

    with torch.no_grad():
        logits = model(x)
        targets = logits.argmax(dim=1) if target_class is None else target_class.to(logits.device).long()

    if baseline is None:
        # Zero-pixel baseline in Fashion-MNIST normalized coordinates is roughly x.min()
        base = torch.zeros_like(x)
    else:
        base = baseline.to(x.device)
        if base.dim() < x.dim():
            base = base.unsqueeze(0)
        base = base.expand_as(x)

    attr = ig.attribute(
        x.detach(),
        baselines=base,
        target=targets,
        n_steps=n_steps,
        internal_batch_size=min(64, max(1, x.size(0))),
    )
    if use_abs:
        attr = attr.abs()
    if attr.dim() == 4:
        attr = attr.mean(dim=1)
    return attr.detach().cpu().numpy().astype(np.float32)


def shap_image_attr(
    model: nn.Module,
    x: torch.Tensor,
    background: torch.Tensor,
    target_class: Optional[torch.Tensor] = None,
    nsamples: int = 50,
    use_abs: bool = True,
) -> np.ndarray:
    """
    [LIBRARY: SHAP `shap.GradientExplainer`]
    Optional SHAP image attributions on a small test subset. Computes expected
    gradients over `background` samples.
    """
    model.eval()
    with torch.no_grad():
        logits = model(x)
        targets = (
            logits.argmax(dim=1).cpu().numpy()
            if target_class is None
            else target_class.cpu().numpy().astype(int)
        )

    explainer = shap.GradientExplainer(model, background)  # [LIBRARY]
    shap_vals = explainer.shap_values(x, nsamples=nsamples)  # list[C] or array

    # Handle both old list-of-classes API and new (B, C_in, H, W, C_out) array API
    if isinstance(shap_vals, list):
        out = np.zeros((x.size(0), x.size(2), x.size(3)), dtype=np.float32)
        for i in range(x.size(0)):
            arr = np.asarray(shap_vals[int(targets[i])][i])
            out[i] = arr.mean(axis=0)
    else:
        arr = np.asarray(shap_vals)
        out = np.zeros((x.size(0), x.size(2), x.size(3)), dtype=np.float32)
        if arr.ndim == 5:
            # (B, 1, H, W, num_classes)
            for i in range(x.size(0)):
                out[i] = arr[i, 0, :, :, int(targets[i])]
        elif arr.ndim == 4:
            out = arr.mean(axis=1)
        else:
            raise ValueError(f"Unexpected SHAP image array shape: {arr.shape}")

    if use_abs:
        out = np.abs(out)
    return out.astype(np.float32)


def shap_tabular_explain(
    predict_pos_prob_fn: Callable[[np.ndarray], np.ndarray],
    X_background: np.ndarray,
    X_explain: np.ndarray,
    nsamples: int = 200,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    [LIBRARY: SHAP `shap.KernelExplainer`]
    Explains scalar prediction `f(x) = P(y=1 | x)` on tabular inputs.
    Weighted regression guarantees exact local additivity:
        expected_value + sum_j phi_j(x) ~= f(x)

    Returns (shap_matrix of shape (M, D), expected_value scalar).
    """
    np.random.seed(seed)
    explainer = shap.KernelExplainer(predict_pos_prob_fn, X_background)  # [LIBRARY]
    vals = explainer.shap_values(X_explain, nsamples=nsamples, silent=True)
    if isinstance(vals, list):
        vals = vals[0]
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = float(np.asarray(ev).ravel()[0])
    else:
        ev = float(ev)
    return np.asarray(vals, dtype=np.float32), ev


def lime_tabular_explain(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X_train: np.ndarray,
    feature_names: List[str],
    X_explain: np.ndarray,
    num_samples: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """
    [LIBRARY: LIME `lime.lime_tabular.LimeTabularExplainer`]
    Fits a sparse local linear surrogate around each tabular test sample x
    for class 1 (positive class), returning dense matrix of shape (M, D).
    """
    num_features = len(feature_names)
    explainer = lime.lime_tabular.LimeTabularExplainer(  # [LIBRARY]
        training_data=np.asarray(X_train, dtype=np.float64),
        feature_names=feature_names,
        class_names=["malignant", "benign"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    out = np.zeros((X_explain.shape[0], num_features), dtype=np.float32)
    for i in range(X_explain.shape[0]):
        exp = explainer.explain_instance(
            np.asarray(X_explain[i], dtype=np.float64),
            predict_proba_fn,
            labels=(1,),
            num_features=num_features,
            num_samples=num_samples,
        )
        for feat_idx, weight in exp.as_map()[1]:
            out[i, int(feat_idx)] = float(weight)
    return out
