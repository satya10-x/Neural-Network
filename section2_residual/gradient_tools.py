"""
gradient_tools.py — Layer-wise gradient norm hooks and trainability diagnostics.

Records:
1. Activation gradient norms ||dL / dh_l||_2 for l = 0 .. L using tensor backward hooks
2. Weight gradient norms     ||dL / dW_l||_2 for blocks l = 0 .. L - 1
3. Gradient ratio            ||g_first|| / ||g_last|| = ||dL/dh_0|| / ||dL/dh_L||
4. Vanishing / Exploding flags with documented thresholds
5. Epochs to converge to a target training loss
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models import DeepMLP, PlainBlock, ResBlock


# ==============================================================================
# DOCUMENTED VANISHING / EXPLODING THRESHOLDS
# ==============================================================================
# Ratio R = ||dL/dh_0|| / ||dL/dh_L|| measures how much the gradient shrinks or
# amplifies from the output block back to the stem output h_0:
#   - Vanishing: R < 1e-3 (gradient decayed by >1000x across the network)
#                OR ||dL/dh_0|| < 1e-7 (effectively zero signal reaching input)
#   - Exploding: R > 1e3  (gradient amplified by >1000x)
#                OR non-finite (NaN / Inf) OR max ||dL/dh_l|| > 1e4
VANISHING_RATIO_THRESHOLD = 1e-3
EXPLODING_RATIO_THRESHOLD = 1e3
MIN_ABS_GRAD_THRESHOLD = 1e-7
MAX_ABS_GRAD_THRESHOLD = 1e4


def classify_gradient_health(
    grad_ratio: float,
    grad_norms_h: List[float],
) -> str:
    """
    [MY IMPLEMENTATION]
    Classify gradient propagation health into 'healthy', 'vanishing', or 'exploding'.
    """
    if not grad_norms_h or any(not math.isfinite(g) for g in grad_norms_h):
        return "exploding"
    if not math.isfinite(grad_ratio):
        return "exploding"
    if max(grad_norms_h) > MAX_ABS_GRAD_THRESHOLD or grad_ratio > EXPLODING_RATIO_THRESHOLD:
        return "exploding"
    if grad_norms_h[0] < MIN_ABS_GRAD_THRESHOLD or grad_ratio < VANISHING_RATIO_THRESHOLD:
        return "vanishing"
    return "healthy"


class GradientRecorder:
    """
    [MY IMPLEMENTATION]
    Attaches PyTorch backward hooks to hidden tensors h_0 .. h_L during a
    forward_with_hidden() call so exact ||dL/dh_l|| norms are captured cleanly
    during loss.backward() without manually retaining every intermediate tensor.
    """

    def __init__(self) -> None:
        self.captured_h_grads: Dict[int, float] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def attach(self, hidden_states: List[torch.Tensor]) -> None:
        """Register one backward hook per hidden state h_l (l = 0 .. L)."""
        self.clear()
        for layer_idx, h in enumerate(hidden_states):
            if not h.requires_grad:
                self.captured_h_grads[layer_idx] = 0.0
                continue

            def _make_hook(idx: int):
                def _hook(grad: torch.Tensor) -> None:
                    # L2 norm of dL/dh_idx across the batch
                    self.captured_h_grads[idx] = float(grad.detach().norm().item())
                return _hook

            self._handles.append(h.register_hook(_make_hook(layer_idx)))

    def get_ordered_h_norms(self, num_states: int) -> List[float]:
        """Return [||dL/dh_0||, ||dL/dh_1||, ..., ||dL/dh_L||]."""
        return [self.captured_h_grads.get(i, 0.0) for i in range(num_states)]

    def clear(self) -> None:
        """Remove registered hooks to prevent memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.captured_h_grads.clear()


def collect_weight_grad_norms(model: DeepMLP) -> List[float]:
    """
    [MY IMPLEMENTATION]
    Read ||dL/dW_l|| for each block l = 0 .. L - 1 after backward().
    For PlainBlock, reads `block.linear.weight.grad`.
    For ResBlock, computes the combined Frobenius norm of `linear1` and `linear2`
    weight gradients inside F(h).
    """
    norms: List[float] = []
    for block in model.blocks:
        if isinstance(block, PlainBlock):
            g = block.linear.weight.grad
            norms.append(float(g.detach().norm().item()) if g is not None else 0.0)
        elif isinstance(block, ResBlock):
            g1 = block.linear1.weight.grad
            g2 = block.linear2.weight.grad
            sq = 0.0
            if g1 is not None:
                sq += float(g1.detach().pow(2).sum().item())
            if g2 is not None:
                sq += float(g2.detach().pow(2).sum().item())
            norms.append(math.sqrt(sq))
    return norms


def measure_gradients_once(
    model: DeepMLP,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    criterion: nn.Module,
) -> Dict[str, object]:
    """
    [MY IMPLEMENTATION]
    Run one forward + backward pass and return:
    - grad_norms_h: list of ||dL/dh_l|| for l = 0 .. L
    - grad_norms_w: list of ||dL/dW_l|| for blocks l = 0 .. L - 1
    - grad_ratio:   ||dL/dh_0|| / (||dL/dh_L|| + 1e-12)
    - w_grad_ratio: ||dL/dW_0|| / (||dL/dW_{L-1}|| + 1e-12)
    - health_flag:  'healthy', 'vanishing', or 'exploding'
    """
    was_training = model.training
    # Use eval mode when measuring BN models on tiny probe batches if needed,
    # or train mode when batch_size >= 2 (consistent with training step).
    model.train(x_batch.size(0) > 1 and was_training)
    model.zero_grad(set_to_none=True)

    recorder = GradientRecorder()
    logits, hidden_states = model.forward_with_hidden(x_batch)
    recorder.attach(hidden_states)

    loss = criterion(logits, y_batch)
    loss.backward()

    grad_norms_h = recorder.get_ordered_h_norms(len(hidden_states))
    recorder.clear()

    grad_norms_w = collect_weight_grad_norms(model)
    model.zero_grad(set_to_none=True)
    model.train(was_training)

    g_first = grad_norms_h[0]
    g_last = grad_norms_h[-1]
    grad_ratio = g_first / (g_last + 1e-12) if g_last > 0 or g_first == 0 else float("inf")

    w_first = grad_norms_w[0] if grad_norms_w else 0.0
    w_last = grad_norms_w[-1] if grad_norms_w else 0.0
    w_grad_ratio = w_first / (w_last + 1e-12) if w_last > 0 or w_first == 0 else float("inf")

    health_flag = classify_gradient_health(grad_ratio, grad_norms_h)

    return {
        "grad_norms_h": grad_norms_h,
        "grad_norms_w": grad_norms_w,
        "grad_ratio": float(grad_ratio),
        "w_grad_ratio": float(w_grad_ratio),
        "health_flag": health_flag,
    }


def epochs_to_target_loss(
    loss_history: List[float],
    target_loss: float,
) -> Optional[int]:
    """
    [MY IMPLEMENTATION]
    Return the 1-based epoch number where training loss first drops <= target_loss,
    or None if the model never converged to target_loss.
    """
    for epoch_idx, loss_val in enumerate(loss_history, start=1):
        if math.isfinite(loss_val) and loss_val <= target_loss:
            return epoch_idx
    return None


@torch.no_grad()
def measure_residual_branch_usage(
    model: DeepMLP,
    x_batch: torch.Tensor,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Measure whether residual blocks actually transform activations or sit idle:
    For each ResBlock l = 0 .. L - 1, compute:
      - raw_ratio   = ||F(h_l)||_2 / (||h_l||_2 + 1e-12)
      - scaled_ratio = ||alpha * F(h_l)||_2 / (||h_l||_2 + 1e-12)
    Returns mean and max across all blocks (NaN if model has no ResBlocks or diverges).
    """
    was_training = model.training
    model.eval()

    h = model.stem_linear(x_batch)
    if model.stem_bn is not None:
        h = model.stem_bn(h)
    h = model.stem_act(h)

    raw_ratios: List[float] = []
    scaled_ratios: List[float] = []

    for block in model.blocks:
        if isinstance(block, ResBlock):
            f_h = block.forward_residual_branch(h)
            h_norm = float(h.norm().item())
            f_norm = float(f_h.norm().item())
            if not (math.isfinite(h_norm) and math.isfinite(f_norm)):
                model.train(was_training)
                return {
                    "mean_F_over_h": float("nan"),
                    "max_F_over_h": float("nan"),
                    "mean_alphaF_over_h": float("nan"),
                    "max_alphaF_over_h": float("nan"),
                }
            denom = h_norm + 1e-12
            raw_ratios.append(f_norm / denom)
            scaled_ratios.append((abs(block.alpha) * f_norm) / denom)
        h = block(h)

    model.train(was_training)
    if not raw_ratios:
        return {
            "mean_F_over_h": float("nan"),
            "max_F_over_h": float("nan"),
            "mean_alphaF_over_h": float("nan"),
            "max_alphaF_over_h": float("nan"),
        }
    return {
        "mean_F_over_h": sum(raw_ratios) / len(raw_ratios),
        "max_F_over_h": max(raw_ratios),
        "mean_alphaF_over_h": sum(scaled_ratios) / len(scaled_ratios),
        "max_alphaF_over_h": max(scaled_ratios),
    }


@torch.no_grad()
def measure_dead_relu_fraction(
    model: DeepMLP,
    x_batch: torch.Tensor,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Directly measure the fraction of ReLU neurons whose output is strictly <= 0
    for EVERY sample in `x_batch` (i.e., permanently inactive / dead on the batch).
    """
    was_training = model.training
    model.eval()

    dead_counts: List[int] = []
    total_counts: List[int] = []
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _relu_hook(_module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        # out has shape (B, width); neuron j is dead on batch if max_b out[b, j] <= 0
        if not torch.isfinite(out).all():
            dead_counts.append(out.size(-1))
            total_counts.append(out.size(-1))
            return
        dead_mask = (out <= 0.0).all(dim=0)
        dead_counts.append(int(dead_mask.sum().item()))
        total_counts.append(int(dead_mask.numel()))

    for m in model.modules():
        if isinstance(m, nn.ReLU):
            handles.append(m.register_forward_hook(_relu_hook))

    try:
        _ = model(x_batch)
    finally:
        for hd in handles:
            hd.remove()
        model.train(was_training)

    if not total_counts or sum(total_counts) == 0:
        return {"dead_relu_frac": float("nan"), "dead_relu_layer_max_frac": float("nan")}

    layer_fracs = [d / t for d, t in zip(dead_counts, total_counts)]
    return {
        "dead_relu_frac": sum(dead_counts) / sum(total_counts),
        "dead_relu_layer_max_frac": max(layer_fracs),
    }
