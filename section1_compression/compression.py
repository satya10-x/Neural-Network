"""
compression.py — Structured pruning, unstructured magnitude pruning, random pruning,
and temperature-scaled Knowledge Distillation.

Course: Neural Processing & Systems (B.Tech)
"""

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import ConfigurableMLP


# ==============================================================================
# 1. STRUCTURED NEURON PRUNING (PHYSICALLY SHRINKS NETWORK ARCHITECTURE)
# ==============================================================================

def compute_neuron_keep_indices(
    model: ConfigurableMLP,
    keep_fraction: float,
    criterion: str = "l2",
    seed: int = 42,
) -> List[torch.Tensor]:
    """
    [MY IMPLEMENTATION]
    Select which neurons to KEEP in each hidden layer of `model`:
    - criterion='l2':     keep neurons with largest L2 norm of incoming weights ||W[j, :]||_2
    - criterion='random': keep a uniformly random subset of neurons (control baseline)

    Returns a list of 1D sorted index tensors (one per hidden layer).
    """
    if keep_fraction <= 0.0 or keep_fraction > 1.0:
        raise ValueError(f"keep_fraction must be in (0, 1], got {keep_fraction}")

    gen = torch.Generator()
    gen.manual_seed(seed)

    keep_indices_list: List[torch.Tensor] = []
    # Hidden layers are layers[0 .. len-2]; final layer[len-1] maps to fixed classes
    for layer in model.layers[:-1]:
        n_out = layer.out_features
        n_keep = max(1, int(round(n_out * keep_fraction)))

        if criterion == "l2":
            # Incoming weight L2 norm per neuron (row of weight matrix)
            scores = layer.weight.detach().norm(p=2, dim=1)
        elif criterion == "random":
            scores = torch.rand(n_out, generator=gen, device=layer.weight.device)
        else:
            raise ValueError(f"Unknown pruning criterion: {criterion!r}")

        top_idx = torch.topk(scores, k=n_keep, largest=True).indices
        top_idx_sorted = torch.sort(top_idx).values
        keep_indices_list.append(top_idx_sorted)

    return keep_indices_list


@torch.no_grad()
def build_physically_pruned_mlp(
    model: ConfigurableMLP,
    keep_indices_list: List[torch.Tensor],
) -> ConfigurableMLP:
    """
    [MY IMPLEMENTATION]
    Physically construct a SMALLER dense ConfigurableMLP containing only the
    kept neurons from `keep_indices_list`, copying the corresponding weight rows
    and columns directly so parameter count, file size, and dense FLOPs all drop.
    """
    new_hidden_dims = [int(idx.numel()) for idx in keep_indices_list]
    pruned_model = ConfigurableMLP(
        input_dim=model.input_dim,
        hidden_dims=new_hidden_dims,
        num_classes=model.num_classes,
    ).to(next(model.parameters()).device)

    prev_keep = None  # None means keep all input features (784)
    for layer_idx, src_layer in enumerate(model.layers):
        dst_layer = pruned_model.layers[layer_idx]
        w = src_layer.weight.detach()
        b = src_layer.bias.detach() if src_layer.bias is not None else None

        # Slice input columns (from previous layer's kept neurons)
        if prev_keep is not None:
            w = w[:, prev_keep]

        # Slice output rows for hidden layers (leave final class-logit layer intact)
        if layer_idx < len(model.layers) - 1:
            cur_keep = keep_indices_list[layer_idx]
            w = w[cur_keep, :]
            if b is not None:
                b = b[cur_keep]
            prev_keep = cur_keep
        else:
            prev_keep = None

        dst_layer.weight.copy_(w)
        if dst_layer.bias is not None and b is not None:
            dst_layer.bias.copy_(b)

    return pruned_model


def structured_prune_mlp(
    model: ConfigurableMLP,
    keep_fraction: float,
    criterion: str = "l2",
    seed: int = 42,
) -> Tuple[ConfigurableMLP, List[torch.Tensor]]:
    """
    [MY IMPLEMENTATION]
    End-to-end structured neuron pruning: score neurons -> physically build smaller MLP.
    """
    keep_indices = compute_neuron_keep_indices(
        model, keep_fraction=keep_fraction, criterion=criterion, seed=seed
    )
    pruned = build_physically_pruned_mlp(model, keep_indices)
    return pruned, keep_indices


@torch.no_grad()
def mask_pruned_neurons_copy(
    model: ConfigurableMLP,
    keep_indices_list: List[torch.Tensor],
) -> ConfigurableMLP:
    """
    [MY IMPLEMENTATION]
    Create a copy of `model` where pruned neurons are zero-masked in-place
    (keeping original layer widths). Used by unit tests to prove exact numerical
    equivalence with `build_physically_pruned_mlp`.
    """
    masked = copy.deepcopy(model)
    for layer_idx, keep_idx in enumerate(keep_indices_list):
        layer = masked.layers[layer_idx]
        mask = torch.zeros(layer.out_features, dtype=torch.bool, device=layer.weight.device)
        mask[keep_idx] = True
        layer.weight[~mask, :] = 0.0
        if layer.bias is not None:
            layer.bias[~mask] = 0.0
    return masked


# ==============================================================================
# 2. UNSTRUCTURED MAGNITUDE PRUNING (SPARSE MASK, DENSE SHAPE UNCHANGED)
# ==============================================================================

@torch.no_grad()
def unstructured_prune_mlp(
    model: ConfigurableMLP,
    sparsity: float,
) -> Tuple[ConfigurableMLP, Dict[int, torch.Tensor]]:
    """
    [MY IMPLEMENTATION]
    Global unstructured magnitude pruning:
    Zero out the smallest `sparsity` fraction of weights across all Linear.weight
    matrices while keeping the dense tensor shapes unchanged.

    Returns (pruned_model_copy, masks_dict).
    """
    if sparsity < 0.0 or sparsity >= 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")

    pruned = copy.deepcopy(model)
    for p in pruned.parameters():
        p.requires_grad_(True)
    if sparsity == 0.0:
        masks = {i: torch.ones_like(l.weight, dtype=torch.bool) for i, l in enumerate(pruned.layers)}
        return pruned, masks

    # Gather magnitudes across all weight matrices to compute global threshold
    all_weights = torch.cat([l.weight.detach().abs().flatten() for l in pruned.layers])
    n_prune = int(round(sparsity * all_weights.numel()))
    if n_prune == 0:
        masks = {i: torch.ones_like(l.weight, dtype=torch.bool) for i, l in enumerate(pruned.layers)}
        return pruned, masks

    # Threshold is the n_prune-th smallest magnitude
    threshold = torch.kthvalue(all_weights, k=n_prune).values

    masks: Dict[int, torch.Tensor] = {}
    for i, layer in enumerate(pruned.layers):
        keep_mask = layer.weight.detach().abs() > threshold
        layer.weight.mul_(keep_mask.to(layer.weight.dtype))
        masks[i] = keep_mask

    return pruned, masks


# ==============================================================================
# 3. KNOWLEDGE DISTILLATION LOSS (HINTON ET AL., 2015)
# ==============================================================================

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Compute Hinton et al. (2015) Knowledge Distillation objective:
        L = alpha * CE(y, p_s) + (1 - alpha) * T^2 * KL(p_t^T || p_s^T)

    Notes:
    - At T = 1.0 and alpha = 1.0, (1 - alpha) = 0, so L equals plain CE(y, p_s).
    - Multiplication by T^2 compensates for the 1/T^2 scaling of gradients
      through softmax(z / T), keeping hard- and soft-target gradients balanced.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    # Hard-target cross-entropy at T=1
    # [PYTORCH PRIMITIVE]
    ce_loss = F.cross_entropy(student_logits, labels)
    if alpha == 1.0:
        return ce_loss

    # Soft targets at temperature T
    # [PYTORCH PRIMITIVE] F.log_softmax, F.softmax, F.kl_div
    log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
    p_t = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean")

    return alpha * ce_loss + (1.0 - alpha) * (temperature ** 2) * kl_loss
