"""
measure.py — Honest computational efficiency and predictive quality measurements.

Measures:
- Parameter count, non-zero parameter count, sparsity %, serialized state_dict MB
- Analytical MACs and FLOPs per forward pass
- Wall-clock inference latency (median + IQR via time.perf_counter, warm-up runs)
  at batch size 1 and batch size 256
- Memory (NO tracemalloc for tensors):
    1) param_bytes: exact parameter buffer size
    2) analytic_activation_bytes: peak activation buffer size at batch B
    3) profiler_cpu_mem_bytes: torch.profiler CPU tensor peak (or CUDA peak if GPU)
- Predictive quality: accuracy, macro-F1, test NLL, Expected Calibration Error (ECE)
"""

import io
import statistics
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.profiler import ProfilerActivity, profile

from models import ConfigurableMLP


# ==============================================================================
# 1. PARAMETER, SIZE, AND ANALYTICAL FLOPs
# ==============================================================================

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, nonzero_params)."""
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p.detach() != 0).sum().item()) for p in model.parameters())
    return int(total), int(nonzero)


def serialized_size_mb(model: nn.Module) -> float:
    """
    [MY IMPLEMENTATION]
    Measure actual disk/serialized footprint in MiB by saving `state_dict()`
    to an in-memory buffer.
    """
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 ** 2)


def compute_analytic_macs_flops(model: ConfigurableMLP) -> Tuple[int, int]:
    """
    [MY IMPLEMENTATION]
    Compute analytical Multiply-Accumulates (MACs) and FLOPs per single input sample:
    - Each Linear(n_in, n_out): n_in * n_out MACs -> 2 * n_in * n_out + n_out FLOPs
    - Each ReLU hidden unit: 1 FLOP
    """
    macs = 0
    flops = 0
    for idx, layer in enumerate(model.layers):
        layer_macs = layer.in_features * layer.out_features
        macs += layer_macs
        # 2 FLOPs per MAC + bias add
        flops += 2 * layer_macs + (layer.out_features if layer.bias is not None else 0)
        if idx < len(model.layers) - 1:
            flops += layer.out_features  # ReLU comparison
    return int(macs), int(flops)


# ==============================================================================
# 2. MEMORY MEASUREMENTS (NO tracemalloc!)
# ==============================================================================

def measure_memory_breakdown(
    model: ConfigurableMLP,
    batch_size: int,
    device: torch.device,
) -> Dict[str, int]:
    """
    [MY IMPLEMENTATION]
    Report three distinct, clearly labeled memory quantities (in bytes):
    1. param_bytes:               exact storage of all model weights + biases
    2. analytic_activation_bytes: sum of input + all hidden/output tensor bytes for `batch_size`
    3. profiler_peak_bytes:       empirical peak tensor op memory via `torch.profiler`
                                  on CPU (or `torch.cuda.max_memory_allocated` on CUDA).
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    elem_size = next(model.parameters()).element_size()

    # Analytical activation footprint: input (B * 784) + each layer output (B * out)
    act_elems = batch_size * model.input_dim
    for layer in model.layers:
        act_elems += batch_size * layer.out_features
    analytic_act_bytes = int(act_elems * elem_size)

    model.eval()
    x_dummy = torch.randn(batch_size, model.input_dim, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = model(x_dummy)
        torch.cuda.synchronize(device)
        profiler_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
                _ = model(x_dummy)
        profiler_bytes = max(
            (max(0, int(e.cpu_memory_usage)) for e in prof.key_averages()), default=0
        )

    return {
        "param_bytes": int(param_bytes),
        "analytic_activation_bytes": analytic_act_bytes,
        "profiler_peak_bytes": int(profiler_bytes),
    }


# ==============================================================================
# 3. WALL-CLOCK INFERENCE LATENCY
# ==============================================================================

def measure_inference_latency_ms(
    model: ConfigurableMLP,
    batch_size: int,
    device: torch.device,
    warmup: int = 10,
    repeats: int = 50,
) -> Tuple[float, float]:
    """
    [MY IMPLEMENTATION]
    Measure inference latency in milliseconds using `time.perf_counter()`
    after warm-up calls, returning (median_ms, iqr_ms).
    """
    model.eval()
    x = torch.randn(batch_size, model.input_dim, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        times_ms: List[float] = []
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    med = statistics.median(times_ms)
    if len(times_ms) >= 4:
        qs = statistics.quantiles(times_ms, n=4)
        iqr = qs[2] - qs[0]
    else:
        iqr = max(times_ms) - min(times_ms)
    return round(med, 4), round(iqr, 4)


# ==============================================================================
# 4. PREDICTIVE QUALITY & CALIBRATION (ACCURACY, MACRO-F1, NLL, ECE)
# ==============================================================================

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    [MY IMPLEMENTATION]
    Compute Expected Calibration Error (ECE) with `n_bins` equal-width confidence bins:
        ECE = sum_{m=1}^{M} (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(labels)

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum())
        if count > 0:
            bin_acc = float(accuracies[in_bin].mean())
            bin_conf = float(confidences[in_bin].mean())
            ece += (count / n_total) * abs(bin_acc - bin_conf)

    return float(ece)


@torch.no_grad()
def evaluate_quality(
    model: ConfigurableMLP,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    """
    [MY IMPLEMENTATION]
    Evaluate accuracy, macro-F1, negative log-likelihood (NLL), and ECE on (X, y).
    """
    model.eval()
    all_logits: List[torch.Tensor] = []

    for start in range(0, X.size(0), batch_size):
        xb = X[start : start + batch_size].to(device)
        all_logits.append(model(xb).cpu())

    logits = torch.cat(all_logits, dim=0)
    nll = float(F.cross_entropy(logits, y).item())
    probs = torch.softmax(logits, dim=-1).numpy()
    preds = probs.argmax(axis=1)
    y_np = y.numpy()

    acc = float((preds == y_np).mean())
    macro_f1 = float(f1_score(y_np, preds, average="macro"))
    ece = compute_ece(probs, y_np, n_bins=15)

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "nll": round(nll, 6),
        "ece": round(ece, 6),
    }


def profile_model_efficiency(
    model: ConfigurableMLP,
    device: torch.device,
    warmup: int = 10,
    repeats: int = 50,
) -> Dict[str, Any]:
    """
    Collect all parameter, size, FLOPs, memory, and latency metrics for a model.
    """
    total_p, nonzero_p = count_parameters(model)
    size_mb = serialized_size_mb(model)
    macs, flops = compute_analytic_macs_flops(model)
    mem_b1 = measure_memory_breakdown(model, batch_size=1, device=device)
    mem_b256 = measure_memory_breakdown(model, batch_size=256, device=device)
    lat_b1, iqr_b1 = measure_inference_latency_ms(
        model, batch_size=1, device=device, warmup=warmup, repeats=repeats
    )
    lat_b256, iqr_b256 = measure_inference_latency_ms(
        model, batch_size=256, device=device, warmup=warmup, repeats=repeats
    )

    return {
        "total_params": total_p,
        "nonzero_params": nonzero_p,
        "sparsity": round(1.0 - nonzero_p / max(1, total_p), 6),
        "size_mb": round(size_mb, 4),
        "macs": macs,
        "flops": flops,
        "param_bytes": mem_b1["param_bytes"],
        "act_bytes_b1": mem_b1["analytic_activation_bytes"],
        "act_bytes_b256": mem_b256["analytic_activation_bytes"],
        "profiler_bytes_b1": mem_b1["profiler_peak_bytes"],
        "profiler_bytes_b256": mem_b256["profiler_peak_bytes"],
        "latency_b1_ms": lat_b1,
        "latency_b1_iqr_ms": iqr_b1,
        "latency_b256_ms": lat_b256,
        "latency_b256_iqr_ms": iqr_b256,
    }
