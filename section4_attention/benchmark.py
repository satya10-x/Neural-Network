"""
benchmark.py — Benchmarking suite for attention mechanisms and baselines.

Measures:
- Wall-clock execution time using `time.perf_counter()` (with warm-up runs,
  median + IQR over repeats, and `torch.cuda.synchronize()` when on GPU).
- Peak memory using:
    1) `torch.cuda.max_memory_allocated()` (if CUDA GPU)
    2) `torch.profiler` CPU tensor memory tracking (because Python `tracemalloc`
       does not track C++ ATen allocations made by PyTorch on CPU)
    3) `tracemalloc` peak Python heap (kept separately for completeness)
    4) Analytical score/state matrix bytes
- Exact analytical FLOPs (using 2 FLOPs per multiply-add).

All results are saved to `results/benchmark.csv`.
"""

import gc
import math
import os
import statistics
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile

from attention import (
    full_attention,
    linear_attention,
    linear_layer_baseline,
    multi_head_attention,
    simple_rnn_baseline,
    sparse_attention,
)


# ==============================================================================
# HARDWARE & TIMING HELPERS
# ==============================================================================

def get_default_device() -> torch.device:
    """Use CUDA GPU automatically if available; otherwise run on CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU kernels before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_wall_time_ms(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 2,
    repeats: int = 10,
) -> Tuple[float, float, float]:
    """
    [MY IMPLEMENTATION]
    Time `fn()` cleanly:
    1. Run `warmup` untimed calls so caches / thread pools / JIT are warm.
    2. Run `repeats` timed calls with `time.perf_counter()`.
    3. Return (median_ms, iqr_ms, min_ms) — median resists OS jitter better than mean.
    """
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        sync_device(device)

        times_ms: List[float] = []
        for _ in range(repeats):
            sync_device(device)
            t0 = time.perf_counter()
            fn()
            sync_device(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    median_ms = statistics.median(times_ms)
    min_ms = min(times_ms)
    if len(times_ms) >= 4:
        qs = statistics.quantiles(times_ms, n=4)
        iqr_ms = qs[2] - qs[0]
    else:
        iqr_ms = max(times_ms) - min(times_ms)
    return median_ms, iqr_ms, min_ms


def measure_memory_bytes(
    fn: Callable[[], Any],
    device: torch.device,
) -> Tuple[int, int]:
    """
    [MY IMPLEMENTATION]
    Measure peak memory during a single call to `fn()`:
    - Returns `(tensor_peak_bytes, python_tracemalloc_bytes)`.
    - On CUDA: uses `torch.cuda.max_memory_allocated(device)`.
    - On CPU: uses `torch.profiler` to capture C++ ATen tensor allocations,
      and `tracemalloc` to capture Python object allocations.
    """
    gc.collect()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        tracemalloc.start()
        with torch.no_grad():
            fn()
        sync_device(device)
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        tensor_peak = int(torch.cuda.max_memory_allocated(device))
        return tensor_peak, int(py_peak)

    # CPU path: measure Python heap via tracemalloc
    tracemalloc.start()
    with torch.no_grad():
        fn()
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # CPU path: measure C++ tensor memory via PyTorch profiler
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            fn()
    events = prof.key_averages()
    tensor_peak = max((max(0, int(e.cpu_memory_usage)) for e in events), default=0)
    return tensor_peak, int(py_peak)


# ==============================================================================
# ANALYTICAL MEMORY & FLOPs ESTIMATORS
# ==============================================================================

def dtype_num_bytes(dtype: torch.dtype) -> int:
    """Bytes per scalar element for the given dtype."""
    return torch.tensor([], dtype=dtype).element_size()


def estimate_score_matrix_bytes(
    method: str,
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
    window_size: int,
    dtype: torch.dtype,
) -> int:
    """
    [MY IMPLEMENTATION]
    Compute the exact byte size of the largest intermediate attention/state matrix:
    - full:   (B, H, N, N) score matrix -> O(N^2)
    - sparse: (B, H, L_q, L_k) chunk matrix where L_q = min(N, max(32, w)),
              L_k = min(N, L_q + 2*(w//2)) -> O(w^2), independent of N!
    - linear: (B, H, d_k, d_k) K^T V summary matrix -> O(d^2 / H)
    - rnn / linear_layer: 0 (no pairwise attention matrix)
    """
    elem = dtype_num_bytes(dtype)
    d_k = d_model // num_heads

    if method == "full":
        return batch_size * num_heads * seq_len * seq_len * elem
    if method == "sparse":
        half_w = window_size // 2
        chunk_size = max(32, min(seq_len, window_size))
        l_k = min(seq_len, chunk_size + 2 * half_w)
        return batch_size * num_heads * chunk_size * l_k * elem
    if method == "linear":
        return batch_size * num_heads * d_k * d_k * elem
    return 0


def estimate_analytical_flops(
    method: str,
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
    window_size: int,
) -> int:
    """
    [MY IMPLEMENTATION]
    Analytical FLOPs (2 FLOPs per multiply-add) for the attention / baseline kernel
    (excluding Q/K/V linear projections so full/sparse/linear compare fairly):
    - full:   4 * B * N^2 * d + 5 * B * H * N^2
    - sparse: sum over chunks of (4 * B * H * L_q * L_k * d_k + 5 * B * H * L_q * L_k)
              which scales as O(B * N * w * d)
    - linear: 4 * B * N * d^2 / H + 5 * B * N * d
    - rnn:    4 * B * N * d^2 + 2 * B * N * d
    - linear_layer: 2 * B * N * d^2
    """
    d_k = d_model // num_heads

    if method == "full":
        qk_and_av = 4 * batch_size * (seq_len ** 2) * d_model
        softmax_ops = 5 * batch_size * num_heads * (seq_len ** 2)
        return int(qk_and_av + softmax_ops)

    if method == "sparse":
        half_w = window_size // 2
        chunk_size = max(32, min(seq_len, window_size))
        total_qk_pairs = 0
        for q_start in range(0, seq_len, chunk_size):
            q_end = min(q_start + chunk_size, seq_len)
            k_start = max(0, q_start - half_w)
            k_end = min(seq_len, q_end + half_w)
            total_qk_pairs += (q_end - q_start) * (k_end - k_start)
        qk_and_av = 4 * batch_size * num_heads * total_qk_pairs * d_k
        softmax_ops = 5 * batch_size * num_heads * total_qk_pairs
        return int(qk_and_av + softmax_ops)

    if method == "linear":
        matmuls = 4 * batch_size * seq_len * (d_model ** 2) // num_heads
        feature_and_norm = 5 * batch_size * seq_len * d_model
        return int(matmuls + feature_and_norm)

    if method == "rnn":
        return int(4 * batch_size * seq_len * (d_model ** 2) + 2 * batch_size * seq_len * d_model)

    if method == "linear_layer":
        return int(2 * batch_size * seq_len * (d_model ** 2))

    raise ValueError(f"Unknown method: {method}")


# ==============================================================================
# INPUT GENERATORS & SINGLE-RUN DISPATCH
# ==============================================================================

def make_inputs(
    batch_size: int,
    seq_len: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
    input_type: str = "random",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    [MY IMPLEMENTATION]
    Create (Q, K, V) tensors of shape (B, N, d_model):
    - "random": i.i.d. standard normal entries
    - "structured": smooth positional sinusoids + small local noise, mimicking
      real sequences where nearby tokens are more correlated than distant ones.
    """
    if input_type == "random":
        Q = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)
        K = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)
        V = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)
        return Q, K, V

    if input_type == "structured":
        pos = torch.linspace(0, 8 * math.pi, seq_len, device=device, dtype=torch.float32)
        freq = torch.linspace(1.0, 4.0, d_model, device=device, dtype=torch.float32)
        # Smooth signal where nearby positions have high inner product
        base = torch.sin(pos.unsqueeze(1) * freq.unsqueeze(0))
        base = base.unsqueeze(0).expand(batch_size, -1, -1).to(dtype)
        Q = base + 0.15 * torch.randn_like(base)
        K = base + 0.15 * torch.randn_like(base)
        V = torch.cos(pos.unsqueeze(1) * freq.unsqueeze(0)).unsqueeze(0).expand(
            batch_size, -1, -1
        ).to(dtype)
        return Q, K, V

    raise ValueError(f"Unknown input_type: {input_type}")


def build_callable(
    method: str,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    num_heads: int,
    window_size: int,
) -> Callable[[], torch.Tensor]:
    """Return a zero-arg callable executing the requested method cleanly."""
    B, N, d = Q.shape
    device, dtype = Q.device, Q.dtype

    if method in ("full", "sparse", "linear"):
        return lambda: multi_head_attention(
            Q, K, V, num_heads=num_heads, mode=method, window_size=window_size
        )
    if method == "rnn":
        W_ih = torch.randn(d, d, device=device, dtype=dtype) * (1.0 / math.sqrt(d))
        W_hh = torch.randn(d, d, device=device, dtype=dtype) * (1.0 / math.sqrt(d))
        return lambda: simple_rnn_baseline(Q, W_ih, W_hh)
    if method == "linear_layer":
        W = torch.randn(d, d, device=device, dtype=dtype) * (1.0 / math.sqrt(d))
        return lambda: linear_layer_baseline(Q, W)

    raise ValueError(f"Unknown method: {method}")


def run_single_benchmark(
    experiment: str,
    method: str,
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
    window_size: int,
    device: torch.device,
    dtype: torch.dtype,
    input_type: str = "random",
    warmup: int = 2,
    repeats: int = 10,
    compute_rel_error: bool = False,
) -> Dict[str, Any]:
    """
    [MY IMPLEMENTATION]
    Run one configuration, handling Out-Of-Memory (OOM) errors gracefully.
    """
    row: Dict[str, Any] = {
        "experiment": experiment,
        "method": method,
        "device": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "input_type": input_type,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "d_model": d_model,
        "num_heads": num_heads,
        "d_k": d_model // num_heads,
        "window_size": window_size if method == "sparse" else 0,
        "median_time_ms": float("nan"),
        "iqr_time_ms": float("nan"),
        "min_time_ms": float("nan"),
        "peak_mem_bytes": 0,
        "tracemalloc_bytes": 0,
        "score_matrix_bytes": estimate_score_matrix_bytes(
            method, batch_size, seq_len, d_model, num_heads, window_size, dtype
        ),
        "analytical_flops": estimate_analytical_flops(
            method, batch_size, seq_len, d_model, num_heads, window_size
        ),
        "rel_error_vs_full": float("nan"),
        "status": "ok",
    }

    try:
        Q, K, V = make_inputs(batch_size, seq_len, d_model, device, dtype, input_type)
        fn = build_callable(method, Q, K, V, num_heads, window_size)

        median_ms, iqr_ms, min_ms = measure_wall_time_ms(
            fn, device=device, warmup=warmup, repeats=repeats
        )
        tensor_mem, py_mem = measure_memory_bytes(fn, device=device)

        row["median_time_ms"] = round(median_ms, 4)
        row["iqr_time_ms"] = round(iqr_ms, 4)
        row["min_time_ms"] = round(min_ms, 4)
        row["peak_mem_bytes"] = tensor_mem
        row["tracemalloc_bytes"] = py_mem

        if compute_rel_error and method in ("sparse", "linear"):
            with torch.no_grad():
                out_ref = multi_head_attention(Q, K, V, num_heads=num_heads, mode="full")
                out_approx = fn()
                denom = torch.linalg.norm(out_ref.float()) + 1e-12
                err = torch.linalg.norm((out_ref - out_approx).float()) / denom
                row["rel_error_vs_full"] = round(float(err.item()), 6)

    except (RuntimeError, MemoryError) as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or isinstance(exc, MemoryError) or "alloc" in msg:
            row["status"] = "OOM"
            print(f"  [OOM SKIP] {experiment} | {method} | N={seq_len}, d={d_model}, h={num_heads}")
        else:
            row["status"] = f"error: {exc}"
            print(f"  [ERROR] {experiment} | {method} | N={seq_len}: {exc}")
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    return row


# ==============================================================================
# FULL BENCHMARK SWEEP DRIVER
# ==============================================================================

def run_all_benchmarks(
    quick: bool = False,
    output_csv: str = "results/benchmark.csv",
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    [MY IMPLEMENTATION]
    Execute all required complexity sweeps and save to `output_csv`.
    - quick=True:  N up to 1024, 3 repeats (finishes well under 2 minutes).
    - quick=False: N up to 4096, 10 repeats (full assignment specification).
    """
    if device is None:
        device = get_default_device()

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    seq_lengths = [128, 256, 512, 1024] if quick else [128, 256, 512, 1024, 2048, 4096]
    dims = [64, 128, 256, 512]
    heads_list = [1, 2, 4, 8, 16]
    windows = [16, 32, 64, 128]
    repeats = 3 if quick else 10
    warmup = 1 if quick else 2

    fixed_n = 512 if quick else 1024
    fixed_d = 128
    fixed_h = 4
    fixed_w = 32

    rows: List[Dict[str, Any]] = []
    methods_all = ["full", "sparse", "linear", "rnn", "linear_layer"]
    methods_attn = ["full", "sparse", "linear"]

    print(f"\n[1/7] Sequence length sweep (n={seq_lengths}, d={fixed_d}, h={fixed_h}, w={fixed_w})")
    for n in seq_lengths:
        for method in methods_all:
            # Simple RNN loops in Python over N; skip N=4096 only if needed? Keep it — fast enough!
            rows.append(
                run_single_benchmark(
                    "seq_sweep", method, 1, n, fixed_d, fixed_h, fixed_w,
                    device, torch.float32, "random", warmup, repeats
                )
            )

    print(f"[2/7] Embedding dim sweep (d={dims}, n={fixed_n}, h={fixed_h}, w={fixed_w})")
    for d in dims:
        for method in methods_all:
            rows.append(
                run_single_benchmark(
                    "dim_sweep", method, 1, fixed_n, d, fixed_h, fixed_w,
                    device, torch.float32, "random", warmup, repeats
                )
            )

    print(f"[3/7] Attention heads sweep (h={heads_list}, n={fixed_n}, d=256, w={fixed_w})")
    for h in heads_list:
        for method in methods_attn:
            rows.append(
                run_single_benchmark(
                    "head_sweep", method, 1, fixed_n, 256, h, fixed_w,
                    device, torch.float32, "random", warmup, repeats
                )
            )

    print(f"[4/7] Window size sweep (w={windows}, n={fixed_n}, d={fixed_d}, h={fixed_h})")
    for input_type in ("random", "structured"):
        # Reference full row for speedup calculations
        rows.append(
            run_single_benchmark(
                "window_sweep", "full", 1, fixed_n, fixed_d, fixed_h, 0,
                device, torch.float32, input_type, warmup, repeats, compute_rel_error=False
            )
        )
        for w in windows:
            rows.append(
                run_single_benchmark(
                    "window_sweep", "sparse", 1, fixed_n, fixed_d, fixed_h, w,
                    device, torch.float32, input_type, warmup, repeats, compute_rel_error=True
                )
            )

    print("[5/7] Precision generalization sweep (float32 vs bfloat16/float16)")
    dtypes_to_test = [torch.float32, torch.bfloat16]
    if device.type == "cuda":
        dtypes_to_test.append(torch.float16)
    else:
        # Test float16 on CPU as well; if any op isn't supported, it logs cleanly
        dtypes_to_test.append(torch.float16)

    for dt in dtypes_to_test:
        for method in methods_attn:
            rows.append(
                run_single_benchmark(
                    "dtype_sweep", method, 1, fixed_n, fixed_d, fixed_h, fixed_w,
                    device, dt, "random", warmup, repeats, compute_rel_error=True
                )
            )

    print("[6/7] Batch size generalization sweep (B in {1, 4, 8})")
    for B in [1, 4, 8]:
        for method in methods_attn:
            rows.append(
                run_single_benchmark(
                    "batch_sweep", method, B, fixed_n, fixed_d, fixed_h, fixed_w,
                    device, torch.float32, "random", warmup, repeats
                )
            )

    print("[7/7] Input structure & device generalization sweep")
    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))
    for dev in devices_to_test:
        for input_type in ("random", "structured"):
            for method in methods_attn:
                rows.append(
                    run_single_benchmark(
                        "device_input_sweep", method, 1, fixed_n, fixed_d, fixed_h, fixed_w,
                        dev, torch.float32, input_type, warmup, repeats, compute_rel_error=True
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} benchmark rows to {output_csv}")
    return df
