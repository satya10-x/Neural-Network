"""
attention.py — Manual implementations of self-attention variants and baselines.

Course: Neural Processing & Systems (B.Tech)
Topic: Investigating the Computational Complexity of Self-Attention

Design rules:
- We do NOT use `nn.MultiheadAttention` or `F.scaled_dot_product_attention` here.
- Every core attention mechanism is written step-by-step using basic PyTorch
  tensor operations (`matmul`, `softmax`, `elu`, `tanh`) so its time and memory
  complexity can be reasoned about and verified line by line in a viva.
- Comments explicitly mark:
    [MY IMPLEMENTATION] -> algorithm logic written by us
    [PYTORCH PRIMITIVE] -> low-level tensor math / layer building block
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. FULL SCALED DOT-PRODUCT ATTENTION  —  Time: O(N^2 * d), Memory: O(N^2)
# ==============================================================================

def full_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    use_scale: bool = True,
    attn_mask: Optional[torch.Tensor] = None,
    return_weights: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    [MY IMPLEMENTATION]
    Compute exact scaled dot-product attention:
        Attention(Q, K, V) = softmax( (Q @ K^T) / sqrt(d_k) ) @ V

    Args:
        Q: Query tensor of shape (..., N, d_k)
        K: Key tensor of shape   (..., N, d_k)
        V: Value tensor of shape (..., N, d_v)
        use_scale: If True, divide scores by sqrt(d_k) to prevent softmax saturation.
                   Set to False only for the scaling ablation study.
        attn_mask: Optional boolean mask where False marks positions to ignore.
        return_weights: If True, return (output, attention_weights).

    Returns:
        output: Tensor of shape (..., N, d_v)
        attention_weights (optional): Tensor of shape (..., N, N)
    """
    d_k = Q.size(-1)

    # Step 1: Compute pairwise similarity scores between every query and key.
    # [PYTORCH PRIMITIVE] batched matrix multiplication -> shape (..., N, N).
    # THIS is the quadratic bottleneck: storing N x N floats per batch & head!
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # Step 2: [MY IMPLEMENTATION] Scale by 1 / sqrt(d_k).
    # Why? If q and k have zero-mean unit-variance entries, Var(q . k) = d_k,
    # so dividing by sqrt(d_k) restores unit variance and keeps softmax smooth.
    if use_scale:
        scores = scores / math.sqrt(d_k)

    # Step 3: [MY IMPLEMENTATION] Optional mask (True = keep, False = mask out).
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))

    # Step 4: [PYTORCH PRIMITIVE] Row-wise softmax turns scores into probabilities.
    # Each row sums to 1 across all N keys.
    attn_weights = torch.softmax(scores, dim=-1)

    # Step 5: [PYTORCH PRIMITIVE] Weighted sum of values -> shape (..., N, d_v).
    output = torch.matmul(attn_weights, V)

    if return_weights:
        return output, attn_weights
    return output


# ==============================================================================
# 2. SPARSE LOCAL SLIDING-WINDOW ATTENTION  —  Time: O(N * w * d), Memory: O(N*d + w^2)
# ==============================================================================

def sparse_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    window_size: int = 32,
    chunk_size: Optional[int] = None,
    use_scale: bool = True,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Local sliding-window attention implemented via CHUNKED BANDED COMPUTATION.

    Crucially, this NEVER allocates the full (N x N) score matrix.
    Instead, token i attends only to keys j within distance |i - j| <= half_w,
    where half_w = window_size // 2 (total span at most 2 * half_w + 1).

    How it avoids the N x N matrix:
    - Queries are processed in contiguous blocks (chunks) of length L.
    - All keys needed by queries in [q_start, q_end) lie inside the local slice
      [max(0, q_start - half_w), min(N, q_end + half_w)), whose length is at most
      L + 2 * half_w.
    - Each chunk's score tensor has shape (..., L, L + 2 * half_w), which depends
      only on chunk_size and window_size — NOT on total sequence length N!

    Args:
        Q: Query tensor of shape (..., N, d_k)
        K: Key tensor of shape   (..., N, d_k)
        V: Value tensor of shape (..., N, d_v)
        window_size: Approximate local attention window width w (uses half_w = w // 2).
        chunk_size: Query block length L. Defaults to max(32, min(N, window_size)).
        use_scale: Whether to divide dot products by sqrt(d_k).

    Returns:
        output: Tensor of shape (..., N, d_v)
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")

    seq_len = Q.size(-2)
    d_k = Q.size(-1)
    d_v = V.size(-1)
    half_w = window_size // 2

    # Choose a small chunk size so peak score memory stays O(w^2), independent of N.
    if chunk_size is None:
        chunk_size = max(32, min(seq_len, window_size))

    # Pre-allocate only the final output tensor of shape (..., N, d_v) — O(N * d).
    # [PYTORCH PRIMITIVE]
    output = torch.empty(
        (*Q.shape[:-1], d_v), dtype=Q.dtype, device=Q.device
    )

    scale = 1.0 / math.sqrt(d_k) if use_scale else 1.0

    # [MY IMPLEMENTATION] Loop over query chunks along the sequence dimension.
    for q_start in range(0, seq_len, chunk_size):
        q_end = min(q_start + chunk_size, seq_len)

        # Slice only the local neighborhood of keys/values needed for this chunk.
        k_start = max(0, q_start - half_w)
        k_end = min(seq_len, q_end + half_w)

        q_chunk = Q[..., q_start:q_end, :]  # (..., L_q, d_k)
        k_chunk = K[..., k_start:k_end, :]  # (..., L_k, d_k)
        v_chunk = V[..., k_start:k_end, :]  # (..., L_k, d_v)

        # Local score matrix has shape (..., L_q, L_k) where L_k <= L_q + 2*half_w.
        # [PYTORCH PRIMITIVE]
        scores = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)) * scale

        # [MY IMPLEMENTATION] Build exact local band mask |i - j| <= half_w
        # for this small chunk so every query attends strictly to its window.
        q_idx = torch.arange(q_start, q_end, device=Q.device).unsqueeze(1)  # (L_q, 1)
        k_idx = torch.arange(k_start, k_end, device=Q.device).unsqueeze(0)  # (1, L_k)
        local_mask = (q_idx - k_idx).abs() <= half_w  # (L_q, L_k)

        scores = scores.masked_fill(~local_mask, float("-inf"))

        # Softmax over the small local key slice, then weighted sum of local values.
        # [PYTORCH PRIMITIVE]
        attn_weights = torch.softmax(scores, dim=-1)
        output[..., q_start:q_end, :] = torch.matmul(attn_weights, v_chunk)

    return output


# ==============================================================================
# 3. LINEAR ATTENTION (KERNEL FEATURE MAP)  —  Time: O(N * d^2), Memory: O(N*d + d^2)
# ==============================================================================

def linear_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Kernel-based linear attention (Katharopoulos et al., 2020, "Transformers are RNNs").

    Instead of exp(q^T k), we use a positive feature map phi(x) = elu(x) + 1:
        Attention_i = ( phi(q_i)^T  * sum_j [phi(k_j) v_j^T] )
                      ----------------------------------------
                      ( phi(q_i)^T  * sum_j [phi(k_j)]       )

    Using matrix associativity, we compute (K'^T @ V) FIRST (shape d_k x d_v),
    completely avoiding the N x N matrix!
    - For single head (d_k = d_v = d): time is O(N * d^2), memory is O(N*d + d^2).
    - For H heads (d_k = d / H):       time is O(N * d^2 / H), memory is O(N*d + d^2/H).

    Args:
        Q: Query tensor of shape (..., N, d_k)
        K: Key tensor of shape   (..., N, d_k)
        V: Value tensor of shape (..., N, d_v)
        eps: Small constant for numerical stability in division.

    Returns:
        output: Tensor of shape (..., N, d_v)
    """
    # Step 1: [MY IMPLEMENTATION] Apply positive kernel feature map phi(x) = elu(x) + 1.
    # Because elu(x) >= -1, phi(x) > 0 everywhere, ensuring non-negative weights.
    # [PYTORCH PRIMITIVE] F.elu
    Q_prime = F.elu(Q) + 1.0
    K_prime = F.elu(K) + 1.0

    # Step 2: [MY IMPLEMENTATION] Pre-aggregate Keys and Values into a (d_k x d_v) state.
    # Shape: (..., d_k, N) @ (..., N, d_v) -> (..., d_k, d_v)
    # [PYTORCH PRIMITIVE]
    kv_state = torch.matmul(K_prime.transpose(-2, -1), V)

    # Step 3: [MY IMPLEMENTATION] Pre-aggregate key feature sums for normalization.
    # Shape: (..., d_k)
    k_sum = K_prime.sum(dim=-2)

    # Step 4: [MY IMPLEMENTATION] Multiply queries by the compact (d_k x d_v) state.
    # Shape: (..., N, d_k) @ (..., d_k, d_v) -> (..., N, d_v)
    numerator = torch.matmul(Q_prime, kv_state)

    # Step 5: Compute normalizer phi(q_i)^T * sum_j phi(k_j) -> shape (..., N, 1).
    denominator = torch.matmul(Q_prime, k_sum.unsqueeze(-1)) + eps

    return numerator / denominator


# ==============================================================================
# 4. MULTI-HEAD ATTENTION (WITHOUT nn.MultiheadAttention)
# ==============================================================================

def split_heads(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Reshape tensor from (B, N, d_model) into (B, num_heads, N, d_k)
    where d_k = d_model // num_heads.
    """
    batch_size, seq_len, d_model = X.shape
    if d_model % num_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )
    d_k = d_model // num_heads
    # Reshape to (B, N, H, d_k), then transpose to (B, H, N, d_k)
    return X.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)


def merge_heads(X: torch.Tensor) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Inverse of split_heads: combine (B, num_heads, N, d_k) back into (B, N, d_model).
    """
    batch_size, num_heads, seq_len, d_k = X.shape
    # Transpose to (B, N, H, d_k), make contiguous in memory, then flatten last two dims.
    return X.transpose(1, 2).contiguous().view(batch_size, seq_len, num_heads * d_k)


def multi_head_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    num_heads: int,
    mode: str = "full",
    window_size: int = 32,
    use_scale: bool = True,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Functional Multi-Head Attention over pre-projected (B, N, d_model) tensors.
    Splits embedding dimension d into h heads of size d_k = d / h, applies
    the selected attention kernel independently per head, and concatenates heads.

    Args:
        Q, K, V: Tensors of shape (B, N, d_model)
        num_heads: Number of parallel attention heads h
        mode: One of {"full", "sparse", "linear"}
        window_size: Local window width (used only when mode == "sparse")
        use_scale: Whether to scale by 1/sqrt(d_k) (used for full/sparse)

    Returns:
        Tensor of shape (B, N, d_model)
    """
    Q_h = split_heads(Q, num_heads)
    K_h = split_heads(K, num_heads)
    V_h = split_heads(V, num_heads)

    if mode == "full":
        out_h = full_attention(Q_h, K_h, V_h, use_scale=use_scale)
    elif mode == "sparse":
        out_h = sparse_attention(
            Q_h, K_h, V_h, window_size=window_size, use_scale=use_scale
        )
    elif mode == "linear":
        out_h = linear_attention(Q_h, K_h, V_h)
    else:
        raise ValueError(f"Unknown attention mode: {mode!r}")

    return merge_heads(out_h)


class MultiHeadAttentionLayer(nn.Module):
    """
    [MY IMPLEMENTATION]
    Complete Multi-Head Attention block with learnable Q, K, V, and Output linear
    projections. Built from scratch using only `nn.Linear` primitives (NOT `nn.MultiheadAttention`).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mode: str = "full",
        window_size: int = 32,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.mode = mode
        self.window_size = window_size

        # [PYTORCH PRIMITIVE] Four linear projection matrices of size (d_model x d_model).
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self, x: torch.Tensor, use_scale: bool = True
    ) -> torch.Tensor:
        """
        Compute self-attention on input tensor x of shape (B, N, d_model).
        """
        # Project input x into queries, keys, values -> each (B, N, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Apply our multi-head attention function
        context = multi_head_attention(
            Q,
            K,
            V,
            num_heads=self.num_heads,
            mode=self.mode,
            window_size=self.window_size,
            use_scale=use_scale,
        )

        # Final output projection -> (B, N, d_model)
        return self.W_o(context)


# ==============================================================================
# 5. BASELINES FOR COMPARISON (SIMPLE RNN & LINEAR LAYER)
# ==============================================================================

def simple_rnn_baseline(
    X: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Simple Elman RNN step-by-step recurrence over sequence length N:
        h_t = tanh( x_t @ W_ih^T + h_{t-1} @ W_hh^T + bias )

    Theoretical complexity:
        Time:   O(N * d^2)  — same asymptotic order as linear attention,
        Memory: O(N * d)    — no N x N matrix.
    Systems contrast:
        Unlike attention, step t depends on step t-1, so it CANNOT parallelize
        across sequence length N. This makes wall-clock time much slower on
        modern hardware even at the same FLOP count!

    Args:
        X: Input sequence of shape (B, N, d)
        W_ih: Input-to-hidden weight of shape (d, d)
        W_hh: Hidden-to-hidden weight of shape (d, d)
        bias: Optional bias vector of shape (d,)

    Returns:
        Hidden states tensor of shape (B, N, d)
    """
    batch_size, seq_len, d_model = X.shape
    h = torch.zeros(batch_size, d_model, dtype=X.dtype, device=X.device)
    outputs = []

    # Pre-compute the parallel input projection x @ W_ih^T across all tokens at once
    # (a common optimization), while the recurrent h_{t-1} @ W_hh^T must stay sequential.
    x_proj = torch.matmul(X, W_ih.t())
    if bias is not None:
        x_proj = x_proj + bias

    # Sequential loop across time steps t = 0 .. N-1
    w_hh_t = W_hh.t()
    for t in range(seq_len):
        h = torch.tanh(x_proj[:, t, :] + torch.matmul(h, w_hh_t))
        outputs.append(h)

    return torch.stack(outputs, dim=1)


def linear_layer_baseline(
    X: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    [MY IMPLEMENTATION]
    Simple token-wise linear projection (no token-to-token mixing):
        Y = X @ weight^T + bias

    Theoretical complexity:
        Time:   O(N * d^2) — fully parallel across both B and N
        Memory: O(N * d)
    """
    out = torch.matmul(X, weight.t())
    if bias is not None:
        out = out + bias
    return out
