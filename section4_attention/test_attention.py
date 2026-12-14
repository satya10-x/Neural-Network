"""
test_attention.py — Unit tests verifying our manual implementations against
PyTorch reference functions and naive exact baselines.

Run with:
    python3 -m unittest test_attention.py -v
"""

import unittest
import torch
import torch.nn.functional as F

from attention import (
    MultiHeadAttentionLayer,
    full_attention,
    linear_attention,
    linear_layer_baseline,
    multi_head_attention,
    simple_rnn_baseline,
    sparse_attention,
)


class TestAttentionImplementations(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_full_attention_matches_pytorch_sdpa_3d(self) -> None:
        """Our full_attention must match PyTorch F.scaled_dot_product_attention on (B, N, d)."""
        Q = torch.randn(2, 64, 32)
        K = torch.randn(2, 64, 32)
        V = torch.randn(2, 64, 32)

        mine = full_attention(Q, K, V)
        ref = F.scaled_dot_product_attention(Q, K, V)

        max_diff = (mine - ref).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Max diff too large: {max_diff}")

    def test_full_attention_matches_pytorch_sdpa_4d(self) -> None:
        """Our full_attention must match F.scaled_dot_product_attention on multi-head (B, H, N, d_k)."""
        Q = torch.randn(2, 4, 128, 32)
        K = torch.randn(2, 4, 128, 32)
        V = torch.randn(2, 4, 128, 32)

        mine = full_attention(Q, K, V)
        ref = F.scaled_dot_product_attention(Q, K, V)

        max_diff = (mine - ref).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Max diff too large: {max_diff}")

    def test_full_attention_masked_matches_sdpa(self) -> None:
        """Masked full_attention (causal mask) matches F.scaled_dot_product_attention."""
        N = 48
        Q = torch.randn(2, 3, N, 16)
        K = torch.randn(2, 3, N, 16)
        V = torch.randn(2, 3, N, 16)

        causal_mask = torch.tril(torch.ones(N, N, dtype=torch.bool))
        mine = full_attention(Q, K, V, attn_mask=causal_mask)
        ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        max_diff = (mine - ref).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_sparse_attention_matches_masked_full_reference(self) -> None:
        """
        Chunked sparse_attention (without N x N matrix) must produce the exact same
        numbers as full_attention with an explicit |i - j| <= w // 2 band mask,
        even when N is NOT divisible by chunk_size.
        """
        for N, w in [(64, 16), (137, 32), (100, 200)]:
            Q = torch.randn(2, 4, N, 16)
            K = torch.randn(2, 4, N, 16)
            V = torch.randn(2, 4, N, 16)

            half_w = w // 2
            idx = torch.arange(N)
            band_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= half_w

            mine_sparse = sparse_attention(Q, K, V, window_size=w, chunk_size=32)
            ref_masked = full_attention(Q, K, V, attn_mask=band_mask)

            max_diff = (mine_sparse - ref_masked).abs().max().item()
            self.assertLess(
                max_diff, 1e-5, f"Mismatch for N={N}, w={w}: max_diff={max_diff}"
            )

    def test_sparse_attention_full_window_equals_full_attention(self) -> None:
        """When half_w >= N, sparse_attention covers all tokens and equals full_attention."""
        N = 40
        Q = torch.randn(1, 2, N, 16)
        K = torch.randn(1, 2, N, 16)
        V = torch.randn(1, 2, N, 16)

        out_sparse = sparse_attention(Q, K, V, window_size=2 * N)
        out_full = full_attention(Q, K, V)
        self.assertLess((out_sparse - out_full).abs().max().item(), 1e-5)

    def test_linear_attention_matches_explicit_kernel_matrix(self) -> None:
        """
        Verify our O(N d^2) associative linear_attention matches the naive
        explicit (N x N) kernel matrix formulation.
        """
        Q = torch.randn(2, 3, 50, 16)
        K = torch.randn(2, 3, 50, 16)
        V = torch.randn(2, 3, 50, 16)

        out_fast = linear_attention(Q, K, V, eps=1e-6)

        # Naive O(N^2 d) reference using explicit N x N matrix
        Q_p = F.elu(Q) + 1.0
        K_p = F.elu(K) + 1.0
        sim = torch.matmul(Q_p, K_p.transpose(-2, -1))
        denom = sim.sum(dim=-1, keepdim=True) + 1e-6
        out_naive = torch.matmul(sim / denom, V)

        max_diff = (out_fast - out_naive).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Linear attention diff: {max_diff}")

    def test_multi_head_attention_and_layer_shapes_and_grads(self) -> None:
        """Verify multi_head_attention and MultiHeadAttentionLayer shapes and gradients."""
        B, N, d, h = 2, 32, 64, 8
        X = torch.randn(B, N, d, requires_grad=True)

        for mode in ("full", "sparse", "linear"):
            out = multi_head_attention(X, X, X, num_heads=h, mode=mode, window_size=16)
            self.assertEqual(out.shape, (B, N, d))

            layer = MultiHeadAttentionLayer(d_model=d, num_heads=h, mode=mode, window_size=16)
            y = layer(X)
            self.assertEqual(y.shape, (B, N, d))
            loss = y.sum()
            loss.backward()
            self.assertIsNotNone(X.grad)
            X.grad.zero_()

    def test_baselines(self) -> None:
        """Verify simple_rnn_baseline and linear_layer_baseline output shapes and values."""
        B, N, d = 2, 16, 32
        X = torch.randn(B, N, d)
        W_ih = torch.randn(d, d) * 0.1
        W_hh = torch.randn(d, d) * 0.1
        b = torch.randn(d) * 0.1

        rnn_out = simple_rnn_baseline(X, W_ih, W_hh, b)
        self.assertEqual(rnn_out.shape, (B, N, d))

        lin_out = linear_layer_baseline(X, W_ih, b)
        self.assertEqual(lin_out.shape, (B, N, d))
        self.assertTrue(torch.allclose(lin_out, F.linear(X, W_ih, b), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
