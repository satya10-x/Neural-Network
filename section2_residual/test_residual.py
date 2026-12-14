"""
test_residual.py — Unit tests verifying PlainBlock, ResBlock, DeepMLP,
gradient hooks, and parameter count formulas.

Run with:
    python3 -m unittest test_residual.py -v
"""

import math
import unittest

import torch
import torch.nn as nn

from gradient_tools import GradientRecorder, measure_gradients_once
from models import DeepMLP, PlainBlock, ResBlock, count_parameters


class TestResidualModelsAndGradients(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_resblock_equals_input_plus_F(self) -> None:
        """(a) ResBlock output must equal input + alpha * F(input)."""
        for alpha in (1.0, 0.5, 0.1):
            for use_bn in (False, True):
                block = ResBlock(width=16, activation="relu", use_bn=use_bn, alpha=alpha)
                block.train()
                x = torch.randn(8, 16)

                # Reset BN running stats or test in eval so forward_residual_branch
                # sees the exact same statistics if use_bn=True.
                block.eval()
                expected = x + alpha * block.forward_residual_branch(x)
                actual = block(x)
                max_diff = (actual - expected).abs().max().item()
                self.assertLess(max_diff, 1e-6, f"Mismatch for alpha={alpha}, bn={use_bn}")

    def test_alpha_zero_makes_blocks_identity_mapping(self) -> None:
        """(b) Setting alpha = 0 makes all residual blocks act as exact identity mappings."""
        for depth in (5, 20, 50):
            model = DeepMLP(
                input_dim=4,
                num_classes=3,
                depth=depth,
                width=16,
                arch="residual",
                activation="relu",
                use_bn=False,
                alpha=0.0,
            )
            x = torch.randn(10, 4)
            logits, hidden_states = model.forward_with_hidden(x)

            # Every h_l (l = 1 .. L) must equal h_0 identically
            h0 = hidden_states[0]
            for l_idx, h_l in enumerate(hidden_states):
                self.assertTrue(
                    torch.allclose(h_l, h0, atol=1e-7),
                    f"Hidden state h_{l_idx} deviated from h_0 at depth={depth}",
                )

            # Full forward pass must equal head(h_0)
            expected_logits = model.head(h0)
            self.assertTrue(torch.allclose(logits, expected_logits, atol=1e-7))

    def test_residual_zeroinit_is_identity_at_init(self) -> None:
        """(e) residual_zeroinit zeros linear2 so every block is identity at initialization."""
        for depth in (5, 20, 50):
            model = DeepMLP(
                input_dim=4,
                num_classes=3,
                depth=depth,
                width=16,
                arch="residual_zeroinit",
                activation="relu",
                use_bn=False,
            )
            for block in model.blocks:
                self.assertIsInstance(block, ResBlock)
                self.assertTrue(torch.all(block.linear2.weight == 0.0))
                self.assertTrue(torch.all(block.linear2.bias == 0.0))

            x = torch.randn(10, 4)
            logits, hidden_states = model.forward_with_hidden(x)
            h0 = hidden_states[0]
            for l_idx, h_l in enumerate(hidden_states):
                self.assertTrue(
                    torch.allclose(h_l, h0, atol=1e-7),
                    f"Zero-init block h_{l_idx} not identity at depth={depth}",
                )
            self.assertTrue(torch.allclose(logits, model.head(h0), atol=1e-7))

    def test_residual_scaled_sets_alpha_one_over_sqrt_L(self) -> None:
        """(f) residual_scaled sets alpha = 1 / sqrt(L) with He initialization."""
        for depth in (5, 20, 50):
            model = DeepMLP(
                input_dim=4,
                num_classes=3,
                depth=depth,
                width=16,
                arch="residual_scaled",
                activation="relu",
                use_bn=False,
            )
            expected_alpha = 1.0 / math.sqrt(depth)
            self.assertAlmostEqual(model.alpha, expected_alpha, places=7)
            for block in model.blocks:
                self.assertAlmostEqual(block.alpha, expected_alpha, places=7)

    def test_gradient_hooks_match_autograd_gradients(self) -> None:
        """(c) GradientRecorder and measure_gradients_once must match torch.autograd exactly."""
        criterion = nn.CrossEntropyLoss()
        for arch in ("plain", "residual"):
            model = DeepMLP(
                input_dim=8,
                num_classes=4,
                depth=6,
                width=12,
                arch=arch,
                activation="relu",
                use_bn=False,
                alpha=1.0,
            )
            x = torch.randn(16, 8)
            y = torch.randint(0, 4, (16,))

            # 1. Measure via our hook utility
            hook_res = measure_gradients_once(model, x, y, criterion)

            # 2. Compute independently via retain_grad() + torch.autograd.grad
            model.zero_grad(set_to_none=True)
            logits, hidden_states = model.forward_with_hidden(x)
            for h in hidden_states:
                h.retain_grad()
            loss = criterion(logits, y)
            loss.backward()

            ref_h_norms = [float(h.grad.norm().item()) for h in hidden_states]
            for idx, (got, ref) in enumerate(zip(hook_res["grad_norms_h"], ref_h_norms)):
                self.assertAlmostEqual(
                    got, ref, places=5,
                    msg=f"Hook h-grad mismatch at layer {idx} ({arch}): {got} vs {ref}",
                )

            # Check weight gradient norms against manual parameter gradients
            for l_idx, block in enumerate(model.blocks):
                if isinstance(block, PlainBlock):
                    ref_w = float(block.linear.weight.grad.norm().item())
                else:
                    g1 = block.linear1.weight.grad.pow(2).sum().item()
                    g2 = block.linear2.weight.grad.pow(2).sum().item()
                    ref_w = math.sqrt(g1 + g2)
                self.assertAlmostEqual(
                    hook_res["grad_norms_w"][l_idx], ref_w, places=5,
                    msg=f"Weight grad mismatch at block {l_idx} ({arch})",
                )

    def test_parameter_counts_match_formula(self) -> None:
        """(d) Total parameter counts must match exact analytical layer counts."""
        d_in, width, n_cls, L = 10, 32, 3, 7

        # Stem: (d_in * width + width), Head: (width * n_cls + n_cls)
        stem_params = d_in * width + width
        head_params = width * n_cls + n_cls

        # Plain without BN: L * (width^2 + width)
        plain_no_bn = DeepMLP(d_in, n_cls, depth=L, width=width, arch="plain", use_bn=False)
        expected_plain = stem_params + L * (width * width + width) + head_params
        self.assertEqual(count_parameters(plain_no_bn), expected_plain)

        # Residual without BN: each ResBlock has 2 linear layers -> 2 * L * (width^2 + width)
        res_no_bn = DeepMLP(d_in, n_cls, depth=L, width=width, arch="residual", use_bn=False)
        expected_res = stem_params + 2 * L * (width * width + width) + head_params
        self.assertEqual(count_parameters(res_no_bn), expected_res)

        # Plain with BN: stem gets +2*width, each PlainBlock gets +2*width
        plain_bn = DeepMLP(d_in, n_cls, depth=L, width=width, arch="plain", use_bn=True)
        self.assertEqual(count_parameters(plain_bn), expected_plain + (1 + L) * (2 * width))

        # Residual with BN: stem gets +2*width, each ResBlock gets +2*width (one BN per block)
        res_bn = DeepMLP(d_in, n_cls, depth=L, width=width, arch="residual", use_bn=True)
        self.assertEqual(count_parameters(res_bn), expected_res + (1 + L) * (2 * width))


if __name__ == "__main__":
    unittest.main()
