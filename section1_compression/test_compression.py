"""
test_compression.py — Unit tests verifying model parameter counts, structured pruning
exactness, physical model shrinkage, and distillation loss equivalence.

Run with:
    python3 -m unittest test_compression.py -v
"""

import unittest

import torch
import torch.nn.functional as F

from compression import (
    compute_neuron_keep_indices,
    distillation_loss,
    mask_pruned_neurons_copy,
    structured_prune_mlp,
    unstructured_prune_mlp,
)
from measure import count_parameters, serialized_size_mb
from models import ConfigurableMLP, analytical_param_count, build_student_by_width


class TestCompressionAndModels(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_structured_pruning_matches_masked_original_output(self) -> None:
        """
        (a) Physically pruned network must produce the EXACT same forward output
        as the original network with pruned neurons masked out.
        """
        teacher = ConfigurableMLP(input_dim=784, hidden_dims=(128, 64, 32), num_classes=10)
        teacher.eval()
        x = torch.randn(16, 784)

        for criterion in ("l2", "random"):
            keep_idx = compute_neuron_keep_indices(
                teacher, keep_fraction=0.5, criterion=criterion, seed=42
            )
            masked_ref = mask_pruned_neurons_copy(teacher, keep_idx)
            pruned_small, _ = structured_prune_mlp(
                teacher, keep_fraction=0.5, criterion=criterion, seed=42
            )

            out_ref = masked_ref(x)
            out_pruned = pruned_small(x)
            max_diff = (out_ref - out_pruned).abs().max().item()
            self.assertLess(
                max_diff, 1e-5, f"Structured pruning output mismatch ({criterion}): {max_diff}"
            )

    def test_parameter_count_formula_matches_actual(self) -> None:
        """(b) Analytical parameter count formula must match sum(p.numel())."""
        for frac in (1.0, 0.5, 0.25, 0.10, 0.05):
            model = build_student_by_width(frac, input_dim=784, base_hidden_dims=(1024, 512, 256), num_classes=10)
            expected = analytical_param_count(784, model.hidden_dims, 10)
            total_p, nonzero_p = count_parameters(model)
            self.assertEqual(total_p, expected)
            # Biases are initialized to zero, so nonzero_p equals weight count at init
            weight_only = sum(l.weight.numel() for l in model.layers)
            self.assertEqual(nonzero_p, weight_only)

    def test_distillation_loss_at_T1_alpha1_equals_cross_entropy(self) -> None:
        """(c) Distillation loss with T = 1 and alpha = 1 equals plain cross-entropy."""
        student_logits = torch.randn(32, 10, requires_grad=True)
        teacher_logits = torch.randn(32, 10)
        labels = torch.randint(0, 10, (32,))

        kd = distillation_loss(student_logits, teacher_logits, labels, temperature=1.0, alpha=1.0)
        ce = F.cross_entropy(student_logits, labels)
        self.assertAlmostEqual(float(kd.item()), float(ce.item()), places=6)

    def test_pruned_model_is_actually_smaller_in_params_and_mb(self) -> None:
        """(d) Structured pruned model must be strictly smaller in parameter count and MB."""
        teacher = ConfigurableMLP(input_dim=784, hidden_dims=(1024, 512, 256), num_classes=10)
        pruned_50, _ = structured_prune_mlp(teacher, keep_fraction=0.5, criterion="l2")
        pruned_25, _ = structured_prune_mlp(teacher, keep_fraction=0.25, criterion="l2")

        p_t, _ = count_parameters(teacher)
        p_50, _ = count_parameters(pruned_50)
        p_25, _ = count_parameters(pruned_25)
        self.assertLess(p_50, p_t)
        self.assertLess(p_25, p_50)

        mb_t = serialized_size_mb(teacher)
        mb_50 = serialized_size_mb(pruned_50)
        mb_25 = serialized_size_mb(pruned_25)
        self.assertLess(mb_50, mb_t)
        self.assertLess(mb_25, mb_50)

    def test_unstructured_pruning_preserves_total_params_and_reduces_nonzero(self) -> None:
        """Unstructured pruning reduces nonzero_params while total_params and MB stay dense."""
        teacher = ConfigurableMLP(input_dim=784, hidden_dims=(256, 128), num_classes=10)
        pruned, _ = unstructured_prune_mlp(teacher, sparsity=0.90)
        p_t, nz_t = count_parameters(teacher)
        p_u, nz_u = count_parameters(pruned)
        self.assertEqual(p_u, p_t)
        self.assertLess(nz_u, nz_t * 0.15)


if __name__ == "__main__":
    unittest.main()
