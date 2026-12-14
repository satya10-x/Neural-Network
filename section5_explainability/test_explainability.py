"""
test_explainability.py — Unit tests verifying Grad-CAM manual exactness, SHAP
additivity, Deletion AUC faithfulness on a toy task, and sanity-check sensitivity.

Run with:
    python3 -m unittest test_explainability.py -v
"""

import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from explainers import (
    grad_cam,
    random_attribution_baseline,
    shap_tabular_explain,
    vanilla_gradient_saliency,
)
from metrics import (
    cascading_weight_randomization,
    deletion_insertion_auc,
    spearman_rank_corr_batch,
    tabular_topk_deletion_check,
)
from models import SmallCNN, TabularMLP


class _TinyConvNet(nn.Module):
    """Minimal 1-conv + linear network for exact manual Grad-CAM verification."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=False)
        self.fc1 = nn.Linear(4 * 8 * 8, 2)

    def get_randomizable_layers(self):
        return [("fc1", self.fc1), ("conv1", self.conv1)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.conv1(x))
        return self.fc1(torch.flatten(h, start_dim=1))


class TestExplainabilityFramework(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

    def test_grad_cam_matches_manual_computation(self) -> None:
        """(a) Custom Grad-CAM must match explicit manual calculus on a tiny CNN."""
        net = _TinyConvNet()
        net.eval()
        x = torch.randn(3, 1, 8, 8)
        targets = torch.tensor([0, 1, 0], dtype=torch.long)

        # Custom grad_cam call
        cam_auto = grad_cam(net, x, target_class=targets, target_layer=net.conv1, normalize=True)

        # Manual step-by-step Grad-CAM computation without hooks
        x_in = x.detach().clone()
        act = net.conv1(x_in)
        act.retain_grad()
        h = net.relu(act)
        logits = net.fc1(torch.flatten(h, start_dim=1))
        logits.gather(1, targets.view(-1, 1)).squeeze(1).sum().backward()

        grad = act.grad.detach()
        alpha = grad.mean(dim=(2, 3), keepdim=True)
        cam_manual = torch.relu((alpha * act.detach()).sum(dim=1, keepdim=True))
        cam_manual_up = F.interpolate(cam_manual, size=(8, 8), mode="bilinear", align_corners=False).squeeze(1)
        max_v = cam_manual_up.amax(dim=(1, 2), keepdim=True)
        cam_manual_up = torch.where(max_v > 1e-12, cam_manual_up / max_v, cam_manual_up)
        cam_manual_np = cam_manual_up.numpy()

        max_diff = float(np.max(np.abs(cam_auto - cam_manual_np)))
        self.assertLess(max_diff, 1e-5, f"Grad-CAM mismatch vs manual: {max_diff}")

    def test_shap_additivity_on_tabular_mlp(self) -> None:
        """(b) Sum of SHAP values + expected_value equals TabularMLP output within tolerance."""
        mlp = TabularMLP(input_dim=8, hidden_dims=(16, 8), num_classes=2)
        mlp.eval()
        rng = np.random.default_rng(42)
        X_bg = rng.normal(0.0, 1.0, size=(20, 8)).astype(np.float32)
        X_test = rng.normal(0.0, 1.0, size=(5, 8)).astype(np.float32)

        def f_pos(x_np: np.ndarray) -> np.ndarray:
            return mlp.predict_proba_np(x_np)[:, 1]

        phi, expected_val = shap_tabular_explain(
            f_pos, X_background=X_bg, X_explain=X_test, nsamples=300, seed=42
        )
        preds = f_pos(X_test)
        reconstructed = expected_val + phi.sum(axis=1)
        max_err = float(np.max(np.abs(reconstructed - preds)))
        self.assertLess(max_err, 1e-4, f"SHAP additivity error too large: {max_err}")

    def test_deletion_auc_oracle_lower_than_random_on_toy_task(self) -> None:
        """(c) Deletion AUC of oracle evidence pixels is strictly lower than random attribution."""

        class _PatchDetector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(1, 1, kernel_size=1, bias=False)
                # Explicit known spatial linear detector on [1:4, 1:4] patch
                self.fc = nn.Linear(14 * 14, 2, bias=True)
                with torch.no_grad():
                    w = torch.zeros(2, 14, 14)
                    # Class 1 triggered ONLY by strong signal inside rows 1:4, cols 1:4
                    w[1, 1:4, 1:4] = 3.0
                    self.fc.weight.copy_(w.view(2, -1))
                    self.fc.bias.copy_(torch.tensor([2.0, -4.0]))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(torch.flatten(x, start_dim=1))

        model = _PatchDetector()
        model.eval()
        x = torch.zeros(8, 1, 14, 14)
        x[:, :, 1:4, 1:4] = 1.0  # Strong class-1 evidence patch
        targets = torch.ones(8, dtype=torch.long)

        oracle_attr = np.zeros((8, 14, 14), dtype=np.float32)
        oracle_attr[:, 1:4, 1:4] = 1.0
        rand_attr = random_attribution_baseline(x, seed=42)

        res_oracle = deletion_insertion_auc(
            model, x, oracle_attr, targets, baseline_mode="zero", zero_pixel_val=0.0, steps=14
        )
        res_rand = deletion_insertion_auc(
            model, x, rand_attr, targets, baseline_mode="zero", zero_pixel_val=0.0, steps=14
        )

        del_oracle = float(res_oracle["del_aucs"].mean())
        del_rand = float(res_rand["del_aucs"].mean())
        self.assertLess(
            del_oracle, del_rand - 0.30,
            f"Expected oracle Deletion AUC ({del_oracle:.4f}) << random ({del_rand:.4f})"
        )

    def test_randomized_model_changes_saliency_map(self) -> None:
        """(d) Adebayo cascading weight randomization significantly changes saliency maps."""
        model = SmallCNN(num_classes=10)
        x = torch.randn(10, 1, 28, 28)
        targets = model(x).argmax(dim=1)

        stages = cascading_weight_randomization(
            model, lambda m, xb, tc: vanilla_gradient_saliency(m, xb, tc),
            x, targets, seed=42,
        )
        final_corr = float(stages[-1]["spearman_mean"])
        self.assertLess(
            abs(final_corr), 0.35,
            f"Randomized model saliency stayed too correlated ({final_corr:.4f})"
        )

    def test_masked_spearman_handles_ties_and_tabular_topk_deletion(self) -> None:
        """(e) Masked Spearman drops zero-tied background; top-k SHAP deletion > random."""
        a = np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
        b = np.array([[0.0, 0.0, 0.0, 3.0, 2.0, 1.0]], dtype=np.float32)
        mask = np.array([[False, False, False, True, True, True]])
        rho_all = float(spearman_rank_corr_batch(a, b)[0])
        rho_fg = float(spearman_rank_corr_batch(a, b, valid_mask=mask)[0])
        self.assertGreater(rho_all, 0.2)
        self.assertAlmostEqual(rho_fg, -1.0, places=5)

        # Toy linear tabular model where feature 0 drives predictions
        mlp = TabularMLP(input_dim=6, hidden_dims=(8,), num_classes=2)
        with torch.no_grad():
            mlp.layers[0].weight.zero_()
            mlp.layers[0].bias.zero_()
            mlp.layers[0].weight[0, 0] = 4.0
            mlp.layers[1].weight.zero_()
            mlp.layers[1].bias.zero_()
            mlp.layers[1].weight[1, 0] = 2.0
            mlp.layers[1].weight[0, 0] = -2.0
        X = np.zeros((10, 6), dtype=np.float32)
        X[:, 0] = 1.5
        shap_vals = np.zeros_like(X)
        shap_vals[:, 0] = 0.5
        res = tabular_topk_deletion_check(
            lambda xn: mlp.predict_proba_np(xn), X, shap_vals, k_values=(1,), seed=42
        )
        drop_shap = [r["prob_drop_mean"] for r in res if r["strategy"] == "shap_top_abs"][0]
        drop_rand = [r["prob_drop_mean"] for r in res if r["strategy"] == "random_features"][0]
        self.assertGreater(drop_shap, drop_rand + 0.2)


if __name__ == "__main__":
    unittest.main()
