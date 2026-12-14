"""
models.py — Neural network and interpretable baseline models for Section 5.

Course: Neural Processing & Systems (B.Tech)
Topic: Can a Neural Network Explain Its Own Predictions?

Comments explicitly distinguish:
  [MY IMPLEMENTATION] -> network architectures, forward logic, parameter helpers
  [LIBRARY]           -> PyTorch nn modules, scikit-learn LogisticRegression
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """
    [MY IMPLEMENTATION]
    Model A: Compact 2-convolutional-block CNN for 28x28 grayscale images.

    Exposes named conv layers (`conv1`, `conv2`) and `relu2` / `conv2` Spatial
    activations (14x14 at conv2, 28x28 at conv1) so Grad-CAM can inspect
    different target layers cleanly.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = int(num_classes)

        # Block 1: 28x28 -> conv1(16) -> ReLU -> pool1 -> 14x14
        # [LIBRARY] nn.Conv2d, nn.ReLU, nn.MaxPool2d
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: 14x14 -> conv2(32) -> ReLU -> pool2 -> 7x7
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier head: 32 * 7 * 7 = 1568 -> 64 -> num_classes
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.relu3 = nn.ReLU(inplace=False)
        self.fc2 = nn.Linear(64, self.num_classes)

    def get_target_layer(self, layer_name: str = "conv2") -> nn.Module:
        """[MY IMPLEMENTATION] Return named convolutional layer for Grad-CAM."""
        mapping = {
            "conv1": self.conv1,
            "conv2": self.conv2,
        }
        if layer_name not in mapping:
            raise ValueError(f"Unknown SmallCNN layer {layer_name!r}; choose from {list(mapping)}")
        return mapping[layer_name]

    def get_randomizable_layers(self) -> List[Tuple[str, nn.Module]]:
        """
        [MY IMPLEMENTATION]
        Return layers ordered TOP-DOWN (output head first) for Adebayo et al.
        cascading weight randomization sanity checks.
        """
        return [
            ("fc2", self.fc2),
            ("fc1", self.fc1),
            ("conv2", self.conv2),
            ("conv1", self.conv1),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass from (B, 1, 28, 28) images to (B, num_classes) logits."""
        h = self.pool1(self.relu1(self.conv1(x)))
        h = self.pool2(self.relu2(self.conv2(h)))
        h = torch.flatten(h, start_dim=1)
        h = self.relu3(self.fc1(h))
        return self.fc2(h)


class DeeperCNN(nn.Module):
    """
    [MY IMPLEMENTATION]
    Model B: Deeper 3-convolutional-block CNN with a 5x5 stem, BatchNorm2d,
    and two 3x3 refinement conv layers before classification.

    Designed with distinct receptive fields and depth from Model A (`SmallCNN`)
    so cross-architecture explanation agreement can be measured cleanly.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = int(num_classes)

        # Stem: 5x5 kernel (larger local receptive field) + BN -> 14x14
        # [LIBRARY] nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Mid block: 3x3 conv + BN at 14x14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=False)

        # Deep block: 3x3 conv + BN at 14x14 -> pool -> 7x7
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Head: 64 * 7 * 7 = 3136 -> 128 -> num_classes
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu4 = nn.ReLU(inplace=False)
        self.fc2 = nn.Linear(128, self.num_classes)

    def get_target_layer(self, layer_name: str = "conv3") -> nn.Module:
        """[MY IMPLEMENTATION] Return named convolutional layer for Grad-CAM."""
        mapping = {
            "conv1": self.conv1,
            "conv2": self.conv2,
            "conv3": self.conv3,
        }
        if layer_name not in mapping:
            raise ValueError(f"Unknown DeeperCNN layer {layer_name!r}; choose from {list(mapping)}")
        return mapping[layer_name]

    def get_randomizable_layers(self) -> List[Tuple[str, nn.Module]]:
        """[MY IMPLEMENTATION] Top-down layer list for Adebayo sanity check."""
        return [
            ("fc2", self.fc2),
            ("fc1", self.fc1),
            ("conv3", self.conv3),
            ("conv2", self.conv2),
            ("conv1", self.conv1),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        h = self.relu2(self.bn2(self.conv2(h)))
        h = self.pool2(self.relu3(self.bn3(self.conv3(h))))
        h = torch.flatten(h, start_dim=1)
        h = self.relu4(self.fc1(h))
        return self.fc2(h)


class TabularMLP(nn.Module):
    """
    [MY IMPLEMENTATION]
    Feedforward neural network for the UCI Breast Cancer Wisconsin dataset (30 features).
    Outputs raw class logits (B, 2); includes NumPy probability helper for SHAP/LIME.
    """

    def __init__(
        self,
        input_dim: int = 30,
        hidden_dims: Sequence[int] = (64, 32),
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.num_classes = int(num_classes)

        dims = [self.input_dim] + self.hidden_dims + [self.num_classes]
        layers: List[nn.Linear] = []
        acts: List[nn.ReLU] = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                acts.append(nn.ReLU(inplace=False))

        self.layers = nn.ModuleList(layers)
        self.acts = nn.ModuleList(acts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.acts):
                h = self.acts[i](h)
        return h

    @torch.no_grad()
    def predict_proba_np(self, x_np: np.ndarray, device: torch.device = torch.device("cpu")) -> np.ndarray:
        """[MY IMPLEMENTATION] NumPy wrapper returning (N, C) softmax probabilities."""
        self.eval()
        xt = torch.tensor(np.asarray(x_np, dtype=np.float32), device=device)
        logits = self.forward(xt)
        return torch.softmax(logits, dim=-1).cpu().numpy()


def build_interpretable_logistic_regression(seed: int = 42) -> LogisticRegression:
    """
    [LIBRARY]
    Standard L2-regularized Logistic Regression as an inherently interpretable
    white-box reference for the UCI Breast Cancer Wisconsin tabular task.
    """
    return LogisticRegression(max_iter=2000, random_state=seed)
