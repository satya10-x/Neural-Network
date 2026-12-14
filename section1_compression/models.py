"""
models.py — Configurable MLP teacher and student architectures built from scratch.

Course: Neural Processing & Systems (B.Tech)
Topic: Can a Smaller Neural Network Learn as Effectively as a Larger Network?

Design rules:
- We build ConfigurableMLP using basic PyTorch primitives (nn.Linear, nn.ReLU).
- Comments explicitly mark:
    [MY IMPLEMENTATION] -> architecture layout, width scaling, parameter formula
    [PYTORCH PRIMITIVE] -> nn.Linear, nn.ReLU, nn.init
"""

from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


DEFAULT_TEACHER_DIMS: Tuple[int, ...] = (1024, 512, 256)


class ConfigurableMLP(nn.Module):
    """
    [MY IMPLEMENTATION]
    Configurable feedforward MLP with ReLU activations between hidden layers:
        input_dim -> h_1 -> ReLU -> h_2 -> ReLU -> ... -> h_K -> ReLU -> num_classes

    Keeping hidden layer widths in an explicit `hidden_dims` list allows the
    same class to represent both:
      - uniformly width-scaled students (100%, 50%, 25%, 10%, 5%), and
      - physically shrunk networks returned by structured neuron pruning.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: Sequence[int] = DEFAULT_TEACHER_DIMS,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(w) for w in hidden_dims]
        self.num_classes = int(num_classes)

        if any(w < 1 for w in self.hidden_dims):
            raise ValueError(f"All hidden widths must be >= 1, got {self.hidden_dims}")

        # Build sequence of Linear layers
        dims = [self.input_dim] + self.hidden_dims + [self.num_classes]
        layers: List[nn.Linear] = []
        for idx in range(len(dims) - 1):
            # [PYTORCH PRIMITIVE]
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))

        self.layers = nn.ModuleList(layers)
        # [PYTORCH PRIMITIVE]
        self.act = nn.ReLU()

        self._init_weights()

    def _init_weights(self) -> None:
        """[MY IMPLEMENTATION] He (Kaiming) normal initialization for ReLU MLPs."""
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                # [PYTORCH PRIMITIVE]
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            else:
                nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning raw class logits of shape (B, num_classes).
        Flattens image inputs (B, C, H, W) automatically if needed.
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        h = x
        for layer in self.layers[:-1]:
            h = self.act(layer(h))
        return self.layers[-1](h)


def build_student_by_width(
    width_fraction: float,
    input_dim: int = 784,
    base_hidden_dims: Iterable[int] = DEFAULT_TEACHER_DIMS,
    num_classes: int = 10,
) -> ConfigurableMLP:
    """
    [MY IMPLEMENTATION]
    Construct a ConfigurableMLP whose hidden widths are scaled by `width_fraction`
    (e.g. 1.0, 0.5, 0.25, 0.10, 0.05), keeping at least 1 neuron per hidden layer.
    """
    if width_fraction <= 0.0 or width_fraction > 1.0:
        raise ValueError(f"width_fraction must be in (0, 1], got {width_fraction}")

    scaled_dims = [max(1, int(round(w * width_fraction))) for w in base_hidden_dims]
    return ConfigurableMLP(
        input_dim=input_dim,
        hidden_dims=scaled_dims,
        num_classes=num_classes,
    )


def analytical_param_count(
    input_dim: int,
    hidden_dims: Sequence[int],
    num_classes: int,
) -> int:
    """
    [MY IMPLEMENTATION]
    Exact analytical parameter count formula:
        P = sum_{l} (n_in^{(l)} * n_out^{(l)} + n_out^{(l)})
    """
    dims = [input_dim] + list(hidden_dims) + [num_classes]
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
