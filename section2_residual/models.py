"""
models.py — Plain feedforward and Residual MLP architectures built from scratch.

Course: Neural Processing & Systems (B.Tech)
Topic: Investigating Residual Connections and Their Effect on Deep Network Performance

Design rules:
- We build our own PlainBlock, ResBlock, and DeepNetwork classes using basic
  PyTorch layers (nn.Linear, nn.BatchNorm1d, ReLU/tanh) — NOT torchvision ResNet.
- Comments explicitly mark:
    [MY IMPLEMENTATION] -> architecture, skip wiring, initialization logic
    [PYTORCH PRIMITIVE] -> low-level PyTorch layer / activation / init function
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """
    [MY IMPLEMENTATION]
    Return an activation module by name ('relu' or 'tanh').
    """
    key = name.lower()
    if key == "relu":
        # [PYTORCH PRIMITIVE]
        return nn.ReLU()
    if key == "tanh":
        # [PYTORCH PRIMITIVE]
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}. Choose 'relu' or 'tanh'.")


class PlainBlock(nn.Module):
    """
    [MY IMPLEMENTATION]
    Single plain feedforward block:
        h_{l+1} = activation( (BN if use_bn else I)( Linear(h_l) ) )

    No skip connection is present, so gradients must pass strictly through
    every Linear weight matrix and activation derivative.
    """

    def __init__(
        self,
        width: int,
        activation: str = "relu",
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        self.use_bn = use_bn
        # [PYTORCH PRIMITIVE] Linear transformation W * h + b
        self.linear = nn.Linear(width, width)
        # [PYTORCH PRIMITIVE] Optional 1D Batch Normalization
        self.bn: Optional[nn.Module] = nn.BatchNorm1d(width) if use_bn else None
        self.act = get_activation(activation)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.linear(h)
        if self.bn is not None:
            out = self.bn(out)
        return self.act(out)


class ResBlock(nn.Module):
    """
    [MY IMPLEMENTATION]
    Residual block with configurable scaling factor alpha:
        h_{l+1} = h_l + alpha * F(h_l)
    where:
        F(h) = Linear2( activation( (BN if use_bn else I)( Linear1(h) ) ) )

    Setting alpha = 0.0 zeroes out the residual branch and turns the block
    into an exact identity mapping h_{l+1} = h_l.
    """

    def __init__(
        self,
        width: int,
        activation: str = "relu",
        use_bn: bool = False,
        alpha: float = 1.0,
        skip_type: str = "identity",
    ) -> None:
        super().__init__()
        if skip_type != "identity":
            raise ValueError(f"Only 'identity' skip_type is supported, got {skip_type!r}")
        self.alpha = float(alpha)
        self.skip_type = skip_type
        self.use_bn = use_bn

        # [PYTORCH PRIMITIVE] Residual branch F(h): Linear -> (BN) -> act -> Linear
        self.linear1 = nn.Linear(width, width)
        self.bn: Optional[nn.Module] = nn.BatchNorm1d(width) if use_bn else None
        self.act = get_activation(activation)
        self.linear2 = nn.Linear(width, width)

    def forward_residual_branch(self, h: torch.Tensor) -> torch.Tensor:
        """Compute F(h) before adding the skip connection."""
        out = self.linear1(h)
        if self.bn is not None:
            out = self.bn(out)
        out = self.act(out)
        out = self.linear2(out)
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # [MY IMPLEMENTATION] Residual skip addition: h + alpha * F(h)
        if self.alpha == 0.0:
            # Explicit identity path when alpha == 0 (keeps graph clean & exact)
            return h + 0.0 * self.forward_residual_branch(h)
        return h + self.alpha * self.forward_residual_branch(h)


class DeepMLP(nn.Module):
    """
    [MY IMPLEMENTATION]
    Configurable deep network supporting Plain and Residual variants:
      - "plain":             PlainBlock stack
      - "residual":          ResBlock stack with user-specified alpha
      - "residual_zeroinit": ResBlock stack whose last Linear (`linear2`) is
                             initialized to zeros so every block starts as identity
      - "residual_scaled":   ResBlock stack with alpha = 1 / sqrt(depth) and He init

    Architecture:
      1. Input stem: Linear(input_dim, width) -> (BN) -> activation -> h_0
      2. Body:       `depth` blocks (PlainBlock or ResBlock), producing h_1 .. h_L
      3. Head:       Linear(width, num_classes) applied to h_L
    """

    SUPPORTED_ARCHS = ("plain", "residual", "residual_zeroinit", "residual_scaled")

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        depth: int = 10,
        width: int = 64,
        arch: str = "residual",
        activation: str = "relu",
        use_bn: bool = False,
        init_method: str = "he",
        alpha: float = 1.0,
        skip_type: str = "identity",
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if arch not in self.SUPPORTED_ARCHS:
            raise ValueError(f"arch must be one of {self.SUPPORTED_ARCHS}, got {arch!r}")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.depth = depth
        self.width = width
        self.arch = arch
        self.activation = activation.lower()
        self.use_bn = use_bn
        # residual_scaled always uses He init and alpha = 1 / sqrt(L)
        self.init_method = "he" if arch == "residual_scaled" else init_method.lower()
        self.alpha = (1.0 / math.sqrt(depth)) if arch == "residual_scaled" else float(alpha)
        self.skip_type = skip_type

        # Input projection stem -> produces h_0
        self.stem_linear = nn.Linear(input_dim, width)
        self.stem_bn: Optional[nn.Module] = nn.BatchNorm1d(width) if use_bn else None
        self.stem_act = get_activation(activation)

        # Stack of L blocks (PlainBlock or ResBlock)
        blocks: List[nn.Module] = []
        for _ in range(depth):
            if arch == "plain":
                blocks.append(PlainBlock(width, activation=activation, use_bn=use_bn))
            else:
                blocks.append(
                    ResBlock(
                        width,
                        activation=activation,
                        use_bn=use_bn,
                        alpha=self.alpha,
                        skip_type=skip_type,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

        # Classification output head
        self.head = nn.Linear(width, num_classes)

        # Apply chosen initialization scheme
        self.apply_initialization()

    def apply_initialization(self) -> None:
        """
        [MY IMPLEMENTATION]
        Initialize Linear weights using Xavier (Glorot) or He (Kaiming) Normal.
        For `residual_zeroinit`, the final Linear (`linear2`) of every ResBlock is
        zeroed out so each block begins as an exact identity mapping h_{l+1} = h_l.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.init_method == "xavier":
                    # [PYTORCH PRIMITIVE]
                    nn.init.xavier_normal_(module.weight, gain=1.0)
                elif self.init_method == "he":
                    # [PYTORCH PRIMITIVE]
                    nonlin = "relu" if self.activation == "relu" else "tanh"
                    nn.init.kaiming_normal_(module.weight, nonlinearity=nonlin)
                else:
                    raise ValueError(
                        f"Unsupported init_method: {self.init_method!r}. Use 'xavier' or 'he'."
                    )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Zero-init the last Linear of each ResBlock when requested
        if self.arch == "residual_zeroinit":
            for block in self.blocks:
                if isinstance(block, ResBlock):
                    nn.init.zeros_(block.linear2.weight)
                    if block.linear2.bias is not None:
                        nn.init.zeros_(block.linear2.bias)

    def forward_with_hidden(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        [MY IMPLEMENTATION]
        Forward pass returning (logits, [h_0, h_1, ..., h_L]) so gradient hooks
        can inspect dL/dh_l at every depth l = 0 .. L.
        """
        h = self.stem_linear(x)
        if self.stem_bn is not None:
            h = self.stem_bn(h)
        h = self.stem_act(h)

        hidden_states: List[torch.Tensor] = [h]
        for block in self.blocks:
            h = block(h)
            hidden_states.append(h)

        logits = self.head(h)
        return logits, hidden_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(x)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Count total trainable scalar parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
