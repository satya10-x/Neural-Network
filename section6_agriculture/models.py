"""
models.py - Conventional ML models (scikit-learn) and custom PyTorch MLP
with optional missingness-mask concatenation `[x * m, m]`.

Markers clearly separate [MY IMPLEMENTATION] from [LIBRARY] models so viva
questions on custom neural code vs scikit-learn primitives are transparent.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge


class CropSensorMLPNet(nn.Module):
    """[MY IMPLEMENTATION] Configurable feed-forward PyTorch MLP for agricultural telemetry.

    If `use_mask_input=True`, expects input vector `[x_scaled * mask, mask]` of width
    `2 * n_raw_features`, allowing hidden units to explicitly adjust weights when a
    sensor reading is unobserved (`mask_j == 0`).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.15,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.LayerNorm(int(h)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchCropMLPClassifier(BaseEstimator, ClassifierMixin):
    """[MY IMPLEMENTATION] Sklearn-compatible wrapper around CropSensorMLPNet."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (64, 32),
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.15,
        epochs: int = 120,
        batch_size: int = 32,
        use_class_weight: bool = True,
        use_mask_input: bool = False,
        seed: int = 42,
    ):
        self.hidden_dims = tuple(hidden_dims)
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.use_class_weight = use_class_weight
        self.use_mask_input = use_mask_input
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: CropSensorMLPNet | None = None
        self.classes_ = np.array([0, 1])

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "PyTorchCropMLPClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        self.model = CropSensorMLPNet(
            in_dim=X_arr.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        if self.use_class_weight:
            n_pos = max(float((y_arr == 1).sum()), 1.0)
            n_neg = max(float((y_arr == 0).sum()), 1.0)
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=self.device)
        else:
            pos_weight = torch.tensor([1.0], dtype=torch.float32, device=self.device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        n = len(X_arr)
        best_val_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        patience_left = 20

        rng = np.random.default_rng(self.seed)
        X_t_all = torch.tensor(X_arr, device=self.device)
        y_t_all = torch.tensor(y_arr, device=self.device)

        if X_val is not None and y_val is not None:
            X_v_t = torch.tensor(np.asarray(X_val, dtype=np.float32), device=self.device)
            y_v_t = torch.tensor(np.asarray(y_val, dtype=np.float32), device=self.device)

        for _ in range(self.epochs):
            self.model.train()
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb = X_t_all[idx]
                yb = y_t_all[idx]
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    v_loss = float(criterion(self.model(X_v_t), y_v_t).item())
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_left = 20
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break

        if X_val is not None and y_val is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class PyTorchCropMLPRegressor(BaseEstimator, RegressorMixin):
    """[MY IMPLEMENTATION] Custom PyTorch MLP regressor predicting log1p(fresh biomass)."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (64, 32),
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.10,
        epochs: int = 160,
        batch_size: int = 32,
        seed: int = 42,
    ):
        self.hidden_dims = tuple(hidden_dims)
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: CropSensorMLPNet | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PyTorchCropMLPRegressor":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        self.model = CropSensorMLPNet(
            in_dim=X_arr.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        X_t = torch.tensor(X_arr, device=self.device)
        y_t = torch.tensor(y_arr, device=self.device)
        rng = np.random.default_rng(self.seed)
        n = len(X_arr)

        self.model.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = criterion(self.model(X_t[idx]), y_t[idx])
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        with torch.no_grad():
            return self.model(X_t).cpu().numpy()


def build_classifier(
    family: str,
    params: dict,
    seed: int = 42,
    use_class_weight: bool = True,
):
    """[LIBRARY + MY IMPLEMENTATION] Factory for conventional and MLP classifiers."""
    cw = "balanced" if use_class_weight else None
    if family == "logreg":
        # [LIBRARY] scikit-learn regularized linear baseline
        return LogisticRegression(
            C=params.get("C", 1.0),
            class_weight=cw,
            max_iter=2000,
            random_state=seed,
        )
    if family == "rf":
        # [LIBRARY] scikit-learn Random Forest
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 8),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
    if family == "hist_gb":
        # [LIBRARY] scikit-learn Histogram Gradient Boosting (natively handles NaNs!)
        return HistGradientBoostingClassifier(
            max_iter=params.get("max_iter", 150),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("learning_rate", 0.05),
            min_samples_leaf=params.get("min_samples_leaf", 8),
            class_weight=cw,
            random_state=seed,
        )
    if family in ("mlp", "mlp_mask"):
        # [MY IMPLEMENTATION] PyTorch MLP
        return PyTorchCropMLPClassifier(
            hidden_dims=params.get("hidden_dims", (64, 32)),
            lr=params.get("lr", 3e-3),
            dropout=params.get("dropout", 0.15),
            epochs=params.get("epochs", 120),
            use_class_weight=use_class_weight,
            use_mask_input=(family == "mlp_mask"),
            seed=seed,
        )
    raise ValueError(f"Unknown classifier family: {family}")


def build_regressor(family: str, seed: int = 42):
    """[LIBRARY + MY IMPLEMENTATION] Regression counterpart predicting log1p(FW biomass)."""
    if family == "ridge":
        return Ridge(alpha=1.0)
    if family == "rf":
        return RandomForestRegressor(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1)
    if family == "hist_gb":
        return HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, learning_rate=0.05, min_samples_leaf=8, random_state=seed
        )
    if family == "mlp":
        return PyTorchCropMLPRegressor(hidden_dims=(64, 32), lr=3e-3, epochs=160, seed=seed)
    raise ValueError(f"Unknown regressor family: {family}")
