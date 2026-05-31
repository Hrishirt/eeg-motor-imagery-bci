"""
Models for motor imagery classification.

SVM  (sklearn)
──────────────
Pipeline: StandardScaler → RBF-SVM
Input: flat band-power features (n_channels × n_bands,)

LSTM  (PyTorch)
───────────────
Bidirectional LSTM operating on raw z-scored EEG epochs.
Input shape: (batch, n_channels, n_times)  → reshaped to (batch, n_times, n_channels)
Output: single logit (binary classification, left vs right).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config


# ---------------------------------------------------------------------------
# SVM baseline
# ---------------------------------------------------------------------------

def build_svm(probability: bool = True) -> Pipeline:
    """
    RBF-SVM with automatic feature scaling.

    probability=True enables predict_proba for ROC / AUC computation.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(kernel="rbf", C=10.0, gamma="scale",
                       probability=probability, random_state=config.SEED)),
    ])


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------

class MotorImageryLSTM(nn.Module):
    """
    Bidirectional LSTM for motor imagery classification.

    Architecture:
        LayerNorm(n_channels)
        → BiLSTM ×2 (128 hidden)
        → mean-pool over time
        → Dropout → Linear(256→64) → GELU → Dropout → Linear(64→1)
    """

    def __init__(
        self,
        n_channels: int = config.N_CHANNELS,
        hidden:     int = config.LSTM_HIDDEN,
        n_layers:   int = config.LSTM_LAYERS,
        dropout:    float = config.LSTM_DROPOUT,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(n_channels)
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        lstm_dim = hidden * 2  # bidirectional
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) → (B, T, C)
        x = x.permute(0, 2, 1)
        x = self.input_norm(x)
        out, _ = self.lstm(x)           # (B, T, 2H)
        pooled = out.mean(dim=1)        # mean-pool over time
        return self.head(pooled).squeeze(-1)  # (B,)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
