"""Transformer-based architecture for spatio-temporal sign language sequences."""

import torch
import torch.nn as nn


class SignTransformerClassifier(nn.Module):
    """Transformer encoder classifier for landmark sequences."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x shape (batch, seq_len, input_dim)."""
        h = self.input_proj(x)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.classifier(pooled)
