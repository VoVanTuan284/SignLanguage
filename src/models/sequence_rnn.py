"""Sequence RNN architectures (LSTM, BiLSTM, GRU) for temporal sign recognition."""

import torch
import torch.nn as nn


class SequenceRNNClassifier(nn.Module):
    """Configurable LSTM / BiLSTM / GRU classifier over landmark sequences."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        rnn_type: str = "bilstm",
    ) -> None:
        super().__init__()
        bidirectional = rnn_type.lower() == "bilstm"
        rnn_cls = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x shape (batch, seq_len, input_dim)."""
        outputs, _ = self.rnn(x)
        pooled = outputs[:, -1, :]
        return self.classifier(pooled)
