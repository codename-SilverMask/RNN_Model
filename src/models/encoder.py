"""
Bi-LSTM encoder for temporal sequence modeling of IMU data.
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM encoder.

    Processes spatially-attended IMU features through a multi-layer Bi-LSTM.
    Outputs per-timestep hidden states for both detection (frame-level)
    and quality assessment (via temporal attention).
    """

    def __init__(
        self,
        input_dim: int = 36,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        """
        Args:
            input_dim: Number of input features per timestep.
            hidden_dim: Hidden size per direction.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout between LSTM layers (not applied to last layer).
            bidirectional: Whether to use bidirectional LSTM.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    @property
    def output_dim(self) -> int:
        return self.hidden_dim * self.num_directions

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, input_dim) input features.
            hidden: Optional initial hidden state.

        Returns:
            output: (batch, seq_len, hidden_dim * num_directions)
            (h_n, c_n): Final hidden and cell states.
        """
        output, (h_n, c_n) = self.lstm(x, hidden)
        return output, (h_n, c_n)
