"""
Spatial and Temporal attention modules for the Squat LSTM model.

SpatialAttention: Learns per-timestep importance weights over 6 body locations.
TemporalAttention: Learns per-sequence importance weights over timesteps (Bahdanau).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SpatialAttention(nn.Module):
    """Attention over sensor body locations at each timestep.

    Reshapes (B, T, 36) into (B, T, 6 locations, 6 channels_per_location),
    computes a scalar attention weight per location, and produces a
    location-weighted output.

    The attention weights reveal which body segments (Hip, Knee, Ankle)
    the model considers most informative at each point in time.
    """

    def __init__(
        self,
        n_locations: int = 6,
        channels_per_loc: int = 6,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.n_locations = n_locations
        self.channels_per_loc = channels_per_loc

        self.attn_net = nn.Sequential(
            nn.Linear(channels_per_loc, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, n_locations * channels_per_loc)

        Returns:
            output: (batch, seq_len, n_locations * channels_per_loc) weighted features
            attn_weights: (batch, seq_len, n_locations) attention over locations
        """
        B, T, C = x.shape
        # Reshape to (B, T, n_locations, channels_per_loc)
        x_reshaped = x.view(B, T, self.n_locations, self.channels_per_loc)

        # Compute attention scores per location
        scores = self.attn_net(x_reshaped).squeeze(-1)  # (B, T, n_locations)
        attn_weights = F.softmax(scores, dim=-1)  # (B, T, n_locations)

        # Apply attention: weight each location's channels
        # Expand weights to (B, T, n_locations, 1) for broadcasting
        weighted = x_reshaped * attn_weights.unsqueeze(-1)  # (B, T, n_loc, ch_per_loc)

        # Reshape back to (B, T, C)
        output = weighted.view(B, T, C)

        return output, attn_weights


class TemporalAttention(nn.Module):
    """Bahdanau (additive) attention over the temporal dimension.

    Computes a scalar importance weight for each timestep in the LSTM output
    sequence, then produces a single context vector as the weighted sum.

    The attention weights reveal which phases of the movement (descent,
    bottom, ascent) the model considers most important.
    """

    def __init__(self, hidden_dim: int = 256, attn_dim: int = 64):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self, lstm_output: torch.Tensor, mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim) from Bi-LSTM.
            mask: Optional (batch, seq_len) boolean mask. True = valid, False = padding.

        Returns:
            context: (batch, hidden_dim) weighted sum of LSTM outputs.
            attn_weights: (batch, seq_len) temporal attention distribution.
        """
        # Compute attention scores
        energy = self.v(torch.tanh(self.W(lstm_output)))  # (B, T, 1)
        energy = energy.squeeze(-1)  # (B, T)

        # Mask out padding positions
        if mask is not None:
            energy = energy.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(energy, dim=-1)  # (B, T)

        # Compute context vector
        context = torch.bmm(
            attn_weights.unsqueeze(1), lstm_output
        ).squeeze(1)  # (B, hidden_dim)

        return context, attn_weights
