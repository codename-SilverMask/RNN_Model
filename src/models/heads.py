"""
Task-specific output heads for detection and quality assessment.
"""
import torch
import torch.nn as nn


class DetectionHead(nn.Module):
    """Per-frame squat detection head.

    Takes LSTM output at each timestep and produces a squat probability.
    Output shape: (batch, seq_len, 1).
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_output: (batch, seq_len, input_dim) per-frame LSTM features.

        Returns:
            (batch, seq_len, 1) squat probabilities (pre-sigmoid logits).
        """
        return self.net(lstm_output)


class QualityHead(nn.Module):
    """Sequence-level quality assessment head.

    Takes the temporal attention context vector and produces:
    1. A binary quality score (good/bad form)
    2. Multi-dimensional quality scores (depth, symmetry, stability, tempo, alignment)
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        n_quality_dims: int = 5,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.binary_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.quality_dims_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_quality_dims),
        )

    def forward(self, context: torch.Tensor) -> tuple:
        """
        Args:
            context: (batch, input_dim) from temporal attention.

        Returns:
            binary_logits: (batch, 1) good/bad logits.
            quality_scores: (batch, n_quality_dims) quality dimension logits.
        """
        binary_logits = self.binary_head(context)
        quality_scores = self.quality_dims_head(context)
        return binary_logits, quality_scores
