"""
Full Attention-LSTM model for squat detection and quality assessment.

Architecture:
    Input (B, T, 36)
    → SpatialAttention (body location weighting)
    → BiLSTMEncoder (temporal modeling)
    → DetectionHead (per-frame squat probability)
    → TemporalAttention (sequence summary)
    → QualityHead (good/bad + multi-dim quality)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .attention import SpatialAttention, TemporalAttention
from .encoder import BiLSTMEncoder
from .heads import DetectionHead, QualityHead
from ..data.config import ModelConfig


class SquatModel(nn.Module):
    """Dual-head Attention-LSTM for squat detection and quality assessment."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        # Spatial attention over body locations
        self.spatial_attention = SpatialAttention(
            n_locations=config.n_locations,
            channels_per_loc=config.channels_per_loc,
            hidden_dim=config.spatial_attn_hidden,
        )

        # Bi-LSTM encoder
        self.encoder = BiLSTMEncoder(
            input_dim=config.input_dim,
            hidden_dim=config.lstm_hidden_dim,
            num_layers=config.lstm_num_layers,
            dropout=config.lstm_dropout,
            bidirectional=config.bidirectional,
        )

        lstm_out_dim = config.lstm_output_dim

        # Detection head (per-frame)
        self.detection_head = DetectionHead(
            input_dim=lstm_out_dim,
            hidden_dim=config.detection_hidden,
            dropout=config.detection_dropout,
        )

        # Temporal attention (for quality head)
        self.temporal_attention = TemporalAttention(
            hidden_dim=lstm_out_dim,
            attn_dim=config.temporal_attn_dim,
        )

        # Quality head (sequence-level)
        self.quality_head = QualityHead(
            input_dim=lstm_out_dim,
            hidden_dim=config.quality_hidden,
            n_quality_dims=config.n_quality_dims,
            dropout=config.quality_dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, 36) input IMU data.
            mask: Optional (batch, seq_len) boolean mask for padding.
            return_attention: Whether to include attention weights in output.

        Returns:
            Dict with keys:
                "detection_logits": (batch, seq_len, 1) per-frame logits
                "detection_probs": (batch, seq_len) per-frame probabilities
                "quality_binary_logits": (batch, 1) good/bad logit
                "quality_binary_prob": (batch,) good/bad probability
                "quality_scores": (batch, n_quality_dims) quality dimensions
                Optional:
                "spatial_attn": (batch, seq_len, n_locations)
                "temporal_attn": (batch, seq_len)
        """
        # Spatial attention
        x_attended, spatial_attn = self.spatial_attention(x)

        # Bi-LSTM encoding
        lstm_out, _ = self.encoder(x_attended)

        # Detection head (frame-level)
        detection_logits = self.detection_head(lstm_out)  # (B, T, 1)
        detection_probs = torch.sigmoid(detection_logits).squeeze(-1)  # (B, T)

        # Temporal attention for quality
        context, temporal_attn = self.temporal_attention(lstm_out, mask)

        # Quality head (sequence-level)
        quality_binary_logits, quality_dim_logits = self.quality_head(context)
        quality_binary_prob = torch.sigmoid(quality_binary_logits).squeeze(-1)
        quality_scores = torch.sigmoid(quality_dim_logits)

        output = {
            "detection_logits": detection_logits,
            "detection_probs": detection_probs,
            "quality_binary_logits": quality_binary_logits,
            "quality_binary_prob": quality_binary_prob,
            "quality_scores": quality_scores,
        }

        if return_attention:
            output["spatial_attn"] = spatial_attn
            output["temporal_attn"] = temporal_attn

        return output

    def detect_only(self, x: torch.Tensor) -> torch.Tensor:
        """Run only the detection path (faster for real-time inference).

        Returns:
            detection_probs: (batch, seq_len) per-frame squat probabilities.
        """
        x_attended, _ = self.spatial_attention(x)
        lstm_out, _ = self.encoder(x_attended)
        logits = self.detection_head(lstm_out)
        return torch.sigmoid(logits).squeeze(-1)

    def assess_quality(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Run the full pipeline and return quality assessment results.

        Returns:
            Dict with quality_binary_prob, quality_scores, and optionally attention.
        """
        return self.forward(x, return_attention=return_attention)

    def get_encoder_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get the temporal attention context vector (latent rep embedding).

        Useful for computing Mahalanobis distance from the "good form" distribution.

        Returns:
            context: (batch, lstm_output_dim) embedding vector.
        """
        x_attended, _ = self.spatial_attention(x)
        lstm_out, _ = self.encoder(x_attended)
        context, _ = self.temporal_attention(lstm_out)
        return context

    def freeze_encoder(self):
        """Freeze spatial attention + LSTM encoder (for transfer learning phase 1)."""
        for param in self.spatial_attention.parameters():
            param.requires_grad = False
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_lstm_layer2(self):
        """Unfreeze only LSTM layer 2 (for transfer learning phase 2)."""
        # In nn.LSTM, layer parameters are named weight_ih_l{layer}, weight_hh_l{layer}, etc.
        for name, param in self.encoder.lstm.named_parameters():
            # Layer 2 in a 2-layer LSTM has indices l1 (0-indexed) and l1_reverse
            if "l1" in name:
                param.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all parameters (for transfer learning phase 3)."""
        for param in self.parameters():
            param.requires_grad = True

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters per module."""
        counts = {}
        for name, module in [
            ("spatial_attention", self.spatial_attention),
            ("encoder", self.encoder),
            ("detection_head", self.detection_head),
            ("temporal_attention", self.temporal_attention),
            ("quality_head", self.quality_head),
        ]:
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            counts[name] = {"total": total, "trainable": trainable}

        counts["model_total"] = {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        return counts
