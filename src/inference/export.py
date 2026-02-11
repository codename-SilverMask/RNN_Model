"""
Model export utilities for deployment.

Supports ONNX export for cross-platform inference.
"""
import logging
from pathlib import Path
from typing import Optional

import torch

from ..data.config import ModelConfig, N_CHANNELS
from ..models.squat_model import SquatModel

logger = logging.getLogger(__name__)


def export_to_onnx(
    model: SquatModel,
    output_path: str,
    seq_len: int = 256,
    opset_version: int = 14,
):
    """Export the detection path of the model to ONNX.

    Args:
        model: Trained SquatModel.
        output_path: Path for the .onnx output file.
        seq_len: Sequence length for the exported model.
        opset_version: ONNX opset version.
    """
    model.eval()
    device = next(model.parameters()).device

    dummy_input = torch.randn(1, seq_len, N_CHANNELS).to(device)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["imu_input"],
        output_names=["detection_probs", "quality_binary", "quality_scores"],
        dynamic_axes={
            "imu_input": {0: "batch_size"},
            "detection_probs": {0: "batch_size"},
            "quality_binary": {0: "batch_size"},
            "quality_scores": {0: "batch_size"},
        },
    )
    logger.info(f"Model exported to ONNX: {output_path}")


def save_checkpoint(
    model: SquatModel,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    metrics: dict,
    filepath: str,
    **extra_data,
):
    """Save a training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "metrics": metrics,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    checkpoint.update(extra_data)

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved: {filepath}")
