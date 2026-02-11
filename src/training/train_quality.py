"""
Phase 2: Quality assessment training with transfer learning.

Loads a pretrained detection model, freezes the encoder, and trains the
quality head on Case (good) vs Ctrl (bad) squat reps with pseudo-label
quality dimensions.

Transfer learning schedule:
    Epochs 1-20:  Freeze encoder, train quality head only (lr=1e-3)
    Epochs 21-60: Unfreeze LSTM layer 2 (lr=1e-4)
    Epochs 61-100: Unfreeze all (lr=1e-5)
"""
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.config import (
    CHECKPOINTS_DIR, PreprocessingConfig, WindowConfig, ModelConfig,
    QualityTrainingConfig, AugmentationConfig, QUALITY_DIMENSIONS,
)
from ..data.loader import discover_files, load_all_files
from ..data.preprocessing import preprocess_participant, compute_normalization_stats
from ..data.dataset import QualityDataset, extract_reps_from_detection
from ..data.augmentation import build_training_augmentations
from ..models.squat_model import SquatModel
from ..features.pseudo_labels import compute_all_pseudo_labels
from .evaluate import quality_binary_metrics, quality_dimension_correlations
from .train_detection import EarlyStopping, load_detection_model

logger = logging.getLogger(__name__)


def _segment_reps_with_model(
    model: SquatModel,
    imu_data: np.ndarray,
    device: torch.device,
    window_config: WindowConfig,
) -> List[Tuple[int, int]]:
    """Use detection model to find squat rep boundaries in a recording."""
    model.eval()
    seq_len = imu_data.shape[0]

    # Slide windows and collect frame-level predictions
    all_probs = np.zeros(seq_len)
    counts = np.zeros(seq_len)

    ws = window_config.detection_window_size
    stride = window_config.detection_stride

    with torch.no_grad():
        for start in range(0, seq_len - ws + 1, stride):
            window = imu_data[start:start + ws]
            x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
            probs = model.detect_only(x).cpu().numpy()[0]  # (ws,)

            all_probs[start:start + ws] += probs
            counts[start:start + ws] += 1

    # Average overlapping predictions
    mask = counts > 0
    all_probs[mask] /= counts[mask]

    # Extract rep boundaries
    segments = extract_reps_from_detection(
        imu_data, all_probs,
        threshold=0.5,
        min_length=window_config.min_rep_length,
        max_length=window_config.max_rep_length,
    )

    return segments


def _build_quality_dataset(
    file_data: Dict[str, Dict],
    detection_model: SquatModel,
    participant_ids: List[str],
    group_labels: Dict[str, int],
    device: torch.device,
    window_config: WindowConfig,
    transform=None,
) -> Tuple[QualityDataset, List[Dict]]:
    """Build QualityDataset by segmenting reps from all squat files.

    Returns:
        (dataset, rep_info_list) where rep_info contains metadata per rep.
    """
    all_reps = []
    all_labels = []
    all_rep_info = []
    rep_groups = []  # For tempo scoring

    for stem, data in file_data.items():
        row = data["registry_row"]
        if row["exercise"] != "Squat":
            continue

        pid = row["participant_id"]
        if pid not in participant_ids:
            continue

        group = row["group"]
        quality_label = group_labels.get(group, 0)

        # Segment reps using detection model
        segments = _segment_reps_with_model(
            detection_model, data["imu"], device, window_config
        )

        if len(segments) == 0:
            logger.warning(f"No reps found in {stem}")
            continue

        group_indices = []
        for start, end in segments:
            rep = data["imu"][start:end]
            idx = len(all_reps)
            all_reps.append(rep)
            all_labels.append(quality_label)
            all_rep_info.append({
                "stem": stem,
                "participant_id": pid,
                "group": group,
                "dataset": row["dataset"],
                "start": start,
                "end": end,
                "duration_frames": end - start,
            })
            group_indices.append(idx)

        rep_groups.append(group_indices)

    logger.info(
        f"Extracted {len(all_reps)} reps from {len(participant_ids)} participants "
        f"({sum(all_labels)} good, {len(all_labels) - sum(all_labels)} bad)"
    )

    # Compute pseudo-labels
    pseudo_labels = compute_all_pseudo_labels(all_reps, rep_groups)

    dataset = QualityDataset(
        reps=all_reps,
        quality_labels=all_labels,
        quality_scores=pseudo_labels,
        target_len=window_config.quality_seq_len,
        transform=transform,
    )

    return dataset, all_rep_info


def train_quality_epoch(
    model: SquatModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: QualityTrainingConfig,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Train quality head for one epoch."""
    model.train()
    total_loss = 0.0
    total_binary_loss = 0.0
    total_dims_loss = 0.0
    total_entropy_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        imu = batch["imu"].to(device)
        binary_labels = batch["quality_label"].to(device)
        dim_labels = batch["quality_scores"].to(device)

        optimizer.zero_grad()

        output = model(imu, return_attention=True)

        # Binary quality loss
        binary_logits = output["quality_binary_logits"].squeeze(-1)
        l_binary = nn.functional.binary_cross_entropy_with_logits(
            binary_logits, binary_labels
        )

        # Quality dimension loss
        l_dims = nn.functional.mse_loss(output["quality_scores"], dim_labels)

        # Attention entropy regularization (prevent collapse)
        temporal_attn = output["temporal_attn"]  # (B, T)
        l_entropy = -torch.mean(
            torch.sum(temporal_attn * torch.log(temporal_attn + 1e-8), dim=-1)
        )

        # Combined loss
        loss = (
            config.binary_loss_weight * l_binary
            + config.quality_dims_loss_weight * l_dims
            + config.attention_entropy_weight * l_entropy
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_binary_loss += l_binary.item()
        total_dims_loss += l_dims.item()
        total_entropy_loss += l_entropy.item()
        n_batches += 1

    n = max(n_batches, 1)
    return {
        "loss": total_loss / n,
        "binary_loss": total_binary_loss / n,
        "dims_loss": total_dims_loss / n,
        "entropy_loss": total_entropy_loss / n,
    }


@torch.no_grad()
def validate_quality(
    model: SquatModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Validate quality model."""
    model.eval()
    all_probs = []
    all_labels = []
    all_pred_scores = []
    all_true_scores = []

    for batch in dataloader:
        imu = batch["imu"].to(device)
        binary_labels = batch["quality_label"]
        dim_labels = batch["quality_scores"]

        output = model(imu)

        all_probs.append(output["quality_binary_prob"].cpu().numpy())
        all_labels.append(binary_labels.numpy())
        all_pred_scores.append(output["quality_scores"].cpu().numpy())
        all_true_scores.append(dim_labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_pred_scores = np.concatenate(all_pred_scores)
    all_true_scores = np.concatenate(all_true_scores)

    metrics = quality_binary_metrics(all_labels, all_probs)
    dim_corrs = quality_dimension_correlations(
        all_true_scores, all_pred_scores, QUALITY_DIMENSIONS
    )
    metrics.update(dim_corrs)

    return metrics


def run_quality_training(
    detection_checkpoint_path: str,
    model_config: Optional[ModelConfig] = None,
    train_config: Optional[QualityTrainingConfig] = None,
    preprocess_config: Optional[PreprocessingConfig] = None,
    window_config: Optional[WindowConfig] = None,
    aug_config: Optional[AugmentationConfig] = None,
    device: Optional[torch.device] = None,
    held_out_participant: Optional[str] = None,
) -> Tuple[SquatModel, Dict[str, float]]:
    """Run full Phase 2 quality training pipeline.

    Args:
        detection_checkpoint_path: Path to Phase 1 detection model checkpoint.
        held_out_participant: If set, exclude this participant from training
            (for LOSO cross-validation).
        Other args: config overrides.

    Returns:
        (trained_model, validation_metrics)
    """
    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = QualityTrainingConfig()
    if preprocess_config is None:
        preprocess_config = PreprocessingConfig()
    if window_config is None:
        window_config = WindowConfig()
    if aug_config is None:
        aug_config = AugmentationConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load detection model ───────────────────────────────────────────────
    logger.info("Loading detection model...")
    detection_model, det_ckpt = load_detection_model(
        detection_checkpoint_path, device
    )

    # Create quality model (fresh quality head, pretrained encoder)
    model = SquatModel(model_config).to(device)
    # Copy encoder weights from detection model
    model.spatial_attention.load_state_dict(
        detection_model.spatial_attention.state_dict()
    )
    model.encoder.load_state_dict(detection_model.encoder.state_dict())
    model.detection_head.load_state_dict(
        detection_model.detection_head.state_dict()
    )

    # ── Load and preprocess data ───────────────────────────────────────────
    logger.info("Loading squat data from Final/ and Initial/...")
    registry = discover_files(
        include_final=True, include_initial=True, include_testing=False,
        exercise_filter="Squat",
    )
    file_data = load_all_files(registry, preprocess_config)

    # Group by participant for normalization
    participants = {}
    for stem, data in file_data.items():
        pid = data["registry_row"]["participant_id"]
        if pid not in participants:
            participants[pid] = {}
        participants[pid][stem] = data

    # Preprocess per participant
    logger.info("Preprocessing per participant...")
    all_norm_stats = []
    for pid, pdata in participants.items():
        preprocessed, norm_stats = preprocess_participant(pdata, preprocess_config)
        all_norm_stats.append(norm_stats)
        for stem, processed_imu in preprocessed.items():
            file_data[stem]["imu"] = processed_imu

    # ── Build quality dataset ──────────────────────────────────────────────
    group_labels = {"Case": 1, "Ctrl": 0}

    # Determine train/val participants
    all_pids = sorted(participants.keys())
    if held_out_participant:
        train_pids = [p for p in all_pids if p != held_out_participant]
        val_pids = [held_out_participant]
    else:
        # Default: hold out last Ctrl participant for validation
        case_pids = [p for p in all_pids if any(
            d["registry_row"]["group"] == "Case"
            for d in participants[p].values()
        )]
        ctrl_pids = [p for p in all_pids if p not in case_pids]
        val_pids = ctrl_pids[-1:] if ctrl_pids else case_pids[-1:]
        train_pids = [p for p in all_pids if p not in val_pids]

    logger.info(f"Train participants: {train_pids}")
    logger.info(f"Val participants: {val_pids}")

    train_transform = build_training_augmentations(aug_config)

    train_ds, train_info = _build_quality_dataset(
        file_data, detection_model, train_pids, group_labels,
        device, window_config, transform=train_transform,
    )
    val_ds, val_info = _build_quality_dataset(
        file_data, detection_model, val_pids, group_labels,
        device, window_config, transform=None,
    )

    logger.info(f"Quality dataset: {len(train_ds)} train, {len(val_ds)} val reps")

    train_loader = DataLoader(
        train_ds, batch_size=train_config.batch_size,
        shuffle=True, num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_config.batch_size,
        shuffle=False, num_workers=0, pin_memory=True,
    )

    # ── Transfer learning training ─────────────────────────────────────────
    model.freeze_encoder()  # Start frozen
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = CHECKPOINTS_DIR / "best_quality_model.pt"
    best_val_auc = 0.0
    early_stopping = EarlyStopping(patience=train_config.patience, mode="max")

    current_phase = 0
    schedule = train_config.transfer_schedule

    logger.info("Starting quality training with transfer learning...")

    for epoch in range(1, train_config.max_epochs + 1):
        # Check transfer learning schedule
        for phase_idx, (phase_start, scope, lr) in enumerate(schedule):
            if epoch == phase_start + 1 and phase_idx > current_phase:
                current_phase = phase_idx
                if scope == "lstm_layer2":
                    model.unfreeze_lstm_layer2()
                    logger.info(f"Epoch {epoch}: Unfreezing LSTM layer 2, lr={lr}")
                elif scope == "all":
                    model.unfreeze_all()
                    logger.info(f"Epoch {epoch}: Unfreezing all, lr={lr}")

                # Update optimizer with new learning rate
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=lr, weight_decay=1e-4,
                )

        # Initialize optimizer on first epoch
        if epoch == 1:
            _, _, lr = schedule[0]
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr, weight_decay=1e-4,
            )

        t0 = time.time()
        train_metrics = train_quality_epoch(
            model, train_loader, optimizer, device, train_config,
            grad_clip=train_config.grad_clip_max_norm,
        )
        val_metrics = validate_quality(model, val_loader, device)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:3d}/{train_config.max_epochs} ({elapsed:.1f}s) | "
            f"Train loss={train_metrics['loss']:.4f} | "
            f"Val AUC={val_metrics['auc_roc']:.3f} "
            f"Acc={val_metrics['accuracy']:.3f}"
        )

        if val_metrics["auc_roc"] > best_val_auc:
            best_val_auc = val_metrics["auc_roc"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_auc": best_val_auc,
                "val_metrics": val_metrics,
                "model_config": model_config,
                "held_out_participant": held_out_participant,
            }, best_model_path)
            logger.info(f"  Saved best model (val AUC={best_val_auc:.4f})")

        if early_stopping(val_metrics["auc_roc"]):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # Load best model
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_metrics = validate_quality(model, val_loader, device)

    logger.info(f"Final validation: {final_metrics}")

    return model, final_metrics
