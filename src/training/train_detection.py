"""
Phase 1: Squat detection training on labeled Testing_Squat_Data.

Trains the Attention-LSTM to produce per-frame squat/idle predictions
using frame-level BCE loss with class weighting.
"""
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from ..data.config import (
    TESTING_DIR, CHECKPOINTS_DIR,
    PreprocessingConfig, WindowConfig, ModelConfig,
    DetectionTrainingConfig, AugmentationConfig,
)
from ..data.loader import discover_files, load_all_files
from ..data.preprocessing import preprocess_imu, compute_normalization_stats
from ..data.dataset import DetectionDataset, build_detection_datasets
from ..data.augmentation import build_training_augmentations
from ..models.squat_model import SquatModel
from .evaluate import evaluate_detection, binarize_predictions

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping based on validation metric."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def train_one_epoch(
    model: SquatModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Train for one epoch.

    Returns:
        Dict with loss, accuracy.
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_frames = 0

    for batch in dataloader:
        imu = batch["imu"].to(device)       # (B, T, 36)
        labels = batch["labels"].to(device)  # (B, T)

        optimizer.zero_grad()

        output = model(imu)
        logits = output["detection_logits"].squeeze(-1)  # (B, T)

        # Per-frame weighted BCE
        weight = torch.where(
            labels == 1,
            class_weights[1].to(device),
            class_weights[0].to(device),
        )
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, weight=weight
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * imu.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).long()
        total_correct += (preds == labels.long()).sum().item()
        total_frames += labels.numel()

    avg_loss = total_loss / max(len(dataloader.dataset), 1)
    accuracy = total_correct / max(total_frames, 1)

    return {"loss": avg_loss, "accuracy": accuracy}


@torch.no_grad()
def validate(
    model: SquatModel,
    dataloader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    dataset: Optional[DetectionDataset] = None,
    median_kernel: int = 11,
) -> Dict[str, float]:
    """Validate and compute detection metrics.

    When *dataset* is provided, overlapping window predictions are averaged
    back onto the original per-file timeline before segment / event / count
    metrics are computed.  This avoids the inflated segment counts caused by
    naively concatenating overlapping windows.

    Returns:
        Dict with loss, accuracy, f1, precision, recall, mean_iou,
        event_precision, event_recall, event_f1, count_mae, etc.
    """
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for batch in dataloader:
        imu = batch["imu"].to(device)
        labels = batch["labels"].to(device)

        output = model(imu)
        logits = output["detection_logits"].squeeze(-1)

        weight = torch.where(
            labels == 1,
            class_weights[1].to(device),
            class_weights[0].to(device),
        )
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, weight=weight
        )
        total_loss += loss.item() * imu.size(0)

        probs = output["detection_probs"].cpu().numpy()
        lbls = labels.cpu().numpy()

        # Flatten batch
        for i in range(probs.shape[0]):
            all_probs.append(probs[i])
            all_labels.append(lbls[i])

    avg_loss = total_loss / max(len(dataloader.dataset), 1)

    # Reconstruct full-file predictions when dataset is available,
    # otherwise fall back to per-window concatenation.
    if dataset is not None:
        eval_probs, eval_labels = dataset.reconstruct_full_predictions(all_probs)
    else:
        eval_probs = all_probs
        eval_labels = all_labels

    metrics = evaluate_detection(
        eval_labels, eval_probs,
        threshold=0.5,
        median_kernel=median_kernel,
    )
    metrics["loss"] = avg_loss

    return metrics


def run_detection_training(
    model_config: Optional[ModelConfig] = None,
    train_config: Optional[DetectionTrainingConfig] = None,
    preprocess_config: Optional[PreprocessingConfig] = None,
    window_config: Optional[WindowConfig] = None,
    aug_config: Optional[AugmentationConfig] = None,
    device: Optional[torch.device] = None,
    include_negative_examples: bool = True,
) -> Tuple[SquatModel, Dict[str, float]]:
    """Run the full Phase 1 detection training pipeline.

    1. Discovers and loads Testing_Squat_Data (positive + idle)
    2. Optionally loads lunge/lat_lunge files as negative examples
    3. Preprocesses and builds datasets
    4. Trains model with early stopping
    5. Returns best model and test metrics

    Args:
        include_negative_examples: If True (default), loads lunge and lateral
            lunge exercises from Final/ as negative examples (all frames
            labeled 0). This prevents the model from confusing general
            lower-body knee flexion with squat-specific patterns.

    Returns:
        (trained_model, test_metrics)
    """
    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = DetectionTrainingConfig()
    if preprocess_config is None:
        preprocess_config = PreprocessingConfig()
    if window_config is None:
        window_config = WindowConfig()
    if aug_config is None:
        aug_config = AugmentationConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Using device: {device}")

    # ── Step 1: Discover and load data ─────────────────────────────────────
    logger.info("Discovering Testing_Squat_Data files...")
    registry = discover_files(
        include_final=False, include_initial=False, include_testing=True,
        exercise_filter="Squat",
    )
    if len(registry) == 0:
        raise RuntimeError("No Testing_Squat_Data files found")

    file_data = load_all_files(registry, preprocess_config)
    logger.info(f"Loaded {len(file_data)} testing files")

    # ── Step 1b: Load negative examples (lunge/lat_lunge from Final/) ─────
    train_neg_stems: List[str] = []
    val_neg_stems: List[str] = []

    if include_negative_examples:
        logger.info("Loading negative examples (lunge exercises from Final/)...")
        neg_registry = discover_files(
            include_final=True, include_initial=False, include_testing=False,
        )
        lunge_exercises = {"L_Lunge", "R_Lunge", "L_Lat_Lunge", "R_Lat_Lunge"}
        neg_registry = neg_registry[neg_registry["exercise"].isin(lunge_exercises)]

        # Split by participant — hold out IA, JN, SN, SW for independent
        # negative validation (used by test_lunge_negative.py)
        TRAIN_NEG_PARTICIPANTS = {"AC", "DV", "NC", "NN"}
        VAL_NEG_PARTICIPANTS = {"LW", "SB"}

        train_neg_reg = neg_registry[
            neg_registry["participant_id"].isin(TRAIN_NEG_PARTICIPANTS)
        ]
        val_neg_reg = neg_registry[
            neg_registry["participant_id"].isin(VAL_NEG_PARTICIPANTS)
        ]

        combined_neg_reg = pd.concat([train_neg_reg, val_neg_reg])
        neg_file_data = load_all_files(combined_neg_reg, preprocess_config)

        # Assign all-zero labels — these are NOT squats
        for stem, data in neg_file_data.items():
            data["labels"] = np.zeros(data["imu"].shape[0], dtype=np.int64)

        file_data.update(neg_file_data)
        train_neg_stems = train_neg_reg["stem"].tolist()
        val_neg_stems = val_neg_reg["stem"].tolist()

        neg_total_frames = sum(
            d["imu"].shape[0] for s, d in neg_file_data.items()
        )
        logger.info(
            f"Added {len(train_neg_stems)} training + {len(val_neg_stems)} val "
            f"negative files ({neg_total_frames} total frames)"
        )

    # ── Step 2: Preprocess ─────────────────────────────────────────────────
    logger.info("Preprocessing...")
    # Compute normalization stats from ALL loaded data (testing + negative
    # files). This gives the model a cross-participant view of the data
    # distribution, preventing normalization artifacts from being used as
    # a shortcut for classification.
    all_imu = [d["imu"] for d in file_data.values()]
    norm_stats = compute_normalization_stats(all_imu, eps=preprocess_config.norm_eps)

    # Preprocess each file
    for stem, data in file_data.items():
        data["imu"] = preprocess_imu(
            data["imu"], data["fs"], preprocess_config, norm_stats
        )

    # ── Step 3: Build datasets ─────────────────────────────────────────────
    logger.info("Building datasets...")
    train_transform = build_training_augmentations(aug_config)

    all_train_stems = train_config.train_sets + train_neg_stems
    all_val_stems = train_config.val_sets + val_neg_stems

    train_ds, val_ds, test_ds = build_detection_datasets(
        file_data,
        train_stems=all_train_stems,
        val_stems=all_val_stems,
        test_stems=train_config.test_sets,  # Test remains squat-only
        config=window_config,
        train_transform=train_transform,
    )

    class_weights = train_ds.get_class_weights()
    logger.info(
        f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )
    logger.info(f"Class weights: idle={class_weights[0]:.3f}, squat={class_weights[1]:.3f}")

    train_loader = DataLoader(
        train_ds, batch_size=train_config.batch_size,
        shuffle=True, num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_config.batch_size,
        shuffle=False, num_workers=0, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_config.batch_size,
        shuffle=False, num_workers=0, pin_memory=True,
    )

    # ── Step 4: Initialize model ───────────────────────────────────────────
    model = SquatModel(model_config).to(device)
    param_counts = model.count_parameters()
    logger.info(f"Model parameters: {param_counts['model_total']}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=train_config.scheduler_T_0,
        T_mult=train_config.scheduler_T_mult,
    )
    early_stopping = EarlyStopping(
        patience=train_config.patience,
        min_delta=train_config.min_delta,
        mode="max",
    )

    # ── Step 5: Training loop ──────────────────────────────────────────────
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = CHECKPOINTS_DIR / "best_detection_model.pt"
    best_val_f1 = 0.0

    logger.info("Starting detection training...")
    for epoch in range(1, train_config.max_epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, class_weights, device,
            grad_clip=train_config.grad_clip_max_norm,
        )
        val_metrics = validate(model, val_loader, class_weights, device, dataset=val_ds)

        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:3d}/{train_config.max_epochs} "
            f"({elapsed:.1f}s) | "
            f"Train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.3f} | "
            f"Val loss={val_metrics['loss']:.4f} F1={val_metrics['f1']:.3f} "
            f"P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f}"
        )

        # Save best model
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": best_val_f1,
                "model_config": model_config,
                "norm_stats": {k: v.tolist() for k, v in norm_stats.items()},
            }, best_model_path)
            logger.info(f"  Saved best model (val F1={best_val_f1:.4f})")

        if early_stopping(val_metrics["f1"]):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # ── Step 6: Evaluate on test set ───────────────────────────────────────
    logger.info("Loading best model for test evaluation...")
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = validate(model, test_loader, class_weights, device, dataset=test_ds)
    logger.info(
        f"Test results: F1={test_metrics['f1']:.3f} "
        f"P={test_metrics['precision']:.3f} R={test_metrics['recall']:.3f} "
        f"IoU={test_metrics['mean_iou']:.3f} "
        f"CountMAE={test_metrics['count_mae']:.2f} "
        f"TrueSegs={test_metrics['total_true']} PredSegs={test_metrics['total_pred']}"
    )

    return model, test_metrics


def load_detection_model(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> Tuple[SquatModel, Dict]:
    """Load a trained detection model from checkpoint.

    Returns:
        (model, checkpoint_dict)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("model_config", ModelConfig())
    model = SquatModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint
