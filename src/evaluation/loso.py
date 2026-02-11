"""
Leave-One-Subject-Out (LOSO) cross-validation for quality assessment.

Trains 10 models (one per fold), each holding out a single participant.
Reports mean/std of all metrics across folds.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.config import (
    ModelConfig, QualityTrainingConfig, PreprocessingConfig,
    WindowConfig, AugmentationConfig, CHECKPOINTS_DIR, QUALITY_DIMENSIONS,
)
from ..training.train_quality import run_quality_training
from ..training.evaluate import quality_binary_metrics, quality_dimension_correlations

logger = logging.getLogger(__name__)


def run_loso_cv(
    detection_checkpoint_path: str,
    participant_ids: List[str],
    model_config: Optional[ModelConfig] = None,
    train_config: Optional[QualityTrainingConfig] = None,
    preprocess_config: Optional[PreprocessingConfig] = None,
    window_config: Optional[WindowConfig] = None,
    aug_config: Optional[AugmentationConfig] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    """Run full LOSO cross-validation.

    Args:
        detection_checkpoint_path: Path to pretrained detection model.
        participant_ids: List of all participant IDs to include in CV.
        Other args: config overrides.

    Returns:
        Dict with:
            - per_fold: list of per-fold metric dicts
            - mean: mean of each metric across folds
            - std: std of each metric across folds
            - participant_results: per-participant results
    """
    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = QualityTrainingConfig()

    fold_results = []

    for fold_idx, held_out_pid in enumerate(participant_ids):
        logger.info(f"\n{'='*60}")
        logger.info(f"LOSO Fold {fold_idx + 1}/{len(participant_ids)}: "
                     f"Holding out {held_out_pid}")
        logger.info(f"{'='*60}")

        model, metrics = run_quality_training(
            detection_checkpoint_path=detection_checkpoint_path,
            model_config=model_config,
            train_config=train_config,
            preprocess_config=preprocess_config,
            window_config=window_config,
            aug_config=aug_config,
            device=device,
            held_out_participant=held_out_pid,
        )

        metrics["held_out"] = held_out_pid
        fold_results.append(metrics)

        logger.info(
            f"Fold {fold_idx + 1} results: "
            f"AUC={metrics.get('auc_roc', 0):.3f} "
            f"Acc={metrics.get('accuracy', 0):.3f}"
        )

    # Aggregate results
    all_metric_names = set()
    for fr in fold_results:
        all_metric_names.update(
            k for k in fr.keys() if isinstance(fr[k], (int, float))
        )

    mean_metrics = {}
    std_metrics = {}
    for metric_name in all_metric_names:
        values = [
            fr[metric_name] for fr in fold_results
            if metric_name in fr and isinstance(fr[metric_name], (int, float))
        ]
        if values:
            mean_metrics[metric_name] = float(np.mean(values))
            std_metrics[metric_name] = float(np.std(values))

    results = {
        "per_fold": fold_results,
        "mean": mean_metrics,
        "std": std_metrics,
        "n_folds": len(participant_ids),
    }

    # Log summary
    logger.info(f"\n{'='*60}")
    logger.info("LOSO Cross-Validation Summary")
    logger.info(f"{'='*60}")
    for metric_name in sorted(mean_metrics.keys()):
        logger.info(
            f"  {metric_name}: "
            f"{mean_metrics[metric_name]:.4f} +/- {std_metrics[metric_name]:.4f}"
        )

    return results


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval for a metric.

    Args:
        y_true: Ground truth labels.
        y_pred: Predictions.
        metric_fn: Function(y_true, y_pred) -> float.
        n_bootstrap: Number of bootstrap iterations.
        confidence: Confidence level (e.g., 0.95 for 95% CI).
        seed: Random seed.

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)

    point = metric_fn(y_true, y_pred)

    bootstraps = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        try:
            score = metric_fn(y_true[idx], y_pred[idx])
            bootstraps.append(score)
        except (ValueError, ZeroDivisionError):
            continue

    if not bootstraps:
        return point, point, point

    alpha = (1 - confidence) / 2
    ci_lower = float(np.percentile(bootstraps, 100 * alpha))
    ci_upper = float(np.percentile(bootstraps, 100 * (1 - alpha)))

    return point, ci_lower, ci_upper


def permutation_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_permutations: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Run a permutation test to check if the model performance is significant.

    Shuffles group labels and recomputes the metric to build a null distribution.

    Args:
        y_true: Ground truth labels.
        y_pred: Predictions (probabilities).
        metric_fn: Function(y_true, y_pred) -> float.
        n_permutations: Number of permutations.
        seed: Random seed.

    Returns:
        (actual_score, p_value)
    """
    rng = np.random.RandomState(seed)

    actual = metric_fn(y_true, y_pred)

    null_scores = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(y_true)
        try:
            score = metric_fn(shuffled, y_pred)
            null_scores.append(score)
        except (ValueError, ZeroDivisionError):
            continue

    if not null_scores:
        return actual, 0.0

    p_value = float(np.mean(np.array(null_scores) >= actual))

    return actual, p_value
