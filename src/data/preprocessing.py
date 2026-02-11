"""
Signal preprocessing: Butterworth filtering, normalization, channel reordering.

Applied after CSV cleaning (loader.py) and before windowing (dataset.py).
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt

from .config import (
    CANONICAL_COLUMNS, N_CHANNELS, N_LOCATIONS, CHANNELS_PER_LOCATION,
    PreprocessingConfig,
)

logger = logging.getLogger(__name__)


# ── Butterworth Low-Pass Filter ───────────────────────────────────────────────

def design_butterworth(
    fs: float,
    cutoff: float = 20.0,
    order: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth low-pass filter.

    Args:
        fs: Sampling frequency in Hz.
        cutoff: Cutoff frequency in Hz.
        order: Filter order.

    Returns:
        (b, a) filter coefficients.
    """
    nyq = 0.5 * fs
    if cutoff >= nyq:
        raise ValueError(
            f"Cutoff ({cutoff} Hz) must be less than Nyquist ({nyq} Hz)"
        )
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return b, a


def apply_butterworth(
    data: np.ndarray,
    fs: float,
    cutoff: float = 20.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filter to IMU data.

    Args:
        data: Array of shape (n_samples, n_channels).
        fs: Sampling frequency in Hz.
        cutoff: Cutoff frequency in Hz.
        order: Filter order.

    Returns:
        Filtered array of same shape.
    """
    # filtfilt requires at least 3 * max(len(a), len(b)) samples
    min_samples = 3 * (order + 1)
    if data.shape[0] < min_samples:
        logger.warning(
            f"Data too short ({data.shape[0]} samples) for order-{order} filter "
            f"(need {min_samples}). Skipping filter."
        )
        return data.copy()

    b, a = design_butterworth(fs, cutoff, order)
    filtered = np.zeros_like(data)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered


# ── Normalization ─────────────────────────────────────────────────────────────

def compute_normalization_stats(
    arrays: List[np.ndarray],
    eps: float = 1e-8,
) -> Dict[str, np.ndarray]:
    """Compute per-channel mean and std from a list of IMU arrays.

    Used for per-participant normalization: pass all exercise files from one
    participant as the list.

    Args:
        arrays: List of arrays, each (n_samples, n_channels).
        eps: Small constant added to std to avoid division by zero.

    Returns:
        Dict with "mean" and "std", each of shape (n_channels,).
    """
    concatenated = np.concatenate(arrays, axis=0)
    mean = concatenated.mean(axis=0)
    std = concatenated.std(axis=0) + eps
    return {"mean": mean, "std": std}


def normalize(
    data: np.ndarray,
    stats: Dict[str, np.ndarray],
) -> np.ndarray:
    """Z-score normalize using precomputed statistics.

    Args:
        data: Array of shape (n_samples, n_channels).
        stats: Dict with "mean" and "std" arrays of shape (n_channels,).

    Returns:
        Normalized array of same shape.
    """
    return (data - stats["mean"]) / stats["std"]


def denormalize(
    data: np.ndarray,
    stats: Dict[str, np.ndarray],
) -> np.ndarray:
    """Reverse z-score normalization."""
    return data * stats["std"] + stats["mean"]


# ── Outlier Handling ──────────────────────────────────────────────────────────

def clip_outliers(
    data: np.ndarray,
    config: PreprocessingConfig,
) -> np.ndarray:
    """Replace isolated spike outliers with interpolated values.

    Detects single-sample deviations exceeding `outlier_std_threshold` standard
    deviations from the channel mean and replaces them with the average of
    their neighbors.

    Args:
        data: Array of shape (n_samples, n_channels).
        config: Preprocessing config with range and threshold settings.

    Returns:
        Cleaned array of same shape.
    """
    cleaned = data.copy()
    n_samples, n_channels = cleaned.shape
    total_fixed = 0

    for ch in range(n_channels):
        col = cleaned[:, ch]
        mean = np.mean(col)
        std = np.std(col)
        threshold = config.outlier_std_threshold * std

        for i in range(1, n_samples - 1):
            if abs(col[i] - mean) > threshold:
                # Check if it's an isolated spike (neighbors are normal)
                if (abs(col[i - 1] - mean) <= threshold and
                        abs(col[i + 1] - mean) <= threshold):
                    cleaned[i, ch] = (col[i - 1] + col[i + 1]) / 2.0
                    total_fixed += 1

    if total_fixed > 0:
        logger.debug(f"Fixed {total_fixed} isolated spike outliers")
    return cleaned


# ── Full Preprocessing Pipeline ───────────────────────────────────────────────

def preprocess_imu(
    data: np.ndarray,
    fs: float,
    config: Optional[PreprocessingConfig] = None,
    norm_stats: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Full preprocessing pipeline for a single IMU recording.

    Steps:
    1. Outlier clipping
    2. Butterworth low-pass filtering
    3. Z-score normalization (if stats provided)

    Args:
        data: Raw IMU array of shape (n_samples, 36).
        fs: Sampling frequency in Hz.
        config: Preprocessing config.
        norm_stats: Optional normalization statistics.

    Returns:
        Preprocessed array of same shape.
    """
    if config is None:
        config = PreprocessingConfig()

    # Step 1: Clip isolated outliers
    processed = clip_outliers(data, config)

    # Step 2: Butterworth filter
    processed = apply_butterworth(
        processed, fs,
        cutoff=config.filter_cutoff_hz,
        order=config.filter_order,
    )

    # Step 3: Normalize
    if norm_stats is not None:
        processed = normalize(processed, norm_stats)

    return processed


# ── Participant-Level Preprocessing ───────────────────────────────────────────

def preprocess_participant(
    participant_data: Dict[str, Dict],
    config: Optional[PreprocessingConfig] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Preprocess all recordings for a single participant.

    Computes per-participant normalization stats, then applies full pipeline.

    Args:
        participant_data: Dict mapping file stem to dict with keys
            "imu" (np.ndarray), "fs" (float).
        config: Preprocessing config.

    Returns:
        Tuple of:
            - Dict mapping stem to preprocessed arrays
            - Normalization stats dict (mean, std)
    """
    if config is None:
        config = PreprocessingConfig()

    # Collect all raw IMU arrays for this participant (after filter, before norm)
    filtered_arrays = {}
    for stem, data in participant_data.items():
        imu = data["imu"]
        fs = data["fs"]
        # Apply outlier clipping + filter (but not normalization yet)
        clipped = clip_outliers(imu, config)
        filtered = apply_butterworth(
            clipped, fs,
            cutoff=config.filter_cutoff_hz,
            order=config.filter_order,
        )
        filtered_arrays[stem] = filtered

    # Compute normalization stats from all filtered recordings
    all_arrays = list(filtered_arrays.values())
    norm_stats = compute_normalization_stats(all_arrays, eps=config.norm_eps)

    # Apply normalization
    preprocessed = {}
    for stem, arr in filtered_arrays.items():
        preprocessed[stem] = normalize(arr, norm_stats)

    return preprocessed, norm_stats


def compute_population_norm_stats(
    all_participant_stats: List[Dict[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Compute population-level normalization stats by averaging participant stats.

    Used as a fallback for unseen participants at inference time.

    Args:
        all_participant_stats: List of per-participant norm stats dicts.

    Returns:
        Population-level stats dict (mean, std).
    """
    means = np.stack([s["mean"] for s in all_participant_stats])
    stds = np.stack([s["std"] for s in all_participant_stats])
    return {
        "mean": means.mean(axis=0),
        "std": stds.mean(axis=0),
    }
