"""
Biomechanical pseudo-label generation for quality dimensions.

Computes 5 quality dimension scores from raw IMU rep data:
1. Depth: hip vertical acceleration deviation (proxy for squat depth)
2. Symmetry: cross-correlation between left/right sensor pairs
3. Stability: inverse of mediolateral gyro variance during bottom phase
4. Tempo: inverse of coefficient of variation of rep durations
5. Alignment: ratio of mediolateral vs sagittal knee acceleration
"""
import numpy as np
from typing import Dict, List, Tuple

from ..data.config import CANONICAL_COLUMNS, CHANNELS_PER_LOCATION


# Channel indices in the canonical ordering:
# Each location: [a_x, a_y, a_z, g_x, g_y, g_z]
# Locations: [RHip(0), LHip(1), RKne(2), LKne(3), RAnk(4), LAnk(5)]

def _loc_channels(loc_idx: int) -> Dict[str, int]:
    """Get channel indices for a sensor location."""
    base = loc_idx * CHANNELS_PER_LOCATION
    return {
        "a_x": base, "a_y": base + 1, "a_z": base + 2,
        "g_x": base + 3, "g_y": base + 4, "g_z": base + 5,
    }


RHIP = _loc_channels(0)
LHIP = _loc_channels(1)
RKNE = _loc_channels(2)
LKNE = _loc_channels(3)
RANK = _loc_channels(4)
LANK = _loc_channels(5)


def compute_depth_score(rep: np.ndarray) -> float:
    """Depth score based on hip vertical acceleration deviation.

    Deeper squats produce larger vertical (y-axis) acceleration excursions
    at the hip sensors. Score is the normalized peak-to-peak deviation.

    Args:
        rep: (seq_len, 36) preprocessed IMU data for one rep.

    Returns:
        Score in [0, 1] (higher = deeper squat).
    """
    # Use y-axis acceleration from both hips
    rhip_ay = rep[:, RHIP["a_y"]]
    lhip_ay = rep[:, LHIP["a_y"]]
    hip_ay = (rhip_ay + lhip_ay) / 2.0

    # Peak-to-peak deviation
    ptp = np.ptp(hip_ay)

    # Normalize: typical range for squats is 0 to ~5 (in normalized units)
    # Using a sigmoid-like mapping
    score = 1.0 - np.exp(-ptp / 2.0)
    return float(np.clip(score, 0, 1))


def compute_symmetry_score(rep: np.ndarray) -> float:
    """Symmetry score based on left-right sensor pair correlation.

    Computes cross-correlation between left and right versions of
    Hip, Knee, and Ankle sensors. High correlation = symmetric movement.

    Args:
        rep: (seq_len, 36) preprocessed IMU data for one rep.

    Returns:
        Score in [0, 1] (higher = more symmetric).
    """
    pairs = [
        (RHIP, LHIP),  # Hip pair
        (RKNE, LKNE),  # Knee pair
        (RANK, LANK),  # Ankle pair
    ]

    correlations = []
    for right, left in pairs:
        for axis in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]:
            r_signal = rep[:, right[axis]]
            l_signal = rep[:, left[axis]]

            # Pearson correlation
            r_std = np.std(r_signal)
            l_std = np.std(l_signal)
            if r_std < 1e-6 or l_std < 1e-6:
                continue
            corr = np.corrcoef(r_signal, l_signal)[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)

    if len(correlations) == 0:
        return 0.5

    # Mean correlation, mapped to [0, 1]
    mean_corr = np.mean(correlations)
    score = (mean_corr + 1.0) / 2.0  # Map [-1, 1] to [0, 1]
    return float(np.clip(score, 0, 1))


def compute_stability_score(rep: np.ndarray) -> float:
    """Stability score based on mediolateral gyro variance at bottom phase.

    The bottom of the squat is the middle third of the rep (after time
    normalization). Less gyro variance in the x-axis (mediolateral) during
    this phase indicates better stability.

    Args:
        rep: (seq_len, 36) preprocessed IMU data for one rep.

    Returns:
        Score in [0, 1] (higher = more stable).
    """
    seq_len = rep.shape[0]
    # Bottom phase: middle third of the rep
    start = seq_len // 3
    end = 2 * seq_len // 3
    bottom = rep[start:end]

    # Mediolateral (x-axis) gyro from hips and knees
    channels = [RHIP["g_x"], LHIP["g_x"], RKNE["g_x"], LKNE["g_x"]]
    variances = []
    for ch in channels:
        variances.append(np.var(bottom[:, ch]))

    mean_var = np.mean(variances)

    # Inverse mapping: low variance = high stability
    # Using exponential decay: var of 0 -> score 1, large var -> score 0
    score = np.exp(-mean_var / 1.0)
    return float(np.clip(score, 0, 1))


def compute_tempo_score(rep_durations: List[float]) -> float:
    """Tempo score based on consistency of rep durations within a set.

    Lower coefficient of variation = more consistent tempo.

    Args:
        rep_durations: List of rep durations (in seconds or frames).

    Returns:
        Score in [0, 1] (higher = more consistent).
    """
    if len(rep_durations) < 2:
        return 0.5

    durations = np.array(rep_durations)
    mean_dur = np.mean(durations)
    if mean_dur < 1e-6:
        return 0.0

    cv = np.std(durations) / mean_dur
    score = 1.0 - np.clip(cv, 0, 1)
    return float(score)


def compute_alignment_score(rep: np.ndarray) -> float:
    """Alignment score based on mediolateral vs sagittal knee acceleration.

    Well-aligned squats minimize lateral knee movement relative to
    sagittal plane movement. High lateral/sagittal ratio = knee valgus.

    Args:
        rep: (seq_len, 36) preprocessed IMU data for one rep.

    Returns:
        Score in [0, 1] (higher = better alignment, less valgus).
    """
    # x-axis = mediolateral, y-axis = sagittal (anteroposterior)
    rkne_lat = np.sqrt(np.mean(rep[:, RKNE["a_x"]] ** 2))  # RMS lateral
    lkne_lat = np.sqrt(np.mean(rep[:, LKNE["a_x"]] ** 2))
    rkne_sag = np.sqrt(np.mean(rep[:, RKNE["a_y"]] ** 2))  # RMS sagittal
    lkne_sag = np.sqrt(np.mean(rep[:, LKNE["a_y"]] ** 2))

    lateral_rms = (rkne_lat + lkne_lat) / 2.0
    sagittal_rms = (rkne_sag + lkne_sag) / 2.0

    if sagittal_rms < 1e-6:
        return 0.5

    ratio = lateral_rms / sagittal_rms
    score = 1.0 - np.clip(ratio, 0, 1)
    return float(np.clip(score, 0, 1))


def compute_rep_quality_scores(
    rep: np.ndarray,
    rep_durations: Optional[List[float]] = None,
) -> np.ndarray:
    """Compute all 5 quality dimension pseudo-labels for a single rep.

    Args:
        rep: (seq_len, 36) preprocessed IMU data for one rep.
        rep_durations: Optional list of all rep durations in the same set
            (needed for tempo score). If None, tempo defaults to 0.5.

    Returns:
        Array of shape (5,): [depth, symmetry, stability, tempo, alignment].
    """
    depth = compute_depth_score(rep)
    symmetry = compute_symmetry_score(rep)
    stability = compute_stability_score(rep)
    tempo = compute_tempo_score(rep_durations) if rep_durations else 0.5
    alignment = compute_alignment_score(rep)

    return np.array([depth, symmetry, stability, tempo, alignment], dtype=np.float32)


def compute_all_pseudo_labels(
    reps: List[np.ndarray],
    rep_groups: List[List[int]],
) -> List[np.ndarray]:
    """Compute pseudo-labels for all reps, grouping by recording for tempo.

    Args:
        reps: List of rep arrays, each (variable_len, 36).
        rep_groups: List of lists of rep indices belonging to the same recording.
            E.g., [[0,1,2,3], [4,5,6]] means reps 0-3 are from one file,
            reps 4-6 from another.

    Returns:
        List of quality score arrays, each (5,).
    """
    # Compute rep durations (in frames)
    rep_lens = [r.shape[0] for r in reps]

    # Pre-compute tempo scores per group
    tempo_scores = {}
    for group in rep_groups:
        durations = [rep_lens[i] for i in group]
        tempo = compute_tempo_score(durations)
        for i in group:
            tempo_scores[i] = tempo

    # Compute all scores
    all_scores = []
    for i, rep in enumerate(reps):
        durations_for_tempo = [rep_lens[j] for j in
                               next(g for g in rep_groups if i in g)]
        scores = compute_rep_quality_scores(rep, durations_for_tempo)
        all_scores.append(scores)

    return all_scores
