"""
Deviation analysis: Case vs Ctrl comparison, attention interpretation, feedback.

Computes statistical comparisons, generates attention heatmaps,
and maps quality scores to actionable feedback messages.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import mannwhitneyu

from ..data.config import (
    QUALITY_DIMENSIONS, QUALITY_FEEDBACK, SENSOR_LOCATIONS,
    N_LOCATIONS,
)

logger = logging.getLogger(__name__)


# ── Statistical Comparison ────────────────────────────────────────────────────

def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    na, nb = len(group_a), len(group_b)
    if na < 2 or nb < 2:
        return 0.0
    var_a = np.var(group_a, ddof=1)
    var_b = np.var(group_b, ddof=1)
    pooled_std = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled_std < 1e-8:
        return 0.0
    return float((np.mean(group_a) - np.mean(group_b)) / pooled_std)


def compare_groups(
    case_scores: np.ndarray,
    ctrl_scores: np.ndarray,
    dim_names: List[str] = QUALITY_DIMENSIONS,
) -> Dict[str, Dict]:
    """Compare Case vs Ctrl quality scores with statistical tests.

    Args:
        case_scores: (n_case_reps, n_dims) quality scores for Case group.
        ctrl_scores: (n_ctrl_reps, n_dims) quality scores for Ctrl group.
        dim_names: Names of quality dimensions.

    Returns:
        Dict mapping dimension name to {
            case_mean, ctrl_mean, case_std, ctrl_std,
            u_statistic, p_value, cohens_d, significant
        }
    """
    results = {}
    for i, name in enumerate(dim_names):
        case_vals = case_scores[:, i]
        ctrl_vals = ctrl_scores[:, i]

        try:
            u_stat, p_val = mannwhitneyu(
                case_vals, ctrl_vals, alternative="two-sided"
            )
        except ValueError:
            u_stat, p_val = 0.0, 1.0

        results[name] = {
            "case_mean": float(np.mean(case_vals)),
            "case_std": float(np.std(case_vals)),
            "ctrl_mean": float(np.mean(ctrl_vals)),
            "ctrl_std": float(np.std(ctrl_vals)),
            "u_statistic": float(u_stat),
            "p_value": float(p_val),
            "cohens_d": cohens_d(case_vals, ctrl_vals),
            "significant": p_val < 0.05,
        }

    return results


def per_participant_summary(
    scores: np.ndarray,
    participant_ids: List[str],
    groups: List[str],
    dim_names: List[str] = QUALITY_DIMENSIONS,
) -> Dict[str, Dict]:
    """Compute per-participant average quality scores.

    Args:
        scores: (n_reps, n_dims) quality scores.
        participant_ids: Participant ID per rep.
        groups: Group (Case/Ctrl) per rep.
        dim_names: Dimension names.

    Returns:
        Dict mapping participant_id to {group, mean_scores, n_reps}.
    """
    unique_pids = sorted(set(participant_ids))
    result = {}

    for pid in unique_pids:
        mask = [p == pid for p in participant_ids]
        pid_scores = scores[mask]
        pid_group = groups[mask[0]] if isinstance(groups, np.ndarray) else [
            g for g, m in zip(groups, mask) if m
        ][0]

        mean_scores = {
            name: float(np.mean(pid_scores[:, i]))
            for i, name in enumerate(dim_names)
        }
        result[pid] = {
            "group": pid_group,
            "mean_scores": mean_scores,
            "n_reps": len(pid_scores),
            "overall_quality": float(np.mean(pid_scores)),
        }

    return result


# ── Attention Analysis ────────────────────────────────────────────────────────

def analyze_spatial_attention(
    case_attn: np.ndarray,
    ctrl_attn: np.ndarray,
    location_names: List[str] = SENSOR_LOCATIONS,
) -> Dict[str, Dict]:
    """Compare spatial attention distributions between Case and Ctrl.

    Args:
        case_attn: (n_case_reps, seq_len, n_locations) spatial attention.
        ctrl_attn: (n_ctrl_reps, seq_len, n_locations) spatial attention.

    Returns:
        Dict mapping location name to {
            case_mean_attn, ctrl_mean_attn, diff, abnormal
        }.
    """
    # Average across time and reps
    case_mean = case_attn.mean(axis=(0, 1))  # (n_locations,)
    ctrl_mean = ctrl_attn.mean(axis=(0, 1))

    results = {}
    for i, loc in enumerate(location_names):
        diff = ctrl_mean[i] - case_mean[i]
        results[loc] = {
            "case_mean_attn": float(case_mean[i]),
            "ctrl_mean_attn": float(ctrl_mean[i]),
            "diff": float(diff),
            "abnormal": abs(diff) > 0.05,  # 5% deviation threshold
        }

    return results


def analyze_temporal_attention(
    case_attn: np.ndarray,
    ctrl_attn: np.ndarray,
) -> Dict[str, float]:
    """Compare temporal attention peak locations between groups.

    In good form, attention should peak at the bottom position (middle of rep).

    Args:
        case_attn: (n_reps, seq_len) temporal attention weights.
        ctrl_attn: (n_reps, seq_len) temporal attention weights.

    Returns:
        Dict with peak location statistics.
    """
    seq_len = case_attn.shape[1]

    case_peaks = np.argmax(case_attn, axis=1) / seq_len  # Normalized [0, 1]
    ctrl_peaks = np.argmax(ctrl_attn, axis=1) / seq_len

    return {
        "case_peak_mean": float(np.mean(case_peaks)),
        "case_peak_std": float(np.std(case_peaks)),
        "ctrl_peak_mean": float(np.mean(ctrl_peaks)),
        "ctrl_peak_std": float(np.std(ctrl_peaks)),
        "peak_diff": float(np.mean(ctrl_peaks) - np.mean(case_peaks)),
        "case_peak_at_bottom": float(np.mean(
            (case_peaks > 0.3) & (case_peaks < 0.7)
        )),
        "ctrl_peak_at_bottom": float(np.mean(
            (ctrl_peaks > 0.3) & (ctrl_peaks < 0.7)
        )),
    }


# ── Feedback Generation ──────────────────────────────────────────────────────

def generate_feedback(
    quality_scores: np.ndarray,
    spatial_attn: Optional[np.ndarray] = None,
    dim_names: List[str] = QUALITY_DIMENSIONS,
) -> List[str]:
    """Generate actionable feedback messages from quality scores.

    Args:
        quality_scores: (n_dims,) quality dimension scores for a single rep.
        spatial_attn: Optional (seq_len, n_locations) spatial attention weights.
        dim_names: Quality dimension names.

    Returns:
        List of feedback message strings (may be empty if form is good).
    """
    feedback = []

    for i, name in enumerate(dim_names):
        score = quality_scores[i]
        config = QUALITY_FEEDBACK.get(name)
        if config and score < config["threshold"]:
            feedback.append(
                f"[{name.upper()}] {config['message']} "
                f"(score: {score:.2f}/{config['threshold']:.2f})"
            )

    # Additional spatial attention-based feedback
    if spatial_attn is not None:
        mean_attn = spatial_attn.mean(axis=0)  # (n_locations,)
        ankle_attn = (mean_attn[4] + mean_attn[5]) / 2  # Avg ankle attention
        if ankle_attn > 0.25:  # Ankle getting >25% of attention is unusual
            feedback.append(
                "[ANKLE] Excessive ankle compensation detected "
                "-- check ankle mobility and stance width"
            )

    if not feedback:
        feedback.append("Good form! No significant issues detected.")

    return feedback


def generate_rep_report(
    quality_binary_prob: float,
    quality_scores: np.ndarray,
    spatial_attn: Optional[np.ndarray] = None,
    temporal_attn: Optional[np.ndarray] = None,
    dim_names: List[str] = QUALITY_DIMENSIONS,
) -> Dict:
    """Generate a comprehensive report for a single rep.

    Returns:
        Dict with overall_quality, dimension_scores, feedback, attention_summary.
    """
    feedback = generate_feedback(quality_scores, spatial_attn, dim_names)

    report = {
        "overall_quality": float(quality_binary_prob),
        "quality_label": "GOOD" if quality_binary_prob >= 0.5 else "NEEDS IMPROVEMENT",
        "dimension_scores": {
            name: float(quality_scores[i])
            for i, name in enumerate(dim_names)
        },
        "feedback": feedback,
    }

    if spatial_attn is not None:
        mean_attn = spatial_attn.mean(axis=0)
        report["attention_focus"] = {
            loc: float(mean_attn[i])
            for i, loc in enumerate(SENSOR_LOCATIONS)
        }

    if temporal_attn is not None:
        peak_pos = np.argmax(temporal_attn) / len(temporal_attn)
        report["temporal_peak_position"] = float(peak_pos)
        if peak_pos < 0.3:
            report["temporal_note"] = "Attention focused on descent phase"
        elif peak_pos > 0.7:
            report["temporal_note"] = "Attention focused on ascent phase"
        else:
            report["temporal_note"] = "Attention focused on bottom position (expected)"

    return report
