"""
Evaluation metrics for detection and quality assessment.

Detection: frame-level precision/recall/F1, segment IoU, event-level metrics, count MAE.
Quality: binary accuracy, AUC-ROC, per-dimension Spearman correlation.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy.stats import spearmanr
from scipy.ndimage import median_filter


def binarize_predictions(
    probs: np.ndarray,
    threshold: float = 0.5,
    median_kernel: int = 11,
) -> np.ndarray:
    """Convert frame-level probabilities to binary predictions.

    Args:
        probs: (n_frames,) array of probabilities.
        threshold: Binarization threshold.
        median_kernel: Median filter kernel size for smoothing.

    Returns:
        (n_frames,) binary predictions.
    """
    # Apply median filter for temporal smoothing
    if median_kernel > 1:
        smoothed = median_filter(probs, size=median_kernel)
    else:
        smoothed = probs
    return (smoothed >= threshold).astype(np.int64)


# ── Frame-Level Detection Metrics ─────────────────────────────────────────────

def frame_level_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute frame-level precision, recall, F1.

    Args:
        y_true: (n_frames,) binary ground truth.
        y_pred: (n_frames,) binary predictions.

    Returns:
        Dict with precision, recall, f1, accuracy.
    """
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


# ── Segment-Level Detection Metrics ──────────────────────────────────────────

def _find_segments(binary: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous active segments in a binary array."""
    diff = np.diff(np.concatenate([[0], binary, [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def segment_iou(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute segment-level intersection-over-union.

    Matches predicted segments to ground-truth segments and computes IoU.

    Returns:
        Dict with mean_iou, matched_segments, total_true, total_pred.
    """
    true_segs = _find_segments(y_true)
    pred_segs = _find_segments(y_pred)

    if len(true_segs) == 0 and len(pred_segs) == 0:
        return {"mean_iou": 1.0, "matched": 0, "total_true": 0, "total_pred": 0}
    if len(true_segs) == 0 or len(pred_segs) == 0:
        return {"mean_iou": 0.0, "matched": 0,
                "total_true": len(true_segs), "total_pred": len(pred_segs)}

    # Compute pairwise IoU matrix
    iou_matrix = np.zeros((len(true_segs), len(pred_segs)))
    for i, (ts, te) in enumerate(true_segs):
        for j, (ps, pe) in enumerate(pred_segs):
            inter_start = max(ts, ps)
            inter_end = min(te, pe)
            intersection = max(0, inter_end - inter_start)
            union = (te - ts) + (pe - ps) - intersection
            iou_matrix[i, j] = intersection / max(union, 1)

    # Greedy matching: best IoU first
    ious = []
    used_pred = set()
    for i in range(len(true_segs)):
        best_j = -1
        best_iou = 0
        for j in range(len(pred_segs)):
            if j not in used_pred and iou_matrix[i, j] > best_iou:
                best_iou = iou_matrix[i, j]
                best_j = j
        if best_j >= 0 and best_iou > 0:
            ious.append(best_iou)
            used_pred.add(best_j)

    mean_iou = float(np.mean(ious)) if ious else 0.0

    return {
        "mean_iou": mean_iou,
        "matched": len(ious),
        "total_true": len(true_segs),
        "total_pred": len(pred_segs),
    }


def event_level_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    iou_threshold: float = 0.3,
) -> Dict[str, float]:
    """Compute event-level precision, recall, F1.

    A predicted event counts as a true positive if it has IoU > threshold
    with at least one ground-truth event.

    Returns:
        Dict with event_precision, event_recall, event_f1.
    """
    true_segs = _find_segments(y_true)
    pred_segs = _find_segments(y_pred)

    if len(pred_segs) == 0 and len(true_segs) == 0:
        return {"event_precision": 1.0, "event_recall": 1.0, "event_f1": 1.0}

    # Check each predicted segment against true segments
    tp_pred = 0
    matched_true = set()
    for ps, pe in pred_segs:
        for i, (ts, te) in enumerate(true_segs):
            inter = max(0, min(te, pe) - max(ts, ps))
            union = (te - ts) + (pe - ps) - inter
            iou = inter / max(union, 1)
            if iou >= iou_threshold:
                tp_pred += 1
                matched_true.add(i)
                break

    precision = tp_pred / max(len(pred_segs), 1)
    recall = len(matched_true) / max(len(true_segs), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
    }


# ── Counting Metrics ──────────────────────────────────────────────────────────

def count_metrics(
    true_counts: List[int], pred_counts: List[int]
) -> Dict[str, float]:
    """Compute rep counting metrics.

    Returns:
        Dict with count_mae, exact_match_rate, tolerance1_rate.
    """
    true_arr = np.array(true_counts)
    pred_arr = np.array(pred_counts)
    errors = np.abs(true_arr - pred_arr)

    return {
        "count_mae": float(errors.mean()),
        "exact_match_rate": float((errors == 0).mean()),
        "tolerance1_rate": float((errors <= 1).mean()),
    }


# ── Quality Metrics ───────────────────────────────────────────────────────────

def quality_binary_metrics(
    y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Compute binary quality classification metrics.

    Args:
        y_true: (n_reps,) binary labels (1=good, 0=bad).
        y_pred_prob: (n_reps,) predicted probabilities.
        threshold: Classification threshold.

    Returns:
        Dict with accuracy, auc_roc, precision, recall, f1.
    """
    y_pred = (y_pred_prob >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))

    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    # AUC-ROC
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_pred_prob)
    except (ValueError, ImportError):
        auc = 0.0

    return {
        "accuracy": float(accuracy),
        "auc_roc": float(auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def quality_dimension_correlations(
    y_true: np.ndarray, y_pred: np.ndarray, dim_names: List[str]
) -> Dict[str, float]:
    """Compute Spearman correlation for each quality dimension.

    Args:
        y_true: (n_reps, n_dims) true pseudo-label scores.
        y_pred: (n_reps, n_dims) predicted scores.
        dim_names: List of dimension names.

    Returns:
        Dict mapping dimension name to Spearman rho.
    """
    results = {}
    for i, name in enumerate(dim_names):
        if y_true.shape[0] < 3:
            results[f"spearman_{name}"] = 0.0
            continue
        rho, _ = spearmanr(y_true[:, i], y_pred[:, i])
        results[f"spearman_{name}"] = float(rho) if not np.isnan(rho) else 0.0
    return results


# ── Full Evaluation ───────────────────────────────────────────────────────────

def evaluate_detection(
    y_true_list: List[np.ndarray],
    y_pred_probs_list: List[np.ndarray],
    threshold: float = 0.5,
    median_kernel: int = 11,
) -> Dict[str, float]:
    """Run full detection evaluation across multiple recordings.

    Args:
        y_true_list: List of ground-truth label arrays.
        y_pred_probs_list: List of predicted probability arrays.
        threshold: Binarization threshold.
        median_kernel: Smoothing kernel size.

    Returns:
        Dict with all detection metrics.
    """
    all_true = np.concatenate(y_true_list)
    all_pred_probs = np.concatenate(y_pred_probs_list)
    all_pred = binarize_predictions(all_pred_probs, threshold, median_kernel)

    results = {}
    results.update(frame_level_metrics(all_true, all_pred))
    results.update(segment_iou(all_true, all_pred))
    results.update(event_level_metrics(all_true, all_pred))

    # Per-file counting
    true_counts = []
    pred_counts = []
    for y_true, y_pred_probs in zip(y_true_list, y_pred_probs_list):
        y_pred = binarize_predictions(y_pred_probs, threshold, median_kernel)
        true_counts.append(len(_find_segments(y_true)))
        pred_counts.append(len(_find_segments(y_pred)))
    results.update(count_metrics(true_counts, pred_counts))

    return results
