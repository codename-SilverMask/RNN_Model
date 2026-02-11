"""
Report generation: tables, figures, and comparison summaries.

Provides functions to generate evaluation report data structures
suitable for rendering in notebooks or saving as files.
"""
import logging
from typing import Dict, List, Optional

import numpy as np

from ..data.config import QUALITY_DIMENSIONS, SENSOR_LOCATIONS

logger = logging.getLogger(__name__)


def format_detection_report(metrics: Dict) -> str:
    """Format detection metrics as a readable report string."""
    lines = [
        "=== SQUAT DETECTION RESULTS ===",
        "",
        "Frame-Level Metrics:",
        f"  Precision:  {metrics.get('precision', 0):.4f}",
        f"  Recall:     {metrics.get('recall', 0):.4f}",
        f"  F1 Score:   {metrics.get('f1', 0):.4f}",
        f"  Accuracy:   {metrics.get('accuracy', 0):.4f}",
        "",
        "Segment-Level Metrics:",
        f"  Mean IoU:         {metrics.get('mean_iou', 0):.4f}",
        f"  Matched Segments: {metrics.get('matched', 0)}/{metrics.get('total_true', 0)}",
        "",
        "Event-Level Metrics:",
        f"  Event Precision: {metrics.get('event_precision', 0):.4f}",
        f"  Event Recall:    {metrics.get('event_recall', 0):.4f}",
        f"  Event F1:        {metrics.get('event_f1', 0):.4f}",
        "",
        "Counting Metrics:",
        f"  Count MAE:        {metrics.get('count_mae', 0):.2f}",
        f"  Exact Match Rate: {metrics.get('exact_match_rate', 0):.4f}",
        f"  Tolerance-1 Rate: {metrics.get('tolerance1_rate', 0):.4f}",
    ]
    return "\n".join(lines)


def format_quality_report(metrics: Dict) -> str:
    """Format quality assessment metrics as a readable report string."""
    lines = [
        "=== QUALITY ASSESSMENT RESULTS ===",
        "",
        "Binary Classification:",
        f"  Accuracy:  {metrics.get('accuracy', 0):.4f}",
        f"  AUC-ROC:   {metrics.get('auc_roc', 0):.4f}",
        f"  Precision: {metrics.get('precision', 0):.4f}",
        f"  Recall:    {metrics.get('recall', 0):.4f}",
        f"  F1:        {metrics.get('f1', 0):.4f}",
        "",
        "Quality Dimension Correlations (Spearman):",
    ]
    for dim in QUALITY_DIMENSIONS:
        key = f"spearman_{dim}"
        lines.append(f"  {dim:12s}: {metrics.get(key, 0):.4f}")

    return "\n".join(lines)


def format_loso_report(loso_results: Dict) -> str:
    """Format LOSO cross-validation results as a readable report."""
    lines = [
        "=== LOSO CROSS-VALIDATION RESULTS ===",
        f"Number of folds: {loso_results['n_folds']}",
        "",
        "Per-fold results:",
    ]

    for i, fold in enumerate(loso_results.get("per_fold", [])):
        held_out = fold.get("held_out", f"fold_{i}")
        auc = fold.get("auc_roc", 0)
        acc = fold.get("accuracy", 0)
        lines.append(f"  Fold {i+1} (held out: {held_out}): AUC={auc:.3f}, Acc={acc:.3f}")

    lines.append("")
    lines.append("Aggregate (mean +/- std):")
    mean = loso_results.get("mean", {})
    std = loso_results.get("std", {})
    for key in sorted(mean.keys()):
        lines.append(f"  {key:25s}: {mean[key]:.4f} +/- {std.get(key, 0):.4f}")

    return "\n".join(lines)


def format_group_comparison(comparison: Dict) -> str:
    """Format Case vs Ctrl group comparison as a report."""
    lines = [
        "=== CASE VS CTRL GROUP COMPARISON ===",
        "",
        f"{'Dimension':<12} {'Case Mean':>10} {'Ctrl Mean':>10} "
        f"{'Cohen d':>9} {'p-value':>9} {'Sig?':>5}",
        "-" * 60,
    ]

    for dim, stats in comparison.items():
        sig = "*" if stats["significant"] else ""
        lines.append(
            f"{dim:<12} {stats['case_mean']:>10.3f} {stats['ctrl_mean']:>10.3f} "
            f"{stats['cohens_d']:>9.3f} {stats['p_value']:>9.4f} {sig:>5}"
        )

    return "\n".join(lines)


def format_session_summary(summary: Dict) -> str:
    """Format a real-time session summary."""
    lines = [
        "=== SESSION SUMMARY ===",
        "",
        f"Total Reps:      {summary.get('total_reps', 0)}",
        f"Good Form Reps:  {summary.get('good_reps', 0)}",
        f"Bad Form Reps:   {summary.get('bad_reps', 0)}",
        f"Total Frames:    {summary.get('global_frame', 0)}",
    ]

    if "avg_inference_ms" in summary:
        lines.extend([
            "",
            "Performance:",
            f"  Avg Inference: {summary['avg_inference_ms']:.1f} ms",
            f"  Max Inference: {summary.get('max_inference_ms', 0):.1f} ms",
            f"  N Inferences:  {summary.get('n_inferences', 0)}",
        ])

    if summary.get("rep_details"):
        lines.extend(["", "Per-Rep Details:"])
        for i, rep in enumerate(summary["rep_details"]):
            lines.append(
                f"  Rep {i+1}: {rep['label']} "
                f"(quality={rep['quality']:.2f}, "
                f"frames={rep['start_frame']}-{rep['end_frame']})"
            )

    return "\n".join(lines)
