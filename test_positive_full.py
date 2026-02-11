"""
Full positive test: run detection model on all 5 Testing_Squat_Data files.
Verifies squat detection accuracy and counts.
Also sweeps thresholds to find optimal operating point.
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from pathlib import Path
from src.data.loader import load_and_clean, extract_imu_array, extract_labels, compute_sampling_rate
from src.data.preprocessing import preprocess_imu, compute_normalization_stats, PreprocessingConfig
from src.data.config import ModelConfig
from src.models.squat_model import SquatModel
from src.training.evaluate import _find_segments, frame_level_metrics, segment_iou

def reconstruct_predictions(window_probs, total_length, window_size, stride):
    """Average overlapping window predictions back to full timeline."""
    accum = np.zeros(total_length, dtype=np.float64)
    counts = np.zeros(total_length, dtype=np.float64)
    for i, win_probs in enumerate(window_probs):
        start_idx = i * stride
        end_idx = start_idx + window_size
        if end_idx > total_length:
            win_probs = win_probs[:total_length - start_idx]
            end_idx = total_length
        accum[start_idx:end_idx] += win_probs
        counts[start_idx:end_idx] += 1
    return accum / np.maximum(counts, 1)


def run_positive_test():
    checkpoint_path = Path("checkpoints/best_detection_model.pt")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = SquatModel(config=ModelConfig())
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded (epoch {checkpoint['epoch']}, val F1={checkpoint['val_f1']:.3f})")

    norm_stats = {k: np.array(v) for k, v in checkpoint['norm_stats'].items()}
    preprocess_config = PreprocessingConfig()

    test_files = sorted(Path("Testing_Squat_Data").glob("*.csv"))
    expected_counts = {
        "IA_Labeled_Squat_20250612_Set-01": 10,
        "IA_Labeled_Squat_20250612_Set-02": 10,
        "IA_Labeled_Squat_20250612_Set-03": 10,
        "IA_Labeled_Squat_20250612_Set-04": 10,
        "IA_Labeled_Squat_20250703_Set-01": 6,
    }

    window_size = 256
    stride = 32

    # Store raw probs for threshold sweep
    file_results = []

    for fp in test_files:
        df, diag = load_and_clean(fp)
        imu_data, cols = extract_imu_array(df)
        labels = extract_labels(df)
        fs = compute_sampling_rate(df)
        processed = preprocess_imu(imu_data, fs, preprocess_config, norm_stats)

        windows = []
        for start in range(0, len(processed) - window_size + 1, stride):
            windows.append(processed[start:start + window_size])

        X = torch.tensor(np.array(windows), dtype=torch.float32)
        with torch.no_grad():
            outputs = model(X)
            det_probs = outputs['detection_probs'].numpy()

        full_probs = reconstruct_predictions(det_probs, len(processed), window_size, stride)

        true_count = expected_counts.get(fp.stem, "?")
        file_results.append({
            'name': fp.stem,
            'probs': full_probs,
            'labels': labels,
            'true_count': true_count,
            'frames': len(processed),
        })

    # Threshold sweep
    print("\n" + "="*80)
    print("THRESHOLD SWEEP")
    print("="*80)
    thresholds = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5]

    for thresh in thresholds:
        total_true = 0
        total_pred = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for r in file_results:
            preds = (r['probs'] > thresh).astype(int)
            pred_count = len(_find_segments(preds))
            total_pred += pred_count
            total_true += r['true_count']

            if r['labels'] is not None:
                tp = ((preds == 1) & (r['labels'] == 1)).sum()
                fp = ((preds == 1) & (r['labels'] == 0)).sum()
                fn = ((preds == 0) & (r['labels'] == 1)).sum()
                total_tp += tp
                total_fp += fp
                total_fn += fn

        prec = total_tp / max(total_tp + total_fp, 1)
        rec = total_tp / max(total_tp + total_fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)

        print(f"  thresh={thresh:.2f}: count={total_pred}/{total_true}  "
              f"F1={f1:.3f} P={prec:.3f} R={rec:.3f}")

    # Detailed results at threshold=0.5
    print("\n" + "="*80)
    print("DETAILED RESULTS (threshold=0.5)")
    print("="*80)
    print(f"{'File':<42} {'Frames':>7} {'True':>6} {'Pred':>6} {'F1':>7}")
    print("-"*80)

    total_correct = 0
    total_true_all = 0

    for r in file_results:
        preds_05 = (r['probs'] > 0.5).astype(int)
        pred_count = len(_find_segments(preds_05))

        if r['labels'] is not None:
            tp = ((preds_05 == 1) & (r['labels'] == 1)).sum()
            fp = ((preds_05 == 1) & (r['labels'] == 0)).sum()
            fn = ((preds_05 == 0) & (r['labels'] == 1)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        else:
            f1 = float('nan')

        match = "OK" if pred_count == r['true_count'] else "MISS"
        total_correct += (pred_count == r['true_count'])
        total_true_all += 1

        print(f"  {r['name']:<40} {r['frames']:>7} {r['true_count']:>6} {pred_count:>6} {f1:>7.3f} [{match}]")

    print("-"*80)
    print(f"Count accuracy: {total_correct}/{total_true_all} files correct")

    # Also show results at threshold=0.3
    print("\n" + "="*80)
    print("DETAILED RESULTS (threshold=0.3)")
    print("="*80)
    print(f"{'File':<42} {'Frames':>7} {'True':>6} {'Pred':>6} {'F1':>7}")
    print("-"*80)

    total_correct = 0

    for r in file_results:
        preds_03 = (r['probs'] > 0.3).astype(int)
        pred_count = len(_find_segments(preds_03))

        if r['labels'] is not None:
            tp = ((preds_03 == 1) & (r['labels'] == 1)).sum()
            fp = ((preds_03 == 1) & (r['labels'] == 0)).sum()
            fn = ((preds_03 == 0) & (r['labels'] == 1)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        else:
            f1 = float('nan')

        match = "OK" if pred_count == r['true_count'] else "MISS"
        total_correct += (pred_count == r['true_count'])

        print(f"  {r['name']:<40} {r['frames']:>7} {r['true_count']:>6} {pred_count:>6} {f1:>7.3f} [{match}]")

    print("-"*80)
    print(f"Count accuracy: {total_correct}/{total_true_all} files correct")


if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.WARNING)
    run_positive_test()
