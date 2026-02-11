"""
Test squat detection model on lunge exercises (negative test).
The model should NOT detect any squats in lunge/lateral lunge files.
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from pathlib import Path
from src.data.loader import load_and_clean, extract_imu_array, compute_sampling_rate
from src.data.preprocessing import preprocess_imu, compute_normalization_stats, PreprocessingConfig
from src.data.config import ModelConfig
from src.models.squat_model import SquatModel
from src.training.evaluate import _find_segments

def reconstruct_predictions(window_probs, total_length, window_size, stride):
    """Average overlapping window predictions back to full timeline."""
    accum = np.zeros(total_length, dtype=np.float64)
    counts = np.zeros(total_length, dtype=np.float64)

    for i, win_probs in enumerate(window_probs):
        start_idx = i * stride
        end_idx = start_idx + window_size
        if end_idx > total_length:
            # Trim the last window if it extends beyond
            win_probs = win_probs[:total_length - start_idx]
            end_idx = total_length
        accum[start_idx:end_idx] += win_probs
        counts[start_idx:end_idx] += 1

    # Average where overlapping
    return accum / np.maximum(counts, 1)

def test_lunge_files():
    """Run detection model on lunge files and verify no false positives."""

    # Load trained detection model
    checkpoint_path = Path("checkpoints/best_detection_model.pt")
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return False

    print("Loading trained detection model...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = SquatModel(config=ModelConfig())
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"[OK] Model loaded (trained epoch {checkpoint['epoch']}, val F1={checkpoint['val_f1']:.3f})")

    # Check if norm_stats are in checkpoint
    if 'norm_stats' in checkpoint:
        # Convert from lists back to arrays
        norm_stats = {k: np.array(v) for k, v in checkpoint['norm_stats'].items()}
        print(f"[OK] Using normalization stats from checkpoint")
    else:
        norm_stats = None
        print(f"⚠ No norm_stats in checkpoint, will compute from test files")

    # Select lunge files from participants HELD OUT from training.
    # Training negatives use: AC, DV, NC, NN; Val negatives use: LW, SB.
    # So we test on: IA, JN, SN, SW (never seen as lunge data by model).
    test_files = [
        "Final/Case_IA_L_Lunge_Final.csv",
        "Final/Case_IA_R_Lat_Lunge_Final.csv",
        "Final/Ctrl_JN_L_Lunge_Final.csv",
        "Final/Ctrl_JN_R_Lat_Lunge_Final.csv",
        "Final/Ctrl_SN_L_Lunge_Final.csv",
        "Final/Ctrl_SN_R_Lat_Lunge_Final.csv",
        "Final/Ctrl_SW_R_Lunge_Final.csv",
        "Final/Ctrl_SW_L_Lat_Lunge_Final.csv",
    ]

    # Load all files first
    print("\nLoading lunge exercise files...")
    all_data = []
    file_info = []

    preprocess_config = PreprocessingConfig()

    for file_path in test_files:
        full_path = Path(file_path)
        if not full_path.exists():
            print(f"⚠ File not found: {file_path}")
            continue

        # Load and clean CSV
        df, diagnostics = load_and_clean(full_path)
        if df is None:
            print(f"  [X] Failed to load {full_path.name}")
            continue

        # Extract IMU array
        imu_data, cols = extract_imu_array(df)
        if imu_data is None or len(imu_data) == 0:
            print(f"  [X] Failed to extract IMU data from {full_path.name}")
            continue

        # Compute sampling rate
        fs = compute_sampling_rate(df)

        all_data.append(imu_data)
        file_info.append({
            'path': full_path,
            'imu': imu_data,
            'fs': fs,
        })
        print(f"  [OK] Loaded {full_path.name}: {len(imu_data)} frames @ {fs:.1f} Hz")

    if len(file_info) == 0:
        print("ERROR: No files loaded successfully")
        return False

    # Compute norm stats if not in checkpoint
    if norm_stats is None:
        print("\nComputing normalization stats from test files...")
        all_imu = np.vstack(all_data)
        norm_stats = compute_normalization_stats(all_imu, eps=preprocess_config.norm_eps)
        print(f"  [OK] Computed from {len(all_imu)} total frames")

    # Process each file and run inference
    results = []
    total_false_detections = 0

    print("\n" + "="*80)
    print("NEGATIVE TEST: Squat Detection on Lunge Exercises")
    print("="*80)
    print("Expected: 0 squats detected (lunges are a different exercise)\n")

    for info in file_info:
        full_path = info['path']
        imu_data = info['imu']
        fs = info['fs']

        print(f"\nProcessing: {full_path.name}")

        # Preprocess
        processed = preprocess_imu(imu_data, fs, preprocess_config, norm_stats)

        # Create sliding windows
        window_size = 256
        stride = 32

        windows = []
        for start_idx in range(0, len(processed) - window_size + 1, stride):
            window = processed[start_idx:start_idx + window_size]
            windows.append(window)

        if len(windows) == 0:
            print(f"  [X] No windows extracted (file too short: {len(processed)} frames)")
            continue

        # Run inference on all windows
        X = torch.tensor(np.array(windows), dtype=torch.float32)

        with torch.no_grad():
            outputs = model(X)
            det_probs = outputs['detection_probs']  # (num_windows, window_size)

        # Reconstruct full timeline predictions (average overlapping windows)
        full_probs = reconstruct_predictions(
            det_probs.numpy(),
            len(processed),
            window_size,
            stride
        )

        # Convert to binary predictions (threshold 0.5)
        predictions = (full_probs > 0.5).astype(int)

        # Count detected squats (number of continuous segments)
        segments = _find_segments(predictions)
        num_squats = len(segments)

        # Calculate stats
        num_frames = len(predictions)
        num_squat_frames = predictions.sum()
        pct_squat = 100 * num_squat_frames / num_frames if num_frames > 0 else 0

        results.append({
            'file': full_path.name,
            'frames': num_frames,
            'squat_frames': num_squat_frames,
            'pct_squat': pct_squat,
            'num_squats': num_squats,
        })

        total_false_detections += num_squats

        status = "[OK] PASS" if num_squats == 0 else "[X] FAIL"
        print(f"  {status}: {num_frames} frames, {num_squats} squats detected, {pct_squat:.1f}% squat frames")

    # Summary table
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'File':<40} {'Frames':>8} {'Squat%':>8} {'Squats':>8} {'Status':>10}")
    print("-"*80)

    for r in results:
        status = "PASS [OK]" if r['num_squats'] == 0 else "FAIL [X]"
        print(f"{r['file']:<40} {r['frames']:>8} {r['pct_squat']:>7.1f}% {r['num_squats']:>8} {status:>10}")

    print("-"*80)
    print(f"Total false detections: {total_false_detections}")
    print("="*80)

    # Final verdict
    print("\n" + "="*80)
    if total_false_detections == 0:
        print("[OK] TEST PASSED: Model correctly detected 0 squats in lunge exercises")
        print("  The model generalizes well and does not confuse lunges with squats.")
        print("  Detection model is VALIDATED for Phase 2 quality training.")
    else:
        print("[X] TEST FAILED: Model incorrectly detected squats in lunge exercises")
        print(f"  Total false positives: {total_false_detections} squats")
        print("  The model may be overfitting to general lower-body movement patterns.")
        print("  RECOMMENDATION: Retrain with multi-exercise data or add negative examples.")
    print("="*80)

    return total_false_detections == 0

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.WARNING)  # Suppress info logs for cleaner output

    passed = test_lunge_files()
    sys.exit(0 if passed else 1)
