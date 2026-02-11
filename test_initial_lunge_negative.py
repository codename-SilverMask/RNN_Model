"""
Negative test: Run D-003 detection model on ALL Initial/ lunge and lateral lunge files.
These are completely unseen data (different time period than Final/ training data).
Includes 2 participants (BL, RM) never seen in any form during training.
Expected result: 0 squats detected.
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
from pathlib import Path
from src.data.loader import load_and_clean, extract_imu_array, compute_sampling_rate
from src.data.preprocessing import preprocess_imu, PreprocessingConfig
from src.data.config import ModelConfig, INITIAL_DIR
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
            win_probs = win_probs[:total_length - start_idx]
            end_idx = total_length
        accum[start_idx:end_idx] += win_probs
        counts[start_idx:end_idx] += 1

    return accum / np.maximum(counts, 1)


def test_initial_lunge_files():
    """Run detection model on all Initial/ lunge files and verify no false positives."""

    # Load trained detection model
    checkpoint_path = Path("checkpoints/best_detection_model.pt")
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return False

    print("Loading trained detection model (D-003)...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = SquatModel(config=ModelConfig())
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  Model loaded (epoch {checkpoint['epoch']}, val F1={checkpoint['val_f1']:.3f})")

    # Get norm stats from checkpoint
    if 'norm_stats' in checkpoint:
        norm_stats = {k: np.array(v) for k, v in checkpoint['norm_stats'].items()}
        print(f"  Using normalization stats from checkpoint")
    else:
        print("ERROR: No norm_stats in checkpoint")
        return False

    # Discover all Initial/ lunge and lat_lunge files
    lunge_files = sorted(INITIAL_DIR.glob("*Lunge*.csv"))
    # Filter to only lunge/lat_lunge (exclude squat files that might match)
    lunge_files = [f for f in lunge_files if "Lunge" in f.stem and "Squat" not in f.stem]

    print(f"\nFound {len(lunge_files)} Initial/ lunge files")

    # Categorize by participant training exposure
    # Training negatives (Final/): AC, DV, NC, NN
    # Val negatives (Final/): LW, SB
    # Held-out from Final/ test: IA, JN, SN, SW
    # Initial-only (never seen): BL, RM
    train_neg_participants = {"AC", "DV", "NC", "NN"}
    val_neg_participants = {"LW", "SB"}
    final_holdout_participants = {"IA", "JN", "SN", "SW"}
    never_seen_participants = {"BL", "RM"}

    preprocess_config = PreprocessingConfig()
    window_size = 256
    stride = 32

    results = []
    total_false_detections = 0
    load_failures = 0

    print("\n" + "=" * 90)
    print("NEGATIVE TEST: D-003 on Initial/ Lunge & Lateral Lunge Files (Unseen Data)")
    print("=" * 90)
    print("Expected: 0 squats detected in any file\n")

    for file_path in lunge_files:
        # Extract participant ID from filename
        parts = file_path.stem.split("_")
        participant = parts[1]  # e.g., "AC", "BL", etc.

        # Determine exposure category
        if participant in never_seen_participants:
            category = "NEVER-SEEN"
        elif participant in final_holdout_participants:
            category = "Final-holdout"
        elif participant in val_neg_participants:
            category = "Final-val-neg"
        elif participant in train_neg_participants:
            category = "Final-train-neg"
        else:
            category = "unknown"

        # Extract exercise type
        exercise = file_path.stem.replace(f"{parts[0]}_{parts[1]}_", "").replace("_Initial", "")

        # Load and clean
        df, diagnostics = load_and_clean(file_path)
        if df is None:
            print(f"  SKIP: Failed to load {file_path.name}")
            load_failures += 1
            continue

        imu_data, cols = extract_imu_array(df)
        if imu_data is None or len(imu_data) == 0:
            print(f"  SKIP: No IMU data in {file_path.name}")
            load_failures += 1
            continue

        fs = compute_sampling_rate(df)

        # Preprocess with checkpoint norm stats
        processed = preprocess_imu(imu_data, fs, preprocess_config, norm_stats)

        # Create sliding windows
        windows = []
        for start_idx in range(0, len(processed) - window_size + 1, stride):
            windows.append(processed[start_idx:start_idx + window_size])

        if len(windows) == 0:
            print(f"  SKIP: File too short ({len(processed)} frames): {file_path.name}")
            load_failures += 1
            continue

        # Run inference
        X = torch.tensor(np.array(windows), dtype=torch.float32)
        with torch.no_grad():
            outputs = model(X)
            det_probs = outputs['detection_probs'].numpy()

        # Reconstruct full timeline
        full_probs = reconstruct_predictions(det_probs, len(processed), window_size, stride)
        predictions = (full_probs > 0.5).astype(int)

        # Count false detections
        segments = _find_segments(predictions)
        num_squats = len(segments)
        num_frames = len(predictions)
        num_squat_frames = int(predictions.sum())
        pct_squat = 100 * num_squat_frames / num_frames if num_frames > 0 else 0
        max_prob = float(full_probs.max())

        results.append({
            'file': file_path.name,
            'participant': participant,
            'category': category,
            'exercise': exercise,
            'frames': num_frames,
            'squat_frames': num_squat_frames,
            'pct_squat': pct_squat,
            'num_squats': num_squats,
            'max_prob': max_prob,
        })

        total_false_detections += num_squats

        status = "PASS" if num_squats == 0 else "FAIL"
        print(f"  [{status}] {file_path.name:<45} {num_frames:>5} frames | "
              f"{num_squats} squats | max_p={max_prob:.3f} | [{category}]")

    # Summary by category
    print("\n" + "=" * 90)
    print("SUMMARY BY PARTICIPANT EXPOSURE CATEGORY")
    print("=" * 90)

    categories = ["NEVER-SEEN", "Final-holdout", "Final-val-neg", "Final-train-neg"]
    cat_labels = {
        "NEVER-SEEN": "Never seen (BL, RM) - Initial-only participants",
        "Final-holdout": "Final/ holdout (IA, JN, SN, SW) - tested on Final/ but Initial/ unseen",
        "Final-val-neg": "Final/ val negatives (LW, SB) - Final/ used in val, Initial/ unseen",
        "Final-train-neg": "Final/ train negatives (AC, DV, NC, NN) - Final/ used in train, Initial/ unseen",
    }

    for cat in categories:
        cat_results = [r for r in results if r['category'] == cat]
        if not cat_results:
            continue
        cat_fp = sum(r['num_squats'] for r in cat_results)
        cat_files = len(cat_results)
        cat_frames = sum(r['frames'] for r in cat_results)
        cat_max_prob = max(r['max_prob'] for r in cat_results)
        status = "PASS" if cat_fp == 0 else "FAIL"

        print(f"\n  [{status}] {cat_labels[cat]}")
        print(f"        Files: {cat_files} | Frames: {cat_frames:,} | "
              f"False squats: {cat_fp} | Max prob: {cat_max_prob:.3f}")

    # Full summary table
    print("\n" + "=" * 90)
    print("FULL RESULTS TABLE")
    print("=" * 90)
    print(f"{'File':<45} {'Frames':>6} {'FP':>4} {'Max-p':>6} {'Category':<15} {'Status':>6}")
    print("-" * 90)

    for r in results:
        status = "PASS" if r['num_squats'] == 0 else "FAIL"
        print(f"{r['file']:<45} {r['frames']:>6} {r['num_squats']:>4} "
              f"{r['max_prob']:>6.3f} {r['category']:<15} {status:>6}")

    total_frames = sum(r['frames'] for r in results)
    max_prob_overall = max(r['max_prob'] for r in results) if results else 0

    print("-" * 90)
    print(f"{'TOTAL':<45} {total_frames:>6} {total_false_detections:>4} "
          f"{max_prob_overall:>6.3f}")
    print("=" * 90)

    # Stats
    print(f"\nFiles tested: {len(results)} / {len(lunge_files)} "
          f"({load_failures} load failures)")
    print(f"Total frames: {total_frames:,}")
    print(f"Total false squat detections: {total_false_detections}")
    print(f"Highest squat probability: {max_prob_overall:.4f}")

    # Final verdict
    print("\n" + "=" * 90)
    if total_false_detections == 0:
        print("PASSED: D-003 detected 0 squats across ALL Initial/ lunge files")
        print("  Model generalizes across time periods AND unseen participants (BL, RM).")
    else:
        failed = [r for r in results if r['num_squats'] > 0]
        print(f"FAILED: {total_false_detections} false squat detections in {len(failed)} files")
        for r in failed:
            print(f"  - {r['file']}: {r['num_squats']} false squats (max_p={r['max_prob']:.3f})")
    print("=" * 90)

    return total_false_detections == 0


if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.WARNING)

    passed = test_initial_lunge_files()
    sys.exit(0 if passed else 1)
