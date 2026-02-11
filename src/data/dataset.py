"""
PyTorch Dataset classes for squat detection and quality assessment.

DetectionDataset: Sliding windows over labeled Testing data (frame-level Idle/Squat).
QualityDataset: Individual extracted reps labeled by Case/Ctrl group membership.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple, Callable
from scipy.interpolate import interp1d

from .config import WindowConfig, N_CHANNELS


class DetectionDataset(Dataset):
    """Sliding-window dataset for squat detection training.

    Produces windows of IMU data with per-frame binary labels.
    """

    def __init__(
        self,
        imu_arrays: List[np.ndarray],
        label_arrays: List[np.ndarray],
        window_size: int = 256,
        stride: int = 32,
        transform: Optional[Callable] = None,
    ):
        """
        Args:
            imu_arrays: List of preprocessed IMU arrays, each (n_samples, 36).
            label_arrays: List of binary label arrays, each (n_samples,).
            window_size: Number of frames per window.
            stride: Step between consecutive windows.
            transform: Optional augmentation callable(data, labels) -> (data, labels).
        """
        self.window_size = window_size
        self.stride = stride
        self.transform = transform

        # Build index of (array_idx, start_frame) for all valid windows
        self.windows: List[Tuple[int, int]] = []
        self.imu_arrays = imu_arrays
        self.label_arrays = label_arrays

        for arr_idx, (imu, labels) in enumerate(zip(imu_arrays, label_arrays)):
            n_samples = imu.shape[0]
            for start in range(0, n_samples - window_size + 1, stride):
                self.windows.append((arr_idx, start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        arr_idx, start = self.windows[idx]
        end = start + self.window_size

        data = self.imu_arrays[arr_idx][start:end].copy()  # (window_size, 36)
        labels = self.label_arrays[arr_idx][start:end].copy()  # (window_size,)

        if self.transform is not None:
            data, labels = self.transform(data, labels)

        return {
            "imu": torch.tensor(data, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.float32),
        }

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for Squat vs Idle."""
        all_labels = np.concatenate(self.label_arrays)
        n_total = len(all_labels)
        n_squat = all_labels.sum()
        n_idle = n_total - n_squat

        w_squat = n_total / (2.0 * max(n_squat, 1))
        w_idle = n_total / (2.0 * max(n_idle, 1))

        return torch.tensor([w_idle, w_squat], dtype=torch.float32)

    def reconstruct_full_predictions(
        self, per_window_probs: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Reconstruct per-file probability arrays from overlapping window predictions.

        Overlapping windows are averaged at each frame position so that segment,
        event, and counting metrics reflect the actual number of squat reps in
        each source file rather than the inflated count caused by naive
        concatenation of overlapping windows.

        Args:
            per_window_probs: List of (window_size,) arrays in dataset order
                (same order as ``__getitem__``). Length must equal ``len(self)``.

        Returns:
            (full_probs, full_labels) — lists of per-file arrays with the
            original file lengths.
        """
        n_files = len(self.imu_arrays)
        accum = [np.zeros(arr.shape[0], dtype=np.float64) for arr in self.imu_arrays]
        counts = [np.zeros(arr.shape[0], dtype=np.float64) for arr in self.imu_arrays]

        for idx, (arr_idx, start) in enumerate(self.windows):
            end = start + self.window_size
            accum[arr_idx][start:end] += per_window_probs[idx]
            counts[arr_idx][start:end] += 1.0

        full_probs = []
        for i in range(n_files):
            counts[i] = np.maximum(counts[i], 1.0)
            full_probs.append((accum[i] / counts[i]).astype(np.float32))

        full_labels = [arr.astype(np.float64) for arr in self.label_arrays]
        return full_probs, full_labels


class QualityDataset(Dataset):
    """Dataset of individual squat reps for quality assessment.

    Each sample is a single rep, time-normalized to a fixed sequence length,
    with a binary quality label (Case=1, Ctrl=0) and optional quality dimension
    pseudo-labels.
    """

    def __init__(
        self,
        reps: List[np.ndarray],
        quality_labels: List[int],
        quality_scores: Optional[List[np.ndarray]] = None,
        target_len: int = 128,
        transform: Optional[Callable] = None,
    ):
        """
        Args:
            reps: List of raw rep arrays, each (variable_len, 36).
            quality_labels: List of binary labels (1=good/Case, 0=bad/Ctrl).
            quality_scores: Optional list of quality dimension scores,
                each (n_quality_dims,).
            target_len: Fixed length to resample each rep to.
            transform: Optional augmentation callable.
        """
        self.reps = reps
        self.quality_labels = quality_labels
        self.quality_scores = quality_scores
        self.target_len = target_len
        self.transform = transform

    def __len__(self) -> int:
        return len(self.reps)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rep = self.reps[idx]  # (variable_len, 36)
        label = self.quality_labels[idx]

        # Time-normalize to target_len
        data = self._resample(rep, self.target_len)

        if self.transform is not None:
            data, _ = self.transform(data, None)

        result = {
            "imu": torch.tensor(data, dtype=torch.float32),
            "quality_label": torch.tensor(label, dtype=torch.float32),
        }

        if self.quality_scores is not None:
            scores = self.quality_scores[idx]
            result["quality_scores"] = torch.tensor(scores, dtype=torch.float32)

        return result

    @staticmethod
    def _resample(data: np.ndarray, target_len: int) -> np.ndarray:
        """Resample a variable-length array to a fixed length via interpolation."""
        orig_len, n_ch = data.shape
        if orig_len == target_len:
            return data.copy()

        orig_t = np.linspace(0, 1, orig_len)
        target_t = np.linspace(0, 1, target_len)

        resampled = np.zeros((target_len, n_ch), dtype=data.dtype)
        for ch in range(n_ch):
            f = interp1d(orig_t, data[:, ch], kind="linear", fill_value="extrapolate")
            resampled[:, ch] = f(target_t)

        return resampled


# ── Rep Extraction ────────────────────────────────────────────────────────────

def extract_reps_from_detection(
    imu_data: np.ndarray,
    detection_probs: np.ndarray,
    threshold: float = 0.5,
    min_length: int = 64,
    max_length: int = 500,
    merge_gap: int = 10,
) -> List[Tuple[int, int]]:
    """Extract individual rep boundaries from frame-level detection probabilities.

    Args:
        imu_data: Array of shape (n_samples, 36).
        detection_probs: Array of shape (n_samples,) with squat probabilities.
        threshold: Binarization threshold.
        min_length: Minimum rep length in frames.
        max_length: Maximum rep length in frames.
        merge_gap: Merge active segments separated by fewer than this many frames.

    Returns:
        List of (start_frame, end_frame) tuples for each detected rep.
    """
    binary = (detection_probs >= threshold).astype(int)

    # Find transitions
    diff = np.diff(np.concatenate([[0], binary, [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    # Merge segments separated by small gaps
    merged_starts = [starts[0]] if len(starts) > 0 else []
    merged_ends = []

    for i in range(len(starts)):
        if i > 0 and starts[i] - ends[i - 1] < merge_gap:
            # Merge with previous segment: don't add new start
            pass
        else:
            if merged_ends:
                # Close previous segment if not merged
                pass
            merged_starts.append(starts[i])
        if i == len(starts) - 1 or starts[i + 1] - ends[i] >= merge_gap:
            merged_ends.append(ends[i])

    # Rebuild clean merged list
    segments = []
    if len(starts) > 0:
        merged_starts_clean = [starts[0]]
        merged_ends_clean = []
        for i in range(len(starts)):
            if i < len(starts) - 1 and starts[i + 1] - ends[i] < merge_gap:
                continue  # skip this end, merge with next
            else:
                merged_ends_clean.append(ends[i])
                if i < len(starts) - 1:
                    merged_starts_clean.append(starts[i + 1])

        for s, e in zip(merged_starts_clean, merged_ends_clean):
            length = e - s
            if min_length <= length <= max_length:
                segments.append((s, e))

    return segments


def extract_reps_from_labels(
    labels: np.ndarray,
    min_length: int = 64,
    max_length: int = 500,
) -> List[Tuple[int, int]]:
    """Extract rep boundaries from ground-truth frame-level labels.

    Args:
        labels: Binary array (n_samples,): 1=Squat, 0=Idle.
        min_length: Minimum rep length.
        max_length: Maximum rep length.

    Returns:
        List of (start_frame, end_frame) tuples.
    """
    diff = np.diff(np.concatenate([[0], labels, [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    segments = []
    for s, e in zip(starts, ends):
        length = e - s
        if min_length <= length <= max_length:
            segments.append((s, e))

    return segments


# ── Dataset Construction Helpers ──────────────────────────────────────────────

def build_detection_datasets(
    file_data: Dict[str, Dict],
    train_stems: List[str],
    val_stems: List[str],
    test_stems: List[str],
    config: Optional[WindowConfig] = None,
    train_transform: Optional[Callable] = None,
) -> Tuple[DetectionDataset, DetectionDataset, DetectionDataset]:
    """Build train/val/test DetectionDatasets from loaded file data.

    Args:
        file_data: Dict from loader.load_all_files().
        train_stems: File stems for training split.
        val_stems: File stems for validation split.
        test_stems: File stems for test split.
        config: Windowing config.
        train_transform: Augmentation for training data only.

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    if config is None:
        config = WindowConfig()

    def _collect(stems):
        arrays, labels = [], []
        for stem in stems:
            if stem not in file_data:
                raise KeyError(f"File stem '{stem}' not found in loaded data")
            d = file_data[stem]
            if d["labels"] is None:
                raise ValueError(f"File '{stem}' has no labels")
            arrays.append(d["imu"])
            labels.append(d["labels"])
        return arrays, labels

    train_arrays, train_labels = _collect(train_stems)
    val_arrays, val_labels = _collect(val_stems)
    test_arrays, test_labels = _collect(test_stems)

    train_ds = DetectionDataset(
        train_arrays, train_labels,
        window_size=config.detection_window_size,
        stride=config.detection_stride,
        transform=train_transform,
    )
    val_ds = DetectionDataset(
        val_arrays, val_labels,
        window_size=config.detection_window_size,
        stride=config.detection_stride,
        transform=None,
    )
    test_ds = DetectionDataset(
        test_arrays, test_labels,
        window_size=config.detection_window_size,
        stride=config.detection_stride,
        transform=None,
    )

    return train_ds, val_ds, test_ds
