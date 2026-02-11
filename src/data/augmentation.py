"""
Data augmentation transforms for IMU time-series.

Seven augmentation strategies designed for small-dataset IMU activity recognition:
1. Time warping
2. Magnitude scaling
3. Gaussian jitter
4. Channel (location) dropout
5. Rotation augmentation
6. Temporal cropping
7. Mixup (applied at batch level, not here)
"""
import numpy as np
from scipy.interpolate import interp1d
from typing import Optional, Tuple

from .config import AugmentationConfig, N_LOCATIONS, CHANNELS_PER_LOCATION


class TimeWarp:
    """Randomly stretch or compress the time axis."""

    def __init__(self, warp_range: Tuple[float, float] = (0.8, 1.2)):
        self.warp_range = warp_range

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Args:
            data: (seq_len, n_channels)
            labels: optional (seq_len,) binary labels
        Returns:
            (warped_data, warped_labels) resampled to original length
        """
        seq_len, n_ch = data.shape
        factor = np.random.uniform(*self.warp_range)
        new_len = max(int(seq_len * factor), 4)

        # Create warped time indices
        orig_t = np.linspace(0, 1, seq_len)
        new_t = np.linspace(0, 1, new_len)

        # Interpolate data to new length, then back to original
        warped = np.zeros((seq_len, n_ch), dtype=data.dtype)
        for ch in range(n_ch):
            f = interp1d(orig_t, data[:, ch], kind="linear", fill_value="extrapolate")
            stretched = f(new_t)
            f2 = interp1d(
                np.linspace(0, 1, new_len), stretched,
                kind="linear", fill_value="extrapolate",
            )
            warped[:, ch] = f2(orig_t)

        warped_labels = labels  # labels stay aligned to original frames
        return warped, warped_labels


class MagnitudeScale:
    """Multiply all channels by a random scaling factor."""

    def __init__(self, mean: float = 1.0, std: float = 0.1):
        self.mean = mean
        self.std = std

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        factor = np.random.normal(self.mean, self.std)
        return data * factor, labels


class GaussianJitter:
    """Add Gaussian noise to all channels."""

    def __init__(self, std: float = 0.05):
        self.std = std

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        noise = np.random.normal(0, self.std, size=data.shape).astype(data.dtype)
        return data + noise, labels


class ChannelDropout:
    """Zero out all channels from one random sensor location."""

    def __init__(self, prob: float = 0.1):
        self.prob = prob

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if np.random.random() > self.prob:
            return data, labels

        data = data.copy()
        loc_idx = np.random.randint(0, N_LOCATIONS)
        start_ch = loc_idx * CHANNELS_PER_LOCATION
        end_ch = start_ch + CHANNELS_PER_LOCATION
        data[:, start_ch:end_ch] = 0.0
        return data, labels


class RotationAugment:
    """Apply small random 3D rotation to each sensor's accel/gyro triads.

    For each sensor location, applies the same rotation matrix to both the
    accelerometer and gyroscope xyz triads. This simulates slight sensor
    misalignment between recording sessions.
    """

    def __init__(self, max_deg: float = 5.0):
        self.max_rad = np.radians(max_deg)

    def _random_rotation_matrix(self) -> np.ndarray:
        """Generate a small random rotation matrix using axis-angle."""
        axis = np.random.randn(3)
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = np.random.uniform(-self.max_rad, self.max_rad)

        # Rodrigues formula
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return R

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        data = data.copy()
        seq_len = data.shape[0]

        for loc in range(N_LOCATIONS):
            R = self._random_rotation_matrix()
            base = loc * CHANNELS_PER_LOCATION

            # Rotate accelerometer triad (first 3 channels of this location)
            accel_slice = data[:, base:base + 3]
            data[:, base:base + 3] = (R @ accel_slice.T).T

            # Rotate gyroscope triad (next 3 channels)
            gyro_slice = data[:, base + 3:base + 6]
            data[:, base + 3:base + 6] = (R @ gyro_slice.T).T

        return data, labels


class TemporalCrop:
    """Randomly crop a fraction from the start or end, then resample to original length."""

    def __init__(self, crop_range: Tuple[float, float] = (0.1, 0.2)):
        self.crop_range = crop_range

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        seq_len, n_ch = data.shape
        frac = np.random.uniform(*self.crop_range)
        crop_samples = max(int(seq_len * frac), 1)

        # Randomly crop from start or end
        if np.random.random() < 0.5:
            cropped = data[crop_samples:]
            cropped_labels = labels[crop_samples:] if labels is not None else None
        else:
            cropped = data[:-crop_samples]
            cropped_labels = labels[:-crop_samples] if labels is not None else None

        # Resample back to original length
        crop_len = cropped.shape[0]
        if crop_len < 4:
            return data, labels

        orig_t = np.linspace(0, 1, crop_len)
        target_t = np.linspace(0, 1, seq_len)

        resampled = np.zeros_like(data)
        for ch in range(n_ch):
            f = interp1d(orig_t, cropped[:, ch], kind="linear", fill_value="extrapolate")
            resampled[:, ch] = f(target_t)

        resampled_labels = None
        if cropped_labels is not None:
            f_labels = interp1d(
                orig_t, cropped_labels.astype(float),
                kind="nearest", fill_value="extrapolate",
            )
            resampled_labels = np.round(f_labels(target_t)).astype(np.int64)

        return resampled, resampled_labels


class ComposeAugmentations:
    """Apply a sequence of augmentations with individual probabilities."""

    def __init__(self, transforms, probabilities=None):
        """
        Args:
            transforms: List of augmentation callables.
            probabilities: List of probabilities for each transform.
                If None, all transforms are always applied.
        """
        self.transforms = transforms
        self.probabilities = probabilities or [1.0] * len(transforms)

    def __call__(
        self, data: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        for transform, prob in zip(self.transforms, self.probabilities):
            if np.random.random() < prob:
                data, labels = transform(data, labels)
        return data, labels


def build_training_augmentations(
    config: Optional[AugmentationConfig] = None,
) -> ComposeAugmentations:
    """Build the standard training augmentation pipeline.

    Returns a ComposeAugmentations with all 6 single-sample transforms
    (Mixup is applied at the batch level in the training loop).
    """
    if config is None:
        config = AugmentationConfig()

    transforms = [
        TimeWarp(warp_range=config.time_warp_range),
        MagnitudeScale(mean=config.magnitude_scale_mean, std=config.magnitude_scale_std),
        GaussianJitter(std=config.jitter_std),
        ChannelDropout(prob=config.channel_dropout_prob),
        RotationAugment(max_deg=config.rotation_max_deg),
        TemporalCrop(crop_range=config.crop_fraction_range),
    ]
    # Each transform applied with 50% probability during training
    probabilities = [0.5, 0.5, 0.5, 0.5, 0.3, 0.3]

    return ComposeAugmentations(transforms, probabilities)


def mixup_batch(
    data_batch: np.ndarray,
    labels_batch: np.ndarray,
    alpha: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Mixup augmentation at the batch level.

    Blends pairs of samples from the same batch.

    Args:
        data_batch: (batch_size, seq_len, n_channels)
        labels_batch: (batch_size,) or (batch_size, seq_len) labels
        alpha: Beta distribution parameter.

    Returns:
        (mixed_data, mixed_labels) of same shapes.
    """
    batch_size = data_batch.shape[0]
    lam = np.random.beta(alpha, alpha)

    # Random permutation for pairing
    indices = np.random.permutation(batch_size)

    mixed_data = lam * data_batch + (1 - lam) * data_batch[indices]
    mixed_labels = lam * labels_batch.astype(float) + (1 - lam) * labels_batch[indices].astype(float)

    return mixed_data, mixed_labels
