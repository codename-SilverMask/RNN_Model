"""
Ring buffer for real-time IMU streaming inference.

Accumulates incoming IMU samples and triggers model inference
every `stride` samples once the buffer is full.
"""
import numpy as np
from typing import Optional

from ..data.config import InferenceConfig, N_CHANNELS


class RingBuffer:
    """Fixed-capacity ring buffer for streaming IMU data.

    Stores the most recent `capacity` samples. Once full, new samples
    overwrite the oldest. Returns a contiguous window for inference
    every `stride` new samples.
    """

    def __init__(
        self,
        capacity: int = 256,
        stride: int = 32,
        n_channels: int = N_CHANNELS,
    ):
        self.capacity = capacity
        self.stride = stride
        self.n_channels = n_channels

        self.buffer = np.zeros((capacity, n_channels), dtype=np.float32)
        self.write_pos = 0
        self.total_written = 0
        self.samples_since_inference = 0

    @property
    def is_full(self) -> bool:
        return self.total_written >= self.capacity

    def add_sample(self, sample: np.ndarray) -> Optional[np.ndarray]:
        """Add a single IMU sample to the buffer.

        Args:
            sample: (n_channels,) array of sensor values.

        Returns:
            (capacity, n_channels) window if inference should be triggered,
            None otherwise.
        """
        self.buffer[self.write_pos] = sample
        self.write_pos = (self.write_pos + 1) % self.capacity
        self.total_written += 1
        self.samples_since_inference += 1

        if self.is_full and self.samples_since_inference >= self.stride:
            self.samples_since_inference = 0
            return self.get_window()

        return None

    def add_batch(self, samples: np.ndarray):
        """Add multiple samples at once. Yields windows as available.

        Args:
            samples: (n_samples, n_channels) array.

        Yields:
            (capacity, n_channels) windows when inference should trigger.
        """
        windows = []
        for i in range(samples.shape[0]):
            window = self.add_sample(samples[i])
            if window is not None:
                windows.append(window)
        return windows

    def get_window(self) -> np.ndarray:
        """Get the current buffer contents as a contiguous array.

        The oldest sample is at index 0, newest at index capacity-1.

        Returns:
            (capacity, n_channels) array.
        """
        if self.total_written < self.capacity:
            return self.buffer[:self.total_written].copy()

        # Roll the circular buffer to make it contiguous
        return np.roll(self.buffer, -self.write_pos, axis=0).copy()

    def reset(self):
        """Clear the buffer."""
        self.buffer[:] = 0
        self.write_pos = 0
        self.total_written = 0
        self.samples_since_inference = 0
