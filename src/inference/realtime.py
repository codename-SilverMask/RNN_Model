"""
End-to-end real-time inference pipeline.

Integrates ring buffer, model inference, state machine, and quality assessment
into a single streaming processor.
"""
import logging
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from scipy.interpolate import interp1d

from ..data.config import (
    InferenceConfig, ModelConfig, WindowConfig, PreprocessingConfig,
    N_CHANNELS, QUALITY_DIMENSIONS,
)
from ..data.preprocessing import normalize
from ..models.squat_model import SquatModel
from ..analysis.deviation import generate_rep_report
from .buffer import RingBuffer
from .state_machine import SquatStateMachine, SquatEvent

logger = logging.getLogger(__name__)


class RealtimeSquatAnalyzer:
    """Real-time squat detection and quality assessment.

    Usage:
        analyzer = RealtimeSquatAnalyzer(model, norm_stats)
        for sample in imu_stream:
            results = analyzer.process_sample(sample)
            if results.get("squat_completed"):
                print(results["feedback"])
        summary = analyzer.get_summary()
    """

    def __init__(
        self,
        model: SquatModel,
        norm_stats: Dict[str, np.ndarray],
        inference_config: Optional[InferenceConfig] = None,
        window_config: Optional[WindowConfig] = None,
        device: Optional[torch.device] = None,
        on_squat_detected: Optional[Callable] = None,
    ):
        """
        Args:
            model: Trained SquatModel (with both detection and quality heads).
            norm_stats: Normalization statistics {mean, std} for preprocessing.
            inference_config: Real-time inference config.
            window_config: Window/sequence length config.
            device: Torch device for inference.
            on_squat_detected: Optional callback(event, report) called
                when a squat is completed.
        """
        if inference_config is None:
            inference_config = InferenceConfig()
        if window_config is None:
            window_config = WindowConfig()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model
        self.model.eval()
        self.norm_stats = norm_stats
        self.config = inference_config
        self.window_config = window_config
        self.device = device
        self.on_squat_detected = on_squat_detected

        # Components
        self.buffer = RingBuffer(
            capacity=inference_config.buffer_capacity,
            stride=inference_config.inference_stride,
            n_channels=N_CHANNELS,
        )
        self.state_machine = SquatStateMachine(inference_config)

        # Overlap-add prediction accumulator
        self._pred_buffer = np.zeros(inference_config.buffer_capacity * 4)
        self._pred_counts = np.zeros(inference_config.buffer_capacity * 4)
        self._pred_write_pos = 0

        # Performance tracking
        self._inference_times = []

    def process_sample(
        self, raw_sample: np.ndarray
    ) -> Dict:
        """Process a single IMU sample from the stream.

        Args:
            raw_sample: (36,) raw IMU sensor values in canonical order.

        Returns:
            Dict with:
                - "frame": current global frame number
                - "state": IDLE or IN_SQUAT
                - "squat_completed": bool
                - "rep_count": total reps so far
                If squat completed:
                - "quality_prob": float
                - "quality_label": "GOOD" or "NEEDS IMPROVEMENT"
                - "quality_scores": dict of dimension scores
                - "feedback": list of feedback messages
                - "rep_report": full report dict
        """
        # Normalize the sample
        normed = (raw_sample - self.norm_stats["mean"]) / self.norm_stats["std"]

        # Add to ring buffer
        window = self.buffer.add_sample(normed.astype(np.float32))

        result = {
            "frame": self.state_machine.global_frame + 1,
            "state": "IDLE",
            "squat_completed": False,
            "rep_count": self.state_machine.rep_count,
        }

        if window is not None:
            # Run detection inference
            t0 = time.time()
            detection_probs = self._run_detection(window)
            inference_time = time.time() - t0
            self._inference_times.append(inference_time)

            # Feed frame-level predictions to state machine
            # Only use the last `stride` frames (newly predicted)
            stride = self.config.inference_stride
            new_probs = detection_probs[-stride:]

            for i, prob in enumerate(new_probs):
                event = self.state_machine.update(prob, normed)

                if event is not None:
                    # Squat completed — run quality assessment
                    report = self._assess_quality(event)
                    is_good = report["overall_quality"] >= 0.5
                    self.state_machine.record_quality(is_good)

                    result["squat_completed"] = True
                    result["quality_prob"] = report["overall_quality"]
                    result["quality_label"] = report["quality_label"]
                    result["quality_scores"] = report["dimension_scores"]
                    result["feedback"] = report["feedback"]
                    result["rep_report"] = report

                    if self.on_squat_detected:
                        self.on_squat_detected(event, report)
        else:
            # Still filling buffer, just tick the state machine with 0 prob
            self.state_machine.update(0.0, normed)

        result["state"] = self.state_machine.state.name
        result["rep_count"] = self.state_machine.rep_count

        return result

    def process_recording(
        self, imu_data: np.ndarray, verbose: bool = True
    ) -> List[Dict]:
        """Process an entire recording in simulated real-time.

        Args:
            imu_data: (n_samples, 36) raw IMU data (unnormalized).
            verbose: Whether to log progress.

        Returns:
            List of result dicts for frames where squats were detected.
        """
        squat_results = []

        for i in range(imu_data.shape[0]):
            result = self.process_sample(imu_data[i])
            if result["squat_completed"]:
                squat_results.append(result)
                if verbose:
                    logger.info(
                        f"Rep {result['rep_count']}: "
                        f"{result['quality_label']} "
                        f"(quality={result['quality_prob']:.2f})"
                    )

        return squat_results

    @torch.no_grad()
    def _run_detection(self, window: np.ndarray) -> np.ndarray:
        """Run detection model on a single window.

        Args:
            window: (capacity, 36) preprocessed IMU window.

        Returns:
            (capacity,) detection probabilities.
        """
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(self.device)
        probs = self.model.detect_only(x)
        return probs.cpu().numpy()[0]

    @torch.no_grad()
    def _assess_quality(self, event: SquatEvent) -> Dict:
        """Run quality assessment on a detected squat rep.

        Args:
            event: SquatEvent with imu_data.

        Returns:
            Report dict from generate_rep_report().
        """
        rep_data = event.imu_data  # (duration, 36), already normalized

        # Resample to quality_seq_len
        target_len = self.window_config.quality_seq_len
        resampled = self._resample(rep_data, target_len)

        x = torch.tensor(resampled, dtype=torch.float32).unsqueeze(0).to(self.device)
        output = self.model(x, return_attention=True)

        quality_prob = output["quality_binary_prob"].cpu().numpy()[0]
        quality_scores = output["quality_scores"].cpu().numpy()[0]
        spatial_attn = output["spatial_attn"].cpu().numpy()[0]
        temporal_attn = output["temporal_attn"].cpu().numpy()[0]

        report = generate_rep_report(
            quality_prob, quality_scores,
            spatial_attn, temporal_attn,
        )
        event.quality_result = report
        return report

    @staticmethod
    def _resample(data: np.ndarray, target_len: int) -> np.ndarray:
        """Resample variable-length data to fixed length."""
        orig_len, n_ch = data.shape
        if orig_len == target_len:
            return data.copy()

        orig_t = np.linspace(0, 1, orig_len)
        target_t = np.linspace(0, 1, target_len)

        resampled = np.zeros((target_len, n_ch), dtype=np.float32)
        for ch in range(n_ch):
            f = interp1d(orig_t, data[:, ch], kind="linear", fill_value="extrapolate")
            resampled[:, ch] = f(target_t)
        return resampled

    def get_summary(self) -> Dict:
        """Get session summary including performance stats."""
        summary = self.state_machine.get_summary()

        if self._inference_times:
            summary["avg_inference_ms"] = float(
                np.mean(self._inference_times) * 1000
            )
            summary["max_inference_ms"] = float(
                np.max(self._inference_times) * 1000
            )
            summary["n_inferences"] = len(self._inference_times)

        # Per-rep quality details
        summary["rep_details"] = []
        for event in self.state_machine.events:
            if event.quality_result:
                summary["rep_details"].append({
                    "start_frame": event.start_frame,
                    "end_frame": event.end_frame,
                    "duration_frames": event.duration_frames,
                    "quality": event.quality_result["overall_quality"],
                    "label": event.quality_result["quality_label"],
                })

        return summary

    def reset(self):
        """Reset analyzer for a new session."""
        self.buffer.reset()
        self.state_machine.reset()
        self._inference_times = []
