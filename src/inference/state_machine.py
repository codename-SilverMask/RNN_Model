"""
Squat detection state machine with hysteresis.

Processes frame-level detection probabilities and identifies squat
start/end events. Uses hysteresis thresholds to prevent rapid toggling.
"""
import numpy as np
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

from ..data.config import InferenceConfig


class SquatState(IntEnum):
    IDLE = 0
    IN_SQUAT = 1


class SquatEvent:
    """Represents a completed squat rep."""

    def __init__(
        self,
        start_frame: int,
        end_frame: int,
        imu_data: np.ndarray,
    ):
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.imu_data = imu_data  # (duration, 36) raw IMU data for this rep
        self.duration_frames = end_frame - start_frame
        self.quality_result = None  # Set after quality assessment

    def __repr__(self) -> str:
        return (
            f"SquatEvent(frames={self.start_frame}-{self.end_frame}, "
            f"duration={self.duration_frames})"
        )


class SquatStateMachine:
    """Detects squat start/end events from streaming detection probabilities.

    Uses hysteresis thresholds:
    - Start threshold: Must exceed this to begin a squat
    - End threshold: Must drop below this to end a squat
    - Debounce: Requires N consecutive frames to trigger transition
    """

    def __init__(self, config: Optional[InferenceConfig] = None):
        if config is None:
            config = InferenceConfig()

        self.start_threshold = config.squat_start_threshold
        self.end_threshold = config.squat_end_threshold
        self.debounce_frames = config.debounce_frames
        self.min_rep_frames = config.min_rep_frames
        self.max_rep_frames = config.max_rep_frames

        self.state = SquatState.IDLE
        self.consecutive_active = 0
        self.consecutive_idle = 0
        self.current_rep_frames: List[np.ndarray] = []
        self.rep_start_global_frame = 0
        self.global_frame = 0

        self.rep_count = 0
        self.good_count = 0
        self.bad_count = 0
        self.events: List[SquatEvent] = []

    def update(
        self,
        frame_prob: float,
        frame_data: Optional[np.ndarray] = None,
    ) -> Optional[SquatEvent]:
        """Process one frame's detection probability.

        Args:
            frame_prob: Squat probability for this frame.
            frame_data: Optional (36,) IMU data for this frame
                (needed to extract rep for quality assessment).

        Returns:
            SquatEvent if a rep just completed, None otherwise.
        """
        self.global_frame += 1
        event = None

        if self.state == SquatState.IDLE:
            if frame_prob >= self.start_threshold:
                self.consecutive_active += 1
                if self.consecutive_active >= self.debounce_frames:
                    # Transition to IN_SQUAT
                    self.state = SquatState.IN_SQUAT
                    self.current_rep_frames = []
                    self.rep_start_global_frame = (
                        self.global_frame - self.debounce_frames
                    )
                    self.consecutive_idle = 0
            else:
                self.consecutive_active = 0

        elif self.state == SquatState.IN_SQUAT:
            if frame_data is not None:
                self.current_rep_frames.append(frame_data.copy())

            if frame_prob < self.end_threshold:
                self.consecutive_idle += 1
                if self.consecutive_idle >= self.debounce_frames:
                    # Transition to IDLE — squat ended
                    duration = len(self.current_rep_frames)

                    if self.min_rep_frames <= duration <= self.max_rep_frames:
                        self.rep_count += 1
                        imu_data = np.array(self.current_rep_frames)
                        event = SquatEvent(
                            start_frame=self.rep_start_global_frame,
                            end_frame=self.global_frame,
                            imu_data=imu_data,
                        )
                        self.events.append(event)

                    self.state = SquatState.IDLE
                    self.current_rep_frames = []
                    self.consecutive_active = 0
                    self.consecutive_idle = 0
            else:
                self.consecutive_idle = 0

            # Safety: force-end if rep is too long
            if len(self.current_rep_frames) > self.max_rep_frames:
                self.state = SquatState.IDLE
                self.current_rep_frames = []
                self.consecutive_active = 0
                self.consecutive_idle = 0

        return event

    def record_quality(self, is_good: bool):
        """Record the quality result of the most recent rep."""
        if is_good:
            self.good_count += 1
        else:
            self.bad_count += 1

    def get_summary(self) -> Dict[str, int]:
        """Get current session summary."""
        return {
            "total_reps": self.rep_count,
            "good_reps": self.good_count,
            "bad_reps": self.bad_count,
            "state": self.state.name,
            "global_frame": self.global_frame,
        }

    def reset(self):
        """Reset state machine for a new session."""
        self.state = SquatState.IDLE
        self.consecutive_active = 0
        self.consecutive_idle = 0
        self.current_rep_frames = []
        self.global_frame = 0
        self.rep_count = 0
        self.good_count = 0
        self.bad_count = 0
        self.events = []
