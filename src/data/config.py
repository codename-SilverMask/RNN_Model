"""
Project configuration: paths, column definitions, hyperparameters.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Tuple


# ── Project Paths ──────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT
FINAL_DIR = DATA_DIR / "Final"
INITIAL_DIR = DATA_DIR / "Initial"
TESTING_DIR = DATA_DIR / "Testing_Squat_Data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"


# ── Sensor Layout ─────────────────────────────────────────────────────────────

SENSOR_LOCATIONS = ["RHip", "LHip", "RKne", "LKne", "RAnk", "LAnk"]
SENSOR_AXES = ["x", "y", "z"]
MODALITIES = ["a", "g"]  # accelerometer, gyroscope

# Canonical 36-channel ordering grouped by location for spatial attention.
# Each location has 6 contiguous channels: [a_x, a_y, a_z, g_x, g_y, g_z]
CANONICAL_COLUMNS: List[str] = []
for loc in SENSOR_LOCATIONS:
    for mod in MODALITIES:
        for axis in SENSOR_AXES:
            CANONICAL_COLUMNS.append(f"{mod}_{loc}_{axis}")

N_CHANNELS = len(CANONICAL_COLUMNS)  # 36
N_LOCATIONS = len(SENSOR_LOCATIONS)  # 6
CHANNELS_PER_LOCATION = len(MODALITIES) * len(SENSOR_AXES)  # 6

# Extra columns present only in Testing_Squat_Data (dropped during alignment)
CHEST_COLUMNS = [
    "a_Chest_x", "a_Chest_y", "a_Chest_z",
    "g_Chest_x", "g_Chest_y", "g_Chest_z",
]

# Metadata columns (not used as model features)
METADATA_COLUMNS = [
    "Time", "height", "weight", "b_gen", "c_gen",
    "fit_desc", "fit_exp", "exercise",
]

LABEL_COLUMN = "Exercise_Label"

# Label values in Testing_Squat_Data
LABEL_IDLE = "Idle"
LABEL_SQUAT = "Squat"


# ── Preprocessing Hyperparameters ─────────────────────────────────────────────

@dataclass
class PreprocessingConfig:
    # Butterworth low-pass filter
    filter_cutoff_hz: float = 20.0
    filter_order: int = 4

    # Sensor startup: drop rows where this fraction of IMU columns are zero
    startup_zero_threshold: float = 1 / 3

    # Valid per-sample time delta range (seconds)
    min_dt: float = 0.006
    max_dt: float = 0.012

    # Outlier detection thresholds (physical units)
    accel_range: Tuple[float, float] = (-30.0, 30.0)
    gyro_range: Tuple[float, float] = (-500.0, 500.0)
    outlier_std_threshold: float = 5.0

    # Normalization: small constant to avoid division by zero
    norm_eps: float = 1e-8


# ── Windowing Hyperparameters ─────────────────────────────────────────────────

@dataclass
class WindowConfig:
    # Detection windows
    detection_window_size: int = 256      # ~2.2s at 115 Hz
    detection_stride: int = 32            # ~278ms, 87.5% overlap

    # Quality assessment: reps resampled to this fixed length
    quality_seq_len: int = 128

    # Minimum rep length to keep (frames); shorter reps are discarded
    min_rep_length: int = 64

    # Maximum rep length (frames); longer are likely mislabeled
    max_rep_length: int = 500


# ── Model Architecture Hyperparameters ────────────────────────────────────────

@dataclass
class ModelConfig:
    input_dim: int = N_CHANNELS           # 36
    n_locations: int = N_LOCATIONS        # 6
    channels_per_loc: int = CHANNELS_PER_LOCATION  # 6

    # Spatial attention
    spatial_attn_hidden: int = 32

    # Bi-LSTM encoder
    lstm_hidden_dim: int = 128            # per direction (256 bidirectional)
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.3
    bidirectional: bool = True

    # Temporal attention
    temporal_attn_dim: int = 64

    # Detection head
    detection_hidden: int = 64
    detection_dropout: float = 0.2

    # Quality head
    quality_hidden: int = 64
    quality_dropout: float = 0.3
    n_quality_dims: int = 5               # depth, symmetry, stability, tempo, alignment

    @property
    def lstm_output_dim(self) -> int:
        return self.lstm_hidden_dim * (2 if self.bidirectional else 1)


# ── Training Hyperparameters ──────────────────────────────────────────────────

@dataclass
class DetectionTrainingConfig:
    batch_size: int = 32
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_max_norm: float = 1.0

    # CosineAnnealingWarmRestarts
    scheduler_T_0: int = 20
    scheduler_T_mult: int = 2

    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4

    # Detection train/val/test split (Testing_Squat_Data files)
    train_sets: List[str] = field(default_factory=lambda: [
        "IA_Labeled_Squat_20250612_Set-01",
        "IA_Labeled_Squat_20250612_Set-02",
        "IA_Labeled_Squat_20250612_Set-03",
    ])
    val_sets: List[str] = field(default_factory=lambda: [
        "IA_Labeled_Squat_20250612_Set-04",
    ])
    test_sets: List[str] = field(default_factory=lambda: [
        "IA_Labeled_Squat_20250703_Set-01",
    ])


@dataclass
class QualityTrainingConfig:
    batch_size: int = 16
    max_epochs: int = 100
    grad_clip_max_norm: float = 1.0

    # Transfer learning schedule: (epoch_start, unfreeze_scope, lr)
    transfer_schedule: List[Tuple[int, str, float]] = field(default_factory=lambda: [
        (0, "quality_head_only", 1e-3),
        (20, "lstm_layer2", 1e-4),
        (60, "all", 1e-5),
    ])

    # Loss weights
    binary_loss_weight: float = 1.0
    quality_dims_loss_weight: float = 0.5
    attention_entropy_weight: float = 0.1

    # Early stopping
    patience: int = 15


# ── Data Augmentation Config ──────────────────────────────────────────────────

@dataclass
class AugmentationConfig:
    # Time warping
    time_warp_range: Tuple[float, float] = (0.8, 1.2)

    # Magnitude scaling
    magnitude_scale_mean: float = 1.0
    magnitude_scale_std: float = 0.1

    # Gaussian jitter
    jitter_std: float = 0.05

    # Channel (location) dropout
    channel_dropout_prob: float = 0.1

    # Rotation augmentation (degrees)
    rotation_max_deg: float = 5.0

    # Temporal cropping (fraction of sequence)
    crop_fraction_range: Tuple[float, float] = (0.1, 0.2)

    # Mixup
    mixup_alpha: float = 0.2


# ── Real-Time Inference Config ────────────────────────────────────────────────

@dataclass
class InferenceConfig:
    buffer_capacity: int = 256
    inference_stride: int = 32

    # State machine thresholds
    squat_start_threshold: float = 0.6
    squat_end_threshold: float = 0.4
    debounce_frames: int = 10

    # Rep duration bounds (frames)
    min_rep_frames: int = 50
    max_rep_frames: int = 500

    # Post-processing
    median_filter_kernel: int = 11
    detection_threshold: float = 0.5


# ── Quality Dimension Names ───────────────────────────────────────────────────

QUALITY_DIMENSIONS = ["depth", "symmetry", "stability", "tempo", "alignment"]

QUALITY_FEEDBACK = {
    "depth": {
        "threshold": 0.5,
        "message": "Insufficient squat depth \u2014 aim for thighs parallel to ground",
    },
    "symmetry": {
        "threshold": 0.7,
        "message": "Asymmetric movement \u2014 distribute weight evenly between legs",
    },
    "stability": {
        "threshold": 0.6,
        "message": "Excessive wobble during hold phase \u2014 engage core and slow down",
    },
    "tempo": {
        "threshold": 0.5,
        "message": "Inconsistent rep timing \u2014 aim for controlled 2s descent, 2s ascent",
    },
    "alignment": {
        "threshold": 0.6,
        "message": "Knee valgus detected \u2014 push knees outward over toes during descent",
    },
}
