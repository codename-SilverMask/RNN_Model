"""
File discovery, CSV parsing, and cleaning pipeline.

Handles:
- Discovering all CSV files across Final/, Initial/, Testing_Squat_Data/
- Parsing filenames into metadata (group, participant, exercise, dataset)
- Cleaning: blank rows, sensor startup zeros, missing Time interpolation
- Validation: sampling rate, NaN checks, value range checks
"""
import re
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import (
    FINAL_DIR, INITIAL_DIR, TESTING_DIR,
    CANONICAL_COLUMNS, CHEST_COLUMNS, METADATA_COLUMNS, LABEL_COLUMN,
    N_CHANNELS, PreprocessingConfig,
)

logger = logging.getLogger(__name__)

# ── Filename Parsing ──────────────────────────────────────────────────────────

_FINAL_INITIAL_PATTERN = re.compile(
    r"^(Case|Ctrl)_([A-Z]{2})_(.+)_(Final|Initial)\.csv$"
)
_TESTING_PATTERN = re.compile(
    r"^([A-Z]{2})_Labeled_(\w+)_(\d{8})_(Set-\d{2})\.csv$"
)


def parse_filename(filepath: Path) -> Optional[Dict[str, str]]:
    """Extract metadata from a CSV filename.

    Returns dict with keys: group, participant_id, exercise, dataset, date, set_num.
    Returns None if the filename doesn't match expected patterns.
    """
    name = filepath.name

    m = _FINAL_INITIAL_PATTERN.match(name)
    if m:
        return {
            "group": m.group(1),
            "participant_id": m.group(2),
            "exercise": m.group(3),
            "dataset": m.group(4),
            "date": None,
            "set_num": None,
        }

    m = _TESTING_PATTERN.match(name)
    if m:
        return {
            "group": "Case",  # Testing data is from Case participant IA
            "participant_id": m.group(1),
            "exercise": m.group(2),
            "dataset": "Testing",
            "date": m.group(3),
            "set_num": m.group(4),
        }

    return None


# ── File Discovery ────────────────────────────────────────────────────────────

def discover_files(
    include_final: bool = True,
    include_initial: bool = True,
    include_testing: bool = True,
    exercise_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Discover all CSV files and build a registry DataFrame.

    Args:
        include_final: Include Final/ folder.
        include_initial: Include Initial/ folder.
        include_testing: Include Testing_Squat_Data/ folder.
        exercise_filter: If set, only include files for this exercise (e.g. "Squat").

    Returns:
        DataFrame with columns: filepath, group, participant_id, exercise,
        dataset, date, set_num, stem.
    """
    dirs = []
    if include_final:
        dirs.append(FINAL_DIR)
    if include_initial:
        dirs.append(INITIAL_DIR)
    if include_testing:
        dirs.append(TESTING_DIR)

    records = []
    for d in dirs:
        if not d.exists():
            logger.warning(f"Directory not found: {d}")
            continue
        for csv_path in sorted(d.glob("*.csv")):
            meta = parse_filename(csv_path)
            if meta is None:
                logger.warning(f"Unrecognized filename: {csv_path.name}")
                continue
            if exercise_filter and meta["exercise"] != exercise_filter:
                continue
            meta["filepath"] = str(csv_path)
            meta["stem"] = csv_path.stem
            records.append(meta)

    registry = pd.DataFrame(records)
    if len(registry) == 0:
        logger.warning("No CSV files found.")
    else:
        logger.info(
            f"Discovered {len(registry)} files: "
            f"{registry['dataset'].value_counts().to_dict()}"
        )
    return registry


# ── CSV Loading & Cleaning ────────────────────────────────────────────────────

def _get_imu_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of IMU (accel + gyro) column names present in df."""
    return [c for c in df.columns if c.startswith(("a_", "g_"))]


def _detect_and_drop_blank_row(df: pd.DataFrame) -> pd.DataFrame:
    """Drop blank row 2 if present (Final/Initial CSVs have it, Testing does not)."""
    if len(df) < 2:
        return df

    imu_cols = _get_imu_columns(df)
    first_row = df.iloc[0]

    # Check if first data row has all-NaN or all-empty IMU values
    imu_values = first_row[imu_cols]
    if imu_values.isna().all() or (imu_values.astype(str).str.strip() == "").all():
        logger.debug("Dropping blank row 2")
        df = df.iloc[1:].reset_index(drop=True)

    return df


def _drop_sensor_startup_rows(
    df: pd.DataFrame, threshold: float = 1 / 3
) -> pd.DataFrame:
    """Drop leading rows where too many IMU columns are exactly zero (sensor startup)."""
    imu_cols = _get_imu_columns(df)
    n_imu = len(imu_cols)
    cutoff = int(n_imu * threshold)

    rows_to_drop = 0
    for i in range(min(10, len(df))):  # Check at most first 10 rows
        row = df.iloc[i][imu_cols]
        n_zeros = (row.astype(float) == 0.0).sum()
        if n_zeros > cutoff:
            rows_to_drop = i + 1
        else:
            break

    if rows_to_drop > 0:
        logger.debug(f"Dropping {rows_to_drop} sensor startup rows")
        df = df.iloc[rows_to_drop:].reset_index(drop=True)

    return df


def _interpolate_missing_time(df: pd.DataFrame) -> pd.DataFrame:
    """Linearly interpolate missing Time values."""
    if "Time" not in df.columns:
        return df

    # Convert to numeric, coercing errors to NaN
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce")

    n_missing = df["Time"].isna().sum()
    if n_missing > 0:
        logger.debug(f"Interpolating {n_missing} missing Time values")
        df["Time"] = df["Time"].interpolate(method="linear")
        # Fill any remaining NaN at edges
        df["Time"] = df["Time"].ffill().bfill()

    return df


def _coerce_imu_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all IMU columns are numeric (float64)."""
    imu_cols = _get_imu_columns(df)
    for col in imu_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _drop_chest_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove Chest sensor columns if present (Testing data alignment)."""
    chest_present = [c for c in CHEST_COLUMNS if c in df.columns]
    if chest_present:
        logger.debug(f"Dropping {len(chest_present)} Chest columns")
        df = df.drop(columns=chest_present)
    return df


def _reorder_to_canonical(df: pd.DataFrame) -> List[str]:
    """Return the subset of CANONICAL_COLUMNS that exist in df, in canonical order."""
    return [c for c in CANONICAL_COLUMNS if c in df.columns]


def compute_sampling_rate(df: pd.DataFrame) -> float:
    """Compute the actual sampling rate from the Time column."""
    dt = df["Time"].diff().dropna()
    dt_positive = dt[dt > 0]
    if len(dt_positive) == 0:
        raise ValueError("Cannot compute sampling rate: no valid time deltas")
    median_dt = dt_positive.median()
    fs = 1.0 / median_dt
    return fs


def validate_cleaned_data(
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> Dict[str, any]:
    """Validate cleaned DataFrame and return diagnostics."""
    imu_cols = _get_imu_columns(df)
    diagnostics = {}

    # NaN check
    nan_counts = df[imu_cols].isna().sum()
    diagnostics["total_nans"] = int(nan_counts.sum())

    # Sampling rate
    try:
        fs = compute_sampling_rate(df)
        diagnostics["sampling_rate_hz"] = round(fs, 1)
    except ValueError:
        diagnostics["sampling_rate_hz"] = None

    # Time delta validation
    dt = df["Time"].diff().dropna()
    dt_valid = dt[(dt >= config.min_dt) & (dt <= config.max_dt)]
    diagnostics["valid_dt_fraction"] = round(len(dt_valid) / max(len(dt), 1), 4)

    # Value range check
    accel_cols = [c for c in imu_cols if c.startswith("a_")]
    gyro_cols = [c for c in imu_cols if c.startswith("g_")]

    if accel_cols:
        accel_vals = df[accel_cols].values.flatten()
        accel_vals = accel_vals[~np.isnan(accel_vals)]
        diagnostics["accel_min"] = float(np.min(accel_vals)) if len(accel_vals) > 0 else None
        diagnostics["accel_max"] = float(np.max(accel_vals)) if len(accel_vals) > 0 else None

    if gyro_cols:
        gyro_vals = df[gyro_cols].values.flatten()
        gyro_vals = gyro_vals[~np.isnan(gyro_vals)]
        diagnostics["gyro_min"] = float(np.min(gyro_vals)) if len(gyro_vals) > 0 else None
        diagnostics["gyro_max"] = float(np.max(gyro_vals)) if len(gyro_vals) > 0 else None

    diagnostics["n_rows"] = len(df)
    diagnostics["n_imu_cols"] = len(imu_cols)

    return diagnostics


def load_and_clean(
    filepath: str,
    config: Optional[PreprocessingConfig] = None,
    drop_chest: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, any]]:
    """Load a CSV file and apply the full cleaning pipeline.

    Args:
        filepath: Path to the CSV file.
        config: Preprocessing configuration.
        drop_chest: Whether to drop Chest sensor columns.

    Returns:
        Tuple of (cleaned DataFrame, diagnostics dict).
    """
    if config is None:
        config = PreprocessingConfig()

    filepath = Path(filepath)
    logger.info(f"Loading {filepath.name}")

    # Load raw CSV
    df = pd.read_csv(filepath)

    # Step 1: Drop blank row 2
    df = _detect_and_drop_blank_row(df)

    # Step 2: Coerce IMU columns to numeric
    df = _coerce_imu_to_numeric(df)

    # Step 3: Drop Chest columns (Testing data)
    if drop_chest:
        df = _drop_chest_columns(df)

    # Step 4: Drop sensor startup rows
    df = _drop_sensor_startup_rows(df, threshold=config.startup_zero_threshold)

    # Step 5: Interpolate missing Time values
    df = _interpolate_missing_time(df)

    # Step 6: Drop any fully-NaN IMU rows that remain
    imu_cols = _get_imu_columns(df)
    mask = df[imu_cols].isna().all(axis=1)
    if mask.any():
        n_dropped = mask.sum()
        logger.debug(f"Dropping {n_dropped} fully-NaN IMU rows")
        df = df[~mask].reset_index(drop=True)

    # Step 7: Forward-fill isolated NaN values in IMU columns (max gap of 1)
    for col in imu_cols:
        df[col] = df[col].interpolate(method="linear", limit=2)

    # Validate
    diagnostics = validate_cleaned_data(df, config)

    if diagnostics["total_nans"] > 0:
        logger.warning(
            f"{filepath.name}: {diagnostics['total_nans']} NaN values remain "
            f"after cleaning"
        )

    return df, diagnostics


def extract_imu_array(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    """Extract IMU data as a numpy array in canonical column order.

    Returns:
        Tuple of (array of shape (n_samples, 36), list of column names).
    """
    cols = _reorder_to_canonical(df)
    if len(cols) != N_CHANNELS:
        missing = set(CANONICAL_COLUMNS) - set(cols)
        raise ValueError(
            f"Expected {N_CHANNELS} IMU channels, found {len(cols)}. "
            f"Missing: {missing}"
        )
    return df[cols].values.astype(np.float32), cols


def extract_labels(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Extract frame-level labels from Testing data.

    Returns:
        Binary array of shape (n_samples,): 1 = Squat, 0 = Idle.
        Returns None if no label column exists.
    """
    if LABEL_COLUMN not in df.columns:
        return None

    labels = (df[LABEL_COLUMN] == "Squat").astype(np.int64).values
    return labels


def extract_metadata(df: pd.DataFrame) -> Dict[str, any]:
    """Extract participant metadata from the first row."""
    meta = {}
    if "height" in df.columns:
        meta["height"] = df["height"].iloc[0]
    if "weight" in df.columns:
        meta["weight"] = df["weight"].iloc[0]
    if "b_gen" in df.columns:
        meta["b_gen"] = df["b_gen"].iloc[0]
    if "exercise" in df.columns:
        meta["exercise"] = df["exercise"].iloc[0]
    if "fit_desc" in df.columns:
        meta["fit_desc"] = df["fit_desc"].iloc[0]
    if "fit_exp" in df.columns:
        meta["fit_exp"] = df["fit_exp"].iloc[0]
    return meta


# ── Batch Loading ─────────────────────────────────────────────────────────────

def load_all_files(
    registry: pd.DataFrame,
    config: Optional[PreprocessingConfig] = None,
) -> Dict[str, Dict]:
    """Load and clean all files in a registry.

    Args:
        registry: DataFrame from discover_files().
        config: Preprocessing config.

    Returns:
        Dict mapping file stem to {
            "df": cleaned DataFrame,
            "imu": numpy array (n_samples, 36),
            "labels": optional numpy array (n_samples,),
            "metadata": dict,
            "diagnostics": dict,
            "fs": float (sampling rate),
            "registry_row": dict (from registry),
        }
    """
    if config is None:
        config = PreprocessingConfig()

    results = {}
    for _, row in registry.iterrows():
        stem = row["stem"]
        try:
            df, diag = load_and_clean(row["filepath"], config)
            imu, cols = extract_imu_array(df)
            labels = extract_labels(df)
            meta = extract_metadata(df)
            fs = compute_sampling_rate(df)

            results[stem] = {
                "df": df,
                "imu": imu,
                "labels": labels,
                "metadata": meta,
                "diagnostics": diag,
                "fs": fs,
                "registry_row": row.to_dict(),
            }
            logger.info(
                f"  {stem}: {imu.shape[0]} frames, {fs:.1f} Hz, "
                f"{diag['total_nans']} NaN"
            )
        except Exception as e:
            logger.error(f"Failed to load {stem}: {e}")

    return results
