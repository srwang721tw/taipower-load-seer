"""Post-load validation of target and exogenous data before use in the pipeline."""

from __future__ import annotations

import pandas as pd

from load_seer.schemas.exogenous import validate_exogenous_frame
from load_seer.schemas.target import TargetMetadata, validate_target_frame


def validate_loaded_target(
    df: pd.DataFrame, metadata: TargetMetadata, max_gap_tolerance: pd.Timedelta | None = None
) -> None:
    """Validate a loaded target frame.

    Args:
        df: Long-format target frame (timestamp, value).
        metadata: The target's declared metadata (currently used for error
            messages; schema checks are unit-agnostic).
        max_gap_tolerance: Largest allowed gap between consecutive timestamps.

    Raises:
        ValueError: If the frame fails schema validation.
    """
    try:
        validate_target_frame(df, max_gap_tolerance=max_gap_tolerance)
    except ValueError as exc:
        raise ValueError(f"Target '{metadata.target_id}' failed validation: {exc}") from exc


def validate_loaded_exogenous(df: pd.DataFrame, instance_id: str) -> None:
    """Validate a loaded exogenous frame.

    Args:
        df: Long-format exogenous frame (timestamp, region, variable, value).
        instance_id: The exogenous instance's identifier, used for error messages.

    Raises:
        ValueError: If the frame fails schema validation.
    """
    try:
        validate_exogenous_frame(df)
    except ValueError as exc:
        raise ValueError(f"Exogenous instance '{instance_id}' failed validation: {exc}") from exc
