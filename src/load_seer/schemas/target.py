"""Schemas describing a forecastable target series and its metadata."""

from __future__ import annotations

from enum import StrEnum

import pandas as pd
from pydantic import BaseModel, ConfigDict

TARGET_TIMESTAMP_COLUMN = "timestamp"
TARGET_VALUE_COLUMN = "value"


class TargetKind(StrEnum):
    """Whether a target series represents generation or consumption."""

    GENERATION = "generation"
    CONSUMPTION = "consumption"


class TargetUnit(StrEnum):
    """Physical unit of a target series."""

    MW = "MW"
    MWH = "MWh"


class TargetMetadata(BaseModel):
    """Identifying metadata for a single forecastable target series.

    Attributes:
        target_id: Unique, config-referenceable identifier, e.g. "tainan_wind_generation".
        kind: Whether the series is generation or consumption.
        region: Taiwanese administrative region the series belongs to, e.g. "Tainan".
        subtype: Energy type (for generation) or industry (for consumption), e.g. "wind",
            "solar", "semiconductor", "steel".
        unit: Physical unit of the target values.
        timezone: IANA timezone the series timestamps are recorded in.
    """

    model_config = ConfigDict(frozen=True)

    target_id: str
    kind: TargetKind
    region: str
    subtype: str
    unit: TargetUnit
    timezone: str = "Asia/Taipei"


class TargetSeriesSchema(BaseModel):
    """A validated target series: metadata plus a reference to its timestamp/value frame.

    The underlying DataFrame is not stored on the model (pydantic is used here purely
    for the metadata contract); use :func:`validate_target_frame` to check a DataFrame
    against this schema's invariants before pairing it with the metadata.

    Attributes:
        metadata: Identifying metadata for the series.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    metadata: TargetMetadata


def validate_target_frame(df: pd.DataFrame, max_gap_tolerance: pd.Timedelta | None = None) -> None:
    """Validate a target series DataFrame against the required schema invariants.

    Args:
        df: Long-format DataFrame with a ``timestamp`` column (timezone-aware, monotonic,
            no duplicates) and a non-negative numeric ``value`` column.
        max_gap_tolerance: Largest allowed gap between consecutive timestamps. If ``None``,
            gap size is not checked.

    Raises:
        ValueError: If any required column is missing, timestamps are not timezone-aware,
            not monotonically increasing, contain duplicates, values are negative, or a
            gap exceeds ``max_gap_tolerance``.
    """
    missing = {TARGET_TIMESTAMP_COLUMN, TARGET_VALUE_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"Target frame is missing required columns: {sorted(missing)}")

    timestamps = df[TARGET_TIMESTAMP_COLUMN]
    if timestamps.dt.tz is None:
        raise ValueError("Target frame timestamps must be timezone-aware")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Target frame timestamps must be monotonically increasing")
    if timestamps.duplicated().any():
        raise ValueError("Target frame contains duplicate timestamps")
    if (df[TARGET_VALUE_COLUMN] < 0).any():
        raise ValueError("Target frame values must be non-negative")

    if max_gap_tolerance is not None and len(timestamps) > 1:
        gaps = timestamps.diff().dropna()
        offending = gaps[gaps > max_gap_tolerance]
        if not offending.empty:
            raise ValueError(
                f"Target frame has {len(offending)} gap(s) exceeding {max_gap_tolerance}"
            )
