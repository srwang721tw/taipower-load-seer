"""Cyclical calendar feature encodings derived from a DatetimeIndex."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cyclical_encode(values: pd.Series, period: float, prefix: str) -> pd.DataFrame:
    """Encode a periodic integer feature as a sine/cosine pair."""
    radians = 2 * np.pi * values / period
    return pd.DataFrame(
        {f"{prefix}_sin": np.sin(radians), f"{prefix}_cos": np.cos(radians)}, index=values.index
    )


def build_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Build cyclical hour-of-day, day-of-week, and month-of-year features.

    Cyclical (sine/cosine) encoding avoids the false discontinuity a raw integer
    encoding would introduce between, e.g., hour 23 and hour 0.

    Args:
        index: Timestamps to derive calendar features from.

    Returns:
        DataFrame indexed by ``index`` with columns ``hour_sin``, ``hour_cos``,
        ``dow_sin``, ``dow_cos``, ``month_sin``, ``month_cos``.
    """
    hour = _cyclical_encode(pd.Series(index.hour, index=index), period=24, prefix="hour")
    day_of_week = _cyclical_encode(pd.Series(index.dayofweek, index=index), period=7, prefix="dow")
    month = _cyclical_encode(pd.Series(index.month, index=index), period=12, prefix="month")
    return pd.concat([hour, day_of_week, month], axis=1)
