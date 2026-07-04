"""Shared timezone and frequency helpers for time-series data."""

from __future__ import annotations

import pandas as pd

TAIPEI_TZ = "Asia/Taipei"
DEFAULT_FREQ = "h"


def hourly_index(
    start: pd.Timestamp, end: pd.Timestamp, tz: str = TAIPEI_TZ
) -> pd.DatetimeIndex:
    """Build an hourly, timezone-aware DatetimeIndex covering ``[start, end]``.

    Args:
        start: First timestamp (inclusive). Localized to ``tz`` if naive.
        end: Last timestamp (inclusive). Localized to ``tz`` if naive.
        tz: IANA timezone name.

    Returns:
        An hourly DatetimeIndex from ``start`` to ``end``, timezone-aware.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None:
        start = start.tz_localize(tz)
    if end.tzinfo is None:
        end = end.tz_localize(tz)
    return pd.date_range(start=start, end=end, freq=DEFAULT_FREQ, tz=tz)
