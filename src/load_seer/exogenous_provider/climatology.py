"""Seasonal-naive climatology fallback exogenous provider backend."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.schemas.exogenous import (
    EXOGENOUS_REGION_COLUMN,
    EXOGENOUS_TIMESTAMP_COLUMN,
    EXOGENOUS_VALUE_COLUMN,
    EXOGENOUS_VARIABLE_COLUMN,
)
from load_seer.utils.time_utils import hourly_index

ClimatologyStrategy = Literal["same_hour_last_week", "same_day_last_year", "hourly_climatology_mean"]


class ClimatologyProvider(ExogenousProvider):
    """Falls back to a seasonal-naive lookup when no forecast product is available.

    This is the simplest of the three inference-time backends: it looks up a
    plausible historical analogue for each requested timestamp rather than
    fitting any model, which makes it a good default for low-priority exogenous
    variables where forecast accuracy matters less than having *some* value.
    """

    def __init__(
        self, historical_df: pd.DataFrame, strategy: ClimatologyStrategy = "same_hour_last_week"
    ) -> None:
        """Initialize the provider.

        Args:
            historical_df: Long-format historical frame to draw analogues from.
            strategy: Which seasonal-naive lookup strategy to use.
        """
        self.historical_df = historical_df
        self.strategy = strategy

    def get(
        self,
        variable_names: list[str],
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return a climatology-based lookup value for each requested timestamp."""
        index = hourly_index(start, end)
        frames = []
        for variable in variable_names:
            series = self._variable_series(variable, region)
            values = [self._lookup(series, ts) for ts in index]
            frames.append(
                pd.DataFrame(
                    {
                        EXOGENOUS_TIMESTAMP_COLUMN: index,
                        EXOGENOUS_REGION_COLUMN: region,
                        EXOGENOUS_VARIABLE_COLUMN: variable,
                        EXOGENOUS_VALUE_COLUMN: values,
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def _variable_series(self, variable: str, region: str) -> pd.Series:
        mask = (self.historical_df[EXOGENOUS_VARIABLE_COLUMN] == variable) & (
            self.historical_df[EXOGENOUS_REGION_COLUMN] == region
        )
        subset = self.historical_df[mask].sort_values(EXOGENOUS_TIMESTAMP_COLUMN)
        return subset.set_index(EXOGENOUS_TIMESTAMP_COLUMN)[EXOGENOUS_VALUE_COLUMN]

    def _lookup(self, series: pd.Series, timestamp: pd.Timestamp) -> float:
        if series.empty:
            return float("nan")

        if self.strategy == "hourly_climatology_mean":
            same_hour = series[series.index.hour == timestamp.hour]
            return float(same_hour.mean()) if not same_hour.empty else float(series.mean())

        if self.strategy == "same_hour_last_week":
            reference = timestamp - pd.Timedelta(days=7)
        elif self.strategy == "same_day_last_year":
            reference = timestamp - pd.DateOffset(years=1)
        else:
            raise ValueError(f"Unknown climatology strategy: {self.strategy}")

        position = series.index.get_indexer([reference], method="nearest")[0]
        return float(series.iloc[position])
