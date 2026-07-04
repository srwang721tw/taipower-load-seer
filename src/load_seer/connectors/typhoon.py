"""Typhoon/disaster warning exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["typhoon_warning_level"]


class TyphoonConnector(ExogenousConnector):
    """Taiwan CWA-style typhoon warning level (0 = none, 1-3 = increasing severity).

    Structured, categorical/event-based warning data, not a numeric weather
    variable, so it is kept as its own connector rather than folded into
    :class:`~load_seer.connectors.weather.WeatherConnector`. Relevant to both
    generation targets (curtailment) and industrial consumption targets (shutdowns).
    """

    category = ExogenousCategory.TYPHOON

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_typhoon(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        # Real typhoon warnings are only issued a few days ahead; for this scaffold
        # we simply resample the same synthetic episode process over the forecast
        # window rather than modeling forecast-specific uncertainty.
        return exogenous_series.fabricate_typhoon(region, as_of, as_of + horizon)
