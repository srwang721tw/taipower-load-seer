"""Calendar/holiday exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["is_weekend", "is_holiday"]


class CalendarConnector(ExogenousConnector):
    """Weekend and Taiwan public-holiday flags.

    Unlike every other category, calendar data is fully deterministic and known
    arbitrarily far in advance, so its forecast is an exact passthrough of the same
    deterministic computation used for historical data -- there is no forecast
    uncertainty to model.
    """

    category = ExogenousCategory.CALENDAR

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_calendar(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_calendar(region, as_of, as_of + horizon)
