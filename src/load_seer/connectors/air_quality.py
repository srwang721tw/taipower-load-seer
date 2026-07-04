"""Air quality exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.data.synthetic.noise import add_forecast_noise, region_seed
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["pm2_5", "aqi"]


class AirQualityConnector(ExogenousConnector):
    """PM2.5 concentration and overall air quality index (AQI).

    A distinct upstream API family (e.g. Taiwan EPA/Moenv open data) from weather,
    despite both being atmospheric measurements.
    """

    category = ExogenousCategory.AIR_QUALITY

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_air_quality(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        ground_truth = exogenous_series.fabricate_air_quality(region, as_of, as_of + horizon)
        return add_forecast_noise(ground_truth, as_of, seed=region_seed(region, "air_quality_forecast"))
