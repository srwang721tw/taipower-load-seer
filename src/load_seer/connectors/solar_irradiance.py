"""Solar irradiance/satellite exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.data.synthetic.noise import add_forecast_noise, region_seed
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["ghi"]


class SolarIrradianceConnector(ExogenousConnector):
    """Global horizontal irradiance (GHI), the dominant driver of solar PV targets.

    Kept separate from :class:`~load_seer.connectors.weather.WeatherConnector`
    because it is typically sourced from a different provider (satellite-derived
    irradiance products) at a different resolution, and is only relevant to solar
    generation targets -- folding it into the general weather connector would give
    that class two unrelated responsibilities.
    """

    category = ExogenousCategory.SOLAR_IRRADIANCE

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_solar_irradiance(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        ground_truth = exogenous_series.fabricate_solar_irradiance(region, as_of, as_of + horizon)
        return add_forecast_noise(
            ground_truth, as_of, seed=region_seed(region, "solar_irradiance_forecast")
        )
