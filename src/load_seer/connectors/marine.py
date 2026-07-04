"""Marine/ocean conditions exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.data.synthetic.noise import add_forecast_noise, region_seed
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["wave_height", "sea_surface_temp"]


class MarineConnector(ExogenousConnector):
    """Wave height and sea surface temperature, relevant to offshore wind targets.

    Kept separate from :class:`~load_seer.connectors.weather.WeatherConnector`
    because it is a distinct upstream data source (marine buoy/wave products)
    relevant mainly to coastal regions with offshore generation, e.g. Changhua.
    """

    category = ExogenousCategory.MARINE

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_marine(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        ground_truth = exogenous_series.fabricate_marine(region, as_of, as_of + horizon)
        return add_forecast_noise(ground_truth, as_of, seed=region_seed(region, "marine_forecast"))
