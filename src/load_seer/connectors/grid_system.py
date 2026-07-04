"""Grid-system operational signal exogenous connector."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.data.synthetic import exogenous_series
from load_seer.data.synthetic.noise import add_forecast_noise, region_seed
from load_seer.schemas.exogenous import ExogenousCategory

_VARIABLES = ["system_load", "reserve_margin"]


class GridSystemConnector(ExogenousConnector):
    """National system load and operating reserve margin.

    A distinct operational-data source (e.g. Taipower's system dashboard),
    plausibly relevant to nearly every target since it reflects overall grid
    stress independent of any single region or industry.
    """

    category = ExogenousCategory.GRID_SYSTEM

    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        return list(_VARIABLES)

    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        return exogenous_series.fabricate_grid_system(region, start, end)

    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        ground_truth = exogenous_series.fabricate_grid_system(region, as_of, as_of + horizon)
        return add_forecast_noise(
            ground_truth, as_of, seed=region_seed(region, "grid_system_forecast")
        )
