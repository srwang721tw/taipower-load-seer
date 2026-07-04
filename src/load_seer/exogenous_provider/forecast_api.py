"""Live-forecast-API exogenous provider backend, used at real inference time."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.schemas.exogenous import EXOGENOUS_TIMESTAMP_COLUMN, EXOGENOUS_VARIABLE_COLUMN


class ForecastAPIProvider(ExogenousProvider):
    """Wraps a connector's forecast product (e.g. a weather forecast, not observations).

    Used at live inference time for variables where a real forecast product
    exists upstream.

    Like every provider that wraps a single connector instance, the region is
    bound at construction time rather than taken from ``get()``'s ``region``
    argument -- see :class:`~load_seer.exogenous_provider.ground_truth.GroundTruthProvider`.
    """

    def __init__(self, connector: ExogenousConnector, region: str) -> None:
        """Initialize the provider.

        Args:
            connector: The connector to fetch forecast data from.
            region: The region this provider serves, matching the connector
                instance's configured region.
        """
        self.connector = connector
        self.region = region

    def get(
        self,
        variable_names: list[str],
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return forecasted values for ``[start, end]``, issued from ``as_of``.

        Raises:
            ValueError: If ``as_of`` is not provided, or ``region`` does not
                match the region this provider was constructed for.
        """
        if region != self.region:
            raise ValueError(
                f"ForecastAPIProvider is bound to region '{self.region}', got '{region}'"
            )
        if as_of is None:
            raise ValueError("ForecastAPIProvider.get requires 'as_of' to compute the horizon")
        horizon = end - as_of
        df = self.connector.fetch_forecast(region, as_of, horizon)
        mask = (
            df[EXOGENOUS_VARIABLE_COLUMN].isin(variable_names)
            & (df[EXOGENOUS_TIMESTAMP_COLUMN] >= start)
            & (df[EXOGENOUS_TIMESTAMP_COLUMN] <= end)
        )
        return df[mask].reset_index(drop=True)
