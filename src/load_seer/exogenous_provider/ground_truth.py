"""Ground-truth exogenous provider backend, used in backtest/train/val/test."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.schemas.exogenous import EXOGENOUS_VARIABLE_COLUMN


class GroundTruthProvider(ExogenousProvider):
    """Wraps a connector's historical observations. ``as_of`` is ignored.

    This is the only backend that should ever be used for training, validation,
    test evaluation, or backtesting -- it has access to true historical values that
    would not be available at real inference time.

    Like every provider that wraps a single connector instance, the region is
    bound at construction time (matching the connector instance's configured
    region) rather than taken from ``get()``'s ``region`` argument -- a
    connector instance such as ``weather_tainan`` is only ever meant to serve
    Tainan, so ``get()`` validates the caller's region matches instead of
    silently fetching data for whatever region is asked for.
    """

    def __init__(self, connector: ExogenousConnector, region: str) -> None:
        """Initialize the provider.

        Args:
            connector: The connector to fetch historical observations from.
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
        """Return observed historical values, filtered to ``variable_names``.

        Raises:
            ValueError: If ``region`` does not match the region this provider
                was constructed for.
        """
        if region != self.region:
            raise ValueError(
                f"GroundTruthProvider is bound to region '{self.region}', got '{region}'"
            )
        df = self.connector.fetch_historical(region, start, end)
        return df[df[EXOGENOUS_VARIABLE_COLUMN].isin(variable_names)].reset_index(drop=True)
