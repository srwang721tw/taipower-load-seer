"""Base interface for exogenous data source connectors.

Every connector, regardless of category, returns data in the same long-format
frame: columns ``timestamp``, ``region``, ``variable``, ``value`` (see
``load_seer.schemas.exogenous``). This is what lets
:class:`~load_seer.exogenous_provider.base.ExogenousProvider` backends and the
feature pipeline treat every category uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NoReturn

import pandas as pd

from load_seer.schemas.exogenous import ExogenousCategory


class ExogenousConnector(ABC):
    """Fetches historical and forecast values for one exogenous category.

    Subclasses implement the synthetic backend (``_fetch_historical_synthetic``,
    ``_fetch_forecast_synthetic``) and ``variable_names``. A live backend calling a
    real upstream API is optional; the default ``_fetch_historical_live`` /
    ``_fetch_forecast_live`` raise ``NotImplementedError`` so a connector is fully
    usable (and testable) with no credentials until a live backend is wired up.

    ``fetch_historical`` backs backtest/training via
    :class:`~load_seer.exogenous_provider.ground_truth.GroundTruthProvider` and the
    training data for
    :class:`~load_seer.exogenous_provider.auxiliary_model.AuxiliaryModelProvider`.
    ``fetch_forecast`` backs live inference via
    :class:`~load_seer.exogenous_provider.forecast_api.ForecastAPIProvider`. These
    are separate methods because a real connector's historical-observation API and
    forecast-product API are different upstream endpoints, even though both
    produce the same variable taxonomy.

    Attributes:
        category: The exogenous category this connector belongs to.
        backend: ``"synthetic"`` (default) or ``"live"``.
    """

    category: ExogenousCategory

    def __init__(self, backend: str = "synthetic") -> None:
        """Initialize the connector.

        Args:
            backend: ``"synthetic"`` to fabricate demo data, or ``"live"`` to call
                a real upstream API (not implemented in this scaffold).
        """
        self.backend = backend

    def fetch_historical(self, region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Fetch observed historical values for ``region`` over ``[start, end]``.

        Args:
            region: Region to fetch data for.
            start: First timestamp (inclusive).
            end: Last timestamp (inclusive).

        Returns:
            Long-format frame with columns ``timestamp``, ``region``, ``variable``, ``value``.
        """
        if self.backend == "synthetic":
            return self._fetch_historical_synthetic(region, start, end)
        return self._fetch_historical_live(region, start, end)

    def fetch_forecast(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        """Fetch forecasted future values for ``region`` over ``(as_of, as_of + horizon]``.

        Args:
            region: Region to fetch data for.
            as_of: Timestamp the forecast is issued from.
            horizon: How far ahead to forecast.

        Returns:
            Long-format frame with columns ``timestamp``, ``region``, ``variable``, ``value``.
        """
        if self.backend == "synthetic":
            return self._fetch_forecast_synthetic(region, as_of, horizon)
        return self._fetch_forecast_live(region, as_of, horizon)

    @abstractmethod
    def variable_names(self) -> list[str]:
        """Return the list of variable names this connector produces."""
        raise NotImplementedError

    @abstractmethod
    def _fetch_historical_synthetic(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """Synthetic-backend implementation of :meth:`fetch_historical`."""
        raise NotImplementedError

    @abstractmethod
    def _fetch_forecast_synthetic(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        """Synthetic-backend implementation of :meth:`fetch_forecast`."""
        raise NotImplementedError

    def _fetch_historical_live(
        self, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """Live-backend implementation of :meth:`fetch_historical`. Stubbed by default."""
        self._raise_live_not_implemented("historical")

    def _fetch_forecast_live(
        self, region: str, as_of: pd.Timestamp, horizon: pd.Timedelta
    ) -> pd.DataFrame:
        """Live-backend implementation of :meth:`fetch_forecast`. Stubbed by default."""
        self._raise_live_not_implemented("forecast")

    def _raise_live_not_implemented(self, kind: str) -> NoReturn:
        """Raise a consistent error for an unwired live-backend method.

        Args:
            kind: Either ``"historical"`` or ``"forecast"``.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            f"Live {kind} backend for '{self.category.value}' is not implemented in this "
            "scaffold. Wire it up by overriding "
            f"_fetch_{kind}_live with a real API call once credentials are available."
        )
