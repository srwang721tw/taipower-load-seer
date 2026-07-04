"""Every registered connector satisfies the ExogenousConnector interface."""

from __future__ import annotations

import pandas as pd
import pytest

from load_seer.connectors.base import ExogenousConnector
from load_seer.connectors.registry import CONNECTOR_REGISTRY, get_connector

_REQUIRED_COLUMNS = {"timestamp", "region", "variable", "value"}


@pytest.mark.parametrize("name", sorted(CONNECTOR_REGISTRY))
def test_connector_satisfies_interface(name):
    connector = get_connector(name)
    assert isinstance(connector, ExogenousConnector)

    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-01-03", tz="Asia/Taipei")

    historical = connector.fetch_historical("Tainan", start, end)
    assert _REQUIRED_COLUMNS.issubset(historical.columns)
    assert set(historical["variable"].unique()) == set(connector.variable_names())

    forecast = connector.fetch_forecast("Tainan", end, pd.Timedelta(hours=24))
    assert _REQUIRED_COLUMNS.issubset(forecast.columns)


@pytest.mark.parametrize("name", sorted(CONNECTOR_REGISTRY))
def test_connector_live_backend_is_stubbed(name):
    connector = get_connector(name, backend="live")
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-01-03", tz="Asia/Taipei")
    with pytest.raises(NotImplementedError):
        connector.fetch_historical("Tainan", start, end)
