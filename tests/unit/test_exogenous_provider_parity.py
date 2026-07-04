"""Every ExogenousProvider backend returns the same frame shape/contract."""

from __future__ import annotations

import pandas as pd
import pytest

from load_seer.connectors.registry import get_connector
from load_seer.exogenous_provider.auxiliary_model import AuxiliaryModelProvider
from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.exogenous_provider.climatology import ClimatologyProvider
from load_seer.exogenous_provider.forecast_api import ForecastAPIProvider
from load_seer.exogenous_provider.ground_truth import GroundTruthProvider

_REQUIRED_COLUMNS = {"timestamp", "region", "variable", "value"}


def test_ground_truth_provider_shape():
    connector = get_connector("weather")
    provider = GroundTruthProvider(connector, region="Tainan")
    assert isinstance(provider, ExogenousProvider)

    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-01-05", tz="Asia/Taipei")
    df = provider.get(["temperature"], "Tainan", start, end)
    assert _REQUIRED_COLUMNS.issubset(df.columns)


def test_ground_truth_provider_rejects_mismatched_region():
    connector = get_connector("weather")
    provider = GroundTruthProvider(connector, region="Tainan")
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-01-05", tz="Asia/Taipei")
    with pytest.raises(ValueError, match="bound to region"):
        provider.get(["temperature"], "Kaohsiung", start, end)


def test_forecast_api_provider_shape():
    connector = get_connector("weather")
    provider = ForecastAPIProvider(connector, region="Tainan")
    as_of = pd.Timestamp("2024-01-05", tz="Asia/Taipei")
    df = provider.get(["temperature"], "Tainan", as_of, as_of + pd.Timedelta(hours=24), as_of=as_of)
    assert _REQUIRED_COLUMNS.issubset(df.columns)


def test_forecast_api_provider_requires_as_of():
    connector = get_connector("weather")
    provider = ForecastAPIProvider(connector, region="Tainan")
    as_of = pd.Timestamp("2024-01-05", tz="Asia/Taipei")
    with pytest.raises(ValueError, match="requires 'as_of'"):
        provider.get(["temperature"], "Tainan", as_of, as_of + pd.Timedelta(hours=24))


def test_climatology_provider_shape():
    connector = get_connector("weather")
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-01-10", tz="Asia/Taipei")
    historical = connector.fetch_historical("Tainan", start, end)

    provider = ClimatologyProvider(historical)
    df = provider.get(["temperature"], "Tainan", end, end + pd.Timedelta(hours=24))
    assert _REQUIRED_COLUMNS.issubset(df.columns)
    assert not df["value"].isna().any()


def test_auxiliary_model_provider_shape():
    connector = get_connector("weather")
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-03-01", tz="Asia/Taipei")
    historical = connector.fetch_historical("Tainan", start, end)
    temperature_only = historical[historical["variable"] == "temperature"]

    provider = AuxiliaryModelProvider(seasonal_periods=24)
    provider.fit(temperature_only, region="Tainan")
    df = provider.get(["temperature"], "Tainan", end, end + pd.Timedelta(hours=24))
    assert _REQUIRED_COLUMNS.issubset(df.columns)
    assert not df["value"].isna().any()
