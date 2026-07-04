"""Backtest and inference modes must produce identical feature schema.

This is the direct test of the project's central train/serve parity guarantee:
:class:`~load_seer.features.pipeline.FeatureEngineeringPipeline` never branches
on ``mode`` -- only the ``exogenous_source`` instance passed in differs.
"""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.registry import get_connector
from load_seer.exogenous_provider.climatology import ClimatologyProvider
from load_seer.exogenous_provider.factory import CompositeProvider
from load_seer.exogenous_provider.ground_truth import GroundTruthProvider
from load_seer.features.pipeline import FeatureEngineeringPipeline
from load_seer.schemas.config import ExogenousSelectionConfig


def test_backtest_and_inference_modes_produce_same_schema():
    weather = get_connector("weather")
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    train_end = pd.Timestamp("2024-02-01", tz="Asia/Taipei")
    test_end = pd.Timestamp("2024-02-05", tz="Asia/Taipei")

    selections = [
        ExogenousSelectionConfig(
            instance_ref="exogenous/weather_tainan.yaml",
            variables=["temperature", "wind_speed"],
            weight=1.0,
            normalization="zscore",
        )
    ]

    pipeline = FeatureEngineeringPipeline(selections)
    ground_truth = GroundTruthProvider(weather, region="Tainan")
    pipeline.fit_normalizer(ground_truth, "Tainan", start, train_end)

    backtest_features = pipeline.build_features(
        "Tainan", train_end, test_end, mode="backtest", exogenous_source=ground_truth
    )

    historical = weather.fetch_historical("Tainan", start, train_end)
    composite = CompositeProvider(
        {
            "temperature": ClimatologyProvider(historical[historical["variable"] == "temperature"]),
            "wind_speed": ClimatologyProvider(historical[historical["variable"] == "wind_speed"]),
        }
    )
    inference_features = pipeline.build_features(
        "Tainan", train_end, test_end, mode="inference", exogenous_source=composite, as_of=train_end
    )

    assert list(backtest_features.columns) == list(inference_features.columns)
    assert backtest_features.shape == inference_features.shape
    assert list(backtest_features.dtypes) == list(inference_features.dtypes)
