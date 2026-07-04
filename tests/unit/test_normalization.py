"""TargetScaler and ExogenousNormalizer correctness, including fit-on-train-only behavior."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from load_seer.features.normalization import ExogenousNormalizer, TargetScaler
from load_seer.schemas.config import ExogenousSelectionConfig


def test_target_scaler_round_trip():
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    scaler = TargetScaler().fit(y)
    restored = scaler.inverse_transform(scaler.transform(y))
    assert np.allclose(restored, y)


def test_target_scaler_requires_fit_before_use():
    scaler = TargetScaler()
    with pytest.raises(RuntimeError):
        scaler.transform(pd.Series([1.0]))


def test_target_scaler_serialization_round_trip():
    y = pd.Series([1.0, 2.0, 3.0])
    scaler = TargetScaler().fit(y)
    restored = TargetScaler.from_dict(scaler.to_dict())
    assert restored.mean_ == scaler.mean_
    assert restored.std_ == scaler.std_


def test_exogenous_normalizer_fits_only_on_supplied_training_data():
    train = pd.DataFrame({"temperature": [10.0, 20.0, 30.0]})
    future_with_outlier = pd.DataFrame({"temperature": [10.0, 20.0, 30.0, 1000.0]})

    selections = [
        ExogenousSelectionConfig(
            instance_ref="x.yaml", variables=["temperature"], weight=1.0, normalization="zscore"
        )
    ]
    normalizer = ExogenousNormalizer().fit(train, selections)
    transformed = normalizer.transform(future_with_outlier, selections)

    train_mean, train_std = train["temperature"].mean(), train["temperature"].std()
    assert transformed["temperature"].iloc[0] == pytest.approx((10.0 - train_mean) / train_std)


def test_exogenous_normalizer_applies_weight():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    selections = [
        ExogenousSelectionConfig(instance_ref="x.yaml", variables=["x"], weight=2.0, normalization="none")
    ]
    normalizer = ExogenousNormalizer().fit(train, selections)
    out = normalizer.transform(train, selections)
    assert np.allclose(out["x"].to_numpy(), train["x"].to_numpy() * 2.0)


def test_exogenous_normalizer_serialization_round_trip():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    selections = [
        ExogenousSelectionConfig(instance_ref="x.yaml", variables=["x"], weight=1.0, normalization="zscore")
    ]
    normalizer = ExogenousNormalizer().fit(train, selections)
    restored = ExogenousNormalizer.from_dict(normalizer.to_dict())
    pd.testing.assert_frame_equal(
        normalizer.transform(train, selections), restored.transform(train, selections)
    )
