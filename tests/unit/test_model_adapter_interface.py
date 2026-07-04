"""Every registered model adapter satisfies the ForecastModelAdapter interface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from load_seer.models.base import ForecastModelAdapter
from load_seer.models.registry import MODEL_REGISTRY, get_model_adapter


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_adapter_class_satisfies_interface(name):
    adapter_cls = MODEL_REGISTRY[name]
    assert issubclass(adapter_cls, ForecastModelAdapter)
    assert adapter_cls.requires_training in (True, False)
    assert adapter_cls.supports_exogenous in (True, False)
    assert adapter_cls.tier in ("cpu", "gpu")


def test_chronos_bolt_full_cycle():
    """The one CPU-tier adapter this scaffold can exercise end-to-end without extra deps."""
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="Asia/Taipei")
    y = pd.Series(100 + 10 * np.sin(np.arange(200) / 24 * 2 * np.pi), index=idx)

    adapter = get_model_adapter("chronos_bolt")
    adapter.fit(None, y)

    result = adapter.predict(None, y, horizon=12, target_id="t1")
    assert len(result.point_forecast) == 12
    assert len(result.timestamps) == 12

    result_quantiles = adapter.predict_quantiles(
        None, y, horizon=12, target_id="t1", quantiles=[0.1, 0.5, 0.9]
    )
    assert set(result_quantiles.quantiles) == {0.1, 0.5, 0.9}


def test_chronos_bolt_save_load_round_trip(tmp_path):
    adapter = get_model_adapter("chronos_bolt", model_name="amazon/chronos-bolt-tiny")
    adapter.save(tmp_path / "model")
    restored = type(adapter).load(tmp_path / "model")
    assert restored.get_params() == adapter.get_params()
