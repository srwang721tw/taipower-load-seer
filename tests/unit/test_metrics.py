"""Forecasting metric correctness against hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from load_seer.metrics.forecasting_metrics import mape, mase, rmse, smape


def test_rmse_known_values():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(3.5355339059327378)


def test_mape_known_value():
    assert mape([100, 200], [110, 190]) == pytest.approx(7.5)


def test_mape_ignores_zero_actuals():
    assert mape([0, 100], [5, 110]) == pytest.approx(10.0)


def test_smape_known_value():
    assert smape([100], [110]) == pytest.approx(2 * 10 / 210 * 100)


def test_mase_naive_forecast_scores_close_to_one():
    period = 24
    rng = np.random.default_rng(0)
    y_train = np.tile(np.arange(period, dtype=float), 6) + rng.normal(0, 0.5, size=period * 6)
    y_true = y_train[-period:]
    naive_pred = y_train[-2 * period : -period]  # value from exactly one period back

    score = mase(y_true, naive_pred, y_train[:-period], seasonal_period=period)
    assert score == pytest.approx(1.0, rel=0.4)


def test_mase_requires_sufficient_history():
    with pytest.raises(ValueError, match="longer than seasonal_period"):
        mase([1], [1], [1, 2], seasonal_period=24)
