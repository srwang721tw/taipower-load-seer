"""Forecasting evaluation metrics.

MASE is the primary metric used for hyperparameter tuning and cross-target model
comparison: unlike MAPE/RMSE it is scale-free and robust to zero actuals (a real
risk for, e.g., nighttime solar generation), which matters because this project
compares differently-scaled targets (MW generation vs. MWh consumption).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def rmse(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Root Mean Squared Error. Scale-dependent; penalizes large errors."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Mean Absolute Percentage Error, as a percentage.

    Undefined/unstable near-zero actuals; reported as a secondary metric only.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Symmetric Mean Absolute Percentage Error, as a percentage."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / denominator[mask]) * 100)


def mase(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike, y_train: npt.ArrayLike, seasonal_period: int = 24
) -> float:
    """Mean Absolute Scaled Error against a seasonal-naive baseline fit on ``y_train``.

    Args:
        y_true: True future values.
        y_pred: Forecast values.
        y_train: Training-split target series, used only to compute the naive
            baseline's scale denominator.
        seasonal_period: The naive baseline's lag, e.g. 24 for daily seasonality
            on hourly data.

    Returns:
        MASE. A value of 1.0 means the forecast is exactly as accurate as the
        seasonal-naive baseline; below 1.0 is better.

    Raises:
        ValueError: If ``y_train`` is not longer than ``seasonal_period``.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= seasonal_period:
        raise ValueError("y_train must be longer than seasonal_period to compute MASE")

    naive_errors = np.abs(y_train[seasonal_period:] - y_train[:-seasonal_period])
    scale = np.mean(naive_errors)
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)
