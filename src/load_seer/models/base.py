"""Common interface for forecast model adapters.

A :class:`ForecastModelAdapter` is what makes zero-shot foundation models
(Chronos-Bolt, TimesFM, Moirai-MoE) and trainable transformer baselines
(PatchTST, Informer) swappable via config: the pipeline only ever calls
``fit``/``predict``/``predict_quantiles``/``save``/``load``/``get_params``, never
a model-specific method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from load_seer.schemas.forecast import ForecastResult
from load_seer.utils.time_utils import DEFAULT_FREQ


def future_timestamps(y_context: pd.Series, horizon: int) -> list[str]:
    """Build ISO-8601 timestamps for the ``horizon`` steps following ``y_context``.

    Args:
        y_context: Historical target series, indexed by timestamp.
        horizon: Number of future steps to generate timestamps for.

    Returns:
        A list of ``horizon`` ISO-8601 timestamp strings.
    """
    freq = y_context.index.inferred_freq or DEFAULT_FREQ
    future_index = pd.date_range(
        start=y_context.index[-1], periods=horizon + 1, freq=freq, tz=y_context.index.tz
    )[1:]
    return [str(t) for t in future_index]


class ForecastModelAdapter(ABC):
    """Common contract implemented by every forecasting model in this project.

    Attributes:
        supports_exogenous: Whether this model consumes exogenous feature columns.
            Current zero-shot foundation models are largely univariate, so their
            adapters set this to ``False`` -- a real model limitation, not a bug.
        requires_training: Whether :meth:`fit` does real work. ``False`` for
            zero-shot foundation models (whose ``fit`` is a no-op), ``True`` for
            trainable models. The tuning pipeline skips hyperparameter search
            entirely when this is ``False``.
        tier: ``"cpu"`` or ``"gpu"``, indicating the expected compute tier.
    """

    supports_exogenous: bool = False
    requires_training: bool = True
    tier: str = "cpu"

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame | None,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """Fit the model on training data. A no-op for zero-shot models.

        Args:
            X_train: Training exogenous features, indexed by timestamp, or
                ``None`` if this model does not use exogenous features.
            y_train: Training target values, indexed by timestamp.
            X_val: Validation exogenous features, used by trainable models for
                early stopping.
            y_val: Validation target values, used by trainable models for early
                stopping.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Produce a point forecast ``horizon`` steps beyond ``y_context``.

        Args:
            X_context: Exogenous features aligned with ``y_context`` (the past),
                or ``None``.
            y_context: Historical target values providing model context.
            horizon: Number of future steps to forecast.
            target_id: Identifier of the target series being forecast.
            X_future: Known/forecasted exogenous features covering the forecast
                horizon, or ``None``. This is the channel through which the
                "future exogenous variables are unknown" problem is solved: at
                real inference time it is supplied by
                :class:`~load_seer.exogenous_provider.factory.CompositeProvider`
                (forecast-API/auxiliary-model/climatology backends), never by
                ground truth. Models that do not consume exogenous features
                (``supports_exogenous = False``) ignore it.

        Returns:
            A :class:`~load_seer.schemas.forecast.ForecastResult` with a point forecast.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_quantiles(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        quantiles: list[float],
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Produce a probabilistic forecast with the requested quantile levels.

        Args:
            X_context: Exogenous features aligned with ``y_context`` (the past),
                or ``None``.
            y_context: Historical target values providing model context.
            horizon: Number of future steps to forecast.
            target_id: Identifier of the target series being forecast.
            quantiles: Quantile levels to forecast, e.g. ``[0.1, 0.5, 0.9]``.
            X_future: Known/forecasted exogenous features covering the forecast
                horizon, or ``None``. See :meth:`predict`.

        Returns:
            A :class:`~load_seer.schemas.forecast.ForecastResult` with populated
            ``quantiles``.
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the model's fitted state and configuration to ``path``."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> ForecastModelAdapter:
        """Reconstruct a fitted adapter previously persisted with :meth:`save`."""
        raise NotImplementedError

    @abstractmethod
    def get_params(self) -> dict:
        """Return this adapter's hyperparameters, for logging and Optuna trials."""
        raise NotImplementedError
