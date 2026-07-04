"""Shared adapter implementation wrapping a single `neuralforecast` model class.

:class:`PatchTSTAdapter` and :class:`InformerAdapter` both wrap a trainable
`neuralforecast` transformer behind the same fit/predict/save/load logic; only the
underlying model class differs, so that logic lives here once (DRY) and each
adapter module just names its model class.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from load_seer.models.base import ForecastModelAdapter, future_timestamps
from load_seer.schemas.forecast import ForecastResult

_UNIQUE_ID = "series"
_GPU_EXTRA_HINT = "requires the 'gpu' extra: `uv sync --extra gpu`"


class NeuralForecastAdapterBase(ForecastModelAdapter):
    """Base adapter wrapping one `neuralforecast` model behind a common interface.

    Attributes:
        model_class_name: Name of the class under ``neuralforecast.models`` to
            wrap, e.g. ``"PatchTST"``. Set by subclasses.
    """

    requires_training = True
    supports_exogenous = True
    tier = "gpu"
    model_class_name: ClassVar[str]

    def __init__(self, horizon: int, input_size: int, max_steps: int = 50, **model_kwargs) -> None:
        """Initialize the adapter.

        Args:
            horizon: Number of future steps the underlying model is configured to forecast.
            input_size: Number of past steps provided as model input context.
            max_steps: Maximum training steps/epochs.
            **model_kwargs: Extra hyperparameters passed to the underlying model
                constructor (e.g. Optuna-suggested trial parameters).
        """
        self.horizon = horizon
        self.input_size = input_size
        self.max_steps = max_steps
        self.model_kwargs = model_kwargs
        self._nf: Any = None

    def _build_forecaster(self) -> Any:
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast import models as nf_models
        except ImportError as exc:
            raise ImportError(f"{self.model_class_name}Adapter {_GPU_EXTRA_HINT}") from exc

        model_cls = getattr(nf_models, self.model_class_name)
        model = model_cls(
            h=self.horizon, input_size=self.input_size, max_steps=self.max_steps, **self.model_kwargs
        )
        return NeuralForecast(models=[model], freq="h")

    def _to_nf_frame(self, y: pd.Series, X: pd.DataFrame | None = None) -> pd.DataFrame:
        frame = pd.DataFrame({"unique_id": _UNIQUE_ID, "ds": y.index, "y": y.to_numpy()})
        if X is not None and not X.empty:
            for column in X.columns:
                frame[column] = X[column].to_numpy()
        return frame

    def fit(
        self,
        X_train: pd.DataFrame | None,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """Fit the underlying `neuralforecast` model on the training series."""
        self._nf = self._build_forecaster()
        self._nf.fit(df=self._to_nf_frame(y_train, X_train))

    def predict(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Forecast using the fitted underlying model.

        ``X_future``, when supplied, is passed to `neuralforecast` as
        ``futr_df`` -- the channel through which known/forecasted future
        exogenous variables (e.g. a weather forecast, not ground truth) reach a
        model that actually consumes them.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._nf is None:
            raise RuntimeError(f"{self.model_class_name}Adapter must be fit before predict")

        futr_df = self._to_nf_frame(
            pd.Series(range(len(X_future)), index=X_future.index), X_future
        ).drop(columns=["y"]) if X_future is not None and not X_future.empty else None

        forecast_df = self._nf.predict(df=self._to_nf_frame(y_context, X_context), futr_df=futr_df)
        return ForecastResult(
            target_id=target_id,
            model_name=self.model_class_name.lower(),
            timestamps=future_timestamps(y_context, horizon),
            point_forecast=forecast_df[self.model_class_name].tolist(),
        )

    def predict_quantiles(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        quantiles: list[float],
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Forecast quantiles.

        This scaffold does not configure a distributional loss for the underlying
        model, so quantiles fall back to repeating the point forecast; wire up a
        quantile/distributional loss (e.g. neuralforecast's ``MQLoss``) for real
        probabilistic forecasts.
        """
        result = self.predict(X_context, y_context, horizon, target_id, X_future=X_future)
        return result.model_copy(update={"quantiles": {q: result.point_forecast for q in quantiles}})

    def save(self, path: Path) -> None:
        """Persist the fitted `neuralforecast` model and adapter configuration."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self._nf is not None:
            self._nf.save(path=str(path / "nf_model"), overwrite=True)
        with (path / "params.json").open("w", encoding="utf-8") as f:
            json.dump(self.get_params(), f)

    @classmethod
    def load(cls, path: Path) -> NeuralForecastAdapterBase:
        """Reconstruct a fitted adapter previously persisted with :meth:`save`."""
        path = Path(path)
        with (path / "params.json").open("r", encoding="utf-8") as f:
            params = json.load(f)
        adapter = cls(**params)

        nf_path = path / "nf_model"
        if nf_path.exists():
            from neuralforecast import NeuralForecast

            adapter._nf = NeuralForecast.load(path=str(nf_path))
        return adapter

    def get_params(self) -> dict:
        """Return this adapter's hyperparameters."""
        return {
            "horizon": self.horizon,
            "input_size": self.input_size,
            "max_steps": self.max_steps,
            **self.model_kwargs,
        }
