"""Amazon Chronos-Bolt zero-shot foundation model adapter (CPU tier)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from load_seer.models.base import ForecastModelAdapter, future_timestamps
from load_seer.schemas.forecast import ForecastResult

_DEFAULT_QUANTILES = [0.1, 0.5, 0.9]


class ChronosBoltAdapter(ForecastModelAdapter):
    """Amazon Chronos-Bolt: a fast, zero-shot time-series foundation model.

    Runs on CPU, requires no training (``requires_training = False``), and is
    currently univariate (``supports_exogenous = False``) -- exogenous features
    computed by the feature pipeline are simply not consumed by this model, which
    is a real limitation of the current model family rather than an oversight.
    The pretrained pipeline is loaded lazily on first use so that simply
    instantiating this adapter (e.g. for interface-conformance tests) does not
    require a network call.
    """

    requires_training = False
    supports_exogenous = False
    tier = "cpu"

    def __init__(self, model_name: str = "amazon/chronos-bolt-tiny", device: str = "cpu") -> None:
        """Initialize the adapter.

        Args:
            model_name: HuggingFace Hub repo ID of the Chronos-Bolt checkpoint.
            device: Torch device to run inference on.
        """
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_name, device_map=self.device
            )
        return self._pipeline

    def fit(
        self,
        X_train: pd.DataFrame | None,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """No-op: Chronos-Bolt is a pretrained zero-shot model."""

    def predict(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Return the median forecast as the point forecast. ``X_context``/``X_future`` are ignored."""
        result = self.predict_quantiles(
            X_context, y_context, horizon, target_id, [0.5], X_future=X_future
        )
        return result.model_copy(update={"quantiles": None})

    def predict_quantiles(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        quantiles: list[float],
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Forecast quantiles via the pretrained pipeline. ``X_context``/``X_future`` are ignored."""
        import torch

        pipeline = self._load_pipeline()
        context = torch.tensor(y_context.to_numpy(), dtype=torch.float32)
        quantile_values, mean = pipeline.predict_quantiles(
            context, prediction_length=horizon, quantile_levels=sorted(quantiles)
        )

        timestamps = future_timestamps(y_context, horizon)
        point_forecast = mean[0].tolist()
        quantile_dict = {
            q: quantile_values[0, :, i].tolist() for i, q in enumerate(sorted(quantiles))
        }
        return ForecastResult(
            target_id=target_id,
            model_name="chronos_bolt",
            timestamps=timestamps,
            point_forecast=point_forecast,
            quantiles=quantile_dict,
        )

    def save(self, path: Path) -> None:
        """Persist the adapter's configuration (no fitted state to save)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "params.json").open("w", encoding="utf-8") as f:
            json.dump(self.get_params(), f)

    @classmethod
    def load(cls, path: Path) -> ChronosBoltAdapter:
        """Reconstruct the adapter from its persisted configuration."""
        with (Path(path) / "params.json").open("r", encoding="utf-8") as f:
            params = json.load(f)
        return cls(**params)

    def get_params(self) -> dict:
        """Return this adapter's configuration."""
        return {"model_name": self.model_name, "device": self.device}
