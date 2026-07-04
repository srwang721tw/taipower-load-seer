"""Salesforce Moirai-MoE zero-shot foundation model adapter (GPU tier)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from load_seer.models.base import ForecastModelAdapter, future_timestamps
from load_seer.schemas.forecast import ForecastResult


class MoiraiMoEAdapter(ForecastModelAdapter):
    """Salesforce Moirai-MoE: a zero-shot, mixture-of-experts time-series foundation model.

    Requires the ``gpu`` extra (``uv sync --extra gpu``) to actually run;
    importing/registering this class does not. Treated as univariate
    (``supports_exogenous = False``) like the other zero-shot foundation models
    in this scaffold -- a real limitation of the current model, not a bug.

    Note:
        The ``uni2ts`` package's API moves quickly; verify the module/class names
        against the installed version before relying on this in production.
    """

    requires_training = False
    supports_exogenous = False
    tier = "gpu"

    def __init__(
        self, checkpoint: str = "Salesforce/moirai-moe-1.0-R-small", context_length: int = 200
    ) -> None:
        """Initialize the adapter.

        Args:
            checkpoint: HuggingFace Hub repo ID of the Moirai-MoE checkpoint.
            context_length: Number of past steps provided as model input context.
        """
        self.checkpoint = checkpoint
        self.context_length = context_length
        self._model = None

    def _load_model(self, horizon: int):
        try:
            from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
        except ImportError as exc:
            raise ImportError(
                "MoiraiMoEAdapter requires the 'gpu' extra: `uv sync --extra gpu`"
            ) from exc

        module = MoiraiMoEModule.from_pretrained(self.checkpoint)
        return MoiraiMoEForecast(
            module=module,
            prediction_length=horizon,
            context_length=self.context_length,
            patch_size="auto",
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )

    def fit(
        self,
        X_train: pd.DataFrame | None,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """No-op: Moirai-MoE is a pretrained zero-shot model."""

    def predict(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Forecast via the pretrained Moirai-MoE model, using the median as the point forecast.

        ``X_context``/``X_future`` are ignored (univariate).
        """
        result = self.predict_quantiles(X_context, y_context, horizon, target_id, [0.5], X_future=X_future)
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
        """Forecast quantiles by sampling the pretrained model. ``X_context``/``X_future`` are ignored."""
        import numpy as np
        import torch

        forecaster = self._load_model(horizon)
        context = torch.tensor(y_context.to_numpy(), dtype=torch.float32).reshape(1, -1, 1)
        samples = forecaster(past_target=context).detach().numpy()  # (num_samples, horizon)

        quantile_dict = {
            q: np.quantile(samples, q, axis=0).flatten()[:horizon].tolist() for q in quantiles
        }
        point_forecast = np.mean(samples, axis=0).flatten()[:horizon].tolist()

        return ForecastResult(
            target_id=target_id,
            model_name="moirai_moe",
            timestamps=future_timestamps(y_context, horizon),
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
    def load(cls, path: Path) -> MoiraiMoEAdapter:
        """Reconstruct the adapter from its persisted configuration."""
        with (Path(path) / "params.json").open("r", encoding="utf-8") as f:
            params = json.load(f)
        return cls(**params)

    def get_params(self) -> dict:
        """Return this adapter's configuration."""
        return {"checkpoint": self.checkpoint, "context_length": self.context_length}
