"""Google TimesFM zero-shot foundation model adapter (GPU tier)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from load_seer.models.base import ForecastModelAdapter, future_timestamps
from load_seer.schemas.forecast import ForecastResult


class TimesFMAdapter(ForecastModelAdapter):
    """Google TimesFM 2.0: a zero-shot time-series foundation model.

    Requires the ``gpu`` extra (``uv sync --extra gpu``) to actually run;
    importing/registering this class does not. Treated as univariate
    (``supports_exogenous = False``) like the other zero-shot foundation models
    in this scaffold -- a real limitation of the current model, not a bug.

    Note:
        The ``timesfm`` package's API moves quickly; verify the checkpoint name
        and hparams/checkpoint class signatures against the installed version
        before relying on this in production.
    """

    requires_training = False
    supports_exogenous = False
    tier = "gpu"

    def __init__(
        self, checkpoint: str = "google/timesfm-2.0-500m-pytorch", horizon: int = 24
    ) -> None:
        """Initialize the adapter.

        Args:
            checkpoint: HuggingFace Hub repo ID of the TimesFM checkpoint.
            horizon: Default forecast horizon the underlying model is configured for.
        """
        self.checkpoint = checkpoint
        self.horizon = horizon
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                import timesfm
            except ImportError as exc:
                raise ImportError(
                    "TimesFMAdapter requires the 'gpu' extra: `uv sync --extra gpu`"
                ) from exc

            self._model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(backend="gpu", horizon_len=self.horizon),
                checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=self.checkpoint),
            )
        return self._model

    def fit(
        self,
        X_train: pd.DataFrame | None,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> None:
        """No-op: TimesFM is a pretrained zero-shot model."""

    def predict(
        self,
        X_context: pd.DataFrame | None,
        y_context: pd.Series,
        horizon: int,
        target_id: str,
        X_future: pd.DataFrame | None = None,
    ) -> ForecastResult:
        """Forecast via the pretrained TimesFM model. ``X_context``/``X_future`` are ignored (univariate)."""
        model = self._load_model()
        point_forecast, _ = model.forecast([y_context.to_numpy()], freq=[0])
        return ForecastResult(
            target_id=target_id,
            model_name="timesfm",
            timestamps=future_timestamps(y_context, horizon),
            point_forecast=list(point_forecast[0][:horizon]),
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

        TimesFM's point-forecast API is used here without a native quantile
        head; quantiles fall back to repeating the point forecast.
        """
        result = self.predict(X_context, y_context, horizon, target_id, X_future=X_future)
        return result.model_copy(update={"quantiles": {q: result.point_forecast for q in quantiles}})

    def save(self, path: Path) -> None:
        """Persist the adapter's configuration (no fitted state to save)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "params.json").open("w", encoding="utf-8") as f:
            json.dump(self.get_params(), f)

    @classmethod
    def load(cls, path: Path) -> TimesFMAdapter:
        """Reconstruct the adapter from its persisted configuration."""
        with (Path(path) / "params.json").open("r", encoding="utf-8") as f:
            params = json.load(f)
        return cls(**params)

    def get_params(self) -> dict:
        """Return this adapter's configuration."""
        return {"checkpoint": self.checkpoint, "horizon": self.horizon}
