"""Schemas describing model outputs and evaluation results."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ForecastResult(BaseModel):
    """A single model forecast over a horizon.

    Attributes:
        target_id: Identifier of the target series this forecast is for.
        model_name: Name of the model adapter that produced this forecast.
        timestamps: ISO-8601 timestamps for each forecasted step.
        point_forecast: Point (mean/median) forecast values, one per timestamp.
        quantiles: Optional mapping of quantile level (e.g. 0.1, 0.9) to forecast
            values, one array per quantile, same length as ``timestamps``.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    target_id: str
    model_name: str
    timestamps: list[str]
    point_forecast: list[float]
    quantiles: dict[float, list[float]] | None = None


class EvaluationResult(BaseModel):
    """Test-set evaluation metrics for a single experiment run.

    Attributes:
        target_id: Identifier of the evaluated target series.
        model_name: Name of the evaluated model adapter.
        mase: Mean Absolute Scaled Error (primary metric; scale-free, robust to zeros).
        rmse: Root Mean Squared Error.
        mape: Mean Absolute Percentage Error (unstable near zero actuals; secondary).
        smape: Symmetric Mean Absolute Percentage Error (secondary).
    """

    model_config = ConfigDict(frozen=True)

    target_id: str
    model_name: str
    mase: float
    rmse: float
    mape: float
    smape: float
