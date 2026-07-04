"""Test-set evaluation pipeline stage.

:func:`evaluate_forecast` is the canonical scoring implementation shared by
:mod:`load_seer.pipeline.train` (scoring immediately after fitting) and
:func:`run_evaluation` (re-scoring a persisted run later, e.g. via the
``load-seer evaluate`` CLI command), so the metric computation only lives once.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from load_seer.features.normalization import ExogenousNormalizer, TargetScaler
from load_seer.features.pipeline import FeatureEngineeringPipeline
from load_seer.metrics.forecasting_metrics import mape, mase, rmse, smape
from load_seer.models.base import ForecastModelAdapter
from load_seer.models.registry import MODEL_REGISTRY
from load_seer.pipeline._shared import build_ground_truth_provider, load_history, target_to_series
from load_seer.pipeline.splitting import chronological_split
from load_seer.schemas.config import ExperimentConfig
from load_seer.schemas.forecast import EvaluationResult


def evaluate_forecast(
    adapter: ForecastModelAdapter,
    target_scaler: TargetScaler,
    X_context: pd.DataFrame | None,
    y_context_scaled: pd.Series,
    y_test: pd.Series,
    target_id: str,
    X_future: pd.DataFrame | None = None,
) -> EvaluationResult:
    """Score a model's forecast over a held-out test window.

    Args:
        adapter: A fitted model adapter.
        target_scaler: The scaler ``y_context_scaled`` was produced with; used
            to inverse-transform the forecast back to the target's original
            units before computing metrics.
        X_context: Exogenous features aligned with ``y_context_scaled`` (or None).
        y_context_scaled: Scaled historical target values providing model context.
        y_test: True (unscaled) test-window target values.
        target_id: Identifier of the target series being evaluated.
        X_future: Exogenous features covering the test window (or None). In
            backtesting these come from ground truth, since the test window's
            true outcome is already known -- this is what backtesting means.

    Returns:
        An :class:`~load_seer.schemas.forecast.EvaluationResult` with MASE
        (primary), RMSE, MAPE, and sMAPE.
    """
    horizon = len(y_test)
    forecast = adapter.predict(
        X_context, y_context_scaled, horizon=horizon, target_id=target_id, X_future=X_future
    )

    y_pred_scaled = pd.Series(forecast.point_forecast, index=pd.to_datetime(forecast.timestamps))
    y_pred = target_scaler.inverse_transform(y_pred_scaled).reindex(y_test.index)
    y_context = target_scaler.inverse_transform(y_context_scaled)

    return EvaluationResult(
        target_id=target_id,
        model_name=forecast.model_name,
        mase=mase(y_test.to_numpy(), y_pred.to_numpy(), y_context.to_numpy()),
        rmse=rmse(y_test.to_numpy(), y_pred.to_numpy()),
        mape=mape(y_test.to_numpy(), y_pred.to_numpy()),
        smape=smape(y_test.to_numpy(), y_pred.to_numpy()),
    )


def run_evaluation(
    experiment_config: ExperimentConfig, run_id: str, artifacts_root: str | Path = "artifacts"
) -> EvaluationResult:
    """Reload a persisted training run and re-score it on its test split.

    Args:
        experiment_config: The experiment the run belongs to.
        run_id: MLflow run ID (matches the artifact directory name written by
            :func:`load_seer.pipeline.train.run_training`).
        artifacts_root: Directory model artifacts were persisted under.

    Returns:
        An :class:`~load_seer.schemas.forecast.EvaluationResult`.
    """
    artifact_dir = Path(artifacts_root) / experiment_config.experiment_name / run_id
    region = experiment_config.target.metadata.region

    target_df = load_history(experiment_config)
    split = chronological_split(target_df, experiment_config.split)

    ground_truth_source = build_ground_truth_provider(experiment_config.exogenous, region)

    with (artifact_dir / "target_scaler.json").open("r", encoding="utf-8") as f:
        target_scaler = TargetScaler.from_dict(json.load(f))

    y_context = target_to_series(pd.concat([split.train, split.val]))
    y_test = target_to_series(split.test)

    X_context, X_future = None, None
    if experiment_config.exogenous:
        with (artifact_dir / "exogenous_normalizer.json").open("r", encoding="utf-8") as f:
            normalizer = ExogenousNormalizer.from_dict(json.load(f))
        feature_pipeline = FeatureEngineeringPipeline(experiment_config.exogenous, normalizer=normalizer)
        X_context = feature_pipeline.build_features(
            region,
            y_context.index.min(),
            y_context.index.max(),
            mode="backtest",
            exogenous_source=ground_truth_source,
        )
        X_future = feature_pipeline.build_features(
            region,
            y_test.index.min(),
            y_test.index.max(),
            mode="backtest",
            exogenous_source=ground_truth_source,
        )

    adapter_cls = MODEL_REGISTRY[experiment_config.model.adapter_name]
    adapter = adapter_cls.load(artifact_dir / "model")

    y_context_scaled = target_scaler.transform(y_context)
    return evaluate_forecast(
        adapter,
        target_scaler,
        X_context,
        y_context_scaled,
        y_test,
        experiment_config.target.target_id,
        X_future=X_future,
    )
