"""Training pipeline stage: load -> feature-engineer -> split -> tune -> fit -> evaluate -> persist."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import mlflow
import pandas as pd

from load_seer.exogenous_provider.auxiliary_model import AuxiliaryModelProvider
from load_seer.features.normalization import ExogenousNormalizer, TargetScaler
from load_seer.features.pipeline import FeatureEngineeringPipeline
from load_seer.models.registry import get_model_adapter
from load_seer.pipeline._shared import build_ground_truth_provider, load_history, target_to_series
from load_seer.pipeline.evaluate import evaluate_forecast
from load_seer.pipeline.splitting import chronological_split
from load_seer.pipeline.tune import run_tuning
from load_seer.schemas.config import ExperimentConfig
from load_seer.schemas.forecast import EvaluationResult
from load_seer.schemas.target import TARGET_TIMESTAMP_COLUMN
from load_seer.tracking.mlflow_utils import (
    log_config,
    log_metrics,
    log_model_artifact,
    setup_mlflow,
)
from load_seer.utils.logging import get_logger

logger = get_logger(__name__)


def run_training(
    experiment_config: ExperimentConfig, artifacts_root: str | Path = "artifacts"
) -> tuple[str, EvaluationResult]:
    """Run the full training pipeline: load, feature-engineer, split, tune, fit, evaluate, persist.

    Args:
        experiment_config: The experiment to run.
        artifacts_root: Directory to persist model artifacts under.

    Returns:
        A tuple of (MLflow run ID, test-set :class:`~load_seer.schemas.forecast.EvaluationResult`).
    """
    setup_mlflow(experiment_config)

    region = experiment_config.target.metadata.region
    target_df = load_history(experiment_config)
    ground_truth_source = build_ground_truth_provider(experiment_config.exogenous, region)
    split = chronological_split(target_df, experiment_config.split)

    feature_pipeline = FeatureEngineeringPipeline(experiment_config.exogenous)
    if experiment_config.exogenous:
        feature_pipeline.fit_normalizer(
            ground_truth_source,
            region,
            split.train[TARGET_TIMESTAMP_COLUMN].min(),
            split.train[TARGET_TIMESTAMP_COLUMN].max(),
        )

    y_train = target_to_series(split.train)
    y_val = target_to_series(split.val)
    y_test = target_to_series(split.test)

    def _features(frame: pd.DataFrame) -> pd.DataFrame | None:
        if not experiment_config.exogenous:
            return None
        timestamps = frame[TARGET_TIMESTAMP_COLUMN]
        return feature_pipeline.build_features(
            region, timestamps.min(), timestamps.max(), mode="backtest", exogenous_source=ground_truth_source
        )

    X_train, X_val, X_test = _features(split.train), _features(split.val), _features(split.test)

    target_scaler = TargetScaler().fit(y_train)
    y_train_scaled, y_val_scaled = target_scaler.transform(y_train), target_scaler.transform(y_val)

    model_config = experiment_config.model
    if experiment_config.tuning.enabled:
        model_config = run_tuning(experiment_config, X_train, y_train_scaled, X_val, y_val_scaled)

    with mlflow.start_run(run_name=experiment_config.experiment_name) as run:
        log_config(experiment_config)

        adapter = get_model_adapter(model_config.adapter_name, **model_config.params)
        context_X = pd.concat([X_train, X_val]) if X_train is not None else None
        context_y = pd.concat([y_train, y_val])
        context_y_scaled = target_scaler.transform(context_y)
        adapter.fit(context_X, context_y_scaled, X_val, y_val_scaled)

        evaluation = evaluate_forecast(
            adapter,
            target_scaler,
            context_X,
            context_y_scaled,
            y_test,
            experiment_config.target.target_id,
            X_future=X_test,
        )
        log_metrics(
            {
                "mase": evaluation.mase,
                "rmse": evaluation.rmse,
                "mape": evaluation.mape,
                "smape": evaluation.smape,
            }
        )

        auxiliary_provider = _maybe_fit_auxiliary_provider(
            experiment_config, ground_truth_source, region, split
        )

        run_id = run.info.run_id
        artifact_dir = Path(artifacts_root) / experiment_config.experiment_name / run_id
        _persist(artifact_dir, adapter, target_scaler, feature_pipeline.normalizer, auxiliary_provider)
        log_model_artifact(artifact_dir)

    logger.info("Training run %s complete: MASE=%.4f", run_id, evaluation.mase)
    return run_id, evaluation


def _maybe_fit_auxiliary_provider(
    experiment_config: ExperimentConfig, ground_truth_source, region: str, split
) -> AuxiliaryModelProvider | None:
    aux_variables = [
        pc.variable for pc in experiment_config.exogenous_provider if pc.backend == "auxiliary_model"
    ]
    if not aux_variables:
        return None

    start = split.train[TARGET_TIMESTAMP_COLUMN].min()
    end = split.val[TARGET_TIMESTAMP_COLUMN].max()
    history = pd.concat(
        [ground_truth_source.get([variable], region, start, end) for variable in aux_variables],
        ignore_index=True,
    )
    provider = AuxiliaryModelProvider()
    provider.fit(history, region=region)
    return provider


def _persist(
    artifact_dir: Path,
    adapter,
    target_scaler: TargetScaler,
    exogenous_normalizer: ExogenousNormalizer,
    auxiliary_provider: AuxiliaryModelProvider | None,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    adapter.save(artifact_dir / "model")
    with (artifact_dir / "target_scaler.json").open("w", encoding="utf-8") as f:
        json.dump(target_scaler.to_dict(), f)
    with (artifact_dir / "exogenous_normalizer.json").open("w", encoding="utf-8") as f:
        json.dump(exogenous_normalizer.to_dict(), f)
    if auxiliary_provider is not None:
        with (artifact_dir / "auxiliary_provider.pkl").open("wb") as f:
            pickle.dump(auxiliary_provider, f)
