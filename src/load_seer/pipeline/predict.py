"""Live inference pipeline stage: forecast into the future with no ground truth.

This is the resolution to the project's core "future exogenous variables are
unknown" problem: unlike :mod:`load_seer.pipeline.train`/:mod:`load_seer.pipeline.evaluate`,
which always source exogenous data from
:class:`~load_seer.exogenous_provider.ground_truth.GroundTruthProvider`, this
module never constructs one. Every exogenous value handed to the model comes
from :func:`~load_seer.exogenous_provider.factory.build_provider`, dispatching
per-variable to a forecast-API, auxiliary-model, or climatology backend per the
experiment's ``exogenous_provider`` configuration. The only "ground truth" used
here is the target series' own historical values up to ``as_of`` -- the target
itself is not an exogenous variable, so it is loaded directly, not through this
provider machinery.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

from load_seer.data.loaders import load_target_series
from load_seer.exogenous_provider.auxiliary_model import AuxiliaryModelProvider
from load_seer.exogenous_provider.factory import build_provider
from load_seer.features.normalization import ExogenousNormalizer, TargetScaler
from load_seer.features.pipeline import FeatureEngineeringPipeline
from load_seer.models.registry import MODEL_REGISTRY
from load_seer.pipeline._shared import connectors_by_variable, target_to_series
from load_seer.schemas.config import ExperimentConfig
from load_seer.schemas.forecast import ForecastResult
from load_seer.utils.logging import get_logger

logger = get_logger(__name__)


def run_prediction(
    experiment_config: ExperimentConfig,
    run_id: str,
    as_of: pd.Timestamp,
    horizon: int,
    artifacts_root: str | Path = "artifacts",
) -> ForecastResult:
    """Forecast ``horizon`` steps beyond ``as_of``, using no ground-truth future y or X.

    Args:
        experiment_config: The experiment the run belongs to.
        run_id: MLflow run ID of the trained model to load.
        as_of: The "current time" to forecast forward from.
        horizon: Number of future steps to forecast.
        artifacts_root: Directory model artifacts were persisted under.

    Returns:
        A :class:`~load_seer.schemas.forecast.ForecastResult`, in the target's
        original units.
    """
    artifact_dir = Path(artifacts_root) / experiment_config.experiment_name / run_id
    region = experiment_config.target.metadata.region

    target_scaler = _load_target_scaler(artifact_dir)
    y_context = _load_context(experiment_config, as_of)

    X_future = None
    if experiment_config.exogenous_provider:
        X_future = _build_future_features(experiment_config, artifact_dir, region, as_of, horizon)

    adapter_cls = MODEL_REGISTRY[experiment_config.model.adapter_name]
    adapter = adapter_cls.load(artifact_dir / "model")

    y_context_scaled = target_scaler.transform(y_context)
    forecast = adapter.predict(
        X_context=None,
        y_context=y_context_scaled,
        horizon=horizon,
        target_id=experiment_config.target.target_id,
        X_future=X_future,
    )

    y_pred_scaled = pd.Series(forecast.point_forecast, index=pd.to_datetime(forecast.timestamps))
    y_pred = target_scaler.inverse_transform(y_pred_scaled)

    logger.info(
        "Forecast for '%s' as of %s: %d steps", experiment_config.target.target_id, as_of, horizon
    )
    return forecast.model_copy(update={"point_forecast": y_pred.tolist()})


def _load_target_scaler(artifact_dir: Path) -> TargetScaler:
    with (artifact_dir / "target_scaler.json").open("r", encoding="utf-8") as f:
        return TargetScaler.from_dict(json.load(f))


def _load_context(experiment_config: ExperimentConfig, as_of: pd.Timestamp) -> pd.Series:
    context_start = as_of - pd.DateOffset(months=experiment_config.target.history_months)
    target_df = load_target_series(experiment_config.target, context_start, as_of)
    return target_to_series(target_df).loc[:as_of]


def _build_future_features(
    experiment_config: ExperimentConfig, artifact_dir: Path, region: str, as_of: pd.Timestamp, horizon: int
) -> pd.DataFrame:
    with (artifact_dir / "exogenous_normalizer.json").open("r", encoding="utf-8") as f:
        normalizer = ExogenousNormalizer.from_dict(json.load(f))

    auxiliary_provider = _load_auxiliary_provider(artifact_dir)
    connectors = connectors_by_variable(experiment_config.exogenous, backend="synthetic")

    context_start = as_of - pd.DateOffset(months=experiment_config.target.history_months)
    historical_by_variable = {
        pc.variable: connectors[pc.variable].fetch_historical(region, context_start, as_of)
        for pc in experiment_config.exogenous_provider
        if pc.backend == "climatology"
    }

    composite = build_provider(
        experiment_config.exogenous_provider,
        connectors,
        region=region,
        fitted_auxiliary_provider=auxiliary_provider,
        historical_by_variable=historical_by_variable or None,
    )

    feature_pipeline = FeatureEngineeringPipeline(experiment_config.exogenous, normalizer=normalizer)
    future_start = as_of + pd.Timedelta(hours=1)
    future_end = as_of + pd.Timedelta(hours=horizon)
    return feature_pipeline.build_features(
        region, future_start, future_end, mode="inference", exogenous_source=composite, as_of=as_of
    )


def _load_auxiliary_provider(artifact_dir: Path) -> AuxiliaryModelProvider | None:
    path = artifact_dir / "auxiliary_provider.pkl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)
