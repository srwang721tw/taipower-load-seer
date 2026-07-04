"""``load-seer tune`` command.

Runs the Optuna search alone (train/val only) and prints the best hyperparameters
found, without fitting a final model or persisting anything -- useful for
exploring a search space before committing to a full ``load-seer train`` run,
which performs its own tuning internally as one stage of a larger pipeline.
"""

from __future__ import annotations

from pathlib import Path

import typer

from load_seer.features.normalization import TargetScaler
from load_seer.features.pipeline import FeatureEngineeringPipeline
from load_seer.pipeline._shared import build_ground_truth_provider, load_history, target_to_series
from load_seer.pipeline.splitting import chronological_split
from load_seer.pipeline.tune import run_tuning
from load_seer.schemas.config import load_experiment_config
from load_seer.schemas.target import TARGET_TIMESTAMP_COLUMN


def tune(
    config: Path = typer.Option(..., "--config", help="Path to an experiment YAML config."),
) -> None:
    """Run hyperparameter tuning alone and print the best parameters found."""
    experiment_config = load_experiment_config(config)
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

    def _features(frame):
        if not experiment_config.exogenous:
            return None
        timestamps = frame[TARGET_TIMESTAMP_COLUMN]
        return feature_pipeline.build_features(
            region, timestamps.min(), timestamps.max(), mode="backtest", exogenous_source=ground_truth_source
        )

    y_train, y_val = target_to_series(split.train), target_to_series(split.val)
    X_train, X_val = _features(split.train), _features(split.val)

    target_scaler = TargetScaler().fit(y_train)
    y_train_scaled = target_scaler.transform(y_train)
    y_val_scaled = target_scaler.transform(y_val)

    best_model_config = run_tuning(experiment_config, X_train, y_train_scaled, X_val, y_val_scaled)
    typer.echo(f"Best params for '{best_model_config.adapter_name}': {best_model_config.params}")
