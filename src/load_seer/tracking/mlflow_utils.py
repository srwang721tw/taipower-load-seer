"""MLflow experiment tracking helpers."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow

from load_seer.schemas.config import ExperimentConfig


def get_tracking_uri() -> str:
    """Return the MLflow tracking URI, defaulting to a local SQLite database.

    MLflow's plain-filesystem store (``./mlruns``) is in maintenance mode as of
    MLflow 3.x and requires an explicit opt-out to use; a local SQLite backend
    is the current recommended default for a self-hosted, no-account setup.
    """
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")


def setup_mlflow(experiment_config: ExperimentConfig) -> None:
    """Point MLflow at the local tracking store and select the run's experiment.

    Args:
        experiment_config: The experiment whose ``mlflow_experiment_name`` should
            be selected/created.
    """
    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(experiment_config.mlflow_experiment_name)


def log_config(experiment_config: ExperimentConfig) -> None:
    """Log the experiment configuration to the active MLflow run.

    Args:
        experiment_config: The experiment configuration to log. Key fields are
            logged as individual params (for the MLflow UI's run comparison
            table); the full configuration is also logged as a JSON artifact.
    """
    mlflow.log_params(
        {
            "target_id": experiment_config.target.target_id,
            "model_adapter": experiment_config.model.adapter_name,
            "model_tier": experiment_config.model.tier,
            "split_strategy": experiment_config.split.strategy,
            "horizon": experiment_config.split.horizon,
            "context_length": experiment_config.split.context_length,
            "tuning_enabled": experiment_config.tuning.enabled,
        }
    )
    mlflow.log_dict(experiment_config.model_dump(mode="json"), "experiment_config.json")


def log_metrics(metrics: dict[str, float]) -> None:
    """Log scalar metrics to the active MLflow run.

    Args:
        metrics: Mapping of metric name to value.
    """
    mlflow.log_metrics(metrics)


def log_model_artifact(path: str | Path, artifact_path: str = "model") -> None:
    """Log a directory of persisted model files as an MLflow artifact.

    Args:
        path: Local directory containing the model's persisted files.
        artifact_path: Destination sub-path within the run's artifact store.
    """
    mlflow.log_artifacts(str(path), artifact_path=artifact_path)
