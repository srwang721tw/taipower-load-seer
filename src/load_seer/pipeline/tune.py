"""Hyperparameter tuning pipeline stage (Optuna, with nested MLflow runs)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import optuna
import pandas as pd
import yaml

from load_seer.metrics import forecasting_metrics
from load_seer.models.registry import MODEL_REGISTRY, get_model_adapter
from load_seer.schemas.config import ExperimentConfig, ModelConfig
from load_seer.utils.logging import get_logger

logger = get_logger(__name__)
CONFIGS_ROOT = Path("configs")


def run_tuning(
    experiment_config: ExperimentConfig,
    X_train: pd.DataFrame | None,
    y_train: pd.Series,
    X_val: pd.DataFrame | None,
    y_val: pd.Series,
) -> ModelConfig:
    """Run Optuna hyperparameter tuning, returning the best-found model configuration.

    Skipped entirely (returns ``experiment_config.model`` unchanged) for model
    adapters with ``requires_training = False``, since zero-shot foundation
    models have nothing to tune.

    Args:
        experiment_config: The experiment being tuned.
        X_train: Training exogenous features (scaled context), or ``None``.
        y_train: Training target values (scaled).
        X_val: Validation exogenous features, or ``None``.
        y_val: Validation target values (scaled), used as the tuning objective's
            held-out window.

    Returns:
        A :class:`~load_seer.schemas.config.ModelConfig` with ``params`` replaced
        by the best trial's parameters, or the original configuration unchanged.
    """
    adapter_cls = MODEL_REGISTRY[experiment_config.model.adapter_name]
    if not adapter_cls.requires_training:
        logger.info(
            "Skipping tuning for zero-shot adapter '%s'", experiment_config.model.adapter_name
        )
        return experiment_config.model

    search_space = _load_search_space(experiment_config.tuning.search_space_ref)
    metric_fn = getattr(forecasting_metrics, experiment_config.tuning.metric)

    def objective(trial: optuna.Trial) -> float:
        params = {**experiment_config.model.params, **_suggest_params(trial, search_space)}
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            adapter = get_model_adapter(experiment_config.model.adapter_name, **params)
            adapter.fit(X_train, y_train, X_val, y_val)

            forecast = adapter.predict(
                X_train,
                y_train,
                horizon=len(y_val),
                target_id=experiment_config.target.target_id,
                X_future=X_val,
            )
            y_pred = pd.Series(
                forecast.point_forecast, index=pd.to_datetime(forecast.timestamps)
            ).reindex(y_val.index)

            if experiment_config.tuning.metric == "mase":
                score = metric_fn(y_val.to_numpy(), y_pred.to_numpy(), y_train.to_numpy())
            else:
                score = metric_fn(y_val.to_numpy(), y_pred.to_numpy())
            mlflow.log_metric(experiment_config.tuning.metric, score)
        return score

    study = optuna.create_study(direction=experiment_config.tuning.direction)
    study.optimize(objective, n_trials=experiment_config.tuning.n_trials)

    best_params = {**experiment_config.model.params, **study.best_params}
    logger.info(
        "Best trial for '%s': %s=%.4f",
        experiment_config.model.adapter_name,
        experiment_config.tuning.metric,
        study.best_value,
    )
    return experiment_config.model.model_copy(update={"params": best_params})


def _load_search_space(search_space_ref: str | None) -> dict:
    if search_space_ref is None:
        return {}
    with (CONFIGS_ROOT / search_space_ref).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _suggest_params(trial: optuna.Trial, search_space: dict) -> dict:
    """Translate a search-space YAML spec into Optuna trial suggestions.

    Each entry has the shape ``{name: {type: "int"|"float"|"categorical", ...}}``.
    """
    suggested: dict[str, int | float | str] = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "int":
            suggested[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif kind == "float":
            suggested[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "categorical":
            suggested[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search space parameter type: {kind}")
    return suggested
