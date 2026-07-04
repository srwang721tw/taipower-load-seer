"""``load-seer predict`` command."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from load_seer.pipeline.predict import run_prediction
from load_seer.schemas.config import load_experiment_config


def predict(
    config: Path = typer.Option(..., "--config", help="Path to an experiment YAML config."),
    run_id: str = typer.Option(..., "--run-id", help="MLflow run ID of a previously trained model."),
    as_of: str = typer.Option(
        None, "--as-of", help="ISO-8601 timestamp to forecast forward from. Defaults to now."
    ),
    horizon: int = typer.Option(24, "--horizon", help="Number of future steps to forecast."),
    artifacts_root: Path = typer.Option(
        Path("artifacts"), help="Directory model artifacts were persisted under."
    ),
) -> None:
    """Forecast forward from `as_of`, using no ground-truth future y or X."""
    experiment_config = load_experiment_config(config)
    as_of_ts = (
        pd.Timestamp(as_of, tz="Asia/Taipei")
        if as_of
        else pd.Timestamp.now(tz="Asia/Taipei").floor("h")
    )
    forecast = run_prediction(
        experiment_config, run_id, as_of=as_of_ts, horizon=horizon, artifacts_root=artifacts_root
    )
    for timestamp, value in zip(forecast.timestamps, forecast.point_forecast, strict=True):
        typer.echo(f"{timestamp}\t{value:.2f}")
