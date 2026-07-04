"""``load-seer train`` command."""

from __future__ import annotations

from pathlib import Path

import typer

from load_seer.pipeline.train import run_training
from load_seer.schemas.config import load_experiment_config


def train(
    config: Path = typer.Option(..., "--config", help="Path to an experiment YAML config."),
    artifacts_root: Path = typer.Option(
        Path("artifacts"), help="Directory to persist model artifacts under."
    ),
) -> None:
    """Train a model per an experiment config: split, tune, fit, evaluate, and persist it."""
    experiment_config = load_experiment_config(config)
    run_id, evaluation = run_training(experiment_config, artifacts_root=artifacts_root)
    typer.echo(f"Run ID: {run_id}")
    typer.echo(
        f"MASE={evaluation.mase:.4f} RMSE={evaluation.rmse:.4f} "
        f"MAPE={evaluation.mape:.2f}% sMAPE={evaluation.smape:.2f}%"
    )
