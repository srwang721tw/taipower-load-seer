"""``load-seer evaluate`` command."""

from __future__ import annotations

from pathlib import Path

import typer

from load_seer.pipeline.evaluate import run_evaluation
from load_seer.schemas.config import load_experiment_config


def evaluate(
    config: Path = typer.Option(..., "--config", help="Path to an experiment YAML config."),
    run_id: str = typer.Option(..., "--run-id", help="MLflow run ID of a previously trained model."),
    artifacts_root: Path = typer.Option(
        Path("artifacts"), help="Directory model artifacts were persisted under."
    ),
) -> None:
    """Re-score a previously trained run on its test split."""
    experiment_config = load_experiment_config(config)
    evaluation = run_evaluation(experiment_config, run_id, artifacts_root=artifacts_root)
    typer.echo(
        f"MASE={evaluation.mase:.4f} RMSE={evaluation.rmse:.4f} "
        f"MAPE={evaluation.mape:.2f}% sMAPE={evaluation.smape:.2f}%"
    )
