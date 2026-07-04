"""Typer-based command-line interface entry point: ``load-seer``."""

from __future__ import annotations

import typer

from load_seer.cli.evaluate_cmd import evaluate
from load_seer.cli.generate_synthetic_cmd import generate_synthetic
from load_seer.cli.predict_cmd import predict
from load_seer.cli.train_cmd import train
from load_seer.cli.tune_cmd import tune

app = typer.Typer(
    help="load-seer: config-driven time-series forecasting for Taipower generation and consumption targets."
)

app.command(name="generate-synthetic")(generate_synthetic)
app.command(name="train")(train)
app.command(name="tune")(tune)
app.command(name="evaluate")(evaluate)
app.command(name="predict")(predict)


if __name__ == "__main__":
    app()
