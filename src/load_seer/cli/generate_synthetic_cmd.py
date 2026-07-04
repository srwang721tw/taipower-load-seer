"""``load-seer generate-synthetic`` command."""

from __future__ import annotations

from pathlib import Path

import typer

from load_seer.data.synthetic.generator import generate_all_demo_data


def generate_synthetic(
    output_dir: Path = typer.Option(
        Path("data/synthetic"), help="Directory to write generated Parquet files under."
    ),
    months: int = typer.Option(18, help="Months of hourly history to fabricate, ending now."),
) -> None:
    """Fabricate synthetic target and exogenous demo data for every demo target/region."""
    generate_all_demo_data(output_dir, months=months)
    typer.echo(f"Synthetic demo data written to {output_dir}")
