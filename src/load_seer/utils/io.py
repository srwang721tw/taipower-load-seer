"""Parquet read/write helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a DataFrame from a Parquet file.

    Args:
        path: Path to the Parquet file.

    Returns:
        The loaded DataFrame.
    """
    return pd.read_parquet(path)


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to a Parquet file, creating parent directories as needed.

    Args:
        df: DataFrame to write.
        path: Destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
