"""Loading target and exogenous data, from either synthetic generation or files."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.registry import get_connector
from load_seer.data.synthetic.generator import generate_target_series
from load_seer.data.validation import validate_loaded_exogenous, validate_loaded_target
from load_seer.schemas.config import ExogenousInstanceConfig, TargetConfig
from load_seer.utils.io import read_parquet


def load_target_series(
    config: TargetConfig, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Load a target series, either by synthetic generation or from a file.

    Args:
        config: The target's configuration.
        start: First timestamp (inclusive), used for synthetic generation.
        end: Last timestamp (inclusive), used for synthetic generation.

    Returns:
        Long-format target frame (timestamp, value), schema-validated.

    Raises:
        ValueError: If required configuration fields are missing, or the
            loaded/generated frame fails validation.
    """
    if config.source == "synthetic":
        if config.synthetic_profile is None:
            raise ValueError(
                f"Target '{config.target_id}' has source='synthetic' but no synthetic_profile set"
            )
        df = generate_target_series(config.synthetic_profile, start, end)
    else:
        if config.path is None:
            raise ValueError(f"Target '{config.target_id}' has source='file' but no path set")
        df = read_parquet(config.path)

    validate_loaded_target(df, config.metadata)
    return df


def load_exogenous_instance(
    instance_config: ExogenousInstanceConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    backend: str = "synthetic",
) -> pd.DataFrame:
    """Load one exogenous connector instance's historical data.

    Args:
        instance_config: The connector instance's configuration.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).
        backend: ``"synthetic"`` or ``"live"``.

    Returns:
        Long-format exogenous frame (timestamp, region, variable, value), schema-validated.
    """
    connector = get_connector(instance_config.connector, backend=backend)
    df = connector.fetch_historical(instance_config.region, start, end)
    validate_loaded_exogenous(df, instance_config.instance_id)
    return df
