"""Helpers shared by every pipeline stage.

``build_ground_truth_provider`` is the only way backtest-oriented stages
(training, tuning, evaluation) should ever construct an
:class:`~load_seer.exogenous_provider.base.ExogenousProvider`: it always wraps
:class:`~load_seer.exogenous_provider.ground_truth.GroundTruthProvider`, never a
forecast/auxiliary/climatology backend.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from load_seer.connectors.registry import get_connector
from load_seer.data.loaders import load_target_series
from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.exogenous_provider.factory import CompositeProvider
from load_seer.exogenous_provider.ground_truth import GroundTruthProvider
from load_seer.schemas.config import (
    ExogenousInstanceConfig,
    ExogenousSelectionConfig,
    ExperimentConfig,
    load_config,
)
from load_seer.schemas.target import TARGET_TIMESTAMP_COLUMN, TARGET_VALUE_COLUMN

CONFIGS_ROOT = Path("configs")


def load_history(experiment_config: ExperimentConfig) -> pd.DataFrame:
    """Load a target's full available history, ending "now".

    Args:
        experiment_config: The experiment whose target to load.

    Returns:
        Long-format target frame (timestamp, value).
    """
    history_end = pd.Timestamp.now(tz="Asia/Taipei").floor("h")
    history_start = history_end - pd.DateOffset(months=experiment_config.target.history_months)
    return load_target_series(experiment_config.target, history_start, history_end)


def target_to_series(frame: pd.DataFrame) -> pd.Series:
    """Convert a long-format target frame into a timestamp-indexed value Series."""
    return frame.set_index(TARGET_TIMESTAMP_COLUMN)[TARGET_VALUE_COLUMN]


def load_instance_config(instance_ref: str) -> ExogenousInstanceConfig:
    """Load an :class:`ExogenousInstanceConfig` YAML referenced by a selection.

    Args:
        instance_ref: Path relative to ``configs/``, e.g. "exogenous/weather_tainan.yaml".

    Returns:
        The validated instance configuration.
    """
    return load_config(CONFIGS_ROOT / instance_ref, ExogenousInstanceConfig)


def build_ground_truth_provider(
    selections: list[ExogenousSelectionConfig], region: str, backend: str = "synthetic"
) -> CompositeProvider:
    """Build a ground-truth-only composite provider for backtest-oriented stages.

    Args:
        selections: The target's exogenous variable selections.
        region: The target's region. Every referenced instance must be
            configured for this region.
        backend: ``"synthetic"`` or ``"live"``, forwarded to each connector.

    Returns:
        A :class:`~load_seer.exogenous_provider.factory.CompositeProvider` whose
        every backend is a :class:`GroundTruthProvider`.
    """
    backend_by_variable: dict[str, ExogenousProvider] = {}
    for selection in selections:
        instance = load_instance_config(selection.instance_ref)
        connector = get_connector(instance.connector, backend=backend)
        provider = GroundTruthProvider(connector, region=region)
        for variable in selection.variables:
            backend_by_variable[variable] = provider
    return CompositeProvider(backend_by_variable)


def connectors_by_variable(
    selections: list[ExogenousSelectionConfig], backend: str = "synthetic"
) -> dict:
    """Map each selected variable name to the connector instance that produces it.

    Used to construct ``forecast_api`` backends in
    :func:`~load_seer.exogenous_provider.factory.build_provider`.

    Args:
        selections: The target's exogenous variable selections.
        backend: ``"synthetic"`` or ``"live"``, forwarded to each connector.

    Returns:
        Mapping of variable name to connector instance.
    """
    mapping = {}
    for selection in selections:
        instance = load_instance_config(selection.instance_ref)
        connector = get_connector(instance.connector, backend=backend)
        for variable in selection.variables:
            mapping[variable] = connector
    return mapping
