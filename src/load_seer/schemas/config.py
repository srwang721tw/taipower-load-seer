"""Pydantic configuration schemas and YAML loading for the forecasting pipeline.

An :class:`ExperimentConfig` is the single object the CLI and pipeline stages operate
on. It composes a target, a list of per-target exogenous variable selections, a
per-variable inference-time provider configuration, a model choice, a train/val/test
split strategy, and a hyperparameter tuning configuration.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

from load_seer.schemas.target import TargetMetadata

NormalizationKind = Literal["zscore", "minmax", "none"]
ProviderBackendKind = Literal["forecast_api", "auxiliary_model", "climatology"]
SplitStrategy = Literal["chronological_holdout", "walk_forward"]
ModelTier = Literal["cpu", "gpu"]

_ConfigT = TypeVar("_ConfigT", bound=BaseModel)


class TargetConfig(BaseModel):
    """Identifies a target series and where its data comes from.

    Attributes:
        target_id: Unique identifier, matching ``metadata.target_id``.
        metadata: Target series metadata (region, subtype, unit, ...).
        source: ``"synthetic"`` to fabricate data via a named generator profile, or
            ``"file"`` to load a Parquet/CSV file from ``path``.
        synthetic_profile: Name of the profile in
            ``load_seer.data.synthetic.target_profiles`` to use when ``source`` is
            ``"synthetic"``.
        path: Path to a target data file, relative to the project root, when
            ``source`` is ``"file"``.
        history_months: How many months of hourly history to fabricate, ending
            "now", when ``source`` is ``"synthetic"``. Ignored for ``"file"``.
    """

    model_config = ConfigDict(frozen=True)

    target_id: str
    metadata: TargetMetadata
    source: Literal["synthetic", "file"] = "synthetic"
    synthetic_profile: str | None = None
    path: str | None = None
    history_months: int = 18


class ExogenousInstanceConfig(BaseModel):
    """One region-scoped instantiation of an exogenous connector.

    Corresponds to a single file under ``configs/exogenous/``, e.g.
    ``weather_tainan.yaml``.

    Attributes:
        instance_id: Unique identifier, e.g. "weather_tainan".
        connector: Registry key of the connector class, e.g. "weather".
        region: Region this instance fetches data for.
        params: Extra keyword arguments passed to the connector constructor.
    """

    model_config = ConfigDict(frozen=True)

    instance_id: str
    connector: str
    region: str
    params: dict = Field(default_factory=dict)


class ExogenousSelectionConfig(BaseModel):
    """Per-target selection, weighting, and normalization of one exogenous instance.

    This is where "the same exogenous variable matters differently for different
    targets" is expressed: two targets can reference the same ``instance_ref`` (e.g.
    the same weather instance) with different ``weight`` and ``normalization``.

    Attributes:
        instance_ref: Path (relative to ``configs/``) to the referenced
            :class:`ExogenousInstanceConfig` YAML file, e.g. "exogenous/weather_tainan.yaml".
        variables: Subset of the instance's variables to include for this target.
        weight: Multiplicative weight applied to the (normalized) variable before it
            reaches the model; lower weight de-emphasizes a variable's influence.
        normalization: Per-variable normalization strategy.
    """

    model_config = ConfigDict(frozen=True)

    instance_ref: str
    variables: list[str]
    weight: float = 1.0
    normalization: NormalizationKind = "zscore"


class ExogenousProviderConfig(BaseModel):
    """Per-variable backend selection for supplying exogenous data at inference time.

    Attributes:
        variable: Name of the exogenous variable this backend selection applies to.
        backend: Which :class:`~load_seer.exogenous_provider.base.ExogenousProvider`
            backend to use when the variable's true future value is unknown.
        backend_params: Extra keyword arguments passed to the backend constructor.
    """

    model_config = ConfigDict(frozen=True)

    variable: str
    backend: ProviderBackendKind
    backend_params: dict = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Selects a model adapter and its hyperparameters.

    Attributes:
        adapter_name: Registry key of the model adapter class, e.g. "chronos_bolt".
        params: Hyperparameters passed to the adapter constructor.
        tier: Whether this model runs on CPU or requires a GPU.
    """

    model_config = ConfigDict(frozen=True)

    adapter_name: str
    params: dict = Field(default_factory=dict)
    tier: ModelTier = "cpu"


class SplitConfig(BaseModel):
    """Chronological train/validation/test split configuration.

    There is intentionally no "shuffle" field: time-series splits must always be
    chronological, so leakage-by-misconfiguration is structurally impossible.

    Attributes:
        strategy: ``"chronological_holdout"`` for a single time-ordered cut, or
            ``"walk_forward"`` for rolling-origin cross-validation folds.
        train_end: Timestamp of the last training observation (holdout strategy).
        val_end: Timestamp of the last validation observation (holdout strategy).
        n_folds: Number of folds to generate for the walk-forward strategy.
        horizon: Number of future steps to forecast per fold/split.
        context_length: Number of past steps provided as model input context.
    """

    model_config = ConfigDict(frozen=True)

    strategy: SplitStrategy = "chronological_holdout"
    train_end: datetime | None = None
    val_end: datetime | None = None
    n_folds: int = 1
    horizon: int
    context_length: int


class TuningConfig(BaseModel):
    """Hyperparameter tuning configuration for trainable model adapters.

    Attributes:
        enabled: Whether to run Optuna tuning. Ignored (treated as disabled) for
            model adapters with ``requires_training = False``.
        n_trials: Number of Optuna trials to run.
        search_space_ref: Path (relative to ``configs/``) to a search-space YAML
            file under ``configs/search_spaces/``.
        metric: Name of the metric in
            ``load_seer.metrics.forecasting_metrics`` to optimize.
        direction: Whether to minimize or maximize ``metric``.
    """

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    n_trials: int = 20
    search_space_ref: str | None = None
    metric: str = "mase"
    direction: Literal["minimize", "maximize"] = "minimize"


class ExperimentConfig(BaseModel):
    """Top-level configuration composing one full training/evaluation experiment.

    Attributes:
        experiment_name: Human-readable name for this experiment/run configuration.
        mlflow_experiment_name: MLflow experiment name to log runs under.
        target: The target series to forecast.
        exogenous: Per-target exogenous variable selections used in backtest mode.
        exogenous_provider: Per-variable inference-time backend selections. May be
            empty if this experiment is only ever used for backtesting.
        model: The model adapter to use.
        split: The train/validation/test split strategy.
        tuning: The hyperparameter tuning configuration.
    """

    model_config = ConfigDict(frozen=True)

    experiment_name: str
    mlflow_experiment_name: str
    target: TargetConfig
    exogenous: list[ExogenousSelectionConfig] = Field(default_factory=list)
    exogenous_provider: list[ExogenousProviderConfig] = Field(default_factory=list)
    model: ModelConfig
    split: SplitConfig
    tuning: TuningConfig


def load_config(path: str | Path, schema: type[_ConfigT]) -> _ConfigT:
    """Load and validate a YAML file against a Pydantic config schema.

    Args:
        path: Path to the YAML file.
        schema: Pydantic model class to validate the parsed YAML against.

    Returns:
        A validated instance of ``schema``.

    Raises:
        pydantic.ValidationError: If the YAML content does not satisfy ``schema``.
    """
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return schema.model_validate(raw)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a top-level experiment configuration YAML file.

    Args:
        path: Path to the experiment YAML file, typically under
            ``configs/experiments/``.

    Returns:
        A validated :class:`ExperimentConfig`.
    """
    return load_config(path, ExperimentConfig)
