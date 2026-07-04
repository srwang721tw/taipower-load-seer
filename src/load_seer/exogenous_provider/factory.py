"""Builds a composite exogenous provider from per-variable backend configuration."""

from __future__ import annotations

import pandas as pd

from load_seer.connectors.base import ExogenousConnector
from load_seer.exogenous_provider.auxiliary_model import AuxiliaryModelProvider
from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.exogenous_provider.climatology import ClimatologyProvider
from load_seer.exogenous_provider.forecast_api import ForecastAPIProvider
from load_seer.schemas.config import ExogenousProviderConfig
from load_seer.schemas.exogenous import EXOGENOUS_VARIABLE_COLUMN


class CompositeProvider(ExogenousProvider):
    """Dispatches each requested variable to its own configured provider backend.

    This is what lets a single target pull, say, temperature from a live
    forecast API while pulling an industrial-production index from climatology,
    all through one ``get`` call.
    """

    def __init__(self, backend_by_variable: dict[str, ExogenousProvider]) -> None:
        """Initialize the provider.

        Args:
            backend_by_variable: Mapping of variable name to the provider backend
                that should serve it.
        """
        self.backend_by_variable = backend_by_variable

    def get(
        self,
        variable_names: list[str],
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Fan out ``variable_names`` to their configured backends and concatenate.

        Raises:
            KeyError: If a requested variable has no configured backend.
        """
        frames = []
        for variable in variable_names:
            if variable not in self.backend_by_variable:
                raise KeyError(f"No exogenous provider backend configured for '{variable}'")
            provider = self.backend_by_variable[variable]
            frame = provider.get([variable], region, start, end, as_of=as_of)
            frames.append(frame[frame[EXOGENOUS_VARIABLE_COLUMN] == variable])
        return pd.concat(frames, ignore_index=True)


def build_provider(
    provider_configs: list[ExogenousProviderConfig],
    connectors_by_variable: dict[str, ExogenousConnector],
    region: str,
    fitted_auxiliary_provider: AuxiliaryModelProvider | None = None,
    historical_by_variable: dict[str, pd.DataFrame] | None = None,
) -> CompositeProvider:
    """Build a :class:`CompositeProvider` from per-variable backend configuration.

    Args:
        provider_configs: Per-variable backend selections, typically from
            ``ExperimentConfig.exogenous_provider``.
        connectors_by_variable: Mapping of variable name to the connector that
            produces it, used to construct ``forecast_api`` backends.
        region: The target's region. All connectors referenced by
            ``provider_configs`` must be instances configured for this region.
        fitted_auxiliary_provider: A single already-fitted
            :class:`AuxiliaryModelProvider` covering all variables configured for
            the ``auxiliary_model`` backend. Required if any config uses that backend.
        historical_by_variable: Mapping of variable name to its historical frame,
            used to construct ``climatology`` backends. Required if any config
            uses that backend.

    Returns:
        A :class:`CompositeProvider` ready to serve ``get`` calls.

    Raises:
        ValueError: If a config requires ``fitted_auxiliary_provider`` or
            ``historical_by_variable`` and it was not supplied.
    """
    backend_by_variable: dict[str, ExogenousProvider] = {}

    for config in provider_configs:
        if config.backend == "forecast_api":
            connector = connectors_by_variable[config.variable]
            backend_by_variable[config.variable] = ForecastAPIProvider(connector, region=region)
        elif config.backend == "auxiliary_model":
            if fitted_auxiliary_provider is None:
                raise ValueError(
                    f"Variable '{config.variable}' is configured for the auxiliary_model "
                    "backend, but no fitted_auxiliary_provider was supplied"
                )
            backend_by_variable[config.variable] = fitted_auxiliary_provider
        elif config.backend == "climatology":
            if historical_by_variable is None or config.variable not in historical_by_variable:
                raise ValueError(
                    f"Variable '{config.variable}' is configured for the climatology backend, "
                    "but no historical data was supplied for it"
                )
            strategy = config.backend_params.get("strategy", "same_hour_last_week")
            backend_by_variable[config.variable] = ClimatologyProvider(
                historical_by_variable[config.variable], strategy=strategy
            )

    return CompositeProvider(backend_by_variable)
