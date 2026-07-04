"""Base interface for exogenous-variable providers.

An :class:`ExogenousProvider` is the abstraction that solves the "future exogenous
variables are unknown at real inference time" problem: training/validation/test
always call :class:`~load_seer.exogenous_provider.ground_truth.GroundTruthProvider`,
while live inference calls a
:class:`~load_seer.exogenous_provider.factory.CompositeProvider` built from
per-variable backend configuration. Every backend returns the exact same frame
shape, so :class:`~load_seer.features.pipeline.FeatureEngineeringPipeline` never
has to know or care which backend supplied the data -- only the call site (backtest
vs. inference) decides which provider instance to pass in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class ExogenousProvider(ABC):
    """Supplies exogenous variable values for a region over a time range."""

    @abstractmethod
    def get(
        self,
        variable_names: list[str],
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return exogenous values for ``variable_names`` over ``[start, end]``.

        Args:
            variable_names: Which variables to return.
            region: Region to fetch data for.
            start: First timestamp (inclusive).
            end: Last timestamp (inclusive).
            as_of: The "current time" the request is made from. Ignored by
                backends that use full ground truth; required by backends that
                need to know how far ahead they are being asked to project.

        Returns:
            Long-format frame with columns ``timestamp``, ``region``, ``variable``, ``value``.
        """
        raise NotImplementedError
