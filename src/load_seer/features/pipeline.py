"""Target-aware, mode-agnostic feature engineering pipeline.

:class:`FeatureEngineeringPipeline.build_features` is the single entry point
used identically by training, evaluation, and prediction. ``mode`` and which
:class:`~load_seer.exogenous_provider.base.ExogenousProvider` instance is passed
in are decided only at the call site --
:mod:`load_seer.pipeline.train`/:mod:`load_seer.pipeline.evaluate` pass a
``GroundTruthProvider``-backed source, :mod:`load_seer.pipeline.predict` passes a
``CompositeProvider`` built from inference-time backend config -- the transform
logic below never branches on mode. This is what guarantees no train/serve skew.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.features.calendar_features import build_calendar_features
from load_seer.features.degree_days import compute_degree_days
from load_seer.features.normalization import ExogenousNormalizer
from load_seer.features.selection import fetch_selected_wide
from load_seer.schemas.config import ExogenousSelectionConfig

FeatureMode = Literal["backtest", "inference"]


class FeatureEngineeringPipeline:
    """Builds the engineered exogenous feature frame for one target.

    Attributes:
        exogenous_selections: The target's per-variable selection/weighting/
            normalization configuration.
        normalizer: Per-variable normalizer. Must be fit (via :meth:`fit_normalizer`)
            on training-split data only, then reused unchanged for validation,
            test, and inference.
    """

    def __init__(
        self,
        exogenous_selections: list[ExogenousSelectionConfig],
        normalizer: ExogenousNormalizer | None = None,
        include_calendar_features: bool = True,
        include_degree_days: bool = True,
        degree_day_base_temperature: float = 18.0,
    ) -> None:
        """Initialize the pipeline.

        Args:
            exogenous_selections: The target's exogenous variable selections.
            normalizer: A previously-fit normalizer to reuse (e.g. when
                reconstructing a pipeline for evaluation/inference), or ``None``
                to start with an unfit one (call :meth:`fit_normalizer` before
                first use).
            include_calendar_features: Whether to append cyclical calendar features.
            include_degree_days: Whether to append HDD/CDD derived from a
                "temperature" column, when present.
            degree_day_base_temperature: Reference temperature for degree-days.
        """
        self.exogenous_selections = exogenous_selections
        self.normalizer = normalizer or ExogenousNormalizer()
        self.include_calendar_features = include_calendar_features
        self.include_degree_days = include_degree_days
        self.degree_day_base_temperature = degree_day_base_temperature

    def fit_normalizer(
        self,
        exogenous_source: ExogenousProvider,
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> FeatureEngineeringPipeline:
        """Fit the exogenous normalizer on a training-only window.

        Must be called with ``[start, end]`` covering only the training split,
        and with a ground-truth-backed ``exogenous_source`` -- fitting on
        validation, test, or future data would leak information into the
        training statistics.

        Returns:
            self.
        """
        wide = self._fetch_all_wide(exogenous_source, region, start, end, as_of=None)
        self.normalizer.fit(wide, self.exogenous_selections)
        return self

    def build_features(
        self,
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        mode: FeatureMode,
        exogenous_source: ExogenousProvider,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Build the engineered feature frame for ``[start, end]``.

        Args:
            region: Target's region, used to fetch region-scoped exogenous data.
            start: First timestamp (inclusive).
            end: Last timestamp (inclusive).
            mode: ``"backtest"`` or ``"inference"`` -- informational only (e.g.
                for logging); the transform logic below is identical either way.
            exogenous_source: Provider to fetch exogenous data from. Backtest
                callers pass a ``GroundTruthProvider``-backed source; the
                inference/predict path passes a ``CompositeProvider`` built from
                per-variable backend config. This is the only thing that differs
                between modes.
            as_of: The "current time" the request is made from. Required by
                forecast-based backends; ignored by ground-truth-only sources.

        Returns:
            Wide DataFrame indexed by timestamp, one column per engineered feature.
        """
        del mode  # informational only -- see module docstring on train/serve parity

        raw_wide = self._fetch_all_wide(exogenous_source, region, start, end, as_of=as_of)
        selected_columns = list(raw_wide.columns)

        features = raw_wide.copy()
        if self.include_degree_days and "temperature" in raw_wide.columns:
            degree_days = compute_degree_days(raw_wide["temperature"], self.degree_day_base_temperature)
            features = features.join(degree_days)

        features[selected_columns] = self.normalizer.transform(
            features[selected_columns], self.exogenous_selections
        )

        if self.include_calendar_features:
            features = features.join(build_calendar_features(features.index))

        return features

    def _fetch_all_wide(
        self,
        exogenous_source: ExogenousProvider,
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None,
    ) -> pd.DataFrame:
        if not self.exogenous_selections:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))
        pieces = [
            fetch_selected_wide(selection, exogenous_source, region, start, end, as_of)
            for selection in self.exogenous_selections
        ]
        return pd.concat(pieces, axis=1)
