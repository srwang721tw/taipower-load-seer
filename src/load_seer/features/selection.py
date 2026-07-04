"""Per-target exogenous variable selection: fetch and pivot to wide (feature) form."""

from __future__ import annotations

import pandas as pd

from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.schemas.config import ExogenousSelectionConfig
from load_seer.schemas.exogenous import (
    EXOGENOUS_TIMESTAMP_COLUMN,
    EXOGENOUS_VALUE_COLUMN,
    EXOGENOUS_VARIABLE_COLUMN,
)


def fetch_selected_wide(
    selection: ExogenousSelectionConfig,
    exogenous_source: ExogenousProvider,
    region: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    as_of: pd.Timestamp | None,
) -> pd.DataFrame:
    """Fetch one exogenous selection's variables and pivot to wide, timestamp-indexed form.

    Args:
        selection: Which variables to select from one exogenous instance, and at
            what weight/normalization (weighting/normalization is applied later,
            by :class:`~load_seer.features.normalization.ExogenousNormalizer`,
            not here).
        exogenous_source: Provider to fetch data from.
        region: Region to fetch data for.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).
        as_of: Forwarded to the provider; required for forecast-based backends.

    Returns:
        Wide DataFrame indexed by timestamp, one column per selected variable.
    """
    long_df = exogenous_source.get(selection.variables, region, start, end, as_of=as_of)
    wide = long_df.pivot(
        index=EXOGENOUS_TIMESTAMP_COLUMN, columns=EXOGENOUS_VARIABLE_COLUMN, values=EXOGENOUS_VALUE_COLUMN
    )
    return wide.reindex(columns=selection.variables)
