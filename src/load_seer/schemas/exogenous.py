"""Schemas describing exogenous variable categories and their long-format frames."""

from __future__ import annotations

from enum import StrEnum

import pandas as pd
from pydantic import BaseModel, ConfigDict

EXOGENOUS_TIMESTAMP_COLUMN = "timestamp"
EXOGENOUS_REGION_COLUMN = "region"
EXOGENOUS_VARIABLE_COLUMN = "variable"
EXOGENOUS_VALUE_COLUMN = "value"
EXOGENOUS_FRAME_COLUMNS = (
    EXOGENOUS_TIMESTAMP_COLUMN,
    EXOGENOUS_REGION_COLUMN,
    EXOGENOUS_VARIABLE_COLUMN,
    EXOGENOUS_VALUE_COLUMN,
)


class ExogenousCategory(StrEnum):
    """First-class exogenous variable categories with dedicated connectors.

    Degree-days (HDD/CDD) are intentionally absent here: they are a pure feature-
    engineering derivation of ``WEATHER`` temperature, not an independently fetched
    category. See ``load_seer.features.degree_days``.
    """

    WEATHER = "weather"
    MARINE = "marine"
    AIR_QUALITY = "air_quality"
    CALENDAR = "calendar"
    MACROECONOMIC = "macroeconomic"
    ENERGY_PRICE = "energy_price"
    GRID_SYSTEM = "grid_system"
    SOLAR_IRRADIANCE = "solar_irradiance"
    TYPHOON = "typhoon"


class ExogenousVariableSchema(BaseModel):
    """Identifying metadata for a single exogenous variable within a category.

    Attributes:
        category: The connector category this variable belongs to.
        name: Variable name as used in the ``variable`` column of connector output,
            e.g. "temperature", "wave_height", "pm2_5".
        unit: Human-readable unit, e.g. "celsius", "meters", "ug_per_m3".
    """

    model_config = ConfigDict(frozen=True)

    category: ExogenousCategory
    name: str
    unit: str


def validate_exogenous_frame(df: pd.DataFrame) -> None:
    """Validate a long-format exogenous DataFrame against the required schema.

    Args:
        df: Long-format DataFrame with columns ``timestamp``, ``region``, ``variable``,
            ``value``, as returned by every :class:`~load_seer.connectors.base.ExogenousConnector`.

    Raises:
        ValueError: If any required column is missing or timestamps are not
            timezone-aware.
    """
    missing = set(EXOGENOUS_FRAME_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Exogenous frame is missing required columns: {sorted(missing)}")
    if df[EXOGENOUS_TIMESTAMP_COLUMN].dt.tz is None:
        raise ValueError("Exogenous frame timestamps must be timezone-aware")
