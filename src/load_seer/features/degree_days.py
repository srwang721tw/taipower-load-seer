"""Heating/cooling degree-day feature derivation.

Degree-days are a pure function of temperature, not an independently fetched
exogenous category -- see the "why not a connector" note in
``load_seer.schemas.exogenous.ExogenousCategory``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_degree_days(temperature: pd.Series, base_temperature: float = 18.0) -> pd.DataFrame:
    """Compute heating degree days (HDD) and cooling degree days (CDD).

    Args:
        temperature: Temperature series in Celsius, indexed by timestamp.
        base_temperature: Reference temperature degree-days are measured against;
            18C is a common default balance point for HVAC load modeling.

    Returns:
        DataFrame with columns "hdd" and "cdd", same index as ``temperature``.
    """
    hdd = np.clip(base_temperature - temperature, a_min=0, a_max=None)
    cdd = np.clip(temperature - base_temperature, a_min=0, a_max=None)
    return pd.DataFrame({"hdd": hdd, "cdd": cdd}, index=temperature.index)
