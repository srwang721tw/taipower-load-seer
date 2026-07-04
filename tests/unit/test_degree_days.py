"""HDD/CDD degree-day computation correctness."""

from __future__ import annotations

import pandas as pd

from load_seer.features.degree_days import compute_degree_days


def test_degree_days_basic():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Taipei")
    temperature = pd.Series([10.0, 18.0, 25.0], index=idx)

    result = compute_degree_days(temperature, base_temperature=18.0)

    assert result["hdd"].tolist() == [8.0, 0.0, 0.0]
    assert result["cdd"].tolist() == [0.0, 0.0, 7.0]
