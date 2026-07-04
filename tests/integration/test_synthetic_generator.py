"""Synthetic generator produces valid, schema-conforming, differentiated data.

The differentiated-sensitivity test is the direct proof of this project's core
requirement: the same exogenous variable (temperature) must matter differently
for different targets (steel's cooling load vs. semiconductor's climate-
controlled, process-driven load).
"""

from __future__ import annotations

import pandas as pd

from load_seer.data.synthetic.generator import generate_target_series, region_exogenous_frames
from load_seer.data.synthetic.target_profiles import TARGET_PROFILES
from load_seer.data.validation import validate_loaded_target


def test_all_target_profiles_generate_valid_data():
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-03-01", tz="Asia/Taipei")

    for name, profile in TARGET_PROFILES.items():
        df = generate_target_series(name, start, end)
        validate_loaded_target(df, profile.metadata)
        assert len(df) > 0
        assert (df["value"] >= 0).all()


def test_steel_consumption_more_temperature_sensitive_than_semiconductor():
    start = pd.Timestamp("2024-01-01", tz="Asia/Taipei")
    end = pd.Timestamp("2024-06-01", tz="Asia/Taipei")

    semiconductor = generate_target_series(
        "hsinchu_semiconductor_consumption", start, end
    ).set_index("timestamp")["value"]
    steel = generate_target_series("kaohsiung_steel_consumption", start, end).set_index("timestamp")[
        "value"
    ]

    hsinchu_weather = region_exogenous_frames("Hsinchu", start, end)["weather"]
    kaohsiung_weather = region_exogenous_frames("Kaohsiung", start, end)["weather"]
    temp_hsinchu = hsinchu_weather[hsinchu_weather["variable"] == "temperature"].set_index("timestamp")[
        "value"
    ]
    temp_kaohsiung = kaohsiung_weather[kaohsiung_weather["variable"] == "temperature"].set_index(
        "timestamp"
    )["value"]

    corr_semiconductor = semiconductor.corr(temp_hsinchu)
    corr_steel = steel.corr(temp_kaohsiung)

    assert corr_steel > corr_semiconductor
