"""Unit tests for Pydantic schemas."""

from __future__ import annotations

import pandas as pd
import pytest

from load_seer.schemas.config import SplitConfig, load_experiment_config
from load_seer.schemas.target import TargetKind, TargetMetadata, TargetUnit, validate_target_frame


def test_target_metadata_roundtrip():
    metadata = TargetMetadata(
        target_id="x", kind=TargetKind.GENERATION, region="Tainan", subtype="wind", unit=TargetUnit.MW
    )
    assert metadata.target_id == "x"
    assert metadata.timezone == "Asia/Taipei"


def test_validate_target_frame_rejects_naive_timestamps():
    df = pd.DataFrame(
        {"timestamp": pd.date_range("2024-01-01", periods=3, freq="h"), "value": [1, 2, 3]}
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_target_frame(df)


def test_validate_target_frame_rejects_negative_values():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Taipei")
    df = pd.DataFrame({"timestamp": idx, "value": [1, -2, 3]})
    with pytest.raises(ValueError, match="non-negative"):
        validate_target_frame(df)


def test_validate_target_frame_rejects_duplicate_timestamps():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Taipei")
    idx = idx.insert(1, idx[0]).sort_values()
    df = pd.DataFrame({"timestamp": idx, "value": [1, 1, 2, 3]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_target_frame(df)


def test_validate_target_frame_rejects_non_monotonic_timestamps():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Taipei")[::-1]
    df = pd.DataFrame({"timestamp": idx, "value": [1, 2, 3]})
    with pytest.raises(ValueError, match="monotonically increasing"):
        validate_target_frame(df)


def test_split_config_has_no_shuffle_field():
    assert "shuffle" not in SplitConfig.model_fields


def test_load_experiment_config_from_demo_yaml():
    config = load_experiment_config("configs/experiments/demo_wind_chronos.yaml")
    assert config.target.target_id == "tainan_wind_generation"
    assert config.model.adapter_name == "chronos_bolt"
    assert len(config.exogenous) > 0
