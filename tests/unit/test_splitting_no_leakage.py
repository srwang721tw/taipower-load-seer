"""Chronological split / walk-forward invariants: strictly time-ordered, no leakage."""

from __future__ import annotations

import pandas as pd
import pytest

from load_seer.pipeline.splitting import chronological_split, walk_forward_splits
from load_seer.schemas.config import SplitConfig


def _make_target_frame(n: int = 240) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="Asia/Taipei")
    return pd.DataFrame({"timestamp": idx, "value": list(range(n))})


def test_chronological_split_auto_derivation_is_strictly_ordered():
    df = _make_target_frame()
    split = chronological_split(df, SplitConfig(horizon=24, context_length=48))

    assert split.train["timestamp"].max() < split.val["timestamp"].min()
    assert split.val["timestamp"].max() < split.test["timestamp"].min()
    assert len(split.val) == 24
    assert len(split.test) == 24


def test_chronological_split_explicit_bounds():
    df = _make_target_frame()
    train_end, val_end = df["timestamp"].iloc[150], df["timestamp"].iloc[190]
    split = chronological_split(
        df, SplitConfig(horizon=24, context_length=48, train_end=train_end, val_end=val_end)
    )

    assert split.train["timestamp"].max() <= train_end
    assert split.val["timestamp"].min() > train_end
    assert split.val["timestamp"].max() <= val_end
    assert split.test["timestamp"].min() > val_end


def test_chronological_split_rejects_insufficient_data_for_auto_derivation():
    df = _make_target_frame(n=10)
    with pytest.raises(ValueError, match="Not enough data"):
        chronological_split(df, SplitConfig(horizon=24, context_length=48))


def test_chronological_split_rejects_out_of_order_explicit_bounds():
    df = _make_target_frame()
    with pytest.raises(ValueError, match="strictly increasing"):
        chronological_split(
            df,
            SplitConfig(
                horizon=24,
                context_length=48,
                train_end=df["timestamp"].iloc[190],
                val_end=df["timestamp"].iloc[150],
            ),
        )


def test_walk_forward_splits_are_strictly_ordered():
    df = _make_target_frame(n=240)
    folds = walk_forward_splits(
        df, SplitConfig(strategy="walk_forward", horizon=24, context_length=48, n_folds=3)
    )

    assert len(folds) == 3
    for fold in folds:
        assert fold.train["timestamp"].max() < fold.val["timestamp"].min()
        assert fold.val["timestamp"].max() < fold.test["timestamp"].min()


def test_walk_forward_splits_reject_insufficient_data():
    df = _make_target_frame(n=20)
    split_config = SplitConfig(strategy="walk_forward", horizon=24, context_length=48, n_folds=3)
    with pytest.raises(ValueError, match="Not enough data"):
        walk_forward_splits(df, split_config)
