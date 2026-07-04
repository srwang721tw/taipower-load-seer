"""Chronological train/validation/test splitting.

There is no "shuffle" option anywhere in this module or in
:class:`~load_seer.schemas.config.SplitConfig` -- time-series splits must always
respect chronological order, so leakage-by-misconfiguration is structurally
impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from load_seer.schemas.config import SplitConfig
from load_seer.schemas.target import TARGET_TIMESTAMP_COLUMN


def _to_tz(timestamp, tz) -> pd.Timestamp:
    """Coerce a possibly-naive timestamp to ``tz``, converting rather than re-localizing if already aware."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        return ts.tz_localize(tz) if tz else ts
    return ts.tz_convert(tz) if tz else ts


@dataclass(frozen=True)
class Split:
    """One chronological train/validation/test split of a target frame."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(df: pd.DataFrame, split_config: SplitConfig) -> Split:
    """Split a target frame into train/val/test by a single strict time-ordered cut.

    If ``split_config.train_end``/``val_end`` are unset, they are automatically
    derived from the end of the data and ``horizon``: the last ``horizon`` steps
    become the test window, the ``horizon`` steps before that become validation,
    and everything earlier becomes training. This makes synthetic-demo configs
    robust to being run at different times, since the fabricated data's absolute
    date range shifts with "now"; explicit ``train_end``/``val_end`` remain
    available for real, fixed-date data.

    Args:
        df: Long-format target frame (timestamp, value), sorted ascending.
        split_config: Must have ``strategy == "chronological_holdout"``.

    Returns:
        A :class:`Split` with non-overlapping, chronologically ordered
        train/val/test frames.

    Raises:
        ValueError: If explicit ``train_end``/``val_end`` are not strictly
            increasing within the data's time range, or there is not enough data
            to auto-derive two ``horizon``-sized windows.
    """
    if split_config.train_end is None or split_config.val_end is None:
        return _auto_chronological_split(df, split_config.horizon)

    tz = df[TARGET_TIMESTAMP_COLUMN].dt.tz
    train_end = _to_tz(split_config.train_end, tz)
    val_end = _to_tz(split_config.val_end, tz)

    data_start, data_end = df[TARGET_TIMESTAMP_COLUMN].min(), df[TARGET_TIMESTAMP_COLUMN].max()
    if not (data_start < train_end < val_end <= data_end):
        raise ValueError(
            "train_end/val_end must be strictly increasing and within the data's time range: "
            f"data spans [{data_start}, {data_end}], got train_end={train_end}, val_end={val_end}"
        )

    timestamps = df[TARGET_TIMESTAMP_COLUMN]
    train = df[timestamps <= train_end]
    val = df[(timestamps > train_end) & (timestamps <= val_end)]
    test = df[timestamps > val_end]
    return Split(train=train, val=val, test=test)


def _auto_chronological_split(df: pd.DataFrame, horizon: int) -> Split:
    n_rows = len(df)
    if n_rows <= 2 * horizon:
        raise ValueError(
            f"Not enough data ({n_rows} rows) to auto-derive train/val/test windows of "
            f"horizon {horizon} each"
        )
    val_start = n_rows - 2 * horizon
    test_start = n_rows - horizon
    return Split(train=df.iloc[:val_start], val=df.iloc[val_start:test_start], test=df.iloc[test_start:])


def walk_forward_splits(df: pd.DataFrame, split_config: SplitConfig) -> list[Split]:
    """Generate rolling-origin (walk-forward) train/val/test folds.

    Each fold's test window immediately follows its validation window, which
    immediately follows an expanding training window -- every fold is still
    strictly chronological.

    Args:
        df: Long-format target frame (timestamp, value), sorted ascending.
        split_config: Must have ``strategy == "walk_forward"``, ``n_folds >= 1``,
            and ``horizon`` set.

    Returns:
        A list of ``n_folds`` :class:`Split` objects, each with a validation and
        test window of ``horizon`` steps.

    Raises:
        ValueError: If there is not enough data for the requested number of folds.
    """
    n_rows = len(df)
    horizon = split_config.horizon
    folds = []

    for fold_index in range(split_config.n_folds):
        folds_remaining_after = split_config.n_folds - 1 - fold_index
        test_end = n_rows - folds_remaining_after * horizon
        test_start = test_end - horizon
        val_end = test_start
        val_start = val_end - horizon

        if val_start <= 0:
            raise ValueError(
                f"Not enough data ({n_rows} rows) for {split_config.n_folds} walk-forward "
                f"folds of horizon {horizon}"
            )

        folds.append(
            Split(
                train=df.iloc[:val_start],
                val=df.iloc[val_start:val_end],
                test=df.iloc[test_start:test_end],
            )
        )
    return folds
