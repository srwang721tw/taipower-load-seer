"""Per-target normalization: a target-value scaler and a per-variable exogenous normalizer.

Both must be fit on training-split data only and reused (never refit) for
validation, test, and inference -- fitting on the full dataset would leak
information about the future into the training statistics.
"""

from __future__ import annotations

import pandas as pd

from load_seer.schemas.config import ExogenousSelectionConfig


class TargetScaler:
    """Z-score scaler for a single target series.

    Attributes:
        mean_: Fitted mean, ``None`` until :meth:`fit` is called.
        std_: Fitted standard deviation, ``None`` until :meth:`fit` is called.
    """

    def __init__(self) -> None:
        """Initialize an unfit scaler; call :meth:`fit` before use."""
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit(self, y: pd.Series) -> TargetScaler:
        """Fit the scaler's mean/std on ``y`` (must be training-split data only)."""
        self.mean_ = float(y.mean())
        self.std_ = float(y.std()) or 1.0
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        """Scale ``y`` using the fitted mean/std."""
        self._check_fitted()
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y: pd.Series) -> pd.Series:
        """Undo :meth:`transform`, mapping scaled values back to the original scale."""
        self._check_fitted()
        return y * self.std_ + self.mean_

    def to_dict(self) -> dict:
        """Serialize the fitted statistics."""
        return {"mean": self.mean_, "std": self.std_}

    @classmethod
    def from_dict(cls, data: dict) -> TargetScaler:
        """Reconstruct a fitted scaler from :meth:`to_dict` output."""
        scaler = cls()
        scaler.mean_ = data["mean"]
        scaler.std_ = data["std"]
        return scaler

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TargetScaler must be fit before transform/inverse_transform")


class ExogenousNormalizer:
    """Per-variable normalizer fit from a target's :class:`ExogenousSelectionConfig` list.

    Each variable's normalization ``kind`` ("zscore", "minmax", or "none") is read
    from the selection config that references it, so the same variable can be
    normalized differently for different targets.
    """

    def __init__(self) -> None:
        """Initialize an unfit normalizer; call :meth:`fit` before use."""
        self._stats: dict[str, tuple[float, float]] = {}

    def fit(
        self, wide_train: pd.DataFrame, selections: list[ExogenousSelectionConfig]
    ) -> ExogenousNormalizer:
        """Fit per-variable statistics on a training-only wide feature frame.

        Args:
            wide_train: Wide (timestamp-indexed, one column per variable) frame
                covering the training split only.
            selections: The target's exogenous selections, providing each
                variable's normalization kind.

        Returns:
            self.
        """
        for variable, kind in self._normalization_by_variable(selections).items():
            if kind == "none" or variable not in wide_train.columns:
                continue
            series = wide_train[variable].dropna()
            if kind == "zscore":
                self._stats[variable] = (float(series.mean()), float(series.std()) or 1.0)
            elif kind == "minmax":
                low, high = float(series.min()), float(series.max())
                self._stats[variable] = (low, (high - low) or 1.0)
        return self

    def transform(
        self, wide: pd.DataFrame, selections: list[ExogenousSelectionConfig]
    ) -> pd.DataFrame:
        """Apply fitted normalization and per-selection weighting to ``wide``."""
        normalization_by_variable = self._normalization_by_variable(selections)
        weight_by_variable = {
            variable: selection.weight for selection in selections for variable in selection.variables
        }

        out = wide.copy()
        for variable in out.columns:
            kind = normalization_by_variable.get(variable, "none")
            if kind != "none" and variable in self._stats:
                loc, scale = self._stats[variable]
                out[variable] = (out[variable] - loc) / scale
            out[variable] = out[variable] * weight_by_variable.get(variable, 1.0)
        return out

    def to_dict(self) -> dict:
        """Serialize the fitted statistics."""
        return {"stats": self._stats}

    @classmethod
    def from_dict(cls, data: dict) -> ExogenousNormalizer:
        """Reconstruct a fitted normalizer from :meth:`to_dict` output."""
        normalizer = cls()
        normalizer._stats = {k: tuple(v) for k, v in data["stats"].items()}
        return normalizer

    @staticmethod
    def _normalization_by_variable(selections: list[ExogenousSelectionConfig]) -> dict[str, str]:
        return {
            variable: selection.normalization
            for selection in selections
            for variable in selection.variables
        }
