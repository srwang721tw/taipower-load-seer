"""Auxiliary per-variable forecasting model exogenous provider backend."""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from load_seer.exogenous_provider.base import ExogenousProvider
from load_seer.schemas.exogenous import (
    EXOGENOUS_REGION_COLUMN,
    EXOGENOUS_TIMESTAMP_COLUMN,
    EXOGENOUS_VALUE_COLUMN,
    EXOGENOUS_VARIABLE_COLUMN,
)

_MIN_HISTORY_CYCLES = 2


class AuxiliaryModelProvider(ExogenousProvider):
    """Fits one lightweight Holt-Winters model per exogenous variable.

    Trained once during the training pipeline stage on historical exogenous data
    (via :meth:`fit`), then used at inference time to roll each variable forward.
    Kept intentionally simple (single-seasonality exponential smoothing rather
    than a full trainable neural model per variable) since its role is to provide
    a reasonable forward projection, not to be the primary forecasting model.
    """

    def __init__(self, seasonal_periods: int = 24) -> None:
        """Initialize the provider.

        Args:
            seasonal_periods: Seasonal cycle length, in steps (24 for daily
                seasonality on hourly data).
        """
        self.seasonal_periods = seasonal_periods
        self._fitted_models: dict[str, ExponentialSmoothing] = {}
        self._last_timestamp: dict[str, pd.Timestamp] = {}
        self._last_value: dict[str, float] = {}
        self._region: str | None = None

    def fit(self, historical_df: pd.DataFrame, region: str) -> None:
        """Fit one model per variable present in ``historical_df``.

        Args:
            historical_df: Long-format historical frame for a single region,
                covering every variable this provider will later be asked for.
            region: The region this provider is being fit for; :meth:`get` will
                only serve requests for this region.
        """
        self._region = region
        for variable, group in historical_df.groupby(EXOGENOUS_VARIABLE_COLUMN):
            series = group.sort_values(EXOGENOUS_TIMESTAMP_COLUMN).set_index(
                EXOGENOUS_TIMESTAMP_COLUMN
            )[EXOGENOUS_VALUE_COLUMN]
            series = series.asfreq(series.index.inferred_freq or "h").ffill().bfill()

            model = None
            if len(series) >= _MIN_HISTORY_CYCLES * self.seasonal_periods:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=self.seasonal_periods,
                    initialization_method="estimated",
                ).fit()

            self._fitted_models[variable] = model
            self._last_timestamp[variable] = series.index.max()
            self._last_value[variable] = float(series.iloc[-1])

    def get(
        self,
        variable_names: list[str],
        region: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return each variable's model forecast, sliced to ``[start, end]``.

        Raises:
            KeyError: If a requested variable has no fitted model.
        """
        if self._region is not None and region != self._region:
            raise ValueError(
                f"AuxiliaryModelProvider was fit for region '{self._region}', got '{region}'"
            )

        frames = []
        for variable in variable_names:
            if variable not in self._fitted_models:
                raise KeyError(
                    f"AuxiliaryModelProvider has no fitted model for '{variable}'; call fit() first"
                )
            frames.append(self._forecast_variable(variable, region, start, end))
        return pd.concat(frames, ignore_index=True)

    def _forecast_variable(
        self, variable: str, region: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        history_end = self._last_timestamp[variable]
        model = self._fitted_models[variable]
        index = pd.date_range(start=start, end=end, freq="h", tz=start.tz)

        if model is not None:
            steps = max(int((end - history_end) / pd.Timedelta(hours=1)), 0)
            forecast_series = model.forecast(steps) if steps > 0 else pd.Series(dtype=float)
            forecast_series.index = pd.date_range(
                start=history_end + pd.Timedelta(hours=1),
                periods=steps,
                freq="h",
                tz=history_end.tz,
            )
            values = forecast_series.reindex(index).ffill().bfill().to_numpy()
        else:
            values = [self._last_value[variable]] * len(index)

        return pd.DataFrame(
            {
                EXOGENOUS_TIMESTAMP_COLUMN: index,
                EXOGENOUS_REGION_COLUMN: region,
                EXOGENOUS_VARIABLE_COLUMN: variable,
                EXOGENOUS_VALUE_COLUMN: values,
            }
        )
