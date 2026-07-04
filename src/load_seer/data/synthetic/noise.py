"""Shared noise, seasonality, and forecast-uncertainty helpers for synthetic data.

These helpers are deliberately simple (KISS): they exist to make the synthetic demo
data look plausibly seasonal/noisy and to make forecast data plausibly less accurate
than ground truth the further ahead it looks, not to be a realistic weather/market
simulator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def region_seed(region: str, category: str) -> int:
    """Derive a deterministic RNG seed from a region name and variable category.

    Args:
        region: Region name, e.g. "Tainan".
        category: Exogenous category or variable name, e.g. "weather".

    Returns:
        A deterministic non-negative integer seed.
    """
    return abs(hash((region, category))) % (2**32)


def seasonal_component(
    index: pd.DatetimeIndex, amplitude: float, period_hours: float, phase_hours: float = 0.0
) -> np.ndarray:
    """Generate a sinusoidal seasonal component over a DatetimeIndex.

    Args:
        index: Timestamps to evaluate the sinusoid at.
        amplitude: Peak deviation from zero.
        period_hours: Period of the cycle, in hours (e.g. 24 for diurnal, 8760 for annual).
        phase_hours: Phase offset, in hours.

    Returns:
        Array of the same length as ``index``.
    """
    hours = (index.astype("int64") // 10**9) / 3600.0
    return amplitude * np.sin(2 * np.pi * (hours + phase_hours) / period_hours)


def ar1_noise(n: int, phi: float, sigma: float, seed: int) -> np.ndarray:
    """Generate AR(1) autocorrelated noise: ``x[t] = phi * x[t-1] + eps[t]``.

    Args:
        n: Number of samples to generate.
        phi: AR(1) autocorrelation coefficient, in ``(-1, 1)``.
        sigma: Standard deviation of the innovation noise.
        seed: RNG seed for reproducibility.

    Returns:
        Array of length ``n``.
    """
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0, sigma, size=n)
    noise = np.empty(n)
    noise[0] = innovations[0]
    for t in range(1, n):
        noise[t] = phi * noise[t - 1] + innovations[t]
    return noise


def linear_trend(index: pd.DatetimeIndex, slope_per_day: float) -> np.ndarray:
    """Generate a linear trend over a DatetimeIndex.

    Args:
        index: Timestamps to evaluate the trend at.
        slope_per_day: Change in value per day.

    Returns:
        Array of the same length as ``index``, starting at zero.
    """
    days = ((index - index[0]).total_seconds()) / 86400.0
    return slope_per_day * days


def add_forecast_noise(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    seed: int,
    base_scale: float = 0.03,
    growth_per_hour: float = 0.005,
) -> pd.DataFrame:
    """Perturb a "ground truth" frame to emulate an imperfect forecast product.

    Noise magnitude grows with lead time from ``as_of``, matching the real-world
    property that forecasts are more accurate near-term than far out.

    Args:
        df: Long-format frame with ``timestamp`` and ``value`` columns.
        as_of: The timestamp the forecast is issued from.
        seed: RNG seed for reproducibility.
        base_scale: Minimum relative noise scale, applied even at zero lead time.
        growth_per_hour: Additional relative noise scale per hour of lead time.

    Returns:
        A copy of ``df`` with ``value`` perturbed by lead-time-scaled noise.
    """
    rng = np.random.default_rng(seed)
    lead_hours = (df["timestamp"] - as_of).dt.total_seconds().to_numpy() / 3600.0
    noise_scale = base_scale + growth_per_hour * np.clip(lead_hours, a_min=0, a_max=None)
    magnitude = np.maximum(df["value"].abs().to_numpy(), 1e-6)
    noise = rng.normal(0, 1, size=len(df)) * noise_scale * magnitude
    out = df.copy()
    out["value"] = out["value"] + noise
    return out
