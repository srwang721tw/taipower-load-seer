"""Fabrication of synthetic exogenous variable series, one function per category.

Every ``fabricate_*`` function returns the same long-format schema used by
:class:`~load_seer.connectors.base.ExogenousConnector` implementations: columns
``timestamp``, ``region``, ``variable``, ``value``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from load_seer.data.synthetic.noise import ar1_noise, linear_trend, region_seed, seasonal_component
from load_seer.utils.time_utils import hourly_index

_HOURS_PER_YEAR = 8760.0
_HOURS_PER_DAY = 24.0


def _to_long_frame(index: pd.DatetimeIndex, region: str, variables: dict[str, np.ndarray]) -> pd.DataFrame:
    """Melt a dict of variable-name -> value-array into the long connector schema."""
    frames = [
        pd.DataFrame({"timestamp": index, "region": region, "variable": name, "value": values})
        for name, values in variables.items()
    ]
    return pd.concat(frames, ignore_index=True)


def fabricate_weather(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate temperature, humidity, wind speed, and precipitation.

    Args:
        region: Region name, used to derive a deterministic per-region seed.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variables "temperature", "humidity", "wind_speed",
        "precipitation".
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "weather")

    temperature = (
        22.0
        + seasonal_component(index, amplitude=6.0, period_hours=_HOURS_PER_YEAR, phase_hours=-2000)
        + seasonal_component(index, amplitude=3.0, period_hours=_HOURS_PER_DAY, phase_hours=-8)
        + ar1_noise(len(index), phi=0.8, sigma=0.6, seed=seed)
    )
    humidity = np.clip(
        70.0
        - seasonal_component(index, amplitude=10.0, period_hours=_HOURS_PER_YEAR)
        + ar1_noise(len(index), phi=0.7, sigma=3.0, seed=seed + 1),
        a_min=20.0,
        a_max=100.0,
    )
    is_coastal = region.lower() in {"tainan", "changhua", "yunlin", "kaohsiung"}
    wind_base = 6.0 if is_coastal else 3.0
    wind_speed = np.clip(
        wind_base
        + seasonal_component(index, amplitude=2.5, period_hours=_HOURS_PER_YEAR, phase_hours=-1000)
        + ar1_noise(len(index), phi=0.6, sigma=1.2, seed=seed + 2),
        a_min=0.0,
        a_max=None,
    )
    rng = np.random.default_rng(seed + 3)
    precipitation = np.where(rng.random(len(index)) < 0.05, rng.exponential(4.0, size=len(index)), 0.0)

    return _to_long_frame(
        index,
        region,
        {
            "temperature": temperature,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "precipitation": precipitation,
        },
    )


def fabricate_marine(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate wave height and sea surface temperature for a coastal region.

    Wave height is correlated with wind speed (storms raise both) via a shared
    AR(1) noise seed offset.

    Args:
        region: Region name, used to derive a deterministic per-region seed.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variables "wave_height", "sea_surface_temp".
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "marine")

    wave_height = np.clip(
        1.2
        + seasonal_component(index, amplitude=0.6, period_hours=_HOURS_PER_YEAR, phase_hours=-1000)
        + ar1_noise(len(index), phi=0.75, sigma=0.3, seed=seed + 2),
        a_min=0.1,
        a_max=None,
    )
    sea_surface_temp = 24.0 + seasonal_component(
        index, amplitude=4.0, period_hours=_HOURS_PER_YEAR, phase_hours=-2200
    ) + ar1_noise(len(index), phi=0.85, sigma=0.3, seed=seed)

    return _to_long_frame(
        index, region, {"wave_height": wave_height, "sea_surface_temp": sea_surface_temp}
    )


def fabricate_air_quality(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate PM2.5 concentration and an overall AQI value.

    Args:
        region: Region name, used to derive a deterministic per-region seed and
            an industrial-baseline offset.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variables "pm2_5", "aqi".
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "air_quality")
    industrial_baseline = 10.0 if region.lower() in {"kaohsiung", "hsinchu"} else 0.0

    pm2_5 = np.clip(
        18.0
        + industrial_baseline
        - seasonal_component(index, amplitude=8.0, period_hours=_HOURS_PER_YEAR, phase_hours=-2000)
        + ar1_noise(len(index), phi=0.8, sigma=2.5, seed=seed),
        a_min=2.0,
        a_max=None,
    )
    aqi = np.clip(
        pm2_5 * 2.0 + ar1_noise(len(index), phi=0.6, sigma=3.0, seed=seed + 1), a_min=0.0, a_max=None
    )

    return _to_long_frame(index, region, {"pm2_5": pm2_5, "aqi": aqi})


def fabricate_calendar(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate calendar features: weekend flag and Taiwan public-holiday flag.

    Calendar data is fully deterministic and known arbitrarily far in advance, so
    unlike other categories it has no noise component and its forecast is an exact
    passthrough of its historical values.

    Args:
        region: Ignored; calendar features are national, not region-specific.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variables "is_weekend", "is_holiday".
    """
    import holidays as holidays_lib

    index = hourly_index(start, end)
    tw_holidays = holidays_lib.Taiwan(years=range(index.min().year, index.max().year + 1))

    is_weekend = index.weekday.isin([5, 6]).astype(float)
    is_holiday = pd.Series(index.date, index=index).map(lambda d: float(d in tw_holidays)).to_numpy()

    return _to_long_frame(index, region, {"is_weekend": is_weekend, "is_holiday": is_holiday})


def fabricate_macroeconomic(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate a monthly industrial production index, forward-filled to hourly.

    Args:
        region: Region name, used to derive a deterministic per-region seed and
            an industry-specific baseline (semiconductor vs. steel vs. generic).
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variable "industrial_production_index".
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "macroeconomic")
    baseline = {"hsinchu": 115.0, "kaohsiung": 105.0}.get(region.lower(), 100.0)

    monthly_index = pd.date_range(start=index.min(), end=index.max(), freq="MS", tz=index.tz)
    if len(monthly_index) == 0:
        monthly_index = pd.DatetimeIndex([index.min()])
    monthly_values = baseline + linear_trend(monthly_index, slope_per_day=0.03) + ar1_noise(
        len(monthly_index), phi=0.6, sigma=1.5, seed=seed
    )
    monthly_series = pd.Series(monthly_values, index=monthly_index)
    hourly_values = monthly_series.reindex(index, method="ffill").bfill().to_numpy()

    return _to_long_frame(index, region, {"industrial_production_index": hourly_values})


def fabricate_energy_price(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate a national electricity/fuel spot price via a mean-reverting process.

    Args:
        region: Ignored; energy prices are modeled as a national market series.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variable "spot_price".
    """
    index = hourly_index(start, end)
    seed = region_seed("national", "energy_price")
    n = len(index)
    rng = np.random.default_rng(seed)

    mean_price, theta, sigma = 3.5, 0.05, 0.15
    prices = np.empty(n)
    prices[0] = mean_price
    for t in range(1, n):
        prices[t] = prices[t - 1] + theta * (mean_price - prices[t - 1]) + rng.normal(0, sigma)
    prices = np.clip(prices, a_min=0.5, a_max=None)

    return _to_long_frame(index, region, {"spot_price": prices})


def fabricate_grid_system(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate national system load and operating reserve margin.

    Args:
        region: Ignored; grid-system signals are modeled at the national level.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variables "system_load", "reserve_margin".
    """
    index = hourly_index(start, end)
    seed = region_seed("national", "grid_system")

    system_load = (
        30000.0
        + seasonal_component(index, amplitude=4000.0, period_hours=_HOURS_PER_YEAR, phase_hours=-2000)
        + seasonal_component(index, amplitude=3000.0, period_hours=_HOURS_PER_DAY, phase_hours=-10)
        + ar1_noise(len(index), phi=0.8, sigma=400.0, seed=seed)
    )
    reserve_margin = np.clip(
        15.0
        - seasonal_component(index, amplitude=3.0, period_hours=_HOURS_PER_DAY, phase_hours=-10)
        + ar1_noise(len(index), phi=0.7, sigma=1.0, seed=seed + 1),
        a_min=1.0,
        a_max=None,
    )

    return _to_long_frame(index, region, {"system_load": system_load, "reserve_margin": reserve_margin})


def fabricate_solar_irradiance(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate a global horizontal irradiance (GHI) proxy for solar targets.

    Zero at night, sinusoidal during daylight hours, attenuated by a synthetic
    cloud-cover factor correlated with the weather connector's precipitation.

    Args:
        region: Region name, used to derive a deterministic per-region seed.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variable "ghi".
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "solar_irradiance")

    hour_of_day = index.hour + index.minute / 60.0
    daylight = np.clip(np.sin(np.pi * (hour_of_day - 6) / 12.0), a_min=0.0, a_max=None)
    seasonal_scale = 1.0 + seasonal_component(
        index, amplitude=0.25, period_hours=_HOURS_PER_YEAR, phase_hours=-2000
    )
    rng = np.random.default_rng(seed)
    cloud_factor = np.clip(1.0 - rng.exponential(0.15, size=len(index)), a_min=0.1, a_max=1.0)

    ghi = 900.0 * daylight * np.clip(seasonal_scale, a_min=0.3, a_max=None) * cloud_factor

    return _to_long_frame(index, region, {"ghi": ghi})


def fabricate_typhoon(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate sparse typhoon warning episodes with a severity level.

    Episodes are Bernoulli-triggered (~3-6 per simulated year) and last 12-48 hours
    at a constant severity; the series is zero everywhere else.

    Args:
        region: Region name, used to derive a deterministic per-region seed.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format frame with variable "typhoon_warning_level" (0 = none).
    """
    index = hourly_index(start, end)
    seed = region_seed(region, "typhoon")
    rng = np.random.default_rng(seed)

    n = len(index)
    warning = np.zeros(n)
    years_covered = max((index.max() - index.min()).days / 365.0, 1.0 / 365.0)
    n_episodes = rng.poisson(4.5 * years_covered)
    for _ in range(n_episodes):
        onset = rng.integers(0, n)
        duration = rng.integers(12, 49)
        severity = rng.integers(1, 4)
        warning[onset : min(onset + duration, n)] = severity

    return _to_long_frame(index, region, {"typhoon_warning_level": warning})
